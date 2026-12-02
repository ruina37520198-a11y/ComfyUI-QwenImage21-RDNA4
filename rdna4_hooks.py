"""Non-invasive AMD RDNA 4 / ROCm runtime optimizations for Qwen-Image-2.1 in ComfyUI.

Every transformation enforces strict mathematical, concurrency, and coexistence invariants
(coexisting cleanly with ComfyUI-MiniMaxH3-RDNA4 in any import order):

1. `Qwen35VisionPatchEmbed` (`Conv3d -> F.linear`):
   Replaces the pathological ROCm MIOpen 3D patch-embedding convolution
   (`batch=N_patches, kernel == spatial == stride, pad=0, dilation=1, groups=1`) with an
   algebraically identical `F.linear` through `CastBiasWeightContext` (calling `run_every_op()`
   so cancellation stays immediate), falling back whenever `proj` has custom `forward`,
   `forward_comfy_cast_weights`, or `_conv_forward` overrides or registered hooks.

2. Scoped `Qwen35VisionModel` BF16 visual compute:
   Runs Qwen3-VL ViT activations in BF16 strictly within non-MiniMax `Qwen3VL.preprocess_embed`
   calls when the target HIP device supports BF16 and both `patch_embed.proj.weight` and
   `pos_embed.weight` are verified non-quantized BF16 tensors (leaving `MiniMaxQwen3VL` and
   `PH3ImageQwen3VL` vision towers untouched).

3. Call-local Vision feature deduplication (`TextEncodeQwenImage21`):
   Wraps BOTH ComfyUI's live registered `NODE_CLASS_MAPPINGS["TextEncodeQwenImage21"]` and
   `comfy_extras.nodes_qwen.TextEncodeQwenImage21`. Reuses reference-image ViT features across
   positive & negative conditioning within one node call using a 128-bit BLAKE2b raw-byte
   content digest for CPU image tensors (catching in-place and shared-storage NumPy writes),
   bypassing non-CPU tensors and any CLIP with an active hook schedule.

4. Per-model `RLock`-serialized `Qwen3VL` quantized matmul unlock:
   Lifts stock ComfyUI's forced FP32 dequantization flags (`_full_precision_mm` and
   `comfy_force_cast_weights`) strictly for eligible native HIP INT8/W4A8 layers (skipping
   layers with `weight_function`, `bias_function`, `weight_lowvram_function`, or
   `bias_lowvram_function`) during non-MiniMax `Qwen3VL.forward` (never mutating flags/dtype on
   `MiniMaxQwen3VL` or `PH3ImageQwen3VL`). Also serializes `comfy.ops.use_quantized_matmul`
   across `Qwen3VL`, `PH3ImageQwen3VL`, and (in either install order) `MiniMaxQwen3VL` via a
   unified lock resolver, keeping serialization active until any in-flight encode finishes.

5. Scoped Qwen Image 2.1 `WanVAE` optimizations (`latent_dim==2, latent_channels==64, patch_size==1`):
   Automatically detects Qwen Image 2.1 image VAEs in `comfy.sd.VAE.__init__` (and validates
   explicit `patch_wan_vae_instance()` calls), leaving Wan 2.2 Video VAEs, Wan 2.1 VAEs,
   `VAE(no_init=True)`, and non-Wan VAEs completely untouched:
   - `exact_strip_conv2d`: dual-clamped `[0, H] x [0, W]` 1D strip / 2D tile convolution honoring
     `max_im2col_bytes` (even when one full-width row exceeds the budget), with lazy first-tile
     output allocation preserving autocast dtype.
   - Deep-copy-safe `Conv2d` method binding matching `nn.Conv2d.forward(self, input)`, skipping
     custom `Conv2d` subclasses (`forward` / `forward_comfy_cast_weights` / `_conv_forward`
     overrides) and calling `run_every_op()`.
   - `CausalConv3d` (`T=1, cache_x=None`) -> exact strip-tiled `Conv2d` via `CastBiasWeightContext`.
   - 4D `Decoder3d.head` wrapped in `strip_apply(..., halo=1)`.
   - Thread-local `STRIP_ELEMS` override via wrapped `vae2_2.strip_apply` active on both encode
     and decode whenever any WanVAE hook is enabled (ZERO global mutation of `vae2_2.STRIP_ELEMS`).
   - Strictly thread-local ROCm MIOpen bypass (`rocm_miopen_bypass` dispatching directly to ATen
     non-MIOpen `im2col + GEMM` ops inside scoped Qwen 2.1 `WanVAE` calls on HIP — NEVER mutates
     process-wide `torch.backends.cudnn.enabled`, so concurrent untagged threads stay isolated).
   - Per-image `memory_used_decode` estimate (`950 * H * W * 256 * dtype_size`) reverting
     cleanly when disabled or reconfigured.

Environment controls:
  - `QWEN21_RDNA4_DISABLE=1`              : Startup skip or live global disable.
  - `QWEN21_RDNA4_DISABLE_CLIP=1`         : Live disable for `Qwen3VL` quantized matmul unlock.
  - `QWEN21_RDNA4_DISABLE_VISION_PATCH=1` : Live disable for `Qwen35VisionPatchEmbed` F.linear.
  - `QWEN21_RDNA4_DISABLE_VISION_BF16=1`  : Live disable for `Qwen35VisionModel` BF16 compute.
  - `QWEN21_RDNA4_DISABLE_VISION_DEDUP=1` : Live disable for call-local Vision dedup.
  - `QWEN21_RDNA4_DISABLE_VAE=1`          : Live disable for all Qwen 2.1 `WanVAE` hooks.
  - `QWEN21_RDNA4_WAN_STRIP_ELEMS=<int>`  : Optional thread-local `strip_apply` element budget.
  - `QWEN21_RDNA4_MAX_IM2COL_MB=<int>`    : Strip-conv2d im2col budget in MB (default `128`).
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import logging
import os
import sys
import threading
import types
import weakref
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from comfy.quant_ops import QuantizedTensor
except Exception:  # pragma: no cover - allow pure-torch unit tests without ComfyUI
    QuantizedTensor = ()  # type: ignore[assignment]


_LOCK = threading.RLock()
_ENV_TRUE = frozenset({"1", "true", "yes", "on"})

# Store original class attributes / raw descriptors outside target class __dict__ so Python's
# descriptor protocol (e.g., classmethod.__get__) never binds `cls` upon restoration.
# Track our own installed wrappers so disabling never clobbers wrappers installed later by other extensions.
_ORIG_HOOK_STATE: dict[Any, Any] = {}
_INSTALLED_WRAPPERS: dict[Any, Any] = {}


@dataclass(frozen=True)
class HookConfig:
    installed: bool
    enabled: bool
    vision_patch_linear: bool
    vision_bf16: bool
    vision_call_dedup: bool
    qwen3vl_quantized_mm: bool
    wan_vae_opt: bool
    max_im2col_mb: int
    wan_strip_elems: int | None
    native_int8_formats: tuple[str, ...]
    reason: str


@dataclass
class Qwen21OptConfig:
    enable_vision_patch_linear: bool = True
    enable_vision_bf16: bool = True
    enable_vision_call_dedup: bool = True
    enable_qwen3vl_quantized_mm: bool = True
    # SDClipModel (comfy/sd1_clip.py) passes FP32 embeds; BF16 embeds are needed to enter
    # native W4A8/INT8 HIP kernels. When False, only an explicit dtype=torch.bfloat16 casts embeds.
    qwen3vl_allow_fp32_embed_bf16_cast: bool = True
    enable_wan_vae_conv2d_strip: bool = True
    enable_wan_vae_head_strip: bool = True
    enable_wan_vae_rocm_cudnn_guard: bool = True
    enable_wan_vae_auto_patch: bool = True
    strip_conv2d_max_im2col_bytes: int = 128 * 1024 * 1024
    wan_strip_elems: int | None = None  # None = use upstream vae2_2.STRIP_ELEMS


_CONFIG = HookConfig(
    installed=False,
    enabled=False,
    vision_patch_linear=False,
    vision_bf16=False,
    vision_call_dedup=False,
    qwen3vl_quantized_mm=False,
    wan_vae_opt=False,
    max_im2col_mb=128,
    wan_strip_elems=None,
    native_int8_formats=(),
    reason="not_initialized",
)

# Live configuration consulted by already-patched VAE instances & scoped contexts.
_ACTIVE_CFG = Qwen21OptConfig()


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _ENV_TRUE


def _is_live_enabled(disable_env: str | None = None) -> bool:
    if _env_flag("QWEN21_RDNA4_DISABLE"):
        return False
    if disable_env is not None and _env_flag(disable_env):
        return False
    return True


def _read_int_env(name: str, default: int | None, min_val: int, max_val: int) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        logging.warning("[ComfyUI-QwenImage21-RDNA4] Invalid integer for %s; using default %s", name, default)
        return default
    return max(min_val, min(max_val, val))


def get_hook_state() -> dict[str, Any]:
    """Return an immutable snapshot of current hook state (including live env disables)."""
    with _LOCK:
        cfg = _CONFIG
    env_disabled = _env_flag("QWEN21_RDNA4_DISABLE")
    active = cfg.enabled and not env_disabled
    vae_active = active and cfg.wan_vae_opt and not _env_flag("QWEN21_RDNA4_DISABLE_VAE")
    return {
        "installed": cfg.installed,
        "enabled": active,
        "vision_patch_linear": active and cfg.vision_patch_linear and not _env_flag("QWEN21_RDNA4_DISABLE_VISION_PATCH"),
        "vision_bf16": active and cfg.vision_bf16 and not _env_flag("QWEN21_RDNA4_DISABLE_VISION_BF16"),
        "vision_call_dedup": active and cfg.vision_call_dedup and not _env_flag("QWEN21_RDNA4_DISABLE_VISION_DEDUP"),
        "qwen3vl_quantized_mm": active and cfg.qwen3vl_quantized_mm and not _env_flag("QWEN21_RDNA4_DISABLE_CLIP"),
        "wan_vae_opt": vae_active,
        "max_im2col_mb": cfg.max_im2col_mb,
        "wan_strip_elems": cfg.wan_strip_elems if vae_active else None,
        "native_int8_formats": list(cfg.native_int8_formats),
        "reason": "disabled_by_env" if env_disabled else cfg.reason,
    }


# ---------------------------------------------------------------------------
# Helpers: content digest, per-device BF16 probe, device & hook guards
# ---------------------------------------------------------------------------

def _cpu_tensor_blake2b(t: torch.Tensor) -> bytes:
    """128-bit cryptographic digest over a CPU tensor's exact raw bytes (catches any mutation)."""
    c = t.detach().contiguous()
    if c.numel() == 0:
        return b""
    raw = memoryview(c.reshape(-1).view(torch.uint8).numpy())
    return hashlib.blake2b(raw, digest_size=16).digest()


def _supports_bf16_device(dev: torch.device) -> bool:
    """Probe BF16 support on the specifically requested CUDA/HIP device."""
    if dev.type != "cuda":
        return False
    try:
        with torch.cuda.device(dev):
            return bool(torch.cuda.is_bf16_supported())
    except Exception:
        return False


def _resolve_exec_device(module: nn.Module, input_ids: Any, embeds: Any, mm) -> torch.device:
    if isinstance(embeds, torch.Tensor):
        return embeds.device
    if isinstance(input_ids, torch.Tensor):
        return input_ids.device
    for p in module.parameters():
        return p.device
    return mm.get_torch_device()


def _is_minimax_qwen3vl_instance(obj: Any) -> bool:
    """Exclude MiniMaxQwen3VL and subclasses (e.g. PH3ImageQwen3VL) owned by ComfyUI-MiniMaxH3-RDNA4."""
    return any(cls.__name__ == "MiniMaxQwen3VL" for cls in type(obj).__mro__)


def _has_param_patch_fn(val: Any) -> bool:
    """Return True if a weight/bias function or lowvram_function patch hook is attached."""
    if val is None:
        return False
    if isinstance(val, (list, tuple, set, dict)):
        return len(val) > 0
    return True


def _has_custom_child_forward(
    mod: nn.Module,
    allowed_forwards: tuple[Any, ...],
    allowed_cast_forwards: tuple[Any, ...] = (),
    allowed_conv_forwards: tuple[Any, ...] = (),
    *,
    check_hooks: bool = True,
) -> bool:
    """Return True if a module has custom forward/cast/_conv_forward overrides or hooks."""
    if (
        "forward" in mod.__dict__
        or "forward_comfy_cast_weights" in mod.__dict__
        or "_conv_forward" in mod.__dict__
    ):
        return True
    if type(mod).forward not in allowed_forwards:
        return True
    cast_fn = getattr(type(mod), "forward_comfy_cast_weights", None)
    if cast_fn is not None and cast_fn not in allowed_cast_forwards:
        return True
    if allowed_conv_forwards:
        conv_fn = getattr(type(mod), "_conv_forward", None)
        if conv_fn is not None and conv_fn not in allowed_conv_forwards:
            return True
    if check_hooks:
        if (
            getattr(mod, "_forward_pre_hooks", None)
            or getattr(mod, "_forward_hooks", None)
            or getattr(mod, "_backward_pre_hooks", None)
            or getattr(mod, "_backward_hooks", None)
        ):
            return True
        if (
            getattr(nn.modules.module, "_global_forward_pre_hooks", None)
            or getattr(nn.modules.module, "_global_forward_hooks", None)
            or getattr(nn.modules.module, "_global_backward_pre_hooks", None)
            or getattr(nn.modules.module, "_global_backward_hooks", None)
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Exact Strip/Tile Conv2d (dual-clamped [0, H] x [0, W] + thread-local ROCm MIOpen bypass)
# ---------------------------------------------------------------------------

_ROCM_MIOPEN_BYPASS_TLS = threading.local()
_STRIP_BUDGET_TLS = threading.local()


@contextlib.contextmanager
def rocm_miopen_bypass(enabled: bool = True):
    """Strictly thread-local ROCm MIOpen bypass for scoped WanVAE convolutions.

    Never mutates process-wide `torch.backends.cudnn.enabled`, so concurrent untagged
    threads remain 100% unaffected.
    """
    if not enabled or getattr(torch.version, "hip", None) is None:
        yield
        return
    depth = getattr(_ROCM_MIOPEN_BYPASS_TLS, "depth", 0)
    _ROCM_MIOPEN_BYPASS_TLS.depth = depth + 1
    try:
        yield
    finally:
        _ROCM_MIOPEN_BYPASS_TLS.depth = depth


def _in_rocm_miopen_bypass() -> bool:
    return getattr(_ROCM_MIOPEN_BYPASS_TLS, "depth", 0) > 0


def _conv2d_backend(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
) -> torch.Tensor:
    """Dispatch Conv2d via thread-local ATen non-MIOpen im2col+GEMM on ROCm HIP when scoped.

    Handles standard, grouped (`groups > 1`), dilated, autocast, and autograd-enabled tensors
    without ever mutating process-wide `torch.backends.cudnn.enabled`.
    """
    if (
        _in_rocm_miopen_bypass()
        and x.device.type == "cuda"
        and getattr(torch.version, "hip", None) is not None
        and groups >= 1
    ):
        if torch.is_autocast_enabled("cuda"):
            ac_dt = torch.get_autocast_dtype("cuda")
            # Match native PyTorch CUDA autocast: ONLY downcast float32/float16/bfloat16 (NEVER float64!).
            if (
                x.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and w.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and (b is None or b.dtype in (torch.float32, torch.float16, torch.bfloat16))
            ):
                x_c = x.to(ac_dt)
                w_c = w.to(ac_dt)
                b_c = b.to(ac_dt) if b is not None else None
            else:
                x_c, w_c, b_c = x, w, b
        else:
            x_c, w_c, b_c = x, w, b

        if x_c.dtype == w_c.dtype and (b_c is None or b_c.dtype == x_c.dtype):
            kh, kw = int(w_c.shape[2]), int(w_c.shape[3])
            slow_fn = (
                getattr(torch.ops.aten, "_slow_conv2d_forward", None)
                if dilation == (1, 1)
                else getattr(torch.ops.aten, "slow_conv_dilated2d", None)
            )
            if slow_fn is not None:
                def _run_group(xg: torch.Tensor, wg: torch.Tensor, bg: torch.Tensor | None) -> torch.Tensor:
                    xc = xg.contiguous()
                    wc = wg.contiguous()
                    bc = bg.contiguous() if bg is not None else None
                    if dilation == (1, 1):
                        return slow_fn(xc, wc, (kh, kw), bc, stride, padding)
                    return slow_fn(xc, wc, (kh, kw), bc, stride, padding, dilation)

                if groups == 1:
                    return _run_group(x_c, w_c, b_c)
                if x_c.shape[1] % groups == 0 and w_c.shape[0] % groups == 0:
                    xs = x_c.chunk(groups, dim=1)
                    ws = w_c.chunk(groups, dim=0)
                    bs = b_c.chunk(groups, dim=0) if b_c is not None else (None,) * groups
                    return torch.cat([_run_group(xi, wi, bi) for xi, wi, bi in zip(xs, ws, bs)], dim=1)

    return F.conv2d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups)


def exact_strip_conv2d(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (0, 0),
    dilation: tuple[int, int] = (1, 1),
    groups: int = 1,
    max_im2col_bytes: int = 128 * 1024 * 1024,
    force_strip_h: int | None = None,
) -> torch.Tensor:
    """Algebraically exact Conv2d honoring `max_im2col_bytes` via 1D strips or 2D tiles.

    Uses fast 1D horizontal strips whenever a full-width strip fits inside `max_im2col_bytes`,
    and automatically falls back to exact 2D `(H, W)` tiling (including when `force_strip_h`
    is set) whenever a full-width strip would exceed the budget. Preserves autograd edges even
    on fully zero-padded tiles and allocates output lazily to match autocast dtype identically.
    """
    B, Cin, H, W = x.shape
    Cout, _, kh, kw = w.shape
    sh, sw = int(stride[0]), int(stride[1])
    ph, pw = int(padding[0]), int(padding[1])
    dh, dw = int(dilation[0]), int(dilation[1])

    eff_kh = (kh - 1) * dh + 1
    eff_kw = (kw - 1) * dw + 1
    H_out = (H + 2 * ph - eff_kh) // sh + 1
    W_out = (W + 2 * pw - eff_kw) // sw + 1

    if H_out <= 0 or W_out <= 0:
        return _conv2d_backend(x, w, b, (sh, sw), (ph, pw), (dh, dw), groups)

    bytes_per_out_px = max(1, B * Cin * kh * kw * x.element_size())
    im2col_bytes = bytes_per_out_px * H_out * W_out
    if force_strip_h is None and (im2col_bytes <= max_im2col_bytes or (H_out <= 1 and W_out <= 1)):
        return _conv2d_backend(x, w, b, (sh, sw), (ph, pw), (dh, dw), groups)

    if force_strip_h is not None:
        max_h_for_budget = max(1, max_im2col_bytes // bytes_per_out_px)
        strip_h = max(1, min(H_out, int(force_strip_h), max_h_for_budget))
        bytes_per_col_in_strip = bytes_per_out_px * strip_h
        if bytes_per_col_in_strip * W_out > max_im2col_bytes and W_out > 1:
            strip_w = max(1, min(W_out, max_im2col_bytes // bytes_per_col_in_strip))
        else:
            strip_w = W_out
    else:
        bytes_per_row = bytes_per_out_px * W_out
        if bytes_per_row <= max_im2col_bytes:
            strip_h = max(1, min(H_out, max_im2col_bytes // bytes_per_row))
            strip_w = W_out
        else:
            strip_h = 1
            strip_w = max(1, min(W_out, max_im2col_bytes // bytes_per_out_px))

    if strip_h >= H_out and strip_w >= W_out:
        return _conv2d_backend(x, w, b, (sh, sw), (ph, pw), (dh, dw), groups)

    out: torch.Tensor | None = None
    if strip_w >= W_out:
        for ho0 in range(0, H_out, strip_h):
            ho1 = min(H_out, ho0 + strip_h)
            hi0 = ho0 * sh - ph
            hi1 = (ho1 - 1) * sh + eff_kh - ph
            req_h = hi1 - hi0

            src0 = max(0, min(H, hi0))
            src1 = max(0, min(H, hi1))
            if src1 <= src0:
                # Pad an empty slice of `x` so autograd preserves `x.grad = 0` (not `None`).
                xi = F.pad(x[:, :, 0:0, :], (0, 0, 0, req_h))
            else:
                pad_top = src0 - hi0
                pad_bot = hi1 - src1
                xi = x[:, :, src0:src1, :]
                if pad_top or pad_bot:
                    xi = F.pad(xi, (0, 0, pad_top, pad_bot))

            y = _conv2d_backend(xi, w, b, (sh, sw), (0, pw), (dh, dw), groups)
            if out is None:
                out = torch.empty((B, Cout, H_out, W_out), device=y.device, dtype=y.dtype)
            out[:, :, ho0:ho1, :] = y
    else:
        for ho0 in range(0, H_out, strip_h):
            ho1 = min(H_out, ho0 + strip_h)
            hi0 = ho0 * sh - ph
            hi1 = (ho1 - 1) * sh + eff_kh - ph
            req_h = hi1 - hi0
            src_h0 = max(0, min(H, hi0))
            src_h1 = max(0, min(H, hi1))
            pad_top = src_h0 - hi0
            pad_bot = hi1 - src_h1

            for wo0 in range(0, W_out, strip_w):
                wo1 = min(W_out, wo0 + strip_w)
                wi0 = wo0 * sw - pw
                wi1 = (wo1 - 1) * sw + eff_kw - pw
                req_w = wi1 - wi0
                src_w0 = max(0, min(W, wi0))
                src_w1 = max(0, min(W, wi1))

                if src_h1 <= src_h0 or src_w1 <= src_w0:
                    # Pad an empty slice of `x` so autograd preserves `x.grad = 0` (not `None`).
                    xi = F.pad(x[:, :, 0:0, 0:0], (0, req_w, 0, req_h))
                else:
                    pad_left = src_w0 - wi0
                    pad_right = wi1 - src_w1
                    xi = x[:, :, src_h0:src_h1, src_w0:src_w1]
                    if pad_top or pad_bot or pad_left or pad_right:
                        xi = F.pad(xi, (pad_left, pad_right, pad_top, pad_bot))

                y = _conv2d_backend(xi, w, b, (sh, sw), (0, 0), (dh, dw), groups)
                if out is None:
                    out = torch.empty((B, Cout, H_out, W_out), device=y.device, dtype=y.dtype)
                out[:, :, ho0:ho1, wo0:wo1] = y

    assert out is not None
    return out


# ---------------------------------------------------------------------------
# 2. Thread-Local Strip-Budget Context
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _scoped_wan_strip_elems(target_elems: int | None):
    """Thread-local strip-element budget override (NEVER mutates global `vae2_2.STRIP_ELEMS`)."""
    if target_elems is None:
        yield
        return
    stack = getattr(_STRIP_BUDGET_TLS, "stack", None)
    if stack is None:
        stack = []
        _STRIP_BUDGET_TLS.stack = stack
    stack.append(int(target_elems))
    try:
        yield
    finally:
        stack.pop()


def _current_thread_strip_budget() -> int | None:
    stack = getattr(_STRIP_BUDGET_TLS, "stack", None)
    return stack[-1] if stack else None


def _run_strip_with_budget(fn, x: torch.Tensor, max_elems: int, scale: int = 1, halo: int = 1, out: torch.Tensor | None = None):
    """Apply `fn` along height (`dim=-2`) in halo-overlapped strips bounded by `max_elems`."""
    total_scaled = x.numel() * scale * scale
    n_strips = (total_scaled + max_elems - 1) // max_elems
    if n_strips <= 1 and out is None:
        return fn(x)
    accumulate = out is not None
    h_in = x.shape[-2]
    step = max(1, (h_in + n_strips - 1) // n_strips)
    for row0 in range(0, h_in, step):
        row1 = min(h_in, row0 + step)
        src0 = max(0, row0 - halo)
        src1 = min(h_in, row1 + halo)
        chunk_out = fn(x.narrow(-2, src0, src1 - src0))
        valid = chunk_out.narrow(-2, (row0 - src0) * scale, (row1 - row0) * scale)
        if out is None:
            out = valid.new_empty(*valid.shape[:-2], h_in * scale, valid.shape[-1])
        target = out.narrow(-2, row0 * scale, (row1 - row0) * scale)
        if accumulate:
            target.add_(valid)
        else:
            target.copy_(valid)
    return out


# ---------------------------------------------------------------------------
# 3. Call-local Vision Feature Cache & Scoped Vision BF16 Thread-Local Guard
# ---------------------------------------------------------------------------

_VISION_CACHE_TLS = threading.local()
_VISION_BF16_SCOPE_TLS = threading.local()


@contextlib.contextmanager
def call_local_vision_cache():
    """Enable a strictly call-local cache for Qwen3VL.preprocess_embed within one node call."""
    stack = getattr(_VISION_CACHE_TLS, "stack", None)
    if stack is None:
        stack = []
        _VISION_CACHE_TLS.stack = stack
    cache: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    stack.append(cache)
    try:
        yield cache
    finally:
        stack.pop()
        cache.clear()


def _active_vision_cache() -> dict[tuple[Any, ...], tuple[Any, ...]] | None:
    stack = getattr(_VISION_CACHE_TLS, "stack", None)
    return stack[-1] if stack else None


@contextlib.contextmanager
def _qwen21_vision_bf16_scope():
    """Mark the current thread as executing non-MiniMax Qwen3VL vision preprocessing."""
    depth = getattr(_VISION_BF16_SCOPE_TLS, "depth", 0)
    _VISION_BF16_SCOPE_TLS.depth = depth + 1
    try:
        yield
    finally:
        _VISION_BF16_SCOPE_TLS.depth = depth


def _in_qwen21_vision_bf16_scope() -> bool:
    return getattr(_VISION_BF16_SCOPE_TLS, "depth", 0) > 0


def _vision_cache_key(
    visual_mod: nn.Module,
    img_tensor: torch.Tensor,
    device: torch.device | str,
) -> tuple[Any, ...] | None:
    """Build a content-addressed cache key for CPU image tensors, bypassing non-CPU tensors."""
    if img_tensor.device.type != "cpu":
        return None
    return (
        id(visual_mod),
        tuple(int(d) for d in img_tensor.shape),
        img_tensor.dtype,
        _cpu_tensor_blake2b(img_tensor),
        str(torch.device(device)),
    )


def _clip_has_active_hook_schedule(clip: Any) -> bool:
    """Return True if `clip` has scheduled/forced hooks that can change weights across keyframes."""
    if clip is None:
        return False
    patcher = getattr(clip, "patcher", None)
    if getattr(patcher, "forced_hooks", None) is not None:
        return True
    if getattr(clip, "use_clip_schedule", False):
        return True
    return False


def _discover_text_encode_qwen21_classes(nodes_qwen_mod) -> list[type]:
    """Return all unique `TextEncodeQwenImage21` class objects loaded in this process.

    ComfyUI's `init_builtin_extra_nodes()` loads `comfy_extras/nodes_qwen.py` via spec under
    `nodes_qwen` (populating `nodes.NODE_CLASS_MAPPINGS["TextEncodeQwenImage21"]`), which is a
    distinct module/class object from `import comfy_extras.nodes_qwen`. Wrapping all unique
    objects ensures both live ComfyUI execution and direct script imports get deduplication.
    """
    found: list[type] = []
    seen: set[int] = set()

    def _add(cls_obj: Any) -> None:
        if isinstance(cls_obj, type) and "execute" in cls_obj.__dict__ and id(cls_obj) not in seen:
            seen.add(id(cls_obj))
            found.append(cls_obj)

    _add(getattr(nodes_qwen_mod, "TextEncodeQwenImage21", None))
    for mod_name in ("nodes", "nodes_qwen"):
        m = sys.modules.get(mod_name)
        if m is None:
            continue
        if mod_name == "nodes":
            _add(getattr(m, "NODE_CLASS_MAPPINGS", {}).get("TextEncodeQwenImage21"))
        else:
            _add(getattr(m, "TextEncodeQwenImage21", None))
    return found


# ---------------------------------------------------------------------------
# 4. Per-model Lock Registry & Scoped Qwen Image 2.1 WanVAE Patching
# ---------------------------------------------------------------------------

_MODEL_LOCKS_GUARD = threading.Lock()
_MODEL_LOCKS: "weakref.WeakKeyDictionary[nn.Module, threading.RLock]" = weakref.WeakKeyDictionary()
_FALLBACK_MODEL_LOCK = threading.RLock()


def _get_model_rlock(model: nn.Module) -> threading.RLock:
    with _MODEL_LOCKS_GUARD:
        try:
            lock = _MODEL_LOCKS.get(model)
            if lock is None:
                lock = threading.RLock()
                _MODEL_LOCKS[model] = lock
            return lock
        except TypeError:
            return _FALLBACK_MODEL_LOCK


def _get_minimax_encoder_lock_getter() -> tuple[type | None, Any]:
    """Return `(MiniMaxQwen3VL, _get_encoder_lock)` when ComfyUI-MiniMaxH3-RDNA4 is active."""
    try:
        import functools
        import comfy.text_encoders.minimax as minimax_te
        mm_cls = getattr(minimax_te, "MiniMaxQwen3VL", None)
        mm_fwd = getattr(mm_cls, "forward", None)
        if mm_cls is None or mm_fwd is None:
            return None, None
        # Walk __wrapped__ chains, functools.partial objects, and closure cells so later
        # decorators (even ones whose own module defines an unrelated `_get_encoder_lock` or
        # uses `functools.partial`) always resolve the true inner ComfyUI-MiniMaxH3-RDNA4 getter.
        queue: list[Any] = [mm_fwd]
        seen: set[int] = set()
        fallback_getter = None
        while queue and len(seen) < 128:
            fn = queue.pop(0)
            if id(fn) in seen:
                continue
            seen.add(id(fn))

            if isinstance(fn, functools.partial):
                if callable(fn.func) and id(fn.func) not in seen:
                    queue.append(fn.func)
                for a in fn.args:
                    if callable(a) and id(a) not in seen:
                        queue.append(a)
                if fn.keywords:
                    for v in fn.keywords.values():
                        if callable(v) and id(v) not in seen:
                            queue.append(v)
                continue

            wrapped = getattr(fn, "__wrapped__", None)
            if wrapped is not None and id(wrapped) not in seen:
                # Visit inner __wrapped__ BEFORE trusting an outer functools.wraps decorator!
                queue.insert(0, wrapped)

            for cell in getattr(fn, "__closure__", None) or ():
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                if callable(val) and id(val) not in seen:
                    queue.append(val)

            globs = getattr(fn, "__globals__", None)
            if isinstance(globs, dict) and getattr(fn, "_minimax_rdna4_patched", False) and wrapped is None:
                getter = globs.get("_get_encoder_lock")
                if callable(getter):
                    if isinstance(globs.get("_ENCODER_LOCKS"), weakref.WeakKeyDictionary):
                        return mm_cls, getter
                    if fallback_getter is None:
                        fallback_getter = getter
        if fallback_getter is not None:
            return mm_cls, fallback_getter
    except Exception:
        pass
    return None, None


def _get_effective_qwen3vl_lock(mod: nn.Module) -> threading.RLock:
    """Return the unified per-encoder RLock shared across encode and `use_quantized_matmul`.

    Matches `ComfyUI-MiniMaxH3-RDNA4`'s exact-class `type(self) is MiniMaxQwen3VL` guard:
    - Exact `MiniMaxQwen3VL` when MiniMax plugin is active -> MiniMax's `_get_encoder_lock(mod)`.
    - `Qwen3VL`, `PH3ImageQwen3VL`, and `MiniMaxQwen3VL` without MiniMax plugin -> `_get_model_rlock(mod)`.
    """
    mm_cls, mm_lock_getter = _get_minimax_encoder_lock_getter()
    if mm_cls is not None and type(mod) is mm_cls and mm_lock_getter is not None:
        return mm_lock_getter(mod)
    return _get_model_rlock(mod)


def _collect_qwen3vl_serialization_locks(model: nn.Module, qwen_cls: type) -> list[threading.RLock]:
    """Collect deduplicated per-encoder locks for Qwen3VL, MiniMaxQwen3VL, and PH3ImageQwen3VL."""
    pairs: list[tuple[int, threading.RLock]] = []
    seen_lock_ids: set[int] = set()
    for m in model.modules():
        if not isinstance(m, qwen_cls):
            continue
        lk = _get_effective_qwen3vl_lock(m)
        if id(lk) not in seen_lock_ids:
            seen_lock_ids.add(id(lk))
            pairs.append((id(m), lk))
    pairs.sort(key=lambda item: item[0])
    return [lk for _, lk in pairs]


def compute_wan_vae_memory_used_decode(shape: tuple[int, ...], dtype: torch.dtype, dtype_size_fn) -> int:
    """Per-image peak decode VRAM estimate for 4D Qwen Image 2.1 WanVAE latents.

    Matches ComfyUI's `VAE.memory_used_decode` contract (per-sample footprint so `decode()`
    can divide free VRAM by this value to choose chunk batch size). Returns 0 for non-4D shapes.
    """
    if len(shape) != 4:
        return 0
    _, _, h, w = shape
    ds = int(dtype_size_fn(dtype))
    return int(950 * h * w * 256 * ds)


def _is_qwen21_image_vae(vae: Any, wv22_mod) -> bool:
    """Detect Qwen Image 2.1's 4D image WanVAE strictly (excluding Wan 2.2 Video & non-Wan VAEs)."""
    fsm = getattr(vae, "first_stage_model", None)
    if not isinstance(fsm, wv22_mod.WanVAE):
        return False
    return (
        getattr(vae, "latent_dim", None) == 2
        and getattr(vae, "latent_channels", None) == 64
        and getattr(fsm, "patch_size", None) == 1
    )


def _patched_conv2d_forward(self: nn.Conv2d, input: torch.Tensor) -> torch.Tensor:
    """Deep-copy-safe bound method for Qwen 2.1 WanVAE 2D Resample convolutions."""
    import comfy.ops as comfy_ops

    orig_unbound = getattr(self, "_qwen21_rdna4_orig_conv2d_fwd", None)

    def _call_orig() -> torch.Tensor:
        if orig_unbound is not None:
            return orig_unbound(self, input)
        return type(self).forward(self, input)

    cfg_now = _ACTIVE_CFG
    strip_on = cfg_now.enable_wan_vae_conv2d_strip
    miopen_bypass_on = cfg_now.enable_wan_vae_rocm_cudnn_guard and _in_rocm_miopen_bypass()
    if (
        (not strip_on and not miopen_bypass_on)
        or not _is_live_enabled("QWEN21_RDNA4_DISABLE_VAE")
        or input.ndim != 4
        or not isinstance(self.padding, tuple)
        or not all(isinstance(p, int) for p in self.padding)
        or "forward_comfy_cast_weights" in self.__dict__
        or "_conv_forward" in self.__dict__
        or getattr(self, "padding_mode", "zeros") != "zeros"
        or isinstance(getattr(self, "weight", None), QuantizedTensor)
    ):
        return _call_orig()

    comfy_ops.run_every_op()
    explicit_limit = getattr(self, "_qwen21_rdna4_max_im2col_bytes", None)
    limit_bytes = explicit_limit if explicit_limit is not None else cfg_now.strip_conv2d_max_im2col_bytes

    def _run_conv(w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
        if strip_on:
            return exact_strip_conv2d(
                input,
                w,
                b,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups,
                max_im2col_bytes=limit_bytes,
            )
        return _conv2d_backend(
            input,
            w,
            b,
            stride=(int(self.stride[0]), int(self.stride[1])),
            padding=(int(self.padding[0]), int(self.padding[1])),
            dilation=(int(self.dilation[0]), int(self.dilation[1])),
            groups=self.groups,
        )

    if isinstance(self, comfy_ops.CastWeightBiasOp):
        with comfy_ops.CastBiasWeightContext(self, input, offloadable=True) as (w, b):
            if isinstance(w, QuantizedTensor) or w.device.type == "meta":
                return _call_orig()
            return _run_conv(w, b)
    w, b = self.weight, self.bias
    if isinstance(w, QuantizedTensor) or w.device.type == "meta":
        return _call_orig()
    return _run_conv(w, b)


def patch_wan_vae_instance(vae, max_im2col_bytes: int | None = None) -> bool:
    """Tag a Qwen Image 2.1 WanVAE instance and wrap its 2D Resample convs + decode estimator.

    Strictly validates `_is_qwen21_image_vae(vae)` before modifying anything; returns False
    without side effects for Wan 2.2 Video VAEs, Wan 2.1 VAEs, and non-Wan VAEs.
    Updating `max_im2col_bytes` on an already-patched VAE propagates cleanly to its wrapped convs.
    """
    import comfy.ldm.wan.vae2_2 as wv22
    import comfy.model_management as mm
    import comfy.ops as comfy_ops

    if not _is_qwen21_image_vae(vae, wv22):
        return False

    allowed_conv2d_fwds = (
        nn.Conv2d.forward,
        comfy_ops.disable_weight_init.Conv2d.forward,
        comfy_ops.manual_cast.Conv2d.forward,
    )
    allowed_conv2d_cast_fwds = (
        comfy_ops.disable_weight_init.Conv2d.forward_comfy_cast_weights,
        comfy_ops.manual_cast.Conv2d.forward_comfy_cast_weights,
    )
    allowed_conv2d_inner = (
        nn.Conv2d._conv_forward,
        comfy_ops.disable_weight_init.Conv2d._conv_forward,
        comfy_ops.manual_cast.Conv2d._conv_forward,
    )

    fsm = vae.first_stage_model
    fsm._qwen21_rdna4_target = True
    for mod in fsm.modules():
        if isinstance(mod, (wv22.CausalConv3d, wv22.Decoder3d)):
            mod._qwen21_rdna4_target = True

        if isinstance(mod, nn.Conv2d):
            if getattr(mod, "_qwen21_rdna4_strip_patched", False):
                if max_im2col_bytes is not None:
                    mod._qwen21_rdna4_max_im2col_bytes = int(max_im2col_bytes)
                continue
            # Preserve any Conv2d subclass or instance override untouched (hooks still run via __call__).
            if _has_custom_child_forward(
                mod,
                allowed_conv2d_fwds,
                allowed_conv2d_cast_fwds,
                allowed_conv2d_inner,
                check_hooks=False,
            ):
                continue
            # Bind via types.MethodType (no closed-over `mod` reference -> copy.deepcopy safe!)
            mod._qwen21_rdna4_orig_conv2d_fwd = type(mod).forward
            mod._qwen21_rdna4_max_im2col_bytes = None if max_im2col_bytes is None else int(max_im2col_bytes)
            mod.forward = types.MethodType(_patched_conv2d_forward, mod)
            mod._qwen21_rdna4_strip_patched = True

    if not getattr(vae, "_qwen21_rdna4_mem_dec_patched", False) and hasattr(vae, "memory_used_decode"):
        orig_mem_dec = vae.memory_used_decode

        def _fixed_mem_dec(shape, dtype):
            if not _ACTIVE_CFG.enable_wan_vae_conv2d_strip or not _is_live_enabled("QWEN21_RDNA4_DISABLE_VAE"):
                return orig_mem_dec(shape, dtype)
            est = compute_wan_vae_memory_used_decode(tuple(shape), dtype, mm.dtype_size)
            return max(orig_mem_dec(shape, dtype), est) if est > 0 else orig_mem_dec(shape, dtype)

        vae.memory_used_decode = _fixed_mem_dec
        vae._qwen21_rdna4_mem_dec_patched = True

    return True


# ---------------------------------------------------------------------------
# 5. Atomic Programmatic Hook Installer & Custom-Node Startup Entrypoint
# ---------------------------------------------------------------------------

def _sync_config_from_opt(cfg: Qwen21OptConfig, native_int8_fmts: tuple[str, ...] | None = None) -> None:
    """Keep `_CONFIG` (read by `get_hook_state()`) synchronized with programmatic installs."""
    global _CONFIG
    any_vae = (
        cfg.enable_wan_vae_conv2d_strip
        or cfg.enable_wan_vae_head_strip
        or cfg.enable_wan_vae_rocm_cudnn_guard
    )
    any_on = (
        cfg.enable_vision_patch_linear
        or cfg.enable_vision_bf16
        or cfg.enable_vision_call_dedup
        or cfg.enable_qwen3vl_quantized_mm
        or any_vae
    )
    fmts = _CONFIG.native_int8_formats if native_int8_fmts is None else native_int8_fmts
    _CONFIG = HookConfig(
        installed=any_on,
        enabled=any_on,
        vision_patch_linear=cfg.enable_vision_patch_linear,
        vision_bf16=cfg.enable_vision_bf16,
        vision_call_dedup=cfg.enable_vision_call_dedup,
        qwen3vl_quantized_mm=cfg.enable_qwen3vl_quantized_mm,
        wan_vae_opt=any_vae,
        max_im2col_mb=max(1, int(cfg.strip_conv2d_max_im2col_bytes // (1024 * 1024))),
        wan_strip_elems=cfg.wan_strip_elems,
        native_int8_formats=fmts,
        reason="active" if any_on else "disabled_programmatically",
    )


def install_qwen21_rdna4_optimizations(
    config: Qwen21OptConfig | None = None,
    *,
    _native_int8_formats: tuple[str, ...] | None = None,
) -> dict[str, bool]:
    """Atomically install verified Qwen-Image-2.1 optimizations into a live ComfyUI process.

    Serialized under `_LOCK`. Preflights all required upstream attributes before mutating
    anything, rolls back completely on failure, and synchronizes `get_hook_state()`.
    """
    global _ACTIVE_CFG, _CONFIG

    with _LOCK:
        import comfy.ldm.wan.vae2_2 as wv22
        import comfy.model_management as mm
        import comfy.ops as comfy_ops
        import comfy.sd as comfy_sd
        import comfy.text_encoders.qwen35 as q35
        import comfy.text_encoders.qwen3vl as q3vl
        import comfy_extras.nodes_qwen as nodes_qwen

        ph3_cls = None
        try:
            import comfy.text_encoders.minimax as minimax_te
            cand_ph3 = getattr(minimax_te, "PH3ImageQwen3VL", None)
            if isinstance(cand_ph3, type) and "forward" in cand_ph3.__dict__:
                ph3_cls = cand_ph3
        except Exception:
            ph3_cls = None

        cfg = replace(config) if config is not None else Qwen21OptConfig()

        # Preflight ALL required upstream targets before mutating a single attribute.
        pe_cls = q35.Qwen35VisionPatchEmbed
        vis_cls = q35.Qwen35VisionModel
        qwen_cls = q3vl.Qwen3VL
        te_classes = _discover_text_encode_qwen21_classes(nodes_qwen)
        if not te_classes:
            raise AttributeError("TextEncodeQwenImage21 class not found")

        _ = pe_cls.__dict__["forward"]
        _ = vis_cls.__dict__["forward"]
        _ = qwen_cls.__dict__["preprocess_embed"]
        _ = qwen_cls.__dict__["forward"]
        for te_cls in te_classes:
            _ = te_cls.__dict__["execute"]
        _ = wv22.CausalConv3d.__dict__["forward"]
        _ = wv22.Decoder3d.__dict__["forward"]
        _ = wv22.WanVAE.__dict__["decode"]
        _ = wv22.WanVAE.__dict__["encode"]
        _ = wv22.STRIP_ELEMS
        _ = wv22.strip_apply
        _ = comfy_sd.VAE.__dict__["__init__"]
        _ = comfy_ops.use_quantized_matmul

        hook_targets: dict[Any, tuple[Any, str]] = {
            "pe_forward": (pe_cls, "forward"),
            "vis_forward": (vis_cls, "forward"),
            "qwen_preprocess_embed": (qwen_cls, "preprocess_embed"),
            "qwen_forward": (qwen_cls, "forward"),
            "ops_use_quantized_matmul": (comfy_ops, "use_quantized_matmul"),
            "cc3d_forward": (wv22.CausalConv3d, "forward"),
            "dec3d_forward": (wv22.Decoder3d, "forward"),
            "wan_decode": (wv22.WanVAE, "decode"),
            "wan_encode": (wv22.WanVAE, "encode"),
            "wan_strip_apply": (wv22, "strip_apply"),
            "vae_init": (comfy_sd.VAE, "__init__"),
        }
        if ph3_cls is not None:
            hook_targets["ph3_forward"] = (ph3_cls, "forward")
        for te_cls in te_classes:
            hook_targets[("te_execute_desc", te_cls)] = (te_cls, "execute")

        for key, (owner, attr) in hook_targets.items():
            cur_val = owner.__dict__[attr] if isinstance(owner, type) else getattr(owner, attr)
            if key not in _ORIG_HOOK_STATE:
                _ORIG_HOOK_STATE[key] = cur_val

        prev_active_cfg = _ACTIVE_CFG
        prev_public_cfg = _CONFIG
        prev_orig_state = dict(_ORIG_HOOK_STATE)
        prev_installed_wrappers = dict(_INSTALLED_WRAPPERS)
        written_by_call: dict[Any, tuple[Any, str, Any, Any]] = {}
        status: dict[str, bool] = {}

        def _get_cur(owner: Any, attr: str) -> Any:
            return owner.__dict__[attr] if isinstance(owner, type) else getattr(owner, attr)

        def _install_if_safe(key: Any, owner: Any, attr: str, wrapper: Any) -> None:
            cur = _get_cur(owner, attr)
            prev_ours = _INSTALLED_WRAPPERS.get(key)
            if prev_ours is None:
                # Never installed yet on this target: chain cleanly onto whatever is currently live
                # (including wrappers installed by another extension before this feature was enabled!).
                _ORIG_HOOK_STATE[key] = cur
                written_by_call[key] = (owner, attr, cur, wrapper)
                _INSTALLED_WRAPPERS[key] = wrapper
                setattr(owner, attr, wrapper)
            elif cur is _ORIG_HOOK_STATE[key] or cur is prev_ours:
                written_by_call[key] = (owner, attr, cur, wrapper)
                _INSTALLED_WRAPPERS[key] = wrapper
                setattr(owner, attr, wrapper)

        def _restore_if_safe(key: Any, owner: Any, attr: str) -> None:
            cur = _get_cur(owner, attr)
            prev_ours = _INSTALLED_WRAPPERS.get(key)
            if prev_ours is not None and cur is prev_ours:
                target_val = _ORIG_HOOK_STATE[key]
                written_by_call[key] = (owner, attr, cur, target_val)
                _INSTALLED_WRAPPERS.pop(key, None)
                setattr(owner, attr, target_val)

        allowed_conv3d_fwds = (
            nn.Conv3d.forward,
            comfy_ops.disable_weight_init.Conv3d.forward,
            comfy_ops.manual_cast.Conv3d.forward,
        )
        allowed_conv3d_cast_fwds = (
            comfy_ops.disable_weight_init.Conv3d.forward_comfy_cast_weights,
            comfy_ops.manual_cast.Conv3d.forward_comfy_cast_weights,
        )
        allowed_conv3d_inner = (
            nn.Conv3d._conv_forward,
            comfy_ops.disable_weight_init.Conv3d._conv_forward,
            comfy_ops.manual_cast.Conv3d._conv_forward,
        )

        try:
            # ------------------------------------------------------------------
            # Hook 1: Qwen35VisionPatchEmbed Conv3d -> F.linear
            # ------------------------------------------------------------------
            if cfg.enable_vision_patch_linear:
                def _fast_patch_embed(self, x: torch.Tensor) -> torch.Tensor:
                    orig_pe_fwd = _ORIG_HOOK_STATE["pe_forward"]
                    if (
                        not _ACTIVE_CFG.enable_vision_patch_linear
                        or not _is_live_enabled("QWEN21_RDNA4_DISABLE_VISION_PATCH")
                        or getattr(orig_pe_fwd, "__module__", "") != "comfy.text_encoders.qwen35"
                        or getattr(orig_pe_fwd, "__qualname__", "") != "Qwen35VisionPatchEmbed.forward"
                    ):
                        return orig_pe_fwd(self, x)
                    proj = self.proj
                    expected_k = (self.temporal_patch_size, self.patch_size, self.patch_size)
                    if (
                        _has_custom_child_forward(
                            proj,
                            allowed_conv3d_fwds,
                            allowed_conv3d_cast_fwds,
                            allowed_conv3d_inner,
                        )
                        or tuple(proj.kernel_size) != expected_k
                        or tuple(proj.stride) != expected_k
                        or tuple(proj.padding) != (0, 0, 0)
                        or tuple(proj.dilation) != (1, 1, 1)
                        or proj.groups != 1
                        or getattr(proj, "padding_mode", "zeros") != "zeros"
                        or isinstance(getattr(proj, "weight", None), QuantizedTensor)
                    ):
                        return orig_pe_fwd(self, x)

                    comfy_ops.run_every_op()
                    x_5d = x.view(-1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size)
                    in_features = self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
                    if isinstance(proj, comfy_ops.CastWeightBiasOp):
                        with comfy_ops.CastBiasWeightContext(proj, x_5d, offloadable=True) as (w, b):
                            if isinstance(w, QuantizedTensor) or w.device.type == "meta":
                                return orig_pe_fwd(self, x)
                            return F.linear(x_5d.reshape(-1, in_features), w.reshape(self.embed_dim, in_features), b)
                    w, b = proj.weight, proj.bias
                    if isinstance(w, QuantizedTensor) or w.device.type == "meta":
                        return orig_pe_fwd(self, x)
                    return F.linear(x_5d.reshape(-1, in_features), w.reshape(self.embed_dim, in_features), b)

                _install_if_safe("pe_forward", pe_cls, "forward", _fast_patch_embed)
                status["vision_patch_linear"] = True
            else:
                _restore_if_safe("pe_forward", pe_cls, "forward")
                status["vision_patch_linear"] = False

            # ------------------------------------------------------------------
            # Hook 2: Scoped Qwen35VisionModel BF16 compute
            # ------------------------------------------------------------------
            if cfg.enable_vision_bf16:
                def _fast_vis_fwd(self, x: torch.Tensor, grid_thw: torch.Tensor, *args, **kwargs):
                    orig_vis_fwd = _ORIG_HOOK_STATE["vis_forward"]
                    if (
                        _ACTIVE_CFG.enable_vision_bf16
                        and _in_qwen21_vision_bf16_scope()
                        and _is_live_enabled("QWEN21_RDNA4_DISABLE_VISION_BF16")
                        and isinstance(x, torch.Tensor)
                        and x.dtype == torch.float32
                        and _supports_bf16_device(x.device)
                    ):
                        proj_w = getattr(getattr(self.patch_embed, "proj", None), "weight", None)
                        pos_w = getattr(getattr(self, "pos_embed", None), "weight", None)
                        if (
                            isinstance(proj_w, torch.Tensor)
                            and not isinstance(proj_w, QuantizedTensor)
                            and proj_w.dtype == torch.bfloat16
                            and proj_w.device.type != "meta"
                            and isinstance(pos_w, torch.Tensor)
                            and not isinstance(pos_w, QuantizedTensor)
                            and pos_w.dtype == torch.bfloat16
                            and pos_w.device.type != "meta"
                        ):
                            x = x.to(torch.bfloat16)
                    return orig_vis_fwd(self, x, grid_thw, *args, **kwargs)

                _install_if_safe("vis_forward", vis_cls, "forward", _fast_vis_fwd)
                status["vision_bf16"] = True
            else:
                _restore_if_safe("vis_forward", vis_cls, "forward")
                status["vision_bf16"] = False

            # ------------------------------------------------------------------
            # Hook 3: Qwen3VL.preprocess_embed + ALL TextEncodeQwenImage21 classes
            # ------------------------------------------------------------------
            if cfg.enable_vision_call_dedup or cfg.enable_vision_bf16 or cfg.enable_qwen3vl_quantized_mm:
                def _scoped_preprocess_embed(self, embed: dict[str, Any], device):
                    orig_pre = _ORIG_HOOK_STATE["qwen_preprocess_embed"]
                    with _get_effective_qwen3vl_lock(self):
                        if _is_minimax_qwen3vl_instance(self):
                            return orig_pre(self, embed, device)

                        cfg_now = _ACTIVE_CFG
                        want_dedup = bool(cfg_now.enable_vision_call_dedup)
                        want_bf16 = bool(cfg_now.enable_vision_bf16)

                        def _run_pre():
                            if want_bf16:
                                with _qwen21_vision_bf16_scope():
                                    return orig_pre(self, embed, device)
                            return orig_pre(self, embed, device)

                        if want_dedup and _is_live_enabled("QWEN21_RDNA4_DISABLE_VISION_DEDUP"):
                            cache = _active_vision_cache()
                            if cache is not None and isinstance(embed, dict) and embed.get("type") == "image":
                                img_t = embed.get("data")
                                if isinstance(img_t, torch.Tensor):
                                    ck = _vision_cache_key(self.visual, img_t, device)
                                    if ck is not None:
                                        hit = cache.get(ck)
                                        if hit is not None:
                                            merged, extra = hit
                                            return merged, {"grid": extra["grid"], "deepstack": list(extra["deepstack"])}
                                        res = _run_pre()
                                        if res[0] is not None and isinstance(res[1], dict) and "deepstack" in res[1]:
                                            cache[ck] = (
                                                res[0],
                                                {"grid": res[1]["grid"], "deepstack": list(res[1]["deepstack"])},
                                            )
                                        return res
                        return _run_pre()

                _install_if_safe("qwen_preprocess_embed", qwen_cls, "preprocess_embed", _scoped_preprocess_embed)
            else:
                _restore_if_safe("qwen_preprocess_embed", qwen_cls, "preprocess_embed")

            if cfg.enable_vision_call_dedup:
                def _make_cached_te_execute(te_key):
                    @classmethod
                    def _cached_te_execute(cls, *args, **kwargs):
                        orig_desc = _ORIG_HOOK_STATE[te_key]
                        if isinstance(orig_desc, staticmethod):
                            orig_fn = orig_desc.__func__
                            call_args = args
                        elif isinstance(orig_desc, classmethod):
                            orig_fn = orig_desc.__func__
                            call_args = (cls, *args)
                        else:
                            orig_fn = orig_desc
                            call_args = (cls, *args)

                        if not _ACTIVE_CFG.enable_vision_call_dedup or not _is_live_enabled("QWEN21_RDNA4_DISABLE_VISION_DEDUP"):
                            return orig_fn(*call_args, **kwargs)
                        clip_obj = kwargs.get("clip")
                        if clip_obj is None:
                            try:
                                bound_te = inspect.signature(orig_fn).bind(*call_args, **kwargs)
                                clip_obj = bound_te.arguments.get("clip")
                            except TypeError:
                                clip_obj = None
                        if clip_obj is None:
                            # Fallback for external `(*args, **kwargs)` wrappers whose signature has no `clip` param.
                            for a in args:
                                if hasattr(a, "patcher") or hasattr(a, "use_clip_schedule"):
                                    clip_obj = a
                                    break
                        if _clip_has_active_hook_schedule(clip_obj):
                            return orig_fn(*call_args, **kwargs)
                        with call_local_vision_cache():
                            return orig_fn(*call_args, **kwargs)

                    return _cached_te_execute

                for te_cls in te_classes:
                    te_key = ("te_execute_desc", te_cls)
                    _install_if_safe(te_key, te_cls, "execute", _make_cached_te_execute(te_key))
                status["vision_call_dedup"] = True
            else:
                for te_cls in te_classes:
                    _restore_if_safe(("te_execute_desc", te_cls), te_cls, "execute")
                status["vision_call_dedup"] = False

            # ------------------------------------------------------------------
            # Hook 4: RLock-serialized Qwen3VL Quantized Matmul Unlock
            #         + Permanent Serialization Shells on Qwen3VL, PH3ImageQwen3VL,
            #           and `comfy.ops.use_quantized_matmul` (race-free disable & coexistence!)
            # ------------------------------------------------------------------
            if cfg.enable_qwen3vl_quantized_mm:
                def _fast_q_fwd(self, *args, **kwargs):
                    enc_lock = _get_effective_qwen3vl_lock(self)
                    with enc_lock:
                        with _LOCK:
                            cfg_now = _ACTIVE_CFG
                            orig_q_fwd = _ORIG_HOOK_STATE["qwen_forward"]
                        if not cfg_now.enable_qwen3vl_quantized_mm or _is_minimax_qwen3vl_instance(self):
                            return orig_q_fwd(self, *args, **kwargs)

                        bound = inspect.signature(orig_q_fwd).bind(self, *args, **kwargs)
                        input_ids = bound.arguments.get("input_ids", None)
                        embeds = bound.arguments.get("embeds", None)

                        if not _is_live_enabled("QWEN21_RDNA4_DISABLE_CLIP"):
                            return orig_q_fwd(*bound.args, **bound.kwargs)

                        dev = _resolve_exec_device(self, input_ids, embeds, mm)
                        if dev.type != "cuda" or not mm.supports_int8_compute(dev):
                            return orig_q_fwd(*bound.args, **bound.kwargs)

                        dev_disabled = comfy_ops.get_disabled_quant_formats(dev)
                        allowed = {"asym_w4a8_int8", "w6a8_int8", "int8_tensorwise"} - dev_disabled
                        if not allowed:
                            return orig_q_fwd(*bound.args, **bound.kwargs)

                        def _leaf_eligible(mod) -> bool:
                            return (
                                isinstance(mod, comfy_ops.MixedPrecisionOp)
                                and getattr(mod, "quant_format", None) in allowed
                                and mod.can_use_quantized_matmul(dev_disabled)
                                and not _has_param_patch_fn(getattr(mod, "weight_function", None))
                                and not _has_param_patch_fn(getattr(mod, "bias_function", None))
                                and not _has_param_patch_fn(getattr(mod, "weight_lowvram_function", None))
                                and not _has_param_patch_fn(getattr(mod, "bias_lowvram_function", None))
                                and not getattr(mod, "comfy_force_forward", False)
                            )

                        eligible_mods = []
                        for mod in self.modules():
                            if not _leaf_eligible(mod):
                                continue
                            grp = getattr(mod, "_combined_linear", None)
                            if grp is not None and not all(_leaf_eligible(sib) for sib in grp.linears):
                                continue
                            eligible_mods.append(mod)

                        saved = []
                        try:
                            for mod in eligible_mods:
                                had_fc = "comfy_force_cast_weights" in mod.__dict__
                                prev_fc = mod.__dict__.get("comfy_force_cast_weights", None)
                                saved.append((mod, mod._full_precision_mm, had_fc, prev_fc))
                                mod._full_precision_mm = False
                                mod.comfy_force_cast_weights = False

                            if saved and _supports_bf16_device(dev):
                                req_dtype = bound.arguments.get("dtype", None)
                                if req_dtype is None:
                                    bound.arguments["dtype"] = torch.bfloat16
                                if isinstance(embeds, torch.Tensor) and embeds.dtype == torch.float32:
                                    if req_dtype == torch.bfloat16 or cfg_now.qwen3vl_allow_fp32_embed_bf16_cast:
                                        bound.arguments["embeds"] = embeds.to(torch.bfloat16)

                            return orig_q_fwd(*bound.args, **bound.kwargs)
                        finally:
                            for mod, prev_fp, had_fc, prev_fc in reversed(saved):
                                mod._full_precision_mm = prev_fp
                                if had_fc:
                                    mod.comfy_force_cast_weights = prev_fc
                                else:
                                    mod.__dict__.pop("comfy_force_cast_weights", None)

                def _serialized_ph3_fwd(self, *args, **kwargs):
                    # Hold the per-encoder RLock across BOTH super().forward() AND text_connector()!
                    orig_ph3_fwd = _ORIG_HOOK_STATE["ph3_forward"]
                    with _get_effective_qwen3vl_lock(self):
                        return orig_ph3_fwd(self, *args, **kwargs)

                @contextlib.contextmanager
                def _serialized_use_quantized_matmul(model, device):
                    orig_uqm = _ORIG_HOOK_STATE["ops_use_quantized_matmul"]
                    locks = _collect_qwen3vl_serialization_locks(model, qwen_cls) if isinstance(model, nn.Module) else []
                    with contextlib.ExitStack() as stack:
                        for lk in locks:
                            stack.enter_context(lk)
                        with orig_uqm(model, device):
                            yield

                _install_if_safe("qwen_forward", qwen_cls, "forward", _fast_q_fwd)
                if ph3_cls is not None:
                    _install_if_safe("ph3_forward", ph3_cls, "forward", _serialized_ph3_fwd)
                _install_if_safe("ops_use_quantized_matmul", comfy_ops, "use_quantized_matmul", _serialized_use_quantized_matmul)
                status["qwen3vl_quantized_mm"] = True
            else:
                # Never unwrap already-installed Hook 4 serialization shells: keeping the lightweight
                # RLock shells live-gated on `_ACTIVE_CFG.enable_qwen3vl_quantized_mm` guarantees zero
                # races with in-flight encodes, MiniMax flag restores, PH3 text_connector, concurrent
                # generations, and wrappers installed later by other extensions!
                status["qwen3vl_quantized_mm"] = False

            # ------------------------------------------------------------------
            # Hook 5: Scoped Qwen Image 2.1 WanVAE optimizations
            # ------------------------------------------------------------------
            any_vae = (
                cfg.enable_wan_vae_conv2d_strip
                or cfg.enable_wan_vae_head_strip
                or cfg.enable_wan_vae_rocm_cudnn_guard
            )

            # Thread-local strip_apply wrapper (NEVER mutates global wv22.STRIP_ELEMS!)
            if any_vae:
                def _tls_strip_apply(fn, x, scale=1, halo=1, out=None):
                    orig_strip_apply = _ORIG_HOOK_STATE["wan_strip_apply"]
                    cfg_now = _ACTIVE_CFG
                    any_vae_now = (
                        cfg_now.enable_wan_vae_conv2d_strip
                        or cfg_now.enable_wan_vae_head_strip
                        or cfg_now.enable_wan_vae_rocm_cudnn_guard
                    )
                    budget = _current_thread_strip_budget()
                    if any_vae_now and budget is not None and _is_live_enabled("QWEN21_RDNA4_DISABLE_VAE"):
                        return _run_strip_with_budget(fn, x, budget, scale=scale, halo=halo, out=out)
                    return orig_strip_apply(fn, x, scale=scale, halo=halo, out=out)

                _install_if_safe("wan_strip_apply", wv22, "strip_apply", _tls_strip_apply)
            else:
                _restore_if_safe("wan_strip_apply", wv22, "strip_apply")

            if cfg.enable_wan_vae_conv2d_strip or cfg.enable_wan_vae_rocm_cudnn_guard:
                def _fast_cc3d(self, x, cache_x=None, cache_list=None, cache_idx=None):
                    orig_cc3d = _ORIG_HOOK_STATE["cc3d_forward"]
                    cfg_now = _ACTIVE_CFG
                    strip_on = cfg_now.enable_wan_vae_conv2d_strip
                    miopen_bypass_on = cfg_now.enable_wan_vae_rocm_cudnn_guard and _in_rocm_miopen_bypass()
                    cast_fn = getattr(type(self), "forward_comfy_cast_weights", None)
                    conv_fn = getattr(type(self), "_conv_forward", None)
                    if (
                        (not strip_on and not miopen_bypass_on)
                        or not getattr(self, "_qwen21_rdna4_target", False)
                        or not _is_live_enabled("QWEN21_RDNA4_DISABLE_VAE")
                        or not isinstance(self.padding, tuple)
                        or not all(isinstance(p, int) for p in self.padding)
                        or "forward_comfy_cast_weights" in self.__dict__
                        or "_conv_forward" in self.__dict__
                        or (cast_fn is not None and cast_fn not in allowed_conv3d_cast_fwds)
                        or (conv_fn is not None and conv_fn not in allowed_conv3d_inner)
                    ):
                        return orig_cc3d(self, x, cache_x=cache_x, cache_list=cache_list, cache_idx=cache_idx)

                    if cache_list is not None:
                        cache_x = cache_list[cache_idx]
                        cache_list[cache_idx] = None

                    if (
                        cache_x is None
                        and x.ndim == 5
                        and x.shape[2] == 1
                        and self.stride[0] == 1
                        and self.dilation[0] == 1
                        and self.padding[0] == 0
                        and getattr(self, "padding_mode", "zeros") == "zeros"
                        and not isinstance(getattr(self, "weight", None), QuantizedTensor)
                    ):
                        comfy_ops.run_every_op()
                        max_im2col = cfg_now.strip_conv2d_max_im2col_bytes

                        def _run_cc2d(w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
                            w2d = w[:, :, -1, :, :].contiguous()
                            s2d = (int(self.stride[1]), int(self.stride[2]))
                            p2d = (int(self.padding[1]), int(self.padding[2]))
                            d2d = (int(self.dilation[1]), int(self.dilation[2]))
                            if strip_on:
                                return exact_strip_conv2d(
                                    x.squeeze(2),
                                    w2d,
                                    b,
                                    stride=s2d,
                                    padding=p2d,
                                    dilation=d2d,
                                    groups=self.groups,
                                    max_im2col_bytes=max_im2col,
                                ).unsqueeze(2)
                            return _conv2d_backend(x.squeeze(2), w2d, b, s2d, p2d, d2d, self.groups).unsqueeze(2)

                        if isinstance(self, comfy_ops.CastWeightBiasOp):
                            with comfy_ops.CastBiasWeightContext(self, x, offloadable=True) as (w, b):
                                if isinstance(w, QuantizedTensor) or w.device.type == "meta":
                                    return orig_cc3d(self, x, cache_x=None)
                                return _run_cc2d(w, b)
                        w, b = self.weight, self.bias
                        if isinstance(w, QuantizedTensor) or w.device.type == "meta":
                            return orig_cc3d(self, x, cache_x=None)
                        return _run_cc2d(w, b)
                    return orig_cc3d(self, x, cache_x=cache_x)

                _install_if_safe("cc3d_forward", wv22.CausalConv3d, "forward", _fast_cc3d)
                status["wan_vae_conv2d_strip"] = bool(cfg.enable_wan_vae_conv2d_strip)
            else:
                _restore_if_safe("cc3d_forward", wv22.CausalConv3d, "forward")
                status["wan_vae_conv2d_strip"] = False

            if cfg.enable_wan_vae_head_strip:
                def _strip_head_dec_fwd(self, x, feat_cache=None, feat_idx=[0], first_chunk=False):
                    orig_dec_fwd = _ORIG_HOOK_STATE["dec3d_forward"]
                    if (
                        not _ACTIVE_CFG.enable_wan_vae_head_strip
                        or feat_cache is not None
                        or not getattr(self, "_qwen21_rdna4_target", False)
                        or not _is_live_enabled("QWEN21_RDNA4_DISABLE_VAE")
                    ):
                        return orig_dec_fwd(self, x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)
                    with _scoped_wan_strip_elems(_ACTIVE_CFG.wan_strip_elems):
                        x = self.conv1(x)
                        for layer in self.middle:
                            x = layer(x)
                        for layer in self.upsamples:
                            x = layer(x, first_chunk=first_chunk)
                        return wv22.strip_apply(self.head, x, halo=1)

                _install_if_safe("dec3d_forward", wv22.Decoder3d, "forward", _strip_head_dec_fwd)
                status["wan_vae_head_strip"] = True
            else:
                _restore_if_safe("dec3d_forward", wv22.Decoder3d, "forward")
                status["wan_vae_head_strip"] = False

            # Wrap WanVAE.decode & WanVAE.encode whenever ANY VAE hook is enabled so thread-local
            # `wan_strip_elems` stays active on both encode and decode even when ROCm MIOpen bypass is off.
            if any_vae:
                def _wrap_wan(state_key: str, arg_name: str):
                    def _wrapped(self, *args, **kwargs):
                        fn = _ORIG_HOOK_STATE[state_key]
                        cfg_now = _ACTIVE_CFG
                        any_vae_now = (
                            cfg_now.enable_wan_vae_conv2d_strip
                            or cfg_now.enable_wan_vae_head_strip
                            or cfg_now.enable_wan_vae_rocm_cudnn_guard
                        )
                        if (
                            not any_vae_now
                            or not getattr(self, "_qwen21_rdna4_target", False)
                            or not _is_live_enabled("QWEN21_RDNA4_DISABLE_VAE")
                        ):
                            return fn(self, *args, **kwargs)
                        inp = args[0] if args else kwargs.get(arg_name)
                        on_hip = (
                            isinstance(inp, torch.Tensor)
                            and inp.device.type == "cuda"
                            and getattr(torch.version, "hip", None) is not None
                        )
                        use_miopen_bypass = on_hip and cfg_now.enable_wan_vae_rocm_cudnn_guard
                        with (
                            _scoped_wan_strip_elems(cfg_now.wan_strip_elems),
                            rocm_miopen_bypass(use_miopen_bypass),
                        ):
                            if use_miopen_bypass:
                                torch.cuda.empty_cache()
                            try:
                                return fn(self, *args, **kwargs)
                            finally:
                                if use_miopen_bypass:
                                    torch.cuda.empty_cache()
                    return _wrapped

                _install_if_safe("wan_decode", wv22.WanVAE, "decode", _wrap_wan("wan_decode", "z"))
                _install_if_safe("wan_encode", wv22.WanVAE, "encode", _wrap_wan("wan_encode", "x"))
                status["wan_vae_rocm_cudnn_guard"] = bool(cfg.enable_wan_vae_rocm_cudnn_guard)
            else:
                _restore_if_safe("wan_decode", wv22.WanVAE, "decode")
                _restore_if_safe("wan_encode", wv22.WanVAE, "encode")
                status["wan_vae_rocm_cudnn_guard"] = False

            if cfg.enable_wan_vae_auto_patch and any_vae:
                def _auto_patch_vae_init(self, *args, **kwargs):
                    orig_vae_init = _ORIG_HOOK_STATE["vae_init"]
                    orig_vae_init(self, *args, **kwargs)
                    cfg_now = _ACTIVE_CFG
                    any_vae_now = (
                        cfg_now.enable_wan_vae_conv2d_strip
                        or cfg_now.enable_wan_vae_head_strip
                        or cfg_now.enable_wan_vae_rocm_cudnn_guard
                    )
                    if cfg_now.enable_wan_vae_auto_patch and any_vae_now and _is_qwen21_image_vae(self, wv22):
                        patch_wan_vae_instance(self)

                _install_if_safe("vae_init", comfy_sd.VAE, "__init__", _auto_patch_vae_init)
                status["wan_vae_auto_patch"] = True
            else:
                _restore_if_safe("vae_init", comfy_sd.VAE, "__init__")
                status["wan_vae_auto_patch"] = False

            _ACTIVE_CFG = cfg
            _sync_config_from_opt(cfg, native_int8_fmts=_native_int8_formats)
            return status
        except BaseException:
            # Roll back ONLY attributes still holding the exact value written by THIS call,
            # so any wrapper installed concurrently by another extension is never clobbered.
            for key, (owner, attr, before_val, written_val) in written_by_call.items():
                if _get_cur(owner, attr) is written_val:
                    setattr(owner, attr, before_val)
                    if key in prev_installed_wrappers:
                        _INSTALLED_WRAPPERS[key] = prev_installed_wrappers[key]
                    else:
                        _INSTALLED_WRAPPERS.pop(key, None)
                    if key in prev_orig_state:
                        _ORIG_HOOK_STATE[key] = prev_orig_state[key]
                    else:
                        _ORIG_HOOK_STATE.pop(key, None)
            _ACTIVE_CFG = prev_active_cfg
            _CONFIG = prev_public_cfg
            raise


def _log_wddm_advisory(mm, dev) -> None:
    """Emit a one-time startup advisory for 16 GB AMD GPUs on Windows WDDM."""
    if sys.platform != "win32" or dev.type != "cuda":
        return
    try:
        from comfy.cli_args import args as comfy_args
        _, total_b = torch.cuda.mem_get_info(dev)
        total_gib = total_b / (1024 ** 3)
        eff_resv = mm.extra_reserved_memory() / (1024 ** 3)
        cli_resv = getattr(comfy_args, "reserve_vram", None)
        ck_attn = bool(mm.comfy_kitchen_attention_enabled())
        if total_gib <= 16.5:
            tips = []
            if (cli_resv is None or float(cli_resv) < 3.5) and eff_resv < 3.5:
                tips.append(
                    f"--reserve-vram 4.0 (effective reserve: {eff_resv:.2f} GiB; keeps DiT+VAE below Windows WDDM ~12 GiB cliff)"
                )
            if not ck_attn:
                tips.append("--use-ck-attention (enables native RDNA 4 HIP Sage INT8 attention)")
            if tips:
                logging.info(
                    "[ComfyUI-QwenImage21-RDNA4] Recommended launch flags for 16 GB AMD GPUs on Windows: %s",
                    " | ".join(tips),
                )
    except Exception:
        pass


def install_rdna4_hooks() -> bool:
    """Idempotently install AMD ROCm / RDNA 4 hooks for Qwen-Image-2.1 on ComfyUI startup."""
    global _CONFIG
    with _LOCK:
        if _CONFIG.installed:
            return not _env_flag("QWEN21_RDNA4_DISABLE")

        max_im2col_mb = _read_int_env("QWEN21_RDNA4_MAX_IM2COL_MB", 128, 16, 512) or 128
        wan_strip_elems = _read_int_env("QWEN21_RDNA4_WAN_STRIP_ELEMS", None, 65536, 64 * 1024 * 1024)

        if _env_flag("QWEN21_RDNA4_DISABLE"):
            _CONFIG = HookConfig(
                installed=False,
                enabled=False,
                vision_patch_linear=False,
                vision_bf16=False,
                vision_call_dedup=False,
                qwen3vl_quantized_mm=False,
                wan_vae_opt=False,
                max_im2col_mb=max_im2col_mb,
                wan_strip_elems=wan_strip_elems,
                native_int8_formats=(),
                reason="disabled_by_env",
            )
            logging.info("[ComfyUI-QwenImage21-RDNA4] Disabled via QWEN21_RDNA4_DISABLE=1")
            return False

        if getattr(torch.version, "hip", None) is None:
            _CONFIG = HookConfig(
                False, False, False, False, False, False, False,
                max_im2col_mb, wan_strip_elems, (), "non_rocm_backend",
            )
            return False

        if not torch.cuda.is_available():
            _CONFIG = HookConfig(
                False, False, False, False, False, False, False,
                max_im2col_mb, wan_strip_elems, (), "no_gpu_available",
            )
            return False

        try:
            import comfy.model_management as mm
            import comfy.ops as comfy_ops
        except Exception as exc:
            _CONFIG = HookConfig(
                False, False, False, False, False, False, False,
                max_im2col_mb, wan_strip_elems, (), f"import_failed:{type(exc).__name__}",
            )
            logging.warning("[ComfyUI-QwenImage21-RDNA4] Skipped hook install (%s)", type(exc).__name__)
            return False

        dev = mm.get_torch_device()
        if dev.type != "cuda":
            _CONFIG = HookConfig(
                False, False, False, False, False, False, False,
                max_im2col_mb, wan_strip_elems, (), "non_gpu_selected_device",
            )
            logging.info("[ComfyUI-QwenImage21-RDNA4] Selected ComfyUI device is %s; GPU hooks inactive", dev)
            return False

        supports_int8 = bool(mm.supports_int8_compute(dev))
        disabled_q = (
            comfy_ops.get_disabled_quant_formats(dev)
            if supports_int8
            else {"asym_w4a8_int8", "w6a8_int8", "int8_tensorwise"}
        )
        native_int8_fmts = tuple(sorted({"asym_w4a8_int8", "w6a8_int8", "int8_tensorwise"} - disabled_q))
        can_clip_int8 = supports_int8 and bool(native_int8_fmts)

        opt_cfg = Qwen21OptConfig(
            enable_vision_patch_linear=True,
            enable_vision_bf16=True,
            enable_vision_call_dedup=True,
            enable_qwen3vl_quantized_mm=can_clip_int8,
            enable_wan_vae_conv2d_strip=True,
            enable_wan_vae_head_strip=True,
            enable_wan_vae_rocm_cudnn_guard=True,
            enable_wan_vae_auto_patch=True,
            strip_conv2d_max_im2col_bytes=max_im2col_mb * 1024 * 1024,
            wan_strip_elems=wan_strip_elems,
        )

        try:
            install_qwen21_rdna4_optimizations(opt_cfg, _native_int8_formats=native_int8_fmts)
        except Exception as exc:
            _CONFIG = HookConfig(
                False, False, False, False, False, False, False,
                max_im2col_mb, wan_strip_elems, native_int8_fmts, f"install_failed:{type(exc).__name__}",
            )
            logging.warning("[ComfyUI-QwenImage21-RDNA4] Hook install failed (%s)", type(exc).__name__)
            return False

    snap = get_hook_state()
    logging.info(
        "[ComfyUI-QwenImage21-RDNA4] Installed RDNA 4 hooks (formats=%s, vision_bf16=%s, wan_vae=%s, max_im2col=%dMB)",
        ",".join(native_int8_fmts) if native_int8_fmts else "none",
        snap["vision_bf16"],
        snap["wan_vae_opt"],
        max_im2col_mb,
    )
    _log_wddm_advisory(mm, dev)
    return True
