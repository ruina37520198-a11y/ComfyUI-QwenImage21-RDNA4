#!/usr/bin/env python3
"""Offline-fuse Qwen-Image-2.1 INT8-ConvRot DiT + Turbo LoRA (8-step or 4-step).

Key mathematical & systems improvements:
1. **Rotated-Domain Fusion** (default):
   Base quantized weights represent W_0 = (S * q_0) @ R^T, where R is the exact
   orthogonal block-diagonal Regular Hadamard transform (group_size=256, R = R^T = R^-1).
   Therefore:
       (W_0 + c * B @ A) @ R = S * q_0 + c * B @ (A @ R)
   We rotate ONLY the tiny rank-r LoRA A matrix ([64, 4096], 384x smaller than gate_up)
   using comfy_kitchen's exact Regular Hadamard basis, fuse in pure FP32, and perform ONE
   row-wise INT8 requantization (convrot=False).

2. **1-Pass Direct Streaming Safetensors Writer**:
   Preflights every tensor's exact (dtype, shape) — honoring ComfyUI's file-level
   `_quantization_metadata` precedence over per-tensor `.comfy_quant`, rejecting orphan INT8
   weights/scales without metadata, canonicalizing 1D `[out]` scales to `[out, 1]` across
   all quantized layers, preserving source `__metadata__` (including `"format": "pt"`),
   streaming contiguous little-endian payloads in 1x disk space, fsyncing file + parent dir
   (POSIX), verifying header + file size, atomically replacing the destination, and aborting
   cleanly on any exception including KeyboardInterrupt.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")


def _prepend_sys_path(path_dir: Path) -> None:
    resolved = str(path_dir.resolve())
    sys.path[:] = [p for p in sys.path if os.path.normcase(os.path.abspath(p)) != os.path.normcase(resolved)]
    sys.path.insert(0, resolved)


def _bootstrap_comfy_path(argv: list[str] | None = None) -> None:
    """Resolve ComfyUI root once before dependency imports; reject invalid explicit --comfy-root."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--comfy-root", default=None)
    ns, _ = pre.parse_known_args(sys.argv[1:] if argv is None else argv)

    if ns.comfy_root is not None:
        explicit = Path(ns.comfy_root).expanduser()
        if not (explicit / "comfy").is_dir():
            raise SystemExit(
                f"ERROR: --comfy-root does not point to a valid ComfyUI directory (missing 'comfy/' subdir): {explicit}"
            )
        _prepend_sys_path(explicit)
        return

    candidates: list[Path] = []
    env_root = os.environ.get("COMFYUI_PATH", "").strip()
    if env_root:
        candidates.append(Path(env_root).expanduser())
    here = Path(__file__).resolve()
    if len(here.parents) >= 4:
        candidates.append(here.parents[3])
    for cand in candidates:
        if (cand / "comfy").is_dir():
            _prepend_sys_path(cand)
            break


_bootstrap_comfy_path()

import safetensors
import torch
from comfy_kitchen.backends.eager.quantization import (
    quantize_int8_rowwise as _eager_quantize_int8_rowwise,
    rotate_int8_convrot_weight as _rotate_convrot_weight,
)
from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

TORCH_TO_ST_DTYPE: dict[torch.dtype, str] = {
    torch.bool: "BOOL",
    torch.complex64: "C64",
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
}
for _t_name, _st_name in (
    ("uint16", "U16"),
    ("uint32", "U32"),
    ("uint64", "U64"),
    ("float8_e4m3fnuz", "F8_E4M3FNUZ"),
    ("float8_e5m2fnuz", "F8_E5M2FNUZ"),
    ("float8_e8m0fnu", "F8_E8M0"),
    ("float4_e2m1fn_x2", "F4"),
):
    if hasattr(torch, _t_name):
        TORCH_TO_ST_DTYPE[getattr(torch, _t_name)] = _st_name

ST_DTYPE_TO_TORCH: dict[str, torch.dtype] = {v: k for k, v in TORCH_TO_ST_DTYPE.items()}

ST_DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "C64": 8,
    "F4": 1,
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "U64": 8,
    "F8_E4M3": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2": 1,
    "F8_E5M2FNUZ": 1,
    "F8_E8M0": 1,
}


def _spot_check_metrics(w_ref: torch.Tensor, w_rec: torch.Tensor) -> tuple[float, float]:
    """Overflow-safe cosine similarity and relative L2 error in max-normalized float64."""
    a = w_ref.detach().to(torch.float64).reshape(-1)
    b = w_rec.detach().to(torch.float64).reshape(-1)
    if a.numel() == 0:
        return 1.0, 0.0
    scale = max(float(a.abs().max().item()), float(b.abs().max().item()))
    if scale == 0.0:
        return 1.0, 0.0
    a = a / scale
    b = b / scale
    a_norm = float(torch.linalg.vector_norm(a).item())
    b_norm = float(torch.linalg.vector_norm(b).item())
    if a_norm == 0.0 and b_norm == 0.0:
        return 1.0, 0.0
    denom_cos = a_norm * b_norm
    cos = float(torch.dot(a, b).item() / denom_cos) if denom_cos > 0.0 else 0.0
    rel = float(torch.linalg.vector_norm(a - b).item() / max(a_norm, 1e-300))
    return max(-1.0, min(1.0, cos)), rel


def _is_power_of_four(n: int) -> bool:
    return n >= 4 and (n & (n - 1)) == 0 and ((n.bit_length() - 1) % 2 == 0)


def _decode_comfy_quant_tensor(tensor: torch.Tensor, key: str) -> dict:
    """Strictly validate 1D uint8 .comfy_quant tensor and decode UTF-8 JSON object."""
    if tensor.dtype != torch.uint8 or tensor.ndim != 1:
        raise ValueError(
            f"Invalid .comfy_quant tensor on {key}: expected 1D uint8, got shape={tuple(tensor.shape)} dtype={tensor.dtype}"
        )
    raw = tensor.detach().cpu().contiguous().numpy().tobytes()
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object in {key}, got {type(obj).__name__}")
    return obj


def _parse_file_quant_metadata(src_metadata: dict[str, str]) -> dict[str, dict]:
    """Parse file-level `_quantization_metadata` matching ComfyUI `comfy/utils.py` precedence."""
    raw = src_metadata.get("_quantization_metadata")
    if raw is None:
        return {}
    obj = json.loads(raw)
    if not isinstance(obj, dict) or not isinstance(obj.get("layers"), dict):
        raise ValueError("Invalid _quantization_metadata: expected JSON object containing 'layers' dict")
    layers = obj["layers"]
    for k, v in layers.items():
        if not isinstance(k, str) or not isinstance(v, dict):
            raise ValueError(f"Invalid layer entry in _quantization_metadata: {k!r}")
    return layers


def _parse_convrot_cfg(cfg: dict, prefix: str, in_d: int) -> tuple[bool, int]:
    """Parse convrot metadata matching ComfyUI per-field precedence (top-level over nested `params`)."""
    params_raw = cfg.get("params", {})
    params_conf = params_raw if isinstance(params_raw, dict) else {}

    if "convrot" in cfg:
        raw_cr = cfg["convrot"]
    elif "convrot" in params_conf:
        raw_cr = params_conf["convrot"]
    else:
        raw_cr = False

    if type(raw_cr) is not bool:
        raise ValueError(
            f"Expected JSON boolean for 'convrot' on {prefix}, got {type(raw_cr).__name__}: {raw_cr!r}"
        )
    if not raw_cr:
        return False, 256

    if "convrot_groupsize" in cfg:
        raw_gs = cfg["convrot_groupsize"]
    elif "convrot_groupsize" in params_conf:
        raw_gs = params_conf["convrot_groupsize"]
    else:
        raw_gs = 256

    if type(raw_gs) is not int or not _is_power_of_four(raw_gs) or in_d % raw_gs != 0:
        raise ValueError(
            f"Invalid convrot_groupsize={raw_gs!r} for in_d={in_d} on {prefix} (must be int power of 4 dividing in_d)"
        )
    return True, raw_gs


def _normalize_rowwise_scale(s_t: torch.Tensor, out_d: int, prefix: str = "") -> torch.Tensor:
    """Normalize valid per-row or scalar INT8 weight_scale into canonical broadcast-safe [out_d, 1] or [1, 1]."""
    sf = s_t.float()
    if not torch.isfinite(sf).all():
        raise ValueError(f"Non-finite source weight_scale encountered{f' on {prefix}' if prefix else ''}")
    if sf.ndim == 2 and sf.shape == (out_d, 1):
        return sf
    if sf.ndim == 1 and sf.shape == (out_d,):
        return sf.unsqueeze(1)
    if sf.ndim == 0 or (sf.ndim == 1 and sf.shape == (1,)) or sf.shape == (1, 1):
        return sf.reshape(1, 1)
    raise ValueError(
        f"Unsupported weight_scale shape {tuple(s_t.shape)} for out_d={out_d}{f' on {prefix}' if prefix else ''}"
    )


def _check_paths_distinct(dst_path: Path, *input_paths: Path) -> None:
    """Reject any destination path that aliases an input file (by resolved path or samefile)."""
    dst_res = dst_path.expanduser().resolve(strict=False)
    for inp in input_paths:
        inp_res = inp.expanduser().resolve(strict=False)
        if os.path.normcase(str(dst_res)) == os.path.normcase(str(inp_res)):
            raise ValueError(f"Destination path must not alias input file: {dst_path}")
        if dst_path.exists() and inp.exists():
            try:
                if os.path.samefile(dst_path, inp):
                    raise ValueError(f"Destination path refers to the same file as input: {dst_path}")
            except OSError:
                pass


def _fsync_directory_if_supported(dir_path: Path) -> None:
    """Sync parent directory after atomic rename on POSIX for power-loss durability."""
    if os.name != "posix":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(str(dir_path), flags)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _write_all(f, data: memoryview | bytes) -> None:
    view = memoryview(data)
    total = len(view)
    written = 0
    while written < total:
        n = f.write(view[written:])
        if n is None or n <= 0:
            raise OSError("Short/zero write while streaming safetensors payload")
        written += n


class DirectStreamingSafetensorsWriter:
    """Single-pass, 1x-disk, crash-safe safetensors writer with strict preflight plan."""

    def __init__(
        self,
        dst_path: Path,
        plan: Iterable[tuple[str, str, tuple[int, ...]]],
        metadata: dict[str, str] | None = None,
    ):
        if sys.byteorder != "little":
            raise RuntimeError("Safetensors serialization requires a little-endian host")
        self.dst_path = Path(dst_path)
        self.dst_path.parent.mkdir(parents=True, exist_ok=True)

        self.plan: list[tuple[str, str, tuple[int, ...], int]] = []
        seen_names: set[str] = set()
        header: dict[str, object] = {}
        if metadata:
            clean_meta: dict[str, str] = {}
            for k, v in metadata.items():
                if not isinstance(k, str) or not isinstance(v, str):
                    raise TypeError(f"Safetensors __metadata__ requires str->str, got {type(k)}->{type(v)}")
                clean_meta[k] = v
            header["__metadata__"] = clean_meta

        offset = 0
        for name, st_dtype, shape in plan:
            if not isinstance(name, str) or not name or name == "__metadata__":
                raise ValueError(f"Invalid tensor name in safetensors plan: {name!r}")
            if name in seen_names:
                raise ValueError(f"Duplicate tensor name in safetensors plan: {name!r}")
            if st_dtype not in ST_DTYPE_ITEMSIZE:
                raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for {name}")
            shape_t = tuple(int(d) for d in shape)
            if any(d < 0 for d in shape_t):
                raise ValueError(f"Negative dimension in shape {shape_t} for {name}")
            if st_dtype == "F4":
                if not shape_t or shape_t[-1] % 2 != 0:
                    raise ValueError(f"Safetensors F4 shape must have non-empty even last dim, got {shape_t} for {name}")
                nbytes = math.prod(shape_t) // 2
            else:
                nbytes = math.prod(shape_t) * ST_DTYPE_ITEMSIZE[st_dtype]
            seen_names.add(name)
            header[name] = {
                "dtype": st_dtype,
                "shape": list(shape_t),
                "data_offsets": [offset, offset + nbytes],
            }
            self.plan.append((name, st_dtype, shape_t, nbytes))
            offset += nbytes

        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        if not header_bytes.startswith(b"{"):
            raise RuntimeError("Serialized safetensors header does not start with '{'")
        pad = (-len(header_bytes)) % 8
        if pad:
            header_bytes += b" " * pad

        self.header_len = len(header_bytes)
        self.expected_payload_bytes = offset
        self.expected_file_bytes = 8 + self.header_len + self.expected_payload_bytes
        self.cursor = 0
        self.bytes_written = 0
        self._closed = False

        self.tmp_path: Path | None = None
        self.f = None
        fd_st = -1
        tmp_st: str | None = None
        try:
            fd_st, tmp_st = tempfile.mkstemp(
                prefix=f".{self.dst_path.name}.",
                suffix=".tmp.st",
                dir=str(self.dst_path.parent),
            )
            self.tmp_path = Path(tmp_st)
            self.f = os.fdopen(fd_st, "wb")
            fd_st = -1
            _write_all(self.f, struct.pack("<Q", self.header_len))
            _write_all(self.f, header_bytes)
        except BaseException:
            if self.f is None and fd_st >= 0:
                try:
                    os.close(fd_st)
                except OSError:
                    pass
            if self.tmp_path is None and tmp_st is not None:
                try:
                    os.unlink(tmp_st)
                except OSError:
                    pass
            self.abort()
            raise

    def write(self, name: str, tensor: torch.Tensor) -> None:
        if self._closed:
            raise RuntimeError("Cannot write to a closed DirectStreamingSafetensorsWriter")
        if self.cursor >= len(self.plan):
            raise RuntimeError(f"Unexpected extra tensor {name!r}; plan already complete")

        exp_name, exp_dtype, exp_shape, exp_nbytes = self.plan[self.cursor]
        if name != exp_name:
            raise RuntimeError(f"Out-of-order write at index {self.cursor}: expected {exp_name!r}, got {name!r}")

        t = tensor.detach().cpu().contiguous()
        act_dtype = TORCH_TO_ST_DTYPE.get(t.dtype)
        if act_dtype != exp_dtype:
            raise RuntimeError(f"Dtype mismatch on {name}: planned {exp_dtype}, got {act_dtype} ({t.dtype})")
        act_shape = tuple(int(d) for d in t.shape)
        exp_torch_shape = (
            exp_shape[:-1] + (exp_shape[-1] // 2,)
            if exp_dtype == "F4" and exp_shape
            else exp_shape
        )
        if act_shape != exp_torch_shape:
            raise RuntimeError(f"Shape mismatch on {name}: planned {exp_torch_shape}, got {act_shape}")

        if exp_nbytes > 0:
            raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        else:
            raw = b""
        if len(raw) != exp_nbytes:
            raise RuntimeError(f"Byte-length mismatch on {name}: planned {exp_nbytes}, got {len(raw)}")

        if raw:
            _write_all(self.f, raw)
        self.bytes_written += len(raw)
        self.cursor += 1

    def finish(self) -> None:
        if self._closed:
            return
        if self.cursor != len(self.plan):
            raise RuntimeError(f"Incomplete safetensors write: wrote {self.cursor}/{len(self.plan)} tensors")
        if self.bytes_written != self.expected_payload_bytes:
            raise RuntimeError(
                f"Payload byte mismatch: wrote {self.bytes_written}, planned {self.expected_payload_bytes}"
            )
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()
        self._closed = True

        assert self.tmp_path is not None
        actual_size = self.tmp_path.stat().st_size
        if actual_size != self.expected_file_bytes:
            raise RuntimeError(
                f"Final file size mismatch: got {actual_size}, planned {self.expected_file_bytes}"
            )

        with safetensors.safe_open(str(self.tmp_path), framework="pt", device="cpu") as check_f:
            if len(check_f.keys()) != len(self.plan):
                raise RuntimeError(
                    f"Header verification key count mismatch: got {len(check_f.keys())}, planned {len(self.plan)}"
                )

        os.replace(self.tmp_path, self.dst_path)
        self.tmp_path = None
        _fsync_directory_if_supported(self.dst_path.parent)

    def abort(self) -> None:
        try:
            if not self._closed and self.f is not None and not self.f.closed:
                self.f.close()
        except Exception:
            pass
        self._closed = True
        if self.tmp_path is not None:
            self.tmp_path.unlink(missing_ok=True)
            self.tmp_path = None


def strip_lora_prefix(k: str) -> str:
    for pfx in ("transformer.", "diffusion_model."):
        if k.startswith(pfx):
            return k[len(pfx):]
    return k


def _quantize_rowwise_int8(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-wise INT8 quantization returning canonical (q [out_d, in_d] I8, scale [out_d, 1] F32)."""
    if w_fp32.device.type == "cuda":
        q_new, p_new = TensorWiseINT8Layout.quantize(
            w_fp32, is_weight=True, per_channel=True, convrot=False
        )
        s_new = p_new.scale
    else:
        q_new, s_new = _eager_quantize_int8_rowwise(w_fp32)
    if s_new.ndim == 1 and s_new.shape[0] == w_fp32.shape[0]:
        s_new = s_new.unsqueeze(1)
    # Guard against FP32 dequantizer overflow when max(|row|) == float32.max (rounding
    # float32.max / 127.0 up by 0.5 ULP causes `127.0 * s_new` to overflow FP32 to inf).
    ovf = ~torch.isfinite(s_new.float() * 127.0)
    if bool(ovf.any().item()):
        s_f = s_new.float()
        s_safe = torch.where(ovf, torch.nextafter(s_f, torch.zeros_like(s_f)), s_f)
        s_new = s_safe.to(dtype=s_new.dtype)
    return q_new, s_new


def _expand_source_scale_to_canonical(scale_bc: torch.Tensor, out_d: int, target_dtype: torch.dtype) -> torch.Tensor:
    """Convert normalized [out_d, 1] or [1, 1] scale to canonical [out_d, 1] tensor."""
    if scale_bc.shape == (1, 1):
        return scale_bc.to(dtype=target_dtype).expand(out_d, 1).contiguous()
    return scale_bc.to(dtype=target_dtype).contiguous()


def fuse_int8_convrot_layer_rotated(
    w_q: torch.Tensor,
    s_t: torch.Tensor,
    patches: list[tuple[torch.Tensor, torch.Tensor, float, int | None, int | None]],
    *,
    convrot: bool,
    convrot_groupsize: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Algebraically exact rotated-domain LoRA fusion in FP32.

    For base weight W_0 = (S * q_0) @ R^T (where R = R^T = R^-1 is orthogonal block-diagonal
    Regular Hadamard of group size `convrot_groupsize`):
        (W_0 + sum_i c_i B_i A_i) @ R = S * q_0 + sum_i c_i B_i @ (A_i @ R)

    Returns canonical (q_new [out_d, in_d] I8, scale_new [out_d, 1] F32, W_rot_fp32 [out_d, in_d] F32).
    """
    if w_q.ndim != 2 or w_q.dtype != torch.int8:
        raise ValueError(f"Expected 2D int8 weight, got shape={tuple(w_q.shape)} dtype={w_q.dtype}")
    out_d, in_d = int(w_q.shape[0]), int(w_q.shape[1])
    if convrot:
        if not _is_power_of_four(convrot_groupsize):
            raise ValueError(f"convrot_groupsize must be a power of 4 >= 4, got {convrot_groupsize}")
        if in_d % convrot_groupsize != 0:
            raise ValueError(f"in_d={in_d} not divisible by convrot_groupsize={convrot_groupsize}")

    scale_bc = _normalize_rowwise_scale(s_t, out_d)
    W_rot_base = w_q.float() * scale_bc
    total_delta: torch.Tensor | None = None
    active_count = 0

    for lB, lA, c_scale, r0, r1 in patches:
        if not math.isfinite(c_scale):
            raise ValueError(f"Non-finite LoRA scale: {c_scale}")
        if c_scale == 0.0:
            continue
        lA_f = lA.float()
        lB_f = lB.float()
        if not torch.isfinite(lA_f).all() or not torch.isfinite(lB_f).all():
            raise ValueError("Non-finite LoRA factor tensor encountered during fusion")
        if lA_f.ndim != 2 or lB_f.ndim != 2 or lB_f.shape[1] != lA_f.shape[0] or lA_f.shape[1] != in_d:
            raise ValueError(
                f"Invalid LoRA factor shapes: B={tuple(lB_f.shape)}, A={tuple(lA_f.shape)}, in_d={in_d}"
            )
        lA_rot = _rotate_convrot_weight(lA_f, convrot_groupsize) if convrot else lA_f
        delta = torch.mm(lB_f, lA_rot)
        if c_scale != 1.0:
            delta.mul_(c_scale)
        if not torch.isfinite(delta).all():
            raise ValueError("Non-finite LoRA delta product encountered during fusion")
        if r0 is None:
            if lB_f.shape[0] != out_d:
                raise ValueError(f"LoRA B rows {lB_f.shape[0]} != out_d {out_d}")
            if total_delta is None:
                total_delta = delta.clone() if len(patches) > 1 else delta
            else:
                total_delta.add_(delta)
        else:
            assert r1 is not None
            if r0 < 0 or r1 > out_d or (r1 - r0) != lB_f.shape[0]:
                raise ValueError(f"Invalid slice [{r0}:{r1}] for B rows {lB_f.shape[0]}, out_d={out_d}")
            if total_delta is None:
                total_delta = torch.zeros_like(W_rot_base)
            total_delta[r0:r1, :].add_(delta)
        active_count += 1
        del lA_rot, delta

    if total_delta is None or active_count == 0:
        return w_q.clone(), _expand_source_scale_to_canonical(scale_bc, out_d, torch.float32), W_rot_base

    if not torch.isfinite(total_delta).all():
        raise ValueError("Non-finite summed LoRA delta during fusion")

    row_touched = (total_delta != 0).any(dim=1)
    if not bool(row_touched.any().item()):
        return w_q.clone(), _expand_source_scale_to_canonical(scale_bc, out_d, torch.float32), W_rot_base

    W_rot = W_rot_base + total_delta
    del total_delta
    if not torch.isfinite(W_rot).all():
        raise ValueError("Non-finite accumulated weight matrix after LoRA fusion")

    q_new, s_new = _quantize_rowwise_int8(W_rot)
    if not torch.isfinite(s_new).all():
        raise ValueError("Non-finite quantized weight_scale emitted during fusion")

    if not bool(row_touched.all().item()):
        untouched = ~row_touched
        q_new = q_new.clone()
        s_new = s_new.clone()
        q_new[untouched] = w_q[untouched]
        src_can = _expand_source_scale_to_canonical(scale_bc, out_d, s_new.dtype)
        s_new[untouched, :] = src_can[untouched, :]

    return q_new, s_new, W_rot


def fuse_safetensors(
    src_path: Path,
    lora_path: Path,
    dst_path: Path,
    *,
    strength: float = 1.0,
    device: str = "auto",
    mode: str = "rotated",
) -> dict[str, float]:
    if not math.isfinite(strength):
        raise ValueError(f"Non-finite strength: {strength}")
    if mode not in ("rotated", "dequant"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'rotated' or 'dequant'")

    src_path = Path(src_path)
    lora_path = Path(lora_path)
    dst_path = Path(dst_path)
    _check_paths_distinct(dst_path, src_path, lora_path)

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    t0 = time.perf_counter()

    with safetensors.safe_open(str(src_path), framework="pt", device="cpu") as f, \
         safetensors.safe_open(str(lora_path), framework="pt", device="cpu") as fl:
        all_keys = set(f.keys())
        lora_keys = set(fl.keys())
        src_metadata = dict(f.metadata() or {})
        file_quant_layers = _parse_file_quant_metadata(src_metadata)

        # 1) Strict preflight on all LoRA keys (reject DoRA, bias, non-2D, orphan factors, non-finite alpha).
        lora_entries: dict[str, tuple[str, str, int, int, int, float]] = {}
        allowed_lora: set[str] = set()
        for k in sorted(lora_keys):
            if k.endswith(".lora_A.weight"):
                base_full = k[: -len(".lora_A.weight")]
                kb = base_full + ".lora_B.weight"
                kal = base_full + ".alpha"
                if kb not in lora_keys:
                    raise RuntimeError(f"Missing paired lora_B for {base_full}")
                sa = fl.get_slice(k).get_shape()
                sb = fl.get_slice(kb).get_shape()
                if len(sa) != 2 or len(sb) != 2 or sb[1] != sa[0] or sa[0] <= 0:
                    raise RuntimeError(f"Invalid LoRA shapes on {base_full}: A={sa}, B={sb}")
                allowed_lora.add(k)
                allowed_lora.add(kb)
                if kal in lora_keys:
                    al_sh = fl.get_slice(kal).get_shape()
                    if math.prod(al_sh) != 1:
                        raise RuntimeError(f"Non-scalar alpha on {base_full}: {al_sh}")
                    alpha_val = float(fl.get_tensor(kal).item())
                    if not math.isfinite(alpha_val):
                        raise RuntimeError(f"Non-finite alpha on {base_full}: {alpha_val}")
                    allowed_lora.add(kal)
                else:
                    alpha_val = float(sa[0])
                lp = strip_lora_prefix(base_full)
                if lp in lora_entries:
                    raise RuntimeError(f"Duplicate logical LoRA prefix after stripping: {lp}")
                lora_entries[lp] = (k, kb, int(sb[0]), int(sa[1]), int(sa[0]), alpha_val)

        if not lora_entries:
            raise RuntimeError(f"No .lora_A.weight keys found in {lora_path.name}")
        extra_lora = lora_keys - allowed_lora
        if extra_lora:
            raise RuntimeError(f"Unhandled LoRA keys (e.g. DoRA/bias/other): {sorted(extra_lora)[:10]}")

        # 2) Probe actual quantizer contract on `dev` to derive exact emitted dtype/shape.
        probe_w = torch.randn((2, 16), device=dev, dtype=torch.float32)
        probe_q, probe_s = _quantize_rowwise_int8(probe_w)
        probed_q_st = TORCH_TO_ST_DTYPE[probe_q.dtype]
        probed_s_dtype = probe_s.dtype
        probed_s_st = TORCH_TO_ST_DTYPE[probed_s_dtype]
        assert probe_s.shape == (2, 1), f"Unexpected canonical scale shape {tuple(probe_s.shape)}"
        del probe_w, probe_q, probe_s

        # 3) Strict preflight on EVERY quantized layer (file-level `_quantization_metadata` takes
        #    precedence over per-tensor `.comfy_quant`, matching `comfy/utils.py`!).
        #    Never decode stale per-tensor `.comfy_quant` when file-level metadata replaces it;
        #    instead sync any co-located `.comfy_quant` tensor in the output to the effective metadata.
        tensor_cq_keys: set[str] = set()
        tensor_cq_cfgs: dict[str, dict] = {}
        for k in sorted(all_keys):
            if k.endswith(".comfy_quant"):
                pfx = k[: -len(".comfy_quant")]
                tensor_cq_keys.add(pfx)
                if pfx not in file_quant_layers:
                    tensor_cq_cfgs[pfx] = _decode_comfy_quant_tensor(f.get_tensor(k), k)

        all_quant_prefixes = sorted(tensor_cq_keys | set(file_quant_layers.keys()))
        synced_cq_tensors: dict[str, torch.Tensor] = {}
        quant_layers: list[tuple[str, dict, bool, list[tuple[str, int | None, int | None]]]] = []
        consumed_base: set[str] = set()
        matched_lora: set[str] = set()

        for prefix in all_quant_prefixes:
            has_tensor_cq = prefix in tensor_cq_keys
            from_file_qm = prefix in file_quant_layers
            cfg = file_quant_layers[prefix] if from_file_qm else tensor_cq_cfgs[prefix]
            fmt = cfg.get("format")
            if fmt != "int8_tensorwise":
                raise ValueError(f"Unsupported format {fmt!r} on {prefix}")
            for req in (".weight", ".weight_scale"):
                if prefix + req not in all_keys:
                    raise RuntimeError(f"Missing {prefix + req}")
            w_sl = f.get_slice(prefix + ".weight")
            w_sh = tuple(int(d) for d in w_sl.get_shape())
            if len(w_sh) != 2:
                raise RuntimeError(f"Non-2D weight on {prefix}: {w_sh}")
            if w_sl.get_dtype() != probed_q_st:
                raise ValueError(
                    f"Unsupported quantized weight dtype {w_sl.get_dtype()!r} on {prefix}; expected {probed_q_st!r}"
                )
            out_d, in_d = w_sh
            _parse_convrot_cfg(cfg, prefix, in_d)
            if from_file_qm:
                cq_bytes = json.dumps(cfg, separators=(",", ":")).encode("utf-8")
                synced_cq_tensors[prefix] = torch.tensor(list(cq_bytes), dtype=torch.uint8)

            # Validate EVERY quantized layer's weight_scale shape and finiteness upfront.
            s_check = f.get_tensor(prefix + ".weight_scale")
            _normalize_rowwise_scale(s_check, out_d, prefix=prefix)
            del s_check

            patches: list[tuple[str, int | None, int | None]] = []
            if prefix.endswith(".img_mlp.gate_up"):
                p_gate = prefix[: -len(".gate_up")] + ".gate_layer"
                p_proj = prefix[: -len(".gate_up")] + ".proj"
                exact_hit = prefix in lora_entries
                split_hits = [lp for lp in (p_gate, p_proj) if lp in lora_entries]
                if exact_hit and split_hits:
                    raise RuntimeError(
                        f"Ambiguous LoRA targeting both exact {prefix} and split {split_hits}"
                    )
                if exact_hit:
                    _, _, bo, ai, _, _ = lora_entries[prefix]
                    if bo != out_d or ai != in_d:
                        raise RuntimeError(f"Dim mismatch on {prefix}: expected ({out_d},{in_d}), got ({bo},{ai})")
                    patches.append((prefix, None, None))
                    matched_lora.add(prefix)
                elif split_hits:
                    if out_d % 2 != 0:
                        raise RuntimeError(f"Odd gate_up out_dim on {prefix}: {out_d}")
                    half = out_d // 2
                    for lp, r0, r1 in ((p_gate, 0, half), (p_proj, half, out_d)):
                        if lp in lora_entries:
                            _, _, bo, ai, _, _ = lora_entries[lp]
                            if bo != half or ai != in_d:
                                raise RuntimeError(f"Dim mismatch on {lp}: expected ({half},{in_d}), got ({bo},{ai})")
                            patches.append((lp, r0, r1))
                            matched_lora.add(lp)
            elif prefix in lora_entries:
                _, _, bo, ai, _, _ = lora_entries[prefix]
                if bo != out_d or ai != in_d:
                    raise RuntimeError(f"Dim mismatch on {prefix}: expected ({out_d},{in_d}), got ({bo},{ai})")
                patches.append((prefix, None, None))
                matched_lora.add(prefix)

            quant_layers.append((prefix, cfg, has_tensor_cq, patches))
            for suf in (".weight", ".weight_scale", ".comfy_quant"):
                if prefix + suf in all_keys:
                    consumed_base.add(prefix + suf)

        unmatched = sorted(set(lora_entries) - matched_lora)
        if unmatched:
            raise RuntimeError(f"Unmatched LoRA layers ({len(unmatched)}): {unmatched[:10]}")

        passthrough_keys = sorted(all_keys - consumed_base)

        # Reject orphan INT8 weights or .weight_scale tensors missing quantization metadata!
        for k in passthrough_keys:
            sl = f.get_slice(k)
            if k.endswith(".weight_scale") or k.endswith(".comfy_quant"):
                raise ValueError(f"Orphan quantization tensor without complete metadata: {k}")
            if sl.get_dtype() == "I8" and k.endswith(".weight"):
                raise ValueError(f"Orphan INT8 weight tensor without quantization metadata: {k}")

        # 4) Build exact 1-pass safetensors plan. Canonicalize 1D [out_d] scales to [out_d, 1]
        #    on ALL quantized layers (active, unmatched, and zero-strength) so Comfy Kitchen
        #    never encounters ambiguous 1D last-dim broadcasts!
        plan: list[tuple[str, str, tuple[int, ...]]] = []
        for k in passthrough_keys:
            sl = f.get_slice(k)
            plan.append((k, sl.get_dtype(), tuple(int(d) for d in sl.get_shape())))

        for prefix, cfg, has_tensor_cq, patches in quant_layers:
            w_sl = f.get_slice(prefix + ".weight")
            s_sl = f.get_slice(prefix + ".weight_scale")
            w_sh = tuple(int(d) for d in w_sl.get_shape())
            s_sh = tuple(int(d) for d in s_sl.get_shape())
            has_active = any(
                strength * (lora_entries[lp][5] / float(lora_entries[lp][4])) != 0.0
                for lp, _, _ in patches
            )
            if has_active:
                plan.append((prefix + ".weight", probed_q_st, w_sh))
                plan.append((prefix + ".weight_scale", probed_s_st, (w_sh[0], 1)))
            else:
                out_s_sh = (w_sh[0], 1) if s_sh == (w_sh[0],) else s_sh
                plan.append((prefix + ".weight", w_sl.get_dtype(), w_sh))
                plan.append((prefix + ".weight_scale", s_sl.get_dtype(), out_s_sh))
            if prefix in synced_cq_tensors:
                plan.append(
                    (prefix + ".comfy_quant", "U8", tuple(int(d) for d in synced_cq_tensors[prefix].shape))
                )
            elif has_tensor_cq:
                c_sl = f.get_slice(prefix + ".comfy_quant")
                plan.append((prefix + ".comfy_quant", c_sl.get_dtype(), tuple(int(d) for d in c_sl.get_shape())))

        print(
            f"[FUSE Qwen2.1/{mode}] dev={dev} | base_keys={len(all_keys)} | quant_layers={len(quant_layers)} | "
            f"matched_lora={len(matched_lora)}/{len(lora_entries)} | passthrough={len(passthrough_keys)}",
            flush=True,
        )

        # Preserve source metadata intact (NEVER overwrite safetensors' standard `format="pt"` key!).
        merged_metadata = dict(src_metadata)
        merged_metadata.update(
            {
                "source": src_path.name,
                "fused_lora": lora_path.name,
                "lora_strength": str(strength),
                "fusion_mode": mode,
                "fusion_format": "qwen_image21_int8_convrot_fused",
            }
        )

        writer: DirectStreamingSafetensorsWriter | None = None
        cos_list: list[float] = []
        rel_list: list[float] = []
        try:
            writer = DirectStreamingSafetensorsWriter(dst_path, plan, metadata=merged_metadata)
            for k in passthrough_keys:
                writer.write(k, f.get_tensor(k))

            with torch.inference_mode():
                active_idx = 0
                for idx, (prefix, cfg, has_tensor_cq, patches) in enumerate(quant_layers):
                    active_patches = [
                        (lp, r0, r1)
                        for lp, r0, r1 in patches
                        if strength * (lora_entries[lp][5] / float(lora_entries[lp][4])) != 0.0
                    ]
                    if not active_patches:
                        w_pass = f.get_tensor(prefix + ".weight")
                        s_pass = f.get_tensor(prefix + ".weight_scale")
                        if s_pass.ndim == 1 and s_pass.shape == (w_pass.shape[0],):
                            s_pass = s_pass.unsqueeze(1)
                        writer.write(prefix + ".weight", w_pass)
                        writer.write(prefix + ".weight_scale", s_pass)
                        if prefix in synced_cq_tensors or has_tensor_cq:
                            cq_t = (
                                synced_cq_tensors[prefix]
                                if prefix in synced_cq_tensors
                                else f.get_tensor(prefix + ".comfy_quant")
                            )
                            writer.write(prefix + ".comfy_quant", cq_t)
                        continue

                    sample_stats = (active_idx % 16 == 0)
                    active_idx += 1

                    w_q = f.get_tensor(prefix + ".weight").to(dev)
                    s_t = f.get_tensor(prefix + ".weight_scale").to(dev)
                    out_d, in_d = int(w_q.shape[0]), int(w_q.shape[1])
                    convrot, cr_gs = _parse_convrot_cfg(cfg, prefix, in_d)

                    if mode == "rotated":
                        patch_tensors = []
                        for lp, r0, r1 in active_patches:
                            ka, kb, _, _, rank, alpha_val = lora_entries[lp]
                            lA = fl.get_tensor(ka).to(dev)
                            lB = fl.get_tensor(kb).to(dev)
                            c_scale = strength * (alpha_val / float(rank))
                            patch_tensors.append((lB, lA, c_scale, r0, r1))
                        q_new, s_new, W_rot = fuse_int8_convrot_layer_rotated(
                            w_q, s_t, patch_tensors, convrot=convrot, convrot_groupsize=cr_gs
                        )
                        if s_new.dtype != probed_s_dtype:
                            s_new = s_new.to(dtype=probed_s_dtype)
                        if sample_stats:
                            W_rec_rot = q_new.to(torch.float64) * s_new.to(torch.float64)
                            cos, rel = _spot_check_metrics(W_rot, W_rec_rot)
                            cos_list.append(cos)
                            rel_list.append(rel)
                            del W_rec_rot
                        del W_rot, patch_tensors
                    else:
                        scale_bc = _normalize_rowwise_scale(s_t, out_d, prefix=prefix)
                        scale_can = _expand_source_scale_to_canonical(scale_bc, out_d, probed_s_dtype)
                        params = TensorWiseINT8Layout.Params(
                            scale=scale_can,
                            orig_dtype=torch.float32,
                            orig_shape=tuple(w_q.shape),
                            is_weight=True,
                            convrot=convrot,
                            convrot_groupsize=cr_gs,
                        )
                        W = TensorWiseINT8Layout.dequantize(w_q, params).float()
                        total_delta = torch.zeros_like(W)
                        for lp, r0, r1 in active_patches:
                            ka, kb, _, _, rank, alpha_val = lora_entries[lp]
                            lA = fl.get_tensor(ka).to(dev).float()
                            lB = fl.get_tensor(kb).to(dev).float()
                            if not torch.isfinite(lA).all() or not torch.isfinite(lB).all():
                                raise ValueError(f"Non-finite LoRA factor on {lp}")
                            c_scale = strength * (alpha_val / float(rank))
                            delta = torch.mm(lB, lA)
                            if c_scale != 1.0:
                                delta.mul_(c_scale)
                            if not torch.isfinite(delta).all():
                                raise ValueError(f"Non-finite LoRA delta on {lp}")
                            if r0 is None:
                                total_delta.add_(delta)
                            else:
                                total_delta[r0:r1, :].add_(delta)
                            del lA, lB, delta
                        if not torch.isfinite(total_delta).all():
                            raise ValueError(f"Non-finite summed LoRA delta on {prefix}")
                        row_touched = (total_delta != 0).any(dim=1)
                        W.add_(total_delta)
                        del total_delta
                        if not torch.isfinite(W).all():
                            raise ValueError(f"Non-finite accumulated weight on {prefix}")
                        if not bool(row_touched.any().item()):
                            q_new = w_q.clone()
                            s_new = scale_can.clone()
                            W_rot = w_q.float() * scale_can.float()
                        else:
                            W_rot = _rotate_convrot_weight(W, cr_gs) if convrot else W
                            if not torch.isfinite(W_rot).all():
                                raise ValueError(f"Non-finite rotated weight on {prefix}")
                            q_new, s_new = _quantize_rowwise_int8(W_rot)
                            if not torch.isfinite(s_new).all():
                                raise ValueError(f"Non-finite quantized scale on {prefix}")
                            if not bool(row_touched.all().item()):
                                untouched = ~row_touched
                                q_new = q_new.clone()
                                s_new = s_new.clone()
                                q_new[untouched] = w_q[untouched]
                                s_new[untouched, :] = scale_can.to(dtype=s_new.dtype)[untouched, :]
                        if s_new.dtype != probed_s_dtype:
                            s_new = s_new.to(dtype=probed_s_dtype)
                        if sample_stats:
                            W_rec_rot = q_new.to(torch.float64) * s_new.to(torch.float64)
                            cos, rel = _spot_check_metrics(W_rot, W_rec_rot)
                            cos_list.append(cos)
                            rel_list.append(rel)
                            del W_rec_rot
                        del W, W_rot

                    del w_q, s_t
                    writer.write(prefix + ".weight", q_new)
                    writer.write(prefix + ".weight_scale", s_new)
                    if prefix in synced_cq_tensors or has_tensor_cq:
                        cq_t = (
                            synced_cq_tensors[prefix]
                            if prefix in synced_cq_tensors
                            else f.get_tensor(prefix + ".comfy_quant")
                        )
                        writer.write(prefix + ".comfy_quant", cq_t)
                    del q_new, s_new

                    if (idx + 1) % 48 == 0 or (idx + 1) == len(quant_layers):
                        print(f"  [{idx+1}/{len(quant_layers)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

            writer.finish()
        finally:
            if writer is not None:
                writer.abort()

    sz_gib = dst_path.stat().st_size / (1024 ** 3)
    mean_cos = sum(cos_list) / len(cos_list) if cos_list else float("nan")
    mean_rel = sum(rel_list) / len(rel_list) if rel_list else float("nan")
    elapsed = time.perf_counter() - t0
    print(
        f"[DONE] {dst_path.name} ({sz_gib:.2f} GiB) in {elapsed:.1f}s | "
        f"spot-check cos={mean_cos:.6f}, relL2={mean_rel:.5f}",
        flush=True,
    )
    return {"size_gib": sz_gib, "elapsed_s": elapsed, "mean_cos": mean_cos, "mean_rel": mean_rel}


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Offline-fuse a Qwen-Image-2.1 INT8-ConvRot DiT safetensors with a Turbo LoRA in rotated FP32 domain."
    )
    ap.add_argument("--src", required=True, help="Path to base INT8-ConvRot DiT .safetensors")
    ap.add_argument("--lora", required=True, help="Path to Turbo LoRA .safetensors (e.g. 8-step or 4-step)")
    ap.add_argument("--dst", required=True, help="Output path for fused INT8-ConvRot .safetensors")
    ap.add_argument("--strength", type=float, default=1.0, help="LoRA fusion strength (default: 1.0)")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="Compute device")
    ap.add_argument("--mode", default="rotated", choices=("rotated", "dequant"), help="Fusion algorithm")
    ap.add_argument("--comfy-root", default=None, help="Optional path to ComfyUI root directory")
    args = ap.parse_args()
    fuse_safetensors(
        Path(args.src),
        Path(args.lora),
        Path(args.dst),
        strength=args.strength,
        device=args.device,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
