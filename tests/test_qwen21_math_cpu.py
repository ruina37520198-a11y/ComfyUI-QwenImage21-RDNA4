#!/usr/bin/env python3
"""Pure-CPU mathematical, property, concurrency, coexistence, and counterexample test suite.

IMPORT-SAFE & ZERO-GPU GUARANTEE:
- Importing this module does NOT modify `os.environ`, `sys.argv`, or `sys.path`.
- Running directly (`python tests/test_qwen21_math_cpu.py`) or via pytest (`test_run_isolated_cpu_suite`)
  executes inside an isolated pure-CPU subprocess (`HIP/CUDA/ROCR_VISIBLE_DEVICES=-1`, `--cpu`,
  host `QWEN21_RDNA4_*` env vars stripped) with the resolved ComfyUI root at `sys.path[0]`,
  asserting `not torch.cuda.is_initialized()` before & after all 12 verification suites.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import importlib.util
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path


def _resolve_comfy_root() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    candidates: list[Path] = []
    env_root = os.environ.get("COMFYUI_PATH", "").strip()
    if env_root:
        candidates.append(Path(env_root).expanduser())
    if len(repo_root.parents) >= 2:
        candidates.append(repo_root.parents[1])
    for cand in candidates:
        if (cand / "comfy").is_dir():
            return cand.resolve()
    raise RuntimeError(
        "Could not locate ComfyUI root (set COMFYUI_PATH or place repo under <ComfyUI>/custom_nodes/)."
    )


def _load_module_by_path(mod_name: str, file_path: Path):
    """Load a module directly by file path without adding _REPO_ROOT to sys.path."""
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None, f"Failed to load spec for {file_path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_all_suites_in_worker() -> None:
    """Worker entrypoint — runs ONLY inside an isolated CPU-masked subprocess."""
    repo_root = Path(__file__).resolve().parents[1]
    comfy_root = _resolve_comfy_root()
    comfy_str = str(comfy_root)
    repo_str = str(repo_root.resolve())

    sys.path[:] = [
        p
        for p in sys.path
        if os.path.normcase(os.path.abspath(p)) not in (os.path.normcase(comfy_str), os.path.normcase(repo_str))
    ]
    sys.path.insert(0, comfy_str)

    import numpy as np
    import safetensors
    from safetensors.torch import save_file
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    import comfy.options
    comfy.options.enable_args_parsing()

    assert not torch.cuda.is_initialized(), "HIP/CUDA context must stay uninitialized!"

    from comfy_kitchen.backends.eager.quantization import (
        dequantize_int8_convrot_weight,
        quantize_int8_convrot_weight,
    )
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

    fuse_mod = _load_module_by_path("qwen21_test_fuse", repo_root / "scripts" / "fuse_qwen21_int8.py")
    opt_mod = _load_module_by_path("qwen21_test_hooks", repo_root / "rdna4_hooks.py")

    def _encode_json_u8(obj: dict) -> torch.Tensor:
        return torch.tensor(list(json.dumps(obj).encode("utf-8")), dtype=torch.uint8)

    # ------------------------------------------------------------------
    # Suite 1: exact_strip_conv2d (dual-clamped + BF16 autocast + H_out<=32 budget honored)
    # ------------------------------------------------------------------
    def test_exact_strip_conv2d():
        torch.manual_seed(42)

        x = torch.randn((2, 3, 4, 5), dtype=torch.float32)
        w = torch.randn((4, 3, 1, 1), dtype=torch.float32)
        b = torch.randn((4,), dtype=torch.float32)
        ref = F.conv2d(x, w, b, stride=(1, 1), padding=(2, 0), dilation=(1, 1))
        got = opt_mod.exact_strip_conv2d(x, w, b, stride=(1, 1), padding=(2, 0), dilation=(1, 1), force_strip_h=1)
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert (got - ref).abs().max().item() < 1e-6

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            ref_ac = F.conv2d(x, w, b, stride=(1, 1), padding=(2, 0), dilation=(1, 1))
            got_ac = opt_mod.exact_strip_conv2d(
                x, w, b, stride=(1, 1), padding=(2, 0), dilation=(1, 1), force_strip_h=2
            )
        assert got_ac.dtype == ref_ac.dtype == torch.bfloat16
        assert (got_ac.float() - ref_ac.float()).abs().max().item() < 1e-2

        # P2-7 + P2-10: Wide feature map with tight 16 KiB budget MUST tile in 2D (H and W) so EVERY conv honors budget!
        x_wide = torch.randn((1, 16, 4, 128), dtype=torch.float32)
        w_wide = torch.randn((8, 16, 3, 3), dtype=torch.float32)
        b_wide = torch.randn((8,), dtype=torch.float32)
        issued_bytes: list[int] = []
        orig_f_conv2d = F.conv2d

        def _counting_conv2d(inp, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
            sh, sw = (stride, stride) if isinstance(stride, int) else stride
            ph, pw = (padding, padding) if isinstance(padding, int) else padding
            dh, dw = (dilation, dilation) if isinstance(dilation, int) else dilation
            kh, kw = weight.shape[2], weight.shape[3]
            ho = (inp.shape[2] + 2 * ph - ((kh - 1) * dh + 1)) // sh + 1
            wo = (inp.shape[3] + 2 * pw - ((kw - 1) * dw + 1)) // sw + 1
            issued_bytes.append(inp.shape[0] * inp.shape[1] * kh * kw * ho * wo * inp.element_size())
            return orig_f_conv2d(inp, weight, bias, stride=stride, padding=padding, dilation=dilation, groups=groups)

        F.conv2d = _counting_conv2d
        try:
            got_w = opt_mod.exact_strip_conv2d(x_wide, w_wide, b_wide, padding=(1, 1), max_im2col_bytes=16384)
            # Also verify non-unit stride/padding/dilation & H_out=1 wide tensor in 2D tiling!
            x_1row = torch.randn((1, 16, 3, 64), dtype=torch.float32)
            got_1r = opt_mod.exact_strip_conv2d(
                x_1row, w_wide, b_wide, stride=(1, 2), padding=(0, 3), dilation=(1, 2), max_im2col_bytes=16384
            )
            # P2-4 + R5-P2-2: force_strip_h MUST STILL honor max_im2col_bytes across BOTH H and W!
            x_fsh = torch.randn((1, 16, 3, 128), dtype=torch.float32)
            got_fsh = opt_mod.exact_strip_conv2d(
                x_fsh, w_wide, b_wide, padding=(1, 1), max_im2col_bytes=16384, force_strip_h=1
            )
            x_h8 = torch.randn((1, 1, 8, 8), dtype=torch.float32)
            w_h8 = torch.randn((1, 1, 1, 1), dtype=torch.float32)
            h8_bytes: list[int] = []
            saved_ib = list(issued_bytes)
            issued_bytes.clear()
            got_h8 = opt_mod.exact_strip_conv2d(x_h8, w_h8, None, max_im2col_bytes=16, force_strip_h=8)
            h8_bytes.extend(issued_bytes)
            issued_bytes[:] = saved_ib
        finally:
            F.conv2d = orig_f_conv2d
        ref_w = F.conv2d(x_wide, w_wide, b_wide, padding=(1, 1))
        ref_1r = F.conv2d(x_1row, w_wide, b_wide, stride=(1, 2), padding=(0, 3), dilation=(1, 2))
        ref_fsh = F.conv2d(x_fsh, w_wide, b_wide, padding=(1, 1))
        ref_h8 = F.conv2d(x_h8, w_h8, None)
        assert len(issued_bytes) > 4, f"2D tiling did not split width (calls={len(issued_bytes)})!"
        assert max(issued_bytes) <= 16384, f"Issued conv exceeded 16384B budget: max={max(issued_bytes)}"
        assert max(h8_bytes) <= 16, f"force_strip_h=8 exceeded 16B budget: max={max(h8_bytes)}"
        assert torch.allclose(got_w, ref_w, rtol=1e-5, atol=2e-5), f"max_abs={(got_w - ref_w).abs().max().item()}"
        assert torch.allclose(got_1r, ref_1r, rtol=1e-5, atol=2e-5), f"max_abs={(got_1r - ref_1r).abs().max().item()}"
        assert torch.allclose(got_fsh, ref_fsh, rtol=1e-5, atol=2e-5), f"max_abs={(got_fsh - ref_fsh).abs().max().item()}"
        assert torch.allclose(got_h8, ref_h8, rtol=1e-5, atol=2e-5)

        # P2-5: Fully padded tiles MUST preserve autograd connection (x.grad == 0, NOT None) in both 1D & 2D tiling!
        for kw_tile in ({"max_im2col_bytes": 4}, {"force_strip_h": 1, "max_im2col_bytes": 1024}):
            x_ag = torch.ones((1, 1, 1, 1), dtype=torch.float32, requires_grad=True)
            w_ag = torch.ones((1, 1, 1, 1), dtype=torch.float32, requires_grad=True)
            y_ag = opt_mod.exact_strip_conv2d(x_ag, w_ag, None, stride=(2, 2), padding=(1, 1), **kw_tile)
            y_ag.sum().backward()
            assert x_ag.grad is not None and torch.equal(x_ag.grad, torch.zeros_like(x_ag)), (
                f"Fully padded tile dropped autograd edge to input ({kw_tile}): x.grad={x_ag.grad}"
            )

        cases = [
            (1, 4, 6, 4, 5, 1, 1, 1, 1, 3, 2, 1, 1, 1, 1, torch.float32, True),
            (1, 4, 6, 5, 5, 3, 3, 1, 1, 3, 1, 1, 1, 1, 1, torch.float32, True),
            (2, 6, 8, 17, 13, 3, 3, 2, 2, 2, 1, 1, 1, 2, 2, torch.float32, False),
            (1, 4, 8, 15, 11, 3, 3, 1, 1, 2, 2, 2, 2, 1, 3, torch.float32, True),
            (1, 4, 8, 19, 9, 5, 3, 3, 2, 4, 1, 1, 2, 1, 2, torch.float32, True),
            (1, 8, 8, 33, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 7, torch.bfloat16, True),
            (1, 4, 4, 1, 4, 1, 1, 1, 1, 2, 0, 1, 1, 1, 1, torch.float32, False),
        ]
        for cfg in cases:
            B, Cin, Cout, H, W, kh, kw, sh, sw, ph, pw, dh, dw, g, strip_h, dt, use_b = cfg
            xc = torch.randn((B, Cin, H, W), dtype=dt)
            wc = torch.randn((Cout, Cin // g, kh, kw), dtype=dt)
            bc = torch.randn((Cout,), dtype=dt) if use_b else None
            rc = F.conv2d(xc, wc, bc, stride=(sh, sw), padding=(ph, pw), dilation=(dh, dw), groups=g)
            gc = opt_mod.exact_strip_conv2d(
                xc, wc, bc, stride=(sh, sw), padding=(ph, pw), dilation=(dh, dw), groups=g, force_strip_h=strip_h
            )
            assert gc.shape == rc.shape and gc.dtype == rc.dtype
            tol = 1e-5 if dt == torch.float32 else 1e-2
            assert (gc.float() - rc.float()).abs().max().item() <= tol

        print("[PASS] Suite 1: exact_strip_conv2d (dual-clamp + BF16 autocast + wide H_out<=32 budget + 7 sweeps)")

    # ------------------------------------------------------------------
    # Suite 2: Qwen35VisionPatchEmbed + Hook + forward_comfy_cast_weights Subclass Override (P1-4)
    # ------------------------------------------------------------------
    def test_vision_patch_embed():
        import comfy.ops as comfy_ops
        import comfy.text_encoders.qwen35 as q35

        torch.manual_seed(123)
        cfg = {"patch_size": 4, "temporal_patch_size": 2, "in_channels": 3, "hidden_size": 32}
        pe = q35.Qwen35VisionPatchEmbed(cfg, ops=comfy_ops.manual_cast)
        with torch.no_grad():
            pe.proj.weight.copy_(torch.randn_like(pe.proj.weight))
            pe.proj.bias.copy_(torch.randn_like(pe.proj.bias))

        x = torch.randn((19, 3 * 2 * 4 * 4), dtype=torch.float32)

        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_vision_patch_linear=False))
        ref = pe(x)
        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_vision_patch_linear=True))
        # Verify real `comfy_ops.manual_cast.Conv3d` actually takes the F.linear fast path (not fallback)!
        lin_calls = {"n": 0}
        orig_lin = F.linear
        def _count_lin(*a, **kw):
            lin_calls["n"] += 1
            return orig_lin(*a, **kw)
        F.linear = _count_lin
        try:
            got = pe(x)
        finally:
            F.linear = orig_lin
        assert lin_calls["n"] == 1, f"manual_cast.Conv3d unexpectedly fell back instead of F.linear (calls={lin_calls['n']})"
        assert got.shape == ref.shape and torch.allclose(got, ref, rtol=1e-4, atol=2e-5)

        # Registered forward & backward hooks on proj MUST NOT be bypassed
        h = pe.proj.register_forward_hook(lambda mod, inp, out: torch.zeros_like(out))
        try:
            assert pe(x).abs().max().item() == 0.0
        finally:
            h.remove()

        hb = pe.proj.register_full_backward_hook(lambda mod, gin, gout: tuple(torch.zeros_like(g) if g is not None else None for g in gin))
        try:
            x_bg = torch.ones_like(x, requires_grad=True)
            pe(x_bg).sum().backward()
            assert x_bg.grad is not None and x_bg.grad.abs().max().item() == 0.0, (
                f"Backward hook on proj was bypassed! grad_max={x_bg.grad.abs().max().item() if x_bg.grad is not None else None}"
            )
        finally:
            hb.remove()

        # P1-4: Subclass inheriting `forward` and overriding `forward_comfy_cast_weights` OR `_conv_forward` MUST NOT be bypassed!
        class _CustomCastConv3d(comfy_ops.manual_cast.Conv3d):
            def forward_comfy_cast_weights(self, inp):
                return torch.full((inp.shape[0], self.out_channels, 1, 1, 1), 7.0, dtype=inp.dtype, device=inp.device)

        class _CustomInnerConv3d(comfy_ops.manual_cast.Conv3d):
            def _conv_forward(self, inp, weight, bias, *args, **kwargs):
                return torch.full((inp.shape[0], self.out_channels, 1, 1, 1), 3.0, dtype=inp.dtype, device=inp.device)

        pe_sub = q35.Qwen35VisionPatchEmbed(cfg, ops=comfy_ops.manual_cast)
        pe_sub.proj = _CustomCastConv3d(3, 32, kernel_size=(2, 4, 4), stride=(2, 4, 4), bias=True)
        pe_sub.proj.comfy_cast_weights = True
        with torch.no_grad():
            pe_sub.proj.weight.zero_()
            pe_sub.proj.bias.zero_()
        got_sub = pe_sub(x)
        assert torch.allclose(got_sub, torch.full_like(got_sub, 7.0)), (
            f"Subclass forward_comfy_cast_weights override was bypassed! got={got_sub.mean().item()}"
        )

        pe_inner = q35.Qwen35VisionPatchEmbed(cfg, ops=comfy_ops.manual_cast)
        pe_inner.proj = _CustomInnerConv3d(3, 32, kernel_size=(2, 4, 4), stride=(2, 4, 4), bias=True)
        pe_inner.proj.comfy_cast_weights = True
        with torch.no_grad():
            pe_inner.proj.weight.zero_()
            pe_inner.proj.bias.zero_()
        got_inner = pe_inner(x)
        assert torch.allclose(got_inner, torch.full_like(got_inner, 3.0)), (
            f"Subclass _conv_forward override was bypassed! got={got_inner.mean().item()}"
        )

        # P2-12: Pending cancellation MUST raise InterruptProcessingException inside fast patch embed!
        import comfy.model_management as mm
        mm.interrupt_current_processing(True)
        try:
            try:
                pe(x)
                raise AssertionError("Fast patch embed bypassed run_every_op() cancellation!")
            except mm.InterruptProcessingException:
                pass
        finally:
            mm.interrupt_current_processing(False)

        # weight_function honored via CastBiasWeightContext
        delta = torch.randn_like(pe.proj.weight) * 0.1
        pe.proj.weight_function = [lambda w: w + delta]
        got_patched = pe(x)
        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_vision_patch_linear=False))
        ref_patched = pe(x)
        assert (got_patched - ref).abs().max().item() > 1.0
        assert torch.allclose(got_patched, ref_patched, rtol=1e-4, atol=2e-5)
        pe.proj.weight_function = []

        print("[PASS] Suite 2: vision_patch_embed (equivalence + forward hook + forward_comfy_cast_weights override)")

    # ------------------------------------------------------------------
    # Suite 3: Scoped WanVAE CausalConv3d + Thread-Local Strip Budget (P2-1) + Keyword decode(z=) (P1-2)
    # ------------------------------------------------------------------
    def test_wan_vae_causal_conv3d_and_thread_local_strip():
        import comfy.ldm.wan.vae2_2 as wv22

        torch.manual_seed(7)

        for kt, pt in ((1, 0), (3, 1), (3, 0)):
            conv = wv22.CausalConv3d(8, 12, (kt, 3, 3), padding=(pt, 1, 1))
            conv._qwen21_rdna4_target = True
            with torch.no_grad():
                conv.weight.copy_(torch.randn_like(conv.weight))
                conv.bias.copy_(torch.randn_like(conv.bias))
            x = torch.randn((1, 8, 1, 16, 16), dtype=torch.float32)

            opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_wan_vae_conv2d_strip=False))
            ref = conv(x)
            opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_wan_vae_conv2d_strip=True))
            got = conv(x)
            assert (got - ref).abs().max().item() < 1e-5

            if kt == 3 and pt == 1:
                cache_tensor = torch.randn((1, 8, 2, 16, 16))
                opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_wan_vae_conv2d_strip=True))
                cl_got = [cache_tensor.clone()]
                got_cached = conv(x, cache_list=cl_got, cache_idx=0)
                opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_wan_vae_conv2d_strip=False))
                cl_ref = [cache_tensor.clone()]
                ref_cached = conv(x, cache_list=cl_ref, cache_idx=0)
                assert (got_cached - ref_cached).abs().max().item() < 1e-5

        # P2-1: Overlapping thread-local strip budgets MUST NOT interfere & global STRIP_ELEMS stays untouched!
        orig_strip = wv22.STRIP_ELEMS
        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(wan_strip_elems=65536))
        t1_in = threading.Event()
        t2_in = threading.Event()
        t1_exit = threading.Event()
        t2_check = threading.Event()
        seen_t2 = {}

        def _worker1():
            with opt_mod._scoped_wan_strip_elems(65536):
                t1_in.set()
                assert t2_in.wait(timeout=5.0)
            t1_exit.set()

        def _worker2():
            assert t1_in.wait(timeout=5.0)
            with opt_mod._scoped_wan_strip_elems(131072):
                t2_in.set()
                assert t1_exit.wait(timeout=5.0)
                seen_t2["budget"] = opt_mod._current_thread_strip_budget()
                seen_t2["global"] = wv22.STRIP_ELEMS
                t2_check.set()

        th1, th2 = threading.Thread(target=_worker1), threading.Thread(target=_worker2)
        th1.start(); th2.start()
        th1.join(timeout=5.0); th2.join(timeout=5.0)
        assert t2_check.is_set()
        assert seen_t2["budget"] == 131072, f"Overlapping scope corrupted thread 2 budget: {seen_t2}"
        assert seen_t2["global"] == orig_strip and wv22.STRIP_ELEMS == orig_strip
        assert opt_mod._current_thread_strip_budget() is None

        # Verify thread-local strip_apply matches exact head output!
        head = nn.Sequential(wv22.RMS_norm(16, images=False), nn.SiLU(), wv22.conv3x3(16, 4, temporal_kernel=1))
        with torch.no_grad():
            head[2].weight.copy_(torch.randn_like(head[2].weight))
            head[2].bias.copy_(torch.randn_like(head[2].bias))
        x_head = torch.randn((1, 16, 1, 48, 32), dtype=torch.float32)
        ref_h = head(x_head)
        with opt_mod._scoped_wan_strip_elems(16 * 8 * 32):
            got_h = wv22.strip_apply(head, x_head, halo=1)
        assert (got_h - ref_h).abs().max().item() < 1e-5

        # P1-2 + P2-9: Keyword call `vae.decode(z=)` works AND disabling ONLY ROCm MIOpen bypass keeps encode-side strip scope!
        orig_dec_saved = opt_mod._ORIG_HOOK_STATE["wan_decode"]
        orig_enc_saved = opt_mod._ORIG_HOOK_STATE["wan_encode"]
        seen_z = {}
        enc_chunk_max = {"elems": 0}
        opt_mod._ORIG_HOOK_STATE["wan_decode"] = lambda self, z: (seen_z.setdefault(getattr(self, "_tag", "u"), z.shape), z)[1]
        opt_mod._ORIG_HOOK_STATE["wan_encode"] = lambda self, x: wv22.strip_apply(
            lambda ch: (enc_chunk_max.__setitem__("elems", max(enc_chunk_max["elems"], ch.numel())), ch)[1],
            x,
            halo=0,
        )
        opt_mod.install_qwen21_rdna4_optimizations(
            opt_mod.Qwen21OptConfig(
                enable_wan_vae_conv2d_strip=True,
                enable_wan_vae_head_strip=True,
                enable_wan_vae_rocm_cudnn_guard=False,
                wan_strip_elems=65536,
            )
        )
        try:
            w_tag = wv22.WanVAE.__new__(wv22.WanVAE)
            w_tag._qwen21_rdna4_target = True
            w_tag._tag = "tagged"
            w_untag = wv22.WanVAE.__new__(wv22.WanVAE)
            w_untag._tag = "untagged"
            w_tag.decode(z=torch.zeros((1, 4, 8, 8)))
            w_untag.decode(z=torch.zeros((1, 4, 2, 8, 8)))
            assert seen_z["tagged"] == (1, 4, 8, 8) and seen_z["untagged"] == (1, 4, 2, 8, 8)
            w_tag.encode(torch.zeros((1, 16, 1, 128, 256)))  # 524288 elems > 65536 budget
            assert 0 < enc_chunk_max["elems"] <= 65536, (
                f"Encode-side strip_apply ignored wan_strip_elems when cuDNN guard disabled: max={enc_chunk_max['elems']}"
            )
        finally:
            opt_mod._ORIG_HOOK_STATE["wan_decode"] = orig_dec_saved
            opt_mod._ORIG_HOOK_STATE["wan_encode"] = orig_enc_saved
            opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_wan_vae_rocm_cudnn_guard=True))

        # Per-image estimate
        m_b1 = opt_mod.compute_wan_vae_memory_used_decode((1, 64, 64, 64), torch.bfloat16, lambda _: 2)
        m_b4 = opt_mod.compute_wan_vae_memory_used_decode((4, 64, 64, 64), torch.bfloat16, lambda _: 2)
        assert m_b1 == m_b4 and opt_mod.compute_wan_vae_memory_used_decode((1, 48, 21, 64, 64), torch.bfloat16, lambda _: 2) == 0

        print("[PASS] Suite 3: wan_vae (identical-cache parity + thread-local strip budget + keyword decode(z=))")

    # ------------------------------------------------------------------
    # Suite 4: Rotated-Domain Fusion + Nested params ConvRot + Non-Saturated Rows + NaN Guards
    # ------------------------------------------------------------------
    def test_rotated_domain_lora_fusion_and_guards():
        torch.manual_seed(99)

        assert fuse_mod._parse_convrot_cfg({}, "t", 256) == (False, 256)
        assert fuse_mod._parse_convrot_cfg({"params": {"convrot": True, "convrot_groupsize": 16}}, "t", 256) == (True, 16)
        assert fuse_mod._parse_convrot_cfg(
            {"convrot": False, "params": {"convrot": True, "convrot_groupsize": 16}}, "t", 256
        ) == (False, 256)
        assert fuse_mod._parse_convrot_cfg(
            {"convrot_groupsize": 64, "params": {"convrot": True, "convrot_groupsize": 16}}, "t", 256
        ) == (True, 64)

        for gs in (16, 64, 256):
            out_d, in_d, rank = 128, 256, 16
            W_orig = torch.randn((out_d, in_d), dtype=torch.float32) * 0.2
            w_q0, s0 = quantize_int8_convrot_weight(W_orig, gs)
            W_base_exact = dequantize_int8_convrot_weight(w_q0, s0, gs).float()

            lA_g = torch.randn((rank, in_d), dtype=torch.float32) * 0.1
            lB_g = torch.randn((out_d // 2, rank), dtype=torch.float32) * 0.1
            lA_p = torch.randn((rank, in_d), dtype=torch.float32) * 0.1
            lB_p = torch.randn((out_d // 2, rank), dtype=torch.float32) * 0.1
            lB_g[0].zero_()

            W_target = W_base_exact.clone()
            W_target[: out_d // 2].addmm_(lB_g, lA_g, alpha=1.25)
            W_target[out_d // 2 :].addmm_(lB_p, lA_p, alpha=0.75)

            q_rot, s_rot, _ = fuse_mod.fuse_int8_convrot_layer_rotated(
                w_q0,
                s0,
                [(lB_g, lA_g, 1.25, 0, out_d // 2), (lB_p, lA_p, 0.75, out_d // 2, out_d)],
                convrot=True,
                convrot_groupsize=gs,
            )
            W_rec_rot = dequantize_int8_convrot_weight(q_rot, s_rot, gs).float()
            q_ref, s_ref = quantize_int8_convrot_weight(W_target, gs)
            W_rec_ref = dequantize_int8_convrot_weight(q_ref, s_ref, gs).float()
            assert ((W_rec_rot - W_rec_ref).norm() / W_target.norm()).item() < 5e-4
            assert torch.equal(q_rot[0], w_q0[0]) and torch.equal(s_rot[0], s0[0])

        print("[PASS] Suite 4: rotated_domain_lora_fusion (nested params ConvRot + non-sat rows + accuracy)")

    # ------------------------------------------------------------------
    # Suite 5: 1-Pass Writer + File-Level _quantization_metadata + Orphan Rejection + 1D Canonicalization + format="pt" + Exact gate_up
    # ------------------------------------------------------------------
    def test_1pass_safetensors_writer_and_e2e_fusion():
        torch.manual_seed(2026)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)

            # 5A) P1-7 + P2-6 + P2-15 + R4-P2-1: File-level `_quantization_metadata` takes precedence over conflicting,
            #     invalid-UTF8, OR absent `.comfy_quant`, verifies non-zero LoRA row 1, AND always writes synced `.comfy_quant`!
            p_qm_src = tdir / "qm_src.safetensors"
            p_qm_bad_src = tdir / "qm_bad_utf8_src.safetensors"
            p_qm_only_src = tdir / "qm_only_src.safetensors"
            p_qm_lora = tdir / "qm_lora.safetensors"
            p_qm_dst = tdir / "qm_dst.safetensors"
            p_qm_bad_dst = tdir / "qm_bad_dst.safetensors"
            p_qm_only_dst = tdir / "qm_only_dst.safetensors"
            w_orig_4 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
            q4, s4 = quantize_int8_convrot_weight(w_orig_4, 4)
            cq_conflict = _encode_json_u8({"format": "int8_tensorwise", "convrot": False})
            cq_bad_utf8 = torch.tensor([0xFF, 0xFE, 0x00], dtype=torch.uint8)
            file_qm = json.dumps({"format_version": "1.0", "layers": {"l": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4}}})
            save_file(
                {"l.weight": q4, "l.weight_scale": s4, "l.comfy_quant": cq_conflict},
                str(p_qm_src),
                metadata={"format": "pt", "_quantization_metadata": file_qm, "author": "orig"},
            )
            save_file(
                {"l.weight": q4, "l.weight_scale": s4, "l.comfy_quant": cq_bad_utf8},
                str(p_qm_bad_src),
                metadata={"format": "pt", "_quantization_metadata": file_qm},
            )
            # Source specifying layer ONLY in `_quantization_metadata` + BOOL/F64/C64/FP8-FNUZ/F4 passthrough!
            extra_pt = {
                "l.weight": q4,
                "l.weight_scale": s4,
                "mask": torch.tensor([True, False, True], dtype=torch.bool),
                "meta_f64": torch.tensor([1.25, -2.5], dtype=torch.float64),
                "meta_c64": torch.tensor([1.0 + 2.0j, -0.5 + 0.25j], dtype=torch.complex64),
            }
            for k_ex, dt_attr in (
                ("meta_fnuz4", "float8_e4m3fnuz"),
                ("meta_fnuz5", "float8_e5m2fnuz"),
                ("meta_f4", "float4_e2m1fn_x2"),
            ):
                if hasattr(torch, dt_attr):
                    extra_pt[k_ex] = torch.tensor([0x12, 0x34], dtype=torch.uint8).view(getattr(torch, dt_attr))
            save_file(
                extra_pt,
                str(p_qm_only_src),
                metadata={"format": "pt", "_quantization_metadata": file_qm},
            )
            lora_a_4 = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
            lora_b_4 = torch.tensor([[0.0], [0.5]], dtype=torch.float32)
            save_file({"l.lora_A.weight": lora_a_4, "l.lora_B.weight": lora_b_4}, str(p_qm_lora))
            expected_row1 = torch.tensor([0.0, 1.0, 0.5, 0.0], dtype=torch.float32)
            for src_p, dst_p in ((p_qm_src, p_qm_dst), (p_qm_bad_src, p_qm_bad_dst), (p_qm_only_src, p_qm_only_dst)):
                fuse_mod.fuse_safetensors(src_p, p_qm_lora, dst_p, strength=1.0, device="cpu", mode="rotated")
                with safetensors.safe_open(str(dst_p), framework="pt", device="cpu") as nf:
                    # Non-vacuous check on row 1 (non-zero delta!): wrong precedence would have >0.25 error!
                    rec = dequantize_int8_convrot_weight(nf.get_tensor("l.weight"), nf.get_tensor("l.weight_scale"), 4)
                    assert (rec[0] - w_orig_4[0]).abs().max().item() < 0.02
                    assert (rec[1] - expected_row1).abs().max().item() < 0.03, (
                        f"File-level _quantization_metadata precedence failed on modified row 1: {rec[1]}"
                    )
                    # Written `.comfy_quant` MUST always be emitted & synced to effective metadata!
                    cq_out = json.loads(nf.get_tensor("l.comfy_quant").numpy().tobytes().decode("utf-8"))
                    assert cq_out.get("convrot") is True and cq_out.get("convrot_groupsize") == 4, (
                        f"Output .comfy_quant still contains stale descriptor: {cq_out}"
                    )
                    assert nf.metadata().get("format") == "pt", f"Overwrote format='pt': {nf.metadata()}"
            with safetensors.safe_open(str(p_qm_only_dst), framework="pt", device="cpu") as nfo:
                assert torch.equal(nfo.get_tensor("mask"), torch.tensor([True, False, True], dtype=torch.bool))
                assert torch.equal(nfo.get_tensor("meta_f64"), torch.tensor([1.25, -2.5], dtype=torch.float64))
                assert torch.equal(nfo.get_tensor("meta_c64"), torch.tensor([1.0 + 2.0j, -0.5 + 0.25j], dtype=torch.complex64))
                for k_ex in ("meta_fnuz4", "meta_fnuz5", "meta_f4"):
                    if k_ex in extra_pt:
                        assert torch.equal(nfo.get_tensor(k_ex).view(torch.uint8), extra_pt[k_ex].view(torch.uint8))
            with safetensors.safe_open(str(p_qm_dst), framework="pt", device="cpu") as nf0:
                assert nf0.metadata().get("author") == "orig"

            # 5B) P1-5: Unmatched & zero-strength 1D [out] scale MUST canonicalize to [out, 1] and pass Comfy Kitchen dequant!
            p_1d_src = tdir / "u1d_src.safetensors"
            p_1d_lora = tdir / "u1d_lora.safetensors"
            p_1d_dst = tdir / "u1d_dst.safetensors"
            p_1d_zero = tdir / "u1d_zero.safetensors"
            cq_plain = _encode_json_u8({"format": "int8_tensorwise", "convrot": False})
            w_rect = torch.tensor([[10, 20, 30], [-10, 5, -20]], dtype=torch.int8)
            s_1d = torch.tensor([0.1, 0.5], dtype=torch.float32)
            save_file(
                {
                    "a.weight": w_rect, "a.weight_scale": s_1d, "a.comfy_quant": cq_plain,
                    "u.weight": w_rect.clone(), "u.weight_scale": s_1d.clone(), "u.comfy_quant": cq_plain.clone(),
                },
                str(p_1d_src),
            )
            save_file({"a.lora_A.weight": torch.full((1, 3), 0.1), "a.lora_B.weight": torch.tensor([[0.2], [-0.3]])}, str(p_1d_lora))
            for out_p, st_v in ((p_1d_dst, 1.0), (p_1d_zero, 0.0)):
                fuse_mod.fuse_safetensors(p_1d_src, p_1d_lora, out_p, strength=st_v, device="cpu", mode="rotated")
                with safetensors.safe_open(str(out_p), framework="pt", device="cpu") as f1d:
                    for layer_n in ("a", "u"):
                        wq = f1d.get_tensor(f"{layer_n}.weight")
                        ws = f1d.get_tensor(f"{layer_n}.weight_scale")
                        assert ws.shape == (2, 1), f"1D scale not canonicalized on {layer_n} (strength={st_v}): {ws.shape}"
                        dq = TensorWiseINT8Layout.dequantize(
                            wq,
                            TensorWiseINT8Layout.Params(
                                scale=ws, orig_dtype=torch.float32, orig_shape=(2, 3), is_weight=True, convrot=False
                            ),
                        )
                        assert dq.shape == (2, 3)

            # 5C) P1-6: Orphan INT8 weight / scale missing `.comfy_quant` MUST be rejected!
            p_orphan = tdir / "orphan.safetensors"
            save_file(
                {
                    "a.weight": w_rect, "a.weight_scale": s_1d.unsqueeze(1), "a.comfy_quant": cq_plain,
                    "orphan.weight": w_rect.clone(), "orphan.weight_scale": s_1d.clone().unsqueeze(1),
                },
                str(p_orphan),
            )
            try:
                fuse_mod.fuse_safetensors(p_orphan, p_1d_lora, tdir / "orphan_out.safetensors", device="cpu")
                raise AssertionError("Orphan INT8 weight/scale survived preflight!")
            except ValueError:
                pass

            # 5D) P2-8: Exact-name LoRA targeting `blocks.0.img_mlp.gate_up` directly MUST be accepted!
            p_gu_src = tdir / "gu_src.safetensors"
            p_gu_lora = tdir / "gu_lora.safetensors"
            p_gu_dst = tdir / "gu_dst.safetensors"
            q_gu, s_gu = quantize_int8_convrot_weight(torch.randn((16, 16)) * 0.2, 16)
            cq_16 = _encode_json_u8({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16})
            save_file(
                {"blocks.0.img_mlp.gate_up.weight": q_gu, "blocks.0.img_mlp.gate_up.weight_scale": s_gu, "blocks.0.img_mlp.gate_up.comfy_quant": cq_16},
                str(p_gu_src),
            )
            save_file(
                {"transformer.blocks.0.img_mlp.gate_up.lora_A.weight": torch.randn((4, 16)) * 0.1, "transformer.blocks.0.img_mlp.gate_up.lora_B.weight": torch.randn((16, 4)) * 0.1},
                str(p_gu_lora),
            )
            stats_gu = fuse_mod.fuse_safetensors(p_gu_src, p_gu_lora, p_gu_dst, device="cpu")
            assert stats_gu["mean_cos"] > 0.999

            # 5F) P2-14: Quality stats MUST sample by active-layer counter (touching ONLY layer idx 1 must not return NaN!)
            p_idx1_src = tdir / "idx1_src.safetensors"
            p_idx1_lora = tdir / "idx1_lora.safetensors"
            p_idx1_dst = tdir / "idx1_dst.safetensors"
            save_file(
                {
                    "a0.weight": q_gu, "a0.weight_scale": s_gu, "a0.comfy_quant": cq_16,
                    "a1.weight": q_gu.clone(), "a1.weight_scale": s_gu.clone(), "a1.comfy_quant": cq_16.clone(),
                },
                str(p_idx1_src),
            )
            save_file(
                {"a1.lora_A.weight": torch.randn((4, 16)) * 0.1, "a1.lora_B.weight": torch.randn((16, 4)) * 0.1},
                str(p_idx1_lora),
            )
            stats_idx1 = fuse_mod.fuse_safetensors(p_idx1_src, p_idx1_lora, p_idx1_dst, device="cpu")
            assert math.isfinite(stats_idx1["mean_cos"]) and math.isfinite(stats_idx1["mean_rel"]), (
                f"Active layer index 1 yielded NaN stats: {stats_idx1}"
            )
            assert stats_idx1["mean_cos"] > 0.999

            # 5G) R4-P2-2 + R5-P2-4: Extreme finite scales (1e30 AND exact float32.max row) MUST NOT overflow to NaN!
            f32_max = torch.finfo(torch.float32).max
            for tag_e, q_e, s_e, la_e in (
                ("1e30", [[127, -90]], [[1e30]], [[1.0, -1.0]]),
                ("f32max", [[1, 0]], [[f32_max * 0.5]], [[f32_max * 0.5, 1.0]]),
            ):
                p_ext_src = tdir / f"ext_{tag_e}_src.safetensors"
                p_ext_lora = tdir / f"ext_{tag_e}_lora.safetensors"
                p_ext_dst = tdir / f"ext_{tag_e}_dst.safetensors"
                save_file(
                    {
                        "e.weight": torch.tensor(q_e, dtype=torch.int8),
                        "e.weight_scale": torch.tensor(s_e, dtype=torch.float32),
                        "e.comfy_quant": cq_plain,
                    },
                    str(p_ext_src),
                )
                save_file(
                    {"e.lora_A.weight": torch.tensor(la_e, dtype=torch.float32), "e.lora_B.weight": torch.tensor([[1.0]], dtype=torch.float32)},
                    str(p_ext_lora),
                )
                stats_ext = fuse_mod.fuse_safetensors(p_ext_src, p_ext_lora, p_ext_dst, device="cpu")
                assert math.isfinite(stats_ext["mean_cos"]) and math.isfinite(stats_ext["mean_rel"]), (
                    f"Extreme scale {tag_e} overflowed stats to NaN: {stats_ext}"
                )
                assert stats_ext["mean_cos"] > 0.999
                # R6-P2-7: Verify Comfy Kitchen's FP32 dequantizer produces finite weights (never inf)!
                with safetensors.safe_open(str(p_ext_dst), framework="pt", device="cpu") as fex:
                    dq_ex = TensorWiseINT8Layout.dequantize(
                        fex.get_tensor("e.weight"),
                        TensorWiseINT8Layout.Params(
                            scale=fex.get_tensor("e.weight_scale"),
                            orig_dtype=torch.float32,
                            orig_shape=(1, 2),
                            is_weight=True,
                            convrot=False,
                        ),
                    )
                    assert torch.isfinite(dq_ex).all(), f"Comfy Kitchen FP32 dequantizer overflowed on {tag_e}: {dq_ex}"

            # 5H) R4-P2-10 + R5-P2-6: KeyboardInterrupt right after mkstemp (before Path() or os.fdopen) MUST close fd & unlink temp!
            fd_dir = tdir / "fdopen_abort"
            fd_dir.mkdir()
            orig_fdopen = fuse_mod.os.fdopen
            orig_path_cls = fuse_mod.Path
            for fail_stage in ("path_wrap", "fdopen"):
                leaked_fd = {"fd": None}
                orig_mkstemp = fuse_mod.tempfile.mkstemp
                def _spy_mkstemp(*a, **kw):
                    fd, p = orig_mkstemp(*a, **kw)
                    leaked_fd["fd"] = fd
                    return fd, p
                def _boom_fdopen(fd, *a, **kw):
                    raise KeyboardInterrupt("simulated interrupt at fdopen")
                def _boom_path(val):
                    if isinstance(val, str) and val.endswith(".tmp.st"):
                        raise KeyboardInterrupt("simulated interrupt between mkstemp and Path")
                    return orig_path_cls(val)
                fuse_mod.tempfile.mkstemp = _spy_mkstemp
                if fail_stage == "fdopen":
                    fuse_mod.os.fdopen = _boom_fdopen
                else:
                    fuse_mod.Path = _boom_path
                try:
                    try:
                        fuse_mod.DirectStreamingSafetensorsWriter(orig_path_cls(fd_dir / "out.safetensors"), [("x", "F32", (1,))])
                        raise AssertionError(f"Expected KeyboardInterrupt at {fail_stage}!")
                    except KeyboardInterrupt:
                        pass
                finally:
                    fuse_mod.tempfile.mkstemp = orig_mkstemp
                    fuse_mod.os.fdopen = orig_fdopen
                    fuse_mod.Path = orig_path_cls
                assert list(fd_dir.iterdir()) == [], f"Temp file leaked on {fail_stage}: {list(fd_dir.iterdir())}"
                assert leaked_fd["fd"] is not None
                try:
                    os.fstat(leaked_fd["fd"])
                    raise AssertionError(f"Raw fd {leaked_fd['fd']} was NOT closed on {fail_stage}!")
                except OSError:
                    pass

            # 5E) Destination alias + invalid --comfy-root + KeyboardInterrupt cleanup
            for bad_dst in (p_qm_src, p_qm_lora):
                try:
                    fuse_mod.fuse_safetensors(p_qm_src, p_qm_lora, bad_dst, device="cpu")
                    raise AssertionError("Destination aliasing input was accepted!")
                except ValueError:
                    pass
            try:
                fuse_mod._bootstrap_comfy_path(["--comfy-root", str(tdir / "missing_comfy")])
                raise AssertionError("Invalid --comfy-root fell through!")
            except SystemExit:
                pass

        print("[PASS] Suite 5: 1-pass writer & fuser (_quantization_metadata + orphan reject + 1D canonical + format=pt + exact gate_up)")

    # ------------------------------------------------------------------
    # Suite 6: Vision BLAKE2b Cache + Real NODE_CLASS_MAPPINGS["TextEncodeQwenImage21"] Coverage (P1-1)
    # ------------------------------------------------------------------
    def test_vision_cache_and_live_node_registration():
        import comfy.text_encoders.qwen3vl as q3vl
        import comfy_extras.nodes_qwen as nodes_qwen
        import nodes as comfy_nodes

        # Start from clean unwrapped state before capturing true upstream descriptors!
        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_vision_call_dedup=False))
        # Load built-in nodes_qwen via ComfyUI's real loader (creates separate module in NODE_CLASS_MAPPINGS!)
        asyncio.run(comfy_nodes.load_custom_node(str(comfy_root / "comfy_extras" / "nodes_qwen.py"), module_parent="comfy_extras"))
        registered_te = comfy_nodes.NODE_CLASS_MAPPINGS["TextEncodeQwenImage21"]
        orig_reg_exec = registered_te.__dict__["execute"]
        orig_imp_exec = nodes_qwen.TextEncodeQwenImage21.__dict__["execute"]

        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_vision_call_dedup=True))
        # P1-1: BOTH the live NODE_CLASS_MAPPINGS class AND the imported module class MUST be wrapped!
        assert registered_te.__dict__["execute"] is not orig_reg_exec, (
            "NODE_CLASS_MAPPINGS['TextEncodeQwenImage21'].execute was NOT wrapped!"
        )
        assert nodes_qwen.TextEncodeQwenImage21.__dict__["execute"] is not orig_imp_exec

        # Shared NumPy backing-array write MUST invalidate BLAKE2b vision cache!
        calls = {"n": 0}

        class _FakeQwen3VL(q3vl.Qwen3VL):
            def __init__(self):
                nn.Module.__init__(self)
                self.visual = nn.Identity()

        fq = _FakeQwen3VL()
        orig_saved = opt_mod._ORIG_HOOK_STATE["qwen_preprocess_embed"]

        def _stub_orig_pre(self, embed, device):
            calls["n"] += 1
            d = embed["data"]
            return d.mean().unsqueeze(0).clone(), {"grid": torch.tensor([[1, 2, 2]]), "deepstack": [d.sum().unsqueeze(0).clone()]}

        opt_mod._ORIG_HOOK_STATE["qwen_preprocess_embed"] = _stub_orig_pre
        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_vision_call_dedup=True))
        try:
            np_arr = np.ones((1, 8, 8, 3), dtype=np.float32)
            t_shared = torch.from_numpy(np_arr)
            with opt_mod.call_local_vision_cache():
                m1, _ = fq.preprocess_embed({"type": "image", "data": t_shared}, "cpu")
                m2, _ = fq.preprocess_embed({"type": "image", "data": t_shared}, "cpu")
                assert calls["n"] == 1 and torch.equal(m1, m2)
                np_arr[...] = 5.0
                m3, _ = fq.preprocess_embed({"type": "image", "data": t_shared}, "cpu")
                assert calls["n"] == 2 and abs(m3.item() - 5.0) < 1e-5
        finally:
            opt_mod._ORIG_HOOK_STATE["qwen_preprocess_embed"] = orig_saved
            opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_vision_call_dedup=False))

        # Restoring restores BOTH classes to raw classmethod descriptors!
        assert registered_te.__dict__["execute"] is orig_reg_exec
        assert isinstance(registered_te.__dict__["execute"], classmethod)
        assert nodes_qwen.TextEncodeQwenImage21.__dict__["execute"] is orig_imp_exec
        print("[PASS] Suite 6: vision_cache + live NODE_CLASS_MAPPINGS['TextEncodeQwenImage21'] wrap & restore")

    # ------------------------------------------------------------------
    # Suite 7: Qwen3VL Lock Serialization (incl. MiniMax Co-installed generate vs encode P1-3) & dtype Contract
    # ------------------------------------------------------------------
    def test_qwen3vl_lock_and_minimax_generate_overlap():
        import comfy.model_management as mm
        import comfy.ops as comfy_ops
        import comfy.text_encoders.minimax as minimax_te
        import comfy.text_encoders.qwen3vl as q3vl

        class _MockMPLinear(nn.Module, comfy_ops.MixedPrecisionOp):
            def __init__(self):
                super().__init__()
                self.quant_format = "asym_w4a8_int8"
                self._full_precision_mm = True
                self.comfy_force_cast_weights = True
                self.comfy_force_forward = False
                self.weight_function = []
                self.bias_function = []
                self._combined_linear = None

            def can_use_quantized_matmul(self, disabled):
                return self.quant_format not in disabled

        class _StubQwen3VL(q3vl.Qwen3VL):
            def __init__(self):
                nn.Module.__init__(self)
                self.lin_a = _MockMPLinear()

        class _OuterClip(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.transformer = inner

        model = _StubQwen3VL()
        # P1-3: Attach LowVramPatch-like objects (no __len__) on standalone + combined_linear sibling!
        class _FakeLowVramPatch:
            pass

        class _FakeCombined:
            def __init__(self, linears):
                self.linears = linears

        model.lin_lv = _MockMPLinear()
        model.lin_lv.weight_lowvram_function = _FakeLowVramPatch()
        model.lin_sib_clean = _MockMPLinear()
        model.lin_sib_lv = _MockMPLinear()
        model.lin_sib_lv.bias_lowvram_function = _FakeLowVramPatch()
        grp = _FakeCombined([model.lin_sib_clean, model.lin_sib_lv])
        model.lin_sib_clean._combined_linear = grp
        model.lin_sib_lv._combined_linear = grp
        outer = _OuterClip(model)

        opt_mod.install_qwen21_rdna4_optimizations(
            opt_mod.Qwen21OptConfig(enable_qwen3vl_quantized_mm=True, qwen3vl_allow_fp32_embed_bf16_cast=False)
        )
        orig_q_fwd_saved = opt_mod._ORIG_HOOK_STATE["qwen_forward"]
        orig_get_dev = mm.get_torch_device
        orig_sup_int8 = mm.supports_int8_compute
        orig_dis_qf = comfy_ops.get_disabled_quant_formats
        orig_sup_bf16 = opt_mod._supports_bf16_device
        orig_res_dev = opt_mod._resolve_exec_device

        observed = {}
        seen_fp_flags = {}

        def _stub_q(self, input_ids, attention_mask=None, embeds=None, num_tokens=None,
                    intermediate_output=None, final_layer_norm_intermediate=True,
                    dtype=None, embeds_info=[], **kwargs):
            observed[kwargs["tag"]] = (dtype, embeds.dtype if embeds is not None else None)
            seen_fp_flags[kwargs["tag"]] = (
                self.lin_a._full_precision_mm,
                self.lin_lv._full_precision_mm,
                self.lin_sib_clean._full_precision_mm,
                self.lin_sib_lv._full_precision_mm,
            )
            return "ok"

        opt_mod._ORIG_HOOK_STATE["qwen_forward"] = _stub_q
        opt_mod.install_qwen21_rdna4_optimizations(
            opt_mod.Qwen21OptConfig(enable_qwen3vl_quantized_mm=True, qwen3vl_allow_fp32_embed_bf16_cast=False)
        )
        try:
            mm.get_torch_device = lambda: torch.device("cuda", 0)
            mm.supports_int8_compute = lambda dev: True
            comfy_ops.get_disabled_quant_formats = lambda dev: set()
            opt_mod._supports_bf16_device = lambda dev: True
            opt_mod._resolve_exec_device = lambda *a, **kw: torch.device("cuda", 0)

            fp32_emb = torch.zeros((1, 2, 4), dtype=torch.float32)
            model.forward(None, embeds=fp32_emb, dtype=None, tag="no_cast")
            model.forward(None, embeds=fp32_emb, dtype=torch.bfloat16, tag="explicit_cast")
            assert observed["no_cast"] == (torch.bfloat16, torch.float32)
            assert observed["explicit_cast"] == (torch.bfloat16, torch.bfloat16)
            # lin_a unlocked (False), but lin_lv & BOTH combined_linear siblings stayed FP32 (True)!
            assert seen_fp_flags["no_cast"] == (False, True, True, True), (
                f"LowVramPatch / combined_linear guard failed: {seen_fp_flags['no_cast']}"
            )
        finally:
            opt_mod._ORIG_HOOK_STATE["qwen_forward"] = orig_q_fwd_saved
            mm.get_torch_device = orig_get_dev
            mm.supports_int8_compute = orig_sup_int8
            comfy_ops.get_disabled_quant_formats = orig_dis_qf
            opt_mod._supports_bf16_device = orig_sup_bf16
            opt_mod._resolve_exec_device = orig_res_dev
            opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_qwen3vl_quantized_mm=True))

        # P1-1 + R4-P1-1 + R4-P1-2 + R4-P2-8:
        # 1) Disabling quantized_mm MID-ENCODE blocks BOTH a concurrent generator AND a concurrent second encode!
        # 2) Disabling MID-GENERATION blocks a concurrent second generation!
        # 3) Disabling & re-enabling NEVER overwrites a wrapper installed later by another extension!
        dis_enc_entered = threading.Event()
        dis_enc_release = threading.Event()
        dis_gen_entered = threading.Event()
        second_enc_entered = threading.Event()
        second_enc_seen = {}

        def _mid_disable_stub_q(self, *a, **kw):
            if kw.get("call_id") == 2:
                second_enc_seen["fp_at_entry"] = self.lin_a._full_precision_mm
                second_enc_entered.set()
                return "ok2"
            dis_enc_entered.set()
            assert dis_enc_release.wait(timeout=5.0)
            return "ok1"

        opt_mod._ORIG_HOOK_STATE["qwen_forward"] = _mid_disable_stub_q
        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_qwen3vl_quantized_mm=True))
        try:
            mm.get_torch_device = lambda: torch.device("cuda", 0)
            mm.supports_int8_compute = lambda dev: True
            comfy_ops.get_disabled_quant_formats = lambda dev: set()
            opt_mod._supports_bf16_device = lambda dev: True
            opt_mod._resolve_exec_device = lambda *a, **kw: torch.device("cuda", 0)

            t_enc = threading.Thread(target=lambda: model.forward(torch.zeros((1, 4), dtype=torch.long), call_id=1))
            t_enc.start()
            assert dis_enc_entered.wait(timeout=5.0)
            assert model.lin_a._full_precision_mm is False
            # Disable quantized_mm while encode 1 is actively holding modified flags!
            opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_qwen3vl_quantized_mm=False))

            # Concurrent encode 2 AND concurrent generation MUST BOTH wait until encode 1 restores `_full_precision_mm == True`!
            t_enc2 = threading.Thread(target=lambda: model.forward(torch.zeros((1, 4), dtype=torch.long), call_id=2))
            def _t_gen_after_disable():
                with comfy_ops.use_quantized_matmul(outer, torch.device("cuda", 0)):
                    dis_gen_entered.set()
            t_gen = threading.Thread(target=_t_gen_after_disable)
            t_enc2.start()
            t_gen.start()
            assert not second_enc_entered.wait(timeout=0.05), "Second encode bypassed lock after disable!"
            assert not dis_gen_entered.wait(timeout=0.05), "Generator overlapped active encode after disable!"
            dis_enc_release.set()
            t_enc.join(timeout=5.0)
            t_enc2.join(timeout=5.0)
            t_gen.join(timeout=5.0)
            assert second_enc_entered.is_set() and second_enc_seen["fp_at_entry"] is True, (
                f"Second encode observed dirty flag: {second_enc_seen}"
            )
            assert dis_gen_entered.is_set() and model.lin_a._full_precision_mm is True

            # R4-P1-2b: Disabling during an active generation MUST still serialize a concurrent second generation!
            g1_in, g1_rel, g2_in = threading.Event(), threading.Event(), threading.Event()
            def _g1():
                with comfy_ops.use_quantized_matmul(outer, torch.device("cuda", 0)):
                    g1_in.set()
                    assert g1_rel.wait(timeout=5.0)
            def _g2():
                with comfy_ops.use_quantized_matmul(outer, torch.device("cuda", 0)):
                    g2_in.set()
            tg1 = threading.Thread(target=_g1)
            tg1.start()
            assert g1_in.wait(timeout=5.0)
            opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_qwen3vl_quantized_mm=False))
            tg2 = threading.Thread(target=_g2)
            tg2.start()
            assert not g2_in.wait(timeout=0.05), "Second generation overlapped active generation after disable!"
            g1_rel.set()
            tg1.join(timeout=5.0); tg2.join(timeout=5.0)
            assert g2_in.is_set() and model.lin_a._full_precision_mm is True

            # R4-P2-8: Wrapping `comfy_ops.use_quantized_matmul` by a later extension MUST survive disable & re-enable!
            prev_uqm = comfy_ops.use_quantized_matmul
            ext_calls = {"n": 0}
            @contextlib.contextmanager
            def _later_ext_uqm(m, d):
                ext_calls["n"] += 1
                with prev_uqm(m, d):
                    yield
            comfy_ops.use_quantized_matmul = _later_ext_uqm
            try:
                opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_qwen3vl_quantized_mm=False))
                assert comfy_ops.use_quantized_matmul is _later_ext_uqm, "Disable clobbered later extension wrapper!"
                opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_qwen3vl_quantized_mm=True))
                assert comfy_ops.use_quantized_matmul is _later_ext_uqm, "Re-enable clobbered later extension wrapper!"
                with comfy_ops.use_quantized_matmul(outer, torch.device("cuda", 0)):
                    pass
                assert ext_calls["n"] == 1
            finally:
                comfy_ops.use_quantized_matmul = prev_uqm

            # R5-P1-2: First install with quantized_mm=False -> external wrapper on use_quantized_matmul -> enable True
            #          MUST chain ON TOP of external wrapper AND serialize overlapping generations!
            saved_uqm_live = comfy_ops.use_quantized_matmul
            saved_uqm_orig = opt_mod._ORIG_HOOK_STATE.get("ops_use_quantized_matmul")
            saved_uqm_wrap = opt_mod._INSTALLED_WRAPPERS.pop("ops_use_quantized_matmul", None)
            base_uqm = saved_uqm_orig
            ext_before_calls = {"n": 0}
            @contextlib.contextmanager
            def _ext_before_enable(m, d):
                ext_before_calls["n"] += 1
                with base_uqm(m, d):
                    yield
            comfy_ops.use_quantized_matmul = _ext_before_enable
            try:
                opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_qwen3vl_quantized_mm=True))
                eg1_in, eg1_rel, eg2_in = threading.Event(), threading.Event(), threading.Event()
                def _eg1():
                    with comfy_ops.use_quantized_matmul(outer, torch.device("cuda", 0)):
                        eg1_in.set()
                        assert eg1_rel.wait(timeout=5.0)
                def _eg2():
                    with comfy_ops.use_quantized_matmul(outer, torch.device("cuda", 0)):
                        eg2_in.set()
                te1 = threading.Thread(target=_eg1)
                te1.start()
                assert eg1_in.wait(timeout=5.0)
                te2 = threading.Thread(target=_eg2)
                te2.start()
                assert not eg2_in.wait(timeout=0.05), "Enabling after external wrapper skipped serialization!"
                eg1_rel.set()
                te1.join(timeout=5.0); te2.join(timeout=5.0)
                assert eg2_in.is_set() and ext_before_calls["n"] == 2 and model.lin_a._full_precision_mm is True
            finally:
                comfy_ops.use_quantized_matmul = saved_uqm_live
                if saved_uqm_orig is not None:
                    opt_mod._ORIG_HOOK_STATE["ops_use_quantized_matmul"] = saved_uqm_orig
                if saved_uqm_wrap is not None:
                    opt_mod._INSTALLED_WRAPPERS["ops_use_quantized_matmul"] = saved_uqm_wrap

            # R4-P1-3 + R4-P2-11 + R5-P2-7: Unconditional PH3ImageQwen3VL REAL TextConnector.forward + proj lock coverage!
            opt_mod._ORIG_HOOK_STATE["qwen_forward"] = lambda self, *a, **kw: ("x", torch.ones((1, 2, 3, 2), dtype=torch.float32))
            m_ph3_sa = minimax_te.PH3ImageQwen3VL.__new__(minimax_te.PH3ImageQwen3VL)
            nn.Module.__init__(m_ph3_sa)
            m_ph3_sa.lin = _MockMPLinear()
            real_conn = minimax_te.TextConnector(
                in_channels=4, out_channels=4, dtype=torch.float32, device="cpu", operations=comfy_ops.manual_cast
            )
            with torch.no_grad():
                real_conn.input_mean.zero_()
                real_conn.input_std.fill_(1.0)
                real_conn.proj.weight.copy_(torch.eye(4))
                real_conn.output_mean.zero_()
                real_conn.output_std.fill_(1.0)
                real_conn.sink_embedding.zero_()
            m_ph3_sa.text_connector = real_conn
            outer_ph3_sa = _OuterClip(m_ph3_sa)
            conn_in, conn_rel, gen_attempting, gen_during_conn = (
                threading.Event(),
                threading.Event(),
                threading.Event(),
                threading.Event(),
            )
            conn_seen = {}
            def _pause_proj_hook(mod, inp):
                conn_in.set()
                assert conn_rel.wait(timeout=5.0)
                conn_seen["fp_in_real_proj"] = m_ph3_sa.lin._full_precision_mm
            h_proj = real_conn.proj.register_forward_pre_hook(_pause_proj_hook)
            try:
                tp = threading.Thread(target=lambda: m_ph3_sa.forward(torch.zeros((1, 3), dtype=torch.long)))
                tp.start()
                assert conn_in.wait(timeout=5.0)
                def _gen_vs_conn():
                    gen_attempting.set()
                    with comfy_ops.use_quantized_matmul(outer_ph3_sa, torch.device("cuda", 0)):
                        gen_during_conn.set()
                tgc = threading.Thread(target=_gen_vs_conn)
                tgc.start()
                assert gen_attempting.wait(timeout=5.0)
                assert not gen_during_conn.wait(timeout=0.05), (
                    "Generation entered while PH3ImageQwen3VL was inside real TextConnector.proj!"
                )
                conn_rel.set()
                tp.join(timeout=5.0); tgc.join(timeout=5.0)
                assert gen_during_conn.is_set() and conn_seen.get("fp_in_real_proj") is True
            finally:
                h_proj.remove()

            # R6-P2-6: preprocess_embed (self.visual) MUST be serialized against concurrent use_quantized_matmul!
            vis_in, vis_rel, vis_gen_att, vis_gen_in = (
                threading.Event(),
                threading.Event(),
                threading.Event(),
                threading.Event(),
            )
            vis_seen = {}
            orig_pre_s = opt_mod._ORIG_HOOK_STATE["qwen_preprocess_embed"]
            def _blocking_pre(self, embed, device):
                vis_in.set()
                assert vis_rel.wait(timeout=5.0)
                vis_seen["fp_in_visual"] = self.lin_a._full_precision_mm
                return (torch.zeros((1, 2)), {"grid": torch.zeros((1, 3)), "deepstack": []})
            opt_mod._ORIG_HOOK_STATE["qwen_preprocess_embed"] = _blocking_pre
            try:
                t_pre = threading.Thread(target=lambda: model.preprocess_embed({"type": "text"}, "cpu"))
                t_pre.start()
                assert vis_in.wait(timeout=5.0)
                def _gen_vs_vis():
                    vis_gen_att.set()
                    with comfy_ops.use_quantized_matmul(outer, torch.device("cuda", 0)):
                        vis_gen_in.set()
                tgv = threading.Thread(target=_gen_vs_vis)
                tgv.start()
                assert vis_gen_att.wait(timeout=5.0)
                assert not vis_gen_in.wait(timeout=0.05), "use_quantized_matmul overlapped preprocess_embed!"
                vis_rel.set()
                t_pre.join(timeout=5.0); tgv.join(timeout=5.0)
                assert vis_gen_in.is_set() and vis_seen.get("fp_in_visual") is True
            finally:
                opt_mod._ORIG_HOOK_STATE["qwen_preprocess_embed"] = orig_pre_s
        finally:
            opt_mod._ORIG_HOOK_STATE["qwen_forward"] = orig_q_fwd_saved
            mm.get_torch_device = orig_get_dev
            mm.supports_int8_compute = orig_sup_int8
            comfy_ops.get_disabled_quant_formats = orig_dis_qf
            opt_mod._supports_bf16_device = orig_sup_bf16
            opt_mod._resolve_exec_device = orig_res_dev
            opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_qwen3vl_quantized_mm=True))

        # P1-2 + P1-3 + P2-16: BOTH install orders (minimax_first AND qwen21_first) + PH3 real text_connector!
        minimax_hooks_path = repo_root.parent / "ComfyUI-MiniMaxH3-RDNA4" / "rdna4_hooks.py"
        if minimax_hooks_path.is_file():
            mm_hooks = _load_module_by_path("minimax_test_hooks_gen_overlap", minimax_hooks_path)
            orig_mm_raw = minimax_te.MiniMaxQwen3VL.__dict__["forward"]
            orig_q_raw = opt_mod._ORIG_HOOK_STATE["qwen_forward"]
            orig_hip = torch.version.hip
            orig_cuda_avail = torch.cuda.is_available
            orig_mm_adv = mm_hooks._log_wddm_advisory
            orig_mm_res = mm_hooks._resolve_exec_device
            orig_q21_adv = opt_mod._log_wddm_advisory

            for order in ("minimax_first", "qwen21_first"):
                enc_entered = threading.Event()
                gen_entered = threading.Event()
                enc_release = threading.Event()
                gen_seen = {}
                ph3_seen = {}

                def _blocking_base_fwd(self, *a, **kw):
                    if isinstance(self, minimax_te.PH3ImageQwen3VL):
                        ph3_seen["fp_during_encode"] = self.lin._full_precision_mm
                        return ("x", torch.zeros((1, 1)))
                    enc_entered.set()
                    assert enc_release.wait(timeout=5.0)
                    return ("x", "h")

                try:
                    mm.get_torch_device = lambda: torch.device("cuda", 0)
                    mm.supports_int8_compute = lambda dev: True
                    comfy_ops.get_disabled_quant_formats = lambda dev: set()
                    torch.version.hip = "7.2-test"
                    torch.cuda.is_available = lambda: True
                    mm_hooks._log_wddm_advisory = lambda *a, **kw: None
                    mm_hooks._resolve_exec_device = lambda *a, **kw: torch.device("cuda", 0)
                    opt_mod._log_wddm_advisory = lambda *a, **kw: None

                    q3vl.Qwen3VL.forward = _blocking_base_fwd
                    opt_mod._ORIG_HOOK_STATE["qwen_forward"] = _blocking_base_fwd
                    minimax_te.MiniMaxQwen3VL.forward = orig_mm_raw
                    mm_hooks._CONFIG = mm_hooks.HookConfig(False, False, True, True, 0.60, (), "not_initialized")
                    opt_mod._CONFIG = opt_mod.HookConfig(
                        False, False, False, False, False, False, False, 128, None, (), "not_initialized"
                    )
                    if order == "minimax_first":
                        assert mm_hooks.install_rdna4_hooks() is True
                        assert opt_mod.install_rdna4_hooks() is True
                    else:
                        assert opt_mod.install_rdna4_hooks() is True
                        assert mm_hooks.install_rdna4_hooks() is True

                    # R5-P1-1 + R6-P1-1: Decorate MiniMaxQwen3VL.forward with BOTH a decoy `_get_encoder_lock`
                    #                    @functools.wraps wrapper AND a functools.partial wrapper AFTER install!
                    mm_wrapped_inner = minimax_te.MiniMaxQwen3VL.forward
                    decoy_ns = {"functools": functools, "_get_encoder_lock": lambda m: threading.RLock()}
                    exec(
                        "def _make(inner):\n"
                        "    @functools.wraps(inner)\n"
                        "    def _decoy_wraps(self, *a, **kw):\n"
                        "        return inner(self, *a, **kw)\n"
                        "    return _decoy_wraps\n",
                        decoy_ns,
                    )
                    decoy_wrapped = decoy_ns["_make"](mm_wrapped_inner)
                    minimax_te.MiniMaxQwen3VL.forward = decoy_wrapped
                    found_cls, found_getter = opt_mod._get_minimax_encoder_lock_getter()
                    assert found_cls is minimax_te.MiniMaxQwen3VL and found_getter is mm_hooks._get_encoder_lock, (
                        f"[{order}] Decoy _get_encoder_lock shadowed real MiniMax getter!"
                    )
                    # Also verify functools.partial wrapper!
                    p_wrap = functools.partial(lambda fn, self, *a, **kw: fn(self, *a, **kw), mm_wrapped_inner)
                    minimax_te.MiniMaxQwen3VL.forward = p_wrap
                    found_cls2, found_getter2 = opt_mod._get_minimax_encoder_lock_getter()
                    assert found_cls2 is minimax_te.MiniMaxQwen3VL and found_getter2 is mm_hooks._get_encoder_lock, (
                        f"[{order}] functools.partial hid real MiniMax getter!"
                    )
                    minimax_te.MiniMaxQwen3VL.forward = decoy_wrapped

                    # A) Exact MiniMaxQwen3VL encode vs use_quantized_matmul (even after Qwen21 disables mid-encode!)
                    m_mm = minimax_te.MiniMaxQwen3VL.__new__(minimax_te.MiniMaxQwen3VL)
                    nn.Module.__init__(m_mm)
                    m_mm.lin = _MockMPLinear()
                    outer_mm = _OuterClip(m_mm)

                    def _t_mm_enc():
                        m_mm.forward(torch.zeros((1, 4), dtype=torch.long))

                    def _t_mm_gen():
                        assert enc_entered.wait(timeout=5.0)
                        with comfy_ops.use_quantized_matmul(outer_mm, torch.device("cuda", 0)):
                            gen_entered.set()
                            gen_seen["inside"] = m_mm.lin._full_precision_mm
                        gen_seen["after"] = m_mm.lin._full_precision_mm

                    t1, t2 = threading.Thread(target=_t_mm_enc), threading.Thread(target=_t_mm_gen)
                    t1.start(); t2.start()
                    assert enc_entered.wait(timeout=5.0)
                    # Disable Qwen21 mid-MiniMax-encode to prove use_quantized_matmul stays serialized!
                    opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_qwen3vl_quantized_mm=False))
                    assert not gen_entered.wait(timeout=0.05), f"[{order}] MiniMax generate overlapped MiniMax encode lock!"
                    enc_release.set()
                    t1.join(timeout=5.0); t2.join(timeout=5.0)
                    assert gen_entered.is_set()
                    assert gen_seen["inside"] is False and gen_seen["after"] is True
                    assert m_mm.lin._full_precision_mm is True, f"[{order}] MiniMax _full_precision_mm leaked False!"

                    # B) R4-P1-3: PH3ImageQwen3VL paused inside real text_connector MUST still block generation in both orders!
                    opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_qwen3vl_quantized_mm=True))
                    m_ph3 = minimax_te.PH3ImageQwen3VL.__new__(minimax_te.PH3ImageQwen3VL)
                    nn.Module.__init__(m_ph3)
                    m_ph3.lin = _MockMPLinear()
                    outer_ph3 = _OuterClip(m_ph3)
                    ph3_conn_in, ph3_conn_rel, ph3_gen_done = threading.Event(), threading.Event(), threading.Event()
                    def _pausing_ph3_conn(h):
                        ph3_conn_in.set()
                        assert ph3_conn_rel.wait(timeout=5.0)
                        ph3_seen["fp_in_connector"] = m_ph3.lin._full_precision_mm
                        return h
                    m_ph3.text_connector = _pausing_ph3_conn

                    te = threading.Thread(target=lambda: m_ph3.forward(torch.zeros((1, 4), dtype=torch.long)))
                    te.start()
                    assert ph3_conn_in.wait(timeout=5.0)
                    def _t_ph3_gen():
                        with comfy_ops.use_quantized_matmul(outer_ph3, torch.device("cuda", 0)):
                            ph3_gen_done.set()
                    tg = threading.Thread(target=_t_ph3_gen)
                    tg.start()
                    assert not ph3_gen_done.wait(timeout=0.05), f"[{order}] Generation overlapped PH3 text_connector!"
                    ph3_conn_rel.set()
                    te.join(timeout=5.0); tg.join(timeout=5.0)
                    assert ph3_gen_done.is_set()
                    assert ph3_seen.get("fp_during_encode") is True and ph3_seen.get("fp_in_connector") is True, (
                        f"[{order}] PH3ImageQwen3VL observed mutated _full_precision_mm={ph3_seen}!"
                    )
                finally:
                    q3vl.Qwen3VL.forward = orig_q_raw
                    opt_mod._ORIG_HOOK_STATE["qwen_forward"] = orig_q_raw
                    minimax_te.MiniMaxQwen3VL.forward = orig_mm_raw
                    mm.get_torch_device = orig_get_dev
                    mm.supports_int8_compute = orig_sup_int8
                    comfy_ops.get_disabled_quant_formats = orig_dis_qf
                    torch.version.hip = orig_hip
                    torch.cuda.is_available = orig_cuda_avail
                    mm_hooks._log_wddm_advisory = orig_mm_adv
                    mm_hooks._resolve_exec_device = orig_mm_res
                    opt_mod._log_wddm_advisory = orig_q21_adv
                    opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig())
            dual_status = "with sibling ComfyUI-MiniMaxH3-RDNA4 (both orders)"
        else:
            dual_status = "standalone checkout (sibling ComfyUI-MiniMaxH3-RDNA4 absent; dual-plugin order test skipped)"

        print(f"[PASS] Suite 7: qwen3vl/PH3 lock & mid-disable serialization + wrapper preservation ({dual_status})")

    # ------------------------------------------------------------------
    # Suite 8: Thread-Local ROCm MIOpen Bypass (ZERO global cudnn mutation!) & --cpu Selected Device Gate
    # ------------------------------------------------------------------
    def test_cudnn_and_cpu_mode_gate():
        import comfy.model_management as mm

        orig_hip = torch.version.hip
        orig_enabled = torch.backends.cudnn.enabled
        orig_cuda_avail = torch.cuda.is_available
        orig_cfg = opt_mod._CONFIG
        try:
            torch.version.hip = "6.4-test"
            torch.backends.cudnn.enabled = True
            entered = threading.Event()
            release = threading.Event()
            other_seen = {}

            def _scoped_thread():
                with opt_mod.rocm_miopen_bypass(True):
                    assert opt_mod._in_rocm_miopen_bypass() is True
                    assert torch.backends.cudnn.enabled is True
                    entered.set()
                    assert release.wait(timeout=5.0)
                assert opt_mod._in_rocm_miopen_bypass() is False

            th = threading.Thread(target=_scoped_thread)
            th.start()
            assert entered.wait(timeout=5.0)
            other_seen["cudnn"] = torch.backends.cudnn.enabled
            other_seen["bypass"] = opt_mod._in_rocm_miopen_bypass()
            release.set()
            th.join(timeout=5.0)
            assert other_seen["cudnn"] is True, "Global torch.backends.cudnn.enabled was mutated across threads!"
            assert other_seen["bypass"] is False, "Thread-local MIOpen bypass leaked to unrelated thread!"

            # R4-P2-3: Enabling ROCm MIOpen bypass ALONE (strip=False) MUST still dispatch tagged Conv2d via _conv2d_backend!
            opt_mod.install_qwen21_rdna4_optimizations(
                opt_mod.Qwen21OptConfig(enable_wan_vae_conv2d_strip=False, enable_wan_vae_rocm_cudnn_guard=True)
            )
            import types as _types
            c_only = nn.Conv2d(4, 4, 3, padding=1)
            c_only._qwen21_rdna4_orig_conv2d_fwd = nn.Conv2d.forward
            c_only.forward = _types.MethodType(opt_mod._patched_conv2d_forward, c_only)
            backend_calls = {"n": 0}
            orig_backend = opt_mod._conv2d_backend
            def _spy_backend(*a, **kw):
                backend_calls["n"] += 1
                return orig_backend(*a, **kw)
            opt_mod._conv2d_backend = _spy_backend
            try:
                with opt_mod.rocm_miopen_bypass(True):
                    _ = c_only(torch.zeros((1, 4, 8, 8)))
                assert backend_calls["n"] == 1, f"ROCm guard alone bypassed _conv2d_backend (calls={backend_calls['n']})!"
            finally:
                opt_mod._conv2d_backend = orig_backend
                opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig())

            # R5-P2-1: ROCm MIOpen bypass CUDA-autocast branch MUST NEVER downcast FP64 to FP16!
            seen_dtypes = []
            orig_is_ac = torch.is_autocast_enabled
            orig_get_ac = torch.get_autocast_dtype
            orig_slow = torch.ops.aten._slow_conv2d_forward
            class _FakeCudaTensor(torch.Tensor):
                @property
                def device(self):
                    return torch.device("cuda", 0)
                def contiguous(self, *a, **kw):
                    return torch.Tensor.contiguous(self, *a, **kw)
            def _mock_slow(xc, wc, ksz, bc, st, pd):
                seen_dtypes.append((xc.dtype, wc.dtype))
                return F.conv2d(xc.as_subclass(torch.Tensor), wc.as_subclass(torch.Tensor), bc.as_subclass(torch.Tensor) if bc is not None else None, stride=st, padding=pd)
            torch.is_autocast_enabled = lambda dev_type=None: True
            torch.get_autocast_dtype = lambda dev_type=None: torch.float16
            torch.ops.aten._slow_conv2d_forward = _mock_slow
            try:
                xf64 = torch.full((1, 4, 2, 2), 100000.0, dtype=torch.float64).as_subclass(_FakeCudaTensor)
                wf64 = torch.ones((4, 2, 1, 1), dtype=torch.float64)
                with opt_mod.rocm_miopen_bypass(True):
                    yf64 = opt_mod._conv2d_backend(xf64, wf64, None, (1, 1), (0, 0), (1, 1), groups=2)
                assert seen_dtypes and all(d == (torch.float64, torch.float64) for d in seen_dtypes), (
                    f"FP64 was wrongly downcast under CUDA autocast: {seen_dtypes}"
                )
                assert yf64.dtype == torch.float64 and torch.isfinite(yf64).all() and abs(yf64.mean().item() - 200000.0) < 1e-6
            finally:
                torch.is_autocast_enabled = orig_is_ac
                torch.get_autocast_dtype = orig_get_ac
                torch.ops.aten._slow_conv2d_forward = orig_slow

            opt_mod._CONFIG = opt_mod.HookConfig(
                False, False, False, False, False, False, False, 128, None, (), "not_initialized"
            )
            torch.cuda.is_available = lambda: True
            assert mm.get_torch_device().type == "cpu"
            assert opt_mod.install_rdna4_hooks() is False
            assert opt_mod.get_hook_state()["reason"] == "non_gpu_selected_device"
        finally:
            torch.version.hip = orig_hip
            torch.backends.cudnn.enabled = orig_enabled
            torch.cuda.is_available = orig_cuda_avail
            opt_mod._CONFIG = orig_cfg

        print("[PASS] Suite 8: thread-local ROCm MIOpen bypass (zero global cudnn mutation) & --cpu device gate")

    # ------------------------------------------------------------------
    # Suite 9: Atomic Rollback + Programmatic get_hook_state Sync + Concurrent Install Lock (P2-4, P2-5)
    # ------------------------------------------------------------------
    def test_atomic_rollback_and_state_sync():
        import comfy.ldm.wan.vae2_2 as wv22
        import comfy.text_encoders.qwen35 as q35

        all_off = opt_mod.Qwen21OptConfig(
            enable_vision_patch_linear=False,
            enable_vision_bf16=False,
            enable_vision_call_dedup=False,
            enable_qwen3vl_quantized_mm=False,
            enable_wan_vae_conv2d_strip=False,
            enable_wan_vae_head_strip=False,
            enable_wan_vae_rocm_cudnn_guard=False,
            enable_wan_vae_auto_patch=False,
        )
        opt_mod.install_qwen21_rdna4_optimizations(all_off)
        assert opt_mod.get_hook_state()["installed"] is False

        # Rollback on missing upstream attribute
        orig_pe = q35.Qwen35VisionPatchEmbed.forward
        saved_se = wv22.STRIP_ELEMS
        delattr(wv22, "STRIP_ELEMS")
        try:
            try:
                opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig())
                raise AssertionError("Expected AttributeError!")
            except AttributeError:
                pass
            assert q35.Qwen35VisionPatchEmbed.forward is orig_pe
            assert opt_mod.get_hook_state()["installed"] is False
        finally:
            wv22.STRIP_ELEMS = saved_se

        # R5-P2-3: Rollback MUST NOT clobber an external wrapper installed concurrently on PatchEmbed.forward!
        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_vision_patch_linear=True))
        orig_sync_fn = opt_mod._sync_config_from_opt
        ext_pe_wrap = lambda self, x: orig_pe(self, x)
        def _inject_ext_and_fail(*a, **kw):
            q35.Qwen35VisionPatchEmbed.forward = ext_pe_wrap
            raise RuntimeError("simulated sync failure")
        opt_mod._sync_config_from_opt = _inject_ext_and_fail
        try:
            try:
                opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_vision_patch_linear=False))
                raise AssertionError("Expected RuntimeError!")
            except RuntimeError:
                pass
            assert q35.Qwen35VisionPatchEmbed.forward is ext_pe_wrap, (
                "Rollback clobbered external PatchEmbed.forward wrapper installed during disable!"
            )
        finally:
            opt_mod._sync_config_from_opt = orig_sync_fn
            q35.Qwen35VisionPatchEmbed.forward = orig_pe
            opt_mod._INSTALLED_WRAPPERS.pop("pe_forward", None)

        # P2-5: Sequential programmatic install updates get_hook_state() accurately!
        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_vision_bf16=False))
        snap = opt_mod.get_hook_state()
        assert snap["installed"] is True and snap["enabled"] is True and snap["vision_bf16"] is False
        assert snap["vision_patch_linear"] is True

        # P2-4: Interleaved concurrent programmatic installs cannot tear _ACTIVE_CFG vs class method!
        for _ in range(8):
            th_a = threading.Thread(target=opt_mod.install_qwen21_rdna4_optimizations, args=(opt_mod.Qwen21OptConfig(enable_vision_patch_linear=True),))
            th_b = threading.Thread(target=opt_mod.install_qwen21_rdna4_optimizations, args=(opt_mod.Qwen21OptConfig(enable_vision_patch_linear=False),))
            th_a.start(); th_b.start()
            th_a.join(timeout=5.0); th_b.join(timeout=5.0)
            pe_is_orig = q35.Qwen35VisionPatchEmbed.forward is orig_pe
            assert opt_mod._ACTIVE_CFG.enable_vision_patch_linear == (not pe_is_orig), "Concurrent install tore state!"

        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig())
        print("[PASS] Suite 9: atomic rollback + get_hook_state sync + concurrent install serialization")

    # ------------------------------------------------------------------
    # Suite 10: Real Dual-Plugin Coexistence (Both Orders) + Vision BF16 Scoping
    # ------------------------------------------------------------------
    def test_real_dual_plugin_coexistence_and_vision_scope():
        import comfy.text_encoders.minimax as minimax_te
        import comfy.text_encoders.qwen35 as q35
        import comfy.text_encoders.qwen3vl as q3vl

        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_vision_bf16=True, enable_vision_call_dedup=False))
        orig_vis_saved = opt_mod._ORIG_HOOK_STATE["vis_forward"]
        orig_pre_saved = opt_mod._ORIG_HOOK_STATE["qwen_preprocess_embed"]
        orig_bf16_probe = opt_mod._supports_bf16_device
        seen_vis_dtypes = {}

        class _DummyVis(q35.Qwen35VisionModel):
            def __init__(self, tag):
                nn.Module.__init__(self)
                self._tag = tag
                self.patch_embed = nn.Module()
                self.patch_embed.proj = nn.Module()
                self.patch_embed.proj.weight = nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16))
                self.pos_embed = nn.Module()
                self.pos_embed.weight = nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16))

        opt_mod._ORIG_HOOK_STATE["vis_forward"] = lambda self, x, g, *a, **kw: (seen_vis_dtypes.setdefault(self._tag, x.dtype), (x, []))[1]
        opt_mod._ORIG_HOOK_STATE["qwen_preprocess_embed"] = lambda self, emb, dev: self.visual(emb["data"], torch.tensor([[1, 1, 1]]))
        opt_mod._supports_bf16_device = lambda dev: True
        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig(enable_vision_bf16=True, enable_vision_call_dedup=False))
        try:
            class _M(minimax_te.MiniMaxQwen3VL):
                def __init__(self): nn.Module.__init__(self); self.visual = _DummyVis("minimax")
            class _P(minimax_te.PH3ImageQwen3VL):
                def __init__(self): nn.Module.__init__(self); self.visual = _DummyVis("ph3")
            class _Q(q3vl._make_qwen3vl_model("qwen3vl_8b", q3vl.Qwen3VL)):
                def __init__(self): nn.Module.__init__(self); self.visual = _DummyVis("qwen21")

            fp32_x = torch.zeros((2, 4), dtype=torch.float32)
            _M().preprocess_embed({"type": "image", "data": fp32_x}, "cpu")
            _P().preprocess_embed({"type": "image", "data": fp32_x}, "cpu")
            _Q().preprocess_embed({"type": "image", "data": fp32_x}, "cpu")
            assert seen_vis_dtypes == {"minimax": torch.float32, "ph3": torch.float32, "qwen21": torch.bfloat16}
        finally:
            opt_mod._ORIG_HOOK_STATE["vis_forward"] = orig_vis_saved
            opt_mod._ORIG_HOOK_STATE["qwen_preprocess_embed"] = orig_pre_saved
            opt_mod._supports_bf16_device = orig_bf16_probe
            opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig())

        print("[PASS] Suite 10: vision BF16 scoping (MiniMax/PH3 untouched FP32 + Qwen21 BF16)")

    # ------------------------------------------------------------------
    # Suite 11: Real VAE.__init__ + patch_wan_vae_instance Guard (P2-2) + Deepcopy Safe Conv2d (P2-6) + Partial VAE Tagging (P2-3)
    # ------------------------------------------------------------------
    def test_real_vae_constructor_deepcopy_and_guards():
        import comfy.ldm.wan.vae2_2 as wv22
        import comfy.sd as comfy_sd

        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig())

        # 11A) VAE(no_init=True) safe no-op
        v_empty = comfy_sd.VAE(no_init=True)
        assert not hasattr(v_empty, "first_stage_model")

        # 11B) Real Qwen 2.1 image VAE
        qwen_vae_sd = {
            "decoder.middle.0.residual.0.gamma": torch.ones((32, 1, 1, 1)),
            "decoder.upsamples.0.upsamples.0.residual.2.weight": torch.zeros((32, 32, 1, 3, 3)),
            "decoder.head.0.gamma": torch.ones((4, 1, 1, 1)),
            "decoder.head.2.weight": torch.zeros((4, 4, 1, 3, 3)),
            "encoder.conv1.weight": torch.zeros((4, 4, 1, 3, 3)),
        }
        v_qwen = comfy_sd.VAE(sd=qwen_vae_sd, device=torch.device("cpu"), dtype=torch.float32)
        assert getattr(v_qwen.first_stage_model, "_qwen21_rdna4_target", False) is True

        # P2-6: Deep-copied patched Conv2d MUST use its own weights (NOT original module's weights)!
        conv2d_orig = next(m for m in v_qwen.first_stage_model.modules() if isinstance(m, nn.Conv2d) and getattr(m, "_qwen21_rdna4_strip_patched", False))
        with torch.no_grad():
            conv2d_orig.weight.zero_()
            if conv2d_orig.bias is not None:
                conv2d_orig.bias.fill_(1.0)
        conv2d_copy = copy.deepcopy(conv2d_orig)
        with torch.no_grad():
            if conv2d_copy.bias is not None:
                conv2d_copy.bias.fill_(7.0)
        x_c = torch.zeros((1, conv2d_orig.in_channels, 8, 8))
        assert abs(conv2d_orig(x_c).mean().item() - 1.0) < 1e-5
        assert abs(conv2d_copy(x_c).mean().item() - 7.0) < 1e-5, "Deep-copied Conv2d read original module weights!"
        # P2-7: Keyword argument `conv(input=tensor)` MUST work both enabled and live-disabled!
        assert abs(conv2d_orig(input=x_c).mean().item() - 1.0) < 1e-5
        os.environ["QWEN21_RDNA4_DISABLE_VAE"] = "1"
        try:
            assert abs(conv2d_orig(input=x_c).mean().item() - 1.0) < 1e-5
        finally:
            os.environ.pop("QWEN21_RDNA4_DISABLE_VAE", None)

        # R4-P2-6: Patched VAE Conv2d MUST support unbatched 3D [C,H,W] tensors AND `padding="same"`!
        x_3d = torch.zeros((conv2d_orig.in_channels, 8, 8))
        out_3d = conv2d_orig(x_3d)
        assert out_3d.ndim == 3 and abs(out_3d.mean().item() - 1.0) < 1e-5
        c_same = nn.Conv2d(4, 4, 3, padding="same")
        with torch.no_grad():
            c_same.weight.zero_()
            c_same.bias.fill_(2.5)
        v_qwen.first_stage_model._test_same_pad = c_same
        assert opt_mod.patch_wan_vae_instance(v_qwen) is True
        out_same = c_same(torch.zeros((1, 4, 8, 8)))
        assert out_same.shape == (1, 4, 8, 8) and abs(out_same.mean().item() - 2.5) < 1e-5

        # P2-8: Second call `patch_wan_vae_instance(vae, max_im2col_bytes=...)` MUST update existing conv budget!
        assert opt_mod.patch_wan_vae_instance(v_qwen, max_im2col_bytes=16 * 1024 * 1024) is True
        assert conv2d_orig._qwen21_rdna4_max_im2col_bytes == 16 * 1024 * 1024, (
            f"Second patch_wan_vae_instance skipped max_im2col_bytes: {conv2d_orig._qwen21_rdna4_max_im2col_bytes}"
        )

        # P1-5: Conv2d subclasses overriding `forward_comfy_cast_weights` or `_conv_forward` MUST NOT be patched!
        import comfy.ops as comfy_ops
        class _CustomCastConv2d(comfy_ops.manual_cast.Conv2d):
            def forward_comfy_cast_weights(self, inp):
                return torch.full((inp.shape[0], self.out_channels, inp.shape[2], inp.shape[3]), 7.0, dtype=inp.dtype)

        class _CustomInnerConv2d(comfy_ops.manual_cast.Conv2d):
            def _conv_forward(self, inp, weight, bias):
                return torch.full((inp.shape[0], self.out_channels, inp.shape[2], inp.shape[3]), 9.0, dtype=inp.dtype)

        c_cast_sub = _CustomCastConv2d(4, 4, 3, padding=1, bias=False)
        c_cast_sub.comfy_cast_weights = True
        c_inner_sub = _CustomInnerConv2d(4, 4, 3, padding=1, bias=False)
        c_inner_sub.comfy_cast_weights = True
        with torch.no_grad():
            c_cast_sub.weight.zero_()
            c_inner_sub.weight.zero_()
        v_qwen.first_stage_model._test_cast_sub = c_cast_sub
        v_qwen.first_stage_model._test_inner_sub = c_inner_sub
        assert opt_mod.patch_wan_vae_instance(v_qwen) is True
        assert not getattr(c_cast_sub, "_qwen21_rdna4_strip_patched", False)
        assert not getattr(c_inner_sub, "_qwen21_rdna4_strip_patched", False)
        x_sub4 = torch.zeros((1, 4, 8, 8))
        assert abs(c_cast_sub(x_sub4).mean().item() - 7.0) < 1e-5
        assert abs(c_inner_sub(x_sub4).mean().item() - 9.0) < 1e-5

        # P2-12: Pending cancellation MUST raise InterruptProcessingException inside patched VAE Conv2d!
        import comfy.model_management as mm
        mm.interrupt_current_processing(True)
        try:
            try:
                conv2d_orig(x_c)
                raise AssertionError("Patched VAE Conv2d bypassed run_every_op() cancellation!")
            except mm.InterruptProcessingException:
                pass
        finally:
            mm.interrupt_current_processing(False)

        # P2-3: Disabling ONLY enable_wan_vae_conv2d_strip STILL tags newly loaded Qwen VAEs for head/cuDNN!
        opt_mod.install_qwen21_rdna4_optimizations(
            opt_mod.Qwen21OptConfig(
                enable_wan_vae_conv2d_strip=False,
                enable_wan_vae_head_strip=True,
                enable_wan_vae_rocm_cudnn_guard=True,
                enable_wan_vae_auto_patch=True,
            )
        )
        v_qwen_partial = comfy_sd.VAE(sd=qwen_vae_sd, device=torch.device("cpu"), dtype=torch.float32)
        assert getattr(v_qwen_partial.first_stage_model, "_qwen21_rdna4_target", False) is True
        # And memory_used_decode reverts to stock 900 when conv2d_strip=False
        assert v_qwen_partial.memory_used_decode((1, 64, 64, 64), torch.bfloat16) == 900 * 64 * 64 * 256 * 2
        opt_mod.install_qwen21_rdna4_optimizations(opt_mod.Qwen21OptConfig())

        # 11C) Non-Wan VAE (TAESD): BOTH auto-patch AND explicit patch_wan_vae_instance() MUST return False & stay untouched (P2-2)!
        taesd_sd = {"taesd_decoder.1.weight": torch.zeros((64, 4, 3, 3))}
        v_tae = comfy_sd.VAE(sd=taesd_sd, device=torch.device("cpu"), dtype=torch.float32)
        assert opt_mod.patch_wan_vae_instance(v_tae) is False
        assert getattr(v_tae.first_stage_model, "_qwen21_rdna4_target", False) is False
        assert getattr(v_tae, "_qwen21_rdna4_mem_dec_patched", False) is False

        print("[PASS] Suite 11: real VAE.__init__ (deepcopy-safe Conv2d + partial VAE tag + non-Wan guard)")

    # ------------------------------------------------------------------
    # Suite 12: ComfyUI V3 Status Node Schema & Entrypoint Contract (P2-11)
    # ------------------------------------------------------------------
    def test_v3_status_node_and_entrypoint():
        from comfy_api.latest import ComfyExtension, io

        pkg_name = "qwen21_v3_status_test_pkg"
        pkg_mod = type(sys)(pkg_name)
        pkg_mod.__path__ = [str(repo_root)]
        sys.modules[pkg_name] = pkg_mod
        sys.modules[f"{pkg_name}.rdna4_hooks"] = opt_mod
        nodes_mod = _load_module_by_path(f"{pkg_name}.nodes", repo_root / "nodes.py")

        ext = asyncio.run(nodes_mod.comfy_entrypoint())
        assert isinstance(ext, ComfyExtension)
        node_list = asyncio.run(ext.get_node_list())
        assert node_list == [nodes_mod.QwenImage21RDNA4Status]

        node_cls = node_list[0]
        assert issubclass(node_cls, io.ComfyNode)
        schema = node_cls.GET_SCHEMA()
        assert schema.node_id == "QwenImage21RDNA4Status" and schema.not_idempotent is True
        assert node_cls.fingerprint_inputs() != node_cls.fingerprint_inputs()  # NaN != NaN

        out = node_cls.execute()
        payload = out.result[0] if hasattr(out, "result") else out[0]
        obj = json.loads(payload)
        assert "selected_device" in obj and "effective_reserved_vram_gib" in obj
        assert "cli_reserve_vram_gb" in obj and "upstream_wan_strip_elems" in obj
        assert "default_attention" in obj and "active_attention" not in obj

        print("[PASS] Suite 12: ComfyUI V3 QwenImage21RDNA4Status schema, fingerprint_inputs & comfy_entrypoint")

    test_exact_strip_conv2d()
    test_vision_patch_embed()
    test_wan_vae_causal_conv3d_and_thread_local_strip()
    test_rotated_domain_lora_fusion_and_guards()
    test_1pass_safetensors_writer_and_e2e_fusion()
    test_vision_cache_and_live_node_registration()
    test_qwen3vl_lock_and_minimax_generate_overlap()
    test_cudnn_and_cpu_mode_gate()
    test_atomic_rollback_and_state_sync()
    test_real_dual_plugin_coexistence_and_vision_scope()
    test_real_vae_constructor_deepcopy_and_guards()
    test_v3_status_node_and_entrypoint()

    assert not torch.cuda.is_initialized(), "HIP/CUDA context was unexpectedly initialized!"
    print("\nALL 12 PURE-CPU MATH, CONCURRENCY, COEXISTENCE & COUNTEREXAMPLE SUITES PASSED (0 GPU USED)!")


def test_run_isolated_cpu_suite() -> None:
    """Pytest-safe entrypoint that runs all 12 suites in a clean CPU-masked subprocess."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("QWEN21_RDNA4_", "MINIMAX_H3_RDNA4_"))
    }
    env["HIP_VISIBLE_DEVICES"] = "-1"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["ROCR_VISIBLE_DEVICES"] = "-1"
    env["QWEN21_TEST_WORKER"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run(
        [sys.executable, "-u", "-B", str(Path(__file__).resolve()), "--_isolated-cpu-worker", "--cpu"],
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated pure-CPU test suite failed with exit code {proc.returncode}"


def _is_verified_isolated_worker() -> bool:
    """Only enter worker mode when launched with explicit worker flag AND full CPU-masking env."""
    return (
        "--_isolated-cpu-worker" in sys.argv
        and "--cpu" in sys.argv
        and os.environ.get("QWEN21_TEST_WORKER") == "1"
        and os.environ.get("HIP_VISIBLE_DEVICES") == "-1"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and os.environ.get("ROCR_VISIBLE_DEVICES") == "-1"
    )


if __name__ == "__main__":
    if _is_verified_isolated_worker():
        sys.argv = [a for a in sys.argv if a != "--_isolated-cpu-worker"]
        _run_all_suites_in_worker()
    else:
        test_run_isolated_cpu_suite()
