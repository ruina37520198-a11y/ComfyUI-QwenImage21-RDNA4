"""ComfyUI V3 read-only diagnostic node for inspecting ComfyUI-QwenImage21-RDNA4 status."""

from __future__ import annotations

import json
import torch
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .rdna4_hooks import get_hook_state


class QwenImage21RDNA4Status(io.ComfyNode):
    """Read-only V3 status node reporting active AMD RDNA 4 hooks, attention backend, and VRAM."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenImage21RDNA4Status",
            display_name="Qwen Image 2.1 RDNA 4 Status",
            category="Qwen Image 2.1/RDNA4",
            description=(
                "Read-only diagnostic node reporting AMD RDNA 4 Qwen-Image-2.1 accelerator status, "
                "default global attention backend, WanVAE strip settings, effective reserved VRAM, and live VRAM headroom. "
                "Configure hooks via QWEN21_RDNA4_* environment variables."
            ),
            inputs=[],
            outputs=[
                io.String.Output(display_name="status_json"),
            ],
            not_idempotent=True,
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> float:
        return float("nan")

    @classmethod
    def execute(cls) -> io.NodeOutput:
        info = get_hook_state()
        try:
            import comfy.model_management as mm
            dev = mm.get_torch_device()
            info["selected_device"] = str(dev)
            if dev.type == "cuda" and torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info(dev)
                info["device"] = torch.cuda.get_device_name(dev)
                info["vram_free_gib"] = round(free_b / (1024 ** 3), 2)
                info["vram_total_gib"] = round(total_b / (1024 ** 3), 2)
            info["effective_reserved_vram_gib"] = round(mm.extra_reserved_memory() / (1024 ** 3), 2)
        except Exception:
            if torch.cuda.is_available():
                cur = torch.cuda.current_device()
                free_b, total_b = torch.cuda.mem_get_info(cur)
                info["device"] = torch.cuda.get_device_name(cur)
                info["vram_free_gib"] = round(free_b / (1024 ** 3), 2)
                info["vram_total_gib"] = round(total_b / (1024 ** 3), 2)
        try:
            import comfy.ldm.modules.attention as comfy_attn
            info["default_attention"] = getattr(comfy_attn.optimized_attention, "__name__", "unknown")
        except Exception:
            pass
        try:
            import comfy.ldm.wan.vae2_2 as wv22
            info["upstream_wan_strip_elems"] = int(wv22.STRIP_ELEMS)
        except Exception:
            pass
        try:
            from comfy.cli_args import args as comfy_args
            cli_resv = getattr(comfy_args, "reserve_vram", None)
            info["cli_reserve_vram_gb"] = None if cli_resv is None else float(cli_resv)
        except Exception:
            pass
        return io.NodeOutput(json.dumps(info, indent=2))


class QwenImage21RDNA4Extension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [QwenImage21RDNA4Status]


async def comfy_entrypoint() -> QwenImage21RDNA4Extension:
    return QwenImage21RDNA4Extension()
