"""ComfyUI-QwenImage21-RDNA4: Native AMD RDNA 4 (RX 9070) Accelerator for Qwen-Image-2.1.

Installs cleanly as a standard ComfyUI V3 extension (`ComfyUI/custom_nodes/ComfyUI-QwenImage21-RDNA4`).
Zero edits to ComfyUI core files; remove this folder to revert completely.
"""

from .rdna4_hooks import install_rdna4_hooks
from .nodes import QwenImage21RDNA4Extension, QwenImage21RDNA4Status, comfy_entrypoint

install_rdna4_hooks()

__all__ = ["comfy_entrypoint", "QwenImage21RDNA4Extension", "QwenImage21RDNA4Status"]
