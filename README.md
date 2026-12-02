# ComfyUI-QwenImage21-RDNA4

**Native AMD RDNA 4 (Radeon RX 9070 / RX 9070 XT, 16 GB VRAM / 32 GB RAM, Windows ROCm) accelerator for [Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) & [ChatR Labs Qwen-Image-2.1 Uncensored Omni](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized) in ComfyUI.**

Drop-in standard ComfyUI custom node (`ComfyUI/custom_nodes/ComfyUI-QwenImage21-RDNA4`) — **zero modifications to ComfyUI core files** and **100% compatible alongside [`ComfyUI-MiniMaxH3-RDNA4`](https://github.com/ruina37520198-a11y/ComfyUI-MiniMaxH3-RDNA4)** in either import order. Eliminates every ROCm / Windows WDDM bottleneck across Qwen3-VL Vision, Qwen3-VL W4A8 text encoding, INT8-ConvRot DiT Turbo LoRA fusion, I2I prefix caching, and 4D WanVAE high-res decoding — achieving **`5.39s`–`9.27s`** for 8-step `1024×1024` T2I, **`14.66s`** for full 8-step `1024×1024` I2I Edit (**`102×`** faster Vision tower!), and **`17.14s`** for zero-seam 8-step `1536×1536`!

---

## Verified Benchmarks (AMD Radeon RX 9070 16 GB + 32 GB RAM, Windows 11, ROCm 7.2)

Launch flags: `--use-ck-attention --reserve-vram 4.0` (`QwenImage21Cache`: `device="cpu", dtype="default"` lossless BF16).

### Subsystem Speedups (Before vs After)

| Subsystem | Stock ComfyUI (RX 9070 Windows) | With `ComfyUI-QwenImage21-RDNA4` | Speedup / Verification |
|---|---:|---:|---|
| **Qwen3-VL Vision (`1024²` I2I Edit)** | `73.7s` (MIOpen 3D Conv + FP32 + 2× calls) | **`0.719s`** (`single ViT = 0.140s`) | **`102×` faster** (`ViT_calls=1`, `cos=0.999169`) |
| **Qwen3-VL-8B W4A8 Text Encoding** | Forced FP32 dequant (`~14–22s`) | **`2.20s`–`2.31s`** (native HIP W4A8) | **`~7–10×` faster** |
| **4D `WanVAE` Decode (`1024²`)** | MIOpen spill / OOM (`>12s` w/ `resv 2.0`) | **`0.523s`** (`peak_alloc=2.11 GiB`) | **`max_abs=0.000000`**, zero seams |
| **4D `WanVAE` Decode (`1536²`)** | OOM / WDDM cliff | **`1.813s`** (`peak_alloc=3.38 GiB`, `WAN_STRIP_ELEMS=2²²`) | Zero seams (`dev=5.16 GiB`) |
| **8-Step Turbo LoRA DiT (`1024²`)** | Runtime LoRA on INT8-ConvRot | **Rotated-Domain Offline Fused** | **`cos=0.999975`**, `relL2=0.00700` (`-7.8%` less quant error than BF16 roundtrip) |

### End-to-End Pipeline Timings (`--use-ck-attention --reserve-vram 4.0`)

| Workflow | Model | CLIP (+ViT/VAEe) | DiT Sampling | VAE Decode | Total E2E | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| **8-step `1024×1024` T2I (same prompt)** | `turbo8` fused | `0.00s` (cached) | `4.12s` | `1.26s` | **`5.39s`** | `10.1 GiB` |
| **8-step `1024×1024` T2I (new prompt)** | `turbo8` fused | `2.31s` | `5.79s` | `1.18s` | **`9.27s`** | `10.1 GiB` |
| **8-step `1024×1024` I2I Edit (full)** | `turbo8` fused + CPU cache | `3.37s` | `10.47s` (`4.8s` pure) | `0.82s` | **`14.66s`** | `9.8 GiB` |
| **8-step `1024×1024` I2I Edit (same ref)** | `turbo8` fused + CPU cache | `0.00s` (cached) | `10.97s` | `0.85s` | **`11.82s`** | `9.8 GiB` |
| **8-step `1536×1536` T2I (high-res)** | `turbo8` fused (`WAN_STRIP_ELEMS=2²²`) | `2.20s` | `11.92s` | `3.02s` | **`17.14s`** | `9.89 GiB` |
| **4-step `1024×1024` T2I (fast draft)** | `turbo4` fused | `2.20s` | `2.67s` (`1.6s` pure) | `1.18s` | **`~6.0s`** | `10.1 GiB` |
| **4-step `1024×1024` I2I Edit (fast)** | `turbo4` fused + CPU cache | `3.37s` | `7.22s` | `0.82s` | **`11.41s`** | `9.8 GiB` |

> **Recommendation:** Use **`8-step` (`turbo8`)** as your default for both `1024²` and `1536²` (studio-grade quality & geometry). Use **`4-step` (`turbo4`)** for rapid `1024²` iteration & drafting.

---

## What This Pack Fixes (6 Root-Cause Breakthroughs)

1. **102× Faster Qwen3-VL Vision Tower (`73.7s → 0.719s`)**
   - **`Qwen35VisionPatchEmbed` (`Conv3d → F.linear`)**: Stock ComfyUI runs a `Conv3d` with `batch = N_patches` (`~16k`) and `kernel == spatial == stride`, triggering a pathological ROCm MIOpen 3D kernel (`73.7s`). Replacing it with an algebraically identical `F.linear` (strictly guarded on kernel/stride/padding/dilation/groups, custom `forward`/`forward_comfy_cast_weights`/`_conv_forward` overrides, and registered hooks, calling `run_every_op()` and `CastBiasWeightContext`) cuts Vision time to `5.50s` (`13.4×`).
   - **Scoped BF16 ViT Compute**: Strictly within non-MiniMax `Qwen3VL.preprocess_embed` calls, casting FP32 patch inputs to BF16 when the target HIP device supports BF16 and both `patch_embed.proj.weight` & `pos_embed.weight` are verified non-quantized BF16 tensors cuts Vision time to `0.85s` (`single ViT = 0.140s`, LLM cond `cos = 0.999169`), leaving `MiniMaxQwen3VL` & `PH3ImageQwen3VL` vision towers untouched.
   - **Call-Local Vision Feature Deduplication**: `TextEncodeQwenImage21` encodes both positive and negative prompts with the exact same reference image(s). Our content-addressed call-local cache (128-bit BLAKE2b raw-byte digest on CPU image tensors, catching in-place and shared-storage NumPy writes, and bypassing any CLIP with active hook schedules) halves ViT calls from `2 → 1` (`0.719s` total!).

2. **Native HIP W4A8/INT8 Unlock for Qwen3-VL-8B (Coexisting Cleanly with MiniMax H3)**
   - Stock ComfyUI `sd1_clip` sets `_full_precision_mm = True` and `comfy_force_cast_weights = True`, forcing `qwen3vl_8b_w4a8.safetensors` to dequantize to FP32 every pass.
   - Our per-model `RLock`-serialized `Qwen3VL.forward` hook (also serializing `comfy.ops.use_quantized_matmul` across `Qwen3VL`, `PH3ImageQwen3VL`, and `MiniMaxQwen3VL` in either install order, and keeping serialization active until any in-flight encode finishes) unlocks native HIP `asym_w4a8_int8` / `w6a8_int8` / `int8_tensorwise` strictly for eligible patch-free layers (including `weight_lowvram_function` / `bias_lowvram_function` checks and `_combined_linear` siblings), restores every flag in `finally`, and never mutates flags or dtypes on `MiniMaxQwen3VL` or `PH3ImageQwen3VL`.

3. **Zero-Seam Strip-Tiled 4D Qwen 2.1 `WanVAE` (`0.523s` @ `1024²`, `1.813s` @ `1536²`)**
   - Strictly scoped to Qwen Image 2.1's 4D image `WanVAE` (`latent_dim==2, latent_channels==64, patch_size==1`) — Wan 2.2 Video VAEs, Wan 2.1 VAEs, and all other VAE architectures remain 100% untouched.
   - `exact_strip_conv2d` splits large im2col footprints (`>128 MB`) into overlapping 1D strips (or exact 2D tiles if even one full-width row exceeds the budget) with dual-clamped `[0, H] × [0, W]` bounds and lazy autocast output allocation (`max_abs = 0.000000`).
   - `CausalConv3d` (`T=1, cache_x=None`) routes to `exact_strip_conv2d`; 4D `Decoder3d.head` uses upstream `strip_apply(..., halo=1)`; `comfy.sd.VAE.__init__` automatically patches Qwen 2.1 `Resample` 2D convs and per-image `memory_used_decode` with zero extra workflow nodes; a **strictly thread-local** ROCm MIOpen bypass (`rocm_miopen_bypass` dispatching directly to ATen non-MIOpen `im2col + GEMM` ops without ever mutating process-wide `torch.backends.cudnn.enabled`) plus pre/post `empty_cache()` keeps `DiT + VAE` fast and safely below Windows WDDM's `~12 GiB` cliff.

4. **Algebraically Exact Rotated-Domain Offline LoRA Fusion (`scripts/fuse_qwen21_int8.py`)**
   - Base INT8-ConvRot weights store $W_0 = (S \cdot q_0) R^\top$ where $R = R^\top = R^{-1}$ is `comfy_kitchen`'s block-diagonal Regular Hadamard transform (`group_size=256`).
   - Instead of dequantizing the entire weight matrix to BF16 and re-rotating, we apply the exact identity $(W_0 + c B A) R = S \cdot q_0 + c B (A R)$ — rotating only the tiny rank-64 LoRA $A$ factor, fusing in pure FP32, preserving untouched non-saturated INT8 rows verbatim, merging source metadata, and writing canonical `[out, 1]` scales in a single crash-safe 1×-disk streaming pass (`18.6s`, `cos=0.999975`, `relL2=0.00700`, `-7.8%` lower quantization error than BF16 roundtrip).

5. **Lossless CPU Prefix Cache (`QwenImage21Cache`: `device="cpu", dtype="default"`)**
   - Offloading I2I reference KV prefixes to system RAM (`cpu/default`) keeps VRAM at `~8.4 GiB` while async H2D prefetch hides transfer behind DiT compute (`4.8s` pure 8-step I2I sampling, 100% lossless BF16).

6. **Windows WDDM 16 GB Sweet Spot (`--use-ck-attention --reserve-vram 4.0`)**
   - On Windows 11 WDDM with 16 GB AMD GPUs, keeping `--reserve-vram 2.0` allows `CLIP (5.88 GiB) + DiT (6.76 GiB) = 12.64 GiB` of weights (`~13.7 GiB` including runtime buffers) to coexist, breaching the `~12.0 GiB` WDDM cliff (`8×` slower DiT, `25×` slower VAE). `--reserve-vram 4.0` cleanly evicts CLIP before DiT while keeping `DiT + 4D WanVAE` co-resident at `~10.1 GiB`.
   - For `1536×1536` high-res decoding, setting `QWEN21_RDNA4_WAN_STRIP_ELEMS=4194304` (`2²²`) reproduces the `3.38 GiB` peak VAE allocation / `9.89 GiB` total peak VRAM benchmark above.

---

## Installation (Standard ComfyUI Custom Node)

### 1. Install the Custom Node

Clone into your `ComfyUI/custom_nodes/` folder (or install via ComfyUI Manager -> **Install via Git URL**):

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ruina37520198-a11y/ComfyUI-QwenImage21-RDNA4.git
```

No extra `pip` dependencies are needed — it uses ComfyUI's bundled ROCm PyTorch (`2.9+rocm7.2+`), `comfy_kitchen`, and `safetensors`.

### 2. Get the Weights (Two Options)

**Option A — Download Ready-to-Use Rotated-Domain Fused Weights from Hugging Face:**
- **[Roland2531/Qwen-Image-2.1-RDNA4-RX9070](https://huggingface.co/Roland2531/Qwen-Image-2.1-RDNA4-RX9070)**
  - `diffusion_models/qwen-image-2.1-omni-turbo8-int8-convrot-fused.safetensors` (`6.76 GiB`, **recommended default**) → `ComfyUI/models/diffusion_models/`
  - `diffusion_models/qwen-image-2.1-omni-turbo4-int8-convrot-fused.safetensors` (`6.76 GiB`, optional fast 4-step) → `ComfyUI/models/diffusion_models/`
- Download the official Text Encoder & VAE from **[Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1)**:
  - `text_encoders/qwen3vl_8b_w4a8.safetensors` (`5.88 GiB`) → `ComfyUI/models/text_encoders/`
  - `vae/qwen_image_2.1_vae_bf16.safetensors` (`0.63 GiB`) → `ComfyUI/models/vae/`

**Option B — Fuse Locally in ~18 Seconds from Upstream ChatR Labs Weights:**
- Base INT8-ConvRot DiT (`qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors`) & 4-step LoRA (`chatrlabs-omni-turbo-4step-fp32.safetensors`): [chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized)
- 8-step Turbo LoRA (`chatrlabs-omni-turbo-8step-fp32.safetensors`): [chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1)

```powershell
# Fuse 8-step Turbo LoRA into base INT8-ConvRot DiT in rotated FP32 domain (1x disk streaming!)
# Run from your ComfyUI_windows_portable\ folder using the bundled ROCm Python interpreter:
.\python_embeded\python.exe ComfyUI\custom_nodes\ComfyUI-QwenImage21-RDNA4\scripts\fuse_qwen21_int8.py `
  --src path\to\qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors `
  --lora path\to\chatrlabs-omni-turbo-8step-fp32.safetensors `
  --dst path\to\diffusion_models\qwen-image-2.1-omni-turbo8-int8-convrot-fused.safetensors
```

### 3. Launch ComfyUI with WDDM-Safe RX 9070 Flags

Copy [`scripts/run_amd_gpu_qwen21_fast.bat`](scripts/run_amd_gpu_qwen21_fast.bat) to your `ComfyUI_windows_portable\` folder and double-click it, or launch with:

```bat
set TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --use-ck-attention --reserve-vram 4.0
```

### 4. Load Included Workflows

Drag and drop any workflow from `workflows/` directly into ComfyUI (100% built-in ComfyUI nodes, no external LoRA file required):
- `workflows/QwenImage21_T2I_RX9070_8step.json` — `1024×1024` 8-step T2I (**recommended**)
- `workflows/QwenImage21_I2I_Edit_RX9070_8step.json` — 8-step Reference Image Edit (`JoinImageWithAlpha`, geometry-matched `TextEncodeQwenImage21.latent` -> `KSampler` + `GetLatentSize` -> `ModelSamplingFlux`, CPU lossless KV cache; select your reference image in `LoadImage` before queueing — defaults to ComfyUI's bundled `example.png`)
- `workflows/QwenImage21_T2I_1536_RX9070_8step.json` — `1536×1536` 8-step High-Res T2I
- `workflows/QwenImage21_T2I_RX9070_4step.json` — `1024×1024` 4-step Fast Draft T2I

An optional read-only **`Qwen Image 2.1 RDNA 4 Status`** node (under `Qwen Image 2.1 / RDNA4`) reports active hooks, selected GPU, effective reserved VRAM, upstream `STRIP_ELEMS`, and default global attention backend.

### Environment Controls & Pure-CPU Verification

Control hooks via environment variables (`QWEN21_RDNA4_DISABLE=1` at startup skips installation; per-feature flags and runtime `QWEN21_RDNA4_DISABLE=1` take effect live):
- `QWEN21_RDNA4_DISABLE=1` — skips hook installation at startup, or disables all hooks live
- `QWEN21_RDNA4_DISABLE_CLIP=1` — live disable for `Qwen3VL` quantized matmul unlock
- `QWEN21_RDNA4_DISABLE_VISION_PATCH=1` — live disable for `Qwen35VisionPatchEmbed` `F.linear` fast path
- `QWEN21_RDNA4_DISABLE_VISION_BF16=1` — live disable for `Qwen35VisionModel` BF16 compute
- `QWEN21_RDNA4_DISABLE_VISION_DEDUP=1` — live disable for call-local Vision feature deduplication
- `QWEN21_RDNA4_DISABLE_VAE=1` — live disable for all Qwen 2.1 `WanVAE` strip, `STRIP_ELEMS`, and MIOpen bypass hooks
- `QWEN21_RDNA4_WAN_STRIP_ELEMS=4194304` — optional scoped low-VRAM `STRIP_ELEMS` override (applied strictly during Qwen 2.1 VAE calls; never mutates upstream global permanently)
- `QWEN21_RDNA4_MAX_IM2COL_MB=128` — strip-conv2d im2col budget in MB (`16..512`)

Run the zero-GPU mathematical, concurrency, and coexistence test suite anytime (isolated CPU execution):

```powershell
.\python_embeded\python.exe ComfyUI\custom_nodes\ComfyUI-QwenImage21-RDNA4\tests\test_qwen21_math_cpu.py
```

---

## 繁體中文快速安裝說明（RX 9070 16 GB / Windows）

1. **標準自訂節點安裝**：將本倉庫放到 `ComfyUI/custom_nodes/ComfyUI-QwenImage21-RDNA4`（或透過 ComfyUI Manager 貼上 Git 網址安裝），無需安裝額外套件、不修改任何 ComfyUI 原檔，並可與 `ComfyUI-MiniMaxH3-RDNA4` 以任意載入順序無縫共存。
2. **下載權重或自行 18 秒離線融合**：
   - 直接從 Hugging Face [Roland2531/Qwen-Image-2.1-RDNA4-RX9070](https://huggingface.co/Roland2531/Qwen-Image-2.1-RDNA4-RX9070) 下載旋轉域融合好的 `qwen-image-2.1-omni-turbo8-int8-convrot-fused.safetensors`（推薦日常預設，6.76 GiB）與選配 `turbo4`（快速草稿，6.76 GiB），放入 `ComfyUI/models/diffusion_models/`。
   - 另從 [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) 下載 `text_encoders/qwen3vl_8b_w4a8.safetensors`（`5.88 GiB`）與 `vae/qwen_image_2.1_vae_bf16.safetensors`（`0.63 GiB`）。
3. **關鍵啟動參數**：Windows 16 GB 顯卡請務必加上 **`--use-ck-attention --reserve-vram 4.0`**（避開 Windows WDDM ~12 GiB GTT 換頁牆，8 步 `1024²` T2I 同題 **`5.39 秒`**／新題 **`9.27 秒`**、8 步 `1024²` I2I 修圖 **`14.66 秒`**（視覺塔加速 **`102×`**）、8 步 `1536²` 高解析 **`17.14 秒`** 零接縫）。
4. 拖入 `workflows/` 內建工作流即可使用（全標準內建節點、I2I 工作流已直連 `TextEncodeQwenImage21.latent` 保持原圖比例，`QwenImage21Cache` 已預調為無損 CPU RAM 快取 `cpu / default`；執行 I2I 前請於 `LoadImage` 選取目標參考圖）。

---

## License & Attribution

- All original code, runtime hooks, pure-CPU tests, and offline fusion scripts in this repository are released under the **MIT License**.
- Upstream Qwen-Image-2.1 model architecture & base weights are created by the **Qwen Team** ([Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), governed by the [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE)); ComfyUI packaging by **[Comfy-Org](https://huggingface.co/Comfy-Org/Qwen-Image-2.1)**; Uncensored Omni INT8-ConvRot checkpoint & Turbo LoRAs by **[ChatR Labs](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized)** and **[ChatR Labs Omni LoRA](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1)**.
