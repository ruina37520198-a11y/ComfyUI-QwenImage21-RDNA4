@echo off
cd /d "%~dp0"
REM Place this file in your ComfyUI_windows_portable root directory (beside run_amd_gpu.bat).
REM --use-ck-attention  : Enables native AMD RDNA 4 HIP Sage INT8 Attention
REM --reserve-vram 4.0  : Keeps permanent VRAM allocations strictly below Windows WDDM's ~12.0 GiB
REM                       dedicated GDDR6 cliff on 16 GB cards (evicts CLIP before DiT, keeps DiT+VAE
REM                       co-resident at ~10.1 GiB so 8-step 1024x1024 runs in ~5.4s - 9.3s!).
set TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
set HF_HUB_DISABLE_TELEMETRY=1
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --use-ck-attention --reserve-vram 4.0
pause
