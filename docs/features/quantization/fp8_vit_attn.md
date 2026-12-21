# FP8 ViT Encoder Attention

For visual understanding workloads with large images (e.g. QHD, 4K) and relatively
short text prompts/generation, the ViT encoder attention can become a significant
bottleneck, especially when the text model is quantized (e.g. NVFP4). vLLM
supports optional FP8 quantization for ViT encoder attention via FlashInfer
cuDNN on data-center Blackwell (SM 10.x), FlashInfer's SM120 FP8 FMHA on
RTX Blackwell (SM 12.0), and AITER on AMD GPUs. Q/K/V are quantized on-the-fly to
FP8 before the attention call.

!!! note
    - Currently supports Qwen3-VL family models only (`qwen3_vl`, `qwen3_vl_moe`,
      `qwen3_5`, `qwen3_5_moe`, and other models using Qwen3 ViT).
    - Dynamic scaling is not compatible with ViT full CUDA graphs.
    - Performance gains are mostly visible at QHD/4K resolutions or multi-image
      requests. Smaller images may see no speedup due to quantization overhead
      (3 quantization kernel launches + un-padding).
    - FP8 tensor-core speedup is more pronounced on GB300 than GB200.
    - On ROCm, packed variable-length image and video batches are supported by
      AITER's native varlen FP8 attention.
    - On SM 12.0, the kernel takes its scales as host values, so dynamic
      scaling adds one GPU->CPU sync per layer and cannot be used with
      `cudagraph_mm_encoder`; use static scales.

## Requirements

- NVIDIA data-center Blackwell (SM 100/103): FlashInfer cuDNN backend with
  cuDNN >= 9.17.1. cuDNN has no FP8 SDPA engine on SM 12x.
- NVIDIA SM 12.0: FLASH_ATTN backend (the default there) and FlashInfer's
  SM120 FP8 FMHA (`sm120_fmha_fp8_ragged_prefill`), which FlashInfer runs on
  SM 12.0 only, so SM 12.1 (e.g. DGX Spark GB10) has no FP8 ViT attention yet.
  Head dims other than 32/64/128/256 are zero-padded to the next one (e.g. 72
  to 128).
- AMD: AITER with `flash_attn_varlen_fp8_pertensor_func` support on gfx942
  (MI300 series) or gfx950 (MI350 series).

## Usage

Enable FP8 ViT attention by passing `--mm-encoder-attn-dtype fp8` and selecting
the backend for the current platform:

```bash
vllm serve $MODEL \
    --mm-encoder-attn-backend FLASHINFER \
    --mm-encoder-attn-dtype fp8

# NVIDIA SM 12.0 (RTX PRO 6000, RTX 50 series)
vllm serve $MODEL \
    --mm-encoder-attn-backend FLASH_ATTN \
    --mm-encoder-attn-dtype fp8

# AMD ROCm
vllm serve $MODEL \
    --mm-encoder-attn-backend ROCM_AITER_FA \
    --mm-encoder-attn-dtype fp8
```

On ROCm, `VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM=128` zero-pads head_dims below 128
to 128 so AITER runs its assembly FP8 head_dim-128 kernel instead of its
CK-tile kernel. The attention result is the same (padded columns are zero and
are sliced off). To confirm the asm kernel ran, look for `fmha_fwd_hd128_fp8`
in a profile; an AITER build without it falls back to a slower kernel without
a warning.

This option is opt-in, and it helps only large images. Measured per 32-layer
ViT pass (head_dim 80, MI350X, `ROCM_AITER_FA`), against the BF16 CK-tile
head_dim-80 path:

| Image | Patches | Speed vs BF16 |
| --- | --- | --- |
| 2048x1600 | 16,416 | 1.72x faster |
| 768x1024 | 4,144 | 0.86x (slower) |

The break-even is about 5,000 patches in a single-image pass. Below it the
extra Q/K/V pad-quantize launches and the output slice cost more than the
faster kernel saves. At 16,416 patches the attention call alone is about 1.7x
faster (2.43 to 1.42 ms). End-to-end serving gains are smaller and depend on
the workload. It has only been validated on MI355X/MI350X (gfx950) with
head_dim 80. gfx942 also gets AITER's head_dim-128 FP8 asm kernel but is
unmeasured, and padding a smaller head_dim such as 64 or 72 nearly doubles
the work. vLLM logs the head_dim, pad target and architecture when the
option is active, and warns outside gfx950 with head_dim 80.

This option is a workaround for AITER lacking a native head_dim-80 asm FP8
kernel. It should be removed once AITER provides one.

By default (no scale file), **dynamic scaling** is used: a 16-entry circular
buffer of observed Q/K/V amax values drives per-forward scale updates. This
matches BF16 accuracy without any calibration but adds a small per-forward
overhead.

## Calibrate-Once, Reuse Workflow (Recommended)

For production, calibrate static scales on a representative dataset once and
reuse them to avoid the dynamic overhead:

```bash
# Step 1: calibrate and save scales (runs dynamic scaling for 16 passes,
# then dumps the learned scales to JSON).
vllm bench mm-processor \
    --model $MODEL --mm-encoder-attn-backend $MM_ATTN_BACKEND \
    --mm-encoder-attn-dtype fp8 \
    --mm-encoder-fp8-scale-save-path /path/to/scales.json \
    --dataset-name hf --dataset-path lmarena-ai/VisionArena-Chat \
    --num-prompts 100

# Step 2: serve with static scales (no dynamic overhead).
vllm serve $MODEL \
    --mm-encoder-attn-backend $MM_ATTN_BACKEND \
    --mm-encoder-attn-dtype fp8 \
    --mm-encoder-fp8-scale-path /path/to/scales.json
```

Saved scales are multiplied by `--mm-encoder-fp8-scale-save-margin` (default
`1.5`) to leave headroom against activation outliers not present in the
calibration set. The default has been validated to generalize across datasets
(e.g. VisionArena-Chat calibration maintains BF16 accuracy on ChartQA).

The file is written once, when the 16-entry amax history first wraps. Pass
`--mm-encoder-fp8-scale-save-every-wrap` to rewrite it at every wrap instead,
so it ends with the scales of the last 16 forwards (for example the images of
an evaluation that follows warm-up traffic).

With tensor parallelism only global rank 0 writes the file, so its scales
come from rank 0's share of the work: its images with
`--mm-encoder-tp-mode data` (about 1/TP of the calibration set, so size the
set accordingly), its attention heads otherwise. The margin covers the
difference to the other ranks.

## Scale File Format

```json
{
    "visual.blocks.0.attn.attn": {"q": 224.0, "k": 198.0, "v": 210.0},
    "visual.blocks.1.attn.attn": {"q": 218.0, "k": 195.0, "v": 207.0}
}
```

Keys `q_scale` / `k_scale` / `v_scale` are accepted as aliases.

## Performance

**Core cuDNN attention kernel** (PyTorch profiler, `cudnn_generated_fort_native_sdpa_sm100_flash_fprop`, head_dim=128, seq_len=8192):

| Hardware | BF16 | FP8 | Speedup |
| -------- | ---- | ---- | ------- |
| GB200 | 350 us | 312 us | **1.12x** |
| GB300 | 300 us | 211 us | **1.42x** |

**End-to-end encoder forward time** (Qwen3-VL-30B-A3B-Instruct on GB200, 3 images/request):

| Resolution | BF16 median | FP8 median | Speedup |
| ---------- | ----------- | ---------- | ------- |
| HD (720x1280) | 31.77 ms | 36.39 ms | 0.87x |
| FullHD (1080x1920) | 57.99 ms | 58.73 ms | ~same |
| QHD (1440x2560) | 131.83 ms | 122.30 ms | **1.08x** |
| 4K (2160x3840) | 543.44 ms | 460.31 ms | **1.18x** |

Crossover is around FullHD with 3 images/request. At QHD and above, FP8 wins.

**Complete AITER attention call on MI300X** (BF16 input, 16 heads,
head_dim=72; FP8 includes Q/K/V quantization):

| Sequence length | AITER BF16 | AITER FP8 | Speedup |
| --------------- | ---------- | --------- | ------- |
| 2304 | 0.467 ms | 0.337 ms | **1.38x** |
| 4096 | 0.812 ms | 0.764 ms | **1.06x** |
| 8192 | 2.555 ms | 2.364 ms | **1.08x** |
| 16384 | 9.769 ms | 8.655 ms | **1.13x** |

## Accuracy

ChartQA, Qwen3-VL-8B-Instruct, 500 samples. FP8 static uses scales calibrated
on VisionArena-Chat (with default 1.5x margin):

| Metric | BF16 | FP8 dynamic | FP8 static |
| ------ | ---- | ----------- | ---------- |
| relaxed_accuracy | 0.780 | 0.776 | 0.780 |
| anywhere_accuracy | 0.806 | 0.816 | 0.814 |
| exact_match | 0.584 | 0.582 | 0.578 |

All three configurations match within statistical noise, confirming that
static scales calibrated on one dataset generalize to another.
