# Quantized KV Cache

## FP8 KV Cache Overview

Efficient memory usage is crucial for working with large language models. Quantizing the KV (Key-Value) cache to FP8 format can significantly reduce its memory footprint. This optimization enables you to store more tokens in memory, leading to improved throughput and support for longer context windows.

> **Note:** When using the Flash Attention 3 backend with FP8 KV cache, attention operations are also performed in the quantized (FP8) domain. In this configuration, queries are quantized to FP8 in addition to keys and values.

### Supported FP8 KV-Cache Quantization Schemes

vLLM supports two main quantization strategies for the FP8 KV-cache:

- **Per-tensor quantization:**  
  A single scale is applied for each Q, K, and V tensor individually. (`q/k/v_scale = [1]`)
- **Per-attention-head quantization:**  
  Each scale corresponds to an attention head: `q_scale = [num_heads]`, `k/v_scale = [num_kv_heads]`.

> **Note:**  
> Per-attention-head quantization is currently available **only with the Flash Attention backend** and requires the calibration pathway provided by **llm-compressor**.

### Scale Calibration Approaches

You can configure how the quantization scales are computed in vLLM using three different approaches:

1. **No calibration (default scales):**  
   All quantization scales are set to `1.0`.  
   _Configure with:_  
   ```python
   kv_cache_dtype="fp8"
   ```

2. **[Recommended] Calibration with a dataset (via llm-compressor):**  
   Scales are estimated using a curated calibration dataset for maximum accuracy.  
   This requires the [llm-compressor](https://github.com/vllm-project/llm-compressor) library.  
   _See example below!_

#### Additional `kv_cache_dtype` Options

- `kv_cache_dtype="auto"`: Use the model's default data type
- `kv_cache_dtype="fp8_e4m3"`: Supported on CUDA 11.8+ and ROCm (AMD GPUs)
- `kv_cache_dtype="fp8_e5m2"`: Supported on CUDA 11.8+
- `kv_cache_dtype="nvfp4"` on dense MLA models: see [NVFP4 KV Cache for Dense MLA](#nvfp4-kv-cache-for-dense-mla)
- `kv_cache_dtype="nvfp4_swa_fp8"` / `"nvfp4_4over6_swa_fp8"`: NVFP4 for full-attention layers and FP8 for sliding-window layers; see [Hybrid NVFP4/FP8 KV Cache for Sliding-Window Models](#hybrid-nvfp4fp8-kv-cache-for-sliding-window-models-nvfp4_swa_fp8)

### NVFP4 KV Cache for Dense MLA

On dense MLA models (e.g. DeepSeek-V3, Kimi-K3), `kv_cache_dtype="nvfp4"` stores the 512 latent dims as NVFP4 and the 64 RoPE dims as FP8: 352 bytes per token per layer, instead of 576 for FP8.

- **Requirements:** the `FLASHINFER_MLA` backend, an SM100/SM103 GPU, BF16 activations (FP8- and NVFP4-weight checkpoints are fine), FlashInfer 0.7.4 or newer (for its Cake NVFP4 MLA decode) with its experimental kernel sources, and a CUDA 13.4+ toolkit at runtime. vLLM's nightly Docker images built with CUDA 13.4 or newer include those sources. FlashInfer's PyPI wheel leaves them out, so after installing or upgrading FlashInfer with pip, copy them from the same release's sdist into the installed package:

    ```bash
    ver=$(python -c 'from importlib.metadata import version; print(version("flashinfer-python"))')
    site=$(python -c 'from importlib.metadata import distribution; print(distribution("flashinfer-python").locate_file(""))')
    src=flashinfer/experimental/cake_mla_nvfp4_paged_decode/csrc
    curl -fsSL "https://files.pythonhosted.org/packages/source/f/flashinfer-python/flashinfer_python-${ver}.tar.gz" \
        | tar -xz -C "${site}" --strip-components=1 "flashinfer_python-${ver}/${src}"
    ```

    Without them, vLLM fails during CUDA graph capture at startup (or at the first decode with `--enforce-eager`) with a FlashInfer JIT build error about missing source files.
- **Scales:** each 16-value block gets an E4M3 scale when the cache is written. The per-tensor KV scale (`k_scale`, which the stored values are divided by) is loaded from the checkpoint as for FP8, and is 1.0 when the checkpoint has none, so no calibration is needed.
- **Not supported (refused at startup):** Kimi-K3's latency-specialized decode (`decode_backend: latency_specialized` in `--additional-config`); `--kv-cache-dtype-skip-layers` on hybrid MLA models such as Kimi-K3; and, under FP8 prefill, an MLA draft model whose `kv_cache_dtype` mixes `nvfp4` and `fp8` with the target's.

### Skipping Specific Layers from KV-Cache Quantization

Some attention layer types (e.g. sliding-window) are more sensitive to KV-cache quantization. The `--kv-cache-dtype-skip-layers` flag leaves the specified layers at the model's native dtype while keeping the rest of the layers under the chosen quantized dtype. The flag accepts either layer indices or layer-type names:

```bash
# Skip every sliding-window attention layer.
vllm serve <model> \
  --kv-cache-dtype fp8 \
  --kv-cache-dtype-skip-layers sliding_window

# Skip specific layer indices.
vllm serve <model> \
  --kv-cache-dtype fp8 \
  --kv-cache-dtype-skip-layers 0 1 23
```

When skipped layers create a mixed-precision KV cache, vLLM automatically clears newly allocated attention blocks before use. With pipeline parallelism, this behavior is coordinated across all stages, including stages whose local KV cache uses only one precision.

Programmatic usage:

```python
llm = LLM(
    model="meta-llama/Llama-3.1-8B-Instruct",
    kv_cache_dtype="fp8",
    kv_cache_dtype_skip_layers=["sliding_window"],
)
```

### Hybrid NVFP4/FP8 KV Cache for Sliding-Window Models (`nvfp4_swa_fp8`)

For hybrid models that interleave full-attention and sliding-window attention (SWA) layers, the `nvfp4_swa_fp8` and `nvfp4_4over6_swa_fp8` values of `--kv-cache-dtype` store full-attention layers in NVFP4 (or NVFP4 4over6) and sliding-window layers in FP8. This is opt-in; the default `--kv-cache-dtype auto` keeps every layer in the model's dtype. Like NVFP4 KV cache on its own, these recipes require SM100 GPUs with the FlashInfer TRT-LLM attention path.

```bash
# Full-attention layers: nvfp4. Sliding-window layers: fp8.
vllm serve <model> --kv-cache-dtype nvfp4_swa_fp8

# Full-attention layers: nvfp4_4over6. Sliding-window layers: fp8.
vllm serve <model> --kv-cache-dtype nvfp4_4over6_swa_fp8
```

Programmatic usage:

```python
llm = LLM(model="<model>", kv_cache_dtype="nvfp4_swa_fp8")
```

Compared with `--kv-cache-dtype fp8`, the KV capacity gain grows with `--max-model-len`. Sliding-window layers only hold the window plus in-flight tokens, so at long context lengths the NVFP4 full-attention layers dominate KV memory.

Layers passed to `--kv-cache-dtype-skip-layers` keep the model's native dtype under a recipe. A recipe cannot be combined with `--kv-cache-dtype-skip-layers sliding_window`, since the recipe already sets the sliding-window dtype.

All KV cache groups share one page size in bytes, so each FP8 sliding-window page holds as many tokens as fit in the NVFP4 full-attention page and is padded up to it. With the default block size, this costs about 11% of the sliding-window KV memory for 128-dim heads. An explicit `--block-size` smaller than the FP8 page at FlashInfer's smallest kernel block (16 tokens) is raised to fit it.

### Per-Layer KV-Cache Dtypes for MLA Models

For sparse MLA models (e.g. DeepSeek-V3.2), `--kv-cache-dtype-per-layer` sets the packed DS-MLA format of individual layers. It maps a format to the layer indices or ranges that use it. Layers not listed use `--kv-cache-dtype`. Only `fp8_ds_mla` and `nvfp4_ds_mla` are accepted.

Automatic backend selection uses each layer's cache format. If you specify an attention backend, it must support every requested format on your GPU.

```bash
# Use fp8_ds_mla for layers 0-2 and 59.
vllm serve <model> \
  --kv-cache-dtype nvfp4_ds_mla \
  --kv-cache-dtype-per-layer '{"fp8_ds_mla": "0-2,59"}' \
  --attention-backend FLASHMLA_SPARSE
```

---

## Examples

### 1. No Calibration (`kv_cache_dtype="fp8"`)

All quantization scales are set to 1.0.

```python
from vllm import LLM, SamplingParams

sampling_params = SamplingParams(temperature=0.7, top_p=0.8)
llm = LLM(
    model="meta-llama/Llama-2-7b-chat-hf",
    kv_cache_dtype="fp8",
)
prompt = "London is the capital of"
out = llm.generate(prompt, sampling_params)[0].outputs[0].text
print(out)
```

---

### 2. **[Recommended] Calibration Using a Dataset (with `llm-compressor`)**

For the highest-quality quantization, we recommend calibrating against a dataset using `llm-compressor`. This enables advanced strategies such as per-attention-head quantization.

#### Install the required package

```bash
pip install llmcompressor
```

#### Example: Quantize Llama Attention & KV Cache to FP8

```python
"""
Quantize Llama attention + KV cache to FP8 (choose either 'tensor' or 'attn_head' strategy)
using llm-compressor one-shot calibration.
"""

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from compressed_tensors.quantization import QuantizationScheme, QuantizationArgs

# -----------------------------
# Config
# -----------------------------
MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
DATASET_ID = "HuggingFaceH4/ultrachat_200k"
DATASET_SPLIT = "train_sft"
STRATEGY = "tensor"       # or "attn_head"
NUM_CALIB_SAMPLES = 512   # Good starting value
MAX_SEQ_LEN = 2048

# -----------------------------
# Helpers
# -----------------------------
def process_and_tokenize(example, tokenizer: AutoTokenizer):
    """Convert chat messages to tokens."""
    text = tokenizer.apply_chat_template(example["messages"], tokenize=False)
    return tokenizer(
        text,
        padding=False,
        max_length=MAX_SEQ_LEN,
        truncation=True,
        add_special_tokens=False,
    )

def build_recipe(strategy: str) -> QuantizationModifier:
    fp8_args = QuantizationArgs(num_bits=8, type="float", strategy=strategy)
    return QuantizationModifier(
        config_groups={
            "attention": QuantizationScheme(
                targets=["LlamaAttention"],  # Quantize queries: q_scale
                input_activations=fp8_args,
            )
        },
        kv_cache_scheme=fp8_args,           # Quantize KV cache: k/v_scale
    )

# -----------------------------
# Main
# -----------------------------
def main():
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    ds = load_dataset(DATASET_ID, split=f"{DATASET_SPLIT}[:{NUM_CALIB_SAMPLES}]")
    ds = ds.shuffle(seed=42)
    ds = ds.map(
        lambda ex: process_and_tokenize(ex, tokenizer),
        remove_columns=ds.column_names,
    )

    recipe = build_recipe(STRATEGY)
    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=MAX_SEQ_LEN,
        num_calibration_samples=NUM_CALIB_SAMPLES,
    )

    save_dir = f"{MODEL_ID.rstrip('/').split('/')[-1]}-kvattn-fp8-{STRATEGY}"
    model.save_pretrained(save_dir, save_compressed=True)
    tokenizer.save_pretrained(save_dir)

if __name__ == "__main__":
    main()
```

For more detailed and up-to-date examples, see the [`llm-compressor` official examples](https://github.com/vllm-project/llm-compressor/tree/main/examples/quantization_kv_cache).

---

## ManifoldKV (2–5 Bit Training-Free KV-Cache Compression)

ManifoldKV provides training-free, zero-calibration 2-, 3-, 4-, and 5-bit paged KV-cache compression on CUDA (including `sm_89+` FP8-MMA Tensor Core decode and FULL CUDA graphs) and Intel XPU using Haar/RHT2 orthogonal rotations, gated FP16 sub-block and APC-safe `P=16, M=4` Causal Anchor-Page DC centering, FP64-reanchored Dual-Band DC, online Value-Coherence `c_b*` scaling, physical 2-plane `Manifold-Nested` auto-demotion (`K4V4 -> K4V2`), NoPE / high-gain erasure-zeroing guard, fused post-RoPE Cauchy-Schwarz preconditioning for QK-norm models, optional absorbed `R_v` (`MANIFOLD_KV_ABSORBED_RV=1`), and `BlockPool`-backed exact BF16 tails (`head_size` in `{64, 128, 256, 512}`).

- `kv_cache_dtype="manifold_4b_s4d2b"`: ~4.74× KV compression (`D=128`), 4-bit Keys + `S4D-2b++` 16-shape SWAR sign-XOR 2-bit Values (recommended default for long-context / multi-turn agentic workloads)
- `kv_cache_dtype="manifold_4b4b"`: ~3.66× KV compression (`D=128`), lossless 4-bit K/V quality
- `kv_cache_dtype="manifold_s4d_2b2b"`: ~6.74× KV compression (`D=128`), `S4D-2b++` Signed-4D 16-shape 2-bit vector quantization
- `kv_cache_dtype="manifold_2b2b"`: ~6.74× KV compression (`D=128`), scalar 2-bit maximum concurrency
- `kv_cache_dtype="manifold_4b2b"` / `"manifold_4b3b"` / `"manifold_3b3b"` / `"manifold_3b2b"`: asymmetric and 3-bit trade-offs
- `kv_cache_dtype="manifold_5b4b_fp16"` / `"manifold_5b5b_fp16"`: near-exact 5-bit quality

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --kv-cache-dtype manifold_4b_s4d2b
```

Key environment knobs:
- `VLLM_MANIFOLD_ANCHOR_PAGE_16=1`: APC-safe `P=16, M=4` Causal Anchor-Pages with fused Triton `P=16` store
- `VLLM_MANIFOLD_DUAL_BAND_DC=1`: FP64-reanchored Dual-Band DC for fast-RoPE pairs
- `VLLM_MANIFOLD_VALUE_COHERENCE=1`: online Value-Coherence `c_b*` scaling
- `VLLM_MANIFOLD_AUTO_DEMOTE=1`: physical 2-plane `Manifold-Nested` auto-demotion (`K4V4 -> K4V2` default cap, FULL CUDA graphs supported)
- `MANIFOLD_KV_ABSORBED_RV=1`: absorb orthogonal `R_v` into `W_V`/`W_O` at model load
- `VLLM_MANIFOLD_LOCAL_TAIL=auto`: scale local tail / sink buffers to actual active KV budget
- `VLLM_MANIFOLD_USE_SCRATCH_PREFILL=1` (default): single shared bounded `<=16 MiB` (`<=32 MiB` ceiling, pre-reserved during `profile_run()`) chunk-and-merge FlashAttention-2 prefill (`=0` selects zero-scratch direct Triton prefill)
- `VLLM_MANIFOLD_VALUE_SCALE=auto`: automatically selects finite-D projection scaling for hybrid models (overridable with `ols` or `proj_exact`)
