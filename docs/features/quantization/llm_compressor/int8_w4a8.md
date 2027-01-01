# INT8 W4A8

vLLM supports quantizing weights to INT4 and activations to INT8 for memory savings and inference acceleration.
This quantization method is particularly useful for reducing model size while maintaining good performance.

## Prerequisites

To use INT8 W4A8 quantization with vLLM, you'll need to install the [llm-compressor](https://github.com/vllm-project/llm-compressor/) library.

```bash
(venv-llm-compressor) pip install llmcompressor
```

Additionally, install `vllm` and `lm-evaluation-harness` for evaluation:

```bash
(venv-vllm) pip install vllm "lm-eval[api]>=0.4.12"
```

Please use separate environments for vLLM and llm-compressor as they might not work together.

## Quantization Process

The quantization process involves four main steps:

1. Loading the model
2. Preparing calibration data
3. Applying quantization
4. Evaluating accuracy in vLLM

### 1. Loading the Model

Load your model and tokenizer using the standard `transformers` AutoModel classes:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype="auto",
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
```

### 2. Preparing Calibration Data

When quantizing activations to INT8 and weights to INT4, you need sample data to estimate the activation scales.
It's best to use calibration data that closely matches your deployment data.
For a general-purpose instruction-tuned model, you can use a dataset like `ultrachat`:

```python
from datasets import load_dataset

NUM_CALIBRATION_SAMPLES = 512
MAX_SEQUENCE_LENGTH = 2048

# Load and preprocess the dataset
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
ds = ds.shuffle(seed=42).select(range(NUM_CALIBRATION_SAMPLES))

def preprocess(example):
    return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}
ds = ds.map(preprocess)

def tokenize(sample):
    return tokenizer(sample["text"], padding=False, max_length=MAX_SEQUENCE_LENGTH, truncation=True, add_special_tokens=False)
ds = ds.map(tokenize, remove_columns=ds.column_names)
```

### 3. Applying Quantization

Now, apply the quantization algorithms.

The following recipes create W4A8 models (int4 weights, int8 activations). On Arm® CPUs, this is accelerated through [KleidiAI](https://github.com/ARM-software/kleidiai).

Use groupwise for best accuracy, and channelwise for best inference performance.

=== "Groupwise"

    ```python
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier

    # Configure the quantization algorithms
    recipe = [
        GPTQModifier(
            targets="Linear",
            scheme="W4A8",
            ignore=["lm_head"],
            dampening_frac=0.01
        ),
    ]

    # Apply quantization
    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=MAX_SEQUENCE_LENGTH,
        num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    )

    # Save the compressed model: Meta-Llama-3-8B-Instruct-W4A8-G128-Dynamic-Per-Token
    SAVE_DIR = MODEL_ID.split("/")[1] + "-W4A8-G128-Dynamic-Per-Token"
    model.save_pretrained(SAVE_DIR, save_compressed=True)
    tokenizer.save_pretrained(SAVE_DIR)
    ```

=== "Channelwise"

    ```python
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from compressed_tensors.quantization import QuantizationStrategy, QuantizationType

    scheme = {
        "targets": ["Linear"],
        "weights": {
            "num_bits": 4,
            "type": QuantizationType.INT,
            "strategy": QuantizationStrategy.CHANNEL,
            "symmetric": True,
            "dynamic": False,
            "group_size": None,
        },
        "input_activations": {
            "num_bits": 8,
            "type": QuantizationType.INT,
            "strategy": QuantizationStrategy.TOKEN,
            "dynamic": True,
            "symmetric": False,
            "observer": None,
        },
        "output_activations": None,
    }

    recipe = [
        GPTQModifier(
            targets="Linear",
            config_groups={"group_0": scheme},
            ignore=["lm_head"],
            dampening_frac=0.01,
        ),
    ]

    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=MAX_SEQUENCE_LENGTH,
        num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    )

    # Save the compressed model: Meta-Llama-3-8B-Instruct-W4A8-Channelwise-Dynamic-Per-Token
    SAVE_DIR = MODEL_ID.split("/")[1] + "-W4A8-Channelwise-Dynamic-Per-Token"
    model.save_pretrained(SAVE_DIR, save_compressed=True)
    tokenizer.save_pretrained(SAVE_DIR)
    ```

### 4. Evaluating Accuracy

=== "Groupwise"

    After quantization, you can load and run the model in vLLM:

    ```python
    from vllm import LLM

    llm = LLM("./Meta-Llama-3-8B-Instruct-W4A8-G128-Dynamic-Per-Token")
    ```

    To evaluate accuracy, you can use `lm_eval`:

    ```bash
    lm_eval --model vllm \
        --model_args pretrained="./Meta-Llama-3-8B-Instruct-W4A8-G128-Dynamic-Per-Token",add_bos_token=true \
        --tasks gsm8k \
        --num_fewshot 5 \
        --limit 250 \
        --batch_size 'auto'
    ```

=== "Channelwise"

    After quantization, you can load and run the model in vLLM:

    ```python
    from vllm import LLM

    llm = LLM("./Meta-Llama-3-8B-Instruct-W4A8-Channelwise-Dynamic-Per-Token")
    ```

    To evaluate accuracy, you can use `lm_eval`:

    ```bash
    lm_eval --model vllm \
        --model_args pretrained="./Meta-Llama-3-8B-Instruct-W4A8-Channelwise-Dynamic-Per-Token",add_bos_token=true \
        --tasks gsm8k \
        --num_fewshot 5 \
        --limit 250 \
        --batch_size 'auto'
    ```

!!! note
    Quantized models can be sensitive to the presence of the `bos` token. Make sure to include the `add_bos_token=True` argument when running evaluations.

## Serving a W4A8 Checkpoint

Serve a checkpoint produced by either recipe above with `vllm serve`.
llm-compressor writes the compressed-tensors format, and for a
pre-quantized checkpoint vLLM reads `quant_method` from `config.json`
and selects the method itself, so `--quantization` is normally omitted
(see [Methods and Schemes](../formats.md)):

```bash
# Groupwise (best accuracy, per the recipes above)
vllm serve ./Meta-Llama-3-8B-Instruct-W4A8-G128-Dynamic-Per-Token

# Channelwise (best inference performance, per the recipes above)
vllm serve ./Meta-Llama-3-8B-Instruct-W4A8-Channelwise-Dynamic-Per-Token
```

Verify the server registered the model, then run a smoke request:

```bash
curl http://localhost:8000/v1/models

curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./Meta-Llama-3-8B-Instruct-W4A8-G128-Dynamic-Per-Token",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "max_tokens": 32
  }'
```

A successful response only proves the checkpoint loaded. It does not
prove INT8 activations are executing: check the startup log for the
selected kernel and for any activation-quantization fallback warning.
The selected kernel class logged at startup is the authoritative answer
for a deployment (see [Kernel Backends](../kernels.md)). If you would
rather fail startup than silently run a different activation scheme,
forbid the fallback:

```bash
VLLM_STRICT_QUANT_SCHEME=1 \
  vllm serve ./Meta-Llama-3-8B-Instruct-W4A8-G128-Dynamic-Per-Token
```

## Hardware and Kernel Support

Read this section before choosing W4A8 for a GPU deployment. The
[supported-hardware table](../README.md#supported-hardware) lists
`llm-compressor INT8 (W4A8)` as supported on Arm CPU only, and not on
Volta, Turing, Ampere, Ada, Hopper, AMD GPU, Intel GPU, or x86 CPU.
Consistent with that, the recipes above note that on Arm CPUs W4A8 is
accelerated through KleidiAI. The table is explicitly subject to
change, so re-check it for your vLLM version rather than treating this
page as a permanent support matrix.

Two related notes in the quantization overview matter when a W4A8
checkpoint does load on other hardware:

- Checkpoints that declare 8-bit activations, such as compressed-tensors
  W4A8, select a kernel that supports them automatically — when such a
  kernel is available for the device and deployment.
- When it is not, vLLM by default falls back to a weight-only kernel
  that keeps the quantized weights but runs activations in 16-bit, and
  logs a warning. In particular, Marlin kernels no longer quantize
  activations to INT8 or FP8 and always run with 16-bit activations, so
  a W4A8 checkpoint served through Marlin is executing as W4A16, not
  W4A8. `VLLM_STRICT_QUANT_SCHEME=1` forbids this fallback; see
  [Activation Quantization Fallbacks](../README.md#activation-quantization-fallbacks).

Running a weight-only (W4A16) checkpoint with 8-bit activations is a
separate path from the calibrated recipes on this page: the overview
documents the `humming` quantization method with
`VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8"}'` for GPTQ, AWQ, or
compressed-tensors weight-only checkpoints. Do not assume it is
equivalent to a checkpoint calibrated as W4A8, and verify the selected
kernel and accuracy the same way.

## Choosing W4A8 vs W4A16 vs FP8 vs INT8 W8A8

| | INT8 W4A8 (this page) | INT4 W4A16 | FP8 W8A8 | INT8 W8A8 |
| --- | --- | --- | --- | --- |
| Weights / activations | 4-bit int / 8-bit int | 4-bit int / 16-bit | 8-bit float / 8-bit float | 8-bit int / 8-bit int |
| Quantized-weight memory vs BF16 | ~1/4 | ~1/4 | ~1/2 | ~1/2 |
| Documented hardware | Arm CPU (KleidiAI); see the support table above | NVIDIA compute capability > 8.0 (Ampere, Ada Lovelace, Hopper, Blackwell) | NVIDIA compute capability >= 8.9 (Ada Lovelace, Hopper, Blackwell) for W8A8; Turing/Ampere run weight-only W8A16 via Marlin | NVIDIA compute capability > 7.5 (Turing, Ampere, Ada Lovelace, Hopper), not Blackwell (cc >= 10.0); x86 and Arm CPU in the support table |
| Calibration in these recipes | Yes: GPTQ, groupwise or channelwise, dynamic per-token INT8 activations | Yes | Dynamic scheme needs no calibration data | Yes: SmoothQuant + GPTQ |

Rules of thumb:

- Pick W4A8 when you are deploying on Arm CPU, want 4-bit weight
  memory with an 8-bit activation path, and have confirmed from the
  startup log (or strict mode) that the INT8 activation scheme is
  actually executing. Within W4A8, use groupwise for best accuracy and
  channelwise for best inference performance, then validate both claims
  on your model and workload.
- On NVIDIA GPUs, start from the schemes those pages document for the
  GPU: [INT4 W4A16](int4.md) when 4-bit weight memory and low-QPS
  latency are the goal, [FP8 W8A8](fp8.md) on Ada/Hopper/Blackwell, and
  [INT8 W8A8](int8_w8a8.md) on Turing through Hopper. A W4A8 checkpoint
  that falls back to 16-bit activations gives you W4A16 execution with
  W4A8 calibration assumptions, which is rarely what you intended.
- Whichever scheme you pick, compare accuracy against the BF16 base
  model with identical evaluation settings (tasks, few-shot count,
  prompts, and `add_bos_token` handling). The `--limit 250` GSM8K run
  above is a smoke test; sampling noise at that size is on the order of
  a few percentage points, so it cannot resolve small deltas.

## Memory Sizing

Budget weights, KV cache, and runtime overhead separately; W4A8 only
shrinks the first term:

- **Weights:** roughly 0.5 bytes per quantized parameter, vs 2 bytes in
  BF16, so the quantized linear layers take about a quarter of their
  BF16 size. An 8B model does not therefore drop from ~16 GB to exactly
  ~4 GB: the `lm_head` ignored by both recipes above, embeddings, and
  any other unquantized tensors stay at higher precision, and weight
  scales add overhead (more scale values for groupwise than for
  channelwise). Read the actual checkpoint size and the startup log
  rather than sizing from the parameter count alone.
- **KV cache:** unchanged by W4A8 weight/activation quantization. It
  still scales with context length, batch size, layers, and KV heads,
  and at long context or high concurrency it can exceed the quantized
  weights. If you need that term smaller too, see
  [quantized KV cache](../quantized_kvcache.md), which is a separate
  setting from weight quantization.
- **Headroom:** on CPU, size host RAM for weights plus KV cache; the
  CPU backend's KV-cache size can be set with `VLLM_CPU_KVCACHE_SPACE`
  (GiB), as described in
  [Conserving Memory](../../configuration/conserving_memory.md).
  `--max-model-len` and `--max-num-seqs` bound context length and
  concurrent sequences, and therefore KV-cache demand. On GPU
  deployments, `--gpu-memory-utilization` is the fraction of GPU memory
  budgeted for the model executor; lowering it takes memory away from
  the KV cache, so set it deliberately when other processes share the
  GPU rather than copying a value from another deployment.

## Best Practices

- Start with 512 samples for calibration data (increase if accuracy drops)
- Use a sequence length of 2048 as a starting point
- Employ the chat template or instruction template that the model was trained with
- If you've fine-tuned a model, consider using a sample of your training data for calibration

## Troubleshooting and Support

If you encounter any issues or have feature requests, please open an issue on the [vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor/issues) GitHub repository.

Common deployment issues:

- **Model loads but performance looks like W4A16:** check the startup
  log for the selected kernel and any activation-quantization fallback
  warning. Marlin always runs 16-bit activations; re-run with
  `VLLM_STRICT_QUANT_SCHEME=1` to fail startup instead of falling back,
  and confirm your hardware is in the supported-hardware table for
  `llm-compressor INT8 (W4A8)` (Arm CPU at the time of writing).
- **Out of memory despite the smaller checkpoint:** weights shrank to
  roughly a quarter, the KV cache did not. Reduce `--max-model-len` or
  `--max-num-seqs`, and on CPU check host RAM and
  `VLLM_CPU_KVCACHE_SPACE` before re-quantizing.
- **Accuracy well below the BF16 baseline:** verify the `bos` token
  handling noted above, try the groupwise recipe if you calibrated
  channelwise, and revisit calibration data and sample count. Compare
  against BF16 with identical evaluation settings so the delta is
  attributable to quantization.
