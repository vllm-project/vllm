# INT4 W4A16

vLLM supports quantizing weights to INT4 for memory savings and inference acceleration. This quantization method is particularly useful for reducing model size and maintaining low latency in workloads with low queries per second (QPS).

Please visit the HF collection of [quantized INT4 checkpoints of popular LLMs ready to use with vLLM](https://huggingface.co/collections/neuralmagic/int4-llms-for-vllm-668ec34bf3c9fa45f857df2c).

!!! note
    INT4 computation is supported on NVIDIA GPUs with compute capability > 8.0 (Ampere, Ada Lovelace, Hopper, Blackwell).

## Prerequisites

To use INT4 quantization with vLLM, you'll need to install the [llm-compressor](https://github.com/vllm-project/llm-compressor/) library:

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
    device_map="auto",
    dtype="auto",
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
```

### 2. Preparing Calibration Data

When quantizing weights to INT4, you need sample data to estimate the weight updates and calibrated scales.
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

Now, apply the quantization algorithms:

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier

# Configure the quantization algorithms
recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])

# Apply quantization
oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
)

# Save the compressed model: Meta-Llama-3-8B-Instruct-W4A16-G128
SAVE_DIR = MODEL_ID.split("/")[1] + "-W4A16-G128"
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
```

This process creates a W4A16 model with weights quantized to 4-bit integers.

### 4. Evaluating Accuracy

After quantization, you can load and run the model in vLLM:

```python
from vllm import LLM

llm = LLM("./Meta-Llama-3-8B-Instruct-W4A16-G128")
```

To evaluate accuracy, you can use `lm_eval`:

```bash
lm_eval --model vllm \
  --model_args pretrained="./Meta-Llama-3-8B-Instruct-W4A16-G128",add_bos_token=true \
  --tasks gsm8k \
  --num_fewshot 5 \
  --limit 250 \
  --batch_size 'auto'
```

!!! note
    Quantized models can be sensitive to the presence of the `bos` token. Make sure to include the `add_bos_token=True` argument when running evaluations.

## Serving a Pre-Quantized Checkpoint

You do not need to quantize a model yourself to serve one. If you already
have a W4A16 checkpoint — the directory saved in step 3 above, or a
pre-quantized checkpoint from the Hugging Face collection linked at the top
of this page — serve it directly:

```bash
vllm serve ./Meta-Llama-3-8B-Instruct-W4A16-G128 \
    --max-model-len 8192 \
    --max-num-seqs 32
```

Replace the path with a Hugging Face model ID to serve a published
checkpoint instead of a local directory. The two flags above are starting
points to tune (see [Memory sizing](#memory-sizing)), not requirements;
`vllm serve <checkpoint>` on its own also works.

No `--quantization` flag is needed for a pre-quantized checkpoint: vLLM
reads the `quant_method` from the checkpoint's `config.json` and selects
the method from it (see
[Methods and Schemes](../formats.md#methods)). In particular, do not pass
an online-quantization shorthand for a checkpoint that is already
quantized, and do not copy the `--quantization auto_awq` flag from the
[AutoAWQ](../auto_awq.md) page — that flag is for AWQ-format checkpoints,
not for llm-compressor (compressed-tensors) W4A16 checkpoints.

Once the server is up, confirm the served model name before sending
requests:

```bash
curl http://localhost:8000/v1/models
```

The startup log is also where vLLM reports which kernel backend it
selected for the quantized layers; that log line is the authoritative
answer for your deployment. By default (`--linear-backend auto`) vLLM
tries the registered kernels in priority order and uses the first one that
supports your device and layer shapes. Only pin a backend with
`--linear-backend` if you have a reason to: an explicitly requested
backend that cannot run on your device or implement a layer fails startup
instead of falling back. See [Kernel Backends](../kernels.md).

### Choosing INT4 W4A16 vs FP8, AWQ, and W4A8

W4A16 means 4-bit weights with 16-bit activations. It is a weight-only
scheme: it saves weight memory, but the matrix multiply still runs in
16-bit because activations are not quantized (see
[Methods and Schemes](../formats.md#terms)). That shapes when it is the
right choice:

| Scheme | Weights / activations | When to consider it |
| ------ | --------------------- | ------------------- |
| INT4 W4A16 (this page) | 4-bit / 16-bit | Smallest weight footprint of the schemes here; fitting a larger model on a GPU, or leaving more room for KV cache, especially at low QPS. Requires NVIDIA compute capability > 8.0 (see the note at the top of this page). |
| [FP8 W8A8](fp8.md) | 8-bit / 8-bit | Weights are roughly twice the size of INT4, but activations are quantized too and FP8 computation is hardware-accelerated on Ada Lovelace, Hopper, and Blackwell (compute capability >= 8.9). Consider it when throughput at higher batch sizes matters more than the last increment of weight memory, and evaluate accuracy for your model. |
| [AWQ](../auto_awq.md) | 4-bit / 16-bit | Also INT4 weight-only, but a different quantization algorithm and checkpoint format. If you already have an AWQ checkpoint, serve it as-is following the AutoAWQ page. For new quantization work, note that the AutoAWQ library is deprecated and its workflow has moved to llm-compressor's AWQ examples. |
| [INT8 W4A8](int8_w4a8.md) | 4-bit / 8-bit | Quantizes activations to INT8 as well. The llm-compressor W4A8 flow documented here targets Arm CPUs (accelerated through KleidiAI); check the [supported-hardware table](../README.md#supported-hardware) before assuming it applies to your GPU. |

These are starting points, not a ranking: the accuracy and speed you get
depend on the model, the calibration data, the kernel selected, and your
batch sizes and sequence lengths. Quantize (or pick) a checkpoint, run the
evaluation in step 4, and benchmark with your own traffic shape before
committing to a scheme.

### Memory sizing

Budget GPU memory in three parts; W4A16 only shrinks the first:

1. **Weights.** Quantized linear layers cost about 0.5 bytes per parameter
   (4 bits), plus one scale per group of weights (group size 128 in the
   recipe above). Layers the recipe ignores — `lm_head` in the examples
   above — and any other unquantized tensors stay at their original
   precision, so the whole checkpoint is not exactly one quarter of its
   BF16 size. As an illustration only: an 8B-parameter model is about
   16 GB in BF16, and its quantized weights alone would be roughly 4 GB
   before scales and unquantized layers. Check the actual checkpoint size
   and the weight-loading line in the startup log rather than relying on
   the arithmetic.
2. **KV cache.** W4A16 does not shrink the KV cache: activations remain
   16-bit, and KV-cache quantization is a
   [separate setting](../quantized_kvcache.md). The memory freed by INT4
   weights is what lets you afford a longer context or more concurrent
   sequences, but the cache still grows with `--max-model-len` and
   `--max-num-seqs`. If you run out of memory, lowering those two values
   is the first lever; see
   [Conserving Memory](../../../configuration/conserving_memory.md).
3. **Everything else.** Activations, CUDA graphs, and framework overhead
   also consume GPU memory, and other processes sharing the GPU reduce
   what is available. `--gpu-memory-utilization` sets the fraction of GPU
   memory vLLM may use for the model executor; leave it unset unless
   something outside vLLM needs memory on the same GPU, in which case set
   it below 1.0 to leave room.

A practical order: start from the checkpoint size, set `--max-model-len`
to the longest prompt plus output you actually need to serve, then raise
`--max-num-seqs` until either throughput stops improving or you approach
the memory limit, re-checking accuracy and latency at each step.

## Best Practices

- Start with 512 samples for calibration data, and increase if accuracy drops
- Ensure the calibration data contains a high variety of samples to prevent overfitting towards a specific use case
- Use a sequence length of 2048 as a starting point
- Employ the chat template or instruction template that the model was trained with
- If you've fine-tuned a model, consider using a sample of your training data for calibration
- Tune key hyperparameters to the quantization algorithm:
    - `dampening_frac` sets how much influence the GPTQ algorithm has. Lower values can improve accuracy, but can lead to numerical instabilities that cause the algorithm to fail.
    - `actorder` sets the activation ordering. When compressing the weights of a layer weight, the order in which channels are quantized matters. Setting `actorder="weight"` can improve accuracy without added latency.

The following is an example of an expanded quantization recipe you can tune to your own use case:

```python
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    QuantizationStrategy,
    QuantizationType,
)
recipe = GPTQModifier(
    targets="Linear",
    config_groups={
        "config_group": QuantizationScheme(
            targets=["Linear"],
            weights=QuantizationArgs(
                num_bits=4,
                type=QuantizationType.INT,
                strategy=QuantizationStrategy.GROUP,
                group_size=128,
                symmetric=True,
                dynamic=False,
                actorder="weight",
            ),
        ),
    },
    ignore=["lm_head"],
    update_size=NUM_CALIBRATION_SAMPLES,
    dampening_frac=0.01,
)
```

## Troubleshooting and Support

If you encounter any issues or have feature requests, please open an issue on the [vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor/issues) GitHub repository. The full INT4 quantization example in `llm-compressor` is available [here](https://github.com/vllm-project/llm-compressor/blob/main/examples/quantization_w4a16/llama3_example.py).

Common serving problems, before opening an issue:

- **Out of memory at startup despite the small checkpoint.** The weights
  are only part of the budget (see [Memory sizing](#memory-sizing)).
  Lower `--max-model-len` and `--max-num-seqs`, check whether another
  process is sharing the GPU, and consider tensor parallelism across
  multiple GPUs for larger models.
- **vLLM does not recognize the quantization, or loads the model as
  unquantized.** Confirm the checkpoint directory contains the
  quantization configuration written by llm-compressor (a
  compressed-tensors `quant_method` in `config.json`) and that you are not
  passing a conflicting `--quantization` flag; for a pre-quantized
  checkpoint the flag is normally omitted.
- **Startup fails after pinning `--linear-backend`.** An explicitly
  requested backend that cannot run on your device or layer shapes fails
  instead of falling back. Remove the flag to return to automatic
  selection and check the backend named in the startup log; see
  [Kernel Backends](../kernels.md).
- **Accuracy is worse than expected.** Re-check the calibration data and
  hyperparameters in [Best Practices](#best-practices), confirm the chat
  template and `bos` handling match how the model was trained and
  evaluated, and compare against the unquantized model (and, on supported
  hardware, an FP8 checkpoint) on your own evaluation before concluding
  INT4 is the problem.
