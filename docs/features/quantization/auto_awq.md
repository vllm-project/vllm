# AutoAWQ

> ⚠️ **Warning:**
    The `AutoAWQ` library is deprecated. This functionality has been adopted by the vLLM project in [`llm-compressor`](https://github.com/vllm-project/llm-compressor/tree/main/examples/awq).
    For the recommended quantization workflow, please see the AWQ examples in [`llm-compressor`](https://github.com/vllm-project/llm-compressor/tree/main/examples/awq). For more details on the deprecation, refer to the original [AutoAWQ repository](https://github.com/casper-hansen/AutoAWQ).

AWQ (Activation-aware Weight Quantization) reduces model weights from BF16/FP16 to INT4, reducing the total model memory footprint and, in memory-bound workloads, latency. vLLM supports two kinds of AWQ checkpoints:

- **New checkpoints** produced with [`llm-compressor`](https://github.com/vllm-project/llm-compressor), saved in the `compressed-tensors` format. This is the recommended path for quantizing your own model.
- **Existing AutoAWQ checkpoints**, such as the many AWQ models already on [Hugging Face](https://huggingface.co/models?search=awq), which vLLM continues to load with `--quantization auto_awq`.

## Quantizing a model with llm-compressor

Install `llm-compressor` (in a separate environment from vLLM, as the two may not work together):

```bash
pip install llmcompressor
```

The AWQ recipe pairs an `AWQModifier`, which adjusts model scales using a small calibration dataset, with a `QuantizationModifier` that quantizes the weights. The following is adapted from the [`llama_example.py`](https://github.com/vllm-project/llm-compressor/blob/main/examples/awq/llama_example.py) example in `llm-compressor`:

??? code

    ```python
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier
    from llmcompressor.utils import load_context

    # Select model and load it.
    MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

    with load_context():
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    recipe = [
        AWQModifier(duo_scaling="both"),
        QuantizationModifier(
            ignore=["lm_head"],
            scheme="W4A16_ASYM",
            targets=["Linear"],
        ),
    ]

    # Apply algorithms.
    oneshot(
        model=model,
        dataset="perfectblend",
        splits="train[:512]",
        recipe=recipe,
        max_seq_length=512,
        num_calibration_samples=256,
    )

    # Save to disk compressed.
    SAVE_DIR = MODEL_ID.rstrip("/").split("/")[-1] + "-awq-asym"
    model.save_pretrained(SAVE_DIR, save_compressed=True)
    tokenizer.save_pretrained(SAVE_DIR)
    ```

To quantize a different model, change `MODEL_ID`; note that `AWQModifier` needs an AWQ mapping for the model family, and mappings for common families are built in. See the [AWQ examples](https://github.com/vllm-project/llm-compressor/tree/main/examples/awq) in `llm-compressor` for other model families (Qwen, MoE, and more), custom calibration datasets, and DDP variants.

## Serving an AWQ model with vLLM

### llm-compressor (compressed-tensors) checkpoints

Checkpoints saved with `save_compressed=True` declare their quantization config, so vLLM loads them without a `--quantization` flag:

```bash
vllm serve ./Meta-Llama-3-8B-Instruct-awq-asym
```

AWQ models are also supported directly through the LLM entrypoint:

??? code

    ```python
    from vllm import LLM, SamplingParams

    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

    llm = LLM(model="./Meta-Llama-3-8B-Instruct-awq-asym")
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
    ```

### Existing AutoAWQ checkpoints

Pre-existing AutoAWQ checkpoints are loaded by selecting the `auto_awq` quantization method explicitly. For example, to serve [TheBloke/Llama-2-7b-Chat-AWQ](https://huggingface.co/TheBloke/Llama-2-7b-Chat-AWQ):

```bash
vllm serve TheBloke/Llama-2-7b-Chat-AWQ --quantization auto_awq
```

Or through the LLM entrypoint:

??? code

    ```python
    from vllm import LLM, SamplingParams

    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

    llm = LLM(model="TheBloke/Llama-2-7b-Chat-AWQ", quantization="auto_awq")
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
    ```
