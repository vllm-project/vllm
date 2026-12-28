# LLM Compressor

[LLM Compressor](https://docs.vllm.ai/projects/llm-compressor/en/latest/) is a library for optimizing models for deployment with vLLM.
It provides a comprehensive set of quantization algorithms, including support for techniques such as FP4, FP8, INT8, and INT4 quantization.

## Why use LLM Compressor?

Modern LLMs often contain billions of parameters stored in 16-bit or 32-bit floating point, requiring substantial GPU memory and limiting deployment options.
Quantization lowers memory requirements while maintaining inference output quality by reducing the precision of model weights and activations to smaller data types.

LLM Compressor provides the following benefits:

- **Reduced memory footprint**: Run larger models on smaller GPUs.
- **Lower inference costs**: Serve more concurrent users per GPU, directly reducing the cost per query in production deployments.
- **Faster inference**: Smaller data types mean less memory bandwidth consumed, which often translates to higher throughput, especially for memory-bound workloads.

LLM Compressor handles the complexity of quantization, calibration, and format conversion, producing models ready for immediate use with vLLM.

## Key features

- **Multiple Quantization Algorithms**: Support for AWQ, GPTQ, AutoRound, and Round-to-Nearest.
Also includes support for QuIP and SpinQuant-style transforms as well as KV cache and attention quantization.
- **Multiple Quantization Methods**: Support for FP8, INT8, INT4, NVFP4, MXFP4, MXFP6, and mixed-precision quantization
- **One-Shot Quantization**: Quantize models quickly with minimal calibration data
- **vLLM Integration**: Seamlessly deploy quantized models with vLLM using the compressed-tensors format
- **Hugging Face Compatibility**: Works with models from the Hugging Face Hub
- **MoNE Expert Pruning**: Replace selected MoE experts with constant novice vectors; see [MoNE support](../../../design/expert_substitution.md) for checkpoint requirements and supported backends.

## Mixed precision in fused layers

Projections that vLLM fuses into one layer must use compatible weight and activation schemes.
For example, `gate_proj` and `up_proj` in a fused `gate_up_proj` can belong to separate `compressed-tensors` groups, but cannot mix INT4 and INT8 weights or group sizes of 64 and 128.
An exact projection name overrides a path regex or `Linear` default, regardless of group order.
When multiple runtime classes match, the most specific class takes precedence over its base classes.
An ignored projection and a projection without a matching target both remain unquantized and can be fused together.
For integer and standard FP8 quantization, vLLM casts ordinary floating-point scales on load. For channelwise weights, omitting `group_size` and setting it to `-1` are equivalent.
In a dense MLP, `down_proj` can use a different precision. In a fused MoE layer, every expert projection shares one quantization method.
For example, if `w1` and `w3` share a buffer, excluding only `w3` or quantizing only one expert would mix unquantized and quantized weights.
When path rules are present, vLLM uses the Safetensors index or tensor headers to identify the stored projections and reject conflicting schemes before allocation.
For example, a checkpoint with a single `qkv_proj.weight` uses the rule for `qkv_proj`. A checkpoint with separate Q, K and V weights must resolve to compatible schemes for all three.
MoE weights can be split, fused within an expert, or stacked across experts. Both linear layers and experts can store scales separately from fused weights.
Without a Safetensors index or headers, vLLM uses the model's projection names and checks each incoming weight before copying it.
For example, if you ignore `mlp.gate_up_proj`, vLLM allocates an unquantized layer and rejects split INT8 weights. To load quantized `gate_proj` and `up_proj` weights, remove the fused exclusion or provide checkpoint metadata that identifies the split weights.
Use explicit targets for the stored names when a stream can use several layouts. W4A8 and W8A8 can both use `torch.int8`, so the storage dtype alone cannot identify the scheme.

## Resources

- [LLM Compressor examples](https://github.com/vllm-project/llm-compressor/tree/main/examples)
- [GitHub Repository](https://github.com/vllm-project/llm-compressor)
