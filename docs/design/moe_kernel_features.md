# Fused MoE Kernel Features

The purpose of this document is to provide an overview of the various MoE kernels (both modular and non-modular) so it will be easier to select an appropriate set of kernels for any particular situation. This includes information about the all2all backends used by modular kernels.

## Fused MoE Modular All2All backends

There are a number of all2all communication backends that are used to implement expert parallelism (EP) for the `MoERunner` layer. The different `FusedMoEPrepareAndFinalizeModular` subclasses provide an interface for each all2all backend.

The following table describes the relevant features of each backend, i.e. activation format, supported quantization schemes and async support.

The output activation format (standard, padded standard, or batched) corresponds to the output of the prepare step of the `FusedMoEPrepareAndFinalizeModular` subclass, and the experts must accept that format. All the backend `prepare` methods expect activations in the standard format. `finalize` combines the experts' results into the caller-provided standard-format output buffer. More details on the formats can be found in the [Fused MoE Modular Kernel](./fused_moe_modular_kernel.md) document.

The quantization types describe example MoE schemes each adapter can serve. The quantization format column describes the activations `prepare` can supply to the experts. Dispatch can use a different representation, such as when DeepEP HT dispatches blockwise FP8 directly but quantizes other FP8 formats after dispatch. `none` means unquantized FP16 and/or BF16, depending on the backend.

Async prepare/finalize can enable Dual Batch Overlap (DBO) and shared-expert overlap during combine, subject to the deployment configuration. The synchronous AllGather/ReduceScatter adapter also supports DBO on ROCm.

Some models, such as Llama 4, apply router weights before the expert activation. In the communication table, `Y` means the adapter can apply the weights during prepare for top-1 routing. Experts can also request input-side weighting in GEMM1. See the [top-k weighting contract](./fused_moe_modular_kernel.md#topkweightandreduce).

Select a communication backend with `--all2all-backend` or `ParallelConfig.all2all_backend`. The [deployment guide](../serving/expert_parallel_deployment.md#backend-selection-guide) describes how `auto` resolves the choice. The removed `naive` and `pplx` options resolve to `allgather_reducescatter`. `flashinfer_all2allv` is a deprecated alias for `flashinfer_nvlink_two_sided`.

Most distributed adapters are gated by `FusedMoEParallelConfig.use_all2all_kernels`, which requires EP with DP, PCP, or sequence parallelism. The modular path uses AllGather/ReduceScatter for DP without EP. Passthrough and local adapters have separate construction paths.

<style>
td {
  padding: 0.5rem !important;
  white-space: nowrap;
}

th {
  padding: 0.5rem !important;
  min-width: 0 !important;
}
</style>

| Backend | Output act. format | Quant. types | Quant. format | Async | Apply Weight On Input | Subclass |
| ------- | ------------------ | ------------ | ------------- | ----- | --------------------- | --------- |
| deepep_high_throughput | standard | none,fp8,</br>weight-only<sup>9</sup> | N/A,G(128),A,T<sup>2</sup> | Y | Y | [`DeepEPHTPrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ht.DeepEPHTPrepareAndFinalize] |
| deepep_low_latency | batched | none,fp8,nvfp4,</br>mxfp8,weight-only<sup>9</sup> | N/A,G(16),G(128),A,T<sup>3</sup> | Y | Y | [`DeepEPLLPrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ll.DeepEPLLPrepareAndFinalize] |
| flashinfer_nvlink_two_sided | standard | none,nvfp4,</br>fp8,mxfp8 | N/A,G(16),G(32),G(128) | N | Y | [`FlashInferNVLinkTwoSidedPrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_nvlink_two_sided.FlashInferNVLinkTwoSidedPrepareAndFinalize] |
| flashinfer_nvlink_one_sided | standard | none,nvfp4,</br>mxfp8,block FP8,</br>weight-only<sup>9</sup> | N/A,G(16),G(32),G(128) | N | Y | [`FlashInferNVLinkOneSidedPrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_nvlink_one_sided.FlashInferNVLinkOneSidedPrepareAndFinalize] |
| deepep_v2 | padded standard | none,nvfp4,</br>mxfp8,fp8<sup>7</sup> | N/A,G(16),G(32),</br>G(128),A,T | Y | Y | [`DeepEPV2PrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_v2.DeepEPV2PrepareAndFinalize] |
| nixl_ep | batched | none,fp8,nvfp4,</br>mxfp8<sup>7</sup> | N/A,G(128),A,T | Y | Y | [`NixlEPPrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.nixl_ep.NixlEPPrepareAndFinalize] |
| mooncake_ep | batched | none,block FP8<sup>10</sup> | N/A,G(128) | Y | Y | [`MooncakeEPPrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.mooncake_ep.MooncakeEPPrepareAndFinalize] |
| mori (EPv2) | standard | none,fp8,mxfp4<sup>6</sup> | N/A | N | N | [`MoriEPv2PrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.mori_epv2.MoriEPv2PrepareAndFinalize] |
| mori (EPv1 fallback),</br>mori_high_throughput,</br>mori_low_latency | standard | none,mxfp4,</br>fp8,mxfp8<sup>11</sup> | N/A,G(32),</br>G(128),A,T | N | N | [`MoriPrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.mori.MoriPrepareAndFinalize] |
| moonep | standard | none | N/A | N | Y | [`MoonEPPrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.moonep.MoonEPPrepareAndFinalize] |
| alltoall_batched (XPU modular)<sup>8</sup> | batched | none | N/A | N | Y | [`AllToAllBatchedPrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.alltoall_batched.AllToAllBatchedPrepareAndFinalize] |
| allgather_reducescatter | standard | all<sup>1</sup> | G,A,T | N | Y | [`MoEPrepareAndFinalizeNaiveDPEPModular`][vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular] |
| (no dispatch)<sup>5</sup> | standard | all<sup>1</sup> | G,A,T | N | Y | [`MoEPrepareAndFinalizeNoDPEPModular`][vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep.MoEPrepareAndFinalizeNoDPEPModular] |
| (batched no-op)<sup>5</sup> | batched | all<sup>1</sup> | G,A,T | N | Y | [`BatchedPrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.batched.BatchedPrepareAndFinalize] |
| passthrough<sup>4</sup> | standard | nvfp4,mxfp4,</br>block FP8 | N/A | N | N | [`PassThroughPrepareAndFinalize`][vllm.model_executor.layers.fused_moe.prepare_finalize.passthrough.PassThroughPrepareAndFinalize] |

!!! info "Table key"
    1. Types include none, mxfp4, nvfp4, mxfp8, int4, int8, and fp8, subject to the paired experts and adapter's input-quantization contract.
    2. A,T quantization occurs after dispatch.
    3. Blockwise FP8 can be quantized during dispatch. Other FP8 schemes can quantize after dispatch. Fused NVFP4 dispatch requires the optional DeepEP hybrid-EP implementation. Otherwise NVFP4 uses BF16 dispatch and quantizes in the CuteDSL experts. MXFP8 also uses BF16 dispatch and quantizes in the batched CuteDSL experts.
    4. vLLM automatically binds `passthrough` to the FlashInfer MoE-EP megakernels selected with `--moe-backend`. The adapter passes through activations and routing metadata. The experts own dispatch, input quantization, and combine.
    5. These adapters avoid cross-rank communication but must still match the experts' layout and input-quantization requirements. `MoEPrepareAndFinalizeNoDPEPModular` is the normal local modular adapter when no dispatch is needed. `BatchedPrepareAndFinalize` reorganizes tokens locally, including the XPU `--moe-backend batched_triton` path. It rejects `defer_input_quant=True`. Neither adapter is selected by an `--all2all-backend` name.
    6. MoRI EPv2 dispatches BF16. It requires experts that accept unquantized activations, such as AITER fused MoE, and excludes per-tensor FP8 activation quantization. See the [MoRI deployment requirements](../serving/expert_parallel_deployment.md#mori-ep-rocm).
    7. Dispatch can use higher-precision activations. NIXL EP sends BF16 for NVFP4 and MXFP8, which compatible batched CuteDSL experts quantize internally.
    8. The production factory selects this batched adapter only for modular execution on XPU. Other platforms or monolithic execution take the naive DP/EP construction branch instead; the backend name alone does not establish a supported batched pairing.
    9. Weight-only schemes send unquantized activations. The supported schemes depend on the paired experts, such as compatible Marlin kernels. DeepEP LL and NIXL EP reject `defer_input_quant=True`. Humming can use DeepEP LL with prequantized group-128 FP8 activations.
    10. Mooncake EP only accepts BF16 input and dispatches either BF16 or block FP8. It does not support deferred input quantization. See [Mooncake EP deployment](../serving/expert_parallel_deployment.md#mooncake-ep) for installation and elastic limits.
    11. MoRI EPv1 can quantize activations to group-32 MXFP8 before dispatch for compatible AITER MXFP4 experts.

    ---

    - G - Grouped
    - G(N) - Grouped w/block size N
    - A - Per activation token
    - T - Per tensor
    - Padded standard - token-major with `-1` in every top-k ID slot of an inactive row. Experts must ignore inactive rows completely.

The following quantization methods can use modular kernels, depending on the selected backend.

- [`UnquantizedFusedMoEMethod`][vllm.model_executor.layers.fused_moe.UnquantizedFusedMoEMethod]
- [`Fp8MoEMethod`][vllm.model_executor.layers.quantization.fp8.Fp8MoEMethod]
- [`ModelOptFp8MoEMethod`][vllm.model_executor.layers.quantization.modelopt.ModelOptFp8MoEMethod], [`ModelOptNvFp4FusedMoE`][vllm.model_executor.layers.quantization.modelopt.ModelOptNvFp4FusedMoE], [`ModelOptMxFp8FusedMoE`][vllm.model_executor.layers.quantization.modelopt.ModelOptMxFp8FusedMoE], [`ModelOptInt8PbWoMoEMethod`][vllm.model_executor.layers.quantization.modelopt.ModelOptInt8PbWoMoEMethod]
- [`CompressedTensorsW8A8Fp8MoEMethod`][vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8.CompressedTensorsW8A8Fp8MoEMethod]
- [`CompressedTensorsW4A4Nvfp4MoEMethod`][vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4.CompressedTensorsW4A4Nvfp4MoEMethod]
- [`CompressedTensorsW4A4Mxfp4MoEMethod`][vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_mxfp4.CompressedTensorsW4A4Mxfp4MoEMethod]
- [`CompressedTensorsW8A8Int8MoEMethod`][vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_int8.CompressedTensorsW8A8Int8MoEMethod]
- [`CompressedTensorsW8A8Mxfp8MoEMethod`][vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_mxfp8.CompressedTensorsW8A8Mxfp8MoEMethod]
- [`CompressedTensorsWNA16MoEMethod`][vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16.CompressedTensorsWNA16MoEMethod]
- [`CompressedTensorsW4A8Fp8MoEMethod`][vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a8_fp8.CompressedTensorsW4A8Fp8MoEMethod]
- [`CompressedTensorsW4A8Int8MoEMethod`][vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a8_int8.CompressedTensorsW4A8Int8MoEMethod]
- [`HummingMoEMethod`][vllm.model_executor.layers.quantization.humming.HummingMoEMethod]
- [`MoeWNA16Method`][vllm.model_executor.layers.quantization.moe_wna16.MoeWNA16Method]
- [`AutoGPTQMoEMethod`][vllm.model_executor.layers.quantization.auto_gptq.AutoGPTQMoEMethod]
- Online methods include `Fp8PerTensorOnlineMoEMethod`, `Fp8PerBlockOnlineMoEMethod`, `Mxfp4OnlineMoEMethod`, `Mxfp8OnlineMoEMethod`, `Nvfp4OnlineMoEMethod`, `Int8OnlineMoEMethod`, and `Int4PerGroup32OnlineMoEMethod`.
- Quark methods: `QuarkW8A8Fp8MoEMethod`, `QuarkW8A8Int8MoEMethod`, `QuarkW4A8Fp8MoEMethod`, `QuarkOCP_MX_MoEMethod`, `QuarkNvfp4MoEMethod`

Shared backend selection is organized under [`fused_moe/oracle/`](../../vllm/model_executor/layers/fused_moe/oracle/). The oracles use experts support predicates and deployment configuration to select a backend. The FP8 oracle calls `prepare_fp8_weights()` on the selected experts class when it provides that hook. Specialized and legacy paths can perform selection or construction in the quantization method or its helpers.

## Fused Experts Kernels

There are a number of MoE experts kernel implementations for different quantization types and architectures. Most follow the general API of the base Triton [`fused_experts`][vllm.model_executor.layers.fused_moe.fused_moe.fused_experts] function. Many have modular kernel adapters, so they can be used with compatible all2all backends. The following non-exhaustive table summarizes the principal experts kernel families and their properties.

Experts require an input layout they declare support for. Padding-aware experts can consume standard or padded standard input. Some families expose a separate adapter for batched input, such as `TritonExperts` and `BatchedTritonExperts`.

Similar to the backend kernels, each experts kernel only supports certain quantization formats. Quantized modular experts normally receive inputs quantized by prepare, but implementations declaring `expects_unquantized_inputs=True` perform input quantization internally. The kernel passes this requirement to prepare as `defer_input_quant=True`; the prepare/finalize implementation must support that mode. For example, `FlashInferB12xExperts` requires unquantized BF16 inputs, whereas `DeepEPLLPrepareAndFinalize` rejects deferred input quantization. The finalized output uses the original activation type. See the [prepare/finalize contract](./fused_moe_modular_kernel.md#fusedmoeprepareandfinalizemodular) for details.

Each experts kernel supports one or more activation functions, e.g. silu or gelu, which are applied to the intermediate results.

The batched FP8 DeepGEMM path used with
`--all2all-backend deepep_low_latency` honors a model's `swiglu_limit`, such as
DeepSeek-V4-Flash-Base's limit. Before SiLU and activation quantization, the
gate is capped at the limit and the up projection is clipped to the positive
and negative limit. No additional flag is needed. Models without a limit
retain ordinary SiLU behavior.

HPC fused MoE does not implement this clamp. Models requiring a SwiGLU limit
exclude HPC during kernel selection; explicitly requesting HPC fails rather
than silently running an unclamped activation.

ROCm AITER fused MoE applies this clamp to FP8 experts (block, per-tensor and
per-channel weight scales) from AITER v0.1.30
([ROCm/aiter#7019](https://github.com/ROCm/aiter/pull/7019)). With an older
AITER, `VLLM_ROCM_USE_AITER=1` logs a warning and runs the FP8 experts of
models that set a limit on the Triton backend. An
explicit AITER MoE request (`--moe-backend aiter` or
`VLLM_ROCM_USE_AITER_MOE=1`) fails when the model is built.

For modular experts, input weighting depends on the prepare/finalize pairing and whether the experts honor the request. The input-weighting column below describes the monolithic variants where present. A dash indicates a modular-only row.

Most experts flavors include an equivalent modular interface which will be a subclass of `FusedMoEExpertsModular`.

To be used with a particular `FusedMoEPrepareAndFinalizeModular` subclass, MoE kernels must have compatible activation formats, quantization types, quantization formats, and input-quantization ownership. Platform and parallel-configuration support must also match.

The table summarizes adapter capabilities, not every combination of its columns. Weight/activation quantization pairs, routing methods, shapes, hardware, and optional features can impose additional restrictions; the adapter's `is_supported_config()` and execution contract are authoritative. Runtime fallback wrappers require a configuration supported by both underlying experts, not the union of their capabilities.

| Kernel | Input act. format | Quant. types | Quant. format | Activation function | Input Weighting (Monolithic) | Modular | Source |
| ------ | ----------------- | ------------ | ------------- | ------------------- | --------------------- | ------- | ------ |
| triton | standard,</br>padded standard | none,int8,fp8 | G,A,T | <sup>5</sup> | — | Y | [`TritonExperts`][vllm.model_executor.layers.fused_moe.experts.triton_moe.TritonExperts] |
| triton (batched) | batched | none,fp8 | G(128),A,T | silu, gelu, etc.<sup>9</sup> | — | Y | [`BatchedTritonExperts`][vllm.model_executor.layers.fused_moe.experts.fused_batched_moe.BatchedTritonExperts] |
| deep gemm | standard,</br>padded standard | fp8,</br>mxfp8 (SM100) | G(128),G(32) | silu, swiglustep,</br>swigluoai_uninterleave,</br>relu2_no_mul | — | Y | [`DeepGemmExperts`][vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe.DeepGemmExperts] |
| deep gemm (batched) | batched | fp8 | G(128) | silu | — | Y | [`BatchedDeepGemmExperts`][vllm.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe.BatchedDeepGemmExperts] |
| cutlass_fp4 | standard | nvfp4 | G(16),T | <sup>5</sup> | — | Y | [`CutlassExpertsFp4`][vllm.model_executor.layers.fused_moe.experts.cutlass_moe.CutlassExpertsFp4] |
| cutlass_fp8 | standard,</br>batched | fp8 | A,T | gated<sup>5</sup> | — | Y | [`CutlassExpertsFp8`][vllm.model_executor.layers.fused_moe.experts.cutlass_moe.CutlassExpertsFp8],</br>[`CutlassBatchedExpertsFp8`][vllm.model_executor.layers.fused_moe.experts.cutlass_moe.CutlassBatchedExpertsFp8] |
| flashinfer cutlass | standard | none,nvfp4,mxfp4,</br>mxfp8,fp8<sup>3</sup> | N/A,G(16),G(32),</br>G(128),T | silu, gelu_tanh,</br>relu2_no_mul, swigluoai,</br>swigluoai_uninterleave | — | Y | [`FlashInferExperts`][vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe.FlashInferExperts] |
| flashinfer cutedsl (batched) | batched | nvfp4,</br>mxfp8 | G(16),G(32) | silu | — | Y | [`FlashInferCuteDSLBatchedExperts`][vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_batched_moe.FlashInferCuteDSLBatchedExperts] |
| flashinfer cutedsl (SM90) | standard | none | N/A | silu, gelu_tanh,</br>swigluoai, swigluoai_uninterleave,</br>situ, relu2_no_mul | — | Y | [`FlashInferCuteDSLSm90Experts`][vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe.FlashInferCuteDSLSm90Experts] |
| gpt oss triton (modular) | standard | mxfp4 (weights),</br>none (activations) | G(32) weights | swigluoai | — | Y | [`OAITritonExperts`][vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe.OAITritonExperts] |
| gpt oss triton (monolithic) | standard | mxfp4 (weights),</br>none (activations) | G(32) weights | swigluoai | Y | N | [`OAITritonMxfp4ExpertsMonolithic`][vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe.OAITritonMxfp4ExpertsMonolithic] |
| marlin | standard,</br>batched | weight-only<sup>1</sup> | G, channel, T weights | silu, gelu, etc.<sup>5</sup> | — | Y | [`MarlinExperts`][vllm.model_executor.layers.fused_moe.experts.marlin_moe.MarlinExperts],</br>[`BatchedMarlinExperts`][vllm.model_executor.layers.fused_moe.experts.marlin_moe.BatchedMarlinExperts] |
| trtllm mxfp4 (modular) | standard,</br>padded standard | mxfp4 (weights),</br>none or mxfp8 (activations) | G(32) | silu, swigluoai,</br>relu2_no_mul, situ<sup>4</sup> | — | Y | [`TrtLlmMxfp4ExpertsModular`][vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe.TrtLlmMxfp4ExpertsModular],</br>[`TrtLlmMxfp4Mxfp8ExpertsModular`][vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe.TrtLlmMxfp4Mxfp8ExpertsModular] |
| trtllm mxfp4 (monolithic) | standard | mxfp4 (weights),</br>none or mxfp8 (activations) | G(32) | silu, swigluoai,</br>relu2_no_mul, situ<sup>4</sup> | N | N | [`TrtLlmMxfp4ExpertsMonolithic`][vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe.TrtLlmMxfp4ExpertsMonolithic] |
| trtllm nvfp4 (modular) | standard,</br>padded standard | nvfp4 | G(16),T,A | silu, gelu, gelu_tanh,</br>relu2_no_mul, swigluoai_uninterleave,</br>situ, swiglustep<sup>4</sup> | — | Y | [`TrtLlmNvFp4ExpertsModular`][vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe.TrtLlmNvFp4ExpertsModular] |
| trtllm nvfp4 (monolithic) | standard | nvfp4 | G(16),T,A | silu, gelu, gelu_tanh,</br>relu2_no_mul, swigluoai_uninterleave,</br>situ, swiglustep<sup>4</sup> | Y<sup>7</sup> | N | [`TrtLlmNvFp4ExpertsMonolithic`][vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe.TrtLlmNvFp4ExpertsMonolithic] |
| hpc | standard | fp8 | G(128),T | silu | — | Y | [`HPCExperts`][vllm.model_executor.layers.fused_moe.hpc_moe.HPCExperts] |
| rocm aiter moe | standard | none,mxfp4,</br>mxfp8,fp8 | N/A,G(32),</br>G(128),A,T | silu, gelu, situ,</br>swigluoai,</br>swigluoai_uninterleave | — | Y | [`rocm_aiter_fused_experts`][vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe.rocm_aiter_fused_experts],</br>[`AiterUnquantizedExperts`][vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe.AiterUnquantizedExperts],</br>[`AiterFp8BlockExperts`][vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe.AiterFp8BlockExperts],</br>[`AiterFp8TensorExperts`][vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe.AiterFp8TensorExperts],</br>[`AiterFp8ChannelExperts`][vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe.AiterFp8ChannelExperts],</br>[`AiterMxfp4Experts`][vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe.AiterMxfp4Experts],</br>[`AiterMxfp4Mxfp8Experts`][vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe.AiterMxfp4Mxfp8Experts] |
| rocm aiter triton mxfp8 (gfx942) | standard | mxfp8 | G(32) | silu,swigluoai,</br>swigluoai_uninterleave | Y | N | [`AiterTritonMxfp8ExpertsMonolithic`][vllm.model_executor.layers.fused_moe.experts.aiter_mxfp8_moe.AiterTritonMxfp8ExpertsMonolithic] |
| cpu_moe (unquantized) | standard | none | N/A | silu, gelu,</br>gelu_tanh,</br>swigluoai | — | Y | [`CPUUnquantizedExperts`][vllm.model_executor.layers.fused_moe.experts.cpu_moe.CPUUnquantizedExperts],</br>[`X86CPUUnquantizedExperts`][vllm.model_executor.layers.fused_moe.experts.cpu_moe.X86CPUUnquantizedExperts],</br>[`ArmCPUUnquantizedExperts`][vllm.model_executor.layers.fused_moe.experts.cpu_moe.ArmCPUUnquantizedExperts],</br>[`PowerCPUUnquantizedExperts`][vllm.model_executor.layers.fused_moe.experts.cpu_moe.PowerCPUUnquantizedExperts] |
| naive batched<sup>2</sup> | batched | int8,</br>fp8 | G,A,T | silu, gelu | — | Y | [`NaiveBatchedExperts`][vllm.model_executor.layers.fused_moe.experts.fused_batched_moe.NaiveBatchedExperts] |
| trtllm fp8 (modular) | standard,</br>padded standard | fp8,mxfp8 | G(128),G(32) | silu,</br>swigluoai_uninterleave,</br>relu2_no_mul | — | Y | [`TrtLlmFp8ExpertsModular`][vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe.TrtLlmFp8ExpertsModular] |
| trtllm fp8 (monolithic, block) | standard | fp8,mxfp8 | G(128),G(32) | silu,</br>swigluoai_uninterleave,</br>relu2_no_mul | N | N | [`TrtLlmFp8ExpertsMonolithic`][vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe.TrtLlmFp8ExpertsMonolithic] |
| trtllm fp8 (monolithic, per-tensor) | standard | fp8 | T | silu, relu2_no_mul | Y<sup>7</sup> | N | [`TrtLlmFp8ExpertsMonolithic`][vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe.TrtLlmFp8ExpertsMonolithic] |
| trtllm bf16 (modular) | standard,</br>padded standard | none | N/A | silu, relu2_no_mul,</br>swiglustep<sup>4</sup> | — | Y | [`TrtLlmBf16ExpertsModular`][vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe.TrtLlmBf16ExpertsModular] |
| trtllm bf16 (monolithic) | standard | none | N/A | silu, relu2_no_mul,</br>swiglustep<sup>4</sup> | N | N | [`TrtLlmBf16ExpertsMonolithic`][vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe.TrtLlmBf16ExpertsMonolithic] |
| trtllm mxint4 | standard | mxint4 (weights),</br>none (activations) | G(32) weights | silu, swigluoai (alias) | N | N | [`TrtLlmMxint4ExpertsMonolithic`][vllm.model_executor.layers.fused_moe.experts.trtllm_mxint4_moe.TrtLlmMxint4ExpertsMonolithic] |
| trtllm bf16 lora | standard | none | N/A | silu | — | Y | [`TrtLlmBf16LoRAExperts`][vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe.TrtLlmBf16LoRAExperts] |
| trtllm mxfp4 lora | standard | mxfp4 (weights),</br>none (activations) | G(32) weights | silu,swigluoai | — | Y | [`TrtLlmMxfp4LoRAExperts`][vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe.TrtLlmMxfp4LoRAExperts] |
| deep gemm fp4 | standard,</br>padded standard | mxfp4 (weights),</br>fp8 (activations) | G(32) weights,</br>G(128) activations | silu,</br>swiglustep,</br>situ | — | Y | [`DeepGemmFP4Experts`][vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe.DeepGemmFP4Experts] |
| cutlass mxfp4 | standard | mxfp4 | G(32) | <sup>5</sup> | — | Y | [`CutlassExpertsMxfp4`][vllm.model_executor.layers.fused_moe.experts.cutlass_moe.CutlassExpertsMxfp4] |
| cutlass w4a8fp8 | standard | int4 (weights),</br>fp8 (activations) | G weights,</br>A activations | gated<sup>5</sup> | — | Y | [`CutlassExpertsW4A8Fp8`][vllm.model_executor.layers.fused_moe.experts.cutlass_moe.CutlassExpertsW4A8Fp8] |
| flashinfer cutedsl | standard | nvfp4 | G(16),A,T | silu, swigluoai,</br>swigluoai_uninterleave,</br>relu2_no_mul, situ | — | Y | [`FlashInferCuteDSLExperts`][vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_moe.FlashInferCuteDSLExperts] |
| flashinfer b12x | standard | nvfp4<sup>6</sup> | G(16),T | silu, gelu_tanh,</br>relu2_no_mul | — | Y | [`FlashInferB12xExperts`][vllm.model_executor.layers.fused_moe.experts.flashinfer_b12x_moe.FlashInferB12xExperts] |
| b12x | standard | mxfp4 or nvfp4 (weights),</br>none, mxfp8, or nvfp4 (activations)<sup>6</sup> | G(16),G(32) | silu, situ,</br>swigluoai_uninterleave,</br>relu2_no_mul | — | Y | [`B12xExperts`][vllm.model_executor.layers.fused_moe.b12x.B12xExperts] |
| flashinfer moe-ep | standard | nvfp4,mxfp4,</br>block FP8 (weights) | G(16),G(32),G(128)</br>weights<sup>10</sup> | silu | — | Y | [`FlashInferMoeEpExperts`][vllm.model_executor.layers.fused_moe.experts.flashinfer_moe_ep.FlashInferMoeEpExperts] |
| humming | standard,</br>padded standard,</br>batched | mxfp4,nvfp4,</br>mxfp8,fp8,</br>int4,int8 | G,A,T | <sup>5</sup> | — | Y | [`HummingIndexedExperts`][vllm.model_executor.layers.fused_moe.experts.fused_humming_moe.HummingIndexedExperts],</br>[`HummingGroupedExperts`][vllm.model_executor.layers.fused_moe.experts.fused_humming_moe.HummingGroupedExperts],</br>[`BatchedHummingGroupedExperts`][vllm.model_executor.layers.fused_moe.experts.fused_humming_moe.BatchedHummingGroupedExperts] |
| triton wna16 | standard,</br>padded standard | int4,int8 (weights),</br>none (activations) | G weights | <sup>5</sup> except situ | — | Y | [`TritonWNA16Experts`][vllm.model_executor.layers.fused_moe.experts.triton_moe.TritonWNA16Experts] |
| rdna3 w4a16 | standard | int4 (weights),</br>none (activations) | G weights | <sup>5</sup> | — | Y | [`Rdna3WNA16Experts`][vllm.model_executor.layers.fused_moe.experts.rdna3_moe.Rdna3WNA16Experts] |
| rdna3 w4a8 | standard,</br>padded standard | int4 (weights),</br>int8 (activations) | G weights,</br>G(32) activations | <sup>5</sup> except situ | — | Y | [`Rdna3Int4Int8Experts`][vllm.model_executor.layers.fused_moe.experts.rdna3_int4_int8_moe.Rdna3Int4Int8Experts] |
| triton-or-deepgemm | standard,</br>padded standard | fp8 | G(128) | silu, swiglustep,</br>swigluoai_uninterleave,</br>relu2_no_mul | — | Y | [`TritonOrDeepGemmExperts`][vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe.TritonOrDeepGemmExperts] |
| triton-or-cutlass | standard | fp8 | A,T | gated<sup>5</sup> | — | Y | [`TritonOrCutlassExperts`][vllm.model_executor.layers.fused_moe.experts.triton_cutlass_moe.TritonOrCutlassExperts] |
| aiter mxfp8 | standard,</br>padded standard | mxfp8 | G(32) | silu,</br>swigluoai_uninterleave<sup>8</sup> | — | Y | [`AiterMxfp8Experts`][vllm.model_executor.layers.fused_moe.experts.aiter_mxfp8_moe.AiterMxfp8Experts] |
| triton mxfp8 | standard,</br>padded standard | mxfp8 | G(32) | silu, gelu,</br>swigluoai | — | Y | [`Mxfp8NativeTritonExperts`][vllm.model_executor.layers.fused_moe.experts.mxfp8_native_moe.Mxfp8NativeTritonExperts],</br>[`Mxfp8EmulationTritonExperts`][vllm.model_executor.layers.fused_moe.experts.mxfp8_emulation_moe.Mxfp8EmulationTritonExperts] |
| aiter mxfp4 w4a8 | standard | mxfp4,fp8 | G(32),T | swigluoai | Y | N | [`AiterW4A8ExpertsMonolithic`][vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a8_moe.AiterW4A8ExpertsMonolithic] |
| aiter mxfp4 w4a4 (modular) | standard | mxfp4 | G(32) | silu, swigluoai,</br>swigluoai_uninterleave | — | Y | [`AiterW4A4Experts`][vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe.AiterW4A4Experts] |
| aiter mxfp4 w4a4 (monolithic) | standard | mxfp4 | G(32) | silu, swigluoai,</br>swigluoai_uninterleave | Y | N | [`AiterW4A4ExpertsMonolithic`][vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe.AiterW4A4ExpertsMonolithic] |
| aiter mxfp4 w4a16 | standard | mxfp4 (weights),</br>none (activations) | G(32) weights | silu, swigluoai,</br>swigluoai_uninterleave | Y | N | [`AiterW4A16ExpertsMonolithic`][vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe.AiterW4A16ExpertsMonolithic] |
| xpu | standard | none,fp8,mxfp8,</br>mxfp4,int4 | N/A,G(32),G(128),T | silu, gelu, gelu_tanh,</br>swigluoai, relu2_no_mul | — | Y | [`XPUExperts`][vllm.model_executor.layers.fused_moe.experts.xpu_moe.XPUExperts],</br>[`XPUExpertsFp8`][vllm.model_executor.layers.fused_moe.experts.xpu_moe.XPUExpertsFp8],</br>[`XPUExpertsBlockFp8`][vllm.model_executor.layers.fused_moe.experts.xpu_moe.XPUExpertsBlockFp8],</br>[`XPUExpertsMxFp8`][vllm.model_executor.layers.fused_moe.experts.xpu_moe.XPUExpertsMxFp8],</br>[`XPUExpertsMxFp4`][vllm.model_executor.layers.fused_moe.experts.xpu_moe.XPUExpertsMxFp4],</br>[`XPUExpertsWNA16`][vllm.model_executor.layers.fused_moe.experts.xpu_moe.XPUExpertsWNA16] |
| moonep | standard | none | N/A | silu | — | Y | [`MoonEPExperts`][vllm.model_executor.layers.fused_moe.experts.moonep_experts.MoonEPExperts] |

!!! info "Table key"
    1. Marlin uses unquantized activations. Supported weight formats include INT4, INT8, FP8, MXFP4, MXFP8, and NVFP4. Packing and platform requirements vary by weight format.
    2. This is a naive implementation of experts that supports batched format. Mainly used for testing.
    3. FlashInfer CUTLASS supports unquantized and per-tensor FP8 on supported CUDA architectures. SM90 also supports block FP8 and MXFP4 with unquantized activations. Supported SM100/SM120 families add NVFP4 and MXFP4 with MXFP8 activations. See the experts' device and quantization checks for the exact pairing.
    4. TRTLLM requires FlashInfer support for SiTU with MXFP4/NVFP4 and for `swiglustep` with NVFP4/BF16.
    5. Activation functions accepted by `apply_moe_activation_supported()` in [`activation.py`](../../vllm/model_executor/layers/fused_moe/activation.py), including gated and no-mul SiLU/GELU variants, SiTU, ReLU-squared, and SwiGLU variants. Entries marked "gated" exclude the no-mul variants.
    6. `flashinfer_b12x` accepts NVFP4 weights with NVFP4 quantization or no activation-quantization key. `b12x` accepts MXFP4 weights with MXFP8 or unquantized activations, and NVFP4 weights with MXFP8, NVFP4, or unquantized activations. Both require local experts and consume unquantized input.
    7. For monolithic TRTLLM per-tensor FP8 and NVFP4, input weighting is tied to `RoutingMethodType.Llama4`. The monolithic block-FP8 path rejects input weighting.
    8. AITER MXFP8 requires `swiglu_alpha=1.702` and `swiglu_beta=1.0` for `swigluoai_uninterleave`.
    9. Batched Triton uses `apply_moe_activation_masked_supported()` on CUDA/ROCm. XPU uses unquantized inputs and excludes SiTU, `swigluoai_uninterleave`, and `swiglustep` from that activation set.
    10. FlashInfer MoE-EP requires expert parallelism and NVSHMEM. It takes unquantized activations through `passthrough` and handles dispatch, compute, and combine inside the kernel. Weight support and any load-time conversion depend on the GPU and the selected MoE-EP backend. See [`KernelConfig.moe_backend`](../../vllm/config/kernel.py) for the `flashinfer_moe_ep_*` variants.

The table covers the fused MoE experts interface. Native, model-specific paths such as `deep_gemm_mega_moe` and `aiter_mega_moe` have separate deployment constraints. See [`KernelConfig.moe_backend`](../../vllm/config/kernel.py) for their supported configurations.

## Modular Kernel "families"

The following table gives examples of modular experts and dispatch adapters that the production setup can pair. Each pairing still depends on the model, quantization, hardware, and parallel configuration.

| backend | `FusedMoEPrepareAndFinalizeModular` subclasses | `FusedMoEExpertsModular` subclasses |
| ------- | ---------------------------------------------- | ----------------------------------- |
| deepep_high_throughput | `DeepEPHTPrepareAndFinalize` | `DeepGemmExperts`,</br>`TritonExperts`,</br>`TritonOrDeepGemmExperts`,</br>`MarlinExperts`,</br>`HummingIndexedExperts`,</br>`HummingGroupedExperts` |
| deepep_low_latency | `DeepEPLLPrepareAndFinalize` | `BatchedDeepGemmExperts`,</br>`BatchedTritonExperts`,</br>`CutlassBatchedExpertsFp8`,</br>`BatchedMarlinExperts`,</br>`BatchedHummingGroupedExperts`,</br>`FlashInferCuteDSLBatchedExperts` |
| deepep_v2 | `DeepEPV2PrepareAndFinalize` | `DeepGemmExperts`,</br>`TritonExperts`,</br>`TritonOrDeepGemmExperts`,</br>`TrtLlmFp8ExpertsModular`,</br>`TrtLlmNvFp4ExpertsModular`,</br>`TrtLlmMxfp4ExpertsModular` |
| nixl_ep | `NixlEPPrepareAndFinalize` | `BatchedDeepGemmExperts`,</br>`BatchedTritonExperts`,</br>`FlashInferCuteDSLBatchedExperts` |
| mooncake_ep | `MooncakeEPPrepareAndFinalize` | `BatchedTritonExperts` (BF16),</br>`BatchedDeepGemmExperts` (block FP8) |
| mori (EPv2) | `MoriEPv2PrepareAndFinalize` | `AiterUnquantizedExperts`,</br>`AiterFp8BlockExperts`,</br>`AiterMxfp4Experts` |
| mori (EPv1 fallback),</br>mori_high_throughput,</br>mori_low_latency | `MoriPrepareAndFinalize` | `AiterUnquantizedExperts`,</br>`AiterFp8BlockExperts`,</br>`AiterFp8TensorExperts`,</br>`AiterFp8ChannelExperts`,</br>`AiterMxfp4Experts`,</br>`AiterMxfp4Mxfp8Experts`,</br>`AiterW4A4Experts` |
| moonep | `MoonEPPrepareAndFinalize` | `MoonEPExperts` |
| alltoall_batched (XPU modular) | `AllToAllBatchedPrepareAndFinalize` | `BatchedTritonExperts` |
| allgather_reducescatter | `MoEPrepareAndFinalizeNaiveDPEPModular` | `TritonExperts`,</br>`DeepGemmExperts`,</br>`CutlassExpertsFp8`,</br>`FlashInferCuteDSLSm90Experts` |
| flashinfer_nvlink_two_sided | `FlashInferNVLinkTwoSidedPrepareAndFinalize` | `FlashInferExperts`,</br>`TrtLlmFp8ExpertsModular` |
| flashinfer_nvlink_one_sided | `FlashInferNVLinkOneSidedPrepareAndFinalize` | `FlashInferExperts`,</br>`FlashInferCuteDSLExperts`,</br>`TrtLlmFp8ExpertsModular`,</br>`MarlinExperts` (weight-only) |
| passthrough | `PassThroughPrepareAndFinalize` | `FlashInferMoeEpExperts` |
| (no dispatch) | `MoEPrepareAndFinalizeNoDPEPModular` | (compatible standard or padding-aware experts) |

Standard CUTLASS FP8 experts reject DeepEP HT and both FlashInfer NVLink adapters. Both B12x backends require local experts and reject EP.
