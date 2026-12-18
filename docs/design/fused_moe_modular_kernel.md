# Fused MoE Modular Kernel

## Introduction

The MoE kernel framework is implemented in [`modular_kernel.py`](../../vllm/model_executor/layers/fused_moe/modular_kernel.py). The top-level class is `FusedMoEKernel`, which wraps either a `FusedMoEKernelModularImpl` (for modular kernels) or a `FusedMoEKernelMonolithicImpl` (for monolithic kernels that handle routing internally).

The prepare/finalize adapter determines the activation format that the experts receive.

* `Standard` uses token-major activations of shape `(M, K)`, with top-k IDs and weights of shape `(M, num_topk)`. `DeepEPHTPrepareAndFinalize` is an example.
* `PaddedStandard` uses the same token-major layout with a row count that bounds the number of received tokens. Every top-k ID slot in an inactive row is `-1`, and the row may contain uninitialized activation data. Experts must ignore inactive rows completely. `DeepEPV2PrepareAndFinalize` is an example.
* `BatchedExperts` groups activations by expert in a tensor of shape `(num_experts, max_tokens, K)`. The accompanying `expert_num_tokens[i]` gives the number of valid rows for expert `i`. `DeepEPLLPrepareAndFinalize` is an example.

The diagrams illustrate the `Standard` and `BatchedExperts` paths.

![Fused MoE Non-Batched](../assets/design/fused_moe_modular_kernel/fused_moe_non_batched.png)

![Fused MoE Batched](../assets/design/fused_moe_modular_kernel/fused_moe_batched.png)

!!! note
    The token-major path shown in the first diagram permutes and unpermutes tokens around the expert computation. The batched path receives activations already grouped by expert.

## Motivation

As can be seen from the diagrams, there are a lot of operations and there can be a variety of implementations for each operation. The set of ways the operations can be put together to make a valid fused MoE implementation quickly becomes intractable. The Modular Kernel framework addresses this issue,  by grouping the operations into logical components. This broad categorization makes the combinations manageable and prevents code-duplication. This also decouples the All2All Dispatch & Combine implementations from the fused MoE implementations and allows for their independent development and testing. Furthermore, the Modular Kernel framework introduces Abstract classes for the different components thus providing a well-defined skeleton for future implementations.

The examples below focus on the token-major path.

## Class Hierarchy

The kernel framework uses two parallel hierarchies — one for prepare/finalize (dispatch/combine) and one for experts (the actual computation):

```text
FusedMoEPrepareAndFinalize (ABC)
  ├── FusedMoEPrepareAndFinalizeModular  (topk_ids/weights interface)
  └── FusedMoEPrepareAndFinalizeMonolithic  (router_logits interface)

FusedMoEExperts (ABC)
  ├── FusedMoEExpertsModular  (receives pre-routed tokens)
  └── FusedMoEExpertsMonolithic  (handles routing internally)

FusedMoEKernel  (top-level wrapper)
  └── impl: FusedMoEKernelModularImpl | FusedMoEKernelMonolithicImpl
```

`FusedMoEExperts` is the common base for both modular and monolithic experts. It provides the oracle/support-checking system via `is_supported_config()` — a static method that checks quantization type, activation format, platform capabilities, and other constraints to determine whether a particular experts class can handle a given deployment configuration.

## ModularKernel Components

`FusedMoEKernelModularImpl` splits the fused MoE operation into 3 parts:

1. TopKWeightAndReduce
2. FusedMoEPrepareAndFinalizeModular
3. FusedMoEExpertsModular

### TopKWeightAndReduce

Output-side top-k weighting and reduction can be fused into the experts or delegated to prepare/finalize. The `TopKWeightAndReduce` interface lets the experts describe what finalization still needs to do. The adapter combines the outputs for its own dispatch.

For models that set `apply_router_weight_on_input=True`, the experts' `router_weight_application()` selects the pre-activation weighting stage. With `RouterWeightApplication.PREPARE` (the default), prepare applies the weights to the inputs. With `RouterWeightApplication.GEMM1`, prepare leaves the inputs unweighted and the experts apply the weights in the first GEMM. For example, [static INT8 `TritonExperts`](../../vllm/model_executor/layers/fused_moe/experts/triton_moe.py) applies them after GEMM1 bias and before activation. In both cases, GEMM2 and finalization skip weighting and perform any remaining reduction.

Please find the implementations of TopKWeightAndReduce [here](../../vllm/model_executor/layers/fused_moe/topk_weight_and_reduce.py).

`FusedMoEKernelModularImpl` passes the experts' `TopKWeightAndReduce` choice to the adapter's `finalize()` or `finalize_async()` method.

* `FusedMoEExpertsModular::finalize_weight_and_reduce_impl` returns `TopKWeightAndReduceNoOP` when the expert output is ready to combine without further weighting or top-k reduction.
* `FusedMoEExpertsModular::finalize_weight_and_reduce_impl` method returns `TopKWeightAndReduceContiguous` / `TopKWeightAndReduceNaiveBatched` / `TopKWeightAndReduceDelegate` if the `FusedMoEExpertsModular` implementation needs the `FusedMoEPrepareAndFinalizeModular::finalize()` to do the weight application and reduction.

### FusedMoEPrepareAndFinalizeModular

The `FusedMoEPrepareAndFinalizeModular` abstract class (inheriting from `FusedMoEPrepareAndFinalize`) exposes `prepare`, `prepare_async`, `finalize`, and `finalize_async` functions.
The `prepare` function handles input activation quantization and All2All Dispatch. Input quantization may instead belong to the experts: when `FusedMoEExperts.expects_unquantized_inputs` is True, the kernel passes `defer_input_quant=True` to `prepare` or `prepare_async`. The prepare/finalize implementation must support leaving those inputs unquantized; implementations such as `DeepEPLLPrepareAndFinalize` reject this mode. Matching activation layouts and quantization schemes alone is therefore not sufficient to establish compatibility.

The `finalize` function invokes All2All Combine and may also perform top-k weight application and reduction. The prepare/finalize object's `output_is_reduced()` method tells `MoERunner` whether combine already performed the reduction that the runner would otherwise do with its TP all-reduce. The flag affects the all-reduce of both routed and shared expert outputs. The runner handles [PCP collectives](./fused_moe_design.md#runner-owned-communication) separately. See [TopKWeightAndReduce](#topkweightandreduce) for per-token reduction.

#### Asynchronous prepare and finalize

If `supports_async()` returns True, the class implements `prepare_async` and `finalize_async`. Both initiate work without waiting for the final result and return either a `receiver` callback or a `(hook, receiver)` pair.

* The optional `hook` handles communication completion separately from result processing. Outside DBO (Dual Batch Overlap), the kernel invokes it before the receiver; with DBO, the kernel registers it with the microbatch scheduler and yields before invoking the receiver.
* The `prepare_async` receiver completes preparation and returns the same tuple as `prepare`: activations, scales, expert-token metadata, and optional dispatched top-k IDs and weights.
* The `finalize_async` receiver completes finalization into the caller-provided `output` buffer. As with synchronous `finalize`, the result is written in place rather than returned as a tensor. The output is ready for use only after the hook/receiver sequence has completed.

This split allows communication to overlap other work, including shared expert computation during combine. `DeepEPLLPrepareAndFinalize` is an example that returns a hook/receiver pair.

![FusedMoEPrepareAndFinalizeModular Blocks](../assets/design/fused_moe_modular_kernel/prepare_and_finalize_blocks.png)

### FusedMoEExpertsModular

The `FusedMoEExpertsModular` class is where the crux of the MoE operations happen. The `FusedMoEExpertsModular` abstract class exposes a few important functions,

* apply()
* workspace_shapes()
* workspace_dtype()
* finalize_weight_and_reduce_impl()

#### apply()

The `apply` method is where the implementations perform

* Permute
* Matmul with weight W1
* Act + Mul
* Quantization
* Matmul with weight W2
* Unpermute
* Maybe TopK Weight Application + Reduction

#### workspace_shapes()

The core fused MoE implementation performs a series of operations. It would be inefficient to create output memory for each of these operations separately. To that effect, implementations are required to declare 2 workspace shapes and the fused MoE output shape as outputs of the `workspace_shapes()` method, and the workspace dtype via the separate `workspace_dtype()` method. This information is used to allocate the workspace tensors and the output tensor in `FusedMoEKernelModularImpl` and passed on to the `FusedMoEExpertsModular::apply()` method. The workspaces could then be used as intermediate buffers in the fused MoE implementation.

#### finalize_weight_and_reduce_impl()

It is sometimes efficient to perform TopK weight application and Reduction inside the `FusedMoEExpertsModular::apply()`. Find an example [here](https://github.com/vllm-project/vllm/pull/20228). We have a `TopKWeightAndReduce` abstract class to facilitate such implementations. Please refer to the TopKWeightAndReduce section.
`FusedMoEExpertsModular::finalize_weight_and_reduce_impl()` returns the `TopKWeightAndReduce` object that the implementation wants the `FusedMoEPrepareAndFinalizeModular::finalize()` to use.

![FusedMoEExpertsModular Blocks](../assets/design/fused_moe_modular_kernel/fused_experts_blocks.svg)

### FusedMoEKernel

`FusedMoEKernel` is the top-level wrapper that composes a `FusedMoEPrepareAndFinalize` and a `FusedMoEExperts`. Based on whether both components are modular or monolithic, it creates either a `FusedMoEKernelModularImpl` or `FusedMoEKernelMonolithicImpl`.

`FusedMoEKernelModularImpl` pseudocode with routine arguments omitted.

```py
class FusedMoEKernel:
    def __init__(self,
                 prepare_finalize: FusedMoEPrepareAndFinalize,
                 fused_experts: FusedMoEExperts):
        # Creates FusedMoEKernelModularImpl or FusedMoEKernelMonolithicImpl
        # based on the types of prepare_finalize and fused_experts.
        if both_modular:
            self.impl = FusedMoEKernelModularImpl(prepare_finalize, fused_experts)
        elif both_monolithic:
            self.impl = FusedMoEKernelMonolithicImpl(prepare_finalize, fused_experts)
        else:
            raise ValueError("Prepare/finalize and experts must use the same interface")

class FusedMoEKernelModularImpl:
    def __init__(self,
                 prepare_finalize: FusedMoEPrepareAndFinalizeModular,
                 fused_experts: FusedMoEExpertsModular):

        self.prepare_finalize = prepare_finalize
        self.fused_experts = fused_experts
        self.router_weight_application = fused_experts.router_weight_application()

    def apply(self, hidden_states, topk_weights, topk_ids,
              apply_router_weight_on_input, ...):
        # Allocate final output in the original token layout.
        output = hidden_states.new_empty(
            (
                *hidden_states.shape[:-1],
                self.fused_experts.output_hidden_dim(hidden_states.size(-1)),
            )
        )

        # Quantize when needed and dispatch. Keep the routing returned by prepare.
        weight_in_prepare = (
            apply_router_weight_on_input
            and self.router_weight_application == RouterWeightApplication.PREPARE
        )
        a1q, a1q_scale, expert_tokens_meta, topk_ids, topk_weights = self._prepare(
            hidden_states, topk_weights, topk_ids,
            apply_router_weight_on_input=weight_in_prepare,
            ...,
        )

        # Allocate workspaces and run the experts on the prepared inputs.
        fused_out = self._fused_experts(
            a1q=a1q,
            a1q_scale=a1q_scale,
            expert_tokens_meta=expert_tokens_meta,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            apply_router_weight_on_input=apply_router_weight_on_input,
            ...,
        )

        # Hand off deferred output when the adapter allows it.
        if isinstance(fused_out, UnfinalizedMoEOutput):
            if not self.prepare_finalize.supports_deferred_moe_finalize():
                raise RuntimeError("Adapter cannot pass through deferred MoE output")
            return fused_out

        # Finish any remaining top-k aggregation and combine into output.
        return self._finalize(
            output, fused_out, hidden_states, topk_weights, topk_ids,
            apply_router_weight_on_input, ...,
        )
```

## How-To

For end-to-end workflows covering production selection, weight loading, and validation, see [Contributing Fused MoE Implementations](../contributing/fused_moe.md). The sections below describe the individual kernel interfaces.

### How To Add a FusedMoEPrepareAndFinalizeModular Type

Typically a FusedMoEPrepareAndFinalizeModular type is backed by an All2All Dispatch & Combine implementation / kernel. For example,

* DeepEPHTPrepareAndFinalize type is backed by DeepEP High-Throughput All2All kernels, and
* DeepEPLLPrepareAndFinalize type is backed by DeepEP Low-Latency All2All kernels.

#### Step 1: Add an All2All manager

The purpose of the All2All Manager is to set up the All2All kernel implementations. The `FusedMoEPrepareAndFinalizeModular` implementations typically fetch a kernel-implementation "handle" from the All2All Manager to invoke the Dispatch and Combine functions. Please look at the All2All Manager implementations [here](../../vllm/distributed/device_communicators/all2all.py).

#### Step 2: Add a FusedMoEPrepareAndFinalizeModular Type

This section describes the significance of the various functions exposed by the `FusedMoEPrepareAndFinalizeModular` abstract class.

`FusedMoEPrepareAndFinalizeModular::prepare()`: Implements input quantization and All2All Dispatch, typically by invoking the relevant All2All Manager. Honor `defer_input_quant=True` when the experts require unquantized inputs, or reject that pairing explicitly if unsupported.

`FusedMoEPrepareAndFinalize::supports_async()`: Indicates whether or not this subclass implements `prepare_async` and `finalize_async`. Defaults to False.

`FusedMoEPrepareAndFinalizeModular::prepare_async()`: Initiates preparation and returns a receiver or `(hook, receiver)` pair, following the [asynchronous contract](#asynchronous-prepare-and-finalize). The receiver returns the same result tuple as `prepare`.

`FusedMoEPrepareAndFinalizeModular::finalize_async()`: Initiates finalization and returns a receiver or `(hook, receiver)` pair, allowing combine to overlap other work. Completion writes into the supplied `output` buffer; it does not return an output tensor.

`FusedMoEPrepareAndFinalizeModular::finalize()`: Maybe perform TopK Weight Application and Reduction and All2All Combine. Typically the Combine function from the relevant All2AllManager is invoked.

Implement `FusedMoEPrepareAndFinalize.output_is_reduced()` to report whether the routed output already includes the reduction that the runner would otherwise perform with its TP all-reduce. An incorrect value can cause a missing or duplicate all-reduce.

Implement `FusedMoEPrepareAndFinalize.activation_format` with `@property`. Return `BatchedExperts` for per-expert batches and `PaddedStandard` when the adapter requires experts to ignore inactive token-major rows as described in the [introduction](#introduction). Return `Standard` for the ordinary token-major contract. For example, MoRI EPv2 declares `Standard` and manages receive padding through valid-row metadata and conditional clearing.

Implement `FusedMoEPrepareAndFinalize.topk_indices_dtype()` to declare the required top-k ID dtype. In the modular path, `MoERunner` passes the quantization method's `topk_indices_dtype` to `FusedMoERouter.select_experts()`. Return `None` when the adapter accepts the router's default dtype.

`FusedMoEPrepareAndFinalizeModular::max_num_tokens_per_rank()` gives the configured per-rank dispatch limit. The kernel builder requires a concrete value for `BatchedExperts` and forwards it as `max_num_tokens` to the experts constructor.

`FusedMoEPrepareAndFinalizeModular::num_dispatchers()` gives the dispatch count used for capacity planning. For a batched adapter, `num_dispatchers() * max_num_tokens_per_rank()` is a common bound on the number of rows per expert. The runtime tensor has shape `(num_local_experts, capacity, K)`. An adapter can return a smaller capacity, as `BatchedPrepareAndFinalize` does for small batches. Use `expert_num_tokens` to determine how many rows are valid for each expert.

We suggest picking an already existing `FusedMoEPrepareAndFinalizeModular` implementation that matches your All2All implementation closely and using it as a reference.

### How To Add a FusedMoEExpertsModular Type

FusedMoEExpertsModular performs the core of the fused MoE operations. The various functions exposed by the abstract class and their significance is as follows,

`FusedMoEExperts.activation_format()` is a static method returning the activation format consumed by `apply()`. Experts declaring `PaddedStandard` can consume either token-major format. An adapter that produces `PaddedStandard` requires experts that explicitly declare support for it.

`FusedMoEExperts::is_supported_config()`: A static method used by the oracle system to determine whether a particular experts class can handle a given deployment configuration. Checks quantization type, activation format, platform capabilities, and other constraints.

`FusedMoEExpertsModular::workspace_shapes()` /
`FusedMoEExpertsModular::finalize_weight_and_reduce_impl` /
`FusedMoEExpertsModular::apply`: Refer to `FusedMoEExpertsModular` section above.

### FusedMoEKernel Initialization — The Oracle System

Shared kernel selection uses **oracles** under [`fused_moe/oracle/`](../../vllm/model_executor/layers/fused_moe/oracle/), organized by quantization family. Some integrations assemble kernels through quantization-specific helpers. See the [architecture design](./fused_moe_design.md#9-moe-kernel-oracle-oracle) for the assembly paths.

`MoEKernelOracle` (in `oracle/base.py`) defines the target shared interface. Migration is incremental, so class-based implementations and module-level compatibility functions currently coexist. The interface covers four operations.

* `select_backend()` selects a supported backend and experts class. Automatic selection uses a priority order and candidate mappings.
* `convert_to_kernel_format()` prepares loaded weights and scales for the selected experts.
* `make_quant_config()` builds the runtime quantization configuration where applicable.
* `make_kernel()` constructs the `FusedMoEKernel` from the selected experts and prepare/finalize adapter.

Each `FusedMoEExperts` subclass declares its capabilities via the static `is_supported_config()` method. The oracle iterates through backends in priority order, finds a compatible experts class, pairs it with the appropriate `FusedMoEPrepareAndFinalize`, and constructs the `FusedMoEKernel`.

The resulting `FusedMoEKernel` is stored on the quantization method's `moe_kernel` attribute. Concrete quantization methods implement `apply()` and/or `apply_monolithic()` for their supported execution modes, forwarding the layer's weights and execution settings to the kernel. The base implementations in `FusedMoEMethodBase` raise `NotImplementedError`; setting `moe_kernel` makes `supports_internal_mk` True but does not provide automatic forwarding. See the [contribution guide](../contributing/fused_moe.md#4-implement-execution-entry-points) for details.

### How To Unit Test

The modular `FusedMoEKernel` combinations are tested by [test_modular_kernel_combinations.py](../../tests/kernels/moe/test_modular_kernel_combinations.py).

The test filters registered `FusedMoEPrepareAndFinalizeModular` and `FusedMoEExpertsModular` combinations using the layout and quantization metadata in [mk_objects.py](../../tests/kernels/moe/modular_kernel_tools/mk_objects.py). When adding an implementation, use `register_prepare_and_finalize()` or `register_experts()` and verify that the expected cases run. An experts class registered as `Standard` will be excluded from `PaddedStandard` combinations even if its production class accepts that layout. See the [contribution guide](../contributing/fused_moe.md#4-validate-selection-and-computation-separately) for additional coverage.

### How To Check `FusedMoEPrepareAndFinalizeModular` & `FusedMoEExpertsModular` Compatibility

Run [test_modular_kernel_combinations.py](../../tests/kernels/moe/test_modular_kernel_combinations.py) as a standalone script to exercise a specific registered pair. The script checks the harness's compatibility rules for the selected configuration before running the pair. The DeepEP LL example below requires the same two-GPU setup and dependencies as the profiling example.

```bash
.venv/bin/python -m tests.kernels.moe.test_modular_kernel_combinations \
    --pf-type DeepEPLLPrepareAndFinalize \
    --experts-type BatchedTritonExperts \
    --world-size 2 \
    --topk 4
```

### How To Profile

Use [profile_modular_kernel.py](../../tests/kernels/moe/modular_kernel_tools/profile_modular_kernel.py) to trace an `apply()` call for a registered pair that can run with the profiler's synthetic tensors. The correctness harness can convert test weights for some backends, such as TRT-LLM block FP8. The profiler uses the generated weights directly. Use a backend-specific benchmark when the pair needs packed weights or other preparation the profiler lacks.

Run the following example from the repository root after installing vLLM and the test dependencies. It requires two CUDA GPUs and a communication setup supported by DeepEP low-latency, with the [DeepEP dependencies installed](../serving/expert_parallel_deployment.md#prerequisites). The test registry currently excludes this backend on devices with compute capability 10.0 or higher.

The `--torch-trace-dir-path` argument is required, and its directory must already exist:

```bash
moe_trace_dir=$(mktemp -d)
.venv/bin/python -m tests.kernels.moe.modular_kernel_tools.profile_modular_kernel \
    --pf-type DeepEPLLPrepareAndFinalize \
    --experts-type BatchedTritonExperts \
    --world-size 2 \
    --topk 4 \
    --torch-trace-dir-path "$moe_trace_dir"
```

This writes one trace per rank to `$moe_trace_dir`. Filenames include the token count and rank. Use one top-k value per directory to keep traces for different values from overwriting each other.

## FusedMoEPrepareAndFinalizeModular Implementations

See [Fused MoE Kernel features](./moe_kernel_features.md#fused-moe-modular-all2all-backends) for an overview of the modular prepare and finalize subclasses.

## FusedMoEExpertsModular

See [Fused MoE Kernel features](./moe_kernel_features.md#fused-experts-kernels) for an overview of the modular experts.
