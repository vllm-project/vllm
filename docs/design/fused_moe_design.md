# Fused MoE Layer Architecture Design Document

## Overview

The vLLM Mixture of Experts (MoE) subsystem lives under `vllm/model_executor/layers/fused_moe/`. The entry point is the `FusedMoEFactory()` factory function in `layer.py`, which assembles a pipeline of cooperating objects and returns a `MoERunner` — the `nn.Module` that models call directly in their forward pass.

## Directory Structure

```text
fused_moe/
  ├── layer.py                  — FusedMoEFactory() entry point
  ├── config.py                 — FusedMoEConfig, FusedMoEParallelConfig, FusedMoEQuantConfig, RoutingMethodType
  ├── routed_experts.py         — RoutedExperts (weight parameters, loading, execution)
  ├── modular_kernel.py         — FusedMoEKernel, FusedMoEExperts, FusedMoEPrepareAndFinalize base classes
  ├── fused_moe_method_base.py  — FusedMoEMethodBase (quant method strategy)
  ├── expert_map_manager.py     — ExpertMapManager (EP expert placement/mapping)
  ├── topk_weight_and_reduce.py — TopKWeightAndReduce implementations
  ├── activation.py             — MoEActivation definitions
  ├── fused_moe.py              — Legacy fused_experts function (Triton kernel entry)
  ├── runner/                   — MoERunner orchestrator and SharedExperts wrapper
  ├── router/                   — FusedMoERouter ABC and concrete router implementations
  ├── experts/                  — FusedMoEExperts subclasses (Triton, CUTLASS, DeepGemm, FlashInfer, TRTLLM, etc.)
  ├── prepare_finalize/         — FusedMoEPrepareAndFinalize subclasses (DeepEP, FlashInfer, Mori, NIXL, etc.)
  ├── oracle/                   — MoE kernel selection and assembly by quantization family
  └── configs/                  — Auto-tuned Triton kernel configs (JSON, keyed by E/N/device/dtype)
```

## Object Relationship Diagram

```text
Model (e.g. Mixtral, DeepSeek)
  │
  │  calls FusedMoEFactory(...) factory   ───────────────────────────┐
  │                                                                  │
  ▼                                                                  │
MoERunner (nn.Module, is the return value)                           │
  ├── router: FusedMoERouter          ◄── created by factory         │
  ├── routed_experts: RoutedExperts   ◄── created by factory         │
  ├── _shared_experts: SharedExperts? ◄── wraps model-provided layer │
  ├── gate: nn.Module?                                               │
  ├── shared_expert_gate: nn.Module?                                 │
  ├── routed_input_transform: nn.Module?                             │
  ├── routed_output_transform: nn.Module?                            │
  ├── routed_scaling_factor: float?                                  │
  ├── enable_dbo: bool                                               │
  ├── layer_name: str                                                │
  └── moe_config: FusedMoEConfig     ◄── created by factory          │
                                                                     │
RoutedExperts (nn.Module)                                            │
  ├── quant_method: FusedMoEMethodBase  (registers params here)      │
  ├── expert_map_manager: ExpertMapManager                           │
  ├── moe_config: FusedMoEConfig                                     │
  └── [w13_weight, w2_weight, scales, ...] (registered parameters)   │
                                                                     │
FusedMoERouter (PluggableLayer, ABC)                                 │
  ├── eplb_state: EplbLayerState?                                    │
  └── Concrete: FusedTopKRouter, ZeroExpertRouter,                   │
      GroupedTopKRouter, FusedTopKBiasRouter,                        │
      AiterSharedRoutedFusedMoERouter, RoutingSimulatorRouter, etc.  │
                                                                     │
ExpertMapManager                                                     │
  ├── expert_map: Tensor?  (global→local mapping)                    │
  ├── routing_tables: tuple[Tensor, Tensor, Tensor]?                 │
  └── placement_strategy: "linear" | "round_robin"                   │
                                                                     │
FusedMoEConfig (dataclass)                                           │
  ├── num_experts, experts_per_token, hidden_dim, ...                │
  └── moe_parallel_config: FusedMoEParallelConfig                    │
         ├── tp_size/rank, dp_size/rank, ep_size/rank, ...           │
         └── all2all_backend, use_ep, enable_eplb                    │
```

## Component Descriptions

### 1. `FusedMoEFactory()` — Factory Function (`layer.py`)

**Role**: Top-level constructor. Models never instantiate the components directly; they call `FusedMoEFactory(...)` which:

1. Builds `FusedMoEParallelConfig` from TP/DP/EP/SP sizes
2. Computes expert counts (logical, global, redundant, fused-shared)
3. Creates `ExpertMapManager` for expert placement/mapping
4. Creates or accepts a `FusedMoERouter` via `create_fused_moe_router()`
5. Creates `FusedMoEConfig` (the single dataclass carrying all MoE dimensions/settings)
6. Creates `RoutedExperts` (which triggers `quant_method.create_weights()`)
7. Creates `MoERunner` and returns it

The concrete classes used for `MoERunner` and `RoutedExperts` can be overridden by passing `runner_cls` / `routed_experts_cls` (and optional `runner_args` / `routed_experts_args`) to the factory. This allows models to supply specialized subclasses when the default implementations are insufficient.

**Returns**: `MoERunner` — what the model stores as its MoE layer.

### 2. `MoERunner` (`runner/moe_runner.py`)

**Role**: The orchestrator. This is the `nn.Module` that models call `.forward()` on. It coordinates the entire MoE forward pass.

**Inherits**: `MoERunnerInterface(PluggableLayer, ABC)` → `PluggableLayer` → `nn.Module`

**Key responsibilities**:

- **Gate application**: If the runner holds the gate (internal router), it calls `self.gate(hidden_states)` to produce `router_logits`, or uses `dispatch_unquantized_gemm()` when the router and shared-expert gate weights are fused.
- **Input/output transforms**: Applies `routed_input_transform` (e.g., latent projection for NemotronH) before expert computation and `routed_output_transform` after.
- **Padding**: Pads `hidden_states` to `moe_config.hidden_dim` when quantization backends require alignment.
- **Dispatch and combine** use runner-owned collectives for legacy DP or sequence-parallel paths and for some prefill context parallelism (PCP) configurations. See [runner-owned communication](#runner-owned-communication).
- **Expert execution**: Delegates to `RoutedExperts.forward_modular()` or `.forward_monolithic()`, with `.forward_monolithic_routed()` available for supported monolithic kernels when DP padding requires externally computed routing.
- **Shared experts**: Manages `SharedExperts` lifecycle — triggering computation before, after, or overlapped with routed experts via CUDA streams.
- **All-reduce**: Handles TP/EP all-reduce at the correct point (either after combine kernel or after shared+routed sum).
- **Scaling**: Applies `routed_scaling_factor` to output (with FP16 overflow protection).
- **Forward entry point** uses `vllm.moe_forward` or `vllm.moe_forward_shared` custom ops for `torch.compile` and CUDA graphs. CPU and TPU call the underlying functions directly.

**Forward call chain**:

```python
forward()
  → apply_routed_input_transform()
  → _maybe_pad_hidden_states()
  → _forward_entry (custom op or direct call)
    → _forward_impl()
      → shared_experts.maybe_forward_async()  [launch aux stream if selected]
      → gate application (if internal)
      → _maybe_dispatch() [legacy EP-group dispatch and/or PCP all-gather]
      → _apply_quant_method()
        → shared_experts(NO_OVERLAP)  [if overlap is disabled]
        → router.select_experts()    [modular or monolithic DP-padding path]
        → routed_experts.forward_modular() / forward_monolithic() /
          forward_monolithic_routed()
           └─ shared_experts(MK_INTERNAL_OVERLAPPED)  [inside async modular MK]
        → shared_experts.wait()  [if aux-stream work was launched]
      → _maybe_combine() [legacy EP-group combine and/or PCP reduce-scatter]
  → truncate fused_output to og_hidden_dim_pre_xform (if padded)
  → _maybe_reduce_routed_output_before_transform()  (latent MoE pre-reduction)
  → _maybe_reduce_shared_expert_output()
  → _maybe_apply_routed_scale_to_output()
  → apply_routed_output_transform()
  → shared_output + fused_output
  → _maybe_reduce_final_output()
  → _maybe_add_zero_expert_output()
```

**Data flow summary**:

```text
hidden_states (from transformer block)
    │
    ▼
MoERunner.forward()
    │
    ├── [optional] routed_input_transform (latent projection)
    │
    ├── [optional] gate(hidden_states) → router_logits
    │
    ├── [optional] runner dispatch (EP-group dispatch and/or PCP all-gather)
    │
    ├── [MODULAR PATH]
    │   ├── FusedMoERouter.select_experts(hidden_states, router_logits)
    │   │   → (topk_weights, topk_ids)
    │   │
    │   └── RoutedExperts.forward_modular(x, topk_weights, topk_ids)
    │       → quant_method.apply(layer=routed_experts, ...)
    │           → fused MoE kernel (Triton/CUTLASS/etc.)
    │
    ├── [MONOLITHIC PATH]
    │   └── RoutedExperts.forward_monolithic(x, router_logits)
    │       → quant_method.apply_monolithic(layer=routed_experts, ...)
    │           → monolithic kernel (FlashInfer TRTLLM, etc.)
    │
    ├── [MONOLITHIC WITH PRECOMPUTED ROUTING: supported DP-padding cases]
    │   ├── router.select_experts() → (topk_weights, topk_ids)
    │   │   with topk_ids == -1 for padding rows
    │   └── RoutedExperts.forward_monolithic_routed(...)
    │       → moe_kernel.apply_monolithic_routed(...) directly
    │
    ├── [PARALLEL] SharedExperts(shared_input) → shared_output
    │   (on aux CUDA stream when possible)
    │
    ├── [optional] runner combine (EP-group combine and/or PCP reduce-scatter)
    │
    ├── [optional] truncate fused_output (undo hidden_dim padding)
    │
    ├── [optional] pre-transform all-reduce (latent MoE: reduce before non-linear output transform)
    │
    ├── [optional] reduce shared_expert_output (when fused_output already reduced)
    │
    ├── [optional] apply routed_scaling_factor
    │
    ├── [optional] routed_output_transform (latent → full dim)
    │
    ├── shared_output + fused_output  (element-wise add)
    │
    ├── [optional] all-reduce (TP/EP, when not already reduced above)
    │
    └── final output → back to transformer block
```

#### Runner-owned communication

When data parallelism uses more than one rank or sequence parallelism is enabled, the runner uses legacy EP-group dispatch and combine for quantization methods with `supports_internal_mk=False`. Methods with an internal kernel handle preparation and finalization through the kernel's adapter.

When `pcp_size > 1` and `use_all2all_kernels` is false, the runner all-gathers activations and router logits before kernel execution and reduce-scatters routed outputs afterward. This also applies to methods with an internal kernel. Some block-FP8 and NVFP4 monolithic paths quantize the activations before this gather and pass the gathered scales as `x_scale`. The PCP reduce-scatter requires finalized routed output.

#### Monolithic kernels with precomputed routing

When `dp_size > 1`, a padding mask is present, and both the monolithic prepare/finalize adapter and experts support precomputed routing, `MoERunner` uses the router to select experts and marks padding rows with `topk_ids == -1`. It then calls `RoutedExperts.forward_monolithic_routed()`, which forwards the layer's weights directly to `moe_kernel.apply_monolithic_routed()` rather than calling the quant method's `apply_monolithic()`. This prevents padding rows from activating experts. `RoutingSimulatorRouter` is excluded from this path.

The usual monolithic path still passes logits to the kernel, after `router.prepare_monolithic_logits()`. Precomputed routing is an optional interface on monolithic implementations, not a third kernel implementation type.

### 3. `FusedMoERouter` (`router/fused_moe_router.py`)

**Role**: Abstract base class for token-to-expert routing. Given hidden states and router logits, produces `(topk_weights, topk_ids)`.

**Inherits** `PluggableLayer` and `ABC`. The concrete routers below inherit through `BaseRouter`.

**Key interface**:

- `select_experts(hidden_states, router_logits) → (topk_weights, topk_ids)` — public entry; calls `_select_experts()` then optionally records routing for replay.
- `routing_method_type` — returns a `RoutingMethodType` enum so MK backends can select specialized kernels.
- `eplb_state` — optional EPLB layer state for expert load balancing.

**Concrete implementations** (via `create_fused_moe_router` factory in `router/router_factory.py`):

- `FusedTopKRouter` — standard softmax/sigmoid + top-k routing
- `FusedTopKBiasRouter` — top-k routing with e_score_bias (DeepSeek V3, MiniMax)
- `GroupedTopKRouter` — grouped top-k routing (DeepSeek V3 style)
- `ZeroExpertRouter` computes weighted identity contributions for selected zero experts and masks those selections before routed expert execution. The runner adds the contributions to the output.
- `AiterSharedRoutedFusedMoERouter` — ROCm AITER shared+routed fused router
- `RoutingSimulatorRouter` — routing simulation for testing/analysis
- `CustomRoutingRouter` — wrapper for custom routing functions

### 4. `RoutedExperts` (`routed_experts.py`)

**Role**: Container for expert weight parameters, weight loading, and execution logic. `RoutedExperts` is the component responsible for all expert weight lifecycle — creation, loading from checkpoints, and passing weights to kernels at inference time. This is where `w13_weight`, `w2_weight`, scales, zero points, etc. are registered as `nn.Parameter`s.

**Inherits**: `PluggableLayer` → `nn.Module`

**Key responsibilities**:

- **Weight creation**: Delegates to `quant_method.create_weights(layer=self, ...)` which registers parameters on this module.
- **Weight loading**: Implements `weight_loader()` — a complex method handling TP sharding, quantization-specific loading (per-tensor/channel/group/block scales, zero points, g_idx), and EP expert filtering. Also implements `load_weights()` for the newer fused loading path.
- **Execution**: Forward entry points:
    - `forward_modular(x, topk_weights, topk_ids, ...)` — for decomposed kernels where the router has already selected experts. Calls `quant_method.apply()`.
    - `forward_monolithic(x, router_logits, ...)` — for monolithic kernels that handle routing internally. Calls `quant_method.apply_monolithic()`.
    - `forward_monolithic_routed(x, topk_weights, topk_ids)` — optional monolithic path with precomputed routing for DP padding. Calls `moe_kernel.apply_monolithic_routed()` directly.
- **Expert mapping**: Maintains `expert_map` (global→local ID tensor) and routing tables via `ExpertMapManager`. Supports EPLB weight rearrangement via `get_expert_weights()`.
- **Quant method**: Holds the `FusedMoEMethodBase` instance that determines which kernel to use.

### 5. `SharedExperts` (`runner/shared_experts.py`)

**Role**: Wrapper around a model-provided shared expert `nn.Module` that adds CUDA stream overlap and DBO (Dual Batch Overlap) support.

**Inherits** `torch.nn.Module` directly.

**Key features**:

- Runs shared experts on a separate CUDA stream when possible, overlapping with routed expert computation.
- Uses three ordering modes (`SharedExpertsOrder`): `NO_OVERLAP` runs before the routed experts, `MK_INTERNAL_OVERLAPPED` runs from inside an asynchronous modular kernel, and `MULTI_STREAM_OVERLAPPED` launches on an auxiliary stream before gate/dispatch and is awaited after the routed experts.
- Supports DBO by maintaining per-ubatch output buffers.
- The underlying shared expert layer is a standard `nn.Module` (e.g., another `MLP` layer) provided by the model.

### 6. Configuration Classes (`config.py`)

All MoE configuration dataclasses and enums live in `config.py`. There are four main types, each serving a distinct role in the system.

#### 6a. `RoutingMethodType`

An IntEnum that maps scoring functions (softmax, sigmoid, etc.) and routing strategies (top-k, grouped top-k, etc.) to kernel-level routing identifiers. Monolithic kernels (e.g. FlashInfer TRTLLM) use this to select specialized internal routing implementations. The helper `get_routing_method_type()` derives the correct value from model parameters.

#### 6b. `FusedMoEQuantConfig` and `FusedMoEQuantDesc`

The MoE forward pass consists of two GEMMs: GEMM1 (gate+up projection) and GEMM2 (down projection). `FusedMoEQuantConfig` bundles quantization parameters for all four tensors in this pipeline: activations and weights for each GEMM (`_a1`, `_w1`, `_a2`, `_w2`). Each is described by a `FusedMoEQuantDesc` — a dataclass carrying the quantized dtype, quantization granularity (`GroupShape`), scales, zero points, and biases for that tensor.

The descriptors hold tensor-specific metadata such as scales and biases. The common `FusedMoEQuantConfig.make()` builder uses the same dtype and group shape for both activations, and the same dtype and group shape for both weights. For example, it supports per-token activations with per-channel weights. Check the backend's restrictions when constructing descriptors directly.

The quantization method or its oracle constructs `FusedMoEQuantConfig` and passes it to the modular or monolithic `FusedMoEExperts` constructor. The configuration can also describe unquantized tensors.

#### 6c. `FusedMoEParallelConfig`

Stores TP, DP, EP, and PCP sizes and ranks, the sequence-parallel size, and the all-to-all backend selection. Properties such as `use_deepep_ht_kernels`, `use_mori_epv1_kernels`, and `use_mori_epv2_kernels` indicate which communication backend is active.

When EP is enabled, TP is "collapsed" into EP — each device owns a full subset of experts rather than a shard of every expert. The `make()` factory method computes this flattening.

#### 6d. `FusedMoEConfig`

Central dataclass carrying all MoE layer configuration. Created once by the factory and shared by `MoERunner`, `RoutedExperts`, and other components. Contains the core MoE dimensions (`num_experts`, `experts_per_token`, `hidden_dim`, `intermediate_size`), activation function, input dtype, the embedded `FusedMoEParallelConfig`, `RoutingMethodType`, and kernel selection (`moe_backend`). Also carries flags for features like deferred finalization, final all-reduce skipping, and LoRA support.

### 7. `ExpertMapManager` (`expert_map_manager.py`)

**Role**: Manages the mapping between global expert IDs and local (per-rank) expert IDs for Expert Parallelism (EP).

**Key outputs**:

- `expert_map`: Tensor of shape `(global_num_experts,)` mapping global→local ID (-1 for non-local experts)
- `expert_mask`: Binary mask for AITER
- `routing_tables`: `(global_to_physical, physical_to_global, local_to_global)` for round-robin placement
- `local_num_experts`: How many experts this rank owns
- `placement_strategy`: "linear" (contiguous blocks) or "round_robin" (interleaved)

### 8. `FusedMoEMethodBase` (`fused_moe_method_base.py`)

**Role**: Strategy pattern for quantization-specific expert execution. Each quantization scheme (FP8, INT8, INT4, NVFP4, MXFP4, unquantized, etc.) provides a subclass that knows how to create weights, build quantization configs, and execute the fused MoE kernel. See [Fused MoE Modular Kernel](./fused_moe_modular_kernel.md) for details on the kernel internals.

**Inherits** `QuantizeMethodBase`, which inherits `ABC`.

**Key attributes**:

- `moe: FusedMoEConfig` — the MoE layer configuration
- `moe_quant_config: FusedMoEQuantConfig | None` — cached quantization config built by `get_fused_moe_quant_config()`
- `moe_kernel: FusedMoEKernel | None` — the kernel facade assembled through an oracle or quantization-specific helpers. It wraps either a modular or monolithic implementation. Concrete quantization methods provide the execution entry points that call it.

**Key methods**:

- `create_weights()` — register the right parameters on `RoutedExperts`
- `apply()` — execute the fused MoE kernel with pre-computed routing (modular path)
- `apply_monolithic()` — execute a kernel that handles routing internally (monolithic path)
- `get_fused_moe_quant_config()` — produce a `FusedMoEQuantConfig` describing scales/shapes

The base `apply()` and `apply_monolithic()` implementations raise `NotImplementedError`. Concrete quantization methods must implement the execution modes they support, forwarding the layer's weights and execution settings to the kernel when using the internal kernel interface. Setting `moe_kernel` does not supply this forwarding. See the [contribution guide](../contributing/fused_moe.md#4-implement-execution-entry-points) for the implementation requirements.

**Key properties**:

- `supports_internal_mk` is `True` when `moe_kernel` is set. Preparation and finalization use the kernel's adapter, and the runner skips its legacy DP or sequence-parallel dispatch and combine. Runner-owned PCP collectives are controlled separately.
- `mk_can_overlap_shared_experts` — `True` when the kernel's prepare/finalize supports async operation, enabling shared expert computation to overlap dispatch/combine
- `is_monolithic` — whether the kernel handles routing internally

**Two execution modes**:

- **Modular**: Router selects experts first → `apply(layer, x, topk_weights, topk_ids)`. Used by Triton, CUTLASS, and most backends.
- **Monolithic**: Normally the kernel handles routing internally → `apply_monolithic(layer, x, router_logits)`. Used by FlashInfer TRTLLM and some specialized backends. Supported kernels can instead use the [precomputed-routing path](#monolithic-kernels-with-precomputed-routing) for DP padding.

### 9. MoE Kernel Oracle (`oracle/`)

Oracles select and assemble MoE backends for a model, hardware, and deployment configuration. Shared selection paths live under `fused_moe/oracle/`, organized by quantization family. Some integrations, such as [`HummingMoEMethod`](../../vllm/model_executor/layers/quantization/humming.py), handle selection and assembly through their own helpers.

**Target interface**: `MoEKernelOracle` (in `oracle/base.py`) provides the shared class interface for kernel-selection oracles. Migration to this interface is incremental, so class-based implementations and module-level compatibility functions currently coexist. The compatibility functions preserve existing call sites while selection, conversion, quantization-config, and kernel-construction logic moves behind the class interface.

**Four responsibilities**:

1. **Backend selection** (`select_backend` / `select_*_moe_backend`): Given a `FusedMoEConfig`, returns the best `(backend_enum, FusedMoEExperts class)` pair. Internally, this enumerates backends in platform-specific priority order (via `get_priority_backends`), maps each to its candidate `FusedMoEExperts` subclasses (via `backend_to_kernel_cls`), and picks the first one where `FusedMoEExperts.is_supported_config()` passes. The user can override the backend via `--moe-backend` (mapped through `map_backend`).

2. **Quantization config construction** (`make_quant_config` / `make_*_moe_quant_config`): Builds a `FusedMoEQuantConfig` from the loaded weight parameters (scales, zero points, block shapes). This config describes the quantization scheme for each of the four tensors (a1, a2, w1, w2) and is passed to the kernel at construction time. Not used by the unquantized oracle.

3. **Weight post-processing** (`convert_to_kernel_format` / `convert_to_*_moe_kernel_format`): Transforms loaded weights into the selected backend's layout. For example, AITER and FlashInfer require specific weight permutations. In the FP8 path, `convert_to_fp8_moe_kernel_format()` calls the selected experts class's `prepare_fp8_weights()` hook when available and otherwise returns the tensors unchanged.

4. **Kernel construction** (`make_kernel` / `make_*_moe_kernel`): Constructs the unified `FusedMoEKernel` facade by pairing the selected `FusedMoEExperts` subclass with the appropriate `FusedMoEPrepareAndFinalize` subclass. Both components must use the modular interface or both must use the monolithic interface. The resulting `FusedMoEKernel` is stored on `FusedMoEMethodBase.moe_kernel`.

**Compatibility function interface during migration**:

```text
oracle/{quant_type}.py
  ├── {Quant}MoeBackend (Enum)           — backend choices for this quant type
  ├── _get_priority_backends(...)        — platform-specific backend priority
  ├── backend_to_kernel_cls(...)         — backend → [FusedMoEExperts subclasses]
  ├── map_{quant}_backend(...)           — MoEBackend → {Quant}MoeBackend
  ├── select_{quant}_moe_backend(...)    — primary entry: choose best backend
  ├── make_{quant}_moe_quant_config(...) — build FusedMoEQuantConfig from weights
  ├── convert_to_{quant}_moe_kernel_format(...)  — weight layout transform
  └── make_{quant}_moe_kernel(...)       — construct FusedMoEKernel
```

**`MoEKernelOracle` class** (target interface in `oracle/base.py`):

The target interface includes `backend_enum_cls`, `get_priority_backends`, `backend_to_kernel_cls`, `map_backend`, `select_backend`, `make_kernel`, `convert_to_kernel_format`, and `make_quant_config`. During the incremental migration, these methods are declared by the base class but are not all enforced with `@abstractmethod`.

## Motivation and Design Decisions

vLLM needs to support new routing methods, communication backends, quantization schemes, and experts kernels while sharing the same layer execution flow across models and deployments.

1. **Separate layer execution from routing, communication, and compute.** `MoERunner` coordinates the forward pass, shared expert scheduling, and output reduction. Modular kernels receive expert selections from `FusedMoERouter`, use a prepare/finalize adapter for dispatch and combine, and delegate computation to an experts kernel. Monolithic kernels generally route internally and can accept precomputed routing in supported DP-padding cases.

2. **Keep weight handling with the routed experts.** `RoutedExperts` owns the expert parameters and their loading. The quantization method implements scheme-specific weight creation, post-load conversion, and kernel execution. This lets the same runner support unquantized and quantized experts.

3. **Assemble pluggable components through a factory.** `FusedMoEFactory()` wires the components together and supports specialized implementations through `runner_cls` and `routed_experts_cls`. A new router, experts kernel, or communication backend implements the relevant interface and connects to its construction or selection path.

4. **Compose dispatch and combine with compatible experts.** In the modular path, one prepare/finalize adapter can serve multiple experts kernels, and one experts kernel can work with multiple adapters. Each pairing must agree on activation layout, input quantization ownership, and supported parallel configurations. This lets new compute kernels reuse existing communication backends and new backends reuse existing compute kernels.

5. **Select kernels automatically from declared capabilities.** Oracles consider candidates in priority order and use `is_supported_config()` to check each candidate against the model, device, quantization scheme, and deployment configuration. A new kernel participates by declaring its capabilities and joining the relevant oracle’s candidate list.

6. **Wrap shared experts to coordinate overlap.** `SharedExperts` wraps a model-provided `nn.Module` and manages stream scheduling and dual batch overlap. The model defines the shared expert computation, and the MoE layer schedules it alongside routed experts.

7. **Use custom forward ops for compilation and CUDA graphs.** The MoE forward custom ops resolve the runner by layer name through the forward context.
