# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
from collections.abc import Iterable
from dataclasses import asdict, fields
from typing import TYPE_CHECKING, Any, Final, Literal, get_args

import regex as re
from pydantic import Field, field_validator, model_validator

from vllm.config.utils import (
    CompileFactors,
    RuntimeDefault,
    config,
    get_compile_factors,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.parallel import ParallelConfig

logger = init_logger(__name__)


@config
class IrOpPriorityConfig:
    """Configuration for vLLM IR op priority for dispatching/lowering during the
    forward pass. Each member is a list of strings, which will be installed
    in worker init via vllm.ir.ops.<op_name>.set_default().
    A single comma-separated string is accepted as well,

    If specified manually, platform defaults will be appended to the lists.
    See KernelConfig.set_platform_defaults().
    """

    rms_norm: list[str] = Field(default_factory=list)
    """Priority list for vllm.ir.ops.rms_norm"""

    fused_add_rms_norm: list[str] = Field(default_factory=list)
    """Priority list for vllm.ir.ops.fused_add_rms_norm"""

    gelu_and_mul_sparse: list[str] = Field(default_factory=list)
    """Priority list for vllm.ir.ops.gelu_and_mul_sparse"""

    rotary_embedding: list[str] = Field(default_factory=list)
    """Priority list for vllm.ir.ops.rotary_embedding"""

    rotary_embedding_query_only: list[str] = Field(default_factory=list)
    """Priority list for vllm.ir.ops.rotary_embedding_query_only"""

    def compile_factors(self) -> CompileFactors:
        """Produces a hash unique to the pass configuration.
        Any new fields that affect compilation should be added to the hash.
        Any future fields that don't affect compilation should be excluded.

        Also, manually add IR op impl UUIDs to make sure they affect the compile cache.
        """
        factors = get_compile_factors(self, set())

        # Implementations are hidden from Dynamo,
        # so they don't show up in the traced files list.
        from vllm.ir.op import IrOp
        from vllm.platforms import current_platform

        current_platform.import_ir_kernels()

        assert "_impls" not in factors
        factors["_impls"] = {
            name: {
                provider: IrOp.registry[name].impls[provider].uuid() for provider in p
            }
            for name, p in asdict(self).items()  # type: ignore[call-overload]
        }

        return factors

    @field_validator("*", mode="before")
    @classmethod
    def _to_list_str(cls, value: str | list[str]):
        if isinstance(value, str):
            value = value.replace(" ", "").split(",")

        assert all(isinstance(v, str) for v in value)
        return value

    def _iter_op_priorities(self):
        """Yield (IrOp, priority_list) for each field, after importing platform
        kernels and validating each entry.
        """
        from vllm.ir.op import IrOp
        from vllm.platforms import current_platform

        current_platform.import_ir_kernels()

        for field in fields(self):  # type: ignore[arg-type]
            op_priority = getattr(self, field.name)
            assert op_priority is not None, (
                f"IR op priority for {field.name} must be set"
            )
            logger.debug("Setting IR op priority for %s to %s", field.name, op_priority)
            yield IrOp.registry[field.name], op_priority

    def set_default(self) -> None:
        """Permanently set the IR op priority for all op members."""
        for ir_op, op_priority in self._iter_op_priorities():
            ir_op.set_default(op_priority)

    @contextlib.contextmanager
    def set_priority(self):
        """Context manager to set the IR op priority for all op members.
        It also imports IR kernel implementations for the current platform
        to ensure all implementations are made available.
        """
        with contextlib.ExitStack() as stack:
            for ir_op, op_priority in self._iter_op_priorities():
                stack.enter_context(ir_op.set_priority(op_priority))
            yield

    @classmethod
    def with_default(
        cls, default: list[str], /, **kwargs: list[str]
    ) -> "IrOpPriorityConfig":
        """A helper to create an IrOpPriorityConfig where fields not specified in kwargs
        use the given default list.
        """
        for field in fields(cls):  # type: ignore[arg-type]
            if field.name not in kwargs:
                kwargs[field.name] = list(default)

        return cls(**kwargs)


InTreeMoEBackend = Literal[
    "auto",
    "triton",
    "batched_triton",
    "deep_gemm",
    "deep_gemm_mega_moe",
    "cutlass",
    "flashinfer_trtllm",
    "flashinfer_cutlass",
    "flashinfer_cutedsl",
    "flashinfer_moe_ep_cutedsl",
    "flashinfer_b12x",
    "b12x",
    "flashinfer_moe_ep_mega_deep_gemm",
    "marlin",
    "humming",
    "triton_unfused",
    "aiter",
    "aiter_mega_moe",
    "aiter_triton_mxfp4_bf16",
    "aiter_triton_mxfp4_mxfp4",
    "aiter_triton_mxfp4_mxfp8",
    "aiter_flydsl_mxfp4_bf16",
    "aiter_triton_mxfp8_mxfp8",
    "flydsl",
    "hpc",
    "emulation",
    "rdna3",
    "rdna3_int4_int8",
    "rdna_hybrid",
]
# Out-of-tree platforms add names via `Platform.get_moe_backends`.
MoEBackend = InTreeMoEBackend | str


def validate_moe_backend(moe_backend: str) -> None:
    """Reject names that neither vLLM nor the platform plugin provides."""
    in_tree = get_args(InTreeMoEBackend)
    if moe_backend in in_tree:
        return
    from vllm.platforms import current_platform

    oot = current_platform.get_moe_backends()
    if moe_backend not in oot:
        raise ValueError(
            f"Unknown moe_backend={moe_backend!r}. Expected one of {[*in_tree, *oot]}."
        )


FLASHINFER_MOE_EP_CUTEDSL = "flashinfer_moe_ep_cutedsl"
FLASHINFER_MOE_EP_DEEP_GEMM = "flashinfer_moe_ep_mega_deep_gemm"

# Backends implemented by the shared FlashInfer MoE-EP adapter.
FLASHINFER_MOE_EP_BACKENDS = frozenset(
    {
        FLASHINFER_MOE_EP_CUTEDSL,
        FLASHINFER_MOE_EP_DEEP_GEMM,
    }
)
# Those backends dispatch and combine themselves, so the framework must not
# run a separate all2all around them.
PASSTHROUGH_ALL2ALL_BACKEND: Final = "passthrough"

# "Native" here meaning that the backend does not use the fused MoE path.
# Currently only relevant for the vLLM provided DeepGEMM MegaMoE.,
# TODO: migrate to the fused MoE path ultimately.
NATIVE_MEGA_MOE_BACKENDS = frozenset({"deep_gemm_mega_moe"})

# Every megakernel backend. The FlashInfer variants run through the standard
# fused-MoE model path; the quantization method binds the kernel.
MEGA_MOE_BACKENDS = NATIVE_MEGA_MOE_BACKENDS | FLASHINFER_MOE_EP_BACKENDS

SparseIndexerTopkBackend = Literal[
    "auto",
    "deep_select",
    "cooperative",
    "persistent",
    "per_row",
    "flashinfer",
    "flashinfer_gvr2",
    "torch",
    "aiter",
]

FlashInferSparseMLAKernel = Literal["auto", "trtllm", "prims_ts"]

# DeepGEMM consumes the DeepSeek-V4 MXFP4 checkpoint recipe. CuTeDSL is
# selected by quantization methods and is not architecture-specific.
FLASHINFER_MOE_EP_ARCHITECTURES = frozenset(
    {
        "DeepseekV4ForCausalLM",
        "DeepSeekV4MTPModel",
        "DeepseekV41ForCausalLM",
    }
)


def bind_passthrough_all2all_backend(
    moe_backend: str, parallel_config: "ParallelConfig"
) -> None:
    """Bind `all2all_backend="passthrough"` to MoE backends that own their
    expert-parallel communication (currently the FlashInfer MoE-EP megakernels).

    Such a deployment gets `passthrough` when the all2all backend is left at
    its default and rejects any other explicit choice; the value is meaningless
    with a MoE backend that relies on the framework to communicate. The CLI does
    not offer the value; the early return keeps repeated
    `set_platform_defaults` calls idempotent.
    """
    a2a = parallel_config.all2all_backend
    if moe_backend in FLASHINFER_MOE_EP_BACKENDS:
        if a2a == PASSTHROUGH_ALL2ALL_BACKEND:
            return
        if a2a != "allgather_reducescatter":
            raise ValueError(
                f"moe_backend={moe_backend!r} dispatches and combines itself and "
                f"cannot be paired with all2all_backend={a2a!r}; leave "
                f"--all2all-backend unset."
            )
        logger.info_once(
            "moe_backend=%r: using all2all_backend=%r (dispatch and combine run "
            "inside the MoE backend).",
            moe_backend,
            PASSTHROUGH_ALL2ALL_BACKEND,
        )
        parallel_config.all2all_backend = PASSTHROUGH_ALL2ALL_BACKEND
    elif a2a == PASSTHROUGH_ALL2ALL_BACKEND:
        raise ValueError(
            f"all2all_backend={a2a!r} is only valid with a moe_backend that "
            f"dispatches and combines itself ({sorted(FLASHINFER_MOE_EP_BACKENDS)}),"
            f" got moe_backend={moe_backend!r}."
        )


def validate_deepep_v2_cpu_sync(
    *,
    do_cpu_sync: bool,
    use_all2all: bool,
    all2all_backend: str,
    enforce_eager: bool,
) -> None:
    if (
        do_cpu_sync
        and use_all2all
        and all2all_backend == "deepep_v2"
        and not enforce_eager
    ):
        raise ValueError(
            "KernelConfig.deepep_v2_do_cpu_sync requires eager execution because "
            "DeepEP v2 CPU count synchronization cannot be CUDA graph captured. "
            "Pass --enforce-eager."
        )


def validate_flashinfer_moe_ep_model(
    moe_backend: str, architectures: Iterable[str]
) -> None:
    """Reject model-specific FlashInfer MoE-EP backends."""
    if moe_backend != FLASHINFER_MOE_EP_DEEP_GEMM:
        return
    if not any(arch in FLASHINFER_MOE_EP_ARCHITECTURES for arch in architectures):
        raise ValueError(
            f"moe_backend={moe_backend!r} is only supported for DeepSeek-V4 "
            f"models ({sorted(FLASHINFER_MOE_EP_ARCHITECTURES)}), but the "
            f"model is {list(architectures)}."
        )


LinearBackend = Literal[
    "auto",
    "cutlass",
    "flashinfer_cutlass",
    "flashinfer_cutedsl",
    "flashinfer_trtllm",
    "flashinfer_cudnn",
    "flashinfer_b12x",
    "b12x",
    "marlin",
    "humming",
    "triton",
    "deep_gemm",
    "torch",
    "aiter",
    "flydsl",
    "machete",
    "fbgemm",
    "conch",
    "emulation",
    "xpu",
    "xpu_woq",
]


RDNAHybridW4A16PrefillDequantMode = Literal["enable", "disable"]


@config
class AmdKernelsConfig:
    """Routes that run `amd_kernels` (FlyDSL kernels for ROCm gfx950,
    https://github.com/Inferact/amd-kernels) in place of the stock kernels.
    Each model that uses the package declares its own routes; see
    `vllm.model_executor.amd_kernels_routes`."""

    enabled: bool = True
    """Use `amd_kernels` where the package is installed, the platform is
    gfx950 and the model has routes for the call's shapes."""

    serving_transient_gib: float | None = Field(default=None, ge=0)
    """Torch memory growth (GiB) the profile-based KV cache sizing (without the
    extensible KV cache) keeps free for serving transients while routes are
    on. None: the largest the models with routes on declare."""

    disabled_routes: list[str] = Field(default_factory=list)
    """Routes that keep the stock kernels, by name. A route whose prerequisite
    is disabled is off too. Names of routes no loaded model declares are
    ignored with a warning."""

    indexer_max_ctx: int = 0
    """DeepSeek-V4.1 `indexer` route: the longest row (compressed entries) the
    kernel is sized for. 0 derives it from `max_model_len` and each layer's
    compress ratio; a layer whose bound exceeds the kernel's limit stays on the
    stock indexer."""

    ergo_replicated_vocab_table: bool = False
    """Ergo `ergo_vocab_embed` route: keep the whole fp32 vocabulary table on
    every rank (+7.5 GiB per GPU at TP8) so that the embedding lookup and the
    first input norm run in one launch, without the all-reduce."""

    prefill_warmup: bool = True
    """DeepSeek-V4.1: before CUDA graph capture, run every linear layer at each
    AITER tuned-GEMM token bucket above the captured sizes plus a few
    prefill-sized dummy steps, so that the kernel variants only prefill steps
    select are built at startup instead of stalling every DP rank while
    serving."""

    ergo_attn_proj_dual_weights: bool = False
    """Ergo `attn_qkv_fused` / `attn_wo_skinny` routes: keep the row-major
    wqkv / wo weights next to the packed copies the `amd_kernels` kernels read
    (+38 MiB per layer, ~2.4 GiB per GPU at TP8), so the rows those routes do
    not serve run the stock GEMM directly. Off: the weights are packed in place
    (no extra memory); wo rows above the skinny kernel's range run AITER's
    preshuffled-weight GEMM on the packed weight, wqkv rows above 512 unpack
    the layer's weight into a shared scratch before the stock GEMM; the
    `--monokernel` decode kernel reads the packed layout."""

    ergo_ffn_packed_weights: bool = False
    """Ergo routes `shared_ffn` / `dense_ffn`: a copy of the shared-expert and
    layer-0 dense FFN weights in the decode ReLU² MLP kernel's layout (the
    stock weights stay for the rows the routes do not serve), in the linears'
    own format: BF16 (+2.1 GiB per GPU at TP8), or the shared expert's online
    MXFP8 weights with `--quantization-config` targets (W8A16 in the route and
    the `--monokernel` decode kernel; the stock online MXFP8 linears are W8A8).
    Off: no copy, both routes stay on the stock linears."""

    ergo_fused_ep_prefill: bool = False
    """Ergo `moe_fused_ep` route: on token-sharded prefill steps
    (`VLLM_RESIDUAL_SP_MIN_TOKENS`), run `amd_kernels` fused expert-parallel
    MoE (`moe.relu2_norm_expert_parallel`, BF16 combine) together with
    replicated shared-expert weights so the MoE block needs no TP all-gather
    or reduce-scatter. Requires expert parallelism without EPLB."""

    ergo_fused_ep_shared_mxfp8: bool = False
    """With `ergo_fused_ep_prefill` on MX-capable ROCm hardware (CDNA4+), store
    the replicated prefill shared expert as preshuffled MXFP8 and quantize its
    activations to MXFP8 (~8.1 GiB vs ~15.8 GiB per GPU at TP8 for BF16). Off
    by default: on real checkpoint layers MXFP8 adds about 2-4% relative error
    on the shared expert's output against BF16's 0.2-0.3%. Falls back to BF16
    when MXFP8 is unavailable."""

    ergo_prefill_fp8kv_max_query_len: int = Field(default=4096, gt=0)
    """Ergo `attn_prefill_fp8kv` route: largest `max_seqlen_q` routed to
    `amd_kernels` `fp8kv_prefill` (default 4096; raising to 8192 covers
    8K-token chunked-prefill extends over long FP8 global KV prefixes)."""

    @field_validator("disabled_routes", mode="before")
    @classmethod
    def _split_disabled_routes(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [r.strip() for r in value.split(",") if r.strip()]
        return value

    def compile_factors(self) -> CompileFactors:
        """The routes decide which kernels the compiled graphs call, and so does
        the installed `amd_kernels` revision."""
        factors = get_compile_factors(
            self, {"disabled_routes", "prefill_warmup", "serving_transient_gib"}
        )
        factors["disabled_routes"] = sorted(set(self.disabled_routes))
        factors["amd_kernels"] = _amd_kernels_version() if self.enabled else None
        return factors


def _amd_kernels_version() -> str | None:
    import importlib.metadata
    import importlib.util

    if importlib.util.find_spec("amd_kernels") is None:
        return None
    try:
        return importlib.metadata.version("amd-kernels")
    except importlib.metadata.PackageNotFoundError:
        return "unversioned"


@config
class KernelConfig:
    """Configuration for kernel selection and warmup behavior."""

    ir_op_priority: IrOpPriorityConfig = Field(default_factory=IrOpPriorityConfig)
    """
    vLLM IR op priority for dispatching/lowering during the forward pass.
    Platform defaults appended automatically during VllmConfig.__post_init__.

    Deprecated: vLLM IR is being removed, and this option will be removed in
    v0.34.0. Kernels will be selected by the platform, as for other custom ops.
    """

    enable_flashinfer_autotune: bool = RuntimeDefault()
    """Benchmark FlashInfer kernel implementations during warmup and use the
    fastest. Enabled by default except at `-O0`; disable for faster startup."""

    enable_triton_autotune: bool = RuntimeDefault()
    """Tune Triton launch configs that have no table yet during kernel warmup,
    and use the tables tuned by earlier runs. When off, tuned tables are not
    read: kernels use the bundled tables, or your own in
    `VLLM_TUNED_CONFIG_FOLDER`."""

    enable_flashinfer_mm_encoder_autotune: bool = False
    """Include multimodal encoders and projectors in FlashInfer autotuning.
    Disabled by default because profiling can increase startup time. Requires
    enable_flashinfer_autotune and Model Runner V2. Skipped when
    skip_mm_profiling is set."""

    enable_rocm_segmented_attn_autotune: bool = False
    """If True, autotune ROCm segmented attention during kernel warmup on RDNA GPUs."""

    enable_rocm_aiter_gemm_warmup: bool = False
    """If True, run a dummy forward at every AITER tuned-GEMM token bucket up to
    `max_num_batched_tokens` during kernel warmup on ROCm, so AITER builds those
    kernels at startup instead of stalling the first requests that hit each
    bucket. Costs one dummy forward per bucket (164 at 8192 tokens)."""

    # TODO(roberto): Remove after registered CuTeDSL warmups are migrated
    # to the shared JIT warmup infrastructure.
    # https://github.com/vllm-project/vllm/pull/47451
    enable_cutedsl_warmup: bool = True
    """Deprecated: run legacy CuTeDSL warmup providers."""

    enable_jit_warmup: bool = True
    """If True, run JIT compile warmup during kernel warmup."""

    deepep_v2_do_expand: bool = False
    """Expand DeepEP v2 dispatch into one row per token/expert pair."""

    deepep_v2_do_cpu_sync: bool = False
    """Wait for DeepEP v2 receive counts to reduce unused capacity.

    Requires eager execution; CPU count polling cannot be CUDA graph captured.
    """

    monokernel: bool = False
    """If True, run decode steps on the model's specialized decode (RFC #60904),
    e.g. a persistent kernel covering most or all of a decoder layer. Equivalent
    to `--additional-config '{"decode_backend": "latency_specialized"}'`. Which
    models, hardware and parallel layouts support it is model-specific; an
    unsupported deployment is refused at startup."""

    monokernel_tp_experts: bool = False
    """Ergo on ROCm with `monokernel`: run the routed experts tensor-parallel
    inside the launch (every rank works every picked expert on its slice of the
    weights) instead of expert-parallel, at the decode widths of at most 15
    tokens. This evens out the ranks' expert work, at the cost of a second,
    sliced copy of the routed experts on every rank, taken from the KV cache:
    their size divided by the TP size, about 67 GiB a GPU for Ergo at TP8."""

    amd_kernels: AmdKernelsConfig = Field(default_factory=AmdKernelsConfig)
    """Routes to `amd_kernels` FlyDSL kernels on ROCm gfx950; see
    `AmdKernelsConfig`."""

    moe_backend: MoEBackend = "auto"
    """Backend for MoE expert computation kernels. Out-of-tree platforms can
    add names to the in-tree options:

    - "auto": Automatically select the best backend based on model and hardware
    - "triton": Use Triton-based fused MoE kernels
    - "batched_triton": Use batched Triton experts (moe_mmk) on the batched
      activation format ([E_local, max_num_tokens, K])
    - "deep_gemm": Use DeepGEMM kernels (FP8 block-quantized only)
    - "deep_gemm_mega_moe": Use DeepGEMM mega MoE kernels with MXFP4, MXFP8,
      NVFP4 or BF16 experts on SM100, or MXFP4 or 128x128 block-FP8 on SM90
    - "cutlass": Use vLLM CUTLASS kernels
    - "flashinfer_trtllm": Use FlashInfer with TRTLLM-GEN kernels
    - "flashinfer_cutlass": Use FlashInfer with CUTLASS kernels
    - "flashinfer_cutedsl": Use FlashInfer with CuteDSL kernels (NVFP4,
      MXFP4 with the clamped squared ReLU activation, and MXFP8 with
      `--all2all-backend deepep_low_latency` or `nixl_ep`, on Blackwell;
      unquantized bf16/fp16 on Hopper)
    - "flashinfer_moe_ep_cutedsl": Use FlashInfer's CuTeDSL MoE-EP
      mega-kernel with NVFP4 or MXFP4 weights on Blackwell (SM100/SM103,
      where MXFP4 checkpoints are requantized to NVFP4 at load, or SM107,
      where MXFP4 runs with MXFP8 activations), or with block-FP8 (128x128)
      or MXFP4 weights on Hopper; requires expert parallelism and NVSHMEM
    - "flashinfer_b12x": Use FlashInfer CuteDSL fused MoE for SM12x
      (RTX Pro 6000 / DGX Spark)
    - "b12x": Use b12x FP4 MoE kernels on SM12x
    - "flashinfer_moe_ep_mega_deep_gemm": Use the FlashInfer moe_ep
      expert-parallel mega-MoE with the DeepGEMM megakernel, which consumes an
      MXFP4 checkpoint verbatim (Blackwell, requires expert parallel;
      DeepSeek-V4 only)
    - "marlin": Use Marlin kernels (weight-only quantization)
    - "humming": Use Humming Mixed Precision kernels
    - "triton_unfused": Use Triton unfused MoE kernels
    - "aiter": Use AMD AITer kernels (ROCm only)
    - "aiter_mega_moe": Use the AITER MegaMoE fused dispatch/GEMM/combine
      kernel (ROCm gfx950, requires DP+EP with a MoRI all2all backend;
      DeepSeek-V4 and V4.1 only)
    - "aiter_triton_mxfp4_bf16": Use the AITER Triton MXFP4 W4A16
      (moe_gemm_a16w4) MoE kernel (ROCm gfx942/gfx950/gfx1250)
    - "aiter_triton_mxfp4_mxfp4": Use the AITER Triton/Gluon MXFP4 W4A4
      (moe_gemm_a4w4) MoE kernel (ROCm gfx1250)
    - "aiter_triton_mxfp4_mxfp8": Use the AITER Triton/Gluon MXFP4 MoE kernel with
      MXFP8 activations (moe_gemm_a8w4, ROCm gfx1250; non-gated ReLU² only)
    - "aiter_flydsl_mxfp4_bf16": Use the AITER FlyDSL MXFP4 SiTU MoE kernel
      (a8w4/a4w4, ROCm gfx1250; Kimi-K3). Opt-in only, never auto-selected.
    - "aiter_triton_mxfp8_mxfp8": Use the AITER Triton MXFP8 W8A8
      (moe_gemm_a8w8) MoE kernel (ROCm gfx942)
    - "flydsl": Use AMD FlyDSL kernels (ROCm only)
    - "rdna3": Use the fused RDNA3 W4A16 HIP kernel (ROCm gfx1100 only)
    - "rdna3_int4_int8": Int4 MoE decode with int8 activations per 32 values
      on RDNA3/RDNA3.5 (ROCm gfx11) for up to 64 tokens, Triton WNA16
      otherwise; auto-selected for `quantization_config.moe.activation`
      `int8_per_group_32`
    - "rdna_hybrid": Use the hybrid W4A16 kernels, HIP skinny GEMM for decode
      and Triton for prefill (ROCm gfx115x only, symmetric int4 with
      group size 128)
    - "hpc": Use HPC kernels (FP8 and Hopper only)
    - "emulation": use BF16/FP16 GEMM, dequantizing weights and
                   running QDQ on activations.
    """

    step5_attention_backend: Literal["native", "prims_ts"] = "native"
    """Step5 attention backend. PrimTS supports SM100, SM103 and SM107 and
    handles all FP8 attention and BF16 prefill.
    BF16 decode uses PrimTS for MTP=3/Q=4 batches with at least 32 requests,
    using the padded batch size for full CUDA graphs.
    """

    sparse_indexer_topk_backend: SparseIndexerTopkBackend = "auto"
    """Backend for the DSA sparse indexer top-k kernel. Available options:

    - "auto": Decode uses the pre-existing chain (cooperative -> persistent ->
      per_row) on CUDA and per_row on ROCm; prefill ranks BF16 logits with
      DeepSelect on SM100a/SM103a (except under VLLM_BATCH_INVARIANT) and uses
      top_k_per_row_prefill elsewhere. The other backends are opt-in
    - "deep_select": Use DeepSelect kernels (SM100a/SM103a only)
    - "cooperative": Use vLLM's cooperative_topk kernel
    - "persistent": Use vLLM's persistent_topk kernel (CUDA and ROCm)
    - "per_row": Use vLLM's top_k_per_row_decode kernel
    - "flashinfer": Use FlashInfer's top_k_ragged_transform kernel
    - "flashinfer_gvr2": Use FlashInfer's self-sampling GVR V2 top-k
      (`top_k_varlen(backend="gvr_2")`). SM100 family, fp32 logits, topk in
      {512, 1024, 2048}. Also routes prefill chunks of >= 1024 row-relative
      rows to gvr_2. Its latency depends on the logit distribution (rows with
      strong position skew or many ties at the k-th value are slower)
    - "torch": Use a plain torch.topk implementation (debug reference)
    - "aiter": Use AITER's top_k_per_row_decode kernel (ROCm gfx950 only,
      requires VLLM_ROCM_USE_AITER)

    Explicit values raise RuntimeError when their constraints are not met.

    On SM100 decode without DCP, cooperative and persistent (including auto
    selecting them) read BF16 logits directly and widen scores inside the
    kernel, avoiding a full FP32 logits copy.
    """

    flashinfer_sparse_mla_kernel: FlashInferSparseMLAKernel = "auto"
    """Kernel of the SM100 FLASHINFER_MLA_SPARSE backend for D576 sparse MLA.
    Available options:

    - "auto": prims_ts for nvfp4_ds_mla, and for a per-tensor fp8 cache under
      DCP (decode_context_parallel_size > 1) when it can run; else trtllm-gen
    - "trtllm": trtllm-gen; nvfp4_ds_mla caches cannot use this backend
    - "prims_ts": FlashInfer's task-scheduled sparse MLA decode, also for a
      per-tensor fp8 cache
    """

    linear_backend: LinearBackend = "auto"
    """Backend for linear layer GEMM kernels. Available options:

    Layer types without an implementation from the requested backend use
    automatic selection.

    - "auto": Automatically select the best backend based on model and hardware
    - "cutlass": Use CUTLASS-based kernels
    - "flashinfer_cutlass": Use FlashInfer with CUTLASS kernels
    - "flashinfer_cutedsl": Use FlashInfer with CuTe-DSL kernels
      (BF16, NVFP4, MXFP8, W4A16_NVFP4)
    - "flashinfer_trtllm": Use FlashInfer with TensorRT-LLM kernels
    - "flashinfer_cudnn": Use FlashInfer with cuDNN kernels
    - "flashinfer_b12x": Use FlashInfer b12x CuteDSL NVFP4 GEMM (SM120+)
    - "b12x": Use native B12X FP8 and FP4 linear kernels on SM12x
    - "marlin": Use Marlin kernels
    - "triton": Use Triton-based kernels
    - "deep_gemm": Use DeepGEMM kernels
    - "torch": Use PyTorch native scaled_mm kernels
    - "aiter": Use AMD AITer kernels (ROCm only)
    - "flydsl": Use FlyDSL MXFP4 weights with static or per-token FP8 activations on
      ROCm RDNA4 (gfx1200/gfx1201)
    - "machete": Use Machete kernels (mixed-precision)
    - "fbgemm": Use FBGEMM kernels
    - "conch": Use Conch mixed-precision kernels
    - "emulation": Use slow dequant-to-BF16 emulation (for testing only)
    - "xpu": Use XPU kernels
    - "xpu_woq": Use XPU kernels for weight-only quantization (e.g. W8A16)
    """

    linear_backend_per_quant: dict[str, LinearBackend] | None = Field(
        default=None, min_length=1
    )
    """Backend overrides keyed by linear quantization scheme. Overrides take
    precedence over `linear_backend`; for example,
    `{"nvfp4_w4a16": "humming"}`."""

    linear_backend_targets: dict[str, LinearBackend] | None = Field(
        default=None, min_length=1
    )
    """Backend overrides keyed by layer name: an exact name, a `re:` regex, or
    an fnmatch pattern, as in `quantization_config.targets`. A fused layer
    matches by its own name only, not by its shards. A matching layer uses its
    backend ahead of `linear_backend_per_quant` and `linear_backend`; others
    are unaffected.
    Draft model layers are matched under a `draft_model.` prefix; for example,
    `{"draft_model.*": "auto", "model.layers.*.mlp.*": "b12x"}`. A layer may
    match at most one pattern. `--linear-backend` also takes this dict, with an
    optional `"*"` key for `linear_backend`, the fallback after
    `linear_backend_per_quant`.

    It applies to the kernels each `LinearBase` layer selects, and those of LM
    heads that use a linear quantization method. Configurations
    that require `linear_backend="auto"`, such as the Qwen3.5 XPU specialized
    decode path, are rejected while it is set."""

    rdna_hybrid_w4a16_prefill_dequant: RDNAHybridW4A16PrefillDequantMode = "disable"
    """Cache a dense dequantized copy of each weight for the RDNA hybrid W4A16
    linear kernel's prefill GEMM. Applies only on gfx11/gfx12 RDNA GPUs, where
    that kernel is selected; a no-op for every other kernel. Prefill GEMMs
    then run on the dense copy instead of dequantizing int4 every step,
    cutting TTFT by 20-25% on gfx1151 for Qwen3 and Gemma-4. Decode stays on
    int4, so TPOT is unchanged. The copy is ~4x the size of the int4 weight
    and comes out of the gpu_memory_utilization budget, leaving less room for
    KV cache, so it suits unified-memory parts where TTFT matters more than KV
    capacity. Available options:

    - "disable": Keep prefill on the int4 path (default)
    - "enable": Cache every layer's copy; startup fails if they do not fit in
      the budget
    """

    enable_compressed_scales: bool | None = None
    """Keep quantized weight scales losslessly compressed in GPU memory, on the
    kernel backends that support it. The backend expands the scales it needs on
    each call, which saves memory at some latency at higher batch sizes.

    - None: Use the default of each backend (default). The B12X MoE backend
      keeps NVFP4 `csf` checkpoint scales compressed (2.57 GiB less on
      Qwen3.8-Flash-Next-FP4-Local). Other scales stay uncompressed.
    - True: Compress wherever the selected backend supports it. B12X also
      compresses the MXFP4 scales of eligible W4A8 MoE layers at load (3.53 GiB
      less per rank on GLM-5.3-Flash TP2).
    - False: Keep every scale uncompressed. B12X decodes NVFP4 `csf` scales at
      load."""

    b12x_moe_uncompressed_scales: bool = False
    """Deprecated: use `enable_compressed_scales=False` instead."""

    @field_validator("moe_backend", mode="before")
    @classmethod
    def _normalize_moe_backend(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.lower().replace("-", "_")
        return value

    @field_validator("moe_backend")
    @classmethod
    def _validate_moe_backend(cls, value: str) -> str:
        validate_moe_backend(value)
        return value

    @field_validator("linear_backend", mode="before")
    @classmethod
    def _normalize_linear_backend(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.lower().replace("-", "_")
        return value

    @field_validator("linear_backend_targets", mode="before")
    @classmethod
    def _normalize_linear_backend_targets(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        targets = {}
        for pattern, backend in value.items():
            if not isinstance(pattern, str):
                raise ValueError(
                    "linear_backend_targets keys must be strings, got "
                    f"{type(pattern).__name__}"
                )
            if pattern == "*":
                raise ValueError(
                    'linear_backend_targets cannot contain "*"; set '
                    "linear_backend instead."
                )
            if pattern.startswith("re:"):
                try:
                    re.compile(pattern[3:])
                except re.error as e:
                    raise ValueError(
                        f"linear_backend_targets key {pattern} is not a valid "
                        f"regex: {e}"
                    ) from e
            if isinstance(backend, str):
                backend = backend.lower().replace("-", "_")
            targets[pattern] = backend
        return targets

    @field_validator("sparse_indexer_topk_backend", mode="before")
    @classmethod
    def _normalize_sparse_indexer_topk_backend(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.lower().replace("-", "_")
        return value

    @field_validator("rdna_hybrid_w4a16_prefill_dequant", mode="before")
    @classmethod
    def _normalize_rdna_hybrid_w4a16_prefill_dequant(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.lower().replace("-", "_")
        return value

    @model_validator(mode="after")
    def _validate_compressed_scales(self) -> "KernelConfig":
        if not self.b12x_moe_uncompressed_scales:
            return self
        if self.enable_compressed_scales:
            raise ValueError(
                "b12x_moe_uncompressed_scales conflicts with "
                "enable_compressed_scales=True"
            )
        logger.warning_once(
            "b12x_moe_uncompressed_scales is deprecated. Use "
            "enable_compressed_scales=False instead."
        )
        return self

    def compressed_scales_enabled(self, *, backend_default: bool) -> bool:
        """Whether a backend keeps its scales compressed, given its default."""
        if self.enable_compressed_scales is not None:
            return self.enable_compressed_scales
        # The deprecated option only turned off the B12X NVFP4 default.
        return backend_default and not self.b12x_moe_uncompressed_scales

    def compile_factors(self, *, include_ir_impls: bool = True) -> CompileFactors:
        """Produces a hash unique to the pass configuration.
        Any new fields that affect compilation should be added to the hash.
        Any future fields that don't affect compilation should be excluded.
        """
        ignored_factors = {
            "enable_cutedsl_warmup",
            "enable_jit_warmup",
            "enable_flashinfer_autotune",
            "enable_triton_autotune",
            "enable_flashinfer_mm_encoder_autotune",
            "enable_rocm_segmented_attn_autotune",
            "enable_rocm_aiter_gemm_warmup",
        }
        if self.linear_backend_per_quant is None:
            ignored_factors.add("linear_backend_per_quant")
        if self.linear_backend_targets is None:
            ignored_factors.add("linear_backend_targets")
        if include_ir_impls:
            return get_compile_factors(self, ignored_factors)
        # Eager dispatch depends on provider priority, but has no compiled
        # artifact to invalidate when the provider source changes.
        factors = get_compile_factors(self, ignored_factors | {"ir_op_priority"})
        factors["ir_op_priority"] = get_compile_factors(self.ir_op_priority, set())
        return factors

    def set_platform_defaults(self, vllm_config: "VllmConfig") -> None:
        """Set platform-specific defaults for the kernel config."""
        from vllm.platforms import current_platform

        # `EngineArgs` assigns the field after construction.
        validate_moe_backend(self.moe_backend)
        if vllm_config.model_config is not None:
            validate_flashinfer_moe_ep_model(
                self.moe_backend, vllm_config.model_config.architectures
            )
            validate_deepep_v2_cpu_sync(
                do_cpu_sync=self.deepep_v2_do_cpu_sync,
                use_all2all=vllm_config.parallel_config.use_all2all,
                all2all_backend=vllm_config.parallel_config.all2all_backend,
                enforce_eager=vllm_config.model_config.enforce_eager,
            )
        bind_passthrough_all2all_backend(self.moe_backend, vllm_config.parallel_config)

        platform_op_priority = current_platform.get_default_ir_op_priority(vllm_config)
        logger.debug(
            "Setting platform-specific IR op priority defaults: %s, user-defined: %s",
            platform_op_priority,
            self.ir_op_priority,
        )
        for op_name, op_priority in asdict(platform_op_priority).items():
            current_op_priority: list[str] = getattr(self.ir_op_priority, op_name)
            if current_op_priority is None:
                setattr(self.ir_op_priority, op_name, op_priority)
            else:
                # Append platform-specific priorities
                # Must be idempotent because vllm_config.set_platform_defaults() may be
                # called multiple times (due to VllmConfig.__post_init__ manual call).
                unique_op_priority = [
                    op for op in op_priority if op not in current_op_priority
                ]
                current_op_priority.extend(unique_op_priority)

        logger.info(
            "Final IR op priority after setting platform defaults: %s",
            self.ir_op_priority,
        )
