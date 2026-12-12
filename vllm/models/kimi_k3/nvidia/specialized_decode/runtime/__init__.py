# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 specialized decode: a CuTe decode executor over the stock backbone, enabled
by `additional_config={"decode_backend": "sm107_specialized"}` (or the generic
`"latency_specialized"` / `--monokernel` switch).

Options (`additional_config` keys, read only when the backend is selected):

- `kimi_k3_strict_coverage` (bool, default False): no silent stock fallback. Every
  captured FULL decode graph must run the specialized step with no family on a
  stock seam (`shapes.Coverage.assert_complete`), else the process refuses to start
  (`shapes.Uncovered`) and names the shape and the cause. Off, those shapes keep
  the stock forward or seam and the coverage plan only logs them. The same switch
  makes the DSpark drafter's Rubin fast path (`drafter.fast_path`) and the
  vocabulary-sharded verification (`runtime.verify`, `runtime.sampled_verify`)
  refuse an uncovered piece instead of keeping the stock one, and refuses DSpark
  drafts the specialized decode has no drafter for (`drafter_unsupported`).
- `kimi_k3_spin_guard` (bool, default False): trace the bounded-spin hang detector
  into the kernels' poll loops (`k31_spin_guard`): a wait still pending after 10
  minutes prints the kernel and poll site and traps. A debug option: the served
  steps run unguarded (the same polls, order and values).

Every kernel optimization of the backend is chosen by device, topology and batch
shape (the tables under `cutedsl/`; the served Rubin values and the switches they
replaced are listed in `tuning.FOLDS`); no env variable selects a path.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from vllm.logger import init_logger
from vllm.v1.specialized_backend.selection import (
    LATENCY_SPECIALIZED,
    SM107_SPECIALIZED,
    specialized_decode_backend,
)

logger = init_logger(__name__)

SPECIALIZED = LATENCY_SPECIALIZED
# additional_config key of `DecodeConfig.strict_coverage`.
STRICT_COVERAGE_KEY = "kimi_k3_strict_coverage"
# additional_config key of `DecodeConfig.spin_guard`.
SPIN_GUARD_KEY = "kimi_k3_spin_guard"


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    max_context: int
    dcp: int
    # Tokens per request in a verify step (1 + draft tokens; 1 without speculation).
    q: int
    capture_sizes: tuple[int, ...]
    # The FlashInfer sparse MLA kernels the DSA layers pick from per batch.
    fi_kernels: tuple[str, ...] = ()
    # The row capacities of the prims_ts plans (a batch runs on the smallest that
    # holds it: the plan fixes the split-KV schedule and its BF16 partial roundings).
    prims_ts_rows: tuple[int, ...] = ()
    # Kimi K3.1 (DSA layers next to the MLA ones).
    dsa: bool = False
    # Token rows of the runner's FULL uniform decode graphs at query length q
    # (`decode_graph_rows`); empty when unknown (every capture size is then planned).
    captured: tuple[int, ...] = ()
    # No silent stock fallback on captured decode graphs (`STRICT_COVERAGE_KEY`).
    strict_coverage: bool = False
    # Bounded-spin guards traced into the poll loops (`SPIN_GUARD_KEY`, debug).
    spin_guard: bool = False
    # The sequence-parallel (SP) decode topology (`sp_topology`): TP4 attention
    # groups with the residual row-sharded, over DP and expert-parallel MegaMoE
    # (`runtime.sp_attention`).
    sequence_parallel: bool = False
    dp: int = 1
    # Expert-parallel ranks of the MoE (TP x DP under expert parallelism, else 1).
    ep: int = 1
    # BF16 KDA recurrent state (the SP KDA core's state dtype check).
    bf16_state: bool = False


def _flag(extra, key: str) -> bool:
    value = extra.get(key) if isinstance(extra, Mapping) else None
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off", ""):
            return False
        raise ValueError(f"additional_config {key}={value!r} is not a boolean")
    return bool(value)


def strict_coverage(vllm_config) -> bool:
    """Whether the deployment asks for strict decode coverage (`STRICT_COVERAGE_KEY`,
    default off)."""
    return _flag(vllm_config.additional_config, STRICT_COVERAGE_KEY)


def spin_guard(vllm_config) -> bool:
    """Whether the deployment asks for the bounded-spin guards (`SPIN_GUARD_KEY`,
    default off)."""
    return _flag(vllm_config.additional_config, SPIN_GUARD_KEY)


def decode_graph_rows(vllm_config, q: int) -> tuple[int, ...]:
    """Token rows of the FULL uniform decode graphs the runner captures for verify
    length `q`: `n * q` for each request count `n` of
    `decode_cudagraph_capture_request_sizes` the runner keeps (at most the requests
    its q-token batches have and the decode token budget,
    `decode_cudagraph_capture_shapes`). Without resolved request sizes, every
    capture size rounded up to whole q-token requests (`shapes.captured_rows`)."""
    from vllm.config.compilation import (
        decode_cudagraph_capture_max_tokens,
        decode_cudagraph_capture_shapes,
    )

    from ..shapes import captured_rows

    compilation = vllm_config.compilation_config
    requests = compilation.decode_cudagraph_capture_request_sizes
    if requests is None:
        sizes = tuple(compilation.cudagraph_capture_sizes or ())
        limit = vllm_config.scheduler_config.max_num_seqs * q
        top = compilation.max_cudagraph_capture_size or max(sizes, default=0)
        return captured_rows(sizes, q, min(limit, top))
    query_lens = vllm_config.get_decode_cudagraph_query_lens(q)
    caps = {length: n for length, n in query_lens.items() if length == q}
    shapes = decode_cudagraph_capture_shapes(
        requests, caps, decode_cudagraph_capture_max_tokens(compilation)
    )
    return tuple(
        sorted({n * length for n, length in shapes if n <= caps.get(length, n)})
    )


def specialized_decode_config(vllm_config) -> DecodeConfig | None:
    """The deployment's specialized decode settings, None for the stock decode.
    Raises when the specialized decode is requested for an unsupported deployment."""
    backend = specialized_decode_backend(vllm_config)
    if backend is None:
        return None
    # `sm107_specialized` names this backend explicitly; `latency_specialized`
    # (`--monokernel`) is the generic switch that selects it.
    if backend not in (SPECIALIZED, SM107_SPECIALIZED):
        raise ValueError(
            f"Supported decode_backend values are auto/{SPECIALIZED}/"
            f"{SM107_SPECIALIZED}"
        )
    reason = unsupported(vllm_config)
    if reason is not None:
        raise ValueError(f"Kimi K3 specialized decode does not support {reason}")
    spec = vllm_config.speculative_config
    if spec is not None:
        # The draft model loads after this target: build it as the specialized
        # drafter (its own module, ``drafter.model``).
        from ..drafter.model import register

        register()
    q = 1 + spec.num_speculative_tokens if spec is not None else 1
    import torch

    parallel = vllm_config.parallel_config
    sp = sp_topology(vllm_config)
    return DecodeConfig(
        max_context=vllm_config.model_config.max_model_len,
        dcp=vllm_config.parallel_config.decode_context_parallel_size,
        q=q,
        capture_sizes=tuple(
            vllm_config.compilation_config.cudagraph_capture_sizes or ()
        ),
        fi_kernels=dsa_fi_kernels(vllm_config),
        prims_ts_rows=prims_ts_rows(vllm_config),
        dsa=getattr(vllm_config.model_config.hf_text_config, "dsa_config", None)
        is not None,
        captured=decode_graph_rows(vllm_config, q),
        strict_coverage=strict_coverage(vllm_config),
        spin_guard=spin_guard(vllm_config),
        sequence_parallel=sp,
        dp=parallel.data_parallel_size,
        ep=(
            parallel.tensor_parallel_size * parallel.data_parallel_size
            if parallel.enable_expert_parallel
            else 1
        ),
        bf16_state=kda_dtypes(vllm_config)[1] == torch.bfloat16,
    )


def sp_layout(vllm_config) -> bool:
    """TP4 attention groups (one pipeline stage) over expert-parallel native MegaMoE
    without the MoE token shard: the stock K3 decoder's `use_sequence_parallel` at
    TP4 (`KimiDecoderLayer`). Its DCP is `sp_topology`'s."""
    parallel = vllm_config.parallel_config
    if not (
        parallel.tensor_parallel_size == 4
        and parallel.pipeline_parallel_size == 1
        and parallel.enable_expert_parallel
    ):
        return False
    from ...model import kimi_native_mega_moe, use_moe_token_shard

    return kimi_native_mega_moe(vllm_config) and not use_moe_token_shard(vllm_config)


def sp_topology(vllm_config) -> bool:
    """Whether the deployment is the sequence-parallel decode topology: the SP layout
    (`sp_layout`) at TP4 = DCP4 (the C768 decode role: SP DSA blocks over the DCP4
    DSA KV). Where it holds, the SP step (`runtime.sp_attention`) serves the
    TP-group decode instead of the hybrid step."""
    if not sp_layout(vllm_config):
        return False
    return vllm_config.parallel_config.decode_context_parallel_size == 4


# The most verify rows the SP decode captures (max_num_seqs x q).
SP_MAX_ROWS = 1024


def sp_row_step(q: int, tp: int) -> int:
    """The SP decode's captured rows are multiples of this: lcm(q, TP) (whole q-token
    requests that split evenly over the TP ranks)."""
    import math

    return math.lcm(q, tp)


def sp_unaligned(vllm_config, q: int, tp: int) -> str | None:
    """Why the deployment's FULL decode graphs do not suit the SP decode: it shards
    every captured R = B x q verify rows evenly over the TP ranks, so every R must
    be a multiple of `sp_row_step`, and the largest captured batch (max_num_seqs x
    q within the largest capture size) too. None when aligned."""
    compilation = vllm_config.compilation_config
    sizes = tuple(compilation.cudagraph_capture_sizes or ())
    seqs = vllm_config.scheduler_config.max_num_seqs
    rows = decode_graph_rows(vllm_config, q)
    step = sp_row_step(q, tp)
    bad = [r for r in rows if r % step]
    cap = compilation.max_cudagraph_capture_size or max(sizes, default=0)
    top = seqs * q
    if not bad and (top > cap or top % step == 0):
        return None
    hint = (
        f"capture sizes that are multiples of {step} rows and max_num_seqs a "
        f"multiple of {step // q}"
    )
    if bad:
        return (
            f"captured q{q} decode rows {bad[:6]}{' ...' if len(bad) > 6 else ''} "
            f"that do not split over TP{tp} (use {hint})"
        )
    return (
        f"max_num_seqs {seqs} x q{q} = {top} rows without an aligned FULL decode "
        f"graph (use {hint})"
    )


def sp_unsupported(vllm_config) -> str | None:
    """Why the SP topology (`sp_topology`) is not the decode role the SP step covers:
    Rubin, K3.1 DSA layers on a per-tensor FP8 KV cache under FlashInfer sparse's
    trtllm-gen kernel, a BF16 / FP32 conv and FP32 recurrent KDA state, DSpark q2..q8
    on aligned captured rows (`sp_unaligned`), at most `SP_MAX_ROWS` verify rows, and
    DCP = TP. The stock unfused reduce-scatter o_proj it also
    needs is a model policy, checked per layer at build (`sp_attention.sp_layer`)."""
    import torch

    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    parallel, spec = vllm_config.parallel_config, vllm_config.speculative_config
    cache = vllm_config.cache_config
    q = 1 + spec.num_speculative_tokens if spec is not None else 1
    fi_sparse = (
        vllm_config.attention_config.backend
        == AttentionBackendEnum.FLASHINFER_MLA_SPARSE
    )
    dsa = getattr(vllm_config.model_config.hf_text_config, "dsa_config", None)
    fp8 = cache.cache_dtype in ("fp8", "fp8_e4m3")
    checks = (
        (
            not current_platform.is_device_capability((10, 7)),
            "this GPU (Rubin SM107 only)",
        ),
        (dsa is None, "models without DSA layers (Kimi K3 MLA)"),
        (
            not fp8,
            "KV cache dtypes other than per-tensor fp8 (FlashInfer sparse trtllm-gen)",
        ),
        (not fi_sparse, "attention backends but FLASHINFER_MLA_SPARSE"),
        # The SP DSA core runs trtllm-gen; the stock steps must too (parity), also
        # under "auto", which picks prims_ts under DCP where it can run.
        (
            vllm_config.kernel_config.flashinfer_sparse_mla_kernel == "prims_ts"
            or (fi_sparse and fp8 and _stock_prims_ts(vllm_config)),
            "FlashInfer sparse's prims_ts kernel (trtllm-gen only; "
            "flashinfer_sparse_mla_kernel=trtllm)",
        ),
        (
            kda_dtypes(vllm_config)
            not in ((torch.bfloat16, torch.float32), (torch.float32, torch.float32)),
            "KDA cache dtypes other than a BF16 / FP32 conv state and an FP32 "
            "recurrent state",
        ),
        (
            spec is None
            or spec.method != "dspark"
            or not 1 <= spec.num_speculative_tokens <= 7,
            "speculation other than DSpark with 1..7 draft tokens (q2..q8)",
        ),
        (
            vllm_config.scheduler_config.max_num_seqs * q > SP_MAX_ROWS,
            f"more than {SP_MAX_ROWS} verify rows (max_num_seqs x q)",
        ),
        (
            parallel.decode_context_parallel_size != parallel.tensor_parallel_size,
            "decode context parallel other than TP",
        ),
    )
    reason = next((reason for failed, reason in checks if failed), None)
    if reason is None:
        reason = sp_unaligned(vllm_config, q, parallel.tensor_parallel_size)
    return None if reason is None else f"sequence parallelism on {reason}"


def _stock_prims_ts(vllm_config) -> bool:
    """Whether stock FLASHINFER_MLA_SPARSE resolves the per-tensor FP8 cache to
    prims_ts (`use_prims_ts`; "prims_ts" itself is refused before)."""
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import use_prims_ts

    return use_prims_ts(vllm_config, vllm_config.cache_config.cache_dtype)


def gqa_drafter(spec) -> bool:
    """Whether the deployment drafts with the GQA DSpark draft (`drafter.gqa`)."""
    draft = getattr(spec, "draft_model_config", None)
    architectures = getattr(draft, "architectures", None) or ()
    return getattr(spec, "method", None) == "dspark" and "Qwen3DSparkModel" in (
        architectures
    )


def dsa_fi_kernels(vllm_config) -> tuple[str, ...]:
    """The FlashInfer sparse MLA kernels of the DSA layers on a per-tensor FP8 or
    nvfp4_ds_mla cache (none for other models and caches)."""
    text = vllm_config.model_config.hf_text_config
    dtype = vllm_config.cache_config.cache_dtype
    if getattr(text, "dsa_config", None) is None or dtype not in FI_CACHE_DTYPES:
        return ()
    from ..cutedsl.dsa.attn_fi import fi_kernels

    # Honour the stock backend's pin (use_prims_ts): kernel_config
    # flashinfer_sparse_mla_kernel="trtllm" keeps trtllm-gen on a per-tensor FP8
    # cache even where FlashInfer (>= 0.7.6) plans prims_ts on SM107, as the frozen
    # build (FlashInfer 0.7.3: trtllm alone) ran.
    pin = vllm_config.kernel_config.flashinfer_sparse_mla_kernel
    if pin == "trtllm" and dtype != "nvfp4_ds_mla":
        kernels: tuple[str, ...] = ("trtllm",)
    else:
        kernels = fi_kernels(dtype)
    logger.info_once(
        "Kimi K3.1 DSA FlashInfer sparse MLA kernels %s "
        "(flashinfer_sparse_mla_kernel=%s)",
        kernels,
        pin,
        scope="local",
    )
    return kernels


def prims_ts_rows(vllm_config) -> tuple[int, ...]:
    """The prims_ts plans' row capacities: the deployment's CUDA graph sizes and the
    powers of two up to its widest call (FLASHINFER_MLA_SPARSE's buckets)."""
    if not dsa_fi_kernels(vllm_config):
        return ()
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        _prims_ts_row_buckets,
    )

    return _prims_ts_row_buckets(vllm_config)


def kda_dtypes(vllm_config):
    """(conv, recurrent) KDA state dtypes the deployment's cache config selects."""
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    cache = vllm_config.cache_config
    return MambaStateDtypeCalculator.kda_state_dtype(
        vllm_config.model_config.dtype,
        cache.mamba_cache_dtype,
        cache.mamba_ssm_cache_dtype,
    )


def online_linear_quantization(quant_args) -> bool:
    """Whether `quantization_config` quantizes linear layers online (a linear
    weight spec or per-layer targets): the decode reads the BF16 projection
    weights directly. An activation-only override (`moe.activation` for the
    MXFP4 experts) is fine."""
    if isinstance(quant_args, Mapping):
        linear = quant_args.get("linear")
        weight = linear.get("weight") if isinstance(linear, Mapping) else None
        if weight is None:
            weight = getattr(linear, "weight", None)
        return bool(quant_args.get("targets")) or weight is not None
    linear = getattr(quant_args, "linear", None)
    return bool(getattr(quant_args, "targets", None)) or (
        getattr(linear, "weight", None) is not None
    )


def unsupported(vllm_config) -> str | None:
    import torch

    kda_allowed = ((torch.bfloat16, torch.float32), (torch.float32, torch.float32))

    from vllm import envs
    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.config.kernel import gemm_comm_fusion_enabled
    from vllm.platforms import current_platform

    parallel, spec = vllm_config.parallel_config, vllm_config.speculative_config
    text = vllm_config.model_config.hf_text_config
    moe = tuple(
        getattr(text, name, None)
        for name in (
            "hidden_act",
            "activation_situ_beta",
            "activation_situ_linear_beta",
            "num_experts",
            "num_experts_per_token",
            "num_expert_group",
            "topk_group",
            "moe_router_activation_func",
        )
    )
    compilation = vllm_config.compilation_config
    graphs = compilation.cudagraph_mode
    # Kimi K3.1: sparse (DSA) MLA layers over the packed MLA and indexer caches,
    # fp8_ds_mla on FlashMLA sparse or per-tensor FP8 on FlashInfer sparse.
    dsa = getattr(text, "dsa_config", None) is not None
    tp1 = parallel.tensor_parallel_size == 1
    ep = parallel.enable_expert_parallel
    # The SP step (`sp_topology`: TP4 over expert-parallel native MegaMoE, DeepGEMM or
    # the SM107 one) replaces the hybrid step there; `sp_unsupported` narrows it.
    sp = sp_topology(vllm_config)
    checks = (
        (not current_platform.is_device_capability_family(100), "this GPU (SM100/103)"),
        (
            moe != ("situ", 4.0, 25.0, 896, 16, 1, 1, "sigmoid"),
            "MoE configs but the one-group sigmoid top-16 SiTU MoE of Kimi K3",
        ),
        (
            parallel.tensor_parallel_size not in ((1, 4, 8, 16) if ep else (1, 8, 16)),
            "TP other than 1/8/16 (1/4/8/16 with expert parallelism)",
        ),
        (
            online_linear_quantization(vllm_config.model_config.quantization_config),
            "online quantization of linear layers (quantization_config.targets or "
            "a linear weight spec; its projections read BF16 weights)",
        ),
        (parallel.pipeline_parallel_size != 1, "pipeline parallelism"),
        # Expert parallel: DEP (TP1 attention per DP rank: runtime.dep) or the hybrid
        # (TP-G attention groups, routed experts EP over every rank: runtime.hybrid),
        # both over MegaMoE; TP8 / TP16 without EP run their TP-sharded MoE providers.
        (
            ep and not tp1 and not dsa,
            "expert parallelism with TP > 1 without DSA layers (Kimi K3 MLA)",
        ),
        (
            ep
            and not tp1
            and not sp
            and vllm_config.kernel_config.moe_backend != "deep_gemm_mega_moe",
            "expert parallelism with TP > 1 on MoE backends other than MegaMoE",
        ),
        # The hybrid step all-reduces o_proj's full-row partial; the fused GEMM +
        # reduce-scatter o_proj returns a row shard instead.
        (
            ep
            and not tp1
            and not sp
            and gemm_comm_fusion_enabled(
                vllm_config.kernel_config.gemm_comm_fusion,
                all_reduce=False,
                model_default=envs.VLLM_ENABLE_GEMM_RS,
            ),
            "expert parallelism with TP > 1 under the GEMM + reduce-scatter o_proj",
        ),
        (
            parallel.tensor_parallel_size == 1 and not dsa,
            "TP1 (DEP) without DSA layers (Kimi K3 MLA)",
        ),
        (parallel.use_ubatching, "DBO"),
        (
            parallel.decode_context_parallel_size
            not in (1, parallel.tensor_parallel_size),
            "decode context parallel other than 1 or TP",
        ),
        (envs.VLLM_BATCH_INVARIANT, "batch invariance"),
        (vllm_config.model_config.enable_sleep_mode, "sleep mode"),
        (vllm_config.lora_config is not None, "LoRA"),
        # The decode loop runs in forward; a compiled forward would trace it.
        (compilation.mode == CompilationMode.STOCK_TORCH_COMPILE, "torch.compile"),
        # The loop runs only in FULL decode graphs; eager and PIECEWISE steps run stock.
        (
            graphs is None or graphs.decode_mode() != CUDAGraphMode.FULL,
            "deployments without FULL decode CUDA graphs (e.g. enforce-eager)",
        ),
        (
            spec is not None and spec.method != "dspark",
            "speculative methods but DSpark",
        ),
        # DraftDcp compiles each exact (n, k) at the eager warmup before capture.
        (
            spec is not None
            and spec.method == "dspark"
            and parallel.decode_context_parallel_size > 1
            and envs.VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME,
            (
                "DSpark with decode context parallelism without an eager warm-up "
                "before every CUDA graph capture "
                "(VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME unset)"
            ),
        ),
        (
            spec is not None and spec.enable_adaptive_verification,
            "adaptive verification",
        ),
        # The KDA cores (KdaSplit, KdaWide) keep an FP32 recurrent state and a BF16
        # or FP32 conv state in place (the taps are BF16 projection values: exact
        # in both).
        (
            kda_dtypes(vllm_config) not in kda_allowed,
            (
                "KDA cache dtypes other than a BF16 or FP32 conv state and an FP32 "
                "recurrent state (mamba cache dtype)"
            ),
        ),
        # The verify kernels take at most 8 tokens per request (KdaSplit's barriers).
        (
            spec is not None and spec.num_speculative_tokens > 7,
            "more than 7 speculative tokens",
        ),
        (
            spec is not None and envs.VLLM_KIMI_K3_AUX_ATTN_RES_STREAM,
            "the AttnRes aux stream",
        ),
        # The MLA cores read a per-tensor FP8 cache.
        (
            not dsa and vllm_config.cache_config.cache_dtype not in MLA_CACHE_DTYPES,
            "MLA layers on KV cache dtypes other than per-tensor fp8",
        ),
        # TP1: the split query writes FlashInfer's per-tensor FP8 query (96 heads).
        (
            tp1 and vllm_config.cache_config.cache_dtype not in FI_CACHE_DTYPES,
            "TP1 (DEP) on KV cache dtypes other than per-tensor fp8 or nvfp4_ds_mla",
        ),
        (
            dsa
            and vllm_config.cache_config.cache_dtype
            not in ("fp8_ds_mla", "fp8", "fp8_e4m3", "nvfp4_ds_mla"),
            (
                "DSA layers on KV cache dtypes other than fp8_ds_mla (FlashMLA "
                "sparse), per-tensor fp8 (FlashInfer sparse) or nvfp4_ds_mla "
                "(FlashInfer sparse prims_ts)"
            ),
        ),
    )
    reason = next((reason for failed, reason in checks if failed), None)
    if reason is None and dsa:
        reason = dsa_unsupported(vllm_config)
    if reason is None and sp:
        reason = sp_unsupported(vllm_config)
    if reason is None:
        reason = drafter_unsupported(vllm_config)
    return reason


# DSpark draft architectures the specialized decode builds its own drafters for
# (`drafter.model.register`): the MLA preview drafter and the GQA (release) drafter.
KIMI_DRAFTERS = ("K3DSparkModel", "Qwen3DSparkModel")


def drafter_unsupported(vllm_config) -> str | None:
    """Under strict coverage a DSpark draft must be one of `KIMI_DRAFTERS`: any
    other would draft every step on unspecialized stock modules."""
    spec = vllm_config.speculative_config
    draft = getattr(spec, "draft_model_config", None)
    if spec is None or spec.method != "dspark" or draft is None:
        return None
    architectures = tuple(draft.architectures or ())
    if strict_coverage(vllm_config) and not set(architectures) & set(KIMI_DRAFTERS):
        return (
            f"DSpark drafts {architectures} under {STRICT_COVERAGE_KEY} (the "
            f"specialized drafters: {', '.join(KIMI_DRAFTERS)}; any other would "
            "draft on stock modules)"
        )
    return None


def dsa_unsupported(vllm_config) -> str | None:
    """Why the K3.1 DSA layers' specialized kernels cannot run: the query and index
    fronts implement the K3.1 indexer (no indexer RoPE, LayerNorm keys; an FP8
    wq_index is refused when the layer is built), and on a FlashInfer sparse cache
    the per-batch kernel policy needs FlashInfer's prims_ts kernel."""
    dsa = vllm_config.model_config.hf_text_config.dsa_config
    if getattr(dsa, "index_rope_dim", 0) != 0:
        return "DSA indexer RoPE (index_rope_dim > 0)"
    if getattr(dsa, "index_k_norm_type", None) != "layernorm":
        return "DSA indexer keys normalized other than by LayerNorm"
    dtype = vllm_config.cache_config.cache_dtype
    if dtype in FI_CACHE_DTYPES:
        from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
            _prims_ts_unsupported_reason,
        )

        reason = _prims_ts_unsupported_reason(vllm_config, dtype)
        if reason is not None:
            return (
                f"DSA layers on a {dtype} cache without FlashInfer prims_ts: {reason}"
            )
    return None


# The per-tensor FP8 cache dtypes the MLA cores read; the DSA caches the FlashInfer
# sparse MLA kernels read.
MLA_CACHE_DTYPES = ("fp8", "fp8_e4m3")
FI_CACHE_DTYPES = ("fp8", "fp8_e4m3", "nvfp4_ds_mla")
