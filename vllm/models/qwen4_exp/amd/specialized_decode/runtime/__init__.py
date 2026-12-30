# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.8-Flash-Next specialized decode at TP1 on MI355X and MI350P, enabled by
`--monokernel` (`KernelConfig.monokernel`), and the steps of Qwen4-35B-A3B from
`L.ONE_MIN_TOKENS` rows, on MI355X (`runtime.one`). The kernels are also built for
TP2 (`L.TPS`), which is refused at startup (`SERVED_TPS`).

`specialized_decode_config` runs in the model's `__init__`, before the
weights load. It returns None for the stock decode, and raises with every
reason from `unsupported` when `--monokernel` is set for a deployment the
kernels cannot serve (default-deny). Checks that need the loaded model run when
the executor is built (`decode.SpecializedDecode`), those that need the GDN
states at every KV cache bind (`decode.SpecializedDecode.bind_caches`). For
Qwen4-35B-A3B each of these logs its reasons instead, and its steps run as
without `runtime.one`: on `runtime.mono`, or vLLM's decode."""

from dataclasses import dataclass

from vllm.logger import init_logger
from vllm.models.qwen4_exp.amd.specialized_decode.runtime.mono import (
    MonoDecode,
    MonoDraft,
    build_specialized_decode,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L

__all__ = [
    "NAME",
    "SERVED_TPS",
    "DecodeConfig",
    "MonoDecode",
    "MonoDraft",
    "build_specialized_decode",
    "decode_widths",
    "piecewise_graphs_only",
    "serves_wide",
    "specialized_decode_config",
    "unsupported",
]

logger = init_logger(__name__)

NAME = "Qwen3.8-Flash-Next specialized decode (--monokernel)"

SERVED_TPS = (1,)
"""The tensor parallel sizes `--monokernel` serves: a subset of `L.TPS`, the
sizes the kernels are built for."""


@dataclass(frozen=True)
class DecodeConfig:
    """`widths`: the step widths (rows) the wide kernels are built for, the
    deployment's CUDA graph capture sizes in [MIN_TOKENS, `Shard.MAX_TOKENS`]
    at its TP; a step of another width runs vLLM's decode. Qwen4-35B-A3B: its
    FULL decode graphs from `L.ONE_MIN_TOKENS` rows."""

    widths: tuple[int, ...]
    model: str = L.FLASH_NEXT


def decode_widths(vllm_config) -> tuple[int, ...]:
    """The capture sizes the kernels are built for; () at a TP outside
    `L.TPS` (`unsupported` reports it)."""
    tp = vllm_config.parallel_config.tensor_parallel_size
    if tp not in L.TPS:
        return ()
    cap = L.shard(tp).MAX_TOKENS
    sizes = vllm_config.compilation_config.cudagraph_capture_sizes or ()
    return tuple(sorted(s for s in set(sizes) if L.MIN_TOKENS <= s <= cap))


def serves_wide(vllm_config) -> bool:
    """`--monokernel` runs the wide kernels: TP2, or TP1 of Qwen3.8-Flash-Next."""
    if vllm_config.parallel_config.tensor_parallel_size != 1:
        return True
    text = vllm_config.model_config.hf_text_config
    return getattr(text, "hidden_size", None) == L.MODELS[L.FLASH_NEXT].HIDDEN


def specialized_decode_config(vllm_config) -> DecodeConfig | None:
    """The deployment's specialized decode settings, None for the stock decode.
    Raises when `--monokernel` is set for an unsupported deployment, listing
    every reason."""
    if not vllm_config.kernel_config.monokernel:
        return None
    # TP1 of other model shapes is served by the Qwen4-35B monokernel
    # (`runtime.mono`), validated in `Qwen4ExpModel.__init__` via
    # `build_specialized_decode`, and its wider steps by `runtime.one`.
    if not serves_wide(vllm_config):
        return _one_config(vllm_config)
    reasons = unsupported(vllm_config)
    widths = decode_widths(vllm_config)
    tp = vllm_config.parallel_config.tensor_parallel_size
    if not widths and tp in SERVED_TPS:
        reasons.append(
            f"no CUDA graph capture size in {L.MIN_TOKENS}-{L.shard(tp).MAX_TOKENS} "
            f"at TP{tp}: the wide kernels serve FULL decode graphs of those widths"
        )
    if reasons:
        raise ValueError(
            f"{NAME} does not support: " + "; ".join(reasons) + " (without "
            "--monokernel, vLLM's decode runs)"
        )
    if piecewise_graphs_only(vllm_config):
        logger.warning(
            "%s: PIECEWISE-only CUDA graphs capture every decode step as stock; "
            "use FULL decode graphs",
            NAME,
        )
    return DecodeConfig(widths=widths)


def _one_config(vllm_config) -> DecodeConfig | None:
    """The settings of `runtime.one`; None, with every reason logged, for a
    deployment it cannot serve."""
    from vllm import envs

    model = L.QWEN4_35B
    if text_shapes(vllm_config.model_config.hf_text_config) != L.MODELS[model].SHAPES:
        return None  # `runtime.mono` refuses it
    cap = L.MODELS[model].MAX_TOKENS[1]
    sizes = vllm_config.compilation_config.decode_cudagraph_capture_request_sizes
    least = L.ONE_MIN_TOKENS
    widths = tuple(s for s in sorted(set(sizes or ())) if least <= s <= cap)
    reasons = unsupported(vllm_config, model)
    if piecewise_graphs_only(vllm_config):
        reasons.append("PIECEWISE-only CUDA graphs")
    elif len(widths) == 0:
        reasons.append(f"no FULL decode graph of {least}-{cap} requests")
    # a launch's first run loads its code and writes its table of pointers
    if envs.VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME:
        reasons.append(
            "graphs captured without a warm-up "
            "(VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=1)"
        )
    if reasons:
        logger.info(
            "--monokernel: %s steps from %d rows do not run the wide kernels: %s",
            model,
            least,
            "; ".join(reasons),
        )
        return None
    return DecodeConfig(widths, model)


def unsupported(vllm_config, model: str = L.FLASH_NEXT) -> list[str]:
    """Every reason this deployment cannot run the specialized decode of `model`
    (empty: it can). Config only: the loaded model is checked when the executor
    is built. Default-deny: every feature below is refused, the kernels serve
    none of them."""
    import torch

    from vllm import envs
    from vllm.config import CompilationMode
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateDtypeCalculator,
    )

    mc, pc, cc = (
        vllm_config.model_config,
        vllm_config.parallel_config,
        vllm_config.cache_config,
    )
    oc = vllm_config.offload_config
    tps = " or ".join(f"TP{tp}" for tp in SERVED_TPS)
    checks = (
        (
            pc.tensor_parallel_size not in SERVED_TPS,
            f"TP {pc.tensor_parallel_size} ({tps} only)",
        ),
        (pc.pipeline_parallel_size != 1, "pipeline parallelism"),
        (pc.data_parallel_size != 1, "data parallelism"),
        (pc.enable_expert_parallel, "expert parallelism"),
        (pc.enable_eplb, "EPLB"),
        (pc.decode_context_parallel_size != 1, "decode context parallelism"),
        (pc.prefill_context_parallel_size != 1, "prefill context parallelism"),
        # the kernels read one batch's attention metadata per step
        (pc.use_ubatching, "DBO (dual-batch overlap)"),
        # the kernels take and return every token row on every rank. HC SP
        # (--enable-hc-sp) passes: only vLLM's forward shards rows, a planned
        # step bypasses it and runs the PLE layer on every row (full_rows).
        # MoE SP runs the experts on each rank's own rows.
        (pc.use_sequence_parallel_moe, "MoE sequence parallelism"),
        (vllm_config.lora_config is not None, "LoRA"),
        (vllm_config.kv_transfer_config is not None, "KV transfer connectors"),
        (
            vllm_config.aux_output_config.enable_return_routed_experts,
            "routed-expert capture",
        ),
        # the kernels read the loaded weights in place
        (mc.enable_sleep_mode, "sleep mode"),
        (
            oc.uva.cpu_offload_gb > 0 or oc.prefetch.offload_group_size > 0,
            "CPU weight offload",
        ),
        (vllm_config.weight_transfer_config is not None, "weight updates"),
        # the GDN phase runs plain decode rows, one token a request
        (vllm_config.speculative_config is not None, "speculative decoding"),
        # The GDN phase reads and writes one state slot a request in place, the
        # slot `non_spec_state_indices_tensor` names. With GDN prefix caching that
        # is the slot of the request's current block: the GDN builder fills the
        # captured index buffer from `mamba_aligned_state_indices`, and the model
        # state copies every state to the new block's slot before the forward when
        # a request crosses a block boundary, leaving the old slot as the cached
        # prefix. A decode step then updates one slot in place, as without prefix
        # caching, so prefix caching needs no refusal here.
        (cc.use_replayssm, "ReplaySSM"),
        (
            MambaStateDtypeCalculator.gated_delta_net_state_dtype(
                mc.dtype,
                cc.mamba_cache_dtype,
                cc.mamba_ssm_cache_dtype,
                cc.use_replayssm,
            )
            != (torch.bfloat16, torch.float32),
            (
                "GDN cache dtypes other than a BF16 conv state and an FP32 "
                "recurrent state (mamba cache dtype)"
            ),
        ),
        # the MoE phase runs the shared expert as routed expert 512 (`one`: from
        # a copy of its own)
        (
            model == L.FLASH_NEXT
            and not envs.VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS,
            (
                "an unfused shared expert (set "
                "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1)"
            ),
        ),
        # plan() and the launches run in forward; a compiled forward would
        # trace them
        (
            vllm_config.compilation_config.mode == CompilationMode.STOCK_TORCH_COMPILE,
            "torch.compile (compilation mode STOCK_TORCH_COMPILE)",
        ),
        (envs.VLLM_BATCH_INVARIANT, "batch-invariant mode (VLLM_BATCH_INVARIANT=1)"),
    )
    reasons = [why for bad, why in checks if bad]
    text = mc.hf_text_config
    shapes = text_shapes(text)
    served = L.MODELS[model].SHAPES
    if shapes != served:
        reasons.append(
            f"model shapes {shapes} ({', '.join(L.SHAPE_NAMES)}; {model} is {served})"
        )
    if not getattr(text, "norm_topk_prob", True):
        reasons.append("router weights without top-k renormalization")
    gate = getattr(text, "output_gate_type", "sigmoid")
    if gate != "sigmoid":
        reasons.append(f"GDN output gate {gate!r} (sigmoid only)")
    layers = getattr(text, "num_hidden_layers", 0)
    if layers > L.MAX_LAYERS:
        reasons.append(f"{layers} decoder layers (at most {L.MAX_LAYERS})")
    return reasons + platform_reasons(pc.tensor_parallel_size)


def text_shapes(text) -> tuple:
    return tuple(getattr(text, name, None) for name in L.SHAPE_NAMES)


def platform_reasons(tp: int) -> list[str]:
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return ["this platform (ROCm only)"]
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return ["this GPU (gfx950 / MI355X or MI350P only)"]
    # every CTA of a launch must be resident, one a CU: a partitioned GPU
    # deadlocks
    cus = L.device_cus()
    if cus not in L.GRIDS:
        grids = " or ".join(str(n) for n in L.GRIDS)
        return [f"{cus} CUs (a partitioned GPU; the kernels need {grids})"]
    if cus < 256 and tp != 1:
        return [f"TP{tp} on {cus} CUs (TP1 only below 256 CUs)"]
    return []


def piecewise_graphs_only(vllm_config) -> bool:
    """Decode steps captured as PIECEWISE graphs only: plan() runs them stock."""
    from vllm.config import CUDAGraphMode

    mode = vllm_config.compilation_config.cudagraph_mode
    if mode is None or mode == CUDAGraphMode.NONE:
        return False
    return mode.decode_mode() != CUDAGraphMode.FULL
