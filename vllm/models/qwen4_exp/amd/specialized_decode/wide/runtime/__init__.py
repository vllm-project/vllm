# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.8-Flash-Next specialized decode (`--monokernel`) at TP1 on MI355X and
MI350P, and of Qwen4-35B-A3B without MTP on MI355X (`one`).
The kernels also build for TP2 (`L.TPS`), which is refused (`SERVED_TPS`).

`specialized_decode_config` runs before the weights load and raises with every
reason from `unsupported`. What needs the loaded model is checked in
`decode.SpecializedDecode`, what needs the GDN states in its `bind_caches`. For
Qwen4-35B-A3B each of these logs its reasons instead, and the steps run as without
`one`: on `specialized_decode.runtime`'s launches, which are dropped where it runs,
or vLLM's decode."""

from dataclasses import dataclass

from vllm.logger import init_logger
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L

__all__ = [
    "NAME",
    "SERVED_TPS",
    "DecodeConfig",
    "decode_widths",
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
    deployment's decode CUDA graph sizes in [MIN_TOKENS, `Shard.MAX_TOKENS`]
    at its TP; a step of another width runs vLLM's decode."""

    widths: tuple[int, ...]
    model: str = L.FLASH_NEXT


def decode_widths(vllm_config, model: str = L.FLASH_NEXT) -> tuple[int, ...]:
    """The capture sizes the kernels of `model` are built for; () at a TP they are not
    built for (`unsupported` reports it)."""
    tp = vllm_config.parallel_config.tensor_parallel_size
    if tp not in L.MODELS[model].MAX_TOKENS:
        return ()
    cap = L.shard(tp, model).MAX_TOKENS
    sizes = vllm_config.compilation_config.decode_cudagraph_capture_request_sizes or ()
    return tuple(sorted(s for s in set(sizes) if L.MIN_TOKENS <= s <= cap))


def serves_wide(vllm_config) -> bool:
    """`--monokernel` runs the wide kernels (Qwen3.8-Flash-Next), not the
    Qwen4-35B ones (`specialized_decode.runtime`)."""
    text = vllm_config.model_config.hf_text_config
    return getattr(text, "hidden_size", None) == L.MODELS[L.FLASH_NEXT].HIDDEN


def specialized_decode_config(vllm_config) -> DecodeConfig | None:
    """The deployment's specialized decode settings, None for the stock decode.
    Raises when `--monokernel` is set for an unsupported deployment, listing
    every reason."""
    if not vllm_config.kernel_config.monokernel:
        return None
    if not serves_wide(vllm_config):
        return _one_config(vllm_config)
    reasons = unsupported(vllm_config)
    widths = decode_widths(vllm_config)
    tp = vllm_config.parallel_config.tensor_parallel_size
    if not widths and tp in SERVED_TPS:
        reasons.append(
            f"no decode CUDA graph size in {L.MIN_TOKENS}-{L.shard(tp).MAX_TOKENS} "
            f"at TP{tp}: the wide kernels serve FULL decode graphs of those widths"
        )
    if reasons:
        raise ValueError(
            f"{NAME} does not support: " + "; ".join(reasons) + " (without "
            "--monokernel, vLLM's decode runs)"
        )
    return DecodeConfig(widths=widths)


def _one_config(vllm_config) -> DecodeConfig | None:
    """The settings of `one`; None, with every reason logged, for a
    deployment it cannot serve."""
    from vllm import envs
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    model = L.QWEN4_35B
    if text_shapes(vllm_config.model_config.hf_text_config) != L.MODELS[model].SHAPES:
        return None  # `specialized_decode.runtime` refuses it
    widths = decode_widths(vllm_config, model)
    reasons = unsupported(vllm_config, model)
    tp = vllm_config.parallel_config.tensor_parallel_size
    if not widths and tp in SERVED_TPS and full_decode_graphs(vllm_config):
        cap = L.shard(1, model).MAX_TOKENS
        reasons.append(f"no decode CUDA graph size in {L.MIN_TOKENS}-{cap}")
    # known here, so that the launches of `specialized_decode.runtime`, which take
    # this layout, are kept (`cache_reasons` runs after they are dropped)
    if is_conv_state_dim_first():
        reasons.append("conv states stored dim-first (VLLM_SSM_CONV_STATE_LAYOUT=DS)")
    # a launch's first run loads its code and writes its table of pointers
    if envs.VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME:
        reasons.append(
            "graphs captured without a warm-up "
            "(VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=1)"
        )
    if reasons:
        logger.info(
            "--monokernel: %s steps do not run the wide kernels: %s",
            model,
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
        # vLLM ignores --enable-hc-sp at TP1, so only MoE SP is refused
        (pc.use_sequence_parallel_moe, "MoE sequence parallelism"),
        (vllm_config.lora_config is not None, "LoRA"),
        (vllm_config.kv_transfer_config is not None, "KV transfer connectors"),
        (
            vllm_config.aux_output_config.enable_return_routed_experts,
            "routed-expert capture",
        ),
        # the kernels do not return the layers' hidden states
        (
            bool(vllm_config.aux_output_config.intermediate_hidden_state_layers),
            "intermediate hidden states (nonnegative hidden_state_layer_ids)",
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
        # GDN prefix caching needs no refusal: vLLM copies the state to a new block's
        # slot before the forward, and a step updates that one slot in place.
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
        (
            not full_decode_graphs(vllm_config),
            "decode without FULL CUDA graphs (cudagraph_mode NONE or PIECEWISE)",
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
    if getattr(text, "linear_allow_neg_eigval", False):
        reasons.append("a scaled GDN beta (linear_allow_neg_eigval)")
    layers = getattr(text, "num_hidden_layers", 0)
    if layers > L.MAX_LAYERS:
        reasons.append(f"{layers} decoder layers (at most {L.MAX_LAYERS})")
    return reasons + platform_reasons(pc.tensor_parallel_size)


def text_shapes(text) -> tuple:
    return tuple(getattr(text, name, None) for name in L.SHAPE_NAMES)


def platform_reasons(tp: int) -> list[str]:
    from vllm.platforms.rocm import get_cdna_version

    if get_cdna_version() != 4:
        return ["this GPU (gfx950 / MI355X or MI350P only)"]
    # a launch keeps one CTA resident on each CU of its grid: with fewer CUs its
    # barriers would never complete
    cus = L.device_cus()
    if cus not in L.GRIDS:
        grids = " or ".join(str(n) for n in L.GRIDS)
        return [f"{cus} CUs (the kernels need {grids})"]
    if cus < 256 and tp != 1:
        return [f"TP{tp} on {cus} CUs (TP1 only below 256 CUs)"]
    return []


def full_decode_graphs(vllm_config) -> bool:
    """Decode steps run as FULL graphs, or the mode is not resolved yet."""
    from vllm.config import CUDAGraphMode

    # plain FULL, whose graphs also replay prefills, passes here but is never
    # captured: GDN attention supports UNIFORM_BATCH only, so vLLM resolves it to
    # FULL_AND_PIECEWISE or FULL_DECODE_ONLY
    mode = vllm_config.compilation_config.cudagraph_mode
    return mode is None or mode.decode_mode() == CUDAGraphMode.FULL
