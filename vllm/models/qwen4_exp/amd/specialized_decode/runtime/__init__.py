# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.8-Flash-Next specialized decode at TP1 on MI355X and MI350P, enabled by
`--monokernel` (`KernelConfig.monokernel`). The kernels are also built for TP2
(`L.TPS`), which is refused at startup (`SERVED_TPS`).

`specialized_decode_config` runs in the model's `__init__`, before the
weights load. It returns None for the stock decode, and raises with every
reason from `unsupported` when `--monokernel` is set for a deployment the
kernels cannot serve (default-deny). Checks that need the loaded model run when
the executor is built (`decode.SpecializedDecode`), those that need the GDN
states at every KV cache bind (`decode.SpecializedDecode.bind_caches`)."""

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
    at its TP (with MTP, the multiples of `q`); a step of another width runs
    vLLM's decode. `q`: the rows a request decodes a step, 1, or with MTP
    num_speculative_tokens + 1 (every planned step is then a verify step)."""

    widths: tuple[int, ...]
    q: int = 1


def decode_widths(vllm_config, q: int = 1) -> tuple[int, ...]:
    """The capture sizes the kernels are built for (with MTP, the multiples of
    `q`); () at a TP outside `L.TPS` (`unsupported` reports it)."""
    tp = vllm_config.parallel_config.tensor_parallel_size
    if tp not in L.TPS:
        return ()
    cap = L.shard(tp).MAX_TOKENS
    sizes = vllm_config.compilation_config.cudagraph_capture_sizes or ()
    return tuple(
        sorted(s for s in set(sizes) if L.MIN_TOKENS <= s <= cap and s % q == 0)
    )


def verify_rows(vllm_config) -> int:
    """Rows a request decodes a step: num_speculative_tokens + 1 with
    speculative decoding, else 1."""
    spec = vllm_config.speculative_config
    return 1 if spec is None else spec.num_speculative_tokens + 1


def serves_wide(vllm_config) -> bool:
    """`--monokernel` runs the wide kernels: TP2, or TP1 of Qwen3.8-Flash-Next."""
    if vllm_config.parallel_config.tensor_parallel_size != 1:
        return True
    text = vllm_config.model_config.hf_text_config
    return getattr(text, "hidden_size", None) == L.HIDDEN


def specialized_decode_config(vllm_config) -> DecodeConfig | None:
    """The deployment's specialized decode settings, None for the stock decode.
    Raises when `--monokernel` is set for an unsupported deployment, listing
    every reason."""
    if not vllm_config.kernel_config.monokernel:
        return None
    # TP1 of other model shapes is served by the Qwen4-35B monokernel
    # (`runtime.mono`), validated in `Qwen4ExpModel.__init__` via
    # `build_specialized_decode`.
    if not serves_wide(vllm_config):
        return None
    reasons = unsupported(vllm_config)
    q = verify_rows(vllm_config)
    widths = decode_widths(vllm_config, q)
    tp = vllm_config.parallel_config.tensor_parallel_size
    if not widths and tp in SERVED_TPS:
        reasons.append(
            f"no CUDA graph capture size in {L.MIN_TOKENS}-{L.shard(tp).MAX_TOKENS} "
            f"at TP{tp}"
            + (f" divisible by {q}" if q > 1 else "")
            + ": the wide kernels serve FULL decode graphs of those widths"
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
    return DecodeConfig(widths=widths, q=q)


def unsupported(vllm_config) -> list[str]:
    """Every reason this deployment cannot run the specialized decode (empty: it
    can). Config only: the loaded model is checked when the executor is built.
    Default-deny: every feature below is refused, the kernels serve none of
    them."""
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
    spec, oc = vllm_config.speculative_config, vllm_config.offload_config
    tps = " or ".join(f"TP{tp}" for tp in SERVED_TPS)
    tp = pc.tensor_parallel_size
    cap = L.shard(tp).MAX_TOKENS if tp in L.TPS else L.MAX_TOKENS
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
        # SimpleCPUOffloadConnector moves whole blocks between steps
        # (start_load_kv / wait_for_save), outside the forward the kernels replace;
        # other connectors hook vLLM's attention layers
        (
            vllm_config.kv_transfer_config is not None
            and vllm_config.kv_transfer_config.kv_connector
            != "SimpleCPUOffloadConnector",
            "KV transfer connectors other than SimpleCPUOffloadConnector",
        ),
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
        # a verify step runs whole uniform requests of num_speculative_tokens + 1
        # rows; the drafter reads the pre-mixer state the MTP method keeps
        (
            spec is not None and spec.method != "mtp",
            f"speculative decoding method {getattr(spec, 'method', None)!r} (MTP only)",
        ),
        (
            spec is not None and spec.num_speculative_tokens + 1 > cap,
            f"more than {cap - 1} speculative tokens at TP{tp}",
        ),
        (
            spec is not None and spec.enable_adaptive_verification,
            "adaptive verification",
        ),
        (
            spec is not None and spec.uses_dynamic_speculative_decoding(),
            "dynamic speculative decoding",
        ),
        # a verify step's GDN layers run vLLM's GDN core on AITER's Triton path
        (
            spec is not None and not gdn_aiter_triton_available(),
            "MTP without AITER's Triton GDN kernels",
        ),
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
        # the MoE phase runs the shared expert as routed expert 512
        (
            not envs.VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS,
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
    if shapes != L.SHAPES:
        reasons.append(
            f"model shapes {shapes} ({', '.join(L.SHAPE_NAMES)}; "
            f"Qwen3.8-Flash-Next is {L.SHAPES})"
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


def gdn_aiter_triton_available() -> bool:
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        GDN_AITER_TRITON_AVAILABLE,
    )

    return GDN_AITER_TRITON_AVAILABLE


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
