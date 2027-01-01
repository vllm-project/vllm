# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Side-effect-free configuration of the GLM-5.3-Flash specialized decode.

`specialized_decode_config` runs in the model's `__init__`, before the weights
load. It returns None unless `--monokernel` or
`decode_backend=latency_specialized` is set, and raises with every reason
when the deployment cannot run it. Checks that need the loaded weights run when the
executor is built (`guards.model_refusals`), those that need the KV caches when
they are bound (`decode.SpecializedDecode.prepare_kv`)."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.models.glm5next.amd.specialized_decode.mono.config import (
    FNUZ_FP8_MAX,
    FP8_MAX,
    KPOOL,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import POLL_STAGES

if TYPE_CHECKING:
    from vllm.config import VllmConfig

TP_SIZES = (2, 4, 8)
WIDTHS = (2, 4, 8)
# wider steps at these TP sizes are slower than vLLM's path
TP_MAX_WIDTH = {2: 4}
# step token counts the kernels take (a step pads up to the next width)
STEP_TOKENS = (1, 2, 4, 8)
# whole-layer launches take at most this many rows
MAX_ROWS = 8
# one persistent launch: 256 CTAs, every one resident
GRID = 256
_SPLIT_NUMERICS = (
    "split-attention partial sums stored in bf16 before the merge",
    (
        "a 2048-token selection a tail overflows drops the last positions of its "
        "lowest-scored pool (vLLM: the last of its top-k order)"
    ),
)
NUMERICS = (
    "expert inputs quantized to MXFP8 (vLLM: MXFP4)",
    "attention TP reduce summed in BF16 inside the launch",
    "KDA conv taps, L2 norms, gates and recurrence in FP32, as vLLM's kernels",
    "sparse-attention FP8 projections on bf16 activations (vLLM: FP8 per 128)",
    "W_UK / W_UV in bf16 from kv_b_proj (vLLM: AITER FP4 / FP8 BMM)",
    *_SPLIT_NUMERICS,
    (
        "an e4m3 KV cache is read back to bf16 for the attention (vLLM: fp8 query "
        "and fp8 MFMA)"
    ),
)
NUMERICS_GFX942 = (
    "attention TP reduce summed in BF16 inside the launch",
    "mHC mix projections read the residual after its bf16 rounding (vLLM: before it)",
    "KDA conv taps, L2 norms, gates and recurrence in FP32, as vLLM's kernels",
    *_SPLIT_NUMERICS,
)
# bf16, or e4m3 over a per-tensor scale as vLLM's ROCm sparse MLA stores it
KV_DTYPES = ("auto", "bfloat16", "fp8", "fp8_e4m3")
GEOMETRY = {
    "hidden_size": 4096,
    "n_routed_experts": 288,
    "num_experts_per_tok": 8,
    "n_shared_experts": 1,
    "moe_intermediate_size": 2048,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "swiglu_limit": 10.0,
    "routed_scaling_factor": 2.5,
    "scoring_func": "sigmoid",
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "mhc": True,
    "linear_num_heads": 64,
    "linear_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "linear_lower_bound": -5.0,
}


@dataclass(frozen=True)
class Arch:
    """What the kernels serve on one GPU architecture."""

    tp_sizes: tuple[int, ...]
    widths: tuple[int, ...]
    tokens: tuple[int, ...]
    kv_dtypes: tuple[str, ...]
    checkpoint: str
    # routed-expert storage the kernels read: "mxfp4" or "fp8_block"
    experts: str
    fp8_max: float
    fp8_projections: bool
    numerics: tuple[str, ...] = NUMERICS
    # a narrow step reads a kernel layer's output in place (else copies it)
    pad_in_place: bool = False
    # MTP verify steps (a request's token and its drafts) the kernels take: the
    # requests of a step (none: MTP is refused), the draft counts the launches are
    # built for (None: any that fits) and the rows of the widest launch
    verify_requests: tuple[int, ...] = ()
    verify_drafts: tuple[int, ...] | None = None
    verify_rows: int = MAX_ROWS
    # those verify steps are served beside vLLM's breakable CUDA graphs (whose
    # steps run vLLM's layers)
    verify_breakable: bool = False


ARCHS = {
    "gfx950": Arch(
        tp_sizes=TP_SIZES,
        widths=WIDTHS,
        tokens=STEP_TOKENS,
        kv_dtypes=KV_DTYPES,
        checkpoint="amd/GLM-5.3-Flash-Quark-MXFP4",
        experts="mxfp4",
        fp8_max=FP8_MAX,
        fp8_projections=True,
        verify_requests=STEP_TOKENS,
    ),
    "gfx942": Arch(
        tp_sizes=(4,),
        widths=(2, 4),
        tokens=(1, 2, 4),
        kv_dtypes=("auto", "bfloat16"),
        checkpoint="zai-org/GLM-5.3-Flash",
        experts="fp8_block",
        fp8_max=FNUZ_FP8_MAX,
        fp8_projections=False,
        numerics=NUMERICS_GFX942,
        pad_in_place=True,
        verify_requests=(1, 2, 3),
        verify_drafts=(5,),
        verify_rows=18,
        verify_breakable=True,
    ),
}


def device_arch() -> str | None:
    """This GPU's `ARCHS` key; None off ROCm or on another GPU."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return None
    from vllm.platforms.rocm import on_gfx942, on_gfx950

    if on_gfx950():
        return "gfx950"
    return "gfx942" if on_gfx942() else None


def arch_spec() -> Arch:
    """This GPU's row (gfx950's off ROCm, where the platform is refused)."""
    return ARCHS[device_arch() or "gfx950"]


class Feature(enum.Enum):
    """A deployment feature the specialized decode does not support (refused when
    in use)."""

    PIPELINE_PARALLEL = "pipeline parallel"
    DATA_PARALLEL = "data parallel"
    EXPERT_PARALLEL = "expert parallel"
    EPLB = "EPLB"
    DECODE_CONTEXT_PARALLEL = "decode context parallel"
    PREFILL_CONTEXT_PARALLEL = "prefill context parallel"
    LORA = "LoRA"
    KV_CONNECTOR = "KV transfer connector"
    ROUTED_EXPERT_CAPTURE = "routed-expert capture"
    SPECULATIVE_DECODING = "speculative decoding other than MTP"
    SLEEP_MODE = "sleep mode"
    CPU_WEIGHT_OFFLOAD = "CPU weight offload"
    WEIGHT_UPDATES = "weight updates"
    PROMPT_EMBEDS = "prompt embeds"
    ONLINE_QUANTIZATION = "online quantization (--quantization-config)"


@dataclass(frozen=True)
class DecodeConfig:
    """The deployment's specialized decode: built launch widths (rows), the step
    token counts that run the kernels, and the rows a request owns (1, or with MTP
    a verify step's token and its drafts)."""

    tp_size: int
    vllm_config: VllmConfig = field(repr=False, compare=False)
    widths: tuple[int, ...] = WIDTHS
    tokens: tuple[int, ...] = STEP_TOKENS
    tpr: int = 1
    # a kernel wait expires (and the engine fail-stops) only when a peer is this
    # late: a rank seconds behind (a host stall) is waited out, as vLLM's own
    # collectives do, and a stalled peer still stops the engine inside vLLM's
    # execute timeout
    poll_timeout_us: int = 60_000_000
    numerics: tuple[str, ...] = NUMERICS

    def width_for(self, tokens: int) -> int | None:
        return next((w for w in sorted(self.widths) if w >= tokens), None)


def mtp_tokens(vllm_config: VllmConfig) -> int:
    """Rows a request in a verify step: its token and its MTP drafts (1 without)."""
    sc = vllm_config.speculative_config
    if sc is None or getattr(sc, "method", None) != "mtp":
        return 1
    return 1 + sc.num_speculative_tokens


def tail_ring(tpr: int) -> int:
    """The kpool tail ring vLLM sizes for `tpr - 1` drafts (`Glm5NextTailCache`)."""
    span = -(-(KPOOL + tpr - 1) // KPOOL)
    return KPOOL * (1 << (span - 1).bit_length())


def step_tokens(vllm_config: VllmConfig) -> tuple[int, ...]:
    """The step token counts the kernels take: the arch's decode steps, or with MTP
    its whole verify steps of at most the widest launch's rows and the TP size's
    cap (none on an arch that builds no verify steps, or none for these drafts)."""
    arch = arch_spec()
    t = mtp_tokens(vllm_config)
    if t == 1:
        return arch.tokens
    if arch.verify_drafts is not None and t - 1 not in arch.verify_drafts:
        return ()
    tp = vllm_config.parallel_config.tensor_parallel_size
    cap = min(TP_MAX_WIDTH.get(tp, arch.verify_rows), arch.verify_rows)
    return tuple(r * t for r in arch.verify_requests if r * t <= cap)


def speculative_reasons(vllm_config: VllmConfig) -> list[str]:
    """MTP runs as uniform verify steps where the arch builds them; anything else
    speculative is refused."""
    sc = vllm_config.speculative_config
    if sc is None or getattr(sc, "method", None) != "mtp":
        return []
    arch, tpr = arch_spec(), mtp_tokens(vllm_config)
    reasons = []
    if not arch.verify_requests:
        reasons.append(f"MTP verify steps on {device_arch()}")
    elif arch.verify_drafts is not None and tpr - 1 not in arch.verify_drafts:
        built = " or ".join(map(str, arch.verify_drafts))
        reasons.append(
            f"MTP with {tpr - 1} drafts on {device_arch()} (its launches are built "
            f"for {built})"
        )
    elif not step_tokens(vllm_config):
        reasons.append(
            f"MTP with {sc.num_speculative_tokens} drafts: one request's verify step "
            "is wider than the kernel's rows at this TP size"
        )
    if getattr(sc, "enable_adaptive_verification", False):
        reasons.append("adaptive verification (non-uniform verify steps)")
    dynamic = getattr(sc, "uses_dynamic_speculative_decoding", None)
    if callable(dynamic) and dynamic():
        reasons.append("dynamic speculative decoding")
    if getattr(vllm_config.cache_config, "use_kda_recoverssm", False):
        reasons.append("KDA RecoverSSM (needs the per-draft state slots)")
    return reasons


def kernel_layers(hf: Any) -> list[int]:
    """The MoE layers, except the last (its mHC post contracts the streams)."""
    types = getattr(hf, "mlp_layer_types", None) or []
    last = hf.num_hidden_layers - 1
    return [i for i, t in enumerate(types[:last]) if t == "sparse"]


def is_kda(layer: Any) -> bool:
    return getattr(layer, "layer_kind", None) == "kda"


def is_dsa(layer: Any) -> bool:
    return getattr(layer, "layer_kind", None) == "mla"


def features_in_use(vllm_config: VllmConfig) -> list[Feature]:
    pc = vllm_config.parallel_config
    mc = vllm_config.model_config
    offload = vllm_config.offload_config
    used = {
        Feature.PIPELINE_PARALLEL: pc.pipeline_parallel_size > 1,
        Feature.DATA_PARALLEL: pc.data_parallel_size > 1,
        Feature.EXPERT_PARALLEL: pc.enable_expert_parallel,
        Feature.EPLB: pc.enable_eplb,
        Feature.DECODE_CONTEXT_PARALLEL: pc.decode_context_parallel_size > 1,
        Feature.PREFILL_CONTEXT_PARALLEL: pc.prefill_context_parallel_size > 1,
        Feature.LORA: vllm_config.lora_config is not None,
        Feature.KV_CONNECTOR: vllm_config.kv_transfer_config is not None,
        Feature.ROUTED_EXPERT_CAPTURE: (
            vllm_config.aux_output_config.enable_return_routed_experts
        ),
        Feature.SPECULATIVE_DECODING: (
            vllm_config.speculative_config is not None
            and getattr(vllm_config.speculative_config, "method", None) != "mtp"
        ),
        Feature.SLEEP_MODE: mc.enable_sleep_mode,
        Feature.CPU_WEIGHT_OFFLOAD: (
            offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0
        ),
        Feature.WEIGHT_UPDATES: vllm_config.weight_transfer_config is not None,
        Feature.PROMPT_EMBEDS: mc.enable_prompt_embeds,
        # The KDA decode reads its projection weights directly as BF16.
        Feature.ONLINE_QUANTIZATION: getattr(
            vllm_config.quant_config, "online_quantization_config", None
        )
        is not None,
    }
    return [f for f, on in used.items() if on]


def group_dcp_reasons(vllm_config: VllmConfig) -> list[str]:
    """DCP of single parallelism groups (`-dcp.indexer N`), which leaves the
    model-wide size at 1: the kernels read every KV cache unsharded."""
    pc = vllm_config.parallel_config
    if pc.decode_context_parallel_size > 1:
        return []
    groups = pc.decode_context_parallel_group_sizes
    sharded = {g.rpartition(".")[2]: n for g, n in groups.items() if n > 1}
    return [
        f"decode context parallel of the {name} group (-dcp.{name} {n})"
        for name, n in sharded.items()
    ]


def graph_reasons(
    vllm_config: VllmConfig, tokens: tuple[int, ...], tpr: int = 1
) -> list[str]:
    """Graph modes and capture sizes the decision cannot be baked into (verify
    steps: vLLM rounds decode graphs up to whole requests itself)."""
    from vllm import envs
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    cc = vllm_config.compilation_config
    reasons = []
    if cc.mode == CompilationMode.STOCK_TORCH_COMPILE:
        reasons.append("stock torch.compile")
    mode = cc.cudagraph_mode
    if mode is not None and mode != CUDAGraphMode.NONE:
        if mode.decode_mode() == CUDAGraphMode.PIECEWISE:
            reasons.append(
                "piecewise-only CUDA graphs carry no attention metadata "
                "(use FULL_AND_PIECEWISE, FULL_DECODE_ONLY or FULL)"
            )
        bad = [
            s
            for s in cc.cudagraph_capture_sizes or ()
            if tpr == 1 and s <= max(tokens) and s not in tokens
        ]
        if bad:
            reasons.append(
                f"CUDA graph capture sizes {bad} are not kernel step sizes "
                f"{sorted(tokens)}"
            )
    if envs.VLLM_USE_BREAKABLE_CUDAGRAPH and not (
        tpr > 1 and arch_spec().verify_breakable
    ):
        reasons.append("breakable CUDA graphs")
    return reasons


def refusal_reasons(vllm_config: VllmConfig) -> list[str]:
    """Every reason this deployment cannot run the specialized decode (empty: it
    can). Config only: the loaded weights are checked when the executor is built."""
    from vllm import envs
    from vllm.platforms import current_platform

    hf = vllm_config.model_config.hf_text_config
    reasons = []
    name = device_arch()
    arch = arch_spec()
    if not current_platform.is_rocm():
        reasons.append("needs ROCm")
    elif name is None:
        reasons.append("needs a gfx950 or gfx942 GPU")
    reasons += [f.value for f in features_in_use(vllm_config)]
    reasons += group_dcp_reasons(vllm_config)
    reasons += speculative_reasons(vllm_config)
    tokens = step_tokens(vllm_config)
    if tokens:
        reasons += graph_reasons(vllm_config, tokens, mtp_tokens(vllm_config))
    if getattr(hf, "model_type", None) != "glm5_next_text":
        reasons.append("needs glm5_next")
    else:
        for key, want in GEOMETRY.items():
            if getattr(hf, key, None) != want:
                reasons.append(f"needs {key} {want}, got {getattr(hf, key, None)}")
    if vllm_config.parallel_config.tensor_parallel_size not in arch.tp_sizes:
        *head, last = map(str, arch.tp_sizes)
        sizes = f"{', '.join(head)} or {last}" if head else last
        reasons.append(f"needs tensor parallel size {sizes}")
    if vllm_config.parallel_config.use_sequence_parallel_moe:
        reasons.append("sequence-parallel MoE")
    if vllm_config.cache_config.cache_dtype not in arch.kv_dtypes:
        kv = "bf16 or e4m3" if "fp8_e4m3" in arch.kv_dtypes else "bf16"
        reasons.append(f"{vllm_config.cache_config.cache_dtype} KV cache (needs {kv})")
    ssm = getattr(vllm_config.cache_config, "mamba_ssm_cache_dtype", "auto")
    if ssm not in ("auto", "float32"):
        reasons.append(f"{ssm} KDA recurrent state (needs float32)")
    if arch.experts == "fp8_block" and envs.VLLM_FP8_MOE_REQUANT.lower() != "none":
        reasons.append(
            f"reads the block-FP8 routed experts in place on {name} "
            "(VLLM_FP8_MOE_REQUANT must be none)"
        )
    return reasons


def specialized_decode_config(vllm_config: VllmConfig) -> DecodeConfig | None:
    """The deployment's specialized decode, None unless it is requested
    (`--monokernel` or `decode_backend=latency_specialized`). Raises when it is
    requested for a deployment it cannot serve, listing every reason.
    `VllmConfig` sets `kernel_config.monokernel` for either one; `auto` and `stock`
    are off on ROCm."""
    extra = vllm_config.additional_config
    backend = extra.get("decode_backend") if isinstance(extra, dict) else None
    if backend not in (None, "auto", "stock", "latency_specialized"):
        raise ValueError(
            "decode_backend must be 'auto', 'stock' or 'latency_specialized', "
            f"got {backend!r}"
        )
    if not vllm_config.kernel_config.monokernel:
        return None
    reasons = refusal_reasons(vllm_config)
    if reasons:
        raise ValueError(
            "--monokernel cannot run the GLM-5.3-Flash specialized decode: "
            + "; ".join(reasons)
            + "."
        )
    arch = arch_spec()
    tpr = mtp_tokens(vllm_config)
    widths, tokens = arch.widths, arch.tokens
    if tpr > 1:
        # a verify step is whole requests: its widths are its token counts
        widths = tokens = step_tokens(vllm_config)
    return DecodeConfig(
        tp_size=vllm_config.parallel_config.tensor_parallel_size,
        vllm_config=vllm_config,
        widths=widths,
        tokens=tokens,
        tpr=tpr,
        numerics=arch.numerics,
    )


# the kernels' poll stages, in the order of the error words
STAGES = POLL_STAGES
