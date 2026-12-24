# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The switch of the GLM-5.4 specialized decode and its deployment refusals.

Structured after Mistral Large 4's specialized decode (RFC #60904)."""

from __future__ import annotations

from dataclasses import dataclass

from vllm.config import CompilationMode, VllmConfig

AUTO, SPECIALIZED = "auto", "latency_specialized"
TP_SIZES = (8,)
# The step widths served, and the rows of the attention launches (16 as 8 + 8). An
# FFN launch takes the whole step. Wider steps run vLLM's layers.
STEP_ROWS = (4, 8, 12, 16)
LAUNCH_ROWS = (4, 8, 12)
# `--additional-config` key, beside `decode_backend`: whether MoE slots run their FFN
# half as a launch too. Off by default; needs amd_kernels'
# moe.ffn_mxfp8_h6144_i256_e256_top8, from a separate amd-kernels change.
FFN_KEY = "decode_ffn_launch"
# Likewise: whether the later loop cycles' slots, which attend to two KV banks, run
# their attention half as a launch too.
DUAL_KEY = "decode_dual_attention_launch"


@dataclass(frozen=True)
class DecodeConfig:
    tp_size: int
    # Rows a request takes in a step: 1, or num_speculative_tokens + 1.
    q: int
    # Step rows the launches serve. Every other step runs vLLM's layers.
    widths: tuple[int, ...]
    # Rows of the attention launches; every width is a sum of these.
    launch_rows: tuple[int, ...] = LAUNCH_ROWS
    # MoE slots run their FFN half as a launch, of the whole step's rows.
    ffn: bool = False
    # The later loop cycles' slots run their attention half as a launch.
    dual: bool = False


def _refusals(config: VllmConfig) -> list[str]:
    """Default-deny: every deployment feature the kernels do not serve."""
    pc = config.parallel_config
    reasons: list[str] = []
    if pc.tensor_parallel_size not in TP_SIZES:
        reasons.append(f"requires tensor parallel size {TP_SIZES}")
    if pc.pipeline_parallel_size != 1:
        reasons.append("does not support pipeline parallelism")
    if pc.data_parallel_size != 1:
        reasons.append("does not support data parallelism")
    if pc.decode_context_parallel_size != 1 or pc.prefill_context_parallel_size != 1:
        reasons.append("does not support context parallelism")
    if pc.use_ubatching:
        reasons.append("does not support DBO or ubatching")
    if pc.enable_expert_parallel:
        reasons.append("does not support expert parallelism")
    if pc.enable_eplb:
        reasons.append("does not support EPLB")
    if config.lora_config is not None:
        reasons.append("does not support LoRA")
    if config.model_config.enable_sleep_mode:
        reasons.append("does not support sleep mode")
    if config.weight_transfer_config is not None:
        reasons.append("does not support weight transfer or updates")
    offload = config.offload_config
    if offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0:
        reasons.append("does not support model weight offloading")
    if config.compilation_config.mode == CompilationMode.STOCK_TORCH_COMPILE:
        reasons.append("does not support stock torch.compile")
    if getattr(config.aux_output_config, "enable_return_routed_experts", False):
        reasons.append("does not support routed-expert capture")
    spec = config.speculative_config
    if spec is not None:
        if spec.method != "mtp":
            reasons.append("supports only mtp speculative decoding")
        elif (spec.num_speculative_tokens or 0) + 1 > max(LAUNCH_ROWS):
            reasons.append(
                f"supports at most {max(LAUNCH_ROWS) - 1} speculative tokens"
            )
    return reasons


def _extra(config: VllmConfig) -> dict:
    extra = config.additional_config
    return extra if isinstance(extra, dict) else {}


def _backend(config: VllmConfig) -> str:
    if getattr(config.kernel_config, "monokernel", False):
        return SPECIALIZED
    return _extra(config).get("decode_backend", AUTO)


def _flag(config: VllmConfig, key: str) -> bool:
    value = _extra(config).get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean, got {value!r}")
    return value


def specialized_decode_config(config: VllmConfig) -> DecodeConfig | None:
    """The deployment's specialized decode, or None for vLLM's decode. Raises with
    every reason when it is requested for an unsupported deployment."""
    backend = _backend(config)
    if backend == AUTO:
        return None
    if backend != SPECIALIZED:
        raise ValueError(
            f"decode_backend must be '{AUTO}' or '{SPECIALIZED}', got {backend!r}"
        )
    reasons = _refusals(config)
    if reasons:
        raise ValueError(
            "GLM-5.4 specialized decode unsupported: " + "; ".join(reasons)
        )
    spec = config.speculative_config
    q = 1 if spec is None else spec.num_speculative_tokens + 1
    widths = tuple(w for w in STEP_ROWS if w % q == 0)
    if not widths:
        raise ValueError(
            f"GLM-5.4 specialized decode unsupported: {q} rows a request fill no "
            f"step of {STEP_ROWS} rows"
        )
    return DecodeConfig(
        tp_size=config.parallel_config.tensor_parallel_size,
        q=q,
        widths=widths,
        ffn=_flag(config, FFN_KEY),
        dual=_flag(config, DUAL_KEY),
    )


def capture_step_widths(config: DecodeConfig, vllm_config: VllmConfig) -> None:
    """Capture a decode graph of every served width within the configured range.
    vLLM's sizes have none of 12 rows, so three requests of 4 rows would be padded to
    a 16-row graph, which runs vLLM's layers. Call before the graph manager is built."""
    compilation = vllm_config.compilation_config
    requests = compilation.decode_cudagraph_capture_request_sizes
    tokens = compilation.cudagraph_capture_sizes
    if not requests or not tokens:
        return
    limit = min(vllm_config.scheduler_config.max_num_seqs, max(requests))
    added = {w // config.q for w in config.widths if w // config.q <= limit}
    compilation.decode_cudagraph_capture_request_sizes = sorted({*requests, *added})
    compilation.cudagraph_capture_sizes = sorted(
        {*tokens, *(n * config.q for n in added)}
    )
