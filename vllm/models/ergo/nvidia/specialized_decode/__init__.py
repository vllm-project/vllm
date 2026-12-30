# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo specialized decode: a decode executor over the stock backbone for
uniform decode steps, every request verifying `1 + num_speculative_tokens`
tokens (9 with the released DSpark draft), enabled by
`additional_config={"decode_backend": "latency_specialized"}`. A captured
decode graph runs specialized when every kernel takes its rows."""

from dataclasses import dataclass

from .. import ERGO_CONFIG

TP_SIZES = (8,)


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    tp: int
    tokens_per_request: int
    # Tokens of the uniform decode graphs the runner captures.
    captured_token_counts: tuple[int, ...]
    # The experts are TP-sharded (no EP) instead of placed one rank each.
    tp_experts: bool

    def specialized_token_counts(self, use_persistent_moe: bool) -> tuple[int, ...]:
        """Select the graph limit once we know which experts were loaded."""
        if use_persistent_moe:
            # At 360 rows, padding can erase the gain over regular TP8.
            max_tokens = 324
        elif self.tp_experts:
            max_tokens = 128  # The largest size measured with FlashInfer's experts.
        else:
            max_tokens = 64  # EP lost to the regular decode above 64.
        counts = tuple(n for n in self.captured_token_counts if n <= max_tokens)
        if not counts:
            raise ValueError(
                f"Ergo specialized decode needs a captured decode graph of at most "
                f"{max_tokens} tokens (requests * {self.tokens_per_request} tokens), "
                f"captured token counts: {self.captured_token_counts}"
            )
        return counts


# KV connectors whose per-layer hooks on the attention op are no-ops: they
# transfer whole steps outside the model forward.
STEP_LEVEL_KV_CONNECTORS = (
    "NixlConnector",
    "NixlPullConnector",
    "NixlPushConnector",
    "MooncakeStoreConnector",
    "DecodeBenchConnector",
)


def per_layer_kv_transfer(vllm_config) -> bool:
    """Whether a KV connector may need the attention op's per-layer hooks,
    which a path that bypasses the op would skip. Only connectors known to be
    step-level (alone or combined) are exempt."""
    kv = vllm_config.kv_transfer_config
    if kv is None or not kv.is_kv_transfer_instance:
        return False
    connectors = [(kv.kv_connector, kv.kv_connector_module_path)]
    if connectors == [("MultiConnector", None)]:
        children = kv.kv_connector_extra_config.get("connectors", [])
        connectors = [
            (c.get("kv_connector"), c.get("kv_connector_module_path")) for c in children
        ] or connectors
    # A class from an external module may share a built-in connector's name.
    return any(
        module or name not in STEP_LEVEL_KV_CONNECTORS for name, module in connectors
    )


def decode_backend(vllm_config) -> str:
    """The requested `decode_backend` (`additional_config`), "auto" if unset."""
    extra = vllm_config.additional_config
    return extra.get("decode_backend", "auto") if isinstance(extra, dict) else "auto"


def specialized_decode_config(vllm_config) -> DecodeConfig | None:
    """The deployment's specialized decode settings, None for the stock decode.
    Raises when the specialized decode is requested for an unsupported
    deployment."""
    backend = decode_backend(vllm_config)
    if backend == "auto":
        return None
    if backend != "latency_specialized":
        raise ValueError("Supported decode_backend values are auto/latency_specialized")
    reason = unsupported(vllm_config)
    if reason is not None:
        raise ValueError(f"Ergo specialized decode does not support {reason}")
    spec = vllm_config.speculative_config
    if spec is not None and spec.method == "dspark":
        # The draft loads after this target: build it as the specialized GQA
        # DSpark drafter.
        from .drafter import register

        register()
    from vllm.config.compilation import (
        decode_cudagraph_capture_max_tokens,
        decode_cudagraph_capture_shapes,
    )

    tokens_per_request = 1 + (spec.num_speculative_tokens if spec is not None else 0)
    compilation = vllm_config.compilation_config
    # The uniform decode graphs the runner captures, from its own helper.
    shapes = decode_cudagraph_capture_shapes(
        compilation.decode_cudagraph_capture_request_sizes or (),
        vllm_config.get_decode_cudagraph_query_lens(tokens_per_request),
        decode_cudagraph_capture_max_tokens(compilation),
    )
    parallel = vllm_config.parallel_config
    return DecodeConfig(
        tp=parallel.tensor_parallel_size,
        tokens_per_request=tokens_per_request,
        captured_token_counts=tuple(
            n * query_len for n, query_len in shapes if query_len == tokens_per_request
        ),
        tp_experts=not parallel.enable_expert_parallel,
    )


def unsupported(vllm_config) -> str | None:
    """The first reason this deployment cannot run the specialized decode, or
    None. Reads the config only, so every rank gets the same answer."""
    import torch

    from vllm import envs
    from vllm.config import CUDAGraphMode
    from vllm.platforms import current_platform

    parallel, spec = vllm_config.parallel_config, vllm_config.speculative_config
    model = vllm_config.model_config
    compilation = vllm_config.compilation_config
    graphs = compilation.cudagraph_mode
    tp = parallel.tensor_parallel_size
    checks = (
        (not current_platform.is_device_capability_family(100), "this GPU (SM100/103)"),
        (
            any(
                getattr(model.hf_text_config, name, None) != value
                for name, value in ERGO_CONFIG.items()
            ),
            "text configs but Ergo's",
        ),
        (tp not in TP_SIZES, "TP other than 8"),
        (parallel.pipeline_parallel_size != 1, "pipeline parallelism"),
        # Experts are EP = TP, or TP-sharded without EP.
        (parallel.data_parallel_size != 1, "data parallelism"),
        (
            not parallel.enable_expert_parallel and model.dtype != torch.bfloat16,
            "TP-sharded experts in another dtype than bfloat16",
        ),
        # The routing places expert e on rank e // (experts / EP).
        (parallel.enable_eplb, "EPLB"),
        (parallel.use_ubatching, "DBO"),
        (parallel.decode_context_parallel_size != 1, "decode context parallel"),
        (model.enable_sleep_mode, "sleep mode"),
        (vllm_config.lora_config is not None, "LoRA"),
        (
            vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe",
            "the MegaMoE backend",
        ),
        # The loop runs only under graph capture; PIECEWISE steps run stock.
        (
            graphs is not None and graphs.decode_mode() == CUDAGraphMode.PIECEWISE,
            "PIECEWISE decode CUDA graphs",
        ),
        (
            spec is not None and spec.enable_adaptive_verification,
            "adaptive verification",
        ),
        # Some connectors work in hooks on the attention op, which the loop bypasses.
        (per_layer_kv_transfer(vllm_config), "KV connector with per-layer work"),
        # The routing bypasses the router's routed-experts capture.
        (
            vllm_config.aux_output_config.enable_return_routed_experts,
            "returning routed experts",
        ),
        (envs.VLLM_BATCH_INVARIANT, "batch-invariant mode"),
    )
    return next((reason for failed, reason in checks if failed), None)
