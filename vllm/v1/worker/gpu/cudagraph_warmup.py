# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import fields
from typing import TYPE_CHECKING, NamedTuple

import vllm.envs as envs
from vllm.config.compilation import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.config.utils import Range
from vllm.config.vllm import _QWEN3_5_ARCHITECTURES, VllmConfig
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

_SIZE_FIELDS = frozenset({"num_tokens", "num_reqs"})
_FLASHINFER_BACKEND = ("vllm.v1.attention.backends.flashinfer", "FlashInferBackend")
_GDN_ATTENTION_BACKEND = ("vllm.v1.attention.backends.gdn_attn", "GDNAttentionBackend")
_QWEN3_5_ATTENTION_BACKENDS = frozenset({_FLASHINFER_BACKEND, _GDN_ATTENTION_BACKEND})
_MINIMAX_M3_ARCHITECTURES = {
    "MiniMaxM3SparseForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration",
}
_MINIMAX_M3_SPARSE_MSA_BACKEND = (
    "vllm.models.minimax_m3.nvidia.sparse_attention_msa",
    "MiniMaxM3SparseMSABackend",
)
_MINIMAX_M3_SPARSE_MSA_NVFP4_BACKEND = (
    "vllm.models.minimax_m3.nvidia.sparse_attention_msa",
    "MiniMaxM3SparseMSANvfp4Backend",
)
_MINIMAX_M3_INDEXER_MSA_BACKEND = (
    "vllm.models.minimax_m3.nvidia.indexer_msa",
    "MiniMaxM3IndexerMSABackend",
)
_MINIMAX_M3_INDEXER_NVFP4_BACKEND = (
    "vllm.models.minimax_m3.nvidia.indexer_nvfp4",
    "MiniMaxM3IndexerNvfp4Backend",
)
_MINIMAX_M3_MSA_BACKENDS = frozenset(
    {_MINIMAX_M3_SPARSE_MSA_BACKEND, _MINIMAX_M3_INDEXER_MSA_BACKEND}
)
_MINIMAX_M3_NVFP4_BACKENDS = frozenset(
    {_MINIMAX_M3_SPARSE_MSA_NVFP4_BACKEND, _MINIMAX_M3_INDEXER_NVFP4_BACKEND}
)
_MINIMAX_M3_BACKEND_SETS = (_MINIMAX_M3_MSA_BACKENDS, _MINIMAX_M3_NVFP4_BACKENDS)
_AUTO_ONCE_ARCHITECTURES = _QWEN3_5_ARCHITECTURES | _MINIMAX_M3_ARCHITECTURES
_DEEP_GEMM_MOE_BACKENDS = {
    "deep_gemm",
    "deep_gemm_mega_moe",
    "flashinfer_moe_ep_mega_deep_gemm",
}


def _uses_deep_gemm(vllm_config: VllmConfig) -> bool:
    kernel = vllm_config.kernel_config
    deep_gemm_forced = (
        (envs.is_set("VLLM_USE_DEEP_GEMM") or envs.is_set("VLLM_MOE_USE_DEEP_GEMM"))
        and envs.VLLM_USE_DEEP_GEMM
        and envs.VLLM_MOE_USE_DEEP_GEMM
    )
    return (
        bool(getattr(vllm_config.quant_config, "use_deep_gemm", False))
        or deep_gemm_forced
        or kernel.moe_backend in _DEEP_GEMM_MOE_BACKENDS
        or kernel.linear_backend == "deep_gemm"
        or "deep_gemm" in (kernel.linear_backend_per_quant or {}).values()
    )


def _uses_flashinfer_cublaslt(vllm_config: VllmConfig) -> bool:
    if vllm_config.model_config.quantization not in {
        "fp8",
        "modelopt",
        "compressed-tensors",
    }:
        return False
    if getattr(vllm_config.quant_config, "weight_block_size", None) is not None:
        return False
    kernel = vllm_config.kernel_config
    backends = {
        kernel.linear_backend,
        *(kernel.linear_backend_per_quant or {}).values(),
    }
    return not backends.isdisjoint({"auto", "flashinfer_cutlass"})


def _auto_once_backends_match(
    architectures: set[str], attention_backends: set[tuple[str, str]]
) -> bool:
    if architectures & _QWEN3_5_ARCHITECTURES:
        return (
            _FLASHINFER_BACKEND in attention_backends
            and attention_backends <= _QWEN3_5_ATTENTION_BACKENDS
        )
    if architectures & _MINIMAX_M3_ARCHITECTURES:
        return attention_backends in _MINIMAX_M3_BACKEND_SETS
    return False


def should_warmup_once_per_regime(
    vllm_config: VllmConfig | None,
    attention_backends: set[tuple[str, str]] | None = None,
) -> bool:
    """Resolve explicit warmup overrides, or auto-enable for validated configs."""
    if envs.is_set("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME"):
        return envs.VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME
    if vllm_config is None or attention_backends is None:
        return False

    model = vllm_config.model_config
    architectures = set(model.architectures)
    architectures.update(getattr(model.hf_text_config, "architectures", None) or ())
    parallel = vllm_config.parallel_config
    kernel = vllm_config.kernel_config
    compilation = vllm_config.compilation_config
    additional = vllm_config.additional_config
    decode_backend = (
        additional.get("decode_backend", "auto")
        if isinstance(additional, dict)
        else "auto"
    )
    uses_deep_gemm = _uses_deep_gemm(vllm_config)
    return (
        bool(architectures & _AUTO_ONCE_ARCHITECTURES)
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and compilation.mode == CompilationMode.NONE
        and compilation.cudagraph_mode != CUDAGraphMode.NONE
        and _auto_once_backends_match(architectures, attention_backends)
        and vllm_config.speculative_config is None
        and vllm_config.lora_config is None
        and not parallel.use_ubatching
        and not parallel.enable_expert_parallel
        and (
            parallel.data_parallel_size,
            parallel.pipeline_parallel_size,
            parallel.decode_context_parallel_size,
            parallel.prefill_context_parallel_size,
        )
        == (1, 1, 1, 1)
        and decode_backend == "auto"
        and vllm_config.kv_transfer_config is None
        and not envs.VLLM_BATCH_INVARIANT
        and kernel.enable_jit_warmup
        and kernel.enable_cutedsl_warmup
        and kernel.enable_flashinfer_autotune is not False
        and (not uses_deep_gemm or envs.VLLM_DEEP_GEMM_WARMUP == "full")
        and not _uses_flashinfer_cublaslt(vllm_config)
    )


class WarmupRegime(NamedTuple):
    """Capture regime shared across batch sizes.

    Warm-up dedup assumes kernels outside `torch.compile` specialize only on
    the fields held here.
    """

    desc_type: type[BatchExecutionDescriptor]
    attrs: tuple[tuple[str, Hashable], ...]
    one_token_per_req: bool
    compile_range: Range | None


def _warmup_regime(
    desc: BatchExecutionDescriptor,
    compilation_config: CompilationConfig,
    max_num_reqs: int,
    compile_ranges: Sequence[Range],
) -> WarmupRegime | None:
    """Return a shared regime key, or None to warm `desc` individually."""
    if (
        desc.cg_mode == CUDAGraphMode.FULL
        and desc.uniform_token_count is None
        and desc.max_query_len is None
    ):
        # Unbounded mixed FULL graphs use num_tokens as max_query_len.
        return None
    compile_range: Range | None = None
    if compilation_config.mode == CompilationMode.VLLM_COMPILE:
        # DBO compiles each slice at its own token count.
        if desc.num_ubatches > 1:
            return None
        compile_range = compilation_config.find_compile_range(
            desc.num_tokens, compile_ranges
        )
    elif compilation_config.mode != CompilationMode.NONE:
        # Other compilers own their shape specializations.
        return None

    return WarmupRegime(
        desc_type=type(desc),
        attrs=tuple(
            (f.name, getattr(desc, f.name))
            for f in fields(desc)
            if f.name not in _SIZE_FIELDS
        ),
        one_token_per_req=desc.num_tokens == desc.dummy_num_reqs(max_num_reqs),
        compile_range=compile_range,
    )


def descs_to_warm(
    descs: Sequence[BatchExecutionDescriptor],
    compilation_config: CompilationConfig,
    max_num_reqs: int,
    vllm_config: VllmConfig | None = None,
    attention_backends: set[tuple[str, str]] | None = None,
) -> set[BatchExecutionDescriptor]:
    """Select the descriptors in `descs` that run an eager capture warm-up.

    Expects `descs` in capture order (widest first) so the first descriptor
    seen in each regime is the largest one.
    """
    if not should_warmup_once_per_regime(vllm_config, attention_backends):
        return set(descs)
    compile_ranges = compilation_config.get_compile_ranges()
    seen: set[WarmupRegime] = set()
    to_warm: set[BatchExecutionDescriptor] = set()
    for desc in descs:
        regime = _warmup_regime(desc, compilation_config, max_num_reqs, compile_ranges)
        if regime is None or regime not in seen:
            if regime is not None:
                seen.add(regime)
            to_warm.add(desc)
    return to_warm
