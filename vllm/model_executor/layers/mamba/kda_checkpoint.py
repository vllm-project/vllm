# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

TritonKDACheckpointSpec = tuple[tuple[int, ...], torch.dtype]

# FlashInfer's CuTe DSL KDA prefill requires a positive multiple of 32.
FLASHINFER_KDA_CHECKPOINT_ALIGNMENT = 32
# The Triton chunk kernel sees the recurrent state only at chunk boundaries.
_KDA_PREFILL_CHECKPOINT_ALIGNMENT = {
    "flashkda": 16,
    "flashinfer": FLASHINFER_KDA_CHECKPOINT_ALIGNMENT,
    "triton": FLA_CHUNK_SIZE,
}


def kda_prefill_checkpoint_alignment(backend: str) -> int | None:
    return _KDA_PREFILL_CHECKPOINT_ALIGNMENT.get(backend)


def reserve_triton_kda_checkpoint_buffer(
    vllm_config: VllmConfig, num_heads: int, head_dim: int, dtype: torch.dtype
) -> TritonKDACheckpointSpec:
    """Reserve the `[max_num_seqs, H, V, K]` workspace buffer the Triton chunk
    kernel stores checkpoint states into; profiling skips attention, so the
    layer reserves it before the KV cache is sized."""
    max_seqs = vllm_config.scheduler_config.max_num_seqs
    spec = ((max_seqs, num_heads, head_dim, head_dim), dtype)
    if is_workspace_manager_initialized():
        current_workspace_manager().get_simultaneous(spec)
    return spec


def get_triton_kda_checkpoint_buffer(
    checkpoint: MambaPrefillCheckpointMetadata | None,
    spec: TritonKDACheckpointSpec | None,
    num_seqs: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The `checkpoint_state` and `checkpoint_offsets` to pass the Triton chunk
    kernel, or `None`s when the batch has no checkpoint."""
    if checkpoint is None:
        return None, None
    assert spec is not None
    (checkpoint_state,) = current_workspace_manager().get_simultaneous(spec)
    return checkpoint_state[:num_seqs], checkpoint.checkpoint_offsets


class FlashKDAPrefillCheckpointExporter(MambaPrefillCheckpointExporter):
    """Store KDA (FlashKDA, FlashInfer, or Triton) checkpoint states."""


class FlashInferKDAPrefillKernel(
    VllmJitKernel["FlashInferKDAPrefillKernel.CompileKey"]
):
    """Pre-compile FlashInfer CuTe DSL KDA prefill variants at startup."""

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        lower_bound: float
        state_dtype: torch.dtype
        has_state_indices: bool
        has_checkpoint: bool

    def dispatch(
        self,
        *,
        lower_bound: float,
        state_dtype: torch.dtype,
        has_state_indices: bool,
        has_checkpoint: bool,
    ) -> CompileKey:
        return self.CompileKey(
            lower_bound=lower_bound,
            state_dtype=state_dtype,
            has_state_indices=has_state_indices,
            has_checkpoint=has_checkpoint,
        )

    def get_warmup_keys(
        self,
        *,
        lower_bound: float,
        state_dtype: torch.dtype,
        has_state_indices: bool,
        enable_prefix_caching: bool,
    ) -> list[CompileKey]:
        return self._trace_dispatch(self.dispatch)(
            lower_bound=float(lower_bound),
            state_dtype=state_dtype,
            has_state_indices=has_state_indices,
            has_checkpoint=(False, True) if enable_prefix_caching else False,
        )

    def compile(self, compile_key: CompileKey) -> None:
        if compile_key in self._compiled_cache:
            return
        from flashinfer.kda_prefill_cute import (
            _get_compiled_cute_dsl_kda,
            _is_cute_dsl_kda_runtime_available,
        )

        if not _is_cute_dsl_kda_runtime_available():
            return
        self._compiled_cache[compile_key] = _get_compiled_cute_dsl_kda(
            lower_bound=compile_key.lower_bound,
            state_dtype=compile_key.state_dtype,
            has_state_in=True,
            has_state_out=True,
            has_state_ckpt=compile_key.has_checkpoint,
            has_state_indices=compile_key.has_state_indices,
            has_checkpoint_state_indices=compile_key.has_checkpoint,
        )


FLASHINFER_KDA_PREFILL_KERNEL = FlashInferKDAPrefillKernel()
