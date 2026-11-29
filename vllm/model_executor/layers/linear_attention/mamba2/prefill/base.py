# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Mamba2 SSD prefill scan's kernel interface."""

import itertools
from dataclasses import dataclass, replace
from typing import Protocol

import torch

from vllm.model_executor.layers.linear_attention.kernel import LinearAttnKernel
from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
    gather_initial_states,
)
from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import MambaSpec

# Max length of the SSD autotune warmup, in chunks.
_WARMUP_MAX_CHUNKS = 32


class SSDLayerParams(Protocol):
    """The layer parameters an SSD kernel reads."""

    A: torch.Tensor
    D: torch.Tensor
    dt_bias: torch.Tensor


@dataclass(frozen=True, slots=True)
class SSDPrefillMetadata:
    """A step's prefills, as an SSD kernel reads them."""

    query_start_loc: torch.Tensor
    """`(num_seqs + 1,)` token offsets of the prefills in `x`."""
    state_indices: torch.Tensor
    """`(num_seqs,)` SSM state slot of each prefill."""
    has_initial_state: torch.Tensor | None
    """`(num_seqs,)` whether each prefill starts from its cached state, or None
    when none does."""
    checkpoint_rows: torch.Tensor | None
    """`(num_seqs,)` each prefill's row in the checkpoint states `forward`
    returns, or None when the step exports no checkpoints."""


@dataclass(frozen=True, slots=True)
class SSDWarmupKey:
    """What a layer's SSD kernels compile for."""

    num_heads: int
    head_dim: int
    state_size: int
    num_groups: int
    chunk_size: int
    dtype: torch.dtype
    state_dtype: torch.dtype
    state_indices_stride: int
    max_num_seqs: int
    max_num_batched_tokens: int
    exports_checkpoints: bool


class MambaSSDKernel(LinearAttnKernel):
    """The Mamba2 SSD prefill scan, including its state cache reads and writes."""

    @classmethod
    def register_warmup(
        cls,
        *,
        num_heads: int,
        head_dim: int,
        state_size: int,
        num_groups: int,
        chunk_size: int,
        dtype: torch.dtype,
        state_dtype: torch.dtype,
        state_indices_stride: int,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        exports_checkpoints: bool,
    ) -> None:
        """Register the JIT warmup of this kernel's launches for a layer of this
        geometry (per TP rank)."""
        cls._register_warmups(
            SSDWarmupKey(
                num_heads=num_heads,
                head_dim=head_dim,
                state_size=state_size,
                num_groups=num_groups,
                chunk_size=chunk_size,
                dtype=dtype,
                state_dtype=state_dtype,
                state_indices_stride=state_indices_stride,
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                exports_checkpoints=exports_checkpoints,
            )
        )

    @classmethod
    def _register_warmups(cls, key: SSDWarmupKey) -> None:
        """Register the state gather and scatter that `read_initial_states`
        and `write_final_states` launch."""
        _GATHER_WARMUP.register_warmup(key)
        scatter_states.register_warmup(
            state_shape=(key.num_heads, key.head_dim, key.state_size),
            state_dtype=key.state_dtype,
            indices_dtype=torch.int32,
            max_num_tokens=key.max_num_seqs,
            indices_stride=key.state_indices_stride,
        )

    @classmethod
    def prepare_metadata(
        cls,
        kv_cache_spec: MambaSpec,
        chunk_size: int,
        query_start_loc: torch.Tensor,
        query_start_loc_cpu: torch.Tensor,
        num_computed_tokens_cpu: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor | None,
        checkpoint_offsets: torch.Tensor | None,
        checkpoint_offsets_cpu: list[int] | None,
    ) -> SSDPrefillMetadata:
        """The step's prefill metadata this kernel reads. `query_start_loc_cpu`
        and `checkpoint_offsets_cpu` are host copies; `checkpoint_offsets`, how
        far into each prefill its checkpoint lies (0 for none), is None when
        the step exports no checkpoints."""
        raise NotImplementedError

    @classmethod
    def with_state_indices(
        cls, metadata: SSDPrefillMetadata, state_indices: torch.Tensor
    ) -> SSDPrefillMetadata:
        """`metadata` for another KV cache group, whose prefills use these
        slots."""
        return replace(metadata, state_indices=state_indices)

    @classmethod
    def read_initial_states(
        cls, ssm_state: torch.Tensor, metadata: SSDPrefillMetadata
    ) -> torch.Tensor | None:
        """Each prefill's cached state, zeros where it has none, or None when
        no prefill has one."""
        if metadata.has_initial_state is None:
            return None
        return cls.gather_states(
            ssm_state, metadata.state_indices, metadata.has_initial_state
        )

    @classmethod
    def gather_states(
        cls,
        ssm_state: torch.Tensor,
        indices: torch.Tensor,
        has_initial_states: torch.Tensor,
    ) -> torch.Tensor:
        return gather_initial_states(ssm_state, indices, has_initial_states)

    @classmethod
    def write_final_states(
        cls,
        ssm_state: torch.Tensor,
        final_states: torch.Tensor,
        indices: torch.Tensor,
    ) -> None:
        scatter_states(ssm_state, final_states, indices)

    @classmethod
    def forward(
        cls,
        layer: SSDLayerParams,
        x: torch.Tensor,
        dt: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        out: torch.Tensor,
        ssm_state: torch.Tensor,
        metadata: SSDPrefillMetadata,
    ) -> torch.Tensor | None:
        """Scan the prefills from their cached states into `out`, and cache
        their final states.

        Returns:
            The checkpoint states, indexed by `metadata.checkpoint_rows`, or
            None when no checkpoints are exported.

        """
        final_states, checkpoint_states = cls._scan(
            layer,
            x,
            dt,
            B,
            C,
            out,
            ssm_state,
            metadata,
            cls.read_initial_states(ssm_state, metadata),
        )
        if final_states is not None:
            cls.write_final_states(ssm_state, final_states, metadata.state_indices)
        return checkpoint_states

    @classmethod
    def _scan(
        cls,
        layer: SSDLayerParams,
        x: torch.Tensor,
        dt: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        out: torch.Tensor,
        ssm_state: torch.Tensor,
        metadata: SSDPrefillMetadata,
        initial_states: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return the final states, or None if already written into
        `ssm_state`, and the checkpoint states, or None when none are
        exported."""
        raise NotImplementedError


@dataclass(slots=True)
class _WarmupParams:
    A: torch.Tensor
    D: torch.Tensor
    dt_bias: torch.Tensor


class _GatherWarmup(VllmJitKernel[SSDWarmupKey]):
    """Compiles the initial-state gather that the GPU kernels read through."""

    def get_warmup_keys(self, key: SSDWarmupKey) -> list[SSDWarmupKey]:
        return [key]

    @torch.inference_mode()
    def compile(self, compile_key: SSDWarmupKey) -> None:
        device = current_platform.device_type
        stride = compile_key.state_indices_stride
        state = torch.zeros(
            1,
            compile_key.num_heads,
            compile_key.head_dim,
            compile_key.state_size,
            device=device,
            dtype=compile_key.state_dtype,
        )
        # One state index, strided like a block-table column.
        gather_initial_states(
            state,
            torch.zeros(stride, device=device, dtype=torch.int32)[::stride],
            torch.ones(1, device=device, dtype=torch.bool),
        )


class SSDScanWarmup(VllmJitKernel[SSDWarmupKey]):
    """Compiles (and for Triton, autotunes) one kernel's scan variants for each
    geometry; the state gather and scatter are warmed on their own."""

    def __init__(self, kernel: type[MambaSSDKernel]) -> None:
        super().__init__()
        self.kernel = kernel

    def get_warmup_keys(self, key: SSDWarmupKey) -> list[SSDWarmupKey]:
        return [key]

    @torch.inference_mode()
    def compile(self, compile_key: SSDWarmupKey) -> None:
        device = current_platform.device_type
        dtype, state_dtype = compile_key.dtype, compile_key.state_dtype
        heads, dim = compile_key.num_heads, compile_key.head_dim
        groups, dstate = compile_key.num_groups, compile_key.state_size
        # Autotune keys have no sequence-length term, so the tile picked here
        # serves every prefill: pick it on a prefill-sized sequence.
        chunk_size = compile_key.chunk_size
        tokens = chunk_size * max(
            1, min(_WARMUP_MAX_CHUNKS, compile_key.max_num_batched_tokens // chunk_size)
        )
        params = _WarmupParams(
            A=-torch.rand(heads, device=device),
            D=torch.randn(heads, device=device, dtype=dtype),
            dt_bias=torch.randn(heads, device=device, dtype=dtype),
        )
        x = torch.randn(tokens, heads, dim, device=device, dtype=dtype)
        dt = torch.randn(tokens, heads, device=device, dtype=dtype)
        B = torch.randn(tokens, groups, dstate, device=device, dtype=dtype)
        C = torch.randn_like(B)
        out = torch.empty_like(x)
        state = torch.zeros(1, heads, dim, dstate, device=device, dtype=state_dtype)
        # Triton writes final states through a block-table column, as in serving.
        stride = compile_key.state_indices_stride
        slots = torch.zeros(stride, device=device, dtype=torch.int32)[::stride]
        spec = MambaSpec(
            block_size=chunk_size,
            shapes=((1, 1), (heads, dim, dstate)),
            dtypes=(dtype, state_dtype),
        )
        query_start_loc_cpu = torch.tensor([0, tokens], dtype=torch.int32)
        checkpoint_offsets = [tokens // 2]
        # Initial states and checkpoint export each select compiled variants.
        for has_initial_state, exports_checkpoint in itertools.product(
            (False, True),
            (False, True) if compile_key.exports_checkpoints else (False,),
        ):
            metadata = self.kernel.prepare_metadata(
                spec,
                chunk_size,
                query_start_loc_cpu.to(device),
                query_start_loc_cpu,
                torch.zeros(1, dtype=torch.int32),
                slots,
                torch.ones(1, dtype=torch.bool, device=device)
                if has_initial_state
                else None,
                torch.tensor(checkpoint_offsets, dtype=torch.int32, device=device)
                if exports_checkpoint
                else None,
                checkpoint_offsets if exports_checkpoint else None,
            )
            self.kernel._scan(
                params,
                x,
                dt,
                B,
                C,
                out,
                state,
                metadata,
                self.kernel.read_initial_states(state, metadata),
            )


_GATHER_WARMUP = _GatherWarmup()
