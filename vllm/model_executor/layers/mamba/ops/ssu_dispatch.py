# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch module for Mamba selective state update (SSU) backends.

Provides a unified `selective_state_update` function that dispatches to
the Triton, FlashInfer, or CPU backend based on the configured
`MambaBackendEnum`. On CPU-only platforms (PowerPC, x86 without CUDA)
the backend defaults to 'cpu'.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import NamedTuple

import torch

from vllm.config.cache import CacheConfig
from vllm.config.mamba import MambaBackendEnum, MambaConfig, MambaSSUAlgorithm
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.ops.replayssm import (
    CursorReplayState,
    ReplayDecodePlan,
    ReplaySSMDecodeContext,
    ReplaySSMLayerAux,
    ReplaySSMWorkspace,
    ReplaySSMWorkspaceConfig,
    TrackerReplayState,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

logger = init_logger(__name__)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "num_states",
        "state_batch_indices_stride",
        "ring_pos_stride",
    ],
    do_not_specialize_on_alignment=["state_batch_indices", "seq_lens"],
)
def _plan_replayssm_decode_kernel(
    ring_pos,
    state_batch_indices,
    seq_lens,
    write_pos,
    is_flush,
    state_batch_indices_stride,
    ring_pos_stride,
    n_rows,
    num_states,
    buffer_len: tl.constexpr,
    align_block_size: tl.constexpr,
    pad_slot_id: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < n_rows
    slots = tl.load(
        state_batch_indices + rows * state_batch_indices_stride,
        mask=mask,
        other=pad_slot_id,
    )
    valid = mask & (slots != pad_slot_id) & (slots >= 0) & (slots < num_states)
    # In-page trackers have page-sized strides: index in 64 bits.
    ring_pos_rows = ring_pos + slots.to(tl.int64) * ring_pos_stride
    pos = tl.load(ring_pos_rows, mask=valid, other=0)
    pos = tl.maximum(tl.minimum(pos, buffer_len - 1), 0)
    flush = pos == buffer_len - 1
    if align_block_size > 0:
        # Standard decode rows carry one token: num_computed = seq_len - 1.
        seq_len = tl.load(seq_lens + rows, mask=valid, other=1)
        # The first step of a block restarts that block's empty ring, and the
        # step completing a block flushes its exact state for prefix caching.
        pos = tl.where((seq_len - 1) % align_block_size == 0, 0, pos)
        flush = (pos == buffer_len - 1) | (seq_len % align_block_size == 0)
    pos = tl.where(valid, pos, 0)
    flush = valid & flush
    tl.store(write_pos + rows, pos, mask=mask)
    tl.store(is_flush + rows, flush.to(tl.int8), mask=mask)
    tl.store(ring_pos_rows, tl.where(flush, 0, pos + 1), mask=valid)


def plan_replayssm_decode(
    ring_pos: torch.Tensor,
    state_batch_indices: torch.Tensor,
    write_pos: torch.Tensor,
    is_flush: torch.Tensor,
    buffer_len: int,
    seq_lens: torch.Tensor | None = None,
    align_block_size: int = 0,
    pad_slot_id: int = NULL_BLOCK_ID,
) -> None:
    """Plan one Triton ReplaySSM standard-decode step on the GPU.

    `ring_pos[slot]` counts the tokens buffered since the slot's last
    full-state write; it may be a strided view (the in-page ring trackers).
    For each decode row this writes the step's
    `write_pos`/`is_flush` (read by every layer of the cache group) and
    advances the slot's counter, so the runner supplies no ring metadata.
    Prefill resets the counters in the same layer.

    With `align_block_size` > 0 (prefix caching, see
    `get_replayssm_align_block_size`), the ring restarts at the first step of
    every `align_block_size` tokens and flushes on the step completing them;
    `seq_lens` must then hold each row's sequence length.
    """
    if state_batch_indices.dim() > 1:
        state_batch_indices = state_batch_indices[:, 0]
    n_rows = state_batch_indices.numel()
    if n_rows == 0:
        return
    assert write_pos.numel() >= n_rows and is_flush.numel() >= n_rows
    if align_block_size > 0:
        assert seq_lens is not None and seq_lens.numel() >= n_rows
    block = 128
    _plan_replayssm_decode_kernel[(triton.cdiv(n_rows, block),)](
        ring_pos,
        state_batch_indices,
        seq_lens if align_block_size > 0 else state_batch_indices,
        write_pos,
        is_flush,
        state_batch_indices.stride(0),
        ring_pos.stride(0),
        n_rows,
        ring_pos.numel(),
        buffer_len,
        align_block_size,
        pad_slot_id,
        BLOCK=block,
    )


def get_replayssm_align_block_size(cache_config: CacheConfig, block_size: int) -> int:
    """`plan_replayssm_decode` alignment for a Mamba group with prefix caching.

    A prefix-cache hit may resume a request at any prefix match unit inside a
    Mamba block, as a one-token decode in a copied block whose ring counter
    belongs to another request. Restarting the ring on every unit makes that
    step start from the exact cached state; with a unit that is a multiple of
    the ring length this adds no flushes.
    """
    if cache_config.prefix_match_unit is None:
        return block_size
    return math.gcd(block_size, cache_config.prefix_match_unit)


class MambaSSUBackend(ABC):
    """Abstract base class for Mamba SSU backends."""

    def __init__(self, mamba_config: MambaConfig):
        self._mamba_config = mamba_config

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def __call__(
        self,
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        z: torch.Tensor | None = None,
        dt_softplus: bool = False,
        state_batch_indices: torch.Tensor | None = None,
        dst_state_batch_indices: torch.Tensor | None = None,
        null_block_id: int = NULL_BLOCK_ID,
        out: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        is_blackwell: bool = False,
    ) -> None: ...

    def initialize_replayssm(self, enabled: bool) -> None:
        if enabled:
            raise NotImplementedError(self.name)

    @classmethod
    def create_replayssm_workspace(
        cls, config: ReplaySSMWorkspaceConfig
    ) -> ReplaySSMWorkspace | None:
        raise NotImplementedError(cls.__name__)

    def replay_update(
        self,
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        *,
        dt_softplus: bool,
        out: torch.Tensor,
        ctx: ReplaySSMDecodeContext,
    ) -> None:
        raise NotImplementedError(self.name)


class TritonReplayWorkspace(NamedTuple):
    bc_pre: torch.Tensor

    def for_batch(self, size: int) -> "TritonReplayWorkspace":
        return TritonReplayWorkspace(self.bc_pre[:size])


class TritonSSUBackend(MambaSSUBackend):
    """Triton-based SSU backend (vLLM's default)."""

    def __init__(self, mamba_config: MambaConfig):
        super().__init__(mamba_config)
        from vllm.model_executor.layers.mamba.ops.mamba_ssm import (
            selective_state_update as _triton_selective_state_update,
        )

        self._kernel = _triton_selective_state_update
        self._spec_kernel: Callable[..., torch.Tensor] | None = None
        self._output_kernel: Callable[..., torch.Tensor] | None = None

    @property
    def name(self) -> str:
        return "triton"

    def __call__(
        self,
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        z: torch.Tensor | None = None,
        dt_softplus: bool = False,
        state_batch_indices: torch.Tensor | None = None,
        dst_state_batch_indices: torch.Tensor | None = None,
        null_block_id: int = NULL_BLOCK_ID,
        out: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        is_blackwell: bool = False,
    ) -> None:
        self._kernel(
            state,
            x,
            dt,
            A,
            B,
            C,
            D=D,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            state_batch_indices=state_batch_indices,
            dst_state_batch_indices=dst_state_batch_indices,
            null_block_id=null_block_id,
            out=out,
            num_accepted_tokens=num_accepted_tokens,
            cu_seqlens=cu_seqlens,
            is_blackwell=is_blackwell,
            enable_stochastic_rounding=self._mamba_config.enable_stochastic_rounding,
            cache_philox_rounds=self._mamba_config.stochastic_rounding_philox_rounds,
        )

    def initialize_replayssm(self, enabled: bool) -> None:
        if not enabled:
            self._spec_kernel = self._output_kernel = None
            return

        from vllm.model_executor.layers.mamba.ops.selective_state_update_replayssm_output_only import (  # noqa: E501
            selective_state_update_replayssm_output_only,
        )
        from vllm.model_executor.layers.mamba.ops.selective_state_update_replayssm_spec import (  # noqa: E501
            selective_state_update_replayssm_spec,
        )

        self._spec_kernel = selective_state_update_replayssm_spec
        self._output_kernel = selective_state_update_replayssm_output_only

    @classmethod
    def create_replayssm_workspace(
        cls, config: ReplaySSMWorkspaceConfig
    ) -> TritonReplayWorkspace | None:
        if config.use_trackers:
            return None
        # B_cache is the third-to-last state in the Mamba2 page.
        return TritonReplayWorkspace(
            torch.empty(
                (
                    max(config.capture_size, config.max_num_seqs),
                    config.spec.shapes[-3][0],
                    config.logical_window,
                ),
                dtype=torch.float32,
                device=config.device,
            )
        )

    @staticmethod
    def _plan_decode(ctx: ReplaySSMDecodeContext) -> ReplayDecodePlan:
        batch = ctx.batch
        plan = batch.plan
        assert isinstance(ctx.history, CursorReplayState) and plan is not None
        assert batch.state_batch_indices.ndim == 2
        if ctx.is_planner_layer:
            plan_replayssm_decode(
                ctx.history.ring_pos,
                batch.state_batch_indices,
                plan.write_pos,
                plan.is_flush,
                buffer_len=batch.logical_window,
                seq_lens=plan.seq_lens,
                align_block_size=plan.align_block_size,
            )
        return plan

    def replay_update(
        self,
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        *,
        dt_softplus: bool,
        out: torch.Tensor,
        ctx: ReplaySSMDecodeContext,
    ) -> None:
        batch = ctx.batch
        if isinstance(ctx.history, TrackerReplayState):
            tracker = ctx.tracker()
            assert batch.cu_seqlens is not None
            assert self._spec_kernel is not None
            self._spec_kernel(
                state,
                ctx.x_cache,
                ctx.B_cache,
                ctx.dt_cache,
                tracker.ring_start,
                tracker.num_committed,
                x,
                dt,
                A,
                B,
                C,
                out,
                cu_seqlens=batch.cu_seqlens,
                max_seqlen=batch.verification_len,
                state_batch_indices=batch.state_batch_indices,
                D=D,
                dt_bias=dt_bias,
                dt_softplus=dt_softplus,
            )
            return

        assert isinstance(batch.workspace, TritonReplayWorkspace)
        assert self._output_kernel is not None
        plan = self._plan_decode(ctx)
        self._output_kernel(
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            dt_softplus=dt_softplus,
            x_cache=ctx.x_cache,
            dt_cache=ctx.dt_cache,
            B_cache=ctx.B_cache,
            bc_pre=batch.workspace.bc_pre,
            write_pos=plan.write_pos,
            is_flush=plan.is_flush,
            max_cache_len=batch.logical_window,
            state_batch_indices=batch.state_batch_indices,
            out=out,
            enable_stochastic_rounding=self._mamba_config.enable_stochastic_rounding,
            cache_philox_rounds=self._mamba_config.stochastic_rounding_philox_rounds,
        )


class FlashInferReplayWorkspace(NamedTuple):
    cb_scaled: torch.Tensor
    cumAdt_vec: torch.Tensor
    cb_old: torch.Tensor

    def for_batch(self, size: int) -> "FlashInferReplayWorkspace":
        return FlashInferReplayWorkspace(
            self.cb_scaled[:size], self.cumAdt_vec[:size], self.cb_old[:size]
        )


@dataclass(frozen=True, slots=True)
class FlashInferReplayLayerAux(ReplaySSMLayerAux):
    seed: torch.Tensor
    seeds: torch.Tensor | None

    @classmethod
    def bind(
        cls, count: int, device: torch.device, previous: ReplaySSMLayerAux | None
    ) -> list["FlashInferReplayLayerAux"]:
        """Only the first executed layer refreshes the shared seed vector."""
        # Extensible caches rebind after capture. Keep the captured address.
        seeds = previous.seeds if isinstance(previous, cls) else None
        if seeds is None or seeds.numel() != count or seeds.device != device:
            seeds = torch.zeros(count, dtype=torch.int64, device=device)
        return [cls(seeds[i : i + 1], seeds if i == 0 else None) for i in range(count)]


class FlashInferSSUBackend(MambaSSUBackend):
    """FlashInfer-based SSU backend."""

    def __init__(self, mamba_config: MambaConfig):
        super().__init__(mamba_config)
        try:
            from flashinfer.mamba import selective_state_update as _fi_ssu
        except ImportError as e:
            raise ImportError(
                "FlashInfer is required for the flashinfer Mamba SSU backend. "
                "Please install flashinfer (>= 0.6.4): "
                "pip install flashinfer-python"
            ) from e
        logger.info_once("Using FlashInfer Mamba SSU algorithm: %s", self._algorithm)
        self._kernel = _fi_ssu
        self._replay_kernel: Callable[..., torch.Tensor] | None = None

    @property
    def _algorithm(self) -> MambaSSUAlgorithm:
        return self._mamba_config.ssu_algorithm or "auto"

    @property
    def name(self) -> str:
        return "flashinfer"

    def __call__(
        self,
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        z: torch.Tensor | None = None,
        dt_softplus: bool = False,
        state_batch_indices: torch.Tensor | None = None,
        dst_state_batch_indices: torch.Tensor | None = None,
        null_block_id: int = NULL_BLOCK_ID,
        out: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        is_blackwell: bool = False,
    ) -> None:
        rand_seed = (
            torch.randint(0, 2**32, (1,), device=state.device)
            if self._mamba_config.enable_stochastic_rounding
            else None
        )
        self._kernel(
            state,
            x,
            dt,
            A,
            B,
            C,
            D=D,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            state_batch_indices=state_batch_indices,
            dst_state_batch_indices=dst_state_batch_indices,
            cu_seqlens=cu_seqlens,
            num_accepted_tokens=num_accepted_tokens,
            cache_steps=state_batch_indices.size(-1)
            if cu_seqlens is not None and state_batch_indices is not None
            else 0,
            pad_slot_id=null_block_id,
            out=out,
            rand_seed=rand_seed,
            philox_rounds=self._mamba_config.stochastic_rounding_philox_rounds or 10,
            algorithm=self._algorithm,
        )

    def initialize_replayssm(self, enabled: bool) -> None:
        self._replay_kernel = None
        if enabled:
            try:
                from flashinfer.mamba.checkpointing_ssu import checkpointing_ssu
            except ImportError as e:
                raise ImportError(
                    "FlashInfer ReplaySSM requires flashinfer-python with "
                    "checkpointing_ssu"
                ) from e
            self._replay_kernel = checkpointing_ssu

    @classmethod
    def create_replayssm_workspace(
        cls, config: ReplaySSMWorkspaceConfig
    ) -> FlashInferReplayWorkspace:
        try:
            from flashinfer.mamba.checkpointing_ssu import (
                allocate_checkpointing_ssu_scratch,
            )
        except ImportError as e:
            raise ImportError(
                "FlashInfer ReplaySSM requires flashinfer-python with "
                "allocate_checkpointing_ssu_scratch"
            ) from e
        return FlashInferReplayWorkspace(
            *allocate_checkpointing_ssu_scratch(
                batch_size=config.max_num_seqs,
                num_heads=config.spec.shapes[-4][0],
                num_predicted_tokens=config.verification_len,
                max_window=config.logical_window,
                dtype=config.dtype,
                device=config.device,
            )
        )

    def _replay_seed(
        self, aux: ReplaySSMLayerAux | None, device: torch.device
    ) -> torch.Tensor | None:
        if not self._mamba_config.enable_stochastic_rounding:
            return None
        if aux is None:
            return torch.randint(0, 2**32, (1,), device=device, dtype=torch.int64)
        assert isinstance(aux, FlashInferReplayLayerAux)
        if aux.seeds is not None:
            aux.seeds.random_(0, 2**32)
        return aux.seed

    def replay_update(
        self,
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        *,
        dt_softplus: bool,
        out: torch.Tensor,
        ctx: ReplaySSMDecodeContext,
    ) -> None:
        if self._replay_kernel is None:
            raise RuntimeError("FlashInfer ReplaySSM has not been initialized.")
        tracker = ctx.tracker()
        batch = ctx.batch
        scratch = batch.workspace
        assert isinstance(scratch, FlashInferReplayWorkspace)
        cu_seqlens = batch.cu_seqlens
        rows = batch.state_batch_indices.size(0)
        length = batch.verification_len
        if x.ndim == 3:
            if cu_seqlens is not None and x.size(0) == rows * length:
                x = x.view(rows, length, *x.shape[1:])
                dt = dt.view(rows, length, *dt.shape[1:])
                B = B.view(rows, length, *B.shape[1:])
                C = C.view(rows, length, *C.shape[1:])
                out = out.view(rows, length, *out.shape[1:])
                cu_seqlens = None
            else:
                dim = 0 if cu_seqlens is not None else 1
                x = x.unsqueeze(dim)
                dt = dt.unsqueeze(dim)
                B = B.unsqueeze(dim)
                C = C.unsqueeze(dim)
                out = out.unsqueeze(dim)

        self._replay_kernel(
            state,
            ctx.x_cache,
            ctx.B_cache,
            ctx.dt_cache,
            tracker.ring_start,
            tracker.num_committed,
            x,
            dt,
            A,
            B,
            C,
            out,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            state_batch_indices=batch.state_batch_indices,
            pad_slot_id=NULL_BLOCK_ID,
            rand_seed=self._replay_seed(ctx.aux, state.device),
            philox_rounds=self._mamba_config.stochastic_rounding_philox_rounds or 10,
            cu_seqlens=cu_seqlens,
            max_seqlen=length if cu_seqlens is not None else None,
            enable_pdl=False,
            cb_scaled=scratch.cb_scaled,
            cumAdt_vec=scratch.cumAdt_vec,
            cb_old=scratch.cb_old,
            state_scale=ctx.state_scale,
        )


class CPUSSUBackend(MambaSSUBackend):
    """CPU SSU backend using the compiled C++ VSX/scalar kernel.

    On CPU-only platforms (PowerPC, x86 without CUDA) this dispatches to
    the vectorized C++ kernel registered as `torch.ops._C.selective_state_update_cpu`.
    That kernel uses vec_op SIMD intrinsics (VSX on ppc64le, AVX2 on x86,
    scalar fallback elsewhere) and is parallelised with OpenMP across heads.

    Falls back to the pure-PyTorch implementation only if the C++ op is
    unavailable (e.g. a CPU-less build).
    """

    def __init__(self, mamba_config: MambaConfig):
        super().__init__(mamba_config)
        from vllm import _cpu_ops as ops

        self._cpp_kernel = ops.selective_state_update_cpu
        logger.info("CPUSSUBackend: using compiled C++ selective_state_update kernel.")

    @property
    def name(self) -> str:
        return "cpu"

    def __call__(
        self,
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        z: torch.Tensor | None = None,
        dt_softplus: bool = False,
        state_batch_indices: torch.Tensor | None = None,
        dst_state_batch_indices: torch.Tensor | None = None,
        null_block_id: int = NULL_BLOCK_ID,
        out: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        is_blackwell: bool = False,
    ) -> None:
        # C++ kernel: state shape expected as (nstates, nheads, dim, dstate)
        # The kernel writes in-place into `out` and updates `state`.
        self._cpp_kernel(
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            z,
            dt_bias,
            dt_softplus,
            state_batch_indices,
            dst_state_batch_indices,
            null_block_id,
            out,
            num_accepted_tokens,
            cu_seqlens,
        )


_BACKEND_REGISTRY: dict[MambaBackendEnum, type[MambaSSUBackend]] = {
    MambaBackendEnum.TRITON: TritonSSUBackend,
    MambaBackendEnum.FLASHINFER: FlashInferSSUBackend,
    MambaBackendEnum.CPU: CPUSSUBackend,
}

_mamba_ssu_backend: MambaSSUBackend | None = None


@cache
def flashinfer_replayssm_autotune_supported() -> bool:
    """Return True when FlashInfer exposes ReplaySSM autotuning."""
    try:
        from flashinfer.mamba.checkpointing_ssu import (  # noqa: F401
            CheckpointingSSURunner,
        )
    except ImportError:
        return False
    return True


def resolve_mamba_ssu_backend(
    mamba_config: MambaConfig, *, use_replayssm: bool
) -> type[MambaSSUBackend]:
    """Resolve the backend before the runner has initialized the instance."""
    backend = mamba_config.backend

    if backend == MambaBackendEnum.TRITON:
        from vllm.platforms import current_platform

        if current_platform.is_cpu():
            logger.info(
                "CPU platform detected: overriding Mamba SSU backend "
                "from 'triton' to 'cpu'."
            )
            backend = MambaBackendEnum.CPU

    if backend not in _BACKEND_REGISTRY:
        raise ValueError(
            f"Unknown Mamba SSU backend: {backend}. "
            f"Valid options: {list(_BACKEND_REGISTRY.keys())}"
        )
    if use_replayssm and backend not in (
        MambaBackendEnum.TRITON,
        MambaBackendEnum.FLASHINFER,
    ):
        raise ValueError(f"ReplaySSM does not support mamba backend {backend.value!r}")

    return _BACKEND_REGISTRY[backend]


def initialize_mamba_ssu_backend(
    mamba_config: MambaConfig,
    kv_cache_config: KVCacheConfig,
    *,
    use_replayssm: bool = False,
) -> None:
    """Initialize the Mamba SSU backend and optional ReplaySSM kernels."""
    if not any(
        isinstance(spec, MambaSpec)
        and spec.mamba_type == MambaAttentionBackendEnum.MAMBA2
        for g in kv_cache_config.kv_cache_groups
        for spec in g.kv_cache_specs.values()
    ):
        return

    global _mamba_ssu_backend
    backend_cls = resolve_mamba_ssu_backend(mamba_config, use_replayssm=use_replayssm)
    backend = _mamba_ssu_backend
    if not isinstance(backend, backend_cls) or backend._mamba_config != mamba_config:
        backend = backend_cls(mamba_config)
        logger.info("Using %s Mamba SSU backend.", backend.name)
    backend.initialize_replayssm(use_replayssm)
    _mamba_ssu_backend = backend
    if use_replayssm:
        logger.info("Using %s ReplaySSM backend.", backend.name)


def get_mamba_ssu_backend() -> MambaSSUBackend:
    """Get the current Mamba SSU backend. Raises if not initialized."""
    if _mamba_ssu_backend is None:
        raise RuntimeError(
            "Mamba SSU backend has not been initialized. "
            "Call initialize_mamba_ssu_backend() first."
        )
    return _mamba_ssu_backend


def selective_state_update(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    z: torch.Tensor | None = None,
    dt_softplus: bool = False,
    state_batch_indices: torch.Tensor | None = None,
    dst_state_batch_indices: torch.Tensor | None = None,
    null_block_id: int = NULL_BLOCK_ID,
    out: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    is_blackwell: bool = False,
) -> None:
    """Unified dispatch for Mamba selective state update.

    Delegates to the initialized backend (Triton or FlashInfer).
    """
    get_mamba_ssu_backend()(
        state,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        z=z,
        dt_softplus=dt_softplus,
        state_batch_indices=state_batch_indices,
        dst_state_batch_indices=dst_state_batch_indices,
        null_block_id=null_block_id,
        out=out,
        num_accepted_tokens=num_accepted_tokens,
        cu_seqlens=cu_seqlens,
        is_blackwell=is_blackwell,
    )
