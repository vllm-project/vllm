# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch module for Mamba selective state update (SSU) backends.

Provides a unified `selective_state_update` function that dispatches to
the Triton, FlashInfer, or CPU backend based on the configured
`MambaBackendEnum`. On CPU-only platforms (PowerPC, x86 without CUDA)
the backend defaults to 'cpu'.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import cache
from typing import NamedTuple

import torch

from vllm.config import VllmConfig
from vllm.config.mamba import MambaBackendEnum, MambaConfig, MambaSSUAlgorithm
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.ops.replayssm import (
    ReplayDecodePlan,
    ReplaySSMWorkspace,
    TrackerReplayState,
)
from vllm.model_executor.layers.mamba.ops.replayssm_plan import maybe_plan_replay_decode
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

logger = init_logger(__name__)


class Mamba2ReplayBatchMetadata(NamedTuple):
    state_batch_indices: torch.Tensor
    cu_seqlens: torch.Tensor | None
    verification_len: int
    logical_window: int
    plan: ReplayDecodePlan | None
    workspace: ReplaySSMWorkspace | None


class Mamba2ReplayDecodeContext(NamedTuple):
    """Batch inputs and the current layer's page views."""

    batch: Mamba2ReplayBatchMetadata
    x_cache: torch.Tensor
    B_cache: torch.Tensor
    dt_cache: torch.Tensor
    # Standard decode only needs a cursor on the group's planner layer.
    history: TrackerReplayState | torch.Tensor | None
    state_scale: torch.Tensor | None
    layer_name: str

    def tracker(self) -> TrackerReplayState:
        assert isinstance(self.history, TrackerReplayState)
        indices = self.batch.state_batch_indices
        assert indices.ndim == 1 and indices.is_contiguous()
        assert self.x_cache.size(2) == (
            self.batch.logical_window + self.batch.verification_len
        )
        return self.history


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

    def initialize_replayssm(
        self, layer_names: list[str] | None, device: torch.device | None
    ) -> None:
        """Bind target layers for replay, or disable replay when given None."""
        if layer_names is not None:
            raise NotImplementedError(self.name)

    @classmethod
    def create_replayssm_workspace(
        cls, spec: MambaSpec, vllm_config: VllmConfig, device: torch.device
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
        ctx: Mamba2ReplayDecodeContext,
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

    def initialize_replayssm(
        self, layer_names: list[str] | None, device: torch.device | None
    ) -> None:
        if layer_names is None:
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
        cls, spec: MambaSpec, vllm_config: VllmConfig, device: torch.device
    ) -> TritonReplayWorkspace | None:
        if vllm_config.use_replayssm_trackers:
            return None
        # B_cache is the third-to-last state in the Mamba2 page.
        return TritonReplayWorkspace(
            torch.empty(
                (
                    vllm_config.scheduler_config.max_num_seqs,
                    spec.shapes[-3][0],
                    vllm_config.cache_config.replayssm_buffer_len,
                ),
                dtype=torch.float32,
                device=device,
            )
        )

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
        ctx: Mamba2ReplayDecodeContext,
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
        plan = batch.plan
        assert plan is not None
        assert batch.state_batch_indices.ndim == 2
        maybe_plan_replay_decode(
            plan,
            ctx.history,
            batch.state_batch_indices,
            logical_window=batch.logical_window,
        )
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


class _ReplaySeed(NamedTuple):
    seed: torch.Tensor
    refresh_buffer: torch.Tensor | None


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
        self._seed_buffer: torch.Tensor | None = None
        self._replay_seeds: dict[str, _ReplaySeed] = {}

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

    def initialize_replayssm(
        self, layer_names: list[str] | None, device: torch.device | None
    ) -> None:
        self._replay_kernel = None
        self._replay_seeds.clear()
        if layer_names is None:
            self._seed_buffer = None
            return
        try:
            from flashinfer.mamba.checkpointing_ssu import checkpointing_ssu
        except ImportError as e:
            raise ImportError(
                "FlashInfer ReplaySSM requires flashinfer-python with checkpointing_ssu"
            ) from e
        self._replay_kernel = checkpointing_ssu
        if not layer_names or not self._mamba_config.enable_stochastic_rounding:
            self._seed_buffer = None
            return

        from vllm.model_executor.models.utils import extract_layer_index

        # Resolve unindexed devices before comparing with the captured buffer.
        device = torch.empty(0, device=device).device
        count = len(layer_names)
        seeds = self._seed_buffer
        if seeds is None or seeds.numel() != count or seeds.device != device:
            seeds = self._seed_buffer = torch.zeros(
                count, dtype=torch.int64, device=device
            )
        for i, name in enumerate(sorted(layer_names, key=extract_layer_index)):
            self._replay_seeds[name] = _ReplaySeed(
                seeds[i : i + 1], seeds if i == 0 else None
            )

    @classmethod
    def create_replayssm_workspace(
        cls, spec: MambaSpec, vllm_config: VllmConfig, device: torch.device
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
                batch_size=vllm_config.scheduler_config.max_num_seqs,
                num_heads=spec.shapes[-4][0],
                num_predicted_tokens=1 + vllm_config.num_speculative_tokens,
                max_window=vllm_config.cache_config.replayssm_buffer_len,
                dtype=vllm_config.model_config.dtype,
                device=device,
            )
        )

    def _replay_seed(
        self, layer_name: str, device: torch.device
    ) -> torch.Tensor | None:
        if not self._mamba_config.enable_stochastic_rounding:
            return None
        binding = self._replay_seeds.get(layer_name)
        if binding is None:
            # Draft layers run separately from the target decode.
            return torch.randint(0, 2**32, (1,), device=device, dtype=torch.int64)
        if binding.refresh_buffer is not None:
            binding.refresh_buffer.random_(0, 2**32)
        return binding.seed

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
        ctx: Mamba2ReplayDecodeContext,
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
            rand_seed=self._replay_seed(ctx.layer_name, state.device),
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
    device: torch.device | None = None,
    target_layer_names: set[str] | None = None,
) -> None:
    """Initialize the Mamba SSU backend and optional ReplaySSM kernels."""
    global _mamba_ssu_backend
    backend = _mamba_ssu_backend
    _mamba_ssu_backend = None
    layer_names = [
        name
        for group in kv_cache_config.kv_cache_groups
        for name, spec in group.kv_cache_specs.items()
        if isinstance(spec, MambaSpec)
        and spec.mamba_type == MambaAttentionBackendEnum.MAMBA2
    ]
    if not layer_names:
        return

    backend_cls = resolve_mamba_ssu_backend(mamba_config, use_replayssm=use_replayssm)
    if not isinstance(backend, backend_cls):
        backend = backend_cls(mamba_config)
        logger.info("Using %s Mamba SSU backend.", backend.name)
    else:
        backend._mamba_config = mamba_config
    if target_layer_names is not None:
        layer_names = [name for name in layer_names if name in target_layer_names]
    backend.initialize_replayssm(layer_names if use_replayssm else None, device)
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
