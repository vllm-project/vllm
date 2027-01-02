# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from math import lcm
from typing import TYPE_CHECKING, NamedTuple, Self

import torch

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.ops.replayssm import TrackerReplayState
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.selector import get_mamba_attn_backend
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheLayerConfig, MambaSpec

if TYPE_CHECKING:
    from vllm.model_executor.layers.mamba.replay_ring import ReplayRingBuffer


class ReplayIndices(NamedTuple):
    """Verify can compact the first two views. Publication keeps batch order."""

    request_slots: torch.Tensor
    ring_blocks: torch.Tensor
    batch_ring_blocks: torch.Tensor


@dataclass(slots=True)
class RequestReplayState:
    """Private ring storage with worker-bound request and batch views."""

    ring: "ReplayRingBuffer"
    tracker: torch.Tensor = field(init=False, repr=False)
    indices: ReplayIndices = field(init=False, repr=False)

    def bind(self, tracker: torch.Tensor, indices: ReplayIndices) -> None:
        self.tracker = tracker
        self.indices = indices


class ReplaySSMPlan(NamedTuple):
    """The canonical prefix states a ReplaySSM step publishes, as the runner
    plans them: `[layers, max_num_reqs]` source and destination slots, and
    per request the ring start, the ring rows to fold (-1: none) and the
    compacted indices of the requests that publish one."""

    src_slots: torch.Tensor
    dst_slots: torch.Tensor
    ring_start: torch.Tensor
    replay_prefix_len: torch.Tensor
    active_request_indices: torch.Tensor


class MambaBase(AttentionLayerBase):
    """Base class for Mamba-like layers which support the v1 engine.
    Inherit from this class if you implement a custom layer.
    """

    # Contains the KV cache (mamba state) for the layer
    # in the shape specified by `self.get_state_shape`.
    kv_cache: tuple[torch.Tensor, ...]
    supports_dcp: bool = False
    _plans_replayssm_decode: bool = True
    use_replayssm: bool = False
    use_flashinfer_replayssm: bool = False
    use_replayssm_trackers: bool = False
    replayssm_buffer_len: int | None = None
    request_replay: RequestReplayState | None = None
    requires_grid_checkpoint_alignment: bool = False

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        """View a raw `[B, 1, 1, C]` int8 page view as the layer's states
        (e.g. conv, ssm), as its spec's `split` places them."""
        spec = MambaSpec(
            block_size=1,
            shapes=tuple(self.get_state_shape()),
            dtypes=self.get_state_dtype(),
        )
        self.kv_cache = spec.split_states(kv_cache)

    @property
    def replay_rings(self) -> tuple[torch.Tensor, ...]:
        if self.request_replay is not None:
            return self.request_replay.ring.kv_cache
        return self.kv_cache[-4:-1]

    @property
    def replay_counters(self) -> torch.Tensor:
        if self.request_replay is not None:
            return self.request_replay.tracker
        return self.kv_cache[-1]

    @property
    def replay_indices(self) -> ReplayIndices | None:
        return self.request_replay.indices if self.request_replay is not None else None

    @property
    def _replayssm_ring_start(self) -> torch.Tensor:
        return self.replay_counters[:, 0]

    @property
    def _replayssm_prev_num_accepted(self) -> torch.Tensor:
        return self.replay_counters[:, 1]

    @property
    def _replayssm_cursor(self) -> torch.Tensor | None:
        return self._replayssm_ring_start if self._plans_replayssm_decode else None

    @property
    def _replayssm_tracker(self) -> TrackerReplayState:
        return TrackerReplayState(
            self._replayssm_ring_start, self._replayssm_prev_num_accepted
        )

    # Layers that support ReplaySSM trackers implement the two hooks below;
    # the runner's tracker code stays independent of the layer type.
    def make_replayssm_materializer(
        self, layers: Sequence[Self], plan: ReplaySSMPlan
    ) -> Callable[[int], None]:
        """Check `layers` (this layer first, all with its state geometry) and
        return the launch that publishes their canonical prefix states as
        `plan` says. The launch takes the number of requests."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support ReplaySSM trackers"
        )

    def replayssm_prefilling_rows(
        self, attn_metadata: object, num_reqs: int
    ) -> torch.Tensor:
        """CPU bool mask of the rows whose forward with this layer's
        `attn_metadata` rewrote the canonical state instead of replaying."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support ReplaySSM trackers"
        )

    @abstractmethod
    def get_state_shape(self) -> Iterable[tuple[int, ...]]:
        """Defines the shape of the state.
        For mamba layers this is usually a (conv_state, ssm_state) tuple.
        In this case, returns (conv_state_shape, ssm_state_shape).
        """
        pass

    @property
    @abstractmethod
    def mamba_type(self) -> MambaAttentionBackendEnum:
        pass

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return False

    @abstractmethod
    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        pass

    def get_cache_checkpoint_alignment(self) -> int | None:
        """Token alignment of the prefill checkpoint offsets this layer can
        export from inside a single forward pass, or `None` if it cannot.

        Serves as the single source of truth for hybrid block alignment,
        `MambaManager.Params`, and `MambaPrefillCheckpointBuilder`.
        """
        return None

    def get_prefill_chunk_alignment(self) -> int:
        """Token alignment every non-final prefill chunk must end on."""
        return 1

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MambaSpec:
        """The spec of the layer's page: its states back to back. A layer
        whose states are sharded across TP returns a spec that names them as
        components and says how each is sharded; otherwise only transfers
        between ranks holding the same states are supported.
        """
        mamba_block_size = vllm_config.cache_config.mamba_block_size
        assert mamba_block_size is not None
        return MambaSpec(
            shapes=tuple(self.get_state_shape()),
            dtypes=self.get_state_dtype(),
            block_size=mamba_block_size,
            page_size_padded=vllm_config.cache_config.mamba_page_size_padded,
            # FlashInfer ReplaySSM reads states with 16-byte copies; keep every
            # block's page 16-byte aligned in block-outer layouts too.
            block_stride_alignment=16 if self.use_flashinfer_replayssm else None,
            mamba_type=self.mamba_type,
            tp_replicated=self.is_kv_cache_tp_replicated,
        )

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        spec = self.get_kv_cache_spec(vllm_config)
        checkpoint_alignment = get_kv_cache_checkpoint_alignment(vllm_config)
        return MambaManager.layer_config(
            spec,
            enable_prefix_caching=vllm_config.cache_config.enable_prefix_caching,
            num_speculative_blocks=get_mamba_num_speculative_blocks(vllm_config),
            num_prefill_checkpoint_blocks=int(checkpoint_alignment is not None),
            prefill_checkpoint_alignment=checkpoint_alignment,
            prefill_chunk_alignment=self.get_prefill_chunk_alignment(),
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        """Get the attention backend class for this Mamba layer."""
        return get_mamba_attn_backend(self.mamba_type)


def get_mamba_num_speculative_blocks(vllm_config: VllmConfig) -> int:
    """State blocks each request reserves for draft tokens."""
    # ReplaySSM verifies the whole window off one checkpoint, so it never
    # writes the baseline's per-draft-token state slots.
    if vllm_config.cache_config.use_replayssm:
        return 0
    return vllm_config.num_spec_tokens_for_verification


def _get_mamba_checkpoint_alignment_info(
    vllm_config: VllmConfig,
) -> tuple[int | None, bool]:
    if not vllm_config.cache_config.enable_prefix_caching:
        return None, False
    layers = get_layers_from_vllm_config(
        vllm_config,
        MambaBase,  # type: ignore[type-abstract]
    ).values()
    if not layers:
        return None, False
    alignment = 1
    requires_grid = False
    for layer in layers:
        layer_alignment = layer.get_cache_checkpoint_alignment()
        if layer_alignment is None:
            return None, False
        alignment = lcm(alignment, layer_alignment)
        requires_grid |= layer.requires_grid_checkpoint_alignment
    return alignment, requires_grid


def get_mamba_prefill_checkpoint_alignment(vllm_config: VllmConfig) -> int | None:
    """LCM of all Mamba layers' prefill checkpoint alignments.

    Returns `None` when prefix caching is disabled, when no Mamba layers are
    registered, or when any Mamba layer cannot export internal prefill
    checkpoints: the scheduler takes internal checkpoints only when every
    Mamba group can export them.
    """
    alignment, _ = _get_mamba_checkpoint_alignment_info(vllm_config)
    return alignment


def get_mamba_prefill_checkpoint_grid(
    vllm_config: VllmConfig, alignment: int | None = None
) -> int:
    """Token grid every Mamba layer keeps its prefill checkpoint offsets on.

    Prefix-cache boundaries, made multiples of the layers' checkpoint alignment
    (the platform already keeps blocks on it). The scheduler checks offsets
    against one alignment, so every Mamba spec must use this one.
    """
    if alignment is None:
        alignment = get_mamba_prefill_checkpoint_alignment(vllm_config)
    assert alignment is not None
    cache_config = vllm_config.cache_config
    if cache_config.prefix_match_unit is not None:
        return lcm(cache_config.prefix_match_unit, alignment)
    assert cache_config.mamba_block_size is not None
    return cache_config.mamba_block_size


def get_kv_cache_checkpoint_alignment(vllm_config: VllmConfig) -> int | None:
    """Model-wide prefill checkpoint alignment shared by every Mamba KV cache
    group and metadata builder, or `None` if prefix caching is disabled or any
    Mamba layer cannot export internal checkpoints.
    """
    alignment, requires_grid = _get_mamba_checkpoint_alignment_info(vllm_config)
    if alignment is None:
        return None
    if requires_grid:
        return get_mamba_prefill_checkpoint_grid(vllm_config, alignment)
    return alignment
