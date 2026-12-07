# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections.abc import Iterable
from math import lcm

import torch

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.selector import get_mamba_attn_backend
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheLayerConfig, MambaSpec


class MambaBase(AttentionLayerBase):
    """Base class for Mamba-like layers which support the v1 engine.
    Inherit from this class if you implement a custom layer.
    """

    # Contains the KV cache (mamba state) for the layer
    # in the shape specified by `self.get_state_shape`.
    kv_cache: tuple[torch.Tensor, ...]
    supports_dcp: bool = False
    use_replayssm: bool = False
    use_flashinfer_replayssm: bool = False
    use_replayssm_trackers: bool = False
    requires_grid_checkpoint_alignment: bool = False
    # Set by layers whose speculative verify keeps each request's draft window
    # in two state slots: the state after the window's first token and the
    # draft tokens' update records, replayed on the next step. They use only
    # the first two spec-decode state columns, so they take the window length
    # from the speculative config. Such layers implement
    # `make_two_slot_state_copy`.
    use_two_slot_spec_state: bool = False

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        """View a raw `[B, 1, 1, C]` int8 page view as the layer's states
        (e.g. conv, ssm), as its spec's `split` places them."""
        spec = MambaSpec(
            block_size=1,
            shapes=tuple(self.get_state_shape()),
            dtypes=self.get_state_dtype(),
        )
        self.kv_cache = spec.split_states(kv_cache)

    # ReplaySSM keeps each slot's ring trackers (ring_start, num_committed) in
    # the last page state, after the conv and SSM states and the three rings. These
    # are page-strided views, and every layer's page holds its own copy.
    @property
    def _replayssm_ring_start(self) -> torch.Tensor:
        return self.kv_cache[-1][:, 0]

    @property
    def _replayssm_prev_num_accepted(self) -> torch.Tensor:
        return self.kv_cache[-1][:, 1]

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
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        """Get the attention backend class for this Mamba layer."""
        return get_mamba_attn_backend(self.mamba_type)

    def make_two_slot_state_copy(
        self,
        layers: list[tuple["MambaBase", int]],
        block_tables: list[torch.Tensor],
        block_size: int,
    ) -> "TwoSlotStateCopy":
        """Build the block-boundary copies of two-slot temporal states.

        Called once, on the first two-slot layer, with every two-slot layer and
        the index of its Mamba group in `block_tables`, whose rows are request
        state slots.
        """
        raise NotImplementedError


class TwoSlotStateCopy(ABC):
    """Block-boundary copies of two-slot temporal states under prefix caching.

    A two-slot layer's accepted state is its running slot replayed with the
    accepted draft tokens' records from the next slot, not a block-table
    column, so the align copies in `vllm/v1/worker/mamba_utils.py` skip these
    states and call this object after their kernels, with the same inputs.
    """

    @abstractmethod
    def precopy(
        self,
        num_reqs: int,
        state_idx: torch.Tensor,
        src_col: torch.Tensor,
        token_bias: torch.Tensor,
        idx_mapping: torch.Tensor | None,
    ) -> None:
        """Move each request's accepted state to its new running block before
        the forward (`precopy_mamba_align_fused_kernel`)."""
        raise NotImplementedError

    @abstractmethod
    def postprocess(
        self,
        num_reqs: int,
        num_accepted_tokens: torch.Tensor,
        state_idx: torch.Tensor,
        new_num_computed_tokens: torch.Tensor,
        idx_mapping: torch.Tensor,
    ) -> None:
        """Store the state at each block end the accepted tokens reached
        (`postprocess_mamba_fused_kernel`); `num_accepted_tokens` holds the
        counts from before that kernel reset them."""
        raise NotImplementedError


def uses_two_slot_spec_state(vllm_config: VllmConfig) -> bool:
    """Whether every Mamba layer keeps its draft window in two state slots."""
    layers = get_layers_from_vllm_config(
        vllm_config,
        MambaBase,  # type: ignore[type-abstract]
    ).values()
    return bool(layers) and all(layer.use_two_slot_spec_state for layer in layers)


def get_mamba_num_speculative_blocks(vllm_config: VllmConfig) -> int:
    """State blocks each request reserves for draft tokens."""
    # ReplaySSM verifies the whole window off one checkpoint, so it never
    # writes the baseline's per-draft-token state slots.
    if vllm_config.cache_config.use_replayssm:
        return 0
    num_spec = vllm_config.num_speculative_tokens
    # A two-slot verify writes the running block and one record block.
    if num_spec > 1 and uses_two_slot_spec_state(vllm_config):
        return 1
    return num_spec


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
