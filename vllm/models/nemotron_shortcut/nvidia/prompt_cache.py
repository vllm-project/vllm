# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import cast

from typing_extensions import override

from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.models.nemotron_shortcut.nvidia.prompt_reuse import (
    checkpoint_position,
    tail_checkpoint,
)
from vllm.utils.math_utils import round_down
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    KVCacheGroup,
    KVCacheLayerConfig,
    get_reusable_prefix_length,
    is_mamba_prefill_checkpoint_valid,
)
from vllm.v1.request import Request, RequestStatus


def use_prompt_cache(config: VllmConfig) -> bool:
    cache = config.cache_config
    return (
        cache.enable_prefix_caching
        and cache.prefix_cache_retention_interval == 0
        and not cache.enable_mamba_shared_prefix_checkpoint
        and config.kv_transfer_config is None
    )


def prompt_lookback(config: VllmConfig) -> int | None:
    """Tokens to replay for edits, or None to keep the last full page."""
    extra = config.additional_config
    key = "gdp_tail_lookback_tokens"
    if not isinstance(extra, dict) or key not in extra:
        return None
    tokens = extra[key]
    if type(tokens) is not int or tokens < 0:
        raise ValueError(f"{key} must be a non-negative integer")
    # Snapshot lookup indexes the core replay boundaries, not interior GDP keys.
    if getattr(config.cache_config, "enable_snapshot_cache", False):
        return None
    return tokens


DEFAULT_GDP_PROMPT_REFRESH_INTERVAL = 16


class GDPStateManager(MambaManager):
    """Keep evictable GDP prompt states recent while attention retains its KV."""

    @dataclass(frozen=True, slots=True)
    class Params(MambaManager.Params):
        prompt_refresh_interval: int = DEFAULT_GDP_PROMPT_REFRESH_INTERVAL
        tail_lookback_tokens: int | None = None

        def __post_init__(self) -> None:
            interval = self.prompt_refresh_interval
            if type(interval) is not int or interval not in (8, 16, 32):
                raise ValueError("gdp_prompt_refresh_interval must be 8, 16 or 32")

    _steps_since_refresh = 0

    @override
    def _select_prefill_checkpoint(
        self,
        query_start: int,
        query_end: int,
        prefill_end: int,
        num_prompt_tokens: int | None,
        retention_interval: int | None,
    ) -> int:
        exact = super()._select_prefill_checkpoint(
            query_start, query_end, prefill_end, num_prompt_tokens, retention_interval
        )
        if self.block_size != self.scheduler_block_size or not exact:
            return exact
        unit = self.block_pool.hash_block_size
        params = cast(GDPStateManager.Params, self.manager_config.params)
        if params.tail_lookback_tokens is not None and (
            num_prompt_tokens is None
            or query_end < num_prompt_tokens
            or exact
            != get_reusable_prefix_length(
                num_prompt_tokens, self.block_pool.num_hash_lookahead_tokens, unit
            )
        ):
            return exact
        pos = checkpoint_position(
            query_start, exact, self.block_size, unit, params.tail_lookback_tokens
        )
        if is_mamba_prefill_checkpoint_valid(
            query_start, query_end, pos, unit, self.prefill_checkpoint_alignment
        ):
            return pos
        return exact

    @override
    def new_step_starts(self) -> None:
        super().new_step_starts()
        params = cast(GDPStateManager.Params, self.manager_config.params)
        interval = params.prompt_refresh_interval
        self._steps_since_refresh = (self._steps_since_refresh + 1) % interval

    @override
    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        super().cache_blocks(
            request, num_tokens, retention_interval, replay_boundaries=replay_boundaries
        )
        if self._steps_since_refresh == 0:
            self._refresh_prompt(request)

    @override
    def cache_blocks_on_free(self, request: Request) -> None:
        if request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        ):
            self._refresh_prompt(request)
        super().cache_blocks_on_free(request)

    def _refresh_prompt(self, request: Request) -> None:
        computed = request.num_computed_tokens - request.num_in_flight_tokens
        if (
            computed < request.num_prompt_tokens
            or not self.has_prefill_checkpoint_blocks
            or self.cache_hit_alignment_tokens >= self.block_size
            or self.block_size != self.scheduler_block_size
        ):
            return
        pool = self.block_pool
        unit = pool.hash_block_size
        replay = get_reusable_prefix_length(
            request.num_prompt_tokens, pool.num_hash_lookahead_tokens, unit
        )
        # A suffix edit may still match the last full block. Favor exact replay.
        full = round_down(replay, self.block_size)
        params = cast(GDPStateManager.Params, self.manager_config.params)
        tail = tail_checkpoint(
            replay, self.block_size, unit, params.tail_lookback_tokens
        )
        # A later edit can invalidate the new state. Keep the actual incoming
        # checkpoint recent, even if this turn never crossed a page.
        keys = {}
        if params.tail_lookback_tokens:
            hit = self._req_hit.get(request.request_id)
            if hit is not None:
                keys[hit] = None
        for boundary in (full, tail, replay):
            idx = boundary // unit - 1
            if 0 <= idx < len(request.block_hashes):
                keys[request.block_hashes[idx]] = None
        group_ids = [self.kv_cache_group_id]
        is_protected = getattr(pool, "is_block_protected", None)
        refresh = getattr(pool, "refresh_cached_block", None)
        for key in keys:
            blocks = pool.get_cached_block(key, group_ids)
            if blocks is None:
                continue
            (block,) = blocks
            # Core owns protected blocks, including those with zero references.
            if is_protected is not None and is_protected(block):
                continue
            if refresh is not None:
                refresh(key, block)
            elif block.ref_cnt == 0:
                pool.free_block_queue.remove(block)
                pool.free_block_queue.append(block)


def gdp_config(
    config: KVCacheLayerConfig | None, vllm_config: VllmConfig
) -> KVCacheLayerConfig | None:
    if config is None or not use_prompt_cache(vllm_config):
        return config
    if config.manager_cls is not MambaManager:
        raise RuntimeError(
            f"Expected MambaManager, got {config.manager_cls.__name__}. "
            "Revisit the Nemotron Shortcut checkpoint workaround for #61281."
        )
    params = asdict(config.manager_config.params)
    params["tail_lookback_tokens"] = prompt_lookback(vllm_config)
    extra = vllm_config.additional_config
    key = "gdp_prompt_refresh_interval"
    if isinstance(extra, dict) and key in extra:
        params["prompt_refresh_interval"] = extra[key]
    return replace(config, manager_config=GDPStateManager.config(**params))


class ShortcutAttentionManager(FullAttentionManager):
    @dataclass(frozen=True, slots=True)
    class Params(FullAttentionManager.Params):
        tail_lookback_tokens: int

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        self._resume: dict[str, int] = {}

    @override
    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        super().add_local_computed_blocks(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )
        if new_computed_blocks and num_local_computed_tokens % self.block_size:
            self._resume[request_id] = num_local_computed_tokens

    @override
    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._resume.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)

    @override
    def reset_prefix_cache(self) -> None:
        self._resume.clear()
        super().reset_prefix_cache()

    @override
    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        req_id = request.request_id
        before = self.num_cached_block.get(req_id, 0)
        super().cache_blocks(
            request, num_tokens, retention_interval, replay_boundaries=replay_boundaries
        )
        if self.block_size != self.scheduler_block_size:
            return
        # Re-register partial keys when a full page replaces the private copy.
        promoted = before != self.num_cached_block.get(req_id, 0)
        if not promoted and request.num_computed_tokens >= request.num_prompt_tokens:
            return
        pool = self.block_pool
        unit = pool.hash_block_size
        exact = get_reusable_prefix_length(
            request.num_prompt_tokens, pool.num_hash_lookahead_tokens, unit
        )
        if num_tokens < exact:
            return
        params = cast(ShortcutAttentionManager.Params, self.manager_config.params)
        tail = tail_checkpoint(
            exact, self.block_size, unit, params.tail_lookback_tokens
        )
        resume = self._resume.get(req_id, 0)
        for pos in (tail, resume):
            page, offset = divmod(pos, self.block_size)
            if not offset or pos >= exact or (page == 0 and not resume):
                continue
            pool.cache_partial_block(
                request,
                self.req_to_blocks[req_id][page],
                pos,
                self.kv_cache_group_id,
                self.block_size,
            )


def attention_config(
    layer: KVCacheLayerConfig, config: VllmConfig
) -> KVCacheLayerConfig:
    if not use_prompt_cache(config) or layer.manager_cls is not FullAttentionManager:
        return layer
    lookback = prompt_lookback(config)
    if not lookback or lookback >= layer.spec.block_size:
        return layer
    params = asdict(layer.manager_config.params)
    manager = ShortcutAttentionManager.config(**params, tail_lookback_tokens=lookback)
    return replace(layer, manager_config=manager)


class ShortcutAttention(Attention):
    @override
    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        layer = super().get_kv_cache_config(vllm_config)
        return attention_config(layer, vllm_config) if layer is not None else None
