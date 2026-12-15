# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core's side of a P/D handoff. The scheduler holds a `HandoffPlanner` over
its connector's handoff side and calls it next to the connector."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.handoff.interface import (
    GPUBlocks,
    GroupBlocks,
    IncomingTransfer,
    KVHandoffConnector,
    RequestFinished,
    RequestInfo,
)
from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    sliding_window_transfer_blocks,
    ssm_state_block_index,
)
from vllm.logger import init_logger
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


class HandoffBlocks:
    """The blocks of each transfer group that a handoff carries. A
    sliding-window group keeps the blocks its window reaches (the KV cache
    manager frees the others only when the request finishes), a Mamba group
    its running-state slot, any other group every block."""

    def __init__(self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"):
        self._kv_cache_config = kv_cache_config
        # Without the hybrid manager every group is laid out as full attention.
        groups = kv_cache_config.transfer_groups
        hybrid = not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
        self._window_blocks = [
            sliding_window_transfer_blocks(g) if hybrid else 0 for g in groups
        ]
        self._spec_blocks = [
            g.manager_config.params.num_speculative_blocks
            if hybrid and isinstance(g.manager_config.params, MambaManager.Params)
            else None
            for g in groups
        ]

    def __call__(
        self,
        block_ids: BlockIds,
        first_blocks: Sequence[int] | None = None,
        clip_state: bool = True,
    ) -> GPUBlocks:
        """`block_ids[g]` are a request's blocks in KV cache group `g` from
        position `first_blocks[g]` (default 0). Without `clip_state` a Mamba
        group keeps every block, for per-step lists of new blocks."""
        if len(block_ids) == 0:
            return ()
        config = self._kv_cache_config
        groups = []
        for i, (group_id, ids) in enumerate(
            zip(config.transfer_group_ids, config.select_transfer_block_ids(block_ids))
        ):
            first = first_blocks[group_id] if first_blocks else 0
            if n := self._window_blocks[i]:
                first += max(0, len(ids) - n)
                ids = ids[-n:]
            elif clip_state and ids and (n_spec := self._spec_blocks[i]) is not None:
                state = ssm_state_block_index(len(ids), n_spec)
                first += state
                ids = ids[state : state + 1]
            groups.append(GroupBlocks(group_id, first, ids))
        return tuple(groups)


class HandoffPlanner:
    """Plans a handoff connector's transfers: which prompt tokens a request
    hands off and which blocks carry them.

    A prefill handed off to a peer (`do_remote_decode`) stops short of its
    prompt's end by the tokens its decoder recomputes. A request a peer offers
    KV for loads the peer's tokens past its local prefix hit, once; while the
    offer is pending, the handoff loads the request if it can, and the V1
    connector only otherwise. A request that finishes with its KV complete is
    offered to a peer.
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        connector: KVHandoffConnector,
        kv_cache_manager: "KVCacheManager | None" = None,
    ):
        assert vllm_config.kv_transfer_config is not None
        self._vllm_config = vllm_config
        self._kv_cache_config = kv_cache_config
        self._connector = connector
        self._kv_cache_manager = kv_cache_manager
        self._has_mamba = kv_cache_config.has_mamba_layers
        self._bounded_replay = any(
            g.prefix_replay_tokens > 0 for g in kv_cache_config.kv_cache_groups
        )
        # Opt-in, see `_num_backoff_tokens`. P and D must agree on it.
        self._checkpoint_backoff = bool(
            vllm_config.kv_transfer_config.get_from_extra_config(
                "mamba_checkpoint_backoff", False
            )
        )
        self.transfer_blocks = HandoffBlocks(vllm_config, kv_cache_config)
        # Offers of requests whose load is not planned yet.
        self._incoming: dict[str, IncomingTransfer] = {}
        # Requests whose last match loads from the peer.
        self._loading: set[str] = set()

    def has_offer(self, request: "Request") -> bool:
        """Whether a peer offers KV that the request has not loaded yet."""
        return request.request_id in self._incoming

    def loads(self, request: "Request") -> bool:
        """Whether the request's external tokens, as last matched, come from
        the peer."""
        return request.request_id in self._loading

    def on_new_request(self, request: "Request") -> None:
        params = request.kv_transfer_params
        if not params:
            return
        if params.get("do_remote_decode"):
            self._truncate(request, params)
        transfer = self._connector.incoming(RequestInfo(request.request_id, params))
        if transfer is not None:
            self._incoming[request.request_id] = transfer

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        self._loading.discard(request.request_id)
        transfer = self._incoming.get(request.request_id)
        if transfer is None:
            return 0, False
        count = self._num_incoming_tokens(request, transfer) - num_computed_tokens
        if count < max(transfer.min_tokens, 1):
            return 0, False
        self._loading.add(request.request_id)
        return count, True

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> bool:
        """Plan the load of a request with a pending offer, once: its
        `num_external_tokens` if they come from the peer, else nothing, which
        lets the peer release its KV. Returns whether they come from the
        peer."""
        if self._incoming.pop(request.request_id, None) is None:
            return False
        params = request.kv_transfer_params
        assert params is not None
        loads = self.loads(request)
        num_tokens = num_external_tokens if loads else 0
        dst: GPUBlocks = ()
        if num_tokens > 0:
            unhashed = blocks.get_unhashed_block_ids_all_groups()
            dst = self.transfer_blocks(
                unhashed,
                [len(group) - len(ids) for group, ids in zip(blocks.blocks, unhashed)],
            )
        self._connector.load(RequestInfo(request.request_id, params), num_tokens, dst)
        return loads

    def request_finished(
        self, request: "Request", block_ids: BlockIds
    ) -> tuple[bool, dict | None]:
        """Whether the request's blocks stay allocated for a peer, and the
        kv_transfer_params to return to the client."""
        params = request.kv_transfer_params
        if not params:
            return False, None
        self._loading.discard(request.request_id)
        result = self._offer(
            request, RequestInfo(request.request_id, params), block_ids
        )
        self._connector.on_events((RequestFinished(request.request_id),))
        return result

    def _offer(
        self, request: "Request", info: RequestInfo, block_ids: BlockIds
    ) -> tuple[bool, dict | None]:
        """Release a finished request's pending offer, or offer its KV to a
        peer if it is complete."""
        if self._incoming.pop(request.request_id, None) is not None:
            # Finished before its load was planned, e.g. aborted while waiting.
            self._connector.load(info, 0, ())
            return False, None
        if request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            return False, None
        blocks = self.transfer_blocks(block_ids)
        held = any(g.block_ids for g in blocks)
        transfer = self._connector.outgoing(
            info, request.num_computed_tokens if held else 0, blocks
        )
        if transfer is None:
            return False, None
        return held, transfer.kv_transfer_params

    def get_loaded_kv_cache_group_ids_for_prefix(
        self, request: "Request", end_token: int
    ) -> tuple[int, ...]:
        """The groups a load from the peer restores: every transfer group."""
        return self._kv_cache_config.transfer_group_ids

    def get_external_cache_hit_sources(
        self, request: "Request", num_external_tokens: int
    ) -> dict[CacheHitSource, int]:
        return {CacheHitSource.P2P: num_external_tokens} if num_external_tokens else {}

    def _min_backoff(self) -> int:
        """Trailing prompt tokens a handed-off prefill never computes.

        Mamba needs h(N-1) so the decoder can derive h(N) itself. A sliding
        window under bounded replay is not replayed after a load, so it must
        be laid out for the token the decoder recomputes. Multi-module MTP
        keeps its whole lookahead window off the prefill, which would
        otherwise embed the unverified drafts in the MTP layer's KV cache. The
        decoder would never rebuild them, because the update is sized by the
        rejection count, which is zero for the first decode.
        """
        return max(
            1 if self._has_mamba or self._bounded_replay else 0,
            self._vllm_config.num_reprefillable_tokens,
        )

    def _num_backoff_tokens(self, num_prompt_tokens: int) -> int:
        """Trailing prompt tokens a handed-off prefill skips and its decoder
        recomputes: `_min_backoff()`. With `mamba_checkpoint_backoff`, it is
        widened for a prefix-cached Mamba model down to the last checkpoint a
        local prefill would cache. P then backs off up to one block and sends
        a state that sits on a checkpoint; D recomputes the tail and caches
        that state, so later D-local turns of the conversation hit it. Without
        it, D holds no prefix-cached state for the prompt, but its steps stay
        decode-only."""
        backoff = self._min_backoff()
        if backoff and num_prompt_tokens <= backoff:
            return 0
        if not self._checkpoint_backoff:
            return backoff
        assert self._kv_cache_manager is not None
        # A prefill of n tokens checkpoints at or below n - 1; shift n so the
        # cut also clears a wider backoff window (multi-module MTP).
        checkpoint = self._kv_cache_manager.get_state_checkpoint_tokens(
            num_prompt_tokens - backoff + 1
        )
        if checkpoint > 0:
            return num_prompt_tokens - checkpoint
        return backoff

    def _truncate(self, request: "Request", params: dict[str, Any]) -> None:
        """Drop the trailing `_num_backoff_tokens()` prompt tokens of a
        prefill handed off to a peer, which stops short of what the decoder
        recomputes, and mark it `_p_side_truncated`."""
        backoff = self._num_backoff_tokens(request.num_prompt_tokens)
        if (
            not backoff
            or params.get("_p_side_truncated")
            # A request that skips reading external KV (prompt logprobs)
            # loads nothing on the decoder, which recomputes past its local hit.
            or request.skip_reading_external_kv
        ):
            return
        if request.prompt_token_ids is not None:
            del request.prompt_token_ids[-backoff:]
        elif request.prompt_embeds is not None:
            request.prompt_embeds = request.prompt_embeds[:-backoff]
        else:
            return
        del request._all_token_ids[-backoff:]
        request.num_prompt_tokens -= backoff
        request.max_tokens = 1
        hash_block_size = self._kv_cache_config.hash_block_size
        assert hash_block_size is not None
        request.truncate_block_hashes(
            hash_block_size, self._vllm_config.num_hash_lookahead_tokens
        )
        params["_p_side_truncated"] = True

    def _num_incoming_tokens(
        self, request: "Request", transfer: IncomingTransfer
    ) -> int:
        """The prompt tokens to load from the peer.

        A prefill (`do_remote_decode`) loading the decoder's KV of an earlier
        turn takes what the peer offers of its prompt, which already stops at
        the handoff point. A decoder mirrors the cut of its prefill. The
        prefill's own count, if it reports one, wins when the two disagree
        (e.g. a heterogeneous P that cuts at a different Mamba checkpoint);
        that only costs a prefix-cache entry.
        """
        assert request.kv_transfer_params is not None
        if request.kv_transfer_params.get("do_remote_decode"):
            return min(transfer.num_tokens or 0, request.num_prompt_tokens)
        num_prompt_tokens = len(request.prompt_token_ids or [])
        backoff = self._min_backoff()
        max_tokens = (
            num_prompt_tokens - backoff
            if backoff and num_prompt_tokens > backoff
            else num_prompt_tokens
        )
        if request.skip_reading_external_kv:
            # P doesn't truncate these, see `_truncate`.
            return max_tokens
        expected = num_prompt_tokens - self._num_backoff_tokens(num_prompt_tokens)
        remote_num_tokens = transfer.num_tokens
        if not remote_num_tokens or remote_num_tokens == expected:
            return expected
        if remote_num_tokens <= max_tokens or not self._has_mamba:
            # Attention KV is valid for any prefix of what P computed, and a
            # recurrent state is valid exactly at P's count.
            logger.warning_once(
                "Prefiller stopped at %d of %d prompt tokens, but this decoder "
                "expected %d; outputs are correct but the transferred state may "
                "not be prefix-cached. Check that P and D run the same vLLM "
                "version, block size, speculative config and "
                "mamba_checkpoint_backoff setting.",
                remote_num_tokens,
                num_prompt_tokens,
                expected,
            )
            return min(remote_num_tokens, max_tokens)
        # The recurrent state sits past the tokens this decoder must recompute
        # and can't be rewound.
        logger.warning_once(
            "Prefiller computed %d of %d prompt tokens, more than this decoder "
            "can load (%d) for a recurrent model; recomputing the prompt "
            "locally. Check that P and D agree on the speculative config.",
            remote_num_tokens,
            num_prompt_tokens,
            max_tokens,
        )
        return 0
