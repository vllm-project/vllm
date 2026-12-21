# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Scheduler-side logic for MooncakeStoreConnector."""

from collections import OrderedDict
from collections.abc import Sequence

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator import (
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (  # noqa: E501
    BoundaryPut,
    LoadSpec,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    ReqMeta,
    RequestTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (  # noqa: E501
    DEFAULT_PRUNE_DELAY_S,
    EarlyLoadClient,
    LookupKeyClient,
    early_load_supported,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BLOCK_FREE_CLOCK, BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
    get_mamba_prefill_checkpoint_position,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

logger = init_logger(__name__)

# lag1 origin entries kept (one per stored boundary state, oldest dropped first).
_STATE_ORIGIN_CAPACITY = 1 << 18
# Store loads one request may fail before it stops reading the store and
# recomputes its prefix: a retry covers an object evicted between the lookup
# and the load (the lookup then finds a shorter hit); a store whose gets keep
# failing (e.g. a size mismatch) would otherwise look the request up and load
# it again on every admission, and it would never run.
MAX_FAILED_LOADS_PER_REQUEST = 2


def _new_req_prefill_tokens(request: NewRequestData) -> list[int]:
    """Tokens this prefill will compute KV for.

    Under the v2 model runner, resumed-from-preemption requests appear in
    ``scheduled_new_reqs`` with ``prefill_token_ids`` set to the request's full
    token list (prompt + previously-generated). For all other cases this falls
    back to the original prompt.
    """
    if request.prefill_token_ids is not None:
        return request.prefill_token_ids
    assert request.prompt_token_ids is not None
    return request.prompt_token_ids


def _partial_tail_non_mamba_puts(
    coord: MooncakeStoreCoordinator,
    req_meta: ReqMeta,
    block_sizes: Sequence[int],
) -> list[BoundaryPut]:
    """Locate the non-Mamba blocks a partial-tail save publishes.

    A later request resumes at the prompt's Mamba checkpoint (``boundary``) only
    if both pieces of KV are stored:

    - Mamba groups: the state at ``boundary``, handed off by the core as a
      boundary put of its own, so Mamba groups are not listed here.
    - Other groups: the KV from the last LCM-aligned normal save up to
      ``boundary`` plus the group's EAGLE proof margin (``proof_end``). Each
      block is keyed by the hash at its end, clipped to ``proof_end``.

    Groups whose proof is not computed yet are omitted. For example, with LCM
    16, blocks of 4 tokens, and a checkpoint at 44, the full-attention blocks
    are 8-10, keyed at 36, 40 and 44.

    A Mamba state handed off at any other position, i.e. a shared-prefix
    junction (``--enable-mamba-shared-prefix-checkpoint``), adds no puts here;
    sliding-window groups get their tail there from ``_state_window_tail_puts``.

    ``block_sizes`` are the per-group block sizes, indexed like
    ``req_meta.block_ids``.
    """
    mamba_tails = [
        put.num_tokens
        for put in req_meta.boundary_puts or []
        if put.group_id in coord.mamba_group_ids
        and put.num_tokens % block_sizes[put.group_id]
    ]
    # The tail is due on the save that first covers the prompt, or when Mamba
    # hands off its checkpoint state.
    if not mamba_tails and not req_meta.publish_partial_tail:
        return []
    prompt_tokens = req_meta.num_prompt_tokens
    completed = req_meta.completed_token_len
    assert prompt_tokens is not None and completed is not None
    hash_block_size = coord.hash_block_size
    # Core drops the Mamba checkpoint whenever EAGLE block drop is on, whichever
    # groups carry the eagle flag.
    boundary = get_mamba_prefill_checkpoint_position(
        prompt_tokens, hash_block_size, coord.use_eagle
    )
    # Any other sub-block Mamba hand-off is a shared-prefix junction. Its
    # attention KV, EAGLE proof included, ends on an attention block end no later
    # than this checkpoint's proof, so the normal and prompt-tail saves store it.
    if not req_meta.publish_partial_tail and boundary not in mamba_tails:
        return []
    num_hashes = len(req_meta.block_hashes)
    if boundary == 0 or boundary // hash_block_size > num_hashes:
        return []
    start = boundary // coord.lcm_block_size * coord.lcm_block_size
    puts: list[BoundaryPut] = []
    for group_id, block_size in enumerate(block_sizes):
        if group_id in coord.mamba_group_ids:
            continue
        proof_end = boundary + coord.eagle_proof_margin_by_group.get(group_id, 0)
        if proof_end > completed or proof_end // hash_block_size > num_hashes:
            continue
        group_blocks = req_meta.block_ids[group_id]
        for block_idx in range(start // block_size, cdiv(proof_end, block_size)):
            if block_idx >= len(group_blocks):
                break
            block_id = group_blocks[block_idx]
            if block_id == NULL_BLOCK_ID:
                continue
            num_tokens = min((block_idx + 1) * block_size, proof_end)
            puts.append(BoundaryPut(group_id, block_id, num_tokens))
    return puts


def _state_window_tail_puts(
    coord: MooncakeStoreCoordinator,
    req_meta: ReqMeta,
    block_sizes: Sequence[int],
) -> list[BoundaryPut]:
    """Locate the sliding-window tails ending at the Mamba states a job stores.

    A store hit lands only where every group hits. A sliding-window group hits
    at a boundary only with its window tail, the blocks ending there
    (``coord.window_tail_blocks``), but the normal save keeps a tail only at
    the prompt's replay boundary (``store_mask``). So a Mamba state stored
    anywhere else, i.e. a shared-prefix junction or the extra pre-tail
    checkpoint (``--mamba-extra-tail-checkpoint-tokens``), could not be hit.
    As the local prefix cache does (``SlidingWindowManager.cache_blocks`` with
    ``tails_at_state_boundaries``), put the tail ending at each Mamba state
    this job stores. Tails the normal or partial-tail saves already hold are
    put again under the same keys, which the worker dedupes against the store.

    Blocks past this step's computed prefix and null (already freed) blocks
    are skipped. ``block_sizes`` are the per-group block sizes, indexed like
    ``req_meta.block_ids``.
    """
    if not coord.window_tail_blocks:
        return []
    boundaries = {
        put.num_tokens
        for put in req_meta.boundary_puts or []
        if put.group_id in coord.mamba_group_ids
    }
    if not boundaries:
        return []
    completed = req_meta.completed_token_len
    num_hashes = len(req_meta.block_hashes)
    puts: list[BoundaryPut] = []
    for group_id, need in coord.window_tail_blocks.items():
        block_size = block_sizes[group_id]
        # With EAGLE the tail ends on the block past the boundary.
        shift = int(group_id in coord.eagle_group_ids)
        tail_blocks: set[int] = set()
        for boundary in boundaries:
            end = boundary // block_size + shift
            tail_blocks.update(range(max(0, end - need), end))
        group_blocks = req_meta.block_ids[group_id]
        for block_idx in sorted(tail_blocks):
            num_tokens = (block_idx + 1) * block_size
            if (
                block_idx >= len(group_blocks)
                or (completed is not None and num_tokens > completed)
                or num_tokens // coord.hash_block_size > num_hashes
            ):
                continue
            block_id = group_blocks[block_idx]
            if block_id != NULL_BLOCK_ID:
                puts.append(BoundaryPut(group_id, block_id, num_tokens))
    return puts


def _non_mamba_boundary_puts(
    coord: MooncakeStoreCoordinator,
    req_meta: ReqMeta,
    block_sizes: Sequence[int],
) -> list[BoundaryPut]:
    """The partial-tail puts plus the window tails at the job's Mamba states,
    each block once."""
    return list(
        dict.fromkeys(
            [
                *_partial_tail_non_mamba_puts(coord, req_meta, block_sizes),
                *_state_window_tail_puts(coord, req_meta, block_sizes),
            ]
        )
    )


class MooncakeStoreScheduler:
    """Scheduler-side component for MooncakeStoreConnector."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        assert vllm_config.kv_transfer_config is not None
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        kvc_extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.load_async = kvc_extra_config.get("load_async", True)
        self.lookup_async = kvc_extra_config.get("lookup_async", False)
        # Probe the store only above the local GPU hit (fine-grained lookups).
        self.lookup_from_local_hit = bool(
            kvc_extra_config.get("lookup_from_local_hit", False)
        )
        # Remove a request's resume-point state once its next one is stored.
        self.prune_superseded_checkpoints = bool(
            kvc_extra_config.get("prune_superseded_checkpoints", False)
        )
        # req_id -> prefix length it resumed from (pruned once superseded).
        self._resume_tokens: dict[str, int] = {}
        # Which resume state to prune once a request stores a newer one:
        # "resume" (the one it resumed from) or "lag1" (the one that state's
        # producer resumed from, keeping each chain's previous resume point for
        # ``prune_lag_ttl_s``, so a request diverging a little before the
        # previous prompt's end still finds a state at or before its divergence).
        self.prune_policy = kvc_extra_config.get("prune_policy", "resume")
        if self.prune_policy not in ("resume", "lag1"):
            raise ValueError(f"Unknown prune_policy {self.prune_policy!r}")
        self._prune_delay_s = float(
            kvc_extra_config.get("prune_delay_s", DEFAULT_PRUNE_DELAY_S)
        )
        self._prune_lag_ttl_s = float(kvc_extra_config.get("prune_lag_ttl_s", 330.0))
        # Store only the Mamba (KDA) boundary states at or after the last block
        # boundary <= (prefill end - this many tokens); 0 (default) = every
        # retained boundary state. A long prefill retains a state at every
        # block boundary it crosses, but later turns resume from the prompt-tail
        # checkpoint (or, for re-rendered tails, the extra-tail checkpoint
        # ``mamba_extra_tail_checkpoint_tokens`` before it), almost never from
        # the interior boundaries, whose 465 MB states then only displace prefix
        # KV in the host tier. Set it to mamba_extra_tail_checkpoint_tokens + 128
        # to keep exactly the tail and extra-tail states. Lookups already treat
        # a boundary without its state key as no hit, so this only drops puts.
        self._state_tail_tokens = int(
            kvc_extra_config.get("store_state_tail_tokens", 0)
        )
        if self._state_tail_tokens > 0:
            logger.info(
                "Mooncake store keeps boundary states from the last block "
                "boundary <= prefill end - %d tokens only",
                self._state_tail_tokens,
            )
        self._state_window_dropped = 0
        # lag1: hash of the prefix ending at a stored boundary state -> the
        # resume point of the request that produced it (bounded, oldest first).
        self._state_origin: OrderedDict[bytes, int] = OrderedDict()
        self._req_origin_tokens: dict[str, int] = {}
        if self.prune_superseded_checkpoints and self.prune_policy != "resume":
            logger.info(
                "Mooncake prune policy %s (lag TTL %.0f s)",
                self.prune_policy,
                self._prune_lag_ttl_s,
            )
        # Store-side shared-prefix junction: pin request.shared_prefix_boundary
        # where the store's full-attention hit runs at least this many tokens
        # past the reusable hit (0 = off). Needs
        # --enable-mamba-shared-prefix-checkpoint to take effect.
        self.store_junction_min_gap = int(
            kvc_extra_config.get("store_junction_min_gap", 0)
        )
        self._junction_stats = [0, 0, 0]  # lookups with attn hit, pinned, pinned tokens
        if self.store_junction_min_gap > 0:
            logger.info(
                "Mooncake store junction detection on (min gap %d tokens)",
                self.store_junction_min_gap,
            )
        # Skips lookup CPU cost on instances that never load KV from the store.
        self.enable_lookup = kvc_extra_config.get("enable_lookup", True)
        # req_id -> store loads that failed; past MAX_FAILED_LOADS_PER_REQUEST
        # the request recomputes without the store.
        self._failed_loads: dict[str, int] = {}
        # Requests with a load issued and not yet reported back (a failure is
        # counted once per load).
        self._open_loads: set[str] = set()
        self._num_failed_loads = 0
        self._num_load_fallbacks = 0
        # Test only (revert switch, kv_connector_extra_config
        # "debug_unbounded_load_retries"): retry failed loads without bound.
        self._unbounded_load_retries = bool(
            kvc_extra_config.get("debug_unbounded_load_retries", False)
        )
        self.save_decode_cache = kvc_extra_config.get("save_decode_cache", False)
        kv_event_config = vllm_config.kv_events_config
        self.enable_kv_events = bool(
            kv_event_config and kv_event_config.enable_kv_cache_events
        )
        self.client = LookupKeyClient(vllm_config)
        self.kv_cache_config = kv_cache_config
        self._store_group_ids = kv_cache_config.prefix_cacheable_group_ids
        # Map scheduler group IDs to store group indices. Groups outside the
        # store projection, such as the QSA ring, map to None and are skipped.
        self._store_group_id_by_kv_cache_group_id = {
            group_id: store_group_id
            for store_group_id, group_id in enumerate(self._store_group_ids)
        }
        store_groups = kv_cache_config.prefix_cacheable_groups

        # Align with the engine's own scheduler_block_size and hash_block_size.
        self._block_size, self._hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        mamba_groups = {
            group_id: group.kv_cache_spec
            for group_id, group in enumerate(store_groups)
            if isinstance(group.kv_cache_spec, MambaSpec)
        }
        self._boundary_state_group_ids = frozenset(mamba_groups)

        # Mirrors MooncakeStoreConnector._capacity_only.
        self._capacity_only = (
            self.kv_role == "kv_consumer"
            and not self.enable_lookup
            and not self.save_decode_cache
        )
        self._store_coord: MooncakeStoreCoordinator | None = None
        self.enable_partial_hash_hits = False
        if not self._capacity_only:
            assert all(
                spec.mamba_cache_mode == "align" for spec in mamba_groups.values()
            ), "MooncakeStoreScheduler requires mamba_cache_mode='align'"
            self._store_coord = MooncakeStoreCoordinator.from_kv_cache_config(
                kv_cache_config, vllm_config, self._block_size, self._hash_block_size
            )
            self.enable_partial_hash_hits = self._store_coord.enable_partial_hash_hits

        self._gpu_block_pool: BlockPool | None = None
        # Store groups packed as slots of the shared pool's blocks: their block
        # IDs are slot IDs of their own pools (bind_group_block_pools).
        self._slot_group_ids = frozenset(
            store_group_id
            for store_group_id, group in enumerate(store_groups)
            if group.blocks_per_pool_block > 1
        )
        self._slot_pools: dict[int, BlockPool] = {}
        self._num_workers = vllm_config.parallel_config.world_size
        self._next_store_job_id = 0
        # store_job_id -> (referenced block ids, ranks yet to report completion)
        self._pinned_saves: dict[int, tuple[list[int], int]] = {}
        # store_job_id -> slot group -> referenced slot ids, released with the
        # job's _pinned_saves entry.
        self._pinned_slots: dict[int, dict[int, list[int]]] = {}

        # Early loads: handed to the worker when their blocks are allocated
        # (early_load_supported); a load whose blocks an in-flight step may
        # still use goes with the step's metadata instead.
        self._early_loads: EarlyLoadClient | None = None
        if (
            not self._capacity_only
            and self.load_async
            and kv_cache_config.hisparse_host_num_blocks is None
            and early_load_supported(vllm_config)
        ):
            self._early_loads = EarlyLoadClient(vllm_config)
            logger.info("Mooncake early loads on (issued at schedule time)")
        # Same-step loads: an early load lands within the step already in
        # flight, so the request can compute in its admission step; the worker
        # waits for the load right before that step's forward.
        self.load_same_step = self._early_loads is not None and bool(
            kvc_extra_config.get("load_same_step", False)
        )
        self._same_step_confirmed: set[str] = set()
        self._same_step_load_ids: list[str] = []
        # Tokens per block of each KV cache group (indexes the request's blocks).
        self._group_block_sizes = [
            group.kv_cache_spec.block_size for group in kv_cache_config.kv_cache_groups
        ]

        # Per-request state
        self.load_specs: dict[str, LoadSpec] = {}  # to be loaded
        self._request_trackers: dict[str, RequestTracker] = {}  # scheduled new requests
        self._unfinished_requests: dict[str, tuple[Request, tuple[list[int], ...]]] = {}
        self._unfinished_request_ids: set[str] = set()
        self._finished_partial_tail_metas: dict[str, ReqMeta] = {}

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        self._gpu_block_pool = gpu_block_pool

    def bind_group_block_pools(self, block_pools: Sequence[BlockPool]) -> None:
        """Bind the block pool of every KV cache group, by KV cache group ID."""
        self._slot_pools = {
            store_group_id: block_pools[self._store_group_ids[store_group_id]]
            for store_group_id in self._slot_group_ids
        }

    def _split_slot_ids(
        self, block_ids: Sequence[tuple[int, int]]
    ) -> tuple[list[int], dict[int, list[int]]]:
        """Split ``(store group, block ID)`` pairs into the shared pool's block
        IDs and the slot groups' slot IDs, each without repeats."""
        shared: list[int] = []
        slots: dict[int, list[int]] = {}
        for group_id, block_id in block_ids:
            if group_id in self._slot_group_ids:
                slots.setdefault(group_id, []).append(block_id)
            else:
                shared.append(block_id)
        return list(dict.fromkeys(shared)), {
            group_id: list(dict.fromkeys(ids)) for group_id, ids in slots.items()
        }

    def _pin_slots(self, store_job_id: int, slot_ids: dict[int, list[int]]) -> None:
        if not slot_ids:
            return
        assert self._slot_pools.keys() == self._slot_group_ids, (
            "Slot groups' block pools must be bound before any store job"
        )
        self._pinned_slots[store_job_id] = slot_ids
        for group_id, ids in slot_ids.items():
            pool = self._slot_pools[group_id]
            pool.touch([pool.blocks[slot_id] for slot_id in ids])

    def _looks_up(self, request: Request) -> bool:
        """Whether ``get_num_new_matched_tokens`` queries the store at all."""
        if not self.enable_lookup:
            return False
        align = (
            self._hash_block_size if self.enable_partial_hash_hits else self._block_size
        )
        return request.num_tokens >= align

    def on_request_arrival(self, request: Request) -> None:
        """Start the store lookup of a request as it arrives at the engine core
        (input thread), so its result is ready at its first schedule.

        Same lookup the first schedule would start (``get_num_new_matched_tokens``
        reads it through the same client and drops it at admission or finish).
        Not started when that lookup's inputs are only known at schedule time:
        with ``lookup_from_local_hit`` it probes above the local GPU hit, and a
        resumable (streaming) request's block hashes are rebuilt by the
        scheduler. Those keep the lookup at their first schedule. A KV cleanup
        marker (``abort_immediately``) is never scheduled, so never looked up.
        """
        if (
            self.lookup_from_local_hit
            or request.resumable
            or request.abort_immediately
            or not self._looks_up(request)
        ):
            return
        self.client.prefetch(
            request.request_id, request.num_tokens, request.block_hashes, request
        )

    def on_new_request(self, request: Request) -> None:
        """The scheduler took ``request`` in: its arrival lookup, if any, is now
        an ordinary admission lookup."""
        self.client.adopt(request.request_id, request)

    def on_request_arrival_handled(self, request: Request) -> None:
        """Drop the arrival lookup of a request the scheduler did not take in."""
        self.client.release_unadopted(request.request_id, request)

    def peek_external_hit(self, request: Request) -> int | None:
        if not self.lookup_async or not self._looks_up(request):
            return None
        return self.client.peek_hit(request.request_id)

    def lookup_in_flight(self, request: Request) -> bool:
        """Whether ``request``'s async store lookup is still running."""
        if not self.lookup_async or not self._looks_up(request):
            return False
        return self.client.lookup_in_flight(request.request_id)

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Check for external KV cache hit.

        Returns ``(None, False)`` when an async lookup is still in flight,
        signaling the scheduler to retry this request on a later step.
        """
        # Fine-grained hits may land on a hash boundary inside a block; without
        # partial hits, prefixes shorter than one physical block are skipped.
        if not self._looks_up(request):
            return 0, False
        if (
            self._failed_loads.get(request.request_id, 0)
            >= MAX_FAILED_LOADS_PER_REQUEST
            and not self._unbounded_load_retries
        ):
            # Its loads keep failing: recompute instead of loading again.
            return 0, False

        lookup_kwargs = {}
        if self.lookup_from_local_hit and num_computed_tokens > 0:
            lookup_kwargs["known_prefix_tokens"] = num_computed_tokens
        lookup_result = self.client.lookup(
            request.request_id,
            request.num_tokens,
            request.block_hashes,
            non_block=self.lookup_async,
            **lookup_kwargs,
        )
        if (
            lookup_result is not None
            and lookup_result.known_prefix_tokens > num_computed_tokens
        ):
            # The local hit shrank (eviction) after the lookup trusted it, so
            # the store was not probed between the two: probe again from the
            # current local hit. Block on it, since deferring the request would
            # trip the core's pending-lookup timeout (counted from the first
            # lookup) and recompute the whole prefix.
            self.client.discard(request.request_id)
            lookup_result = self.client.lookup(
                request.request_id,
                request.num_tokens,
                request.block_hashes,
                non_block=False,
                **lookup_kwargs,
            )
        if lookup_result is None:
            # Lookup not ready yet; scheduler will retry on a later step.
            return None, False
        num_external_hit_tokens = lookup_result.hit_length
        if self.store_junction_min_gap > 0 and lookup_result.attn_hit_length:
            self._maybe_pin_store_junction(
                request,
                lookup_result.attn_hit_length,
                max(num_external_hit_tokens, num_computed_tokens),
            )

        if num_external_hit_tokens < num_computed_tokens:
            need_to_allocate = 0
        else:
            need_to_allocate = num_external_hit_tokens - num_computed_tokens

        logger.debug(
            "Reqid: %s, Total tokens %d, kvpool hit tokens: %d, need to load: %d",
            request.request_id,
            request.num_tokens,
            num_external_hit_tokens,
            need_to_allocate,
        )

        if need_to_allocate <= 0:
            return 0, False

        self.load_specs[request.request_id] = LoadSpec(
            vllm_cached_tokens=num_computed_tokens,
            kvpool_cached_tokens=num_external_hit_tokens,
            can_load=False,
            tail_key_boundaries=lookup_result.tail_key_boundaries,
        )

        # A same-step load is synchronous for the scheduler (the request computes
        # in this step); it falls back to async if the request cannot.
        return need_to_allocate, self.load_async and not self.load_same_step

    def load_lands_before_step(self, request: Request) -> bool:
        return self.load_same_step and request.request_id in self.load_specs

    def confirm_load_before_step(self, request: Request) -> None:
        self._same_step_confirmed.add(request.request_id)

    def _maybe_pin_store_junction(
        self, request: Request, attn_hit: int, reusable: int
    ) -> None:
        """Pin a shared-prefix junction at the store's full-attention hit, as
        ``KVCacheManager.get_computed_blocks`` does for a local hit, so this
        request checkpoints the Mamba state there and later siblings that share
        the prefix resume from it instead of recomputing it."""
        stats = self._junction_stats
        stats[0] += 1
        junction = attn_hit // self._hash_block_size * self._hash_block_size
        if (
            junction - reusable >= self.store_junction_min_gap
            and junction < request.num_prompt_tokens
            and junction > request.shared_prefix_boundary
        ):
            request.shared_prefix_boundary = junction
            stats[1] += 1
            stats[2] += junction - reusable
            if stats[1] % 200 == 1:
                logger.info(
                    "Mooncake store junctions: %d pinned of %d attn-deeper lookups, "
                    "mean gap %.0f tokens (last: junction %d, reusable %d, prompt %d)",
                    stats[1],
                    stats[0],
                    stats[2] / stats[1],
                    junction,
                    reusable,
                    request.num_prompt_tokens,
                )

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ):
        """Update state after block allocation."""
        same_step = request.request_id in self._same_step_confirmed
        self._same_step_confirmed.discard(request.request_id)
        # Admitted: its lookup result is used up (the next admission, e.g.
        # after preemption, looks up again).
        self.client.discard(request.request_id)
        local_block_ids: tuple[list[int], ...] = ()
        if num_external_tokens > 0:
            local_block_ids = blocks.get_block_ids(
                group_ids=self._store_group_ids,
            )

        self._unfinished_requests[request.request_id] = (request, local_block_ids)
        self._unfinished_request_ids.add(request.request_id)

        if request.request_id not in self.load_specs:
            return

        if num_external_tokens == 0:
            self.load_specs[request.request_id].can_load = False
            return

        assert (
            num_external_tokens > 0
            and num_external_tokens
            == self.load_specs[request.request_id].kvpool_cached_tokens
            - self.load_specs[request.request_id].vllm_cached_tokens
        ), (
            f"Mismatch in number of tokens: {num_external_tokens} vs "
            f"{self.load_specs[request.request_id].kvpool_cached_tokens} - "
            f"{self.load_specs[request.request_id].vllm_cached_tokens}"
            f" for request {request.request_id}"
        )

        self.load_specs[request.request_id].can_load = True
        self._open_loads.add(request.request_id)
        if same_step:
            self.load_specs[request.request_id].same_step = True
            self._same_step_load_ids.append(request.request_id)
        if getattr(self, "_early_loads", None) is not None:
            self._issue_load_early(request.request_id, blocks)

    def _load_only_req_meta(self, request_id: str) -> ReqMeta | None:
        """Pop ``request_id``'s pending load spec and build the load-only
        ReqMeta of a request that loads before it is scheduled (None if the
        connector holds no load for it)."""
        load_spec = self.load_specs.pop(request_id, None)
        # A load spec may have been proposed by this connector's lookup but
        # rejected by MultiConnector in favor of another connector. Only the
        # chosen connector may issue the pending load; the normal store path
        # gets its blocks later from SchedulerOutput once the request is
        # actually scheduled.
        if load_spec is None or not load_spec.can_load:
            return None
        unfinished_req, block_ids = self._unfinished_requests[request_id]
        request_tracker = RequestTracker(
            req_id=request_id,
            token_len=load_spec.kvpool_cached_tokens,
            allocated_block_ids=block_ids,
            num_saved_tokens=0,
        )
        self._request_trackers[request_id] = request_tracker
        return ReqMeta.from_request_tracker(
            request_tracker,
            self._block_size,
            load_spec=load_spec,
            skip_save=None,
            block_hashes=unfinished_req.block_hashes,
            num_prompt_tokens=unfinished_req.num_prompt_tokens,
        )

    def _issue_load_early(self, request_id: str, blocks: KVCacheBlocks) -> None:
        """Hand the load to the worker now if no step in flight uses its
        blocks; otherwise it goes with this step's metadata."""
        assert self._early_loads is not None
        load_spec = self.load_specs[request_id]
        for group_id in self._store_group_ids:
            first = load_spec.vllm_cached_tokens // self._group_block_sizes[group_id]
            for block in blocks.blocks[group_id][first:]:
                if not block.is_null and BLOCK_FREE_CLOCK.freed_recently(block):
                    return
        req_meta = self._load_only_req_meta(request_id)
        if req_meta is None:
            return
        if not self._early_loads.send(req_meta):
            # Worker channel not connected yet: the step's metadata carries it.
            self.load_specs[request_id] = load_spec

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        """Build connector metadata for this scheduler step."""
        is_consumer = self.kv_role == "kv_consumer"
        can_process_cached = not is_consumer or self.save_decode_cache

        for finished_req_id in scheduler_output.finished_req_ids:
            self.client.discard(finished_req_id)
            self._resume_tokens.pop(finished_req_id, None)
            self._req_origin_tokens.pop(finished_req_id, None)
            self.load_specs.pop(finished_req_id, None)
            self._failed_loads.pop(finished_req_id, None)
            self._open_loads.discard(finished_req_id)
            self._request_trackers.pop(finished_req_id, None)
            self._unfinished_requests.pop(finished_req_id, None)
            self._unfinished_request_ids.discard(finished_req_id)

        preempted_ids = scheduler_output.preempted_req_ids or set()
        for req_id in preempted_ids:
            self._resume_tokens.pop(req_id, None)
            self._req_origin_tokens.pop(req_id, None)
            self.load_specs.pop(req_id, None)
            if request_tracker := self._request_trackers.get(req_id):
                request_tracker.reset()
            self._unfinished_requests.pop(req_id, None)

        meta = MooncakeStoreConnectorMetadata(
            self._unfinished_request_ids,
            preempted_ids,
        )
        meta.same_step_load_ids, self._same_step_load_ids = (
            self._same_step_load_ids,
            [],
        )

        # Handle new requests
        for request in scheduler_output.scheduled_new_reqs:
            load_spec = self.load_specs.pop(request.req_id, None)
            num_tokens_to_compute = (
                request.num_computed_tokens
                + scheduler_output.num_scheduled_tokens[request.req_id]
            )
            assert request.req_id in self._unfinished_requests
            request_tuple = self._unfinished_requests.get(request.req_id)
            request_real = request_tuple[0]  # type: ignore[index]

            unfolded_block_ids = tuple(
                request.block_ids[group_id].copy() for group_id in self._store_group_ids
            )

            if (
                self.prune_superseded_checkpoints
                and request.num_computed_tokens > 0
                and request.num_computed_tokens % self._hash_block_size == 0
            ):
                self._resume_tokens[request.req_id] = request.num_computed_tokens
                if self.prune_policy == "lag1":
                    self._req_origin_tokens[request.req_id] = (
                        request.num_computed_tokens
                    )

            prefill_tokens = _new_req_prefill_tokens(request)
            request_tracker = RequestTracker(
                req_id=request.req_id,
                token_len=num_tokens_to_compute,
                allocated_block_ids=unfolded_block_ids,
                num_saved_tokens=0,
                token_ids=(
                    prefill_tokens[:num_tokens_to_compute]
                    if self.enable_kv_events
                    else None
                ),
                prefill_end_tokens=len(prefill_tokens),
            )
            self._request_trackers[request.req_id] = request_tracker

            req_meta = ReqMeta.from_request_tracker(
                request_tracker,
                self._block_size,
                load_spec=load_spec,
                # A consumer may write decode KV without becoming a prefill
                # producer. Loads are still carried by the same metadata.
                skip_save=is_consumer,
                block_hashes=request_real.block_hashes,
                num_prompt_tokens=request_real.num_prompt_tokens,
                save_partial_tail=self.enable_partial_hash_hits,
            )
            if req_meta is not None:
                meta.add_request(req_meta)

        # Handle cached (running, or MRV1 resumed-from-preemption) requests
        cached_reqs = scheduler_output.scheduled_cached_reqs
        if can_process_cached:
            for i, req_id in enumerate(cached_reqs.req_ids):
                new_block_ids = cached_reqs.new_block_ids[i]
                if new_block_ids:
                    new_block_ids = tuple(
                        new_block_ids[group_id] for group_id in self._store_group_ids
                    )

                req_meta = None
                if req_id in cached_reqs.resumed_req_ids:
                    # Resumed after preemption
                    if not new_block_ids:
                        continue
                    new_block_ids = tuple(b.copy() for b in new_block_ids)
                    load_spec = self.load_specs.pop(req_id, None)
                    request_tuple = self._unfinished_requests.get(req_id)
                    request_real = request_tuple[0]  # type: ignore[index]
                    num_tokens_to_compute = (
                        request_real.num_computed_tokens
                        + scheduler_output.num_scheduled_tokens[req_id]
                    )
                    # On resume, the request re-prefills prompt + previously
                    # generated tokens (all_token_ids).
                    prefill_tokens = list(request_real.all_token_ids)
                    request_tracker = RequestTracker(
                        req_id=req_id,
                        token_len=num_tokens_to_compute,
                        allocated_block_ids=new_block_ids,
                        num_saved_tokens=0,
                        token_ids=(
                            prefill_tokens[:num_tokens_to_compute]
                            if self.enable_kv_events
                            else None
                        ),
                        prefill_end_tokens=len(prefill_tokens),
                    )
                    self._request_trackers[req_id] = request_tracker

                    req_meta = ReqMeta.from_request_tracker(
                        request_tracker,
                        self._block_size,
                        load_spec=load_spec,
                        skip_save=is_consumer,
                        block_hashes=request_real.block_hashes,
                        num_prompt_tokens=request_real.num_prompt_tokens,
                        save_partial_tail=self.enable_partial_hash_hits,
                    )
                else:
                    # Decode/chunked request
                    request_tracker = self._request_trackers[req_id]
                    num_computed_token = cached_reqs.num_computed_tokens[i]
                    # Use the tracker's snapshot of the prefill range so resumed
                    # requests keep saving past the original prompt boundary.
                    prefill_end = request_tracker.prefill_end_tokens
                    is_decode = num_computed_token >= prefill_end
                    if is_decode and not self.save_decode_cache:
                        continue

                    num_new_tokens = scheduler_output.num_scheduled_tokens[req_id]
                    req_tuple = self._unfinished_requests.get(req_id)
                    if req_tuple:
                        unfinished_req = req_tuple[0]
                        num_current_tokens = request_tracker.token_len
                        new_token_ids = unfinished_req.all_token_ids[
                            num_current_tokens : num_current_tokens + num_new_tokens
                        ]
                        request_tracker.token_len += len(new_token_ids)
                        if request_tracker.token_ids is not None:
                            request_tracker.token_ids.extend(new_token_ids)
                    else:
                        raise ValueError(
                            f"Request {req_id} is not in _unfinished_requests"
                        )
                    # A block is usually allocated before the step that fills
                    # it, so reaching a save boundary does not imply that this
                    # step has new block ids.
                    if new_block_ids:
                        request_tracker.update(new_block_ids)
                    if is_consumer and not is_decode:
                        continue

                    req_meta = ReqMeta.from_request_tracker(
                        request_tracker,
                        self._block_size,
                        load_spec=None,
                        skip_save=False,
                        block_hashes=unfinished_req.block_hashes,
                        num_prompt_tokens=unfinished_req.num_prompt_tokens,
                        save_partial_tail=self.enable_partial_hash_hits,
                    )

                if req_meta is not None:
                    meta.add_request(req_meta)

        # Handle requests with pending load specs not yet scheduled
        request_ids = [req.req_id for req in scheduler_output.scheduled_new_reqs]
        for request_id in self._unfinished_requests:
            if request_id not in request_ids and request_id not in cached_reqs.req_ids:
                req_meta = self._load_only_req_meta(request_id)
                if req_meta is not None:
                    meta.add_request(req_meta)

        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        if (
            block_state is not None
            and block_state.boundary_state_offloads
            and not is_consumer
        ):
            self._handle_boundary_state_offloads(
                block_state.boundary_state_offloads, meta
            )

        self._apply_current_save_block_ids(meta, scheduler_output)

        # Finish-time handoffs arrive after the producing step's metadata was
        # built. Their exact blocks were pinned when they were registered, so
        # they remain valid after request cleanup and need no current snapshot.
        for req_meta in self._finished_partial_tail_metas.values():
            meta.add_request(req_meta)
        self._finished_partial_tail_metas.clear()

        if not self._capacity_only:
            self._reference_save_blocks(meta)
        return meta

    def _apply_current_save_block_ids(
        self,
        meta: MooncakeStoreConnectorMetadata,
        scheduler_output: SchedulerOutput,
    ) -> None:
        """Replace append-only mirrors with the core's current block tables."""
        save_metas = [req_meta for req_meta in meta.requests if req_meta.can_save]
        if not save_metas:
            return

        block_state = scheduler_output.kv_connector_block_state
        assert block_state is not None, (
            "Current block tables are required for Mooncake store jobs"
        )
        for req_meta in save_metas:
            block_ids = block_state.get_block_ids(req_meta.req_id)
            assert block_ids is not None, (
                f"Missing current block table for store request {req_meta.req_id}"
            )
            req_meta.block_ids = tuple(
                block_ids[group_id] for group_id in self._store_group_ids
            )

    def _reference_save_blocks(self, meta: MooncakeStoreConnectorMetadata) -> None:
        """Take a GPU block reference for every store job this step emits.

        The worker DMAs out of these blocks after the step that scheduled them,
        so a reference keeps them out of the free queue even once the request
        itself is freed, until every rank reports the job done.
        """
        pool = self._gpu_block_pool
        coord = self._store_coord
        assert coord is not None
        block_sizes = [g.kv_cache_spec.block_size for g in coord.kv_cache_groups]
        for req_meta in meta.requests:
            if not req_meta.can_save:
                continue
            assert pool is not None, (
                "GPU block pool must be bound before any store job is emitted"
            )
            if req_meta.store_job_id is not None:
                assert req_meta.store_job_id in self._pinned_saves
                continue
            if tail := _non_mamba_boundary_puts(coord, req_meta, block_sizes):
                req_meta.boundary_puts = [*tail, *(req_meta.boundary_puts or [])]
            req_meta.store_job_id = store_job_id = self._next_store_job_id
            self._next_store_job_id += 1
            group_block_ids = [
                (put.group_id, put.block_id) for put in req_meta.boundary_puts or []
            ]
            assert all(block_id != NULL_BLOCK_ID for _, block_id in group_block_ids), (
                "A null block cannot back a boundary put"
            )
            if req_meta.token_len_chunk:
                # Normal prefix save: pin all non-Mamba sources for retries.
                # Every allocated block is referenced, not just the ones covering
                # this job's token range: a rank resumes from its own last
                # successful offset, which lags the scheduler's whenever a save was
                # skipped or failed, so it may read anywhere below the range.
                group_block_ids.extend(
                    (group_id, block_id)
                    for group_id, group in enumerate(req_meta.block_ids)
                    if group_id not in self._boundary_state_group_ids
                    for block_id in group
                    if block_id != NULL_BLOCK_ID
                )
            # An aligned boundary block may also be present in the request's
            # block table. Take and release exactly one reference per block.
            block_ids, slot_ids = self._split_slot_ids(group_block_ids)
            assert NULL_BLOCK_ID not in block_ids
            if not block_ids and not slot_ids:
                continue
            self._pinned_saves[store_job_id] = (block_ids, self._num_workers)
            pool.touch([pool.blocks[block_id] for block_id in block_ids])
            self._pin_slots(store_job_id, slot_ids)

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        """Queue and pin a finish-time tail for the next connector step."""
        if self.kv_role == "kv_consumer" or not partial_tail_offloads:
            return False
        tracker = self._request_trackers.get(request.request_id)
        if tracker is None or not any(block_ids):
            return False
        boundaries = {boundary for _, _, boundary in partial_tail_offloads}
        if len(boundaries) != 1:
            raise ValueError(
                "Partial-tail offloads for one request must share a boundary"
            )
        boundary_tokens = next(iter(boundaries))
        if boundary_tokens > tracker.prefill_end_tokens:
            return False

        mamba_puts: list[BoundaryPut] = []
        for group_id, block_id, boundary in partial_tail_offloads:
            store_group_id = self._store_group_id_by_kv_cache_group_id.get(group_id)
            if store_group_id not in self._boundary_state_group_ids:
                return False
            if block_id == NULL_BLOCK_ID:
                return False
            mamba_puts.append(BoundaryPut(store_group_id, block_id, boundary))
        req_meta = ReqMeta(
            req_id=request.request_id,
            token_len_chunk=0,
            block_ids=tuple(
                block_ids[group_id].copy() for group_id in self._store_group_ids
            ),
            block_hashes=list(request.block_hashes),
            can_save=True,
            num_prompt_tokens=request.num_prompt_tokens,
            prefill_end_tokens=tracker.prefill_end_tokens,
            boundary_puts=mamba_puts,
            completed_token_len=request.num_computed_tokens,
        )
        coord = self._store_coord
        assert coord is not None
        req_meta.boundary_puts = [
            *_non_mamba_boundary_puts(
                coord,
                req_meta,
                [g.kv_cache_spec.block_size for g in coord.kv_cache_groups],
            ),
            *mamba_puts,
        ]
        pinned_block_ids, pinned_slot_ids = self._split_slot_ids(
            [(put.group_id, put.block_id) for put in req_meta.boundary_puts]
        )

        pool = self._gpu_block_pool
        assert pool is not None, (
            "GPU block pool must be bound before a finish-time handoff"
        )
        assert request.request_id not in self._finished_partial_tail_metas
        store_job_id = self._next_store_job_id
        self._next_store_job_id += 1
        self._pinned_saves[store_job_id] = (pinned_block_ids, self._num_workers)
        pool.touch([pool.blocks[block_id] for block_id in pinned_block_ids])
        self._pin_slots(store_job_id, pinned_slot_ids)

        req_meta.store_job_id = store_job_id
        self._record_state_origins(request.request_id, request.block_hashes, mamba_puts)
        self._finished_partial_tail_metas[request.request_id] = req_meta
        tracker.has_pending_offload = True
        # The store job owns exact block refs, so request cleanup need not wait.
        return False

    def _handle_boundary_state_offloads(
        self,
        offloads: dict[str, list[tuple[int, int, int]]],
        meta: MooncakeStoreConnectorMetadata,
    ) -> None:
        """Attach exact boundary-state blocks to store jobs for this step.

        Flushed in the step they arrive: the CoW copy is enqueued before the
        connector event records, so this step's event fences the exact block.
        Entries ride the request's save meta when present, else an
        offload-only ReqMeta (``token_len_chunk=0`` skips the normal save,
        ``can_save=True`` takes the normal enqueue and store-job pinning path).
        """
        save_metas = {m.req_id: m for m in meta.requests if m.can_save}
        for req_id, entries in offloads.items():
            tracker = self._request_trackers.get(req_id)
            req_tuple = self._unfinished_requests.get(req_id)
            if tracker is None or req_tuple is None:
                # Request finished/preempted within this step; its blocks are
                # going away, so the offload is conservatively dropped.
                logger.debug("Dropping boundary-state offload for request %s", req_id)
                continue
            accepted: list[BoundaryPut] = []
            for group_id, block_id, boundary_tokens in entries:
                # Every other group stops saving at the end of this prefill, so
                # a mamba-only key past it can never complete a joint hybrid
                # hit. `prefill_end_tokens` — not the original prompt length —
                # is the boundary: a resumed request re-prefills and re-saves
                # its previously generated tokens for every group.
                if boundary_tokens > tracker.prefill_end_tokens:
                    continue
                if block_id == NULL_BLOCK_ID:
                    continue
                store_group_id = self._store_group_id_by_kv_cache_group_id.get(group_id)
                if store_group_id not in self._boundary_state_group_ids:
                    continue
                if self._drops_interior_state(boundary_tokens, tracker):
                    continue
                accepted.append(BoundaryPut(store_group_id, block_id, boundary_tokens))
            if not accepted:
                continue
            tracker.has_pending_offload = True
            prune_resume_tokens = self._take_prune_resume_tokens(req_id, accepted)
            prune_targets: tuple[tuple[int, float], ...] = ()
            prune_origin_lookups: tuple[tuple[int, float], ...] = ()
            if prune_resume_tokens and self.prune_policy == "lag1":
                prune_targets, prune_origin_lookups = self._lag1_prune_targets(
                    prune_resume_tokens, req_tuple[0].block_hashes
                )
                prune_resume_tokens = 0
            self._record_state_origins(req_id, req_tuple[0].block_hashes, accepted)
            state_origin_tokens = (
                self._req_origin_tokens.get(req_id, 0)
                if self.prune_policy == "lag1"
                else 0
            )
            if (req_meta := save_metas.get(req_id)) is not None:
                req_meta.boundary_puts = accepted
                req_meta.prune_resume_tokens = prune_resume_tokens
                req_meta.prune_targets = prune_targets
                req_meta.prune_origin_lookups = prune_origin_lookups
                req_meta.state_origin_tokens = state_origin_tokens
                continue
            meta.add_request(
                ReqMeta(
                    req_id=req_id,
                    token_len_chunk=0,
                    block_ids=tracker.allocated_block_ids,
                    block_hashes=req_tuple[0].block_hashes,
                    can_save=True,
                    num_prompt_tokens=req_tuple[0].num_prompt_tokens,
                    prefill_end_tokens=tracker.prefill_end_tokens,
                    boundary_puts=accepted,
                    completed_token_len=tracker.token_len,
                    prune_resume_tokens=prune_resume_tokens,
                    prune_targets=prune_targets,
                    prune_origin_lookups=prune_origin_lookups,
                    state_origin_tokens=state_origin_tokens,
                )
            )

    def _drops_interior_state(self, boundary_tokens: int, tracker) -> bool:
        """``store_state_tail_tokens``: True for an interior boundary state of
        a long prefill (kept on the GPU, not stored)."""
        tail_tokens = getattr(self, "_state_tail_tokens", 0)
        if tail_tokens <= 0:
            return False
        block = self._block_size
        keep_from = max(tracker.prefill_end_tokens - tail_tokens, 0) // block * block
        if boundary_tokens >= keep_from:
            return False
        self._state_window_dropped = getattr(self, "_state_window_dropped", 0) + 1
        return True

    def _record_state_origins(
        self, req_id: str, block_hashes: Sequence[bytes], puts: Sequence[BoundaryPut]
    ) -> None:
        """lag1: remember the resume point of the request that stored each state."""
        origin = self._req_origin_tokens.get(req_id)
        if not origin:
            return
        for put in puts:
            idx = put.num_tokens // self._hash_block_size - 1
            if 0 <= idx < len(block_hashes):
                key = bytes(block_hashes[idx])
                self._state_origin[key] = origin
                self._state_origin.move_to_end(key)
        while len(self._state_origin) > _STATE_ORIGIN_CAPACITY:
            self._state_origin.popitem(last=False)

    def _lag1_prune_targets(
        self, resume_tokens: int, block_hashes: Sequence[bytes]
    ) -> tuple[tuple[tuple[int, float], ...], tuple[tuple[int, float], ...]]:
        """lag1: prune the state this resume point's producer resumed from now,
        and the resume point itself only after ``prune_lag_ttl_s``.

        Returns ``(targets, origin_lookups)``. The producer's resume point comes
        from this scheduler's map when this rank produced the state; otherwise
        the worker reads it from the state's origin object (``origin_lookups``),
        so the prune does not depend on where the follow-up request lands.
        """
        targets: list[tuple[int, float]] = []
        lookups: tuple[tuple[int, float], ...] = ()
        idx = resume_tokens // self._hash_block_size - 1
        if 0 <= idx < len(block_hashes):
            origin = self._state_origin.get(bytes(block_hashes[idx]))
            if origin is None:
                lookups = ((resume_tokens, self._prune_delay_s),)
            elif origin and origin < resume_tokens:
                targets.append((origin, self._prune_delay_s))
        if self._prune_lag_ttl_s > 0:
            targets.append(
                (resume_tokens, max(self._prune_lag_ttl_s, self._prune_delay_s))
            )
        return tuple(targets), lookups

    def _take_prune_resume_tokens(
        self, req_id: str, accepted: list[BoundaryPut]
    ) -> int:
        """The resume point to prune once ``accepted`` (boundary states) land.

        Only the request's first boundary state beyond the point it resumed
        from supersedes it; returns 0 when nothing is to be pruned.
        """
        resume_tokens = self._resume_tokens.get(req_id)
        if not resume_tokens or not any(
            put.num_tokens > resume_tokens for put in accepted
        ):
            return 0
        del self._resume_tokens[req_id]
        return resume_tokens

    def _count_failed_loads(self, connector_output: KVConnectorOutput) -> None:
        """Count each failed store load once per request and load, and log the
        request that stops reading the store after too many."""
        failed = set(getattr(connector_output, "failed_recving", None) or ())
        invalid = getattr(connector_output, "invalid_block_ids", None)
        if invalid:
            # Block-level errors (single-group layouts) name blocks, not
            # requests: map them to the requests whose load wrote them.
            for req_id in self._open_loads:
                entry = self._unfinished_requests.get(req_id)
                if entry is not None and any(
                    not invalid.isdisjoint(ids) for ids in entry[1]
                ):
                    failed.add(req_id)
        for req_id in failed:
            if req_id not in self._open_loads:
                continue
            self._open_loads.discard(req_id)
            n = self._failed_loads.get(req_id, 0) + 1
            self._failed_loads[req_id] = n
            self._num_failed_loads += 1
            if n == MAX_FAILED_LOADS_PER_REQUEST and not self._unbounded_load_retries:
                self._num_load_fallbacks += 1
                logger.warning(
                    "Mooncake store load of request %s failed %d times; it "
                    "recomputes without the store (failed loads %d, requests "
                    "recomputed %d)",
                    req_id,
                    n,
                    self._num_failed_loads,
                    self._num_load_fallbacks,
                )
        for req_id in getattr(connector_output, "finished_recving", None) or ():
            self._open_loads.discard(req_id)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        """Drop the block references of store jobs every rank has finished."""
        self._count_failed_loads(connector_output)
        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, MooncakeStoreWorkerMetadata):
            return
        pool = self._gpu_block_pool
        assert pool is not None
        for store_job_id, count in meta.completed_saves.items():
            pinned = self._pinned_saves.get(store_job_id)
            if pinned is None:
                # The job referenced no blocks, so nothing was recorded for it.
                continue
            block_ids, remaining = pinned
            remaining -= count
            if remaining > 0:
                self._pinned_saves[store_job_id] = (block_ids, remaining)
                continue
            assert remaining == 0, (
                f"store job {store_job_id} reported by too many ranks"
            )
            del self._pinned_saves[store_job_id]
            # Tail-first, as elsewhere, so the shared prefix is evicted last.
            pool.free_blocks(pool.blocks[bid] for bid in reversed(block_ids))
            for group_id, slot_ids in self._pinned_slots.pop(store_job_id, {}).items():
                slot_pool = self._slot_pools[group_id]
                slot_pool.free_blocks(
                    slot_pool.blocks[slot_id] for slot_id in reversed(slot_ids)
                )

    def has_pending_push_work(self) -> bool:
        """Keep the engine stepping while any store job still holds block refs.

        Completions only reach the scheduler as worker metadata on a step, so an
        engine that quiesced with jobs in flight would leave those references
        held indefinitely. Nothing else keeps it alive now that a finishing
        request no longer defers its own free.
        """
        return bool(self._pinned_saves)

    def reset_store(self) -> bool:
        """Trigger a global ``remove_all(force=True)`` on the Mooncake master.

        Routes through the existing LookupKey ZMQ admin channel to worker
        rank 0, which owns the ``MooncakeDistributedStore`` handle.

        Ordering assumption: caller (typically
        ``Scheduler.reset_connector_cache``, invoked via
        ``reset_prefix_cache(reset_connector=True)``) MUST ensure no
        in-flight Mooncake lookups or transfers. For RL workflows this is
        satisfied at the step boundary after weight updates and rollout
        drain. Violating this can allow stale KV to be served on the next
        request, defeating the hard-reset guarantee.

        Returns True on ACK from worker, False on NACK or RPC error.
        """
        try:
            ok = self.client.reset()
            if ok:
                logger.info("Mooncake store reset via remove_all succeeded.")
            else:
                logger.warning("Mooncake store reset returned NACK from worker.")
            return ok
        except Exception as e:
            logger.error("Mooncake reset_store RPC failed: %s", e)
            return False
        finally:
            # Lookups kept for waiting requests (including arrival lookups,
            # which the paused scheduler does not hold back) may predate the
            # reset; their next admission looks up again. Lookups submitted
            # after the reset returned queue behind it on the client's one
            # thread, so dropping them too only costs a repeat.
            self.client.invalidate_all()
