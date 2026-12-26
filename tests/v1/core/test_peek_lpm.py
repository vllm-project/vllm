# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for --scheduling-policy peek-lpm (longest-prefix-match reorder).

Most tests stub kv_cache_manager.get_num_cached_tokens with known values, and
turn off the pending tree's walk so the stub is used, to assert ordering
deterministically without populating the KV cache. The walk itself is checked
against get_num_cached_tokens on a populated cache.
"""

import random

import pytest

from vllm.distributed.kv_events import AllBlocksCleared, BlockRemoved, BlockStored
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.core.sched import pending_tree
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.request import Request, RequestStatus

from .utils import create_requests, create_scheduler


def _peek_scheduler(**kw):
    return create_scheduler(
        scheduling_policy="peek-lpm", enable_prefix_caching=True, **kw
    )


def _order(scheduler):
    return [r.request_id for r in scheduler.waiting]


def _record_probes(scheduler):
    """Record every get_num_cached_tokens call (each returns 0)."""
    probed = []

    def probe(request):
        probed.append(request)
        return 0

    scheduler.kv_cache_manager.get_num_cached_tokens = probe
    scheduler.pending_tree_hits = False
    return probed


def _stub_hits(scheduler, hits_by_id):
    """Make get_num_cached_tokens return a fixed per-request hit."""
    scheduler.kv_cache_manager.get_num_cached_tokens = lambda req: hits_by_id.get(
        req.request_id, 0
    )
    scheduler.pending_tree_hits = False


def _prompt_requests(prompts, block_size=16):
    """Requests with the given prompts and real block hashes, in order."""
    params = create_requests(num_requests=1)[0].sampling_params
    hasher = get_request_block_hasher(block_size, sha256)
    return [
        Request(
            request_id=f"p{i}",
            prompt_token_ids=prompt,
            sampling_params=params,
            pooling_params=None,
            block_hasher=hasher,
        )
        for i, prompt in enumerate(prompts)
    ]


def _cache(scheduler, requests):
    """Compute and free `requests`, leaving their full blocks cached."""
    manager = scheduler.kv_cache_manager
    for request in requests:
        assert manager.allocate_slots(request, request.num_tokens) is not None
        request.num_computed_tokens = request.num_tokens
        manager.free(request)


def test_policy_registered_and_queue_is_fcfs_style():
    assert SchedulingPolicy("peek-lpm") is SchedulingPolicy.PEEK_LPM
    scheduler = _peek_scheduler()
    assert scheduler.peek_lpm is True
    assert isinstance(scheduler.waiting, FCFSRequestQueue)


def test_disabled_without_prefix_caching():
    # No prefix cache to consult -> peek-lpm is inert (arrival order).
    scheduler = create_scheduler(
        scheduling_policy="peek-lpm", enable_prefix_caching=False
    )
    assert scheduler.peek_lpm is False


def test_tree_not_kept_outside_the_walk_scope():
    # Without the walk, hits come from per-request probes and the pending
    # tree is not maintained.
    scheduler = _peek_scheduler()
    _stub_hits(scheduler, {"p1": 32})
    for r in _prompt_requests([[i] * 40 for i in range(3)]):
        scheduler.add_request(r)
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler)[0] == "p1"
    assert len(scheduler.pending_tree.tree) == 0


def test_deepest_cached_prefix_first():
    scheduler = _peek_scheduler()
    reqs = create_requests(num_requests=4, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    # Arrival order ids[0..3]; cached depths make the LPM order 2,0,3,1.
    _stub_hits(scheduler, {ids[0]: 20, ids[1]: 0, ids[2]: 39, ids[3]: 5})
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == [ids[2], ids[0], ids[3], ids[1]]


def test_ties_keep_arrival_order():
    scheduler = _peek_scheduler()
    reqs = create_requests(num_requests=3, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    _stub_hits(scheduler, {i: 10 for i in ids})  # all equal
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ids  # stable: unchanged


def test_matches_windowed_cache_aware_reorder():
    # On a fresh queue, peek-lpm orders like vLLM's windowed cache-aware
    # reorder with the window spanning the whole queue.
    hits_by_index = [3, 19, 0, 19, 7, 0]
    orders = []
    for policy, extra in [
        ("peek-lpm", {}),
        ("fcfs", {"cache_aware_admission_window": len(hits_by_index)}),
    ]:
        scheduler = create_scheduler(
            scheduling_policy=policy,
            enable_prefix_caching=True,
            cache_aware_admission_threshold=0.0,
            **extra,
        )
        reqs = create_requests(num_requests=len(hits_by_index), num_tokens=20)
        for r in reqs:
            scheduler.add_request(r)
        _stub_hits(scheduler, {r.request_id: h for r, h in zip(reqs, hits_by_index)})
        if policy == "peek-lpm":
            scheduler._reorder_waiting_peek_lpm()
        else:
            scheduler._reorder_waiting_by_cached_prefix()
        orders.append(_order(scheduler))
    assert orders[0] == orders[1]
    assert orders[0] == ["1", "3", "4", "0", "2", "5"]


def test_reorder_does_not_query_kv_connector():
    # Connector lookups are not side-effect-free (pins, RPCs, per-request
    # state), so ranking must not call them; admission does that once.
    from tests.v1.kv_connector.unit.utils import MockKVConfig

    scheduler = _peek_scheduler(use_kv_connector=MockKVConfig(matched_tokens=32))
    calls = []
    scheduler.connector.get_num_new_matched_tokens = lambda *a: calls.append(a)
    for r in create_requests(num_requests=3, num_tokens=40):
        scheduler.add_request(r)
    ids = [r.request_id for r in scheduler.waiting]
    _stub_hits(scheduler, {ids[2]: 16})
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler)[0] == ids[2]  # the reorder did run
    assert calls == []


def test_ignores_usage_threshold():
    # The cache-aware usage threshold gates only the windowed reorder:
    # peek-lpm reorders even on an empty cache under the default threshold.
    scheduler = _peek_scheduler(cache_aware_admission_threshold=0.5)
    assert scheduler.kv_cache_manager.usage < 0.5
    reqs = create_requests(num_requests=3, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    _stub_hits(
        scheduler,
        {reqs[0].request_id: 0, reqs[1].request_id: 0, reqs[2].request_id: 16},
    )
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler)[0] == reqs[2].request_id


def test_ties_follow_arrival_not_a_previous_reorder():
    # A request moved ahead by an earlier hit does not keep its place once the
    # hit is gone: equal hits fall back to arrival order.
    scheduler = _peek_scheduler()
    old, new = create_requests(num_requests=2, num_tokens=40)
    old.arrival_time, new.arrival_time = 1.0, 2.0
    for r in (old, new):
        scheduler.add_request(r)
    _stub_hits(scheduler, {new.request_id: 16})
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == [new.request_id, old.request_id]
    _stub_hits(scheduler, {})  # the hit was evicted
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == [old.request_id, new.request_id]


def test_blocked_and_partial_requests_keep_their_slots():
    scheduler = _peek_scheduler()
    reqs = create_requests(num_requests=5, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    reqs[1].status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    reqs[3].num_computed_tokens = 16
    _stub_hits(scheduler, {ids[4]: 32, ids[2]: 16})
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == [ids[4], ids[1], ids[2], ids[3], ids[0]]


def test_schedule_admits_deepest_prefix_first():
    # Through schedule(): with room for one request, the deepest hit is
    # admitted even though it arrived last.
    scheduler = _peek_scheduler(max_num_seqs=1)
    reqs = create_requests(num_requests=3, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    _stub_hits(scheduler, {reqs[2].request_id: 16})
    output = scheduler.schedule()
    assert [r.req_id for r in output.scheduled_new_reqs] == [reqs[2].request_id]


def test_schedule_skips_reorder_when_nothing_can_be_admitted():
    scheduler = _peek_scheduler(max_num_seqs=1)
    first, *rest = create_requests(num_requests=3, num_tokens=40)
    scheduler.add_request(first)
    scheduler.schedule()  # first now runs and fills the only slot
    for r in rest:
        scheduler.add_request(r)
    probed = _record_probes(scheduler)
    scheduler.schedule()
    assert probed == []


def test_schedule_skips_reorder_while_paused_for_new_requests():
    # Under PAUSED_NEW only block-holding requests are admitted, so the plain
    # waiting queue is not ranked.
    scheduler = _peek_scheduler()
    for r in create_requests(num_requests=3, num_tokens=40):
        scheduler.add_request(r)
    scheduler._pause_state = PauseState.PAUSED_NEW
    probed = _record_probes(scheduler)
    scheduler.schedule()
    assert probed == []


def test_requires_peek_kv(monkeypatch):
    monkeypatch.setattr(pending_tree, "_PendingTree", None)
    with pytest.raises(ImportError, match="peek-kv"):
        _peek_scheduler()


def test_pending_tree_walk_matches_get_num_cached_tokens():
    # One walk of the pending tree gives every waiting request exactly the
    # cached prefix get_num_cached_tokens finds for it.
    scheduler = _peek_scheduler()
    assert scheduler.pending_tree_hits
    rng = random.Random(0)
    bases = [[rng.randrange(1000) for _ in range(96)] for _ in range(4)]
    _cache(scheduler, _prompt_requests([b[:64] for b in bases[:3]]))
    prompts = [
        rng.choice(bases)[: rng.randrange(1, 96)] + [rng.randrange(1000)] * 5
        for _ in range(40)
    ]
    # Fully cached prompts: the last token is still recomputed.
    prompts += [bases[0][:64], bases[1][:70], bases[2][:70]]
    waiting = _prompt_requests(prompts)
    waiting[-1].prefix_cache_hit_limit = 0  # lookup disabled
    for r in waiting:
        scheduler.add_request(r)
    expected = [scheduler.kv_cache_manager.get_num_cached_tokens(r) for r in waiting]
    assert any(expected) and not all(expected)
    scheduler.pending_tree.sync(waiting)
    assert scheduler._peek_cached_tokens(waiting) == expected
    scheduler._reorder_waiting_peek_lpm()
    order = _order(scheduler)
    hit_of = {r.request_id: h for r, h in zip(waiting, expected)}
    assert [hit_of[i] for i in order] == sorted(expected, reverse=True)


def test_hit_limit_caps_the_ranked_hit():
    # A request whose prefix-cache reads are limited (prompt logprobs) is
    # ranked by the hit admission gives it, both on the walk (shared prefix)
    # and when each request is probed (none shared).
    a, b = list(range(500, 596)), list(range(600, 696))
    for limited_prompt, full_prompt in (
        (a + [2] * 4, a + [3] * 4),  # walk: both hit 96 without the limit
        (a + [2] * 4, b[:64] + [3] * 4),  # probe: 96 vs 64 without it
    ):
        scheduler = _peek_scheduler()
        _cache(scheduler, _prompt_requests([a, b]))
        limited, full = _prompt_requests([limited_prompt, full_prompt])
        limited.prefix_cache_hit_limit = 40
        for r in (limited, full):
            scheduler.add_request(r)
        scheduler.pending_tree.sync([limited, full])
        assert scheduler._peek_cached_tokens([limited, full])[0] == 32
        scheduler._reorder_waiting_peek_lpm()
        assert _order(scheduler) == [full.request_id, limited.request_id]


def test_pending_tree_follows_the_waiting_queue():
    # Requests leave the tree, and their interned block hashes are freed,
    # once they leave the waiting queue, down to the last one.
    scheduler = _peek_scheduler()
    shared = list(range(48))
    reqs = _prompt_requests([shared + [i] * 20 for i in range(4)])
    for r in reqs:
        scheduler.add_request(r)
    scheduler._reorder_waiting_peek_lpm()
    tree = scheduler.pending_tree
    assert len(tree.tree) == 4
    scheduler.finish_requests(["p0", "p1"], RequestStatus.FINISHED_ABORTED)
    scheduler._reorder_waiting_peek_lpm()
    assert len(tree.tree) == 2
    scheduler.finish_requests(["p2"], RequestStatus.FINISHED_ABORTED)
    scheduler._reorder_waiting_peek_lpm()
    assert len(tree.tree) == 1
    scheduler.finish_requests(["p3"], RequestStatus.FINISHED_ABORTED)
    scheduler._reorder_waiting_peek_lpm()
    assert len(tree.tree) == 0 and not tree._block_id


def test_pending_tree_walked_even_without_shared_prefixes():
    # Within the walk's scope, the walk is faster than probing each request
    # even when no prefix is shared, so no request is probed.
    scheduler = _peek_scheduler()
    probed = []
    manager = scheduler.kv_cache_manager
    manager.get_num_cached_tokens = lambda r: probed.append(r) or 0
    distinct = _prompt_requests([[i] * 40 for i in range(3)])
    for r in distinct:
        scheduler.add_request(r)
    scheduler._reorder_waiting_peek_lpm()
    assert probed == []


# --- KV connector tiers (e.g. LMCache's CPU tier), mirrored from KV events ---

CHUNK = 64  # tokens per connector chunk in these tests: 4 blocks of 16


def _stored(chunks, parent, medium="CPU", start=0):
    """A BlockStored event for consecutive chunks of one prefix. Chunk hashes
    are made up (the connector's own), as the mirror only chains vLLM's."""
    tokens = [t for c in chunks for t in c]
    hashes = [hash((start, i, tuple(c))) for i, c in enumerate(chunks)]
    event = BlockStored(
        block_hashes=hashes,
        parent_block_hash=parent,
        token_ids=tokens,
        block_size=CHUNK,
        lora_id=None,
        medium=medium,
        lora_name=None,
    )
    return event, hashes


def _mirror():
    return pending_tree.TierMirror(16, sha256)


def test_tier_mirror_hit_follows_stored_chunks():
    prompt = list(range(1000, 1200))
    (req,) = _prompt_requests([prompt])
    mirror = _mirror()
    assert mirror.hit_blocks(req.block_hashes) == 0
    e1, (h1,) = _stored([prompt[0:64]], None)
    e2, (h2, h3) = _stored([prompt[64:128], prompt[128:192]], h1, start=1)
    mirror.apply([e1, e2])
    assert mirror.hit_blocks(req.block_hashes) == 12
    # A GPU (or untagged) event is the prefix cache's, not the tier's.
    gpu, _ = _stored([list(range(64))], None, medium="GPU")
    mirror.apply([gpu])
    assert len(mirror._end) == 3
    # Evicting a middle chunk ends the prefix there.
    mirror.apply([BlockRemoved(block_hashes=[h2], medium="CPU")])
    assert mirror.hit_blocks(req.block_hashes) == 4
    # A different prompt shares nothing.
    (other,) = _prompt_requests([list(range(2000, 2200))])
    assert mirror.hit_blocks(other.block_hashes) == 0
    mirror.apply([AllBlocksCleared()])
    assert not mirror and mirror.hit_blocks(req.block_hashes) == 0


def test_tier_mirror_whole_chunks_orphans_and_gone_parents():
    prompt = list(range(3000, 3300))
    (req,) = _prompt_requests([prompt])
    mirror = _mirror()
    e1, (h1,) = _stored([prompt[0:64]], None)
    # An unfull chunk is not mirrored (LMCache announces whole chunks only).
    mirror.apply([e1, _stored([prompt[64:100]], h1, start=1)[0]])
    assert mirror.hit_blocks(req.block_hashes) == 4
    # A chunk stored before its parent waits for it, then chains.
    e2, (h2,) = _stored([prompt[64:128]], h1, start=2)
    e3, (h3,) = _stored([prompt[128:192]], h2, start=3)
    mirror.apply([e3])
    assert mirror.hit_blocks(req.block_hashes) == 4
    mirror.apply([e2])
    assert mirror.hit_blocks(req.block_hashes) == 12
    # A parent that left the tier still chains its children (their ends are
    # kept), but the prefix from the first block stops where it left.
    mirror.apply([BlockRemoved(block_hashes=[h1], medium="CPU")])
    assert mirror.hit_blocks(req.block_hashes) == 0
    e4, _ = _stored([prompt[192:256]], h3, start=4)
    mirror.apply([e4])
    # With the first chunk on the GPU, the tier serves the rest.
    assert mirror.hit_blocks(req.block_hashes, start=4) == 16
    # Past the cap of remembered ends, a long-gone parent no longer chains.
    small = _mirror()
    small.MAX_GONE = 1
    f1, (k1,) = _stored([prompt[0:64]], None, start=11)
    f2, (k2,) = _stored([prompt[64:128]], None, start=12)
    small.apply([f1, f2, BlockRemoved(block_hashes=[k1, k2], medium="CPU")])
    small.apply([_stored([prompt[128:192]], k1, start=13)[0]])
    assert len(small._end) == 0 and len(small._orphans) == 1
    # An orphan removed before its parent arrives never appears.
    e6, (h6,) = _stored([list(range(64))], 999, start=6)
    mirror.apply([e6, BlockRemoved(block_hashes=[h6], medium="CPU")])
    assert h6 not in mirror._orphans


def test_tier_walk_matches_per_request_hits():
    # The pending tree's walk against the mirror gives each request the hit
    # hit_blocks gives it, for random prompts sharing prefixes.
    # Checked against a direct prefix count, on LMCache's shape (256-token
    # chunks, 16 blocks each) and on the tests' 64-token chunks.
    for seed in range(20):
        for chunk in (64, 256):
            _walk_case(seed, chunk)


def _walk_case(seed, chunk):
    scheduler = _peek_scheduler()
    rng = random.Random(seed)
    n = 5 * chunk
    bases = [[rng.randrange(1000) for _ in range(n)] for _ in range(4)]
    mirror = scheduler.tier_mirror = pending_tree.TierMirror(16, sha256)
    held_tokens = {}  # base index -> chunks held from token 0
    for i, b in enumerate(bases[:3]):
        k = rng.randrange(1, 6)
        hashes = [hash((seed, i, j)) for j in range(k)]
        mirror.apply(
            [
                BlockStored(
                    block_hashes=hashes,
                    parent_block_hash=None,
                    token_ids=b[: k * chunk],
                    block_size=chunk,
                    lora_id=None,
                    medium="CPU",
                    lora_name=None,
                )
            ]
        )
        if k > 1 and rng.random() < 0.5:  # evict a middle chunk
            j = rng.randrange(1, k)
            mirror.apply([BlockRemoved(block_hashes=[hashes[j]], medium="CPU")])
            k = j
        held_tokens[i] = k * chunk
    prompts, truth = [], []
    for _ in range(60):
        i = rng.randrange(4)
        cut = rng.randrange(1, n)
        prompts.append(bases[i][:cut] + [1000 + rng.randrange(1000)] * 3)
        reach = min(held_tokens.get(i, 0), cut)
        truth.append((reach - reach % chunk) // 16)
    waiting = _prompt_requests(prompts)
    for r in waiting:
        scheduler.add_request(r)
    tree = scheduler.pending_tree
    tree.sync(waiting)
    walked = tree.tier_blocks(mirror)
    assert [walked[tree.tree_id(r)] for r in waiting] == truth
    assert [mirror.hit_blocks(r.block_hashes) for r in waiting] == truth
    # Ranking counts the tier like the GPU cache (the last token recomputed).
    hits = scheduler._peek_cached_tokens(waiting)
    assert hits == [
        min(b, (r.num_tokens - 1) // 16) * 16 for b, r in zip(truth, waiting)
    ]


def test_tier_hit_ranks_ahead_and_gpu_hit_still_counts():
    scheduler = _peek_scheduler()
    gpu_base, tier_base, cold = (list(range(k, k + 200)) for k in (0, 5000, 9000))
    _cache(scheduler, _prompt_requests([gpu_base[:64]]))
    mirror = scheduler.tier_mirror = _mirror()
    chunks = [tier_base[i : i + CHUNK] for i in range(0, 192, CHUNK)]
    mirror.apply([_stored(chunks, None)[0]])
    reqs = _prompt_requests([cold, gpu_base, tier_base, cold[:150]])
    for r in reqs:
        scheduler.add_request(r)
    scheduler._reorder_waiting_peek_lpm()
    # tier 192 tokens, GPU 64, then the cold ones by arrival.
    assert _order(scheduler) == ["p2", "p1", "p0", "p3"]


def test_tier_mirror_needs_kv_events_and_a_connector():
    # Without a KV connector (or with its events off) there is no tier to
    # mirror, and ranking uses the GPU prefix cache only.
    assert _peek_scheduler().tier_mirror is None


def test_tier_extends_the_gpu_hit_and_respects_external_kv_limits():
    # The connector loads from where the GPU hit ends: a tier that lost the
    # first chunk still serves the rest of a request whose start is on GPU.
    scheduler = _peek_scheduler()
    prompt = list(range(7000, 7200))
    _cache(scheduler, _prompt_requests([prompt[:64]]))
    mirror = scheduler.tier_mirror = _mirror()
    e1, (h1, h2, h3) = _stored([prompt[0:64], prompt[64:128], prompt[128:192]], None)
    mirror.apply([e1, BlockRemoved(block_hashes=[h1], medium="CPU")])
    reqs = _prompt_requests([prompt, prompt])
    reqs[1].prefix_cache_hit_limit = 100  # reads only the local prefix cache
    for r in reqs:
        scheduler.add_request(r)
    scheduler.pending_tree.sync(reqs)
    assert scheduler._peek_cached_tokens(reqs) == [192, 64]
    # A GPU hit ending mid-chunk: the connector starts at that chunk's start.
    other = list(range(8000, 8200))
    _cache(scheduler, _prompt_requests([other[:96]]))  # 6 blocks on GPU
    e2, (g1, _, _) = _stored(
        [other[0:64], other[64:128], other[128:192]], None, start=5
    )
    mirror.apply([e2])
    (late,) = _prompt_requests([other])
    late.request_id = "late"
    scheduler.add_request(late)
    scheduler.pending_tree.sync(reqs + [late])
    assert scheduler._peek_cached_tokens(reqs + [late])[2] == 192
    mirror.apply([BlockRemoved(block_hashes=[g1], medium="CPU")])
    assert scheduler._peek_cached_tokens(reqs + [late])[2] == 192


def test_tier_mirror_orphan_index_stays_bounded():
    # An orphan announced and evicted again and again, its parent never seen,
    # leaves nothing behind.
    mirror = _mirror()
    chunk = list(range(64))
    for _ in range(50):
        event, (h,) = _stored([chunk], 999, start=0)
        mirror.apply([event, BlockRemoved(block_hashes=[h], medium="CPU")])
    assert not mirror._orphans and not mirror._children
    # Past MAX_ORPHANS, the oldest goes, from the parent's index too.
    small = _mirror()
    small.MAX_ORPHANS = 2
    for i in range(5):
        small.apply([_stored([chunk], 1000 + i, start=i)[0]])
    assert len(small._orphans) == 2
    assert sum(len(kids) for kids in small._children.values()) == 2


def test_tier_mirror_orphan_placed_under_another_parent_is_removable():
    # A chunk first seen as an orphan, then stored under a known parent, is
    # held; its removal must then release it.
    prompt = list(range(5000, 5200))
    (req,) = _prompt_requests([prompt])
    mirror = _mirror()
    e1, (h1,) = _stored([prompt[0:64]], None)
    orphan, (h2,) = _stored([prompt[64:128]], 999, start=1)
    placed = BlockStored(
        block_hashes=[h2],
        parent_block_hash=h1,
        token_ids=prompt[64:128],
        block_size=CHUNK,
        lora_id=None,
        medium="CPU",
        lora_name=None,
    )
    mirror.apply([e1, orphan, placed])
    assert mirror.hit_blocks(req.block_hashes) == 8
    mirror.apply([BlockRemoved(block_hashes=[h2], medium="CPU")])
    assert mirror.hit_blocks(req.block_hashes) == 4
    assert not mirror._orphans and not mirror._children


def _lmcache_scheduler(**extra):
    """A peek-lpm scheduler with a KV connector configured as LMCache's
    multi-process connector, with KV cache events on."""
    from tests.v1.kv_connector.unit.utils import MockKVConfig

    scheduler = _peek_scheduler(use_kv_connector=MockKVConfig(matched_tokens=0))
    transfer = scheduler.vllm_config.kv_transfer_config
    transfer.kv_connector = "LMCacheMPConnector"
    transfer.kv_connector_extra_config = dict(extra)
    scheduler.enable_kv_cache_events = True
    return scheduler


def test_tier_mirror_scope():
    scheduler = _lmcache_scheduler()
    assert scheduler._make_tier_mirror() is not None
    # Off with KV cache events off, where chunks may carry a LoRA the events
    # do not name, with lookahead hashing, outside the walk's single
    # full-attention group, and for other connectors.
    for attr, value in (
        ("enable_kv_cache_events", False),
        ("lora_config", object()),
        ("num_hash_lookahead_tokens", 16),
        ("pending_tree_hits", False),
    ):
        old = getattr(scheduler, attr)
        setattr(scheduler, attr, value)
        assert scheduler._make_tier_mirror() is None, attr
        setattr(scheduler, attr, old)
    scheduler.vllm_config.kv_transfer_config.kv_connector = "OtherConnector"
    assert scheduler._make_tier_mirror() is None
    # Off with several LMCache servers: a chunk loads only if all hold it.
    for urls in (["tcp://a", "tcp://b"], "tcp://a,tcp://b"):
        two = _lmcache_scheduler(**{"lmcache.mp.server_urls": urls})
        assert two._make_tier_mirror() is None
    for urls in ("tcp://a", ["tcp://a", " "]):
        one = _lmcache_scheduler(**{"lmcache.mp.server_urls": urls})
        assert one._make_tier_mirror() is not None
    # Off with eager prefetch: LMCache keeps each request's arrival-time hit.
    eager = _lmcache_scheduler(**{"lmcache.mp.eager_prefetch": True})
    assert eager._make_tier_mirror() is None


def test_tier_mirror_built_from_an_lmcache_config():
    # Through the scheduler's own construction, not only _make_tier_mirror.
    from vllm.config import KVTransferConfig

    scheduler = create_scheduler(
        scheduling_policy="peek-lpm",
        enable_prefix_caching=True,
        use_kv_connector=KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"shared_storage_path": "/tmp/peek-lpm"},
        ),
    )
    assert scheduler.tier_mirror is None  # not LMCache, and events off


def test_connector_events_reach_the_tier_mirror():
    # The connector's tier events feed the mirror on the scheduler's own path
    # (update_from_output), and are still published unchanged.
    from tests.v1.kv_connector.unit.utils import MockKVConfig
    from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

    scheduler = _peek_scheduler(use_kv_connector=MockKVConfig(matched_tokens=0))
    assert scheduler.tier_mirror is None  # KV cache events are off
    scheduler = _lmcache_scheduler()
    scheduler.tier_mirror = scheduler._make_tier_mirror()
    assert scheduler.tier_mirror is not None and not scheduler.tier_mirror
    prompt = list(range(7000, 7200))
    event, _ = _stored([prompt[0:64], prompt[64:128]], None)
    scheduler.connector.take_events = lambda: (event,)
    published = []
    scheduler.kv_event_publisher.publish = published.append
    scheduler.update_from_output(scheduler.schedule(), EMPTY_MODEL_RUNNER_OUTPUT)
    assert published and published[0].events == [event]
    (req,) = _prompt_requests([prompt])
    assert scheduler.tier_mirror.hit_blocks(req.block_hashes) == 8


def test_connector_reset_clears_the_tier_mirror():
    # Connectors report no evictions when their cache is reset, so a chunk
    # stored again after it must not count twice.
    scheduler = _lmcache_scheduler()
    mirror = scheduler.tier_mirror = scheduler._make_tier_mirror()
    prompt = list(range(7000, 7200))
    (req,) = _prompt_requests([prompt])
    event, (h1,) = _stored([prompt[0:64]], None)
    mirror.apply([event])
    assert mirror.hit_blocks(req.block_hashes) == 4
    scheduler.connector.reset_cache = lambda: None
    assert scheduler.reset_connector_cache()
    assert not mirror and mirror.hit_blocks(req.block_hashes) == 0
    mirror.apply([event, BlockRemoved(block_hashes=[h1], medium="CPU")])
    assert mirror.hit_blocks(req.block_hashes) == 0
    # A failed reset leaves the tier, and the mirror, as they were.
    mirror.apply([event])
    scheduler.connector.reset_cache = lambda: False
    assert not scheduler.reset_connector_cache()
    assert mirror.hit_blocks(req.block_hashes) == 4


def test_malformed_connector_events_turn_the_mirror_off():
    # A malformed event never fails the step: ranking falls back to the GPU
    # prefix cache, and the events are still published.
    from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

    scheduler = _lmcache_scheduler()
    scheduler.tier_mirror = scheduler._make_tier_mirror()
    bad = BlockRemoved(block_hashes=None, medium="CPU")  # type: ignore[arg-type]
    scheduler.connector.take_events = lambda: (bad,)
    published = []
    scheduler.kv_event_publisher.publish = published.append
    scheduler.update_from_output(scheduler.schedule(), EMPTY_MODEL_RUNNER_OUTPUT)
    assert scheduler.tier_mirror is None
    assert published and published[0].events == [bad]


def test_tier_mirror_robust_to_duplicates_media_and_chunk_sizes():
    prompt = list(range(4000, 4200))
    (req,) = _prompt_requests([prompt])
    mirror = _mirror()
    e1, (h1,) = _stored([prompt[0:64]], None)
    # A chunk announced again is held until each announcement is withdrawn.
    mirror.apply([e1, e1, BlockRemoved(block_hashes=[h1], medium="CPU")])
    assert mirror.hit_blocks(req.block_hashes) == 4
    mirror.apply([BlockRemoved(block_hashes=[h1], medium="CPU")])
    assert mirror.hit_blocks(req.block_hashes) == 0
    # Only the CPU tier counts, not a slower one.
    mirror.apply([_stored([prompt[0:64]], None, medium="STORAGE")[0]])
    assert not mirror
    # Chunks of another size than the first are not mirrored.
    mirror.apply([e1])
    other_size = BlockStored(
        block_hashes=[77],
        parent_block_hash=None,
        token_ids=prompt[64:96],
        block_size=32,
        lora_id=None,
        medium="CPU",
        lora_name=None,
    )
    mirror.apply([other_size])
    # Tokens that do not fill exactly one chunk per hash are not mirrored.
    bad = BlockStored(
        block_hashes=[78],
        parent_block_hash=None,
        token_ids=prompt[0:80],
        block_size=64,
        lora_id=None,
        medium="CPU",
        lora_name=None,
    )
    mirror.apply([bad])
    assert 78 not in mirror._end
    assert mirror.chunk_blocks == 4 and len(mirror._end) == 1


# --- vLLM's native CPU offloading, mirrored from its self-describing events ---


def _native_events(prompt, num_chunks, blocks_per_chunk=4, removed=()):
    """BlockStored (then BlockRemoved for chunk indices in `removed`) events
    as vLLM's OffloadingConnector publishes them for `prompt`'s first chunks,
    built by its own events tracker from a request with real block hashes."""
    from tests.v1.kv_connector.unit.offloading_connector.test_events import (
        _group_config,
        _record_chunks,
        _removed_event,
        _stored_event,
        _tracker,
    )

    (req,) = _prompt_requests([prompt])
    tracker = _tracker()
    group = _group_config(block_size=16, blocks_per_chunk=blocks_per_chunk)
    keys = _record_chunks(tracker, req, group, num_chunks)
    events = list(tracker.take_events([_stored_event(keys)]))
    if removed:
        gone = [keys[i] for i in removed]
        events += list(tracker.take_events([_removed_event(gone)]))
    return req, events


def test_native_offloading_events_feed_the_mirror():
    # The tracker announces each vLLM block of a chunk; the mirror chains
    # them to the request's own block hashes and counts whole chunks.
    prompt = list(range(3000, 3000 + 16 * 13))
    req, events = _native_events(prompt, num_chunks=3)
    assert len(events) == 3 and all(e.block_size == 16 for e in events)
    mirror = pending_tree.TierMirror(16, sha256, chunk_blocks=4)
    mirror.apply(events)
    assert mirror.hit_blocks(req.block_hashes) == 12
    # From a GPU hit's end, chunk-aligned, as the connector looks up.
    assert mirror.hit_blocks(req.block_hashes, start=4) == 12
    # Evicting the middle chunk stops the hit before it.
    _, events = _native_events(prompt, num_chunks=3, removed=(1,))
    mirror = pending_tree.TierMirror(16, sha256, chunk_blocks=4)
    mirror.apply(events)
    assert mirror.hit_blocks(req.block_hashes) == 4
    # A storage-tier copy does not count until it is back on CPU.
    from vllm.distributed.kv_events import MEDIUM_STORAGE

    _, events = _native_events(prompt, num_chunks=2)
    for event in events:
        event.medium = MEDIUM_STORAGE
    mirror = pending_tree.TierMirror(16, sha256, chunk_blocks=4)
    mirror.apply(events)
    assert not mirror


def test_native_offloading_hit_counts_whole_offloaded_chunks():
    # One block of a 4-block chunk on CPU is not a hit the connector loads.
    prompt = list(range(6000, 6000 + 16 * 9))
    (req,) = _prompt_requests([prompt])
    one_block = BlockStored(
        block_hashes=[11],
        parent_block_hash=None,
        token_ids=prompt[:16],
        block_size=16,
        lora_id=None,
        medium="CPU",
        lora_name=None,
    )
    mirror = pending_tree.TierMirror(16, sha256, chunk_blocks=4)
    mirror.apply([one_block])
    assert mirror and mirror.hit_blocks(req.block_hashes) == 0
    # Entries that do not tile the connector's chunks are not mirrored.
    mirror = pending_tree.TierMirror(16, sha256, chunk_blocks=3)
    mirror.apply([_stored([prompt[:32]], None)[0]])  # a 2-block entry
    assert not mirror


def test_native_offloading_walk_ranks_by_the_cpu_tier():
    scheduler = _peek_scheduler()
    hot = list(range(20000, 20000 + 16 * 12 + 5))
    cold = list(range(40000, 40000 + 16 * 12 + 5))
    _, events = _native_events(hot, num_chunks=2)
    scheduler.tier_mirror = pending_tree.TierMirror(16, sha256, chunk_blocks=4)
    scheduler.tier_mirror.apply(events)
    reqs = _prompt_requests([cold, hot, cold[:100] + hot])
    for r in reqs:
        scheduler.add_request(r)
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ["p1", "p0", "p2"]
    assert scheduler._peek_cached_tokens(list(scheduler.waiting))[0] == 128


def test_tier_mirror_built_for_native_offloading():
    # Against the real OffloadingConnector: the grid is its offloaded chunk.
    from tests.v1.kv_connector.unit.offloading_connector.utils import RequestRunner

    runner = RequestRunner(
        block_size=16, num_gpu_blocks=64, async_scheduling=False, blocks_per_chunk=4
    )
    scheduler = runner.scheduler
    scheduler.pending_tree_hits = True
    scheduler.num_hash_lookahead_tokens = 0
    mirror = scheduler._make_tier_mirror()
    assert mirror is not None and mirror.chunk_blocks == 4
    # Without self-describing events, stores carry no tokens to chain.
    transfer = scheduler.vllm_config.kv_transfer_config
    transfer.kv_connector_extra_config["self_describing_kv_events"] = False
    assert scheduler._make_tier_mirror() is None


def test_tier_mirror_built_for_simple_cpu_offloading():
    scheduler = _lmcache_scheduler()
    scheduler.vllm_config.kv_transfer_config.kv_connector = "SimpleCPUOffloadConnector"
    mirror = scheduler._make_tier_mirror()
    assert mirror is not None and mirror.chunk_blocks == 0
    # Its per-block events: each block an entry, loaded per block.
    prompt = list(range(9000, 9000 + 16 * 5))
    (req,) = _prompt_requests([prompt])
    parent = None
    for i, h in enumerate([101, 102, 103]):
        mirror.apply(
            [
                BlockStored(
                    block_hashes=[h],
                    parent_block_hash=parent,
                    token_ids=prompt[16 * i : 16 * (i + 1)],
                    block_size=16,
                    lora_id=None,
                    medium="CPU",
                    lora_name=None,
                )
            ]
        )
        parent = h
    assert mirror.chunk_blocks == 1 and mirror.hit_blocks(req.block_hashes) == 3
    mirror.apply([BlockRemoved(block_hashes=[102], medium="CPU")])
    assert mirror.hit_blocks(req.block_hashes) == 1


def test_gpu_hit_goes_ahead_of_an_equal_cpu_tier_hit():
    # Same depth, one on GPU and one only on the CPU tier: GPU first, even
    # though the CPU-tier request arrived first; deeper still wins outright.
    scheduler = _peek_scheduler()
    on_gpu, on_cpu, deep_cpu = (
        list(range(k, k + 16 * 12 + 5)) for k in (0, 50000, 70000)
    )
    _cache(scheduler, _prompt_requests([on_gpu[:128]]))
    scheduler.tier_mirror = pending_tree.TierMirror(16, sha256, chunk_blocks=4)
    _, events = _native_events(on_cpu, num_chunks=2)
    _, deep = _native_events(deep_cpu, num_chunks=3)
    scheduler.tier_mirror.apply(events + deep)
    reqs = _prompt_requests([on_cpu, on_gpu, deep_cpu])
    for r in reqs:
        scheduler.add_request(r)
    scheduler.pending_tree.sync(reqs)  # as the reorder does first
    assert scheduler._peek_cached_tokens(reqs) == [128, 128, 192]
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ["p2", "p1", "p0"]


# --- Robustness and admission parity (third review) ---


def _shared_waiting(scheduler, n=3):
    a = list(range(1000, 1064))
    _cache(scheduler, _prompt_requests([a + [9] * 16]))
    for r in _prompt_requests([a + [i] * 16 for i in range(n)]):
        scheduler.add_request(r)


@pytest.mark.parametrize("where", ["sync", "walk"])
def test_pending_tree_failure_falls_back_to_probes(where, monkeypatch):
    scheduler = _peek_scheduler()
    _shared_waiting(scheduler)
    tree = scheduler.pending_tree
    assert tree is not None and scheduler.pending_tree_hits

    def fail(*args, **kwargs):
        raise RuntimeError("peek-kv failed")

    monkeypatch.setattr(tree, "sync" if where == "sync" else "cached_blocks", fail)
    scheduler._reorder_waiting_peek_lpm()  # does not raise
    assert scheduler.pending_tree is None and not scheduler.pending_tree_hits
    # Per-request probes from now on, through schedule() too.
    scheduler.schedule()


def test_pending_tree_panic_is_caught_but_interrupts_are_not(monkeypatch):
    class PanicException(BaseException):  # as pyo3 raises a Rust panic
        pass

    for exc, caught in ((PanicException("panic"), True), (KeyboardInterrupt(), False)):
        scheduler = _peek_scheduler()
        _shared_waiting(scheduler)

        def fail(*args, exc=exc, **kwargs):
            raise exc

        monkeypatch.setattr(scheduler.pending_tree, "sync", fail)
        if caught:
            scheduler._reorder_waiting_peek_lpm()
            assert scheduler.pending_tree is None
        else:
            with pytest.raises(KeyboardInterrupt):
                scheduler._reorder_waiting_peek_lpm()


def test_tree_released_once_the_waiting_queue_is_empty():
    scheduler = _peek_scheduler(max_num_seqs=2)
    reqs = create_requests(num_requests=2, num_tokens=64, same_prompt=True)
    for r in reqs:
        scheduler.add_request(r)
    scheduler.schedule()  # the reorder syncs both, then both are admitted
    assert len(scheduler.pending_tree) == 2
    scheduler.finish_requests(
        [r.request_id for r in reqs], RequestStatus.FINISHED_ABORTED
    )
    scheduler.schedule()  # idle: nothing waiting
    assert len(scheduler.pending_tree) == 0


def test_hit_limit_probe_matches_admission_with_a_sliding_window():
    # With a sliding window, the hit is not monotone in its cap: capping the
    # unbounded hit over-ranks a prompt-logprobs request.
    import torch

    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec

    scheduler = create_scheduler(
        scheduling_policy="peek-lpm",
        enable_prefix_caching=True,
        block_size=16,
        kv_cache_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            sliding_window=32,
        ),
    )
    assert not scheduler.pending_tree_hits
    prompt = list(range(1000, 1320))
    (seed,) = _prompt_requests([prompt + [1]])
    _cache(scheduler, [seed])
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    for i in range(4, 12):  # evict the middle of the prompt
        key = make_block_hash_with_group_id(seed.block_hashes[i], 0)
        block = pool.cached_block_hash_to_block.get_one_block(key)
        assert block is not None
        pool._maybe_evict_cached_block(block)
    for limit in (100, 160, 250):
        (r,) = _prompt_requests([prompt + [2, 3]])
        r.prefix_cache_hit_limit = limit
        _, admitted, _ = manager.get_computed_blocks(r)
        assert scheduler._peek_gpu_cached_tokens([r]) == [admitted], limit


@pytest.mark.parametrize("walk", [True, False])
def test_prefix_lm_hit_is_ranked_as_admission_caps_it(walk):
    # A PrefixLM request's hits stop at its prefix end, even when its whole
    # prompt is cached (a resend).
    from vllm.v1.core.sched.prefix_lm_scheduler import PrefixLMScheduler

    from .test_prefix_lm_scheduler import make_request

    scheduler = create_scheduler(
        scheduling_policy="peek-lpm",
        enable_prefix_caching=True,
        scheduler_cls=PrefixLMScheduler,
    )
    if not walk:
        scheduler.pending_tree_hits = False
    prompt = list(range(100, 196))
    _cache(scheduler, [make_request("seed", prompt, 48)])
    reqs = [make_request(f"r{i}", prompt, 48) for i in range(2)]
    if walk:
        scheduler.pending_tree.sync(reqs)
        assert scheduler.pending_tree.tree.has_sharing()
    admitted = [scheduler._get_local_prefix_cache_hit(r)[1] for r in reqs]
    assert admitted == [48, 48]
    assert scheduler._peek_gpu_cached_tokens(reqs) == admitted


def test_intern_tables_reset_once_the_tree_is_empty():
    scheduler = _peek_scheduler()
    tree = scheduler.pending_tree
    reqs = _prompt_requests([[i] * 160 for i in range(20)])
    tree.sync(reqs)
    assert len(tree._block_hash) == 200
    tree.sync(reqs[:1])
    assert len(tree._block_hash) == 200  # ids are reused while any is held
    tree.sync([])
    assert not tree._block_hash and not tree._block_id and not tree._free
    tree.sync(reqs[:2])  # still usable
    assert len(tree._block_hash) == 20
