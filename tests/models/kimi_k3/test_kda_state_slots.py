# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA state groups packed as slots of the DSA rows (VLLM_PACKED_KV_STATE_SLOTS),
on CPU, at the max-throughput layouts: D DP4xDCP4 (TP4, 4096-token rows), P DEP8
(TP1, 16384-token rows) and the DCP16 decode (TP16, 1024-token rows), BLHNC packed
rows, fp8 MLA, MXFP4 indexer keys, FP32 KDA state, BF16 conv, K=7, the release
GQA draft packed at the 128-token hit unit.

Each KDA group holds one running-state block per request, so with G groups a
request takes G rows although each group fills only part of one (3 x 23 states =
63.5 % of a D row). With 4 groups of <= 18 states and 2 slots per row, a
request's states take 2 rows. The change is allocation layout only: every state
page lives inside its slot, a slot inside its row, and an unset knob plans
exactly as before.
"""

import math
from dataclasses import replace

import pytest
import torch

from tests.models.kimi_k3.test_gqa_draft_kv_plan import (
    LAYOUT,
    _config,
    _specs,
)
from tests.v1.core.test_prefix_caching import make_request
from vllm.models.kimi_k3.nvidia.gqa_draft import GQADraftKVCacheGrouping
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import SlotBlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import (
    _get_kv_cache_bytes_per_block,
    get_kv_cache_config_from_groups,
)
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
    init_none_hash,
    resolve_dcp_kv_block_size,
)
from vllm.v1.kv_cache_interface import KVCacheGroupSpec, MambaSpec
from vllm.v1.worker.utils import allocate_kv_cache

pytestmark = pytest.mark.cpu_test

HIT_UNIT = 128
# name: (TP = DCP, packed DSA block, K, served KDA groups today)
POINTS = {
    "D_EP16_TP4_DCP4": (4, 4096, 7, 3),
    "P_DEP8_TP1": (1, 16384, 7, 3),
    "D_DCP16_TP16": (16, 1024, 7, 5),
}


@pytest.fixture(autouse=True)
def _hash_fn():
    init_none_hash(sha256)


@pytest.fixture(autouse=True)
def _no_pins(monkeypatch):
    for name in (
        "VLLM_KIMI_K3_PACKED_BLOCK_SIZE",
        "VLLM_PACKED_KV_STATE_GROUPS",
        "VLLM_PACKED_KV_STATE_SLOTS",
    ):
        monkeypatch.delenv(name, raising=False)


def _plan(point: str, groups: int, slots: int = 0) -> list[KVCacheGroupSpec]:
    tp, block_size, k, _ = POINTS[point]
    with pytest.MonkeyPatch.context() as env:
        env.setenv("VLLM_PACKED_KV_STATE_GROUPS", str(groups))
        if slots:
            env.setenv("VLLM_PACKED_KV_STATE_SLOTS", str(slots))
        return GQADraftKVCacheGrouping.get_kv_cache_groups(
            _config(block_size), _specs(tp, block_size, k, "release")
        )


def _state(groups: list[KVCacheGroupSpec]) -> list[KVCacheGroupSpec]:
    return [g for g in groups if isinstance(g.kv_cache_spec.first_spec, MambaSpec)]


def _draft(groups: list[KVCacheGroupSpec]) -> KVCacheGroupSpec:
    (group,) = [g for g in groups if g.layer_names[0].startswith("draft.")]
    return group


def _signature(groups: list[KVCacheGroupSpec]) -> list:
    return [
        (g.layer_names, g.kv_cache_spec, g.blocks_per_pool_block) for g in groups
    ]


@pytest.mark.parametrize("point", POINTS)
def test_unset_plans_as_today(point):
    """Unset (or 1) the knob changes nothing: the served groups, unpacked."""
    served = POINTS[point][3]
    base = _plan(point, served)
    assert all(g.blocks_per_pool_block == 1 for g in _state(base))
    assert _signature(_plan(point, served, slots=1)) == _signature(base)


@pytest.mark.parametrize("point", POINTS)
def test_four_groups_pack_two_slots_per_row(point):
    """4 KDA groups of <= 18 states fit 2 per row at every TP: the rows, the
    groups' layers and the draft's slots are those of the unpacked 4-group
    plan; only the state groups' blocks become half-row slots."""
    unpacked = _plan(point, 4)
    packed = _plan(point, 4, slots=2)
    state = _state(packed)
    assert len(state) == 4
    assert max(len(g.layer_names) for g in state) == 18
    assert sum(len(g.layer_names) for g in state) == 69
    assert [g.blocks_per_pool_block for g in state] == [2] * 4
    assert [(g.layer_names, g.kv_cache_spec) for g in packed] == [
        (g.layer_names, g.kv_cache_spec) for g in unpacked
    ]
    row = _get_kv_cache_bytes_per_block(packed, LAYOUT)
    assert row == _get_kv_cache_bytes_per_block(unpacked, LAYOUT)
    assert row == _get_kv_cache_bytes_per_block(_plan(point, POINTS[point][3]), LAYOUT)
    assert _draft(packed).blocks_per_pool_block == _draft(unpacked).blocks_per_pool_block
    for g in state:
        page = g.kv_cache_spec.first_spec.page_size_bytes
        assert len(g.layer_names) * page <= row // 2


def test_served_three_groups_do_not_fit_two_slots():
    """D's served 3 x 23 states (40.4 MB) exceed half a 63.6 MB row: refused at
    startup, naming the group count to raise."""
    with pytest.raises(ValueError, match="raise VLLM_PACKED_KV_STATE_GROUPS"):
        _plan("D_EP16_TP4_DCP4", 3, slots=2)


@pytest.mark.parametrize("point", ["D_EP16_TP4_DCP4", "D_DCP16_TP16"])
def test_state_slots_tile_the_rows(point):
    """Slot ``j`` of a state group is the ``j % 2``-th half of row ``j // 2``:
    the planner's tensors and the worker's views put every layer's state page
    of a slot inside that half, at the slot's stride, so a slot write never
    reaches the other slot or another row (another group's)."""
    groups = _plan(point, 4, slots=2)
    row = _get_kv_cache_bytes_per_block(groups, LAYOUT)
    num_rows = 3
    config = get_kv_cache_config_from_groups(
        _config(POINTS[point][1]), groups, num_rows * row
    )
    assert config.num_blocks == num_rows
    views = allocate_kv_cache(config, torch.device("cpu"), LAYOUT)
    base = views[groups[0].layer_names[0]].untyped_storage().data_ptr()
    for group in _state(groups):
        (tensor,) = [t for t in config.kv_cache_tensors if t.layers == group.layer_names]
        page = group.kv_cache_spec.first_spec.page_size_bytes
        assert tensor.block_stride * 2 == row
        assert (tensor.layer_stride, tensor.offset) == (page, 0)
        assert config.num_blocks_of(tensor) == num_rows * 2
        for i, name in enumerate(group.layer_names):
            view = views[name]
            assert view.untyped_storage().data_ptr() == base
            assert view.shape[0] == num_rows * 2
            for slot in range(num_rows * 2):
                first = view[slot].data_ptr() - base
                size = view[slot].numel() * view.element_size()
                assert (first, size) == (
                    slot // 2 * row + slot % 2 * (row // 2) + i * page,
                    page,
                )
                lo = slot // 2 * row + slot % 2 * (row // 2)
                assert lo <= first and first + size <= lo + row // 2
    # The DSA row tensors keep the row stride and every row.
    for tensor in config.kv_cache_tensors:
        if not any(set(tensor.layers) <= set(g.layer_names) for g in _state(groups)):
            if not set(tensor.layers) <= set(_draft(groups).layer_names):
                assert tensor.block_stride == row
                assert config.num_blocks_of(tensor) == num_rows


def _manager(point: str, groups: int, slots: int, num_rows: int) -> KVCacheManager:
    tp, block_size, _, _ = POINTS[point]
    plan = _plan(point, groups, slots)
    row = _get_kv_cache_bytes_per_block(plan, LAYOUT)
    kv_cache_config = generate_scheduler_kv_cache_config(
        [get_kv_cache_config_from_groups(_config(block_size), plan, num_rows * row)]
    )
    return KVCacheManager(
        kv_cache_config,
        max_model_len=1 << 20,
        enable_caching=True,
        hash_block_size=HIT_UNIT,
        scheduler_block_size=math.lcm(
            *(resolve_dcp_kv_block_size(g.kv_cache_spec, tp) for g in plan)
        ),
        dcp_world_size=tp,
    )


def _state_managers(manager: KVCacheManager) -> list:
    return [
        m
        for m in manager.coordinator.single_type_managers
        if isinstance(getattr(m.kv_cache_spec, "first_spec", m.kv_cache_spec), MambaSpec)
    ]


def _state_usage(manager: KVCacheManager) -> tuple[int, int]:
    """(state blocks the requests hold, pool rows the state groups take)."""
    blocks = rows = 0
    for m in _state_managers(manager):
        held = {
            b.block_id
            for req_blocks in m.req_to_blocks.values()
            for b in req_blocks
            if not b.is_null
        }
        blocks += len(held)
        pool = m.block_pool
        rows += len(pool._held) if isinstance(pool, SlotBlockPool) else len(held)
    return blocks, rows


def _decode_requests(manager: KVCacheManager, n: int, prompt: int, start: int = 0):
    """n requests that prefilled ``prompt`` tokens (one chunk), now decoding."""
    reqs = []
    for i in range(start, start + n):
        req = make_request(f"r{i}", [i] * 7 + list(range(prompt - 7)), HIT_UNIT, sha256)
        assert manager.allocate_slots(req, prompt) is not None, i
        req.num_computed_tokens = prompt
        reqs.append(req)
    return reqs


PROMPT = 4096 * 4  # one DSA row over DCP4


def test_state_rows_per_decoding_request():
    """D EP16, 10 decoding requests: their states take 3 rows each today
    (3 groups), 4 unpacked with 4 groups, half that packed; the DSA and draft
    rows do not move. Slots freed by finished requests are reused before new
    rows are taken, and a row returns to the pool once both its slots are free."""
    point, n = "D_EP16_TP4_DCP4", 10
    use = {}
    for arm, (groups, slots) in {"served3": (3, 0), "g4": (4, 0), "pack": (4, 2)}.items():
        manager = _manager(point, groups, slots, num_rows=400)
        free0 = manager.block_pool.get_num_free_blocks()
        reqs = _decode_requests(manager, n, PROMPT)
        blocks, rows = _state_usage(manager)
        used = free0 - manager.block_pool.get_num_free_blocks()
        use[arm] = (blocks, rows, used - rows, manager, reqs)
    # Same state blocks per group and request; the other rows are unchanged.
    assert use["g4"][0] == use["pack"][0]
    assert use["served3"][2] == use["g4"][2] == use["pack"][2]
    per_req = use["g4"][0] // (4 * n)
    assert use["g4"][0] == 4 * n * per_req and use["served3"][0] == 3 * n * per_req
    # Packed: two slots per row, every row full (n even).
    assert use["pack"][1] * 2 == use["pack"][0]
    assert use["served3"][1] - use["pack"][1] == n * per_req
    blocks, rows, _, manager, reqs = use["pack"]
    for req in reqs[1::2]:
        manager.free(req)
    # Every row still holds an even request's slot.
    assert _state_usage(manager) == (blocks // 2, rows)
    before = manager.block_pool.get_num_free_blocks()
    newer = _decode_requests(manager, n // 2, PROMPT, start=100)
    # The new requests take the freed slots: no new state row.
    assert _state_usage(manager) == (blocks, rows)
    # Only DSA rows (and draft slots, which may reuse freed draft rows) are new.
    other_rows = use["pack"][2] // n
    assert before - manager.block_pool.get_num_free_blocks() <= n // 2 * other_rows
    for req in reqs[0::2]:
        manager.free(req)
    # Each row still holds a newer request's slot; once those finish no state
    # row is held (rows with cached slots go back to the pool's LRU end).
    assert _state_usage(manager) == (blocks // 2, rows)
    for req in newer:
        manager.free(req)
    assert _state_usage(manager) == (0, 0)


def test_admission_counts_pool_rows_of_slots():
    """Admission prices a packed state group in pool rows: a new request's
    4 state blocks need no row while held rows have free slots, and 4 / 2 rows
    otherwise (not 4)."""
    manager = _manager("D_EP16_TP4_DCP4", 4, 2, num_rows=400)
    _decode_requests(manager, 1, PROMPT)
    coord = manager.coordinator
    state_ids = [
        i
        for i, m in enumerate(coord.single_type_managers)
        if m in _state_managers(manager)
    ]
    assert len(state_ids) == 4
    req = make_request("new", [9] * 7 + list(range(PROMPT - 7)), HIT_UNIT, sha256)
    per_group = [
        coord.single_type_managers[i].get_num_blocks_to_allocate(
            req.request_id, PROMPT, [], 0, 0, PROMPT
        )
        for i in state_ids
    ]
    # Each group's held row has its second slot free.
    assert per_group == [0, 0, 0, 0]
    _decode_requests(manager, 1, PROMPT, start=50)
    per_group = [
        coord.single_type_managers[i].get_num_blocks_to_allocate(
            req.request_id, PROMPT, [], 0, 0, PROMPT
        )
        for i in state_ids
    ]
    assert per_group == [1, 1, 1, 1]
    assert sum(per_group) == 4  # a row per group; amortized 2 per request


@pytest.mark.parametrize("point", POINTS)
def test_slot_count_must_tile_the_row(point, monkeypatch):
    """A slot count that does not tile the row at the slot alignment, or whose
    slots cannot hold 18 states, is refused."""
    with pytest.raises(ValueError, match="VLLM_PACKED_KV_STATE_SLOTS=3"):
        _plan(point, 4, slots=3)


def test_spec_dtypes_are_served_precision():
    """The packed states keep FP32 SSM and BF16 conv (precision policy)."""
    (g, *_) = _state(_plan("D_EP16_TP4_DCP4", 4, slots=2))
    spec = g.kv_cache_spec.first_spec
    assert spec.dtypes == (torch.bfloat16, torch.float32)
    assert replace(spec) == spec


# Prefix-cache hits on packed state slots. A KDA hit resumes from
# the cached state of a partial (128-token grid) tail: the manager copies that
# state block into a private block (copy-on-write) and the worker applies the
# copy through the group's views. A packed group's block ids are slot ids, so
# the copy must move slot src to slot dst, never treat a slot id as a pool row.


def _fill_random(views: dict, seed: int) -> torch.Tensor:
    """Random bytes over the one shared KV allocation; returns its byte view."""
    first = next(iter(views.values()))
    first = first[0] if isinstance(first, (list, tuple)) else first
    storage = first.untyped_storage()
    raw = torch.empty(0, dtype=torch.uint8, device=first.device)
    raw.set_(storage, 0, (storage.nbytes(),))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw.copy_(torch.randint(0, 256, (raw.numel(),), dtype=torch.uint8, generator=gen))
    return raw


def _expected_after(
    raw: torch.Tensor,
    copy_groups,
    config,
    copies: list,
) -> torch.Tensor:
    """The bytes after ``copies`` by construction: every view of the copy's
    group, its block dst set to its block src (a block = slot for a packed
    group), from a snapshot taken before any copy."""
    before = raw.clone()
    after = raw.clone()

    def on(base: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
        out = torch.empty(0, dtype=view.dtype, device=view.device)
        out.set_(
            base.untyped_storage(), view.storage_offset(), view.size(), view.stride()
        )
        return out

    for c in copies:
        views = copy_groups.views[c.group_id]
        blocks = _group_blocks(config, c.group_id)
        for view in views:
            ratio = view.shape[0] // blocks
            src = on(before, view).unflatten(0, (blocks, ratio))
            dst = on(after, view).unflatten(0, (blocks, ratio))
            dst[c.dst_block_id] = src[c.src_block_id]
    return after


def _group_blocks(config, gid: int) -> int:
    """Blocks of group ``gid`` (slots for a packed group) in ``config``."""
    return config.num_blocks * config.kv_cache_groups[gid].blocks_per_pool_block


def _views_and_groups(point: str, num_rows: int, device: str):
    from vllm.v1.worker.utils import build_kv_block_copy_groups

    groups = _plan(point, 4, slots=2)
    row = _get_kv_cache_bytes_per_block(groups, LAYOUT)
    config = get_kv_cache_config_from_groups(
        _config(POINTS[point][1]), groups, num_rows * row
    )
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        # The runner's device carries its index; cuda != cuda:0 in its filter.
        dev = torch.device("cuda", torch.cuda.current_device())
    views = allocate_kv_cache(config, dev, LAYOUT)
    copy_groups = build_kv_block_copy_groups(config.kv_cache_groups, views, dev)
    # Every group's views are present (a device mismatch would leave them out
    # and make every copy a no-op).
    for gid, group in enumerate(config.kv_cache_groups):
        assert copy_groups.views[gid], (gid, group.layer_names[:2])
    return config, views, copy_groups


def _devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("point", ["D_EP16_TP4_DCP4", "D_DCP16_TP16"])
def test_cow_copy_moves_one_slot(point, device):
    """A copy of a packed state group moves exactly slot src's state pages to
    slot dst (every layer of the group), across rows, within a row and between
    odd and even slots; no other byte of the allocation changes. A DSA row copy
    in the same batch still moves its whole row."""
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

    num_rows = 5
    config, views, copy_groups = _views_and_groups(point, num_rows, device)
    state_ids = [
        i for i, g in enumerate(config.kv_cache_groups) if g.blocks_per_pool_block == 2
        and isinstance(g.kv_cache_spec.first_spec, MambaSpec)
    ]
    assert len(state_ids) == 4
    dsa_id = next(
        i for i, g in enumerate(config.kv_cache_groups)
        if g.blocks_per_pool_block == 1 and not g.layer_names[0].startswith("draft.")
        and i not in state_ids
    )
    raw = _fill_random(views, seed=1204)
    kv_caches = [
        t for v in views.values() for t in (v if isinstance(v, (list, tuple)) else [v])
    ]
    batches = [
        # cross-row odd -> even, even -> odd, a DSA row copy beside them
        [
            KVCacheBlockCopy(3, 4, state_ids[0]),
            KVCacheBlockCopy(2, 9, state_ids[1]),
            KVCacheBlockCopy(1, 3, dsa_id),
        ],
        # within one row (slot 0 -> slot 1) and the last slot
        [KVCacheBlockCopy(6, 7, state_ids[2]), KVCacheBlockCopy(9, 1, state_ids[3])],
    ]
    for copies in batches:
        expected = _expected_after(raw, copy_groups, config, copies)
        copy_kv_cache_blocks_inplace(
            kv_caches, config.num_blocks, copies, copy_groups
        )
        if device == "cuda":
            torch.cuda.synchronize()
        bad = (raw != expected).nonzero()
        assert bad.numel() == 0, (
            f"{bad.numel()} bytes differ, first at {bad[:4].flatten().tolist()}"
        )
        # The state copy really moved bytes (src and dst differed before).
        for c in copies:
            for view in copy_groups.views[c.group_id][:1]:
                blocks = _group_blocks(config, c.group_id)
                v = view.unflatten(0, (blocks, view.shape[0] // blocks))
                assert torch.equal(
                    v[c.dst_block_id].contiguous().view(torch.uint8),
                    v[c.src_block_id].contiguous().view(torch.uint8),
                )
