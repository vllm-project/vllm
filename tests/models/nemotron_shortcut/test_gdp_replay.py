# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP replay (`--use-replayssm` on GDP layers) wiring, on CPU with the
FlashInfer op faked: the tracker commit rule, tracker binding and the per-step
commit claim, the gate parameters the op reads,
and what `NemotronShortcutGDPMixer` hands the op for spec, decode and prefill rows.
The op's arithmetic is FlashInfer's and is covered by its own tests."""

import inspect
import random
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig, get_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.models.nemotron_shortcut.nvidia import gdp as gdp_module
from vllm.models.nemotron_shortcut.nvidia.gdp import (
    NemotronShortcutGDPMixer,
    gdp_replay_state_dtype,
    gdp_replay_state_shape,
)
from vllm.models.nemotron_shortcut.nvidia.gdp_replay import (
    FLUSH_MIN,
    GdpReplayTrackers,
)
from vllm.v1.worker.mamba_utils import PrefixCachePublish

from .utils import make_config, make_kv_cache_config

HEADS, NUM_BLOCKS = 2, 12


def _bound_trackers(num_blocks: int, conv_rows: int) -> GdpReplayTrackers:
    trackers = GdpReplayTrackers()
    trackers.bind(torch.zeros(num_blocks, conv_rows, 4))
    return trackers


def _reference_commit(base, hist_len, bank, prev_query_len, accepted, modulus):
    """COMMON.md §4.3 of FlashInfer's gdp_conv_replay, plus the deferral:
    nothing is committed for a block whose last step was not a replay step."""
    if prev_query_len == 0:
        return base, hist_len, bank
    flush = hist_len >= FLUSH_MIN
    if flush:
        base = (base + hist_len) % modulus
        bank ^= 1
        hist_len = 0
    return base, hist_len + accepted, bank


def test_commit_follows_the_op_contract_over_many_steps():
    generator = torch.Generator().manual_seed(0)
    modulus, tokens = 12, 8
    trackers = _bound_trackers(NUM_BLOCKS, modulus)
    slots = torch.tensor([3, 5, 9], dtype=torch.int32)
    expected = {int(s): (0, 0, 0) for s in slots}
    prev_query_len = {int(s): 0 for s in slots}
    for _ in range(200):
        query_lens = torch.randint(1, tokens + 1, (3,), generator=generator)
        accepted = torch.minimum(
            torch.randint(1, tokens + 1, (3,), generator=generator),
            torch.tensor([max(prev_query_len[int(s)], 1) for s in slots]),
        )
        base, hist_len, bank = trackers.commit(slots, accepted, query_lens)
        for row, slot in enumerate(slots.tolist()):
            expected[slot] = _reference_commit(
                *expected[slot], prev_query_len[slot], int(accepted[row]), modulus
            )
            prev_query_len[slot] = int(query_lens[row])
            assert (int(base[row]), int(hist_len[row]), int(bank[row])) == (
                expected[slot]
            )
            # The op's bounds: banked history fits one bank of 8 + T slots.
            assert int(hist_len[row]) <= 8 + tokens
            assert 0 <= int(base[row]) < modulus


def test_commit_skips_reset_blocks_and_records_query_lengths():
    trackers = _bound_trackers(NUM_BLOCKS, 4)
    trackers.hist_len[2], trackers.prev_query_len[2] = 5, 4
    trackers.hist_len[3], trackers.prev_query_len[3] = 5, 4
    trackers.reset(torch.tensor([3], dtype=torch.int32))

    slots = torch.tensor([2, 3], dtype=torch.int32)
    _, hist_len, _ = trackers.commit(
        slots, torch.tensor([2, 2]), torch.tensor([4, 1], dtype=torch.int32)
    )

    assert hist_len.tolist() == [7, 0]
    assert trackers.prev_query_len[slots.long()].tolist() == [4, 1]


def test_padding_rows_touch_only_the_null_block():
    trackers = _bound_trackers(NUM_BLOCKS, 4)
    trackers.hist_len[1:] = 3
    trackers.prev_query_len[1:] = 2
    before = trackers.hist_len[1:].clone()

    trackers.commit(torch.zeros(4, dtype=torch.int32), torch.ones(4), torch.ones(4))
    trackers.reset(torch.zeros(4, dtype=torch.int32))

    assert torch.equal(trackers.hist_len[1:], before)


def _publishing_step():
    """Trackers after a planned step of six decode rows, in three layers (two
    in group A, one in group B, so block ids differ per group, and an
    attention group first), and what the runner knows after sampling. Blocks
    of 16 tokens; a row's request is `idx_mapping[row]`. Per row: live block,
    (base, hist_len, bank), tokens run, tokens kept, tokens computed after
    the step, and the step's live column."""
    trackers = GdpReplayTrackers()
    trackers.commit_after_sampling = True
    for layer in range(3):
        trackers.register(f"layer{layer}")
    trackers.bind(torch.zeros(40, 12, 4))
    trackers.initialize_kv_cache(
        make_kv_cache_config(["attn"], ["layer0", "layer1"], ["layer2"])
    )
    rows = [
        # crosses 16 three tokens into the step; the live block is column 1
        (5, (7, 3, 1), 4, 3, 18, 1),
        # flushes (hist_len 9) and crosses 32 with its second kept token
        (8, (10, 9, 0), 4, 2, 33, 2),
        # lands exactly on 16 in its live block: an in-place publish
        (11, (2, 4, 0), 2, 2, 16, 0),
        # crosses nothing
        (13, (1, 2, 0), 4, 1, 20, 1),
        # crosses 16, but the boundary block is not allocated
        (14, (0, 1, 0), 4, 4, 18, 1),
        # claims the boundary block is live without landing on it: skipped
        (15, (0, 1, 0), 4, 3, 17, 0),
    ]
    idx_mapping = torch.tensor([3, 0, 5, 1, 4, 2, 6], dtype=torch.int32)
    computed = torch.zeros(7, dtype=torch.int32)
    live_cols = torch.zeros(7, dtype=torch.int32)
    group_a = torch.zeros(7, 3, dtype=torch.int32)
    group_a[0, :2] = torch.tensor([4, 5])
    group_a[1] = torch.tensor([6, 7, 8])
    group_a[2, 0] = 11
    group_a[3, :2] = torch.tensor([12, 13])
    group_a[4, 1] = 14
    group_a[5, 0] = 15
    group_b = torch.where(group_a > 0, group_a + 20, 0)
    for row, (slot, cursors, run, _, after, live_col) in enumerate(rows):
        for tracker, value in zip(trackers.trackers[:3], cursors):
            tracker[slot] = value
        trackers.prev_query_len[slot] = run
        trackers.step_slots[row] = slot
        computed[idx_mapping[row]] = after
        live_cols[idx_mapping[row]] = live_col
    trackers.step_batch[0] = len(rows)
    # A stale cursor set at a boundary block, which the publish must clear.
    trackers.trackers[:, 4] = torch.tensor([3, 5, 1, 2])
    publish = PrefixCachePublish(
        idx_mapping=idx_mapping,
        num_computed_tokens=computed,
        live_cols=live_cols,
        block_tables=[torch.zeros(7, 9, dtype=torch.int32), group_a, group_b],
        block_size=16,
    )
    # Every batch row kept these; row 6 is a prefill row past the plan.
    num_sampled = torch.tensor([r[3] for r in rows] + [7], dtype=torch.int32)
    return trackers, publish, num_sampled


def test_the_commit_after_sampling_publishes_crossed_block_boundaries():
    trackers, publish, num_sampled = _publishing_step()

    trackers.commit_sampled(num_sampled, 7, publish)

    meta = trackers._publish_metadata()
    assert int(meta["num_active"][0]) == 3
    assert meta["active"][:3].tolist() == [0, 1, 2]
    published = [0, 1, 2]
    # Cursors after the commit: base, bank; and the history up to the
    # boundary: row 0 keeps 6 entries, 2 past 16; row 1 flushed and keeps 2,
    # 1 past 32; row 2 lands on 16, so all 6.
    assert meta["ring_start"][published].tolist() == [7, (10 + 9) % 12, 2]
    assert meta["ring_bank"][published].tolist() == [1, 1, 0]
    assert meta["prefix"][published].tolist() == [4, 1, 6]
    # Each layer takes its own group's blocks: live block -> boundary block.
    assert meta["src"][:, published].tolist() == [[5, 8, 11], [5, 8, 11], [25, 28, 31]]
    assert meta["dst"][:, published].tolist() == [[4, 7, 11], [4, 7, 11], [24, 27, 31]]
    # Published blocks read canonical: zero trackers. The in-place one is the
    # live block, which continues from there.
    for block in (4, 7, 11):
        assert trackers.trackers[:, block].tolist() == [0, 0, 0, 0]
    # The others only commit; nothing is published for them.
    assert trackers.trackers[:, 5].tolist() == [7, 6, 1, 0]
    assert trackers.trackers[:, 8].tolist() == [7, 2, 1, 0]
    assert trackers.trackers[:, 13].tolist() == [1, 3, 0, 0]
    assert trackers.trackers[:, 14].tolist() == [0, 5, 0, 0]
    assert trackers.trackers[:, 15].tolist() == [0, 4, 0, 0]


def test_only_the_commit_after_sampling_can_publish():
    trackers, publish, num_sampled = _publishing_step()
    trackers.commit_after_sampling = False

    with pytest.raises(RuntimeError, match="after sampling"):
        trackers.commit_sampled(num_sampled, 7, publish)


def _flashinfer_gdp_conv_replay_materialize(
    state_ptrs,
    state_slot_strides,
    k_hist_ptrs,
    k_hist_slot_strides,
    u_hist_ptrs,
    u_hist_slot_strides,
    g_hist_ptrs,
    g_hist_slot_strides,
    conv_state_ptrs,
    conv_state_slot_strides,
    src_slots,
    dst_slots,
    ring_start,
    replay_prefix_len,
    active_request_indices,
    num_active,
    *,
    num_heads,
    hist_slots,
    conv_rows,
    state_dtype=torch.float16,
    hist_layout="banked",
    hist_bank=None,
    null_block_id=-1,
    seed=None,
    stochastic_rounding="shared_value",
    max_ctas=None,
):
    """FlashInfer's `gdp_conv_replay_materialize` signature."""


def test_the_publish_launch_takes_flashinfers_materialize_keywords(monkeypatch):
    """The publish hands FlashInfer's materialize the step's selection and the
    pools' geometry, in the op's public signature."""
    trackers, publish, num_sampled = _publishing_step()
    trackers.commit_sampled(num_sampled, 7, publish)
    heads, slots, conv_rows = 2, 18, 4
    for layer in range(3):
        trackers.bind_pools(
            layer,
            [
                torch.zeros(40, conv_rows, 8, dtype=torch.bfloat16),
                torch.zeros(40, heads, 64, 128, dtype=torch.float16),
                torch.zeros(40, heads, slots, 3, 128, dtype=torch.float16),
                torch.zeros(40, heads, slots, 3, 64, dtype=torch.float16),
                torch.zeros(40, heads, slots, dtype=torch.float32),
            ],
        )
    calls = []
    signature = inspect.signature(_flashinfer_gdp_conv_replay_materialize)
    module = types.ModuleType("flashinfer.gdp_conv_replay_decode")
    module.gdp_conv_replay_materialize_tables = lambda *pools: [torch.zeros(3)] * 10
    module.gdp_conv_replay_materialize = lambda *args, **kwargs: calls.append(
        signature.bind(*args, **kwargs).arguments
    )
    if "flashinfer" not in sys.modules:
        monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.gdp_conv_replay_decode", module)

    trackers._materialize_launch()()

    (arguments,) = calls
    meta = trackers._publish_metadata()
    selection = {
        "src_slots": "src",
        "dst_slots": "dst",
        "ring_start": "ring_start",
        "replay_prefix_len": "prefix",
        "active_request_indices": "active",
        "num_active": "num_active",
        "hist_bank": "ring_bank",
    }
    for keyword, buffer in selection.items():
        assert arguments[keyword] is meta[buffer], keyword
    geometry = ("num_heads", "hist_slots", "conv_rows", "state_dtype", "hist_layout")
    assert [arguments[name] for name in geometry] == [
        heads,
        slots,
        conv_rows,
        torch.float16,
        "banked",
    ]
    assert arguments["null_block_id"] == 0
    assert arguments["seed"].data_ptr() == trackers.seed(0).data_ptr()


def test_a_rebind_that_keeps_the_pools_keeps_what_warmup_built():
    """An extensible cache rebinds its committed prefix after warmup: the
    states keep their addresses, so the page metadata and the captured
    materialize launch stay, and serving builds neither again (a rebuild
    there copies to the device and captures a graph mid-step)."""
    trackers = GdpReplayTrackers()
    trackers.register("layer0")
    pool = [torch.zeros(40, 3), torch.zeros(40, 2, 4)]
    trackers.bind_pools(0, pool)
    pages = trackers._page_metadata()
    trackers._materialize_graph = graph = object()

    trackers.bind_pools(0, [state[:32] for state in pool])
    assert trackers._page_metadata() is pages
    assert trackers._materialize_graph is graph

    trackers.bind_pools(0, [state.clone() for state in pool])
    assert trackers._page_metadata() is not pages
    assert trackers._materialize_graph is None


def _migrating_step(pools: bool = True):
    """Trackers before a step whose requests changed blocks, in three layers
    (two in group A, one in group B, after an attention group), with a small
    page per layer whose bytes name their block. Group B's blocks are group
    A's plus 20. Per batch row: group A's columns, and the request's column
    of the last step and of this one."""
    trackers = GdpReplayTrackers()
    trackers.commit_after_sampling = True
    for layer in range(3):
        trackers.register(f"layer{layer}")
    trackers.bind(torch.zeros(40, 12, 4))
    trackers.initialize_kv_cache(
        make_kv_cache_config(["attn"], ["layer0", "layer1"], ["layer2"])
    )
    trackers.trackers.copy_(torch.arange(4 * 40, dtype=torch.int32).view(4, 40))
    if pools:
        for layer in range(3):
            trackers.bind_pools(
                layer,
                [
                    torch.arange(40 * size, dtype=dtype).view(40, size) + 1000 * layer
                    for size, dtype in [(3, torch.int32), (4, torch.float32)] * 2
                    + [(5, torch.int64)]
                ],
            )
    rows = [
        ([4, 5, 0], 0, 1),  # moves forward
        ([6, 7, 0], 1, 0),  # moves back: a shorter step
        ([9, 0, 0], -1, 0),  # a new request
        ([10, 11, 0], 1, 1),  # stays
        ([12, 0, 0], 0, 1),  # its new block is not allocated
        ([0, 14, 0], 0, 1),  # had no block: starts afresh
        ([3, 2, 0], 0, 1),  # a padding row
        ([16, 17, 0], 0, 1),  # a prefix-cache hit
        ([16, 18, 0], 0, 1),  # another hit on the same block
    ]
    idx_mapping = torch.tensor([3, 0, 6, 1, 7, 2, -1, 4, 5], dtype=torch.int32)
    group_a = torch.tensor([columns for columns, _, _ in rows], dtype=torch.int32)
    group_b = torch.where(group_a > 0, group_a + 20, 0)
    src_cols = torch.full((8,), 5, dtype=torch.int32)
    dst_cols = torch.full((8,), 5, dtype=torch.int32)
    for row, (_, src, dst) in enumerate(rows):
        if idx_mapping[row] >= 0:
            src_cols[idx_mapping[row]] = src
            dst_cols[idx_mapping[row]] = dst
    tables = [torch.zeros(9, 2, dtype=torch.int32), group_a, group_b]
    return trackers, (idx_mapping, src_cols, dst_cols, tables, len(rows))


def test_a_request_that_changes_blocks_takes_its_state_along():
    trackers, step = _migrating_step()
    before = trackers.trackers.clone()
    pages = {layer: [s.clone() for s in pool] for layer, pool in trackers.pools.items()}

    trackers.migrate(*step)

    # The cursors move within group A's blocks; a request with no block
    # before starts from zero.
    expected = before.clone()
    for src, dst in [(4, 5), (7, 6), (16, 17), (16, 18)]:
        expected[:, dst] = before[:, src]
    expected[:, [9, 14]] = 0
    assert torch.equal(trackers.trackers, expected)
    # Every layer's page moves in its own group's blocks; nothing else does.
    for layer, pool in trackers.pools.items():
        offset = 20 if layer == 2 else 0
        for state, old in zip(pool, pages[layer]):
            want = old.clone()
            for src, dst in [(4, 5), (7, 6), (16, 17), (16, 18)]:
                want[dst + offset] = old[src + offset]
            assert torch.equal(state, want), (layer, state)


def test_only_the_commit_after_sampling_can_migrate():
    trackers, step = _migrating_step(pools=False)
    trackers.commit_after_sampling = False

    with pytest.raises(RuntimeError, match="after sampling"):
        trackers.migrate(*step)


def test_every_gdp_layer_needs_a_kv_cache_group():
    trackers = GdpReplayTrackers()
    for layer in ("layer0", "layer1"):
        trackers.register(layer)

    with pytest.raises(ValueError, match="layer1"):
        trackers.initialize_kv_cache(make_kv_cache_config(["attn"], ["layer0"]))


def test_binding_sizes_the_trackers_and_keeps_captured_addresses():
    trackers = GdpReplayTrackers()
    trackers.bind(torch.zeros(NUM_BLOCKS, 8, 4))
    base = trackers.base
    assert base.numel() == NUM_BLOCKS and trackers.base_modulus == 8

    # Every layer binds, and an extensible cache rebinds after capture.
    trackers.bind(torch.zeros(NUM_BLOCKS, 8, 4))
    trackers.bind(torch.zeros(NUM_BLOCKS - 2, 8, 4))
    assert trackers.base is base

    # Growing would drop the cursors live requests and captured graphs hold.
    with pytest.raises(RuntimeError, match="would drop them"):
        trackers.bind(torch.zeros(NUM_BLOCKS + 4, 8, 4))


def test_a_copy_on_write_after_a_rebind_copies_the_cursors():
    from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

    trackers = GdpReplayTrackers()
    trackers.bind(torch.zeros(NUM_BLOCKS, 8, 4))
    # An extensible cache rebinds fewer blocks than the trackers hold; the
    # scheduler's block copies need tensors of exactly that many blocks.
    num_blocks = NUM_BLOCKS - 2
    trackers.bind(torch.zeros(num_blocks, 8, 4))
    trackers.trackers[:, 3] = torch.tensor([5, 2, 1, 4], dtype=torch.int32)
    copy_kv_cache_blocks_inplace(
        list(trackers.block_copy_tensors()), num_blocks, [(3, 7)]
    )
    assert trackers.trackers[:, 7].tolist() == [5, 2, 1, 4]


def test_the_first_layer_to_see_a_steps_metadata_claims_it():
    step, other_group, next_step = (
        SimpleNamespace(),
        SimpleNamespace(),
        SimpleNamespace(),
    )
    assert GdpReplayTrackers.claim(step)
    assert not GdpReplayTrackers.claim(step)
    assert GdpReplayTrackers.claim(other_group)
    assert GdpReplayTrackers.claim(next_step)


# --- The mixer -----------------------------------------------------------


@pytest.fixture
def forward_context(dist_init, monkeypatch):
    monkeypatch.setattr(gdp_module, "missing_gdp_kernels", lambda: ())
    monkeypatch.setattr(gdp_module, "gdp_replay_kernel_missing", lambda: False)
    with torch.inference_mode(), set_forward_context(None, get_current_vllm_config()):
        yield


def _flashinfer_gdp_conv_replay(
    x,
    ab,
    conv_weight,
    conv_state,
    conv_state_indices,
    gate_params,
    state,
    k_hist,
    u_hist,
    g_hist,
    state_indices,
    ring_start,
    hist_len,
    valid_len,
    seed,
    *,
    scale,
    flush_min=9,
    stochastic_rounding="shared_value",
    out=None,
    zero_inactive_out=False,
    fused=None,
    silu="tanh",
    pdl=False,
    hist_layout="banked",
    hist_bank=None,
    null_block_id=-1,
    workspace=None,
    gated_norm=None,
    gated_norm_placement=None,
    launch_dependents=False,
    g_clamp=None,
):
    """FlashInfer's `gdp_conv_replay` signature, so a call the real op would
    reject fails here too."""


class _FakeOp:
    """Records each call and returns a recognizable output. Its
    `gated_rmsnorm` records its calls too and negates its input. Both take
    FlashInfer's signatures and defaults."""

    def __init__(self):
        self.calls = []
        self.norm_calls = []

    def gated_rmsnorm(self, x, z, weight, eps, out=None, enable_pdl=False):
        self.norm_calls.append((x, z, weight, eps, out, enable_pdl))
        assert out is not None
        return out.copy_(-x)

    def __call__(self, *args, **kwargs):
        inspect.signature(_flashinfer_gdp_conv_replay).bind(*args, **kwargs)
        self.calls.append((args, kwargs))
        x, out_rows = args[0], args[10]
        # The norm's gate is the leading columns of the rows x comes from.
        z, _, eps = kwargs["gated_norm"]
        assert z.shape == (x.size(0), HEADS * 64) and z.stride() == x.stride()
        assert x.data_ptr() - z.data_ptr() == HEADS * 64 * x.element_size()
        assert eps == 1e-5
        batch = out_rows.size(0)
        tokens = x.size(0) // batch
        values = torch.arange(batch * tokens * HEADS * 64, dtype=x.dtype)
        values = values.view(batch, tokens, HEADS, 64)
        # zero_inactive_out: padding requests (NULL_BLOCK_ID) get +0.
        values[out_rows == 0] = 0
        out = kwargs.get("out")
        if out is None:
            return values
        assert out.shape == values.shape and out.is_contiguous()
        return out.copy_(values)


def _install(op: _FakeOp, monkeypatch) -> _FakeOp:
    module = types.ModuleType("flashinfer.gdp_conv_replay_decode")
    module.gdp_conv_replay = op
    module.gated_rmsnorm = op.gated_rmsnorm
    if "flashinfer" not in sys.modules:
        monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.gdp_conv_replay_decode", module)
    return op


@pytest.fixture
def fake_op(monkeypatch):
    return _install(_FakeOp(), monkeypatch)


def _op_with_ring_bank(*args, ring_bank=None, g_clamp=None):
    """An op from before FlashInfer named the bank tracker `hist_bank`."""


@pytest.mark.parametrize(
    "op, missing",
    [(_flashinfer_gdp_conv_replay, False), (_op_with_ring_bank, True)],
)
def test_start_up_needs_flashinfers_gdp_conv_replay_api(monkeypatch, op, missing):
    """A FlashInfer build whose op predates the public keywords fails at
    start-up, not at the first decode."""
    module = types.ModuleType("flashinfer.gdp_conv_replay_decode")
    module.gdp_conv_replay = op
    module.gated_rmsnorm = _FakeOp().gated_rmsnorm
    if "flashinfer" not in sys.modules:
        monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.gdp_conv_replay_decode", module)
    gdp_module.gdp_replay_kernel_missing.cache_clear()
    try:
        assert gdp_module.gdp_replay_kernel_missing() is missing
    finally:
        gdp_module.gdp_replay_kernel_missing.cache_clear()


def _mixer(
    num_spec: int,
    prefix: str,
    trackers: GdpReplayTrackers | None = None,
    bind: bool = True,
    g_clamp: float | None = None,
) -> NemotronShortcutGDPMixer:
    """A GDP layer with its state pages. Layers sharing `trackers` bind after
    the last one is built (`bind=False`, then `_bind`), as the model binds its
    cache after building every layer."""
    config = make_config(
        hidden_size=32,
        layer_types=["linear_attention"],
        gdp_num_heads=HEADS,
        gdp_num_groups=HEADS,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        gdp_num_householder=3,
        gdp_conv_kernel=4,
        gdp_norm_eps=1e-5,
        gdp_g_clamp_value=g_clamp,
    )
    mixer = NemotronShortcutGDPMixer(
        config,
        cache_config=CacheConfig(use_replayssm=True),
        prefix=prefix,
        gdp_replay_trackers=trackers,
    )
    mixer.num_spec = num_spec
    mixer.replay_capture_sizes = []
    shapes = gdp_replay_state_shape(1, HEADS, HEADS, 128, 64, 4, 3, num_spec)
    dtypes = gdp_replay_state_dtype(torch.bfloat16, "auto")
    mixer.kv_cache = tuple(
        torch.zeros(NUM_BLOCKS, *shape, dtype=dtype)
        for shape, dtype in zip(shapes, dtypes)
    )
    assert mixer.gdp_replay_trackers is not None
    if bind:
        mixer.gdp_replay_trackers.bind(mixer.kv_cache[0])
    return mixer


def _bind_raw(mixer: NemotronShortcutGDPMixer, raw: torch.Tensor) -> None:
    dtypes = gdp_replay_state_dtype(torch.bfloat16, "auto")
    mixer.get_state_dtype = lambda: dtypes  # type: ignore[method-assign]
    mixer.bind_kv_cache(raw)


def _raw_pages(mixer: NemotronShortcutGDPMixer) -> torch.Tensor:
    page = sum(state[0].numel() * state.element_size() for state in mixer.kv_cache)
    return torch.zeros(NUM_BLOCKS, 1, 1, page, dtype=torch.int8)


def test_a_rebind_takes_the_new_views(forward_context):
    """An extensible KV cache binds the pools at capacity for CUDA graph
    capture, then rebinds the committed prefix. The replay op reads the pool's
    slot count at run time, so the layer takes the new views, and the trackers
    keep their addresses."""
    mixer = _mixer(3, "model.layers.0.rebind")
    raw = _raw_pages(mixer)
    _bind_raw(mixer, raw)
    assert mixer.kv_cache[0].shape[0] == NUM_BLOCKS
    assert mixer.gdp_replay_trackers is not None
    trackers = mixer.gdp_replay_trackers.trackers

    _bind_raw(mixer, raw[: NUM_BLOCKS - 2])
    assert mixer.kv_cache[0].shape[0] == NUM_BLOCKS - 2
    assert mixer.kv_cache[0].data_ptr() == raw.data_ptr()
    assert mixer.gdp_replay_trackers.trackers is trackers


def test_shared_replayssm_tracker_setup_skips_gdp_layers(forward_context):
    """--use-replayssm makes the model runner bind the shared ReplaySSM trackers
    (Mamba-2, Gated DeltaNet) on every layer that sets MambaBase.use_replayssm.
    GDP replay keeps its own cursors, so a GDP layer must not be picked up."""
    from vllm.v1.worker.replayssm_utils import initialize_replayssm_ring_trackers

    name = "model.layers.0.shared_trackers"
    mixer = _mixer(3, name)
    assert mixer.use_gdp_replayssm and not mixer.use_replayssm
    groups = [SimpleNamespace(layer_names=[name])]
    initialize_replayssm_ring_trackers(
        SimpleNamespace(kv_cache_groups=groups), {name: mixer}
    )
    assert not hasattr(mixer, "_replayssm_ring_start")


def test_without_replay_a_rebind_takes_the_new_views(forward_context):
    mixer = _mixer(3, "model.layers.0.plain_rebind")
    mixer.gdp_replay_trackers = None
    raw = _raw_pages(mixer)
    _bind_raw(mixer, raw)
    _bind_raw(mixer, raw[: NUM_BLOCKS - 2])
    assert mixer.kv_cache[0].shape[0] == NUM_BLOCKS - 2


def _bind(mixers: list[NemotronShortcutGDPMixer]) -> None:
    for mixer in mixers:
        assert mixer.gdp_replay_trackers is not None
        mixer.gdp_replay_trackers.bind(mixer.kv_cache[0])


def _replay_group(num_spec: int):
    """Two GDP layers sharing the model's trackers."""
    trackers = GdpReplayTrackers()
    first, second = (
        _mixer(num_spec, f"model.layers.{i}.gdp_replay_{num_spec}", trackers, False)
        for i in (0, 1)
    )
    _bind([first, second])
    return first, second


def test_the_forwards_first_layer_plans_every_group():
    trackers = _bound_trackers(NUM_BLOCKS, 8)
    groups = [SimpleNamespace(), SimpleNamespace()]
    loc = torch.tensor([0, 4, 5], dtype=torch.int32)
    steps = trackers.commit_step(
        groups,
        [
            torch.tensor([5, 7], dtype=torch.int32),
            torch.tensor([2, 9], dtype=torch.int32),
        ],
        loc,
        torch.ones(2, dtype=torch.int32),
        tokens=4,
        padded=3,
        num_rows=5,
    )
    for group, step in zip(groups, steps):
        assert GdpReplayTrackers.step_of(group) is step
    assert steps[0].slots.tolist() == [5, 7, 0] and steps[1].slots.tolist() == [2, 9, 0]
    # One cursor set per request, shared by the groups.
    assert steps[0].valid_len is steps[1].valid_len
    assert steps[0].base is steps[1].base and steps[0].hist_len is steps[1].hist_len
    assert steps[0].valid_len.tolist() == [4, 1, 0]
    # Request 1's single token lands at row 4 of the 2 x 4 rectangle.
    assert steps[0].dst is not None and steps[0].dst.tolist() == [0, 1, 2, 3, 4]
    assert GdpReplayTrackers.step_of(SimpleNamespace()) is None


def test_the_cursors_live_at_the_first_groups_blocks():
    trackers = _bound_trackers(NUM_BLOCKS, 8)
    first, second = (
        torch.tensor([5], dtype=torch.int32),
        torch.tensor([9], dtype=torch.int32),
    )
    for _ in range(3):
        trackers.commit_step(
            [SimpleNamespace(), SimpleNamespace()],
            [first, second],
            torch.tensor([0, 4], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
            tokens=4,
            padded=1,
            num_rows=4,
        )
    assert trackers.hist_len[5] == 4 and trackers.prev_query_len[5] == 4
    assert not trackers.trackers[:, 9].any()


@pytest.mark.parametrize("padded", [1, 2, 3, 5])
def test_every_planned_input_starts_16_byte_aligned(padded):
    """gdp_conv_replay rejects index, cursor and seed tensors that don't start
    on a 16-B boundary, at every padded batch size and in every group."""
    trackers = GdpReplayTrackers()
    for layer in range(3):
        trackers.register(f"layer{layer}")
    trackers.bind(torch.zeros(NUM_BLOCKS, 8, 4))
    steps = trackers.commit_step(
        [SimpleNamespace() for _ in range(3)],
        [torch.tensor([5 + g], dtype=torch.int32) for g in range(3)],
        torch.tensor([0, 4], dtype=torch.int32),
        torch.ones(1, dtype=torch.int32),
        tokens=4,
        padded=padded,
        num_rows=4,
    )
    for step in steps:
        planned = (step.slots, step.valid_len, step.base, step.hist_len, step.ring_bank)
        for tensor in planned:
            assert tensor.numel() == padded and tensor.data_ptr() % 16 == 0
    for layer in range(3):
        seed = trackers.seed(layer)
        assert seed.shape == (1,) and seed.data_ptr() % 16 == 0


class _Pool:
    """Block ids unique across the shared pool, handed to any group."""

    def __init__(self, num_blocks: int, rng: random.Random):
        self.free = list(range(1, num_blocks))  # block 0 is NULL_BLOCK_ID
        rng.shuffle(self.free)

    def take(self) -> int:
        return self.free.pop()

    def give(self, block: int) -> None:
        self.free.insert(0, block)


@pytest.mark.parametrize("after_sampling", [False, True], ids=["forward", "sampled"])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("num_groups,tokens", [(4, 4), (4, 8), (3, 2), (1, 4)])
def test_every_group_gets_its_requests_cursors_over_many_steps(
    seed, num_groups, tokens, after_sampling
):
    """Requests arrive (every group resets its new blocks, as the prefill
    does), finish and free blocks that later go to any group, sit out steps and
    change batch order; ragged windows and padding rows. Every group's plan
    carries its own blocks and the request's cursors by the op's rule, whether
    a step is committed at the next forward or right after sampling (the
    runner then passes every batch row, prefill rows after the planned ones)."""
    rng = random.Random(seed)
    modulus = 4 + 4 * ((tokens + 3) // 4)
    num_blocks = 1 + num_groups * 24
    trackers = _bound_trackers(num_blocks, modulus)
    trackers.commit_after_sampling = after_sampling
    pool = _Pool(num_blocks, rng)
    live: dict[int, dict] = {}
    next_request = 0
    for _ in range(120):
        for request in list(live):
            if rng.random() < 0.08:
                for block in live.pop(request)["blocks"]:
                    pool.give(block)
        while len(live) < 20 and rng.random() < 0.6:
            blocks = [pool.take() for _ in range(num_groups)]
            live[next_request] = {
                "blocks": blocks,
                "prev": 0,
                "kept": 1,
                "expected": (0, 0, 0),
            }
            trackers.reset(torch.tensor(blocks, dtype=torch.int32))
            next_request += 1
        requests = [r for r in live if rng.random() < 0.9]
        rng.shuffle(requests)
        if not requests:
            continue
        batch = len(requests)
        valid = [
            rng.randint(1, tokens) if rng.random() < 0.3 else tokens for _ in requests
        ]
        accepted = [live[r]["kept"] for r in requests]
        loc = torch.zeros(batch + 1, dtype=torch.int32)
        loc[1:] = torch.tensor(valid).cumsum(0)
        padded = batch + rng.choice([0, 0, 1, 3])
        steps = trackers.commit_step(
            [SimpleNamespace() for _ in range(num_groups)],
            [
                torch.tensor(
                    [live[r]["blocks"][g] for r in requests], dtype=torch.int32
                )
                for g in range(num_groups)
            ],
            loc,
            torch.tensor(accepted, dtype=torch.int32),
            tokens,
            padded,
            int(loc[-1]),
        )
        kept = [rng.randint(1, v) for v in valid]
        if after_sampling:
            prefill_rows = rng.choice([0, 2])
            trackers.commit_sampled(
                torch.tensor(kept + [7] * prefill_rows, dtype=torch.int32),
                batch + prefill_rows,
            )
        for row, request in enumerate(requests):
            state = live[request]
            state["expected"] = _reference_commit(
                *state["expected"], state["prev"], accepted[row], modulus
            )
            state["prev"] = valid[row]
            state["kept"] = kept[row]
            for g, step in enumerate(steps):
                assert int(step.slots[row]) == state["blocks"][g]
                assert (
                    int(step.base[row]),
                    int(step.hist_len[row]),
                    int(step.ring_bank[row]),
                ) == state["expected"]
                assert int(step.valid_len[row]) == valid[row]
        for step in steps:
            assert not step.slots[batch:].any() and not step.valid_len[batch:].any()
        expected_dst = [r * tokens + t for r in range(batch) for t in range(valid[r])]
        if sum(valid) == batch * tokens:
            assert steps[0].dst is None
        else:
            assert steps[0].dst is not None
            assert steps[0].dst.tolist() == expected_dst


def test_a_standalone_layer_keeps_its_own_trackers(forward_context):
    first, second = _replay_group(num_spec=3)
    alone = _mixer(3, "model.layers.5.gdp_replay_alone")
    assert first.gdp_replay_trackers is second.gdp_replay_trackers
    assert alone.gdp_replay_trackers is not first.gdp_replay_trackers


def _run(mixer, metadata, projected):
    mixer._gdn_metadata = lambda: metadata
    core_out = torch.zeros(projected.size(0), HEADS, 64, dtype=projected.dtype)
    mixer._forward_replay(projected, core_out)
    return core_out


def _projected(rows: int) -> torch.Tensor:
    width = HEADS * (64 + 704 + 4)
    return torch.randn(rows, width).to(torch.bfloat16)


def _spec_metadata(slots, query_lens, num_accepted, num_spec):
    loc = torch.zeros(len(query_lens) + 1, dtype=torch.int32)
    loc[1:] = torch.tensor(query_lens).cumsum(0)
    tokens = int(loc[-1])
    return SimpleNamespace(
        num_actual_tokens=tokens,
        spec_sequence_masks=torch.ones(len(slots), dtype=torch.bool),
        spec_sequence_masks_cpu=torch.ones(len(slots), dtype=torch.bool),
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=len(slots),
        num_spec_decode_tokens=tokens,
        spec_token_indx=torch.arange(tokens),
        non_spec_token_indx=torch.empty(0, dtype=torch.long),
        spec_state_indices_tensor=torch.tensor(slots, dtype=torch.int32)
        .unsqueeze(1)
        .repeat(1, num_spec + 1),
        spec_query_start_loc=loc,
        num_accepted_tokens=torch.tensor(num_accepted, dtype=torch.int32),
    )


def test_gate_params_are_the_loaded_parameters(forward_context):
    mixer = _mixer(3, "gate_params")
    mixer.A_log.weight_loader(mixer.A_log, torch.tensor([0.5, 1.5]))
    mixer.dt_bias.weight_loader(mixer.dt_bias, torch.tensor([-1.0, 2.0]))
    assert mixer.gate_params.tolist() == [[0.5, 1.5], [-1.0, 2.0]]


def test_spec_rows_take_whole_in_proj_rows(forward_context, fake_op):
    first, second = _replay_group(num_spec=3)
    trackers = first.gdp_replay_trackers
    # Block 5 committed 3 tokens last step; block 7 is due to flush.
    trackers.base[5], trackers.hist_len[5], trackers.prev_query_len[5] = 1, 3, 4
    trackers.base[7], trackers.hist_len[7], trackers.prev_query_len[7] = 2, 9, 4
    metadata = _spec_metadata([5, 7], [4, 4], [2, 3], num_spec=3)
    projected = _projected(8)

    core_out = _run(first, metadata, projected)
    _run(second, metadata, projected)

    assert len(fake_op.calls) == 2
    for args, kwargs in fake_op.calls:
        x, ab, slots, base, hist_len, valid_len = (
            args[0],
            args[1],
            args[4],
            args[11],
            args[12],
            args[13],
        )
        # x and ab are the conv and gate columns of the same in_proj rows.
        assert x.data_ptr() == projected.data_ptr() + HEADS * 64 * 2
        assert ab.data_ptr() == projected.data_ptr() + HEADS * 768 * 2
        assert x.shape == (8, 704 * HEADS) and ab.shape == (8, 4 * HEADS)
        assert x.stride() == ab.stride() == projected.stride()
        assert slots.tolist() == [5, 7] and args[10] is slots
        # Block 5: 3 + 2 accepted; block 7 flushed: base 2 + 9 mod 8 rows, bank 1.
        assert base.tolist() == [1, 3]
        assert hist_len.tolist() == [5, 3]
        assert kwargs["hist_bank"].tolist() == [0, 1]
        assert valid_len.tolist() == [4, 4]
        assert kwargs["null_block_id"] == 0 and kwargs["zero_inactive_out"]
        mixer = first if args[5] is first.gate_params else second
        assert args[5] is mixer.gate_params
        # The op applies the layer's gated norm; this config has no clamp.
        assert kwargs["gated_norm"][1] is mixer.norm.weight
        assert kwargs["g_clamp"] is None
        # The op starts under in_proj's tail, and out_proj may start its
        # prologue while the op finishes.
        assert kwargs["pdl"] and kwargs["launch_dependents"]
    # The second layer read the committed trackers without committing again.
    assert trackers.hist_len[[5, 7]].tolist() == [5, 3]
    assert torch.equal(core_out.flatten(), torch.arange(8 * HEADS * 64).to(core_out))


def test_ragged_windows_are_padded_for_the_op(forward_context, fake_op):
    first, _ = _replay_group(num_spec=3)
    metadata = _spec_metadata([5, 7], [4, 1], [1, 1], num_spec=3)
    projected = _projected(5)

    core_out = _run(first, metadata, projected)

    x, valid_len = fake_op.calls[0][0][0], fake_op.calls[0][0][13]
    assert x.size(0) == 8 and valid_len.tolist() == [4, 1]
    rows = HEADS * 64
    full = torch.arange(8 * rows).view(8, HEADS, 64).to(core_out)
    # Request 1's single token sits at padded row 4.
    assert torch.equal(core_out, full[[0, 1, 2, 3, 4]])


@pytest.mark.parametrize("accepted,hist_len", [(None, 3), (2, 4)])
def test_decode_and_prefill_rows_without_spec(
    forward_context, fake_op, monkeypatch, accepted, hist_len
):
    """A plain decode row commits what its previous step accepted: one token
    without drafts (no counts in the metadata), else the given count."""
    first, _ = _replay_group(num_spec=0)
    trackers = first.gdp_replay_trackers
    trackers.hist_len[7], trackers.prev_query_len[7] = 4, 1
    prefill_calls = []

    def fake_prefill(*args, g_clamp=None):
        prefill_calls.append(args)
        out = args[10]
        assert out is not None and out.shape == (3, HEADS, 64)
        return out.fill_(7.0)

    monkeypatch.setattr(first, "_prefill", fake_prefill)
    metadata = SimpleNamespace(
        num_actual_tokens=4,
        spec_sequence_masks=None,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=1,
        non_spec_state_indices_tensor=torch.tensor([5, 7], dtype=torch.int32),
        prefill_query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        prefill_state_indices=torch.tensor([7], dtype=torch.int32),
        prefill_has_initial_state=torch.tensor([False]),
        num_accepted_tokens=(
            None if accepted is None else torch.tensor([accepted, 1], dtype=torch.int32)
        ),
    )
    trackers.hist_len[5], trackers.prev_query_len[5] = 2, 1
    projected = _projected(4)

    core_out = _run(first, metadata, projected)

    (args, kwargs) = fake_op.calls[0]
    assert args[0].size(0) == 1 and args[4].tolist() == [5]
    assert args[12].tolist() == [hist_len] and args[13].tolist() == [1]
    (prefill_args,) = prefill_calls
    assert prefill_args[7].tolist() == [7] and prefill_args[9] is None
    # Prefilled block 7 starts over; decoded block 5 kept its history.
    assert trackers.hist_len[[5, 7]].tolist() == [hist_len, 0]
    assert trackers.prev_query_len[7] == 0
    # The prefill rows' norm (negating in the fake) ran in place on their gate,
    # on the PDL chain.
    ((x, z, weight, _, out, enable_pdl),) = fake_op.norm_calls
    assert enable_pdl
    assert x.data_ptr() == out.data_ptr() == core_out[1].data_ptr()
    assert z.data_ptr() == projected[1].data_ptr() and z.shape == (3, HEADS * 64)
    assert weight is first.norm.weight
    assert torch.all(core_out[1:] == -7.0)


def test_eager_batches_pad_to_a_captured_size(forward_context, fake_op):
    first, _ = _replay_group(num_spec=3)
    # Captured sizes are token counts: 16 tokens hold 4 requests of 4 tokens.
    first.replay_capture_sizes = [4, 16, 32]
    metadata = _spec_metadata([5, 7], [4, 4], [1, 1], num_spec=3)
    projected = _projected(8)

    core_out = _run(first, metadata, projected)

    args, _ = fake_op.calls[0]
    assert args[0].size(0) == 16
    assert torch.equal(args[0][:8], projected[:, HEADS * 64 : HEADS * 768])
    assert not args[0][8:].any()
    assert args[4].tolist() == [5, 7, 0, 0] and args[13].tolist() == [4, 4, 0, 0]
    assert torch.equal(core_out.flatten(), torch.arange(8 * HEADS * 64).to(core_out))


def _conv_rows_of(rows: torch.Tensor) -> int:
    """Where a view of in_proj rows starts its conv channels."""
    return rows.data_ptr() + HEADS * 64 * 2


def test_profile_runs_zero_the_output(forward_context, fake_op):
    first, _ = _replay_group(num_spec=3)
    first._gdn_metadata = lambda: None
    core_out = torch.full((4, HEADS, 64), float("nan"), dtype=torch.bfloat16)
    first._forward_replay(_projected(4), core_out)
    assert not fake_op.calls and not core_out.any()


def test_full_windows_write_the_layer_output_in_place(forward_context, fake_op):
    """The op writes the layer's output buffer itself; graph padding rows past
    the step's tokens are zeroed."""
    first, _ = _replay_group(num_spec=3)
    metadata = _spec_metadata([5, 7], [4, 4], [1, 1], num_spec=3)
    projected = _projected(10)
    core_out = torch.full((10, HEADS, 64), float("nan"), dtype=torch.bfloat16)
    first._gdn_metadata = lambda: metadata
    first._forward_replay(projected, core_out)

    args, kwargs = fake_op.calls[0]
    assert kwargs["out"].data_ptr() == core_out.data_ptr()
    assert args[0].data_ptr() == _conv_rows_of(projected) and args[0].size(0) == 8
    assert torch.equal(
        core_out[:8].flatten(), torch.arange(8 * HEADS * 64).to(core_out)
    )
    assert not core_out[8:].any()


def _mixed_metadata(spec_first: bool):
    """Two spec requests (blocks 5 and 7, 4 tokens each) and a 3-token prefill
    (block 9): either after the spec requests, or between them."""
    masks = [True, True, False] if spec_first else [True, False, True]
    lens = [4, 4, 3] if spec_first else [4, 3, 4]
    spec_tokens = [
        t
        for r, (spec, n) in enumerate(zip(masks, lens))
        for t in range(sum(lens[:r]), sum(lens[:r]) + n)
        if spec
    ]
    prefill_tokens = [t for t in range(11) if t not in spec_tokens]
    return SimpleNamespace(
        num_actual_tokens=11,
        spec_sequence_masks=torch.tensor(masks),
        spec_sequence_masks_cpu=torch.tensor(masks),
        num_prefills=1,
        num_decodes=0,
        num_prefill_tokens=3,
        num_decode_tokens=0,
        num_spec_decodes=2,
        num_spec_decode_tokens=8,
        spec_token_indx=torch.tensor(spec_tokens),
        non_spec_token_indx=torch.tensor(prefill_tokens),
        spec_state_indices_tensor=torch.tensor([[5] * 4, [7] * 4], dtype=torch.int32),
        spec_query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        num_accepted_tokens=torch.ones(2, dtype=torch.int32),
        non_spec_query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        non_spec_state_indices_tensor=torch.tensor([9], dtype=torch.int32),
        has_initial_state=torch.tensor([False]),
    )


def _fake_prefill(mixer, monkeypatch):
    calls = []

    def fake_prefill(*args, g_clamp=None):
        calls.append((*args, g_clamp))
        out = args[10]
        return (out if out is not None else args[0].new_empty(3, HEADS, 64)).fill_(7)

    monkeypatch.setattr(mixer, "_prefill", fake_prefill)
    return calls


@pytest.mark.parametrize("spec_first", [True, False])
def test_mixed_steps_place_spec_and_prefill_rows(
    forward_context, fake_op, monkeypatch, spec_first
):
    """With the spec requests first (the batch reorder's usual order), both
    parts read their in_proj rows and write their outputs in place; otherwise
    their rows are gathered and scattered."""
    first, _ = _replay_group(num_spec=3)
    prefill_calls = _fake_prefill(first, monkeypatch)
    metadata = _mixed_metadata(spec_first)
    projected = _projected(12)
    core_out = _run(first, metadata, projected)

    (args, kwargs), (prefill_args,) = fake_op.calls[0], prefill_calls
    in_place = (
        args[0].data_ptr() == _conv_rows_of(projected),
        kwargs["out"] is not None,
        prefill_args[0].data_ptr() == _conv_rows_of(projected[8]),
        prefill_args[10] is not None,
    )
    assert in_place == (spec_first,) * 4
    ((_, z, _, _, _, _),) = fake_op.norm_calls
    assert torch.equal(z, projected[metadata.non_spec_token_indx, : HEADS * 64])
    assert (z.data_ptr() == projected[8].data_ptr()) == spec_first
    spec = torch.arange(8 * HEADS * 64).view(8, HEADS, 64).to(core_out)
    assert torch.equal(core_out[metadata.spec_token_indx], spec)
    assert torch.all(core_out[metadata.non_spec_token_indx] == -7)
    assert not core_out[11:].any()
    # The prefilled block starts over.
    assert first.gdp_replay_trackers.hist_len[9] == 0


def test_the_decay_clamp_goes_to_the_op_and_the_prefill(
    forward_context, fake_op, monkeypatch
):
    """With the model's decay clamp, the op and the prefill clamp g
    themselves: the in_proj rows they read are left as they are."""
    mixer = _mixer(3, "model.layers.0.g_clamp", g_clamp=20.0)
    prefill_calls = _fake_prefill(mixer, monkeypatch)
    projected = _projected(12)
    before = projected.clone()
    _run(mixer, _mixed_metadata(True), projected)

    (_, kwargs), (prefill_args,) = fake_op.calls[0], prefill_calls
    assert kwargs["g_clamp"] == 20.0 and prefill_args[-1] == 20.0
    assert torch.equal(projected, before)


def test_padding_requests_take_the_rows_that_follow(
    forward_context, fake_op, monkeypatch
):
    """An eager step pads to a captured batch size with the rows after the
    spec rows when the buffers have them, instead of copying."""
    first, _ = _replay_group(num_spec=3)
    first.replay_capture_sizes = [16]
    _fake_prefill(first, monkeypatch)
    projected = _projected(20)
    core_out = _run(first, _mixed_metadata(True), projected)

    args, kwargs = fake_op.calls[0]
    assert args[0].data_ptr() == _conv_rows_of(projected) and args[0].size(0) == 16
    assert kwargs["out"].data_ptr() == core_out.data_ptr()
    assert args[4].tolist() == [5, 7, 0, 0]
    spec = torch.arange(8 * HEADS * 64).view(8, HEADS, 64).to(core_out)
    assert torch.equal(core_out[:8], spec)
    assert torch.all(core_out[8:11] == -7) and not core_out[11:].any()


def test_eager_steps_pad_only_to_decode_graph_batches(forward_context):
    """The op compiles in warmup's FULL decode graphs only. A captured token
    count that is a prefill graph (24 = 6 requests of 4 tokens here) is not a
    batch size the op compiled, so an eager step of 5 requests pads to 8."""
    mixer = _mixer(3, "model.layers.0.pad_batches")
    mixer.replay_capture_sizes = [4, 8, 16, 24, 32]
    mixer.replay_decode_requests = [1, 2, 4, 8]
    assert mixer._replay_batches(4) == [1, 2, 4, 8]
    # Without decode request counts, every whole-request token count.
    other = _mixer(3, "model.layers.1.pad_batches")
    other.replay_capture_sizes = [4, 8, 16, 24, 32]
    other.replay_decode_requests = None
    assert other._replay_batches(4) == [1, 2, 4, 6, 8]


class _SeedRecordingOp(_FakeOp):
    """Also records, at call time, each layer's op inputs and seed."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def __call__(self, *args, **kwargs):
        seed = args[14]
        assert seed.dtype == torch.int64 and tuple(seed.shape) == (1,)
        assert seed.data_ptr() % 16 == 0
        self.inputs.append(
            (args[4].tolist(), args[11].tolist(), args[12].tolist(), int(seed.item()))
        )
        return super().__call__(*args, **kwargs)


def test_one_plan_per_step_serves_every_group_and_layer(forward_context, monkeypatch):
    """GDP layers in KV-cache groups as vLLM lays them out (layer i in group
    i % G): the step is planned once for every group, by the model ahead of
    the first in_proj or else by the forward's first GDP layer,
    each layer gets its group's blocks and the request's cursors, and every
    layer rounds with its own seed, fresh each step."""
    op = _install(_SeedRecordingOp(), monkeypatch)
    num_groups, num_layers, num_spec = 4, 10, 3
    tokens = num_spec + 1
    trackers = GdpReplayTrackers()
    mixers = [
        _mixer(num_spec, f"model.layers.{i}.gdp_replay_stack", trackers, False)
        for i in range(num_layers)
    ]
    _bind(mixers)
    plans = []
    real_commit_step = trackers.commit_step

    def counted(*args, **kwargs):
        plans.append(1)
        return real_commit_step(*args, **kwargs)

    monkeypatch.setattr(trackers, "commit_step", counted)
    previous_seeds: set[int] = set()
    for step in range(6):
        metadatas = [
            _spec_metadata(
                [1 + 2 * g, 2 + 2 * g],
                [tokens, tokens],
                [1, min(step + 1, 2)],
                num_spec,
            )
            for g in range(num_groups)
        ]
        context = {m.prefix: metadatas[i % num_groups] for i, m in enumerate(mixers)}
        with set_forward_context(context, get_current_vllm_config()):
            for i, m in enumerate(mixers):
                m._gdn_metadata = lambda md=metadatas[i % num_groups]: md
            if step % 2 == 0:
                # The model plans ahead of the first in_proj; on odd steps the
                # first layer plans when it gets there, with the same result.
                mixers[0].plan_replay_step()
                assert len(plans) == step + 1 and not op.inputs
            for m in mixers:
                projected = _projected(2 * tokens)
                out = torch.zeros(2 * tokens, HEADS, 64, dtype=projected.dtype)
                m._forward_replay(projected, out)
        assert len(plans) == step + 1
        slots = [inputs[0] for inputs in op.inputs]
        cursors = {(tuple(inputs[1]), tuple(inputs[2])) for inputs in op.inputs}
        seeds = [inputs[3] for inputs in op.inputs]
        for i in range(num_layers):
            g = i % num_groups
            assert slots[i] == [1 + 2 * g, 2 + 2 * g]
        assert len(cursors) == 1  # the request's cursors, the same in every group
        assert len(set(seeds)) == num_layers
        assert not set(seeds) & previous_seeds
        previous_seeds = set(seeds)
        op.inputs.clear()
        op.calls.clear()
