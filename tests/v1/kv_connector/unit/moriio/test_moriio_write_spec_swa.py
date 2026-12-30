# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-CPU tests for MoRIIO WRITE with speculative decoding on a
sliding-window model without Mamba (DeepSeek-V4.1 shape: compressed-KV
full attention, sliding-window MLA, and the compressor's circular buffer).

The WRITE engine pairs the prefill's save list with the decode's notify list
front-aligned per transfer group, so both lists, each cut by
`_clamp_to_prompt_blocks`, must describe the same token positions, hold no
null block, and cover what the decoder reads next.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch

from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    MLAAttentionSpec,
)

from ..utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
)

moriio_connector = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector"
)
moriio_layout = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_layout"
)
moriio_common = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common"
)

FA_BLOCK = 128  # --block-size of the compressed-KV groups
SWA_BLOCK = 32  # DeepseekV4SWACache block_size
SWA_WINDOW = 128
RING_BLOCK = 8  # compressor ring: max(8, pow2 >= num_speculative_tokens + 2)
NULL = 0  # BlockPool.null_block.block_id
FA, SWA, RING = range(3)


@pytest.fixture
def restore_moriio_role():
    role = moriio_common.get_role()
    yield
    moriio_common.set_role(role)


def _v41_kv_cache_config(extra_retained_tokens: int = 0, fa_dcp_sharded=False):
    compressed = MLAAttentionSpec(
        block_size=FA_BLOCK,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        dcp_sharded=fa_dcp_sharded,
    )
    swa = MLAAttentionSpec(
        block_size=SWA_BLOCK,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        dcp_sharded=False,
    )
    ring = AttentionSpec(
        block_size=RING_BLOCK,
        num_kv_heads=1,
        head_size=64,
        head_size_v=0,
        dtype=torch.float32,
        dcp_sharded=False,
    )
    groups = [
        KVCacheGroup.from_layers(
            {"attn": FullAttentionManager.layer_config(compressed)}
        ),
        KVCacheGroup.from_layers(
            {
                "swa": SlidingWindowManager.layer_config(
                    swa,
                    sliding_window=SWA_WINDOW,
                    extra_retained_tokens=extra_retained_tokens,
                    bounded_replay=True,
                )
            }
        ),
        KVCacheGroup.from_layers({"ring": CircularBufferManager.layer_config(ring)}),
    ]
    config = SimpleNamespace(kv_cache_groups=groups)
    config.transfer_groups = tuple(groups)
    config.select_transfer_block_ids = lambda blocks: tuple(blocks)
    return config


def _vllm_config(
    *,
    kv_role: str,
    lookahead: int,
    prefill_context_kv_only: bool,
    dcp_size: int = 1,
    read_mode: bool = False,
    disable_hma: bool = False,
):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "read_mode": read_mode,
                "host_ip": "127.0.0.1",
                "handshake_port": 6001,
                "notify_port": 6002,
            },
            kv_role=kv_role,
        ),
        speculative_config=SimpleNamespace(
            method="dspark",
            use_dspark=lambda: True,
            prefill_context_kv_only=prefill_context_kv_only,
        ),
        cache_config=SimpleNamespace(block_size=FA_BLOCK),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=disable_hma),
        num_lookahead_tokens=lookahead,
        num_speculative_tokens=5,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=dcp_size,
            data_parallel_rank=0,
            data_parallel_size_local=1,
            data_parallel_size=1,
        ),
    )


def _scheduler(
    kv_role: str,
    lookahead: int = 0,
    prefill_context_kv_only=True,
    extra_retained_tokens: int = 0,
    dcp_size: int = 1,
    fa_dcp_sharded=False,
):
    return moriio_connector.MoRIIOConnectorScheduler(
        _vllm_config(
            kv_role=kv_role,
            lookahead=lookahead,
            prefill_context_kv_only=prefill_context_kv_only,
            dcp_size=dcp_size,
        ),
        "engine",
        _v41_kv_cache_config(extra_retained_tokens, fa_dcp_sharded),
    )


def _block_id(side: int, group: int, pos: int) -> int:
    """A distinct non-null id that encodes (side, group, block position)."""
    return 1 + side * 1_000_000 + group * 100_000 + pos


def _pos(block_id: int) -> int:
    return (block_id - 1) % 100_000


def _swa_skipped_blocks(num_computed_tokens: int, extra_retained_tokens: int) -> int:
    # SlidingWindowManager: get_num_skipped_tokens(c) = c - sliding_window_reach
    # with reach = (window - 1) + extra_retained_tokens, and
    # remove_skipped_blocks / the first allocation pad that many whole
    # leading blocks with the null block.
    reach = SWA_WINDOW - 1 + extra_retained_tokens
    return max(0, num_computed_tokens - reach) // SWA_BLOCK


def _prefill_tables(
    n: int, lookahead: int, computed_before_last_chunk: int, extra: int = 0
):
    """The prefill's per-group list at the final chunk, as build_connector_meta
    accumulates it (`old + new`): positions freed by an earlier chunk keep
    their stale ids, which another request may already reuse."""
    side = 0
    fa = [_block_id(side, FA, i) for i in range(cdiv(n + lookahead, FA_BLOCK))]
    swa = [_block_id(side, SWA, i) for i in range(cdiv(n + lookahead, SWA_BLOCK))]
    freed = set(swa[: _swa_skipped_blocks(computed_before_last_chunk, extra)])
    ring = [_block_id(side, RING, 0)]
    return [fa, swa, ring], freed


def _decode_tables(n: int, extra: int = 0, fa_block_span: int = FA_BLOCK):
    """The decode's lists after allocating an asynchronous load of `n` prompt
    tokens (no lookahead slots: scheduler `limit_lookahead_tokens`)."""
    side = 1
    fa = [_block_id(side, FA, i) for i in range(cdiv(n, fa_block_span))]
    num_null = _swa_skipped_blocks(n, extra)
    swa = [NULL] * num_null + [
        _block_id(side, SWA, i) for i in range(num_null, cdiv(n, SWA_BLOCK))
    ]
    ring = [_block_id(side, RING, 0)]
    return [fa, swa, ring]


@pytest.mark.usefixtures("restore_moriio_role")
def test_write_spec_admits_sliding_window_mla_without_mamba():
    # Before the fix both roles raised NotImplementedError at init.
    consumer = _scheduler("kv_consumer", lookahead=6)
    producer = _scheduler("kv_producer", lookahead=0)
    assert consumer.blocks_per_sw[SWA] != 0
    assert producer._group_window_reach == [0, SWA_WINDOW - 1, 0]
    assert producer._group_block_sizes == [FA_BLOCK, SWA_BLOCK, RING_BLOCK]
    assert consumer._write_load_backoff == producer._write_load_backoff == 1


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize("n", [2, 33, 129, 159, 160, 161, 257, 4097])
def test_write_spec_swa_with_mamba_pairs_by_position(n):
    # The Mamba hybrid path selects sliding-window groups at the computed
    # prefix: the prefill computes N - 1 tokens of its truncated request and
    # the decode loads N - 1, so both lists cover the same positions.
    def scheduler(kv_role):
        config = _v41_kv_cache_config()
        mamba = moriio_connector.MambaSpec(
            block_size=16, shapes=((1, 1), (1, 1)), dtypes=(torch.float32,) * 2
        )
        groups = [
            config.kv_cache_groups[FA],
            config.kv_cache_groups[SWA],
            KVCacheGroup.from_layers(
                {"mamba": MambaManager.layer_config(mamba, num_speculative_blocks=2)}
            ),
        ]
        config.kv_cache_groups = groups
        config.transfer_groups = tuple(groups)
        return moriio_connector.MoRIIOConnectorScheduler(
            _vllm_config(kv_role=kv_role, lookahead=6, prefill_context_kv_only=True),
            "engine",
            config,
        )

    producer, consumer = scheduler("kv_producer"), scheduler("kv_consumer")
    # The third group is Mamba here: one state block per side.
    p_tables, _ = _prefill_tables(n - 1, 6, 0)
    d_tables = _decode_tables(n - 1)
    save = producer._clamp_to_prompt_blocks(
        SimpleNamespace(num_prompt_tokens=n - 1), p_tables
    )
    notify = consumer._clamp_to_prompt_blocks(
        SimpleNamespace(num_prompt_tokens=n), d_tables
    )
    assert NULL not in save[SWA] and NULL not in notify[SWA]
    assert [_pos(b) for b in save[SWA]] == [_pos(b) for b in notify[SWA]]


@pytest.mark.usefixtures("restore_moriio_role")
def test_write_swa_decode_loads_all_but_the_last_token():
    consumer = _scheduler("kv_consumer", lookahead=6)
    req = SimpleNamespace(
        num_prompt_tokens=159, kv_transfer_params={"do_remote_prefill": True}
    )
    assert consumer.get_num_new_matched_tokens(req, 0) == (158, True)
    req.num_prompt_tokens = 1
    assert consumer.get_num_new_matched_tokens(req, 0) == (0, False)


# Lengths around the FA (128) / SWA (32) block and window (128) boundaries.
_LENGTHS = [
    1, 2, 31, 32, 33, 63, 64, 65, 126, 127, 128, 129, 130, 158, 159, 160,
    161, 255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097, 21000,
]  # fmt: skip


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize("n", _LENGTHS)
@pytest.mark.parametrize("lookahead", [0, 6, 40])
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("extra", [0, 3])
def test_write_spec_swa_prefill_and_decode_lists_pair_by_position(
    n, lookahead, chunked, extra
):
    # `extra` is the sliding-window cache manager's extra_retained_tokens
    # (num_reprefillable_tokens: 0 for DSpark, > 0 for multi-token drafters).
    producer = _scheduler(
        "kv_producer", lookahead=lookahead, extra_retained_tokens=extra
    )
    consumer = _scheduler("kv_consumer", lookahead=6, extra_retained_tokens=extra)
    req = SimpleNamespace(
        num_prompt_tokens=n, kv_transfer_params={"do_remote_prefill": True}
    )
    num_loaded, _ = consumer.get_num_new_matched_tokens(req, 0)
    if num_loaded == 0:
        # Nothing to load: the decode releases the prefill's blocks instead
        # of sending a notify (update_state_after_alloc).
        assert n == 1
        return
    computed_before = max(0, n - 64) if chunked else 0
    p_tables, freed = _prefill_tables(n, lookahead, computed_before, extra)

    save = producer._clamp_to_prompt_blocks(req, p_tables)
    notify = consumer._clamp_to_prompt_blocks(req, _decode_tables(num_loaded, extra))

    assert len(save) == len(notify) == 3
    for group, (local, remote) in enumerate(zip(save, notify)):
        # moriio_engine._prepare_transfer_plan pairs local[skip:] with
        # remote[skip:] (skip == 0 under HMA) and validates the lengths.
        assert len(local) == len(remote), group
        moriio_layout.validate_transfer_block_ids(local, remote, 1 << 31, 1 << 31)
        assert NULL not in local and NULL not in remote, group
        assert not freed.intersection(local), group
        assert [_pos(b) for b in local] == [_pos(b) for b in remote], group

    # Full attention: every loaded prompt block, no lookahead block.
    assert [_pos(b) for b in save[FA]] == list(range(cdiv(num_loaded, FA_BLOCK)))
    # Sliding window: contiguous, up to the last loaded block, from the
    # decoder's first retained block (so its extra retained blocks are filled
    # too), and from the block holding the first token the decoder's first
    # computed token attends to: the decode computes token N - 1 itself, which
    # attends to positions from N - window.
    swa_pos = [_pos(b) for b in save[SWA]]
    assert swa_pos == list(range(swa_pos[0], swa_pos[-1] + 1))
    assert swa_pos[-1] == cdiv(num_loaded, SWA_BLOCK) - 1
    assert swa_pos[0] == _swa_skipped_blocks(num_loaded, extra)
    first_attended = max(0, n - SWA_WINDOW)
    assert swa_pos[0] <= first_attended // SWA_BLOCK
    # The ring's single block.
    assert save[RING] == [_block_id(0, RING, 0)]


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize("n", [129, 255, 256, 257, 4097])
def test_write_dcp_decode_clamps_sharded_groups_by_their_token_span(n):
    # A decode with DCP 2 holds a DCP-sharded group's prompt in blocks of
    # dcp_size * block_size tokens; the prefill (DCP 1) writes them in runs
    # (moriio_engine.dcp_write_runs). Sliding-window groups cannot be
    # DCP-sharded (SlidingWindowManager.max_allocated_blocks_per_request), so
    # their span is the same on both peers.
    producer = _scheduler("kv_producer", lookahead=6)
    consumer = _scheduler("kv_consumer", dcp_size=2, fa_dcp_sharded=True)
    assert consumer._group_block_sizes == [2 * FA_BLOCK, SWA_BLOCK, RING_BLOCK]
    req = SimpleNamespace(
        num_prompt_tokens=n, kv_transfer_params={"do_remote_prefill": True}
    )
    num_loaded, _ = consumer.get_num_new_matched_tokens(req, 0)
    d_tables = _decode_tables(num_loaded, fa_block_span=2 * FA_BLOCK)
    # One trailing block past the prompt span is dropped.
    d_tables[FA] = d_tables[FA] + [_block_id(1, FA, len(d_tables[FA]))]
    p_tables, _ = _prefill_tables(n, 6, 0)
    save = producer._clamp_to_prompt_blocks(req, p_tables)
    notify = consumer._clamp_to_prompt_blocks(req, d_tables)
    assert len(notify[FA]) == cdiv(num_loaded, 2 * FA_BLOCK)
    assert len(save[FA]) == cdiv(num_loaded, FA_BLOCK)
    assert cdiv(len(save[FA]), 2) == len(notify[FA])
    assert [_pos(b) for b in save[SWA]] == [_pos(b) for b in notify[SWA]]


@pytest.mark.parametrize(
    ("local", "remote"),
    [([0, 127, 0], [0, 127, 0]), ([0, 127, 0], None), (None, [0, 129, 0])],
)
def test_peer_window_reaches_accepted(local, remote):
    moriio_common.validate_peer_window_reaches(local, remote)


@pytest.mark.usefixtures("restore_moriio_role")
def test_peer_window_reaches_differing_extra_retained_tokens_rejected():
    # A producer without extra retained tokens and a decoder with two would
    # start the sliding-window span one block apart (window 128, block 32,
    # 192 tokens: block 2 against block 1); the handshake refuses the pair.
    producer = _scheduler("kv_producer", extra_retained_tokens=0)
    consumer = _scheduler("kv_consumer", lookahead=6, extra_retained_tokens=2)
    assert producer._prompt_block_span(SWA, 192) != consumer._prompt_block_span(
        SWA, 192
    )
    with pytest.raises(ValueError, match="sliding-window reach"):
        moriio_common.validate_peer_window_reaches(
            producer._group_window_reach, consumer._group_window_reach
        )


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_consumer"])
@pytest.mark.parametrize("case", ["read", "no_hma", "full_attention_only"])
def test_write_load_backoff_off(kv_role, case):
    # Without the switch, the backoff is off only where it does not apply:
    # READ mode, the hybrid KV cache manager disabled, or no sliding window.
    config = _v41_kv_cache_config()
    if case == "full_attention_only":
        config.kv_cache_groups = config.kv_cache_groups[:1]
        config.transfer_groups = tuple(config.kv_cache_groups)
    elif case == "read":
        # READ mode does not support the ring (circular buffer) group.
        config.kv_cache_groups = config.kv_cache_groups[:2]
        config.transfer_groups = tuple(config.kv_cache_groups)
    scheduler = moriio_connector.MoRIIOConnectorScheduler(
        _vllm_config(
            kv_role=kv_role,
            lookahead=0,
            prefill_context_kv_only=True,
            read_mode=case == "read",
            disable_hma=case == "no_hma",
        ),
        "engine",
        config,
    )
    assert scheduler._write_load_backoff == 0


@pytest.mark.usefixtures("restore_moriio_role")
@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("n", [46, 47, 48, 63])
def test_write_prefill_holds_every_block_it_sends(n, mode):
    """The decode computes the last prompt token, whose window starts one
    position before that of the next token. With 16-token blocks and a window
    of 32, the finished prefill released that block at n = 47 and 63, although
    the write can still be waiting for the decode's allocation."""
    vllm_config = create_vllm_config(
        kv_connector="MoRIIOConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={"read_mode": False, "host_ip": "127.0.0.1"},
        disable_hybrid_kv_cache_manager=False,
    )
    vllm_config.cache_config.prefix_caching_mode = mode
    scheduler = create_scheduler(
        vllm_config,
        num_blocks=100,
        kv_cache_config=make_kv_cache_config(16, swa_enabled=True, sw_size=32),
    )
    try:
        request = create_request(num_tokens=n, do_remote_decode=True)
        request.kv_transfer_params.update(
            transfer_id="t",
            remote_engine_id="",
            remote_block_ids=[],
            remote_host="127.0.0.1",
            remote_handshake_port=6001,
            remote_notify_port=6002,
        )
        scheduler.add_request(request)
        output = scheduler.schedule()
        connector_metadata = output.kv_connector_metadata
        assert isinstance(connector_metadata, moriio_common.MoRIIOConnectorMetadata)
        (meta,) = connector_metadata.reqs_to_save.values()
        scheduler.update_from_output(output, create_model_runner_output([request]))
        assert request.is_finished()
        held = scheduler.kv_cache_manager.get_block_ids(request.request_id)
        for sent_ids, held_ids in zip(meta.local_block_ids, held, strict=True):
            assert set(sent_ids) <= set(held_ids)
    finally:
        scheduler.shutdown()
