# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM107 MegaMoE fused MXFP8 shared expert and decode-bucket dispatch (CPU).

A decode server whose only bucket is GenPhase above RUBIN_WIDE_EP_DECODE_TOKENS
tokens per rank (EP16 SP decode shards of 192 / 240 / 300) gets the 128-token fused
shared bucket from ``enable_fused_shared``; servers that already have a bucket
at or below it, MXFP4 GenPhase servers and P/D prefill workers are unchanged.
Narrow-EP NVFP4 GenPhase decode buckets run the decode scheduler knobs."""

import dataclasses
from types import SimpleNamespace

import pytest

from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107 import config as C
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107 import experts as X

pytestmark = pytest.mark.cpu_test

HIDDEN, INTER = 7168, 6144  # shared expert (hidden, 2 x 3072)


def _layer(tokens: int, world: int, kind: str = "nvfp4", prefill: bool = False):
    X.select_rubin_bucket.cache_clear()
    problem = C.RubinMoeProblem(quant_kind=kind)
    buckets, _ = X.select_rubin_buckets(problem, world, tokens, prefill_worker=prefill)
    return SimpleNamespace(
        prefill_worker=prefill,
        buckets=buckets,
        bucket=buckets[-1],
        problem=problem,
        ep_size=world,
        fused_decode_eligible=False,
    )


def _enable(layer) -> bool:
    return X.Sm107MegaMoEExperts.enable_fused_shared(layer, HIDDEN, INTER)


@pytest.mark.parametrize("tokens", [300, 1024])
def test_ep16_genphase_server_adds_fused_bucket(tokens):
    layer = _layer(tokens, 16)
    (main,) = layer.buckets
    assert main.variant == "genphase" and main.max_tokens == tokens
    assert _enable(layer)
    small, big = layer.buckets
    assert small.max_tokens == X.RUBIN_WIDE_EP_DECODE_TOKENS
    assert small.variant == "genphase"
    assert small.shared == (HIDDEN, INTER)
    assert small.knobs == X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS
    assert small.max_sm_count is None
    # the server's own bucket above RUBIN_FUSED_SHARED_MAX_TOKENS is untouched
    # (rows above 128 keep the side stream)
    assert big == main and big.shared is None
    assert layer.bucket == big
    # idempotent (a rebuilt runtime calls it again)
    assert _enable(layer)
    assert [b.max_tokens for b in layer.buckets] == [128, tokens]


def test_ep16_192_bucket_fuses_shared_two_blocks():
    """The EP16 SP decode shard of 192 tokens (B65-96 at q8) runs
    the fused shared expert too, on the fused knobs without shared_fc2_no_park (the
    shared expert spans two 128-token blocks; no-park probes one fc1_done slot)."""
    assert X.RUBIN_FUSED_SHARED_MAX_TOKENS == 192
    assert X.RUBIN_FUSED_SHARED_GENPHASE_MAX_TOKENS == 256
    layer = _layer(192, 16)
    (main,) = layer.buckets
    assert _enable(layer)
    small, big = layer.buckets
    assert (small.max_tokens, big.max_tokens) == (128, 192)
    assert small.shared == big.shared == (HIDDEN, INTER)
    assert small.knobs == X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS
    assert big.knobs == X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS_2BLK
    impl = dict(big.knobs.decode_impl)
    assert "shared_fc2_no_park" not in impl and impl.get("claim_exhausted_skip") is True
    # only decode_impl differs from the 128-token fused knobs
    same = dataclasses.replace(big.knobs, decode_impl=small.knobs.decode_impl)
    assert same == small.knobs
    assert big.variant == "genphase" and big.max_sm_count is None
    assert big.die_sm_mask32 == main.die_sm_mask32
    assert _enable(layer)  # idempotent
    assert layer.buckets == (small, big)
    for b in layer.buckets:  # the kernel's admission rules (raises)
        C.RubinMoeConfig.make(layer.problem, b, rank=0, world_size=16)


@pytest.mark.parametrize("cap", [192, 240, 242, 256])
def test_ep16_select_bucket_capacities(cap):
    """Up to RUBIN_FUSED_SHARED_GENPHASE_MAX_TOKENS (256) the EP16 GenPhase decode
    bucket runs the fused shared expert on two 128-token blocks (240 = the mns 120 /
    MNBT 960 shard)."""
    layer = _layer(cap, 16)
    _enable(layer)
    sel = lambda n: next(b for b in layer.buckets if b.max_tokens >= n)  # noqa: E731
    assert sel(1).shared is not None
    assert sel(128).shared is not None and sel(128).max_tokens == 128
    assert sel(129).shared is not None and sel(129).max_tokens == cap
    assert sel(cap).shared is not None and sel(cap).max_tokens == cap
    assert sel(cap).knobs == X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS_2BLK


def test_mnbt720_cap180_buckets_unchanged():
    """MNBT 720 (180 tokens per rank at EP16) keeps [128 fused on the no-park knobs,
    180 fused two-block on the 2BLK knobs]: the 256 GenPhase rule is inert there."""
    layer = _layer(180, 16)
    (main,) = layer.buckets
    assert _enable(layer)
    got = [
        (b.variant, b.max_tokens, b.knobs, b.shared, b.max_sm_count, b.die_sm_mask32)
        for b in layer.buckets
    ]
    assert got == [
        ("genphase", 128, X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS, (HIDDEN, INTER), None,
         main.die_sm_mask32),
        ("genphase", 180, X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS_2BLK, (HIDDEN, INTER),
         None, main.die_sm_mask32),
    ]


def test_ep16_300_bucket_keeps_side_stream():
    """Above RUBIN_FUSED_SHARED_GENPHASE_MAX_TOKENS (256 = two 128-token shared
    blocks) the side stream stays."""
    layer = _layer(300, 16)
    _enable(layer)
    sel = lambda n: next(b for b in layer.buckets if b.max_tokens >= n)  # noqa: E731
    assert sel(128).shared is not None
    assert sel(129).shared is None and sel(129).max_tokens == 300


def test_small_genphase_server_unchanged():
    layer = _layer(128, 16)
    assert _enable(layer)
    (only,) = layer.buckets
    assert only.max_tokens == 128 and only.shared == (HIDDEN, INTER)


def test_ep32_wide_ep_unchanged():
    layer = _layer(2048, 32)
    before = [b.max_tokens for b in layer.buckets]
    assert _enable(layer)
    assert [b.max_tokens for b in layer.buckets] == before == [128, 2048]
    assert layer.buckets[0].shared is not None and layer.buckets[1].shared is None


def test_inference_decode_bucket_server_unchanged():
    """C512-style decode (inference 256 decode bucket) on the stock path: no
    GenPhase bucket in its buckets (GenPhase without the fused shared was slower
    than the 256 inference bucket at the EP16 decode shape)."""
    layer = _layer(2048, 16)
    assert [(b.variant, b.max_tokens) for b in layer.buckets] == [
        ("inference", 256), ("inference", 2048)]


def test_ep16_inference_server_fuses_shared_bucket():
    """The same server on the specialized decode (enable_fused_shared) adds the
    EP32 128-token GenPhase bucket with the shared expert fused in (measured
    faster: RUBIN_FUSED_DECODE_EP_SIZES); larger steps keep their buckets."""
    layer = _layer(2048, 16)
    layer.fused_decode_eligible = X.RUBIN_FUSED_DECODE_NOTE in _notes(2048, 16)
    before = layer.buckets
    assert _enable(layer)
    small, *rest = layer.buckets
    assert (small.variant, small.max_tokens) == (
        "genphase",
        X.RUBIN_WIDE_EP_DECODE_TOKENS,
    )
    assert small.knobs == X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS
    assert small.shared == (HIDDEN, INTER) and small.max_sm_count is None
    assert tuple(rest) == before
    assert _enable(layer)  # idempotent
    assert [b.max_tokens for b in layer.buckets] == [128, 256, 2048]


@pytest.mark.parametrize("prefill,kind", [(True, "nvfp4"), (False, "mxfp4_mxfp8")])
def test_prefill_and_mxfp4_unchanged(prefill, kind):
    layer = _layer(192, 16, kind=kind, prefill=prefill)
    before = layer.buckets
    assert not _enable(layer)
    assert layer.buckets == before


def test_inserted_bucket_keeps_placement():
    """The added bucket inherits the server bucket's die placement."""
    layer = _layer(242, 16)
    (main,) = layer.buckets
    placed = dataclasses.replace(main, die_sm_mask32=(0x0F0F0F0F,) * 8)
    layer.buckets, layer.bucket = (placed,), placed
    _enable(layer)
    assert layer.buckets[0].die_sm_mask32 == placed.die_sm_mask32


@pytest.mark.parametrize("world,tokens,eligible", [
    (16, 2048, True), (16, 4096, True), (16, 192, False), (32, 2048, False),
    (64, 2048, False), (8, 2048, False)])
def test_fused_decode_eligibility(world, tokens, eligible):
    assert (X.RUBIN_FUSED_DECODE_NOTE in _notes(tokens, world)) == eligible


def test_fused_decode_and_decode_knobs_have_no_switch(monkeypatch):
    """The former opt-outs (VLLM_K31_EP_FUSED_DECODE, VLLM_K31_EP_DIE_DECODE) are
    gone: the shape dispatch is the same whatever the environment holds."""
    monkeypatch.setenv("VLLM_K31_EP_FUSED_DECODE", "0")
    monkeypatch.setenv("VLLM_K31_EP_DIE_DECODE", "0")
    assert X.RUBIN_FUSED_DECODE_NOTE in _notes(2048, 16)
    layer = _layer(192, 16)
    assert layer.buckets[0].knobs == X.RUBIN_GENPHASE_DECODE_KNOBS


def test_ineligible_inference_server_unchanged():
    layer = _layer(2048, 64)
    layer.fused_decode_eligible = False
    before = layer.buckets
    assert not _enable(layer)
    assert layer.buckets == before


def _notes(tokens, world):
    X.select_rubin_bucket.cache_clear()
    problem = C.RubinMoeProblem(quant_kind="nvfp4")
    return X.select_rubin_buckets(problem, world, tokens, prefill_worker=False)[1]


# -- narrow-EP GenPhase decode buckets on the decode scheduler -----------------------


@pytest.mark.parametrize("world", [4, 8, 16])
@pytest.mark.parametrize("tokens", [96, 192, 242, 256])
def test_narrow_ep_genphase_decode_buckets_take_the_decode_knobs(world, tokens):
    """EP4-EP16 decode servers (NVFP4 GenPhase buckets of <= 4096 routes) take the
    decode scheduler knobs; the fused-shared bucket inserted below them passes the
    kernel admission rules."""
    layer = _layer(tokens, world)
    (main,) = layer.buckets
    assert main.variant == "genphase"
    assert main.knobs == X.RUBIN_GENPHASE_DECODE_KNOBS
    _enable(layer)
    for b in layer.buckets:
        C.RubinMoeConfig.make(layer.problem, b, rank=0, world_size=world)


def test_narrow_ep_decode_knobs_keep_the_record_tile():
    """Same MMA tile and FC2 bulk path as the EP16 GenPhase record it replaces
    (same per-tile accumulation): only claim order / cluster pairing change."""
    X.select_rubin_bucket.cache_clear()
    problem = C.RubinMoeProblem(quant_kind="nvfp4")
    record, _ = X.select_rubin_bucket(problem, 16, 192)
    new = X.RUBIN_GENPHASE_DECODE_KNOBS
    assert tuple(record.knobs.mma_tiler_mnk) == tuple(new.mma_tiler_mnk)
    assert record.knobs.fc2_use_bulk == new.fc2_use_bulk
    assert record.knobs.reduce_topk_in_kernel is False
    assert new.reduce_topk_in_kernel is False


@pytest.mark.parametrize("tokens,prefill,kind", [
    (1024, False, "nvfp4"),        # > 4096 routes: no decode paths, record kept
    (192, True, "nvfp4"),          # P/D prefill worker
    (192, False, "mxfp4_mxfp8"),   # MX GenPhase (tile K 128)
])
def test_narrow_ep_decode_knobs_scope(tokens, prefill, kind):
    X.select_rubin_bucket.cache_clear()
    problem = C.RubinMoeProblem(quant_kind=kind)
    record, _ = X.select_rubin_bucket(problem, 16, tokens)
    buckets, _ = X.select_rubin_buckets(problem, 16, tokens, prefill_worker=prefill)
    assert buckets[-1].knobs == record.knobs


def test_odd_local_expert_count_keeps_the_record():
    """EP12 on 900 expert slots (75 per rank): the die-aware expert_half split needs
    an even local count, so the record (die-oblivious, capped) is kept."""
    X.select_rubin_bucket.cache_clear()
    problem = C.RubinMoeProblem(quant_kind="nvfp4", num_experts=900)
    record, _ = X.select_rubin_bucket(problem, 12, 192)
    buckets, _ = X.select_rubin_buckets(problem, 12, 192, prefill_worker=False)
    assert buckets[-1].knobs == record.knobs
    assert tuple(buckets[-1].knobs.schedule_policy)[0] == "phase_interleave"


@pytest.mark.parametrize(
    "tokens,rows", [(240, 240), (180, 180), (300, 128), (1024, 128)]
)
def test_fused_shared_rows_cover_the_fused_buckets(tokens, rows):
    """The SP shared input buffer holds the largest fused bucket even when the SP
    shard is smaller (mns 112 / MNBT 960: shard 224 rows, bucket 240)."""
    layer = _layer(tokens, 16)
    _enable(layer)
    assert X.fused_shared_rows(layer.buckets) == rows
    for b in layer.buckets:
        if b.shared is not None:
            cfg = C.RubinMoeConfig.make(layer.problem, b, rank=0, world_size=16)
            assert X.fused_shared_rows(layer.buckets) >= cfg.padded_tokens_per_rank


def test_fused_shared_rows_without_fused_buckets():
    assert X.fused_shared_rows(()) == 0


# -- EP32 main bucket from the inference record (129-256 tokens per rank) -----------


@pytest.mark.parametrize("cap", [180, 200, 240, 256])
def test_ep32_main_bucket_fuses_two_blocks(cap):
    """EP32 decode (mns 90 / 100 / 120 -> 180 / 200 / 240 tokens per rank) gets [128
    fused, cap fused two-block]; above 192 the main bucket comes from the EP32
    inference record and used to keep the side-stream shared expert."""
    layer = _layer(cap, 32)
    small0, main = layer.buckets
    assert (small0.max_tokens, main.max_tokens) == (128, cap)
    assert main.variant == "inference"
    assert _enable(layer)
    got = [
        (b.variant, b.max_tokens, b.knobs, b.shared, b.max_sm_count)
        for b in layer.buckets
    ]
    assert got == [
        ("genphase", 128, X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS, (HIDDEN, INTER), None),
        ("genphase", cap, X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS_2BLK, (HIDDEN, INTER),
         None),
    ]
    assert layer.buckets[1].die_sm_mask32 == main.die_sm_mask32
    assert _enable(layer)  # idempotent
    for b in layer.buckets:  # the kernel's admission rules (raises)
        C.RubinMoeConfig.make(layer.problem, b, rank=0, world_size=32)
    assert X.fused_shared_rows(layer.buckets) == -(-cap // 4) * 4


@pytest.mark.parametrize("cap", [300, 512])
def test_ep32_main_bucket_above_256_keeps_side_stream(cap):
    layer = _layer(cap, 32)
    main = layer.buckets[1]
    assert _enable(layer)
    assert layer.buckets[1] == main and main.shared is None


@pytest.mark.parametrize("cap", [200, 240])
def test_ep32_selection_on_ep16_world_fuses(cap):
    """An EP16 world that selects buckets as at EP32 (knob_world_size=32, the bench
    emulation) carries the note, and the layer (ep_size 16) fuses the main bucket."""
    X.select_rubin_bucket.cache_clear()
    problem = C.RubinMoeProblem(quant_kind="nvfp4")
    buckets, notes = X.select_rubin_buckets(
        problem, 16, cap, prefill_worker=False, knob_world_size=32
    )
    assert X.RUBIN_EP32_WIDE_MAIN_NOTE in notes
    layer = SimpleNamespace(
        prefill_worker=False,
        buckets=buckets,
        bucket=buckets[-1],
        problem=problem,
        ep_size=16,
        fused_decode_eligible=X.RUBIN_FUSED_DECODE_NOTE in notes,
        ep32_wide_main=X.RUBIN_EP32_WIDE_MAIN_NOTE in notes,
    )
    assert _enable(layer)
    assert [(b.variant, b.max_tokens, b.shared is not None) for b in layer.buckets] == [
        ("genphase", 128, True), ("genphase", cap, True)]


@pytest.mark.parametrize("world,tokens,prefill,noted", [
    (16, 2048, False, False), (16, 240, False, False), (32, 200, False, True),
    (32, 200, True, False)])
def test_ep32_wide_main_note_scope(world, tokens, prefill, noted):
    X.select_rubin_bucket.cache_clear()
    problem = C.RubinMoeProblem(quant_kind="nvfp4")
    _, notes = X.select_rubin_buckets(problem, world, tokens, prefill_worker=prefill)
    assert (X.RUBIN_EP32_WIDE_MAIN_NOTE in notes) == noted
