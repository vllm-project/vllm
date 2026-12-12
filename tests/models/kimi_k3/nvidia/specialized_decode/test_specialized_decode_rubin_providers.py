# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 specialized decode: the Rubin tuned-batch provider wiring, host side (no
GPU).

- `runtime.providers.projection_policies`: GB300-class devices keep the split-K
  tactics they ran before; devices with more SMs than GB300's 152 take the Rubin
  tables by row bin (WIDE_B8, WIDE_B16_32, WIDE_B64), WIDE_BN / PROJECTION_GENERIC
  above 64 rows and cuBLAS(Lt) past them (`rubin_tactics`, INPROJ_LT).
- `KDA_FOLD_PAD`: Rubin TP16 q8 B3-B7 (the served K31PL_FOLD_ROWS=24-56:1), nowhere
  else; `SpecializedDecode.fill_fold_pad` copies each KDA cache group's slots /
  accepted counts into the padded operands once.
- `Attention.run` dispatch on the KDA rows: head, padded fold, fold, pair.
- `runtime.decode.ring_batches` (RING_HEAD / RING_DENSE): Rubin only.
- `runtime.prefetch`: the WIDE tables on devices with more SMs than GB300's, and
  `skip_before` (BEFORE_HEAD / BEFORE_TMEM_MLA).
- `tuning`: K31PL_FOLD_ROWS folded, nothing deferred.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("cutlass")

from vllm.models.kimi_k3.nvidia.specialized_decode import tuning  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import (  # noqa: E402
    decode,
    prefetch,
    providers,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.providers import (  # noqa: E402, E501
    Attention,
    RubinProjection,
    fold_pad_rows,
    inproj_note,
    projection_policies,
    rubin_tactics,
)

pytestmark = pytest.mark.cpu_test

RUBIN_SMS, GB300_SMS = 212, 152
PITCHES = (3216, 2880, 3040, 6288, 3808)
# The decode rows of a q8 deployment's tuned steps (B1-B8) and the single-token rows.
TUNED = (*range(1, 9), 16, 24, 32, 40, 48, 56, 64)


def gb300_policies(tp, rows, batches):
    """The tactics GB300-class devices ran before the Rubin wiring."""
    policies = {}
    for batch in batches:
        n = next((b for b in (8, 16, 32) if batch <= b), 64)
        if rows == 6288 and (tp == 8 or n > 8):
            tactic = (64, 64, 1, 6) if n == 64 else (128, n, 2, 5 if n == 32 else 6)
        else:
            stages = {8: 8, 16: 10, 32: 8, 64: 6 if rows == 3216 else 5}[n]
            tactic = (64, n, 4 if n == 8 else 2, stages)
        policies[batch] = tactic
    return policies


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("pitch", PITCHES)
def test_gb300_policies_unchanged(tp, pitch):
    batches = tuple(range(1, 129))
    assert projection_policies(tp, pitch, batches) == gb300_policies(
        tp, pitch, batches
    )
    assert projection_policies(tp, pitch, batches, sms=GB300_SMS, q=8) == (
        gb300_policies(tp, pitch, batches)
    )


# Rubin TP16 in-projection tactics by row bin (WIDE_B8, WIDE_B16_32, WIDE_B64).
DSA = {
    8: (128, 8, 4, 11, 15, None, 4),
    16: (128, 16, 4, 8, 15, None, 4),
    32: (64, 32, 2, 8),
    64: (128, 64, 6, 14, 14),
}
MLA = {
    8: (128, 8, 7, 12, 15, None, 4),
    16: (128, 16, 7, 10, 15, None, 4),
    32: (128, 32, 7, 6, 15, None, 4),
    64: (128, 64, 7, 16, 14),
}


def row_bin(rows):
    return next(b for b in DSA if rows <= b)


def test_rubin_tp16_tactics_by_bin():
    dsa = projection_policies(16, 3040, TUNED, sms=RUBIN_SMS, q=8)
    assert dsa == {m: DSA[row_bin(m)] for m in TUNED}
    mla = projection_policies(16, 2880, TUNED, sms=RUBIN_SMS, q=8)
    polled = {8: (1,)}  # canonical NaNs where MlaQuery polls x (MLA only)
    assert mla == {m: MLA[row_bin(m)] + polled.get(m, ()) for m in TUNED}
    kda = projection_policies(16, 3216, TUNED, sms=RUBIN_SMS, q=8)
    wide_kda = (128, 64, 6, 14, 14)
    assert kda == {m: (64, 8, 2, 12) if m <= 8 else wide_kda for m in TUNED}


def test_rubin_tp16_wide_rows():
    """Above 64 rows: WIDE_BN (KDA / MLA 65-96), PROJECTION_GENERIC split-K up to 128
    rows (DSA from 65), none past GENERIC_ROWS (cuBLAS)."""
    rows = (72, 80, 88, 96, 104, 128, 136, 256)
    kda = projection_policies(16, 3216, rows, sms=RUBIN_SMS, q=8)
    assert kda[72] == kda[80] == (128, 80, 6, 8, 13)
    assert kda[88] == kda[96] == (128, 96, 6, 8, 13)
    assert kda[104] == kda[128] == (64, 64, 2, 6)
    assert 136 not in kda and 256 not in kda
    mla = projection_policies(16, 2880, rows, sms=RUBIN_SMS, q=8)
    assert mla[72] == (128, 80, 7, 8, 13) and mla[96] == (128, 96, 7, 8, 13)
    dsa = projection_policies(16, 3040, (72, 96, 128, 136), sms=RUBIN_SMS, q=8)
    assert dsa == dict.fromkeys((72, 96, 128), (64, 64, 2, 6))
    # TP8 (DFn on Rubin): no generic split-K above the bins (cuBLAS)
    tp8 = projection_policies(8, 6288, (72, 128), sms=RUBIN_SMS, q=8)
    assert tp8 == {}


def test_rubin_tactics_kinds():
    rows = (64, 128, 260, 300, 340, 388, 600, 800)
    policies = projection_policies(16, 3216, rows, sms=RUBIN_SMS, q=4)
    tactics = rubin_tactics(3216, 16, rows, policies)
    assert tactics[64] == ("split_k", policies[64])
    assert tactics[128] == ("split_k", (64, 64, 2, 6))
    for b in (260, 300, 388):  # INPROJ_LT
        assert tactics[b] == ("lt", None)
    for b in (340, 600, 800):
        assert tactics[b] == ("cublas", None)
    # DSA rows and TP8: no cuBLASLt rows
    assert rubin_tactics(3040, 16, (300,), {}) == {300: ("cublas", None)}
    assert rubin_tactics(3216, 8, (300,), {}) == {300: ("cublas", None)}


def test_inproj_notes():
    projection = object.__new__(RubinProjection)
    projection.weight = torch.empty(3040, 0)
    projection.configs, projection.pin = {1: None}, None
    engine = lambda b: "split_k" if b < 129 else "cublas"  # noqa: E731
    projection.fallback = SimpleNamespace(engine=engine)
    attention = SimpleNamespace(projection=projection, mx_in=False)
    assert inproj_note(attention, 1) == "inproj skinny"
    assert inproj_note(attention, 72) == "inproj split_k"
    note = inproj_note(attention, 256)
    assert note.startswith("inproj stock cuBLAS (3040-row projection unmeasured")
    plain = SimpleNamespace(projection=SimpleNamespace(engine=lambda b: "warp"))
    assert inproj_note(plain, 8) == "inproj warp"


def test_fold_pad_rows():
    """KDA_FOLD_PAD: Rubin TP16 q8 B3-B7 only (formerly K31PL_FOLD_ROWS=24-56:1)."""
    assert providers.KDA_FOLD_PAD == {(10, 7): {16: "24-56:1"}}
    rubin = fold_pad_rows((10, 7), 16, TUNED, 8)
    assert rubin == frozenset({24, 32, 40, 48, 56})
    assert fold_pad_rows((10, 0), 16, TUNED, 8) == frozenset()
    assert fold_pad_rows((10, 3), 16, TUNED, 8) == frozenset()
    assert fold_pad_rows((10, 7), 8, TUNED, 8) == frozenset()
    # q4: rows of whole requests below 8 x q only
    assert fold_pad_rows((10, 7), 16, (24, 28, 32), 4) == frozenset({24, 28})


def test_fold_rows_folded_in_tuning():
    folds = {f.env: f for f in tuning.FOLDS}
    fold = folds["K31PL_FOLD_ROWS"]
    assert fold.served == "24-56:1"
    assert fold.table == "runtime/providers.py:KDA_FOLD_PAD[(10, 7)][16]"
    assert tuning.DEFERRED == {}


def _kda_metadata(rows, q, base):
    slots = torch.arange(base, base + rows * q, dtype=torch.int32).view(rows, q)
    accepted = torch.arange(1, rows + 1, dtype=torch.int32)
    return SimpleNamespace(
        spec_state_indices_tensor=slots, num_accepted_tokens=accepted
    )


def test_fill_fold_pad_groups():
    """One copy per KDA cache group's metadata; every layer of a group points at its
    group's padded operands; rows past the step's requests stay padding."""
    q, b = 8, 24
    runtime = object.__new__(decode.SpecializedDecode)
    runtime.buffers = {
        f"kda.fold_pad.slots.{b}": torch.zeros((8, 8, q), dtype=torch.int32),
        f"kda.fold_pad.accepted.{b}": torch.ones((8, 8), dtype=torch.int32),
    }
    group0, group1 = _kda_metadata(3, q, 100), _kda_metadata(3, q, 500)
    layers = [SimpleNamespace(layer_idx=i) for i in range(4)]
    runtime.layers = tuple(layers)
    runtime.attention = {
        0: SimpleNamespace(fold_pad=frozenset({b}), fold_pad_operands="stale"),
        1: SimpleNamespace(fold_pad=frozenset(), fold_pad_operands=None),  # MLA / DSA
        2: SimpleNamespace(fold_pad=frozenset({b}), fold_pad_operands="stale"),
        3: SimpleNamespace(fold_pad=frozenset({b}), fold_pad_operands="stale"),
    }
    step = SimpleNamespace(metadata=[group0, None, group0, group1])
    runtime.fill_fold_pad(step, b, q)
    slots = runtime.buffers[f"kda.fold_pad.slots.{b}"]
    accepted = runtime.buffers[f"kda.fold_pad.accepted.{b}"]
    a0, a2, a3 = (runtime.attention[i].fold_pad_operands for i in (0, 2, 3))
    assert a0[0].data_ptr() == a2[0].data_ptr() == slots[0].data_ptr()
    assert a3[0].data_ptr() == slots[1].data_ptr()
    assert torch.equal(slots[0, :3], group0.spec_state_indices_tensor)
    assert torch.equal(slots[1, :3], group1.spec_state_indices_tensor)
    assert not slots[:, 3:].any() and not slots[2:].any()  # padding: slot 0
    assert torch.equal(accepted[0, :3], group0.num_accepted_tokens)
    assert (accepted[:, 3:] == 1).all()  # padding: accepted 1
    # a step that is not a fold-pad row leaves the operands untouched
    runtime.fill_fold_pad(step, 32, q)
    assert runtime.attention[0].fold_pad_operands is a0


def _kda_provider(**fields):
    provider = object.__new__(Attention)
    provider.kind, provider.head = "kda", None
    provider.fold64, provider.fold_pad, provider.fold_pad_operands = None, (), None
    provider.layer = SimpleNamespace(layer_idx=3)
    provider.prefetch, provider.output = MagicMock(), MagicMock()
    provider.projection = MagicMock()
    provider.run_fold, provider.run_core = MagicMock(), MagicMock()
    provider.storage = {b: (f"projected{b}", f"local{b}") for b in (16, 24, 64)}
    for name, value in fields.items():
        setattr(provider, name, value)
    return provider


@pytest.mark.parametrize("b", [16, 24, 64])
def test_kda_run_dispatch(b):
    """Attention.run on the KDA rows: the padded fold at KDA_FOLD_PAD rows (with its
    operands), the fold at 8 x q, the in-projection -> core pair elsewhere."""
    q = 8
    provider = _kda_provider(
        fold64=object(), fold_pad=frozenset({24}), fold_pad_operands=("s", "a")
    )
    x = torch.empty((b, 4))
    out = provider.run(x, "out", "prefix", "blocks", "caches", "md", "slots", q)
    assert out == "out"
    if b == 24:
        provider.run_fold.assert_called_once_with(x, "caches", "md", q, padded=True)
    elif b == 64:
        provider.run_fold.assert_called_once_with(x, "caches", "md", q, padded=False)
    else:
        provider.run_fold.assert_not_called()
        provider.projection.run.assert_called_once_with(x, f"projected{b}")
        provider.run_core.assert_called_once()
    provider.output.run.assert_called_once_with(f"local{b}", "prefix", "blocks", "out")


def test_kda_run_pad_without_operands_runs_the_pair():
    provider = _kda_provider(fold_pad=frozenset({24}), fold_pad_operands=None)
    x = torch.empty((24, 4))
    provider.run(x, "out", "prefix", "blocks", "caches", "md", "slots", 8)
    provider.run_fold.assert_not_called()
    provider.run_core.assert_called_once()


def test_head_runs_keys_on_the_head_batches():
    """The step policies keyed on a KdaHead next layer (MoE tail early release,
    next-attention prefetch) take its q = 1 batches and the KdaHeadVerify shape, not
    the KdaHeadMulti rows."""
    verify = ((8, 8), (16, 8))
    head = SimpleNamespace(
        batches=(8,),
        verify=verify,
        runs=lambda b, q: (q == 1 and b in (8,)) or (b, q) in verify,
    )
    provider = _kda_provider(head=head)
    assert provider.head_runs(8) == (8,)
    assert provider.head_runs(1) == (8,)
    assert provider.head_runs(4) == ()
    assert _kda_provider().head_runs(8) == ()


@pytest.mark.parametrize("cap", [(10, 0), (10, 3), (10, 7)])
def test_ring_batches_rubin_only(monkeypatch, cap):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: cap)
    batches = TUNED
    head = decode.ring_batches(decode.RING_HEAD, 16, None, batches)
    dense = decode.ring_batches(decode.RING_DENSE, 16, None, batches)
    if cap == (10, 7):
        assert head == frozenset(batches)
        assert dense == frozenset(range(1, 9))
        assert decode.ring_batches(decode.RING_DENSE, 8, None, batches) == frozenset()
    else:
        assert head == dense == frozenset()


def test_wide_prefetch_tables():
    assert prefetch.wide_prefetch(16, RUBIN_SMS) == prefetch.WIDE[16]
    assert prefetch.wide_prefetch(8, RUBIN_SMS) == prefetch.WIDE[8]
    assert prefetch.wide_prefetch(4, RUBIN_SMS) is None
    assert prefetch.wide_prefetch(16, GB300_SMS) is None
    spec, grid, front, (kda, mla) = prefetch.WIDE[16]
    assert (spec, grid, front, kda, mla) == ("1-7:48,8:24", 96, "", "5-7:64", "3-8:64")


def test_skip_before():
    controller = object.__new__(prefetch.PrefetchController)
    controller.tp = 16
    controller.tables = {("next_attention", 3, b): object() for b in (7, 8, 16)}
    controller.skip_before(3, (8, 16), prefetch.BEFORE_HEAD)
    left = {("next_attention", 3, 7), ("next_attention", 3, 16)}
    assert set(controller.tables) == left
    controller.skip_before(3, (7,), prefetch.BEFORE_TMEM_MLA)
    assert ("next_attention", 3, 7) in controller.tables
    controller.tp = 8
    controller.skip_before(3, (16,), {8: "16:1"})
    assert set(controller.tables) == {("next_attention", 3, 7)}
