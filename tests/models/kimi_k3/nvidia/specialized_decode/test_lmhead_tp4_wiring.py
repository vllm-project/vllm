# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of the K31_LMHEAD_TP4 served wiring (runtime/lmhead_tp4.py): the DP vote
row, the engagement decisions (verify head / drafter graph), their failure modes, the
PK7-TT2 row coverage. No GPU kernels run here; the node path is a recording fake."""

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import lmhead_tp4 as L
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.dflash import cudagraph as dflash_cg


class _FakeDP:
    """Every rank's sync tensor in one process: cpu_all_reduce_ fills the other ranks'
    columns from `columns` (rank -> list of row values) and records the shape."""

    def __init__(self, columns):
        self.columns = columns
        self.shapes = []

    def cpu_all_reduce_(self, tensor):
        self.shapes.append(tuple(tensor.shape))
        for r, col in self.columns.items():
            for i, v in enumerate(col):
                tensor[i][r] = v
        return tensor


def _sync(monkeypatch, vote, real, other, num_tokens=48, dp=4, rank=0, cg=CUDAGraphMode.NONE, skip=False):
    """Run sync_cudagraph_and_dp_padding as `rank` with the other ranks' rows `other`
    (rank -> (num_tokens, real))."""
    monkeypatch.setattr(dp_utils, "_K31_LMT_VOTE", vote)
    monkeypatch.setattr(dp_utils, "should_skip_dp_coordination", lambda: skip)
    base = 7

    def col(nt, is_real):
        c = [nt, cg.value, 6, 6, 0, max(1, nt // 6), 0]
        return c + ([nt if is_real else 0] if vote else [])

    assert len(col(1, True)) == base + int(vote)
    fake = _FakeDP({r: col(*v) for r, v in other.items()})
    monkeypatch.setattr(dp_utils, "get_dp_group", lambda: fake)

    class _CGM:
        def dispatch(self, num_reqs, num_tokens, uniform, num_active_loras=0, max_query_len=None):
            return BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=num_tokens, num_reqs=num_reqs)

    desc = BatchExecutionDescriptor(cg_mode=cg, num_tokens=num_tokens, num_reqs=num_tokens // 6)
    out_desc, st = dp_utils.sync_cudagraph_and_dp_padding(
        _CGM(), desc, num_tokens, num_tokens // 6, 6, dp, rank, max_query_len=6, real_step=real
    )
    return fake, out_desc, st


@pytest.mark.parametrize("cg", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_vote_all_real(monkeypatch, cg):
    fake, _, st = _sync(monkeypatch, True, True, {1: (30, True), 2: (60, True), 3: (12, True)}, cg=cg)
    assert fake.shapes == [(8, 4)]
    assert st.real_tokens_max == 60


def test_vote_one_dummy_disengages(monkeypatch):
    # a DP dummy batch is uniform by construction but never samples: no engagement
    _, _, st = _sync(monkeypatch, True, True, {1: (30, True), 2: (60, False), 3: (12, True)})
    assert st.real_tokens_max == 0
    _, _, st = _sync(monkeypatch, True, False, {1: (30, True), 2: (60, True), 3: (12, True)})
    assert st.real_tokens_max == 0


def test_vote_uncoordinated_never_engages(monkeypatch):
    # elastic EP kernel reuse runs a rank without the DP all-reduce: its own column is no agreement
    fake, _, st = _sync(monkeypatch, True, True, {}, skip=True)
    assert fake.shapes == [] and st.real_tokens_max == 0


def test_vote_off_keeps_shape(monkeypatch):
    fake, _, st = _sync(monkeypatch, False, True, {1: (30, True), 2: (60, True), 3: (12, True)})
    assert fake.shapes == [(7, 4)]
    assert st.real_tokens_max == 0


class _FakeHead:
    def __init__(self, cap):
        self.cap = cap
        self.calls = []

    def run(self, parity, x, rows=None, on_input=None, scatter=True):
        self.calls.append((parity, x.shape[0], rows))
        return torch.zeros(x.shape[0], 8)


@pytest.fixture
def head(monkeypatch):
    h = _FakeHead(96)
    monkeypatch.setitem(L._STATE, "obj", h)
    monkeypatch.setitem(L._STATE, "verify_rows", 0)
    yield h


class _St:
    def __init__(self, v):
        self.real_tokens_max = v


def test_verify_rows(head, monkeypatch):
    assert L.verify_rows(None) == 0
    assert L.verify_rows(_St(0)) == 0
    assert L.verify_rows(_St(84)) == 84
    assert L.verify_rows(_St(96)) == 96
    assert L.verify_rows(_St(97)) == 0
    monkeypatch.setitem(L._STATE, "obj", None)
    assert L.verify_rows(_St(84)) == 0


def test_verify_engaged(head, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x = torch.zeros(40, 16)
    assert L.maybe_run(x) is None  # no agreed step: replicated head
    with L.verify(48):
        out = L.maybe_run(x)
        assert out is not None and head.calls[-1] == (0, 40, 48)
        with pytest.raises(RuntimeError, match="second target lm_head"):
            L.maybe_run(x)
    assert L._STATE["verify_rows"] == 0
    with L.verify(48), pytest.raises(RuntimeError, match="> agreed S"):
        L.maybe_run(torch.zeros(49, 16))
    with L.verify(0):  # 0 = not engaged: no-op context
        assert L.maybe_run(x) is None


def test_verify_never_captured(head, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with L.verify(48), pytest.raises(RuntimeError, match="captured"):
        L.maybe_run(torch.zeros(40, 16))


def test_draft_graph_only(head, monkeypatch):
    x = torch.zeros(40, 16)
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    # eager drafter forward (warmup, eager steps): replicated
    with dflash_cg.draft_full_capture(True):
        assert L.maybe_run(x) is None
    capturing[0] = True
    with dflash_cg.draft_full_capture(False):  # PIECEWISE / non-drafter capture
        assert L.maybe_run(x) is None
    assert L.maybe_run(x) is None  # a capture that is not the drafter's FULL graph
    with dflash_cg.draft_full_capture(True):
        assert L.maybe_run(torch.zeros(97, 16)) is None  # above the cap: replicated in every rank's graph
        assert L.maybe_run(x) is not None and head.calls[-1] == (1, 40, None)
        with pytest.raises(RuntimeError, match="second lm_head call in one drafter graph"):
            L.maybe_run(x)
    with dflash_cg.draft_full_capture(True):  # next graph: a fresh claim
        assert L.maybe_run(x) is not None
    assert not dflash_cg.draft_full_capture_active()


def test_chunks_balanced():
    assert L._chunks(192) == [(0, 192)]
    assert L._chunks(336) == [(0, 168), (168, 336)]
    assert L._chunks(257) == [(0, 129), (129, 257)]
    for rows in range(1, 513):
        ch = L._chunks(rows)
        assert ch[0][0] == 0 and ch[-1][1] == rows and all(b - a <= 256 for a, b in ch)


def test_tt2_row_coverage():
    T = pytest.importorskip("vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.pk7_tt2")
    for p in (2, 4, 8):
        for s in range(1, L.TT2_MAX_ROWS // p + 1):
            m = p * s
            if m <= L.PK7_MAX_ROWS:
                continue
            t = T.tt2_tactic(m)
            assert 2 * t.mma_n >= m, (m, t)  # both token tiles cover the rows
            assert 2 * t.mma_n <= m + 63, (m, t)  # LmHeadTp4.y has P * cap + 64 rows


def test_verify_check_counts(head, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(L, "_CHECK", 2)
    monkeypatch.setattr(L, "_CHK", {"n": 0, "bit_ne": 0, "float_ne": 0, "elems": 0})
    x = torch.zeros(40, 16)
    ref = torch.zeros(40, 8)
    ref[0, 0] = -0.0  # sign of an exact zero: a bit mismatch, not a value mismatch
    for _ in range(3):
        with L.verify(48):
            L.maybe_run(x, lambda: ref)
    assert L._CHK["n"] == 2 and L._CHK["elems"] == 2 * 40 * 8
    assert L._CHK["bit_ne"] == 2 and L._CHK["float_ne"] == 0
