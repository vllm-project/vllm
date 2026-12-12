# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized DSpark drafter's pinned cuBLASLt GEMMs (`drafter.lt_pin`) and
context side stream glue, on CPU (no kernel launch, no extension build):

* the pin table is keyed by drafter TP (TP4 only), each (N, K) and row holds a
  64-byte descriptor, and the k7 pins are merged without replacing a base pin;
* a TP or shape without pins never builds the extension; a cuBLASLt release other
  than the pinned one keeps the heuristic (no pins);
* `with_pins` keeps the split-K rows and adds pins only for the rest;
* the fast path's LM-head pins ask only for the batches no fast LM head serves;
* the drafter models' `context_overlap` / `defer_context_join` hooks delegate to
  the fast path (False without one);
* no environment switch selects the pins (K31_DRAFT_K7_PINS is read nowhere; it
  stays on the `tuning` ledger as always-on).

GPU: `test_specialized_decode_drafter_lt_pin_gpu.py` (every pin vs F.linear).
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import lt_pin
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.lt_pin_k7 import K7_PINS

REPO = Path(__file__).resolve().parents[5]


def test_pin_table_shape():
    assert set(lt_pin.PINS) == {4}
    assert lt_pin.CUBLASLT_VERSION == 130801
    total = 0
    for (n, k), rows in lt_pin.PINS[4].items():
        assert n > 0 and k > 0 and rows, (n, k)
        for r, hexstr in rows.items():
            assert r > 0 and len(hexstr) == 128, ((n, k), r)
            int(hexstr, 16)
            total += 1
    # The release k3 base pins (17) and the k7 rows (313).
    assert total == 330


def test_k7_pins_merged_without_replacing_base():
    table = lt_pin.PINS[4]
    for shape, rows in K7_PINS.items():
        for r, hexstr in rows.items():
            assert r in table[shape], (shape, r)
    # A base k3 pin stays as searched (the merge never replaces one).
    base = "000000e2000000420000000100000023000000000000000000060000000000020001fef1"
    assert table[(7168, 7168)][288].startswith(base)
    # The served C768 rows (B48-B72 per DP rank at k7, query rows 7 x B) are pinned
    # for the per-layer linears that have no split-K tactic there.
    for b in (48, 56, 64):
        assert 7 * b in table[(7168, 7168)], b
        assert 7 * b in table[(40960, 7168)], b
    assert set(range(17, 62)) >= set(table[(40960, 512)])


def test_algo_descriptor_round_trip():
    hexstr = lt_pin.PINS[4][(7168, 7168)][96]
    algo = lt_pin._algo(hexstr)
    assert algo.dtype == torch.uint8 and algo.numel() == 64
    words = [int.from_bytes(bytes(algo[8 * i : 8 * i + 8].tolist()), "little")
             for i in range(8)]  # fmt: skip
    assert "".join(f"{w:016x}" for w in words) == hexstr
    with pytest.raises(ValueError):
        lt_pin._algo("00")


def _no_build(monkeypatch):
    def boom():
        raise AssertionError("the cuBLASLt extension must not build here")

    monkeypatch.setattr(lt_pin, "_module", boom)


@pytest.mark.parametrize("tp", [8, 16])
def test_other_tp_never_builds(monkeypatch, tp):
    _no_build(monkeypatch)
    assert lt_pin.pins_for((7168, 7168), tp) == {}
    w = torch.zeros((7168, 7168), dtype=torch.bfloat16)
    assert lt_pin.pinned(w, [288], tp) is None
    assert lt_pin.with_pins(None, w, [288], tp) is None


def test_unpinned_shape_never_builds(monkeypatch):
    _no_build(monkeypatch)
    assert lt_pin.pins_for((100, 7168), 4) == {}
    w = torch.zeros((100, 7168), dtype=torch.bfloat16)
    assert lt_pin.pinned(w, [288], 4) is None


def test_non_bf16_or_strided_weight_not_pinned(monkeypatch):
    _no_build(monkeypatch)
    w = torch.zeros((7168, 7168), dtype=torch.float32)
    assert lt_pin.pinned(w, [288], 4) is None
    w = torch.zeros((7168, 14336), dtype=torch.bfloat16)[:, ::2]
    assert lt_pin.pinned(w, [288], 4) is None


def test_other_cublaslt_release_keeps_heuristic(monkeypatch):
    monkeypatch.setattr(lt_pin, "version", lambda: 130900)
    assert lt_pin.pins_for((7168, 7168), 4) == {}
    monkeypatch.setattr(lt_pin, "version", lambda: lt_pin.CUBLASLT_VERSION)
    assert lt_pin.pins_for((7168, 7168), 4) is lt_pin.PINS[4][(7168, 7168)]


class _FakePinned:
    def __init__(self, weight, pins):
        self.weight, self.kernels, self.rejected = weight, dict(pins), []
        self.calls = []

    def takes(self, x):
        return x.shape[0] in self.kernels

    def run(self, x, out):
        self.calls.append(x.shape[0])
        return out


def _fake_pins(monkeypatch):
    monkeypatch.setattr(lt_pin, "version", lambda: lt_pin.CUBLASLT_VERSION)
    monkeypatch.setattr(lt_pin, "PinnedLinear", _FakePinned)


def test_with_pins_keeps_split_k_rows(monkeypatch):
    _fake_pins(monkeypatch)
    w = torch.zeros((7168, 7168), dtype=torch.bfloat16)
    prepared = SimpleNamespace(
        kernels={96: object()}, policies={96: (64, 16, 4, 8)}, calls=[]
    )
    prepared.run = lambda x, out: prepared.calls.append(x.shape[0]) or out
    both = lt_pin.with_pins(prepared, w, [96, 288, 5], 4)
    assert isinstance(both, lt_pin.WithPins)
    # 96 stays split-K (also pinned in the table), 288 is pinned, 5 has no pin.
    assert set(both.pins.kernels) == {288}
    assert set(both.kernels) == {96, 288} and both.policies == prepared.policies
    x96, x288 = torch.zeros((96, 4)), torch.zeros((288, 4))
    both.run(x96, None)
    both.run(x288, None)
    assert prepared.calls == [96] and both.pins.calls == [288]
    # Nothing to pin: the prepared projection itself.
    assert lt_pin.with_pins(prepared, w, [96, 5], 4) is prepared


def test_no_env_switch_selects_the_pins():
    root = REPO / "vllm"
    for path in (root / "models/kimi_k3/nvidia/specialized_decode/drafter").glob(
        "lt_pin*.py"
    ):
        text = path.read_text()
        assert "os.environ" not in text and "getenv" not in text, path
    from tests.v1.specialized_backend.env_lint import scan_env_reads

    reads, _ = scan_env_reads(root)
    assert "K31_DRAFT_K7_PINS" not in reads, reads.get("K31_DRAFT_K7_PINS")
    from vllm.models.kimi_k3.nvidia.specialized_decode import tuning

    assert "K31_DRAFT_K7_PINS" in tuning.CONFIG


# --- the fast path's pin sites and context-overlap hooks (needs the CuTe DSL) ---


def _fast_path():
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import fast_path

    return fast_path


def test_lm_pins_ask_only_unserved_batches(monkeypatch):
    fast_path = _fast_path()
    asked = []

    def fake_pinned(weight, rows, tp):
        asked.append((tuple(weight.shape), rows, tp))
        return None

    monkeypatch.setattr(lt_pin, "pinned", fake_pinned)
    fast = fast_path.DraftFastPath(
        markov=SimpleNamespace(vocab_rank=40960),
        batches=range(1, 65),
        steps=7,
        tp=4,
        all_batches=range(1, 65),
    )
    fast.sk_batches = frozenset({48})
    model = SimpleNamespace(
        lm_head=SimpleNamespace(
            weight=torch.zeros((40960, 16), dtype=torch.bfloat16), bias=None
        ),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    fast.prepare_lm_pins(model)
    ((shape, rows, tp),) = asked
    assert shape == (40960, 16) and tp == 4
    assert 7 * 48 not in rows and 7 * 64 in rows and 7 * 56 in rows
    # A scaled LM head is never pinned (the pinned GEMM has no epilogue).
    asked.clear()
    model.logits_processor.scale = 0.5
    fast.prepare_lm_pins(model)
    assert not asked


def test_gqa_context_overlap_rows():
    fast_path = _fast_path()
    fast = fast_path.GqaDraftFastPath(
        steps=7, tp=16, all_batches=range(1, 17), attention=SimpleNamespace(ready=None)
    )
    # GQA_CONTEXT_OVERLAP[16] = "1-63:1": query rows 7 x B <= 63.
    assert fast.overlap_batches == frozenset(range(1, 10))
    model = SimpleNamespace(model=SimpleNamespace(_fast_context=object()))
    assert fast.context_overlap(model, 8)
    assert not fast.context_overlap(model, 10)
    assert not fast.context_overlap(SimpleNamespace(model=SimpleNamespace()), 8)
    ready = object()
    fast.defer_context_join(model, ready)
    assert fast.attention.ready is ready
    # No TP4 rows: the C768 drafter keeps the serial context step.
    tp4 = fast_path.GqaDraftFastPath(steps=7, tp=4, all_batches=range(1, 65))
    assert not tp4.overlap_batches


def test_model_hooks_delegate_to_fast_path():
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import model as dm

    assert not dm.context_overlap(SimpleNamespace(_fast_path=None), 4)
    seen = []
    fast = SimpleNamespace(
        context_overlap=lambda m, n: seen.append(("overlap", n)) or n < 9,
        defer_context_join=lambda m, ev: seen.append(("join", ev)),
    )
    model = SimpleNamespace(_fast_path=fast)
    assert dm.context_overlap(model, 4) and not dm.context_overlap(model, 9)
    dm.defer_context_join(model, "ev")
    assert seen == [("overlap", 4), ("overlap", 9), ("join", "ev")]
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import gqa

    for cls in (
        dm.SpecializedK3DSparkForCausalLM,
        gqa.SpecializedQwen3DSparkForCausalLM,
    ):
        hooked = cls.__new__(cls)
        object.__setattr__(hooked, "_fast_path", fast)  # no Module.__init__
        seen.clear()
        assert hooked.context_overlap(3)
        hooked.defer_context_join("ev2")
        assert seen == [("overlap", 3), ("join", "ev2")], cls
