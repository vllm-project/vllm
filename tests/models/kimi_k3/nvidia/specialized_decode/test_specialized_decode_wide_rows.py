# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 specialized decode: the wide-row step (the dev branch's wide-row decode
runtime), host side (no GPU).

- `runtime.decode.wide_gate` / `wide_step_rows`: Rubin TP8 / TP16 verify
  deployments (DSA: TP = DCP) take every captured row above 64; elsewhere the gate
  names why (upstream's `run_wide` and the stock forward keep those rows).
- Each family's `choose` at every wide row (TP16 = DCP16 and TP8 = DCP8).
- `SpecializedDecode.init_wide_rows`: the rows join `batches`, upstream's wide
  steps are dropped, the buffers' capacity and `Context` follow; GB300 unchanged.
- `plan_coverage` / `rows_choices`, `check_wide` (strict coverage only), and
  `Attention.run` / `run_rows` dispatch (WideDsa vs seam S2-DSA, fused wide
  o-projection vs seam S3).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("cutlass")

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.prepared import (  # noqa: E402, E501
    choose as attn_res_choose,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.wide import (  # noqa: E402, E501
    choose as dsa_choose,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda.prepared import (  # noqa: E402, E501
    choose as kda_choose,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.prepared import (  # noqa: E402, E501
    choose as moe_choose,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.oproj.prepared import (  # noqa: E402, E501
    choose as oproj_choose,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import decode  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.decode import (  # noqa: E402
    wide_gate,
    wide_step_rows,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.providers import (  # noqa: E402, E501
    Attention,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.shapes import (  # noqa: E402
    Context,
    Path,
    Shape,
    Uncovered,
    captured_rows,
)

GATE = "DSA wide steps need TP = DCP (TP8 or TP16)"
NONE_ABOVE = "no prepared providers above 64 rows"


@pytest.mark.parametrize(
    "dsa,tp,dcp,q,rubin,seams,why",
    [
        (True, 16, 16, 8, True, True, None),  # K3.1's C1 decode role
        (True, 16, 8, 8, True, True, GATE),
        (True, 16, 1, 8, True, True, GATE),
        (True, 8, 8, 8, True, True, None),  # K3.1 TP8 = DCP8
        (True, 8, 1, 8, True, True, GATE),
        (True, 16, 16, 1, True, True, NONE_ABOVE),
        (True, 16, 16, 8, False, True, NONE_ABOVE),  # GB300
        (True, 16, 16, 8, True, False, "sequence parallelism"),
        (False, 16, 1, 8, True, True, None),  # K3 (MLA)
        (False, 8, 8, 8, True, True, None),
        (False, 16, 16, 8, False, True, NONE_ABOVE),
    ],
)
def test_wide_gate(dsa, tp, dcp, q, rubin, seams, why):
    assert wide_gate(q, rubin=rubin, seams=seams, dsa=dsa, tp=tp, dcp=dcp) == why


@pytest.mark.parametrize("q", [4, 8])
def test_every_captured_row_above_64_is_wide(q):
    """`WIDE_STEP_ROWS` is open-ended: every captured verify row above 64."""
    rows = captured_rows(range(1, 2049), q, 2048)
    wide = wide_step_rows(rows, q)
    assert wide == tuple(m for m in rows if m > 64)
    assert wide[0] == 64 + q and wide[-1] == 2048
    # C1 (q8, max-num-seqs 16): B9-B16 are the wide rows 72-128.
    c1 = captured_rows(range(1, 129), 8, 128)
    assert wide_step_rows(c1, 8) == tuple(range(72, 129, 8))
    # rows that are not whole requests never join
    assert wide_step_rows((70, 72), 8) == (72,)


def context(q, tp=16, bf16_state=False, max_rows=2048):
    return Context(
        arch="rubin", tp=tp, rank=0, dcp=tp, sms=212, q=q, max_rows=max_rows,
        max_context=1 << 20, bf16_state=bf16_state,
    )  # fmt: skip


@pytest.mark.parametrize("q", [4, 8])
def test_tp16_families_choose_every_wide_row(q):
    """TP16 = DCP16 (the target topology): DSA, o-projection and MoE take their wide
    paths at every wide row (no seam S2-DSA / S3 / S4); AttnRes runs ClusterAttnRes
    below 384 rows and the stock op from 384; KDA a generic kernel."""
    for bf16_state in (False, True):
        ctx = context(q, bf16_state=bf16_state)
        assert ctx.target
        for m in range(64 + q, 2049, q):
            shape = Shape(m, q)
            dsa = dsa_choose(shape, ctx)
            assert dsa is not None and dsa.tactic == "wide", m
            assert oproj_choose(shape, ctx).path is Path.GENERIC, m
            assert moe_choose(shape, ctx).path is Path.GENERIC, m
            expect = Path.STOCK if m >= 384 else Path.GENERIC
            assert attn_res_choose(shape, ctx).path is expect, m
            assert kda_choose(shape, ctx).path is Path.GENERIC, m


@pytest.mark.parametrize("q", [4, 8])
def test_tp8_families_choose_every_wide_row(q):
    """TP8 = DCP8: DSA runs WideDsa, the o-projection seam S3 (no TP8 WIDE_TWOSHOT
    entry), the MoE layer the wide tail behind the stock routed experts."""
    ctx = context(q, tp=8, max_rows=1536)
    assert not ctx.target
    for m in range(64 + q, 1537, q):
        shape = Shape(m, q)
        assert dsa_choose(shape, ctx).tactic == "wide", m
        assert oproj_choose(shape, ctx) is None, m
        moe = moe_choose(shape, ctx)
        assert moe.path is Path.GENERIC and "no TP8 wide engine" in moe.note, m


def _runtime(monkeypatch, cc, *, dsa=True, tp=16, dcp=16, q=8, captured=()):
    device = SimpleNamespace(major=cc[0], minor=cc[1], multi_processor_count=212)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: device)
    sd = object.__new__(decode.SpecializedDecode)
    sd.q, sd.tp, sd.dcp, sd.rank = q, tp, dcp, 0
    sd.batches = tuple(b for b in captured if b <= 64)
    sd.wide = (96,)  # upstream's run_wide rows, as `__init__` planned them
    sd.attention_rows = 96
    sd.captured = tuple(captured)
    sd.device, sd.group = "cuda:0", None
    sd.max_context, sd.bf16_state = 1 << 20, False
    sd.backbone = SimpleNamespace(use_sequence_parallel=False)
    return sd, SimpleNamespace(dsa=dsa)


C1 = tuple(range(8, 129, 8))


def test_init_wide_rows_on_rubin(monkeypatch):
    sd, config = _runtime(monkeypatch, (10, 7), captured=C1)
    sd.init_wide_rows(config)
    assert sd.wide_off is None and sd.strict_wide
    assert sd.wide_rows == tuple(range(72, 129, 8))
    assert sd.wide == ()  # upstream's run_wide takes no rows
    assert sd.batches == C1
    assert sd.tuned == tuple(range(8, 65, 8))
    assert sd.capacity == sd.attention_rows == 128
    assert sd.context.target and sd.context.max_rows == 128
    assert not sd.sharded and not sd.stock_attn_res and sd.shard_box is None


def test_init_wide_rows_stock_attn_res_from_384(monkeypatch):
    rows = tuple(range(8, 513, 8))
    sd, config = _runtime(monkeypatch, (10, 7), captured=rows)
    sd.init_wide_rows(config)
    assert sd.stock_attn_res == frozenset(range(384, 513, 8))
    assert sd.capacity == 512


@pytest.mark.parametrize(
    "cc,dsa,tp,dcp",
    [((10, 3), True, 16, 16), ((10, 7), True, 16, 1), ((10, 0), False, 8, 8)],
)
def test_init_wide_rows_off(monkeypatch, cc, dsa, tp, dcp):
    """Off Rubin and at DSA TP != DCP nothing changes: upstream's wide rows stay."""
    sd, config = _runtime(monkeypatch, cc, dsa=dsa, tp=tp, dcp=dcp, captured=C1)
    sd.init_wide_rows(config)
    assert sd.wide_off is not None and sd.wide_rows == ()
    assert sd.wide == (96,) and sd.attention_rows == 96
    assert sd.batches == tuple(range(8, 65, 8)) == sd.tuned
    assert sd.context is not None


def test_plan_coverage_takes_the_wide_row_choices(monkeypatch):
    sd = object.__new__(decode.SpecializedDecode)
    sd.q, sd.captured = 8, (8, 72, 512)
    sd.batches, sd.wide, sd.wide_rows = (8, 72), (), (72,)
    monkeypatch.setattr(sd, "step_choices", lambda b: {"kda": "step"})
    monkeypatch.setattr(sd, "rows_choices", lambda b: {"kda": "rows"})
    plan = sd.plan_coverage().plan
    assert plan[8] == {"kda": "step"} and plan[72] == {"kda": "rows"}
    assert plan[512] is None


def _provider(kind, **fields):
    provider = object.__new__(Attention)
    provider.kind = kind
    provider.layer = SimpleNamespace(layer_idx=3, self_attn=MagicMock())
    provider.prefetch, provider.output = MagicMock(), MagicMock()
    provider.projection = MagicMock()
    provider.projection.run.side_effect = lambda x, out: out
    provider.core, provider.core_wide = MagicMock(), MagicMock()
    provider.storage = {b: (f"projected{b}", f"local{b}") for b in (72, 128)}
    provider.runtime = SimpleNamespace(stock_attn_res=frozenset())
    provider.fold96_rows = frozenset()  # Attention.__init__'s default
    provider.output.run.return_value = ("out", "prefix", "blocks")
    for name, value in fields.items():
        setattr(provider, name, value)
    return provider


def test_run_dispatches_wide_rows_to_run_rows():
    provider = _provider("kda", wide_rows=frozenset({72}))
    provider.run_rows = MagicMock(return_value="rows")
    x = torch.empty((72, 4))
    out = provider.run(x, "out", "p", "b", "c", "md", "s", 8, positions="pos")
    assert out == "rows"
    provider.run_rows.assert_called_once_with(
        x, "out", "p", "b", "c", "md", "s", 8, "pos"
    )


def test_run_rows_dsa_wide_and_fused_oproj(monkeypatch):
    """A WideDsa row with the fused wide o-projection: the in-projection, the DSA
    core of the wide rows, then the fused o-projection's output."""
    provider = _provider(
        "dsa", dsa_wide=frozenset({72}), oproj_wide=frozenset({72})
    )
    provider.run_dsa = MagicMock()
    provider.stock_dsa = MagicMock()
    x = torch.empty((72, 4))
    out = provider.run_rows(x, "out", "p", "b", "c", "md", "s", 8, None)
    assert out == "out"
    provider.projection.run.assert_called_once_with(x, "projected72")
    provider.run_dsa.assert_called_once_with(
        "projected72", "local72", "c", "md", "s", 8
    )
    provider.stock_dsa.assert_not_called()
    provider.output.run.assert_called_once_with("local72", "p", "b", "out")


def test_run_rows_dsa_seams(monkeypatch):
    """Rows `choose` refuses: seam S2-DSA, then seam S3 (the stock o_proj + its
    all-reduce) into the unfused post AttnRes."""
    post = MagicMock(return_value="post")
    provider = _provider("dsa", dsa_columns=(1, 2, 3, 4, 5), post=post)
    provider.run_dsa = MagicMock()
    provider.stock_dsa = MagicMock()
    attention = provider.layer.self_attn
    attention.gemm_rs_ar = None
    attention.o_proj.return_value = ("delta", None)
    post.run.return_value = "post"
    x = torch.empty((128, 4))
    out = provider.run_rows(x, "out", "p", "b", "c", "md", "s", 8, None)
    assert out == "post"
    provider.run_dsa.assert_not_called()
    provider.stock_dsa.assert_called_once_with(
        attention, x, "projected128", "local128", (1, 2, 3, 4, 5)
    )
    attention.o_proj.assert_called_once_with("local128")
    post.run.assert_called_once_with("delta", "p", "b", "out")
    provider.output.run.assert_not_called()


def test_run_rows_kda_core(monkeypatch):
    provider = _provider("kda", oproj_wide=frozenset({72}))
    md = SimpleNamespace(spec_state_indices_tensor="slots", num_accepted_tokens="acc")
    x = torch.empty((72, 4))
    provider.run_rows(x, "out", "p", "b", "c", md, "s", 8, None)
    provider.core.run.assert_called_once_with(
        "projected72", "local72", caches="c", slots="slots", accepted="acc", q=8,
        deferred=None,
    )  # fmt: skip


def _wide_runtime(*, strict, target):
    sd = object.__new__(decode.SpecializedDecode)
    sd.q, sd.strict, sd.wide_rows = 8, strict, (72,)
    sd.context = SimpleNamespace(target=target)
    sd.strict_wide = True
    sd.moe_batches = (8, 72)
    sd.feed_forward = {}
    return sd


def test_check_wide_refuses_only_under_strict_coverage():
    seam = SimpleNamespace(
        kind="dsa", kda_stock=frozenset(), dsa_wide=frozenset(),
        mla_wide=frozenset(), oproj_wide=frozenset({72}),
    )  # fmt: skip
    sd = _wide_runtime(strict=False, target=True)
    sd.attention = {0: seam}
    sd.check_wide()  # logged coverage choices only
    sd.strict = True
    with pytest.raises(Uncovered, match="S2-DSA"):
        sd.check_wide()
    # o-projection seam S3: refused on the target topology only
    fused = SimpleNamespace(**{**vars(seam), "dsa_wide": frozenset({72})})
    fused.oproj_wide = frozenset()
    sd.attention = {0: fused}
    with pytest.raises(Uncovered, match="S3"):
        sd.check_wide()
    sd.context = SimpleNamespace(target=False)
    sd.check_wide()
