# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's routed experts without expert parallelism on ROCm with AITER's MXFP4
experts (`vllm/models/ergo/amd/tp_experts.py`), at the checkpoint's shapes on
CDNA4: each rank holds every expert's w1 rows `r I / tp ..` and w2 rows
`r H / tp ..` with the whole intermediate, and the stock MoE layer runs on
them.

- The loader puts each expert's checkpoint rows where the rank's slices say,
  and the shared down projection's rows `r H / tp ..` whole along its K.
- The MoE layer's output against a float64 reference of the same experts that
  rounds where the layer stores: stage 1's bf16 ReLU² rows, the intermediate
  in MXFP8 where the layer gathers it so, each route's bf16 row, each pick's
  bf16 normed row; plus the shared expert, its ReLU² rows gathered as the
  routed intermediate is, its down projection whole along K rounded once,
  normed with its scale and added as the FFN boundary would; also with the
  `tp_stage1` route on, whose MXFP8 intermediate comes from the MXFP8 hidden
  rows, straight from fp32, and with the `tp_stage2` route on, whose stage 2
  reads the copy engines' intermediate where it landed, on every copy-engine
  chunk; and with the `tp_fused` route on, alone and with both stage routes,
  whose one cross-rank launch serves the steps its entry takes (around its row
  bounds) from the MXFP8 hidden rows with an MXFP8 intermediate and adds the
  shared expert's normed rows itself; an error set on one rank stops every
  rank's poll at the same step. At row counts on and around each
  branch's threshold: a bf16 or an MXFP8 intermediate, gathered by RCCL or on
  the copy engines in one chunk or in even and uneven token chunks (one
  exchange after another), and a last-dim or a dim-0 gather of the routed
  rows. Also replayed from a CUDA graph of a decode-sized step past the
  launch's widths, whose last rows are graph padding, on new rows (also on the
  `tp_fused` launch, whose router routes the padding rows too). A row whose
  top-8 sits at a near tie in the reference may route differently; at most a
  quarter of a step's rows (one at fewer) may be set aside for that.
"""

import functools

import pytest
import ray
import torch

from tests.models.common.specialized_decode.reference import bf16_rne, dequant_mxfp4
from tests.models.ergo.amd import mono_reference as M
from tests.utils import multi_process_parallel
from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.tp_experts import (
    CE_CHUNK_MIN_TOKENS,
    CE_MIN_TOKENS,
    GATHER_DIM0_MIN_TOKENS,
    MXFP8_MIN_ROUTES,
    ce_chunks,
)

F64 = torch.float64
# a decode step, a verify step, the fewest rows of an MXFP8 intermediate, and
# around the fewest of a dim-0 gather of the routed rows and of the copy-engine
# gathers, an uneven step past them, and the fewest of a chunked copy-engine
# step with an uneven one past it
ROWS = sorted(
    {1, 7, MXFP8_MIN_ROUTES // L.TOPK, 3 * CE_MIN_TOKENS // 2 + 1}
    | {n + d for n in (GATHER_DIM0_MIN_TOKENS, CE_MIN_TOKENS) for d in (-1, 0, 1)}
    | {CE_CHUNK_MIN_TOKENS, CE_CHUNK_MIN_TOKENS + 1}
)
# around the `tp_fused` entry's row bounds (TP8 from 1, TP4 from 21, both to 56)
# and a verify step between
FUSED_ROWS = (16, 20, 21, 28, 56, 57)
# a graph-captured step past the launch's widths, and its rows of padding
GRAPH_ROWS, PADDING = 24, 5
# (cosine at least, relative L2 error below): fp32 accumulation order, and a
# bf16 / MXFP8 rounding the reference may take on the other side
BOUND = (0.9999, 6e-3)


def _gather_last(t: torch.Tensor) -> torch.Tensor:
    """Every rank's `t` side by side along the last dim, in rank order."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    out = t.new_empty(group.world_size, *t.shape)
    torch.distributed.all_gather_into_tensor(
        out, t.contiguous(), group=group.device_group
    )
    return torch.cat(out.unbind(0), dim=-1)


def _reference(x, moe, experts, tp: int, rank: int, mxfp8: bool, a8: bool = False):
    """(the routed output bf16 `[S, H]`, the rows clear of a routing tie)
    from every rank's rows of the experts `experts` (as loaded); `a8`: stage
    1 on the MXFP8 hidden rows, its ReLU² rows not rounded to bf16."""
    from vllm.distributed import get_tp_group

    w13, w13s, w2, w2s = experts
    ids, weights, clear = M.route(x, moe)
    s, k = ids.shape
    xs = M.dequant_mxfp8(*M.mxfp8(x.float())).to(F64) if a8 else x.to(F64)
    h = torch.zeros(s, k, L.INTER // tp, dtype=F64, device=x.device)
    for e in ids.unique().tolist():
        t, j = (ids == e).nonzero(as_tuple=True)
        h[t, j] = torch.relu(xs[t] @ dequant_mxfp4(w13[e], w13s[e]).T).square()
    if not a8:
        h = bf16_rne(h)
    h = _gather_last(h)
    if mxfp8:
        h = M.dequant_mxfp8(*M.mxfp8(h.view(s * k, -1))).view(s, k, -1)
    y = torch.zeros(s, k, L.HIDDEN // tp, dtype=F64, device=x.device)
    for e in ids.unique().tolist():
        t, j = (ids == e).nonzero(as_tuple=True)
        y[t, j] = bf16_rne(h[t, j] @ dequant_mxfp4(w2[e], w2s[e]).T)
    ssq = y.square().sum(-1)
    torch.distributed.all_reduce(ssq, group=get_tp_group().device_group)
    cols = slice(rank * L.HIDDEN // tp, (rank + 1) * L.HIDDEN // tp)
    scale = moe.experts.routed_experts.expert_output_norm_scale.to(F64)[:, cols]
    rstd = torch.rsqrt(ssq / L.HIDDEN + moe.eps).unsqueeze(-1)
    terms = bf16_rne(y * rstd * scale[ids])
    mine = bf16_rne((terms * weights.unsqueeze(-1)).sum(1))
    return _gather_last(mine).to(torch.bfloat16), clear


def _folded_reference(routed, x, moe, mxfp8: bool) -> torch.Tensor:
    """The routed rows `routed` (bf16 `[S, H]`) plus the shared expert: every
    rank's ReLU² rows of its up projection (in MXFP8 where the layer gathers
    them so), the down projection on all of them whole along K, rounded once,
    normed with its scale and added and rounded as the FFN boundary does."""
    up, down = (
        lin.weight.to(F64) for lin in (moe.shared_up_proj, moe.shared_down_proj)
    )
    act = bf16_rne(torch.relu(bf16_rne(x.to(F64) @ up.T)).square())
    if mxfp8:
        act = M.dequant_mxfp8(*M.mxfp8(act.float())).to(F64)
    shared = _gather_last(bf16_rne(_gather_last(act) @ down.T))
    rms = (shared.square().mean(-1, keepdim=True) + moe.eps).sqrt()
    scale = moe.shared_expert_output_norm.scale.to(F64)
    return bf16_rne(routed.to(F64) + bf16_rne(shared / rms * scale)).to(M.BF16)


def _check_loader(tp: int, rank: int, device) -> None:
    """The checkpoint rows of two experts through the routed experts' own
    weight loader: w13 rows `r I / tp ..`, w2 rows `r H / tp ..`, every column,
    weights and block scales alike; and the shared down projection's rows
    `r H / tp ..`, every column."""
    from vllm.config import set_current_vllm_config
    from vllm.models.ergo.amd.moe import ErgoMoE
    from vllm.utils.torch_utils import set_default_torch_dtype

    vc = M.engine_config(tp, ep=False)
    with set_current_vllm_config(vc), set_default_torch_dtype(M.BF16), device:
        moe = ErgoMoE(vc, vc.model_config.hf_config, prefix="loader.feed_forward")
    routed = moe.experts.routed_experts
    assert moe.hsplit
    g = torch.Generator(device=device).manual_seed(0)  # alike on every rank
    h, i = L.HIDDEN, L.INTER
    for e in (0, L.EXPERTS - 1):
        for name, shard, shape in (
            ("w13_weight", "w1", (i, h // 2)),
            ("w13_weight_scale", "w1", (i, h // 32)),
            ("w2_weight", "w2", (h, i // 2)),
            ("w2_weight_scale", "w2", (h, i // 32)),
        ):
            full = torch.randint(
                0, 256, shape, generator=g, device=device, dtype=torch.uint8
            )
            param = getattr(routed, name)
            assert param.weight_loader(
                param, full, f"experts.{name}", shard, e, return_success=True
            )
            n = shape[0] // tp
            got = param.data[e].view(torch.uint8)
            assert torch.equal(got, full[rank * n : (rank + 1) * n]), (name, e)
    down = moe.shared_down_proj.weight
    full = torch.randn(h, L.SHARED_INTER, generator=g, device=device).to(M.BF16)
    down.weight_loader(down, full)
    assert torch.equal(down.data, full[rank * h // tp : (rank + 1) * h // tp])


def _check_layer(tp: int, rank: int, device, routes: tuple[str, ...] = ()) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.ergo.amd import tp_experts
    from vllm.models.ergo.amd.tp_experts import HsplitExperts

    # batched tokens up to the largest step, so every step from CE_MIN_TOKENS
    # rows takes the copy engines
    tp_stage1, tp_stage2 = "tp_stage1" in routes, "tp_stage2" in routes
    tp_fused = "tp_fused" in routes
    vc, model, experts = M.build_model(
        tp, rank, device, ep=False, max_tokens=ROWS[-1], routes=routes
    )
    i = M.MOE_LAYERS[0]
    moe = model.layers[i].feed_forward
    fused = moe.experts.routed_experts.quant_method.moe_kernel.fused_experts
    assert isinstance(fused.hsplit_experts, HsplitExperts)
    # the copy engines serve the CE_MIN_TOKENS rows (MXFP8 activations)
    assert moe.mxfp8_activations and moe.ce_gathers is not None
    exchanges = moe.ce_gathers[0].exchanges
    # with a route on, the steps that reach it only: both routes serve
    # copy-engine steps, the RCCL steps keep AITER's stages. Each route's calls
    # are counted: stage 1 decides the reference per step and must serve at
    # least one, stage 2 must serve every copy-engine chunk.
    stock_routes = tuple(r for r in routes if r != "tp_fused")
    rows = [s for s in ROWS if not stock_routes or s >= CE_MIN_TOKENS]
    if tp_fused:
        rows = sorted((set(rows) if stock_routes else set()) | set(FUSED_ROWS))
    entries = (tp_experts.relu2_tp_stage1_mxfp8, tp_experts.relu2_tp_stage2_mxfp8)
    calls: tuple[list, list] = ([], [])
    tp_experts.relu2_tp_stage1_mxfp8 = lambda *a: calls[0].append(1) or entries[0](*a)
    tp_experts.relu2_tp_stage2_mxfp8 = lambda *a: calls[1].append(1) or entries[1](*a)
    # the fused launch's calls pick each step's reference (MXFP8 rows and
    # intermediate) and guard against a vacuous run
    fused_calls: list = []
    if tp_fused:
        assert moe.tp_fused is not None
        engine = moe.tp_fused.engine

        class _Counting:
            def __call__(self, *a, **k):
                fused_calls.append(1)
                return engine(*a, **k)

        moe.tp_fused.engine = _Counting()
    failures, served_steps = [], 0
    try:
        for s in rows:
            g = torch.Generator(device=device).manual_seed(s)  # alike on every rank
            x = torch.randn(s, L.HIDDEN, generator=g, device=device).to(M.BF16)
            before, fused_before = len(calls[0]), len(fused_calls)
            with set_current_vllm_config(vc), set_forward_context(None, vc):
                out, shared = moe(x)
            assert shared is None
            mxfp8 = moe.mxfp8_activations and s * L.TOPK >= MXFP8_MIN_ROUTES
            # stage 1 serves every copy-engine chunk of the step or none
            served = len(calls[0]) - before
            assert served in ((0,) if s < CE_MIN_TOKENS else (0, ce_chunks(s))), (
                s,
                served,
            )
            a8 = mxfp8 and served > 0
            served_steps += a8
            if len(fused_calls) > fused_before:
                # MXFP8 hidden rows and intermediate; the shared rows in bf16
                want, clear = _reference(x, moe, experts[i], tp, rank, True, True)
                want = _folded_reference(want, x, moe, mxfp8=False)
            else:
                want, clear = _reference(x, moe, experts[i], tp, rank, mxfp8, a8)
                want = _folded_reference(want, x, moe, mxfp8)
            assert M.same_on_every_rank(out), s
            c, r = M.cos(out[clear], want[clear]), M.rel(out[clear], want[clear])
            if int((~clear).sum()) > max(1, s // 4) or not (
                c >= BOUND[0] and r < BOUND[1]
            ):
                failures.append((s, int((~clear).sum()), c, r))
    finally:
        tp_experts.relu2_tp_stage1_mxfp8, tp_experts.relu2_tp_stage2_mxfp8 = entries
        if tp_fused:
            moe.tp_fused.engine = engine
    assert not failures, failures
    assert not tp_fused or fused_calls
    assert (served_steps > 0) == tp_stage1
    ce_rows = [s for s in rows if s >= CE_MIN_TOKENS]
    assert moe.ce_gathers[0].exchanges - exchanges == len(ce_rows)
    assert len(calls[1]) == (sum(map(ce_chunks, ce_rows)) if tp_stage2 else 0)
    if not routes or tp_fused:
        _check_graph(vc, moe, experts[i], tp, rank, device, fused=tp_fused)
    if routes == ("tp_fused",):
        _check_fail_stop(vc, moe, tp, rank, device)


def _check_fail_stop(vc, moe, tp: int, rank: int, device) -> None:
    """An error set on the last rank between steps stops every rank's poll at
    the same step, the output rank included: not after the step that raises
    it (a poll as of now), then `TP_FUSED_POLL_LAG` polls after the next step
    (polls read that many steps back); after clearing it, the poll passes."""
    from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.kernel import (
        LOC_ERR,
    )

    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.ergo.amd import tp_experts

    engine = moe.tp_fused.engine
    if rank == tp - 1:
        engine.loc[LOC_ERR] = 1
    g = torch.Generator(device=device).manual_seed(5)  # alike on every rank
    x = torch.randn(21, L.HIDDEN, generator=g, device=device).to(M.BF16)
    with set_current_vllm_config(vc), set_forward_context(None, vc):
        moe(x)
        tp_experts._tp_fused_sync_poll = True
        tp_experts.poll_tp_fused()
        moe(x)
    for _ in range(tp_experts.TP_FUSED_POLL_LAG):
        tp_experts.poll_tp_fused()
    with pytest.raises(RuntimeError, match="error word"):
        tp_experts.poll_tp_fused()
    engine.clear_errors()
    tp_experts._tp_fused_sync_poll = True
    tp_experts.poll_tp_fused()


def _check_graph(
    vc, moe, experts, tp: int, rank: int, device, fused: bool = False
) -> None:
    """A CUDA graph of a step past the launch's widths whose last rows are
    padding, replayed on new rows (on the `tp_fused` launch with `fused`)."""
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import graph_capture
    from vllm.forward_context import set_forward_context

    s, n = GRAPH_ROWS, GRAPH_ROWS - PADDING
    x_in = torch.zeros(s, L.HIDDEN, dtype=M.BF16, device=device)
    is_padding = torch.arange(s, device=device) >= n
    graph = torch.cuda.CUDAGraph()
    with (
        set_current_vllm_config(vc),
        set_forward_context(None, vc, is_padding=is_padding),
    ):
        moe(x_in)
        with graph_capture(device) as ctx, torch.cuda.graph(graph, stream=ctx.stream):
            out, _ = moe(x_in)
    g = torch.Generator(device=device).manual_seed(s)  # alike on every rank
    x = torch.randn(n, L.HIDDEN, generator=g, device=device).to(M.BF16)
    x_in[:n] = x
    graph.replay()
    want, clear = _reference(x, moe, experts, tp, rank, mxfp8=fused, a8=fused)
    want = _folded_reference(want, x, moe, mxfp8=False)
    got = out[:n]
    assert M.same_on_every_rank(got)
    assert int((~clear).sum()) <= 1
    c, r = M.cos(got[clear], want[clear]), M.rel(got[clear], want[clear])
    assert c >= BOUND[0] and r < BOUND[1], (c, r)


def _remote(tp: int, *checks):
    @ray.remote(num_gpus=1, max_calls=1)
    def worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
        with monkeypatch.context() as m:
            device = M.init_worker(m, tp_size, pp_size, rank, distributed_init_port)
            for check in checks:
                check(tp_size, rank, device)

    return worker


def _package_reason(routes: tuple[str, ...]) -> str | None:
    """Why the installed amd_kernels cannot serve `routes` (the entries each
    route checks at load), or None."""
    amd_kernels = pytest.importorskip("amd_kernels")
    from vllm.models.ergo.amd import akr_glue, tp_experts

    for route in routes:
        if missing := akr_glue._missing(akr_glue._ENTRIES[route]):
            version = getattr(amd_kernels, "__version__", "?")
            return f"amd_kernels {version} lacks {missing}"
    return tp_experts.tp_fused_package_reason() if "tp_fused" in routes else None


@pytest.mark.skipif(not M.on_gfx950(), reason="AITER's MXFP4 experts on gfx950")
@pytest.mark.parametrize(
    "routes",
    [
        (),
        ("tp_stage1",),
        ("tp_stage2",),
        ("tp_stage1", "tp_stage2"),
        ("tp_fused",),
        ("tp_stage1", "tp_stage2", "tp_fused"),
    ],
)
@pytest.mark.parametrize("tp", L.SUPPORTED_TPS)
def test_tp_experts_match_the_reference(
    monkeypatch: pytest.MonkeyPatch, tp: int, routes: tuple[str, ...]
):
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    if routes and (reason := _package_reason(routes)):
        pytest.skip(reason)
    layer = functools.partial(_check_layer, routes=routes)
    checks = (layer,) if routes else (_check_loader, layer)
    multi_process_parallel(monkeypatch, tp, 1, _remote(tp, *checks))
