# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's routed experts without expert parallelism on ROCm with AITER's MXFP4
experts (`vllm/models/ergo/amd/tp_experts.py`), at the checkpoint's shapes on
CDNA4: each rank holds every expert's w1 rows `r I / tp ..` and w2 rows
`r H / tp ..` with the whole intermediate, and the stock MoE layer runs on
them.

- The loader puts each expert's checkpoint rows where the rank's slices say.
- The MoE layer's routed output against a float64 reference of the same
  experts that rounds where the layer stores: stage 1's bf16 ReLU² rows, the
  intermediate in MXFP8 where the layer gathers it so, each route's bf16 row,
  each pick's bf16 normed row. At row counts on and around each branch's
  threshold: a bf16 or an MXFP8 intermediate, gathered by RCCL or on the copy
  engines in even and uneven token chunks (one exchange after another), and a
  last-dim or a dim-0 gather of the routed rows. Also replayed from a CUDA
  graph of a decode-sized step past the launch's widths, whose last rows are
  graph padding (expert ids -1), on new rows. A row
  whose top-8 sits at a near tie in the reference may route differently; at
  most a quarter of a step's rows (one at fewer) may be set aside for that.
- The shared expert's output against a float64 reference of the all-reduced
  TP shards: beside the routed chain (all-reduced at its end, or on the aux
  stream from `AUX_SHARED_MIN_ROWS` rows), and with the `shared_ffn` route on
  its packed weights at the rows it serves and past them.
"""

import pytest
import ray
import torch

from tests.models.common.specialized_decode.reference import bf16_rne, dequant_mxfp4
from tests.models.ergo.amd import mono_reference as M
from tests.utils import multi_process_parallel
from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.ops.moe import RELU2_MLP_MAX_ROWS
from vllm.models.ergo.amd.tp_experts import (
    AUX_SHARED_MIN_ROWS,
    CE_MIN_TOKENS,
    GATHER_DIM0_MIN_TOKENS,
    MXFP8_MIN_ROUTES,
)

F64 = torch.float64
# a decode step, a verify step, the fewest rows of an MXFP8 intermediate, and
# around the fewest of a dim-0 gather of the routed rows, of an aux-stream
# shared all-reduce and of the copy-engine gathers, and uneven chunks past them
ROWS = sorted(
    {1, 7, MXFP8_MIN_ROUTES // L.TOPK, 3 * CE_MIN_TOKENS // 2 + 1}
    | {
        n + d
        for n in (GATHER_DIM0_MIN_TOKENS, AUX_SHARED_MIN_ROWS, CE_MIN_TOKENS)
        for d in (-1, 0, 1)
    }
)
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


def _reference(x, moe, experts, tp: int, rank: int, mxfp8: bool):
    """(the routed output bf16 `[S, H]`, the rows clear of a routing tie)
    from every rank's rows of the experts `experts` (as loaded)."""
    from vllm.distributed import get_tp_group

    w13, w13s, w2, w2s = experts
    ids, weights, clear = M.route(x, moe)
    s, k = ids.shape
    xs = x.to(F64)
    h = torch.zeros(s, k, L.INTER // tp, dtype=F64, device=x.device)
    for e in ids.unique().tolist():
        t, j = (ids == e).nonzero(as_tuple=True)
        h[t, j] = bf16_rne(
            torch.relu(xs[t] @ dequant_mxfp4(w13[e], w13s[e]).T).square()
        )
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


def _shared_reference(x, moe, tp: int) -> torch.Tensor:
    """The shared expert's output (before its norm): every rank's bf16 partial
    of its TP shard, summed and rounded to bf16 as the all-reduce stores it."""
    from vllm.distributed import get_tp_group

    up, down = (
        lin.weight.to(F64) for lin in (moe.shared_up_proj, moe.shared_down_proj)
    )
    act = bf16_rne(torch.relu(bf16_rne(x.to(F64) @ up.T)).square())
    part = bf16_rne(act @ down.T)
    parts = part.new_empty(tp, *part.shape)
    torch.distributed.all_gather_into_tensor(
        parts, part, group=get_tp_group().device_group
    )
    return parts.sum(0).to(M.BF16)


def _check_loader(tp: int, rank: int, device) -> None:
    """The checkpoint rows of two experts through the routed experts' own
    weight loader: w13 rows `r I / tp ..`, w2 rows `r H / tp ..`, every column,
    weights and block scales alike."""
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


def _check_layer(tp: int, rank: int, device) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.ergo.amd.tp_experts import HsplitExperts

    # batched tokens up to the largest step, so every step from CE_MIN_TOKENS
    # rows takes the copy engines
    vc, model, experts = M.build_model(tp, rank, device, ep=False, max_tokens=ROWS[-1])
    i = M.MOE_LAYERS[0]
    moe = model.layers[i].feed_forward
    fused = moe.experts.routed_experts.quant_method.moe_kernel.fused_experts
    assert isinstance(fused.hsplit_experts, HsplitExperts)
    # the copy engines serve the CE_MIN_TOKENS rows (MXFP8 activations)
    assert moe.mxfp8_activations and moe.ce_gathers is not None
    exchanges = moe.ce_gathers[0].exchanges
    failures = []
    for s in ROWS:
        g = torch.Generator(device=device).manual_seed(s)  # alike on every rank
        x = torch.randn(s, L.HIDDEN, generator=g, device=device).to(M.BF16)
        with set_current_vllm_config(vc), set_forward_context(None, vc):
            routed, shared = moe(x)
        mxfp8 = moe.mxfp8_activations and s * L.TOPK >= MXFP8_MIN_ROUTES
        want, clear = _reference(x, moe, experts[i], tp, rank, mxfp8)
        assert M.same_on_every_rank(routed), s
        c, r = M.cos(routed[clear], want[clear]), M.rel(routed[clear], want[clear])
        if int((~clear).sum()) > max(1, s // 4) or not (c >= BOUND[0] and r < BOUND[1]):
            failures.append((s, int((~clear).sum()), c, r))
        want = _shared_reference(x, moe, tp)
        c, r = M.cos(shared, want), M.rel(shared, want)
        if not (M.same_on_every_rank(shared) and c >= BOUND[0] and r < BOUND[1]):
            failures.append((s, "shared", c, r))
    assert not failures, failures
    assert moe.ce_gathers[0].exchanges - exchanges == sum(
        s >= CE_MIN_TOKENS for s in ROWS
    )
    _check_graph(vc, moe, experts[i], tp, rank, device)


def _check_graph(vc, moe, experts, tp: int, rank: int, device) -> None:
    """A CUDA graph of a step past the launch's widths whose last rows are
    padding, replayed on new rows."""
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
            routed, shared = moe(x_in)
    g = torch.Generator(device=device).manual_seed(s)  # alike on every rank
    x = torch.randn(n, L.HIDDEN, generator=g, device=device).to(M.BF16)
    x_in[:n] = x
    graph.replay()
    want, clear = _reference(x, moe, experts, tp, rank, mxfp8=False)
    got = routed[:n]
    assert M.same_on_every_rank(got) and M.same_on_every_rank(shared[:n])
    assert int((~clear).sum()) <= 1
    c, r = M.cos(got[clear], want[clear]), M.rel(got[clear], want[clear])
    assert c >= BOUND[0] and r < BOUND[1], (c, r)
    want = _shared_reference(x, moe, tp)
    c, r = M.cos(shared[:n], want), M.rel(shared[:n], want)
    assert c >= BOUND[0] and r < BOUND[1], ("shared", c, r)


def _check_shared_ffn(tp: int, rank: int, device) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.ergo.amd.moe import ErgoMoE
    from vllm.utils.torch_utils import set_default_torch_dtype

    vc = M.engine_config(tp, ep=False)
    vc.kernel_config.amd_kernels.enabled = True
    vc.kernel_config.amd_kernels.ergo_ffn_packed_weights = True
    prefix = "model.layers.1.feed_forward"
    with set_current_vllm_config(vc), set_default_torch_dtype(M.BF16), device:
        moe = ErgoMoE(vc, vc.model_config.hf_config, prefix=prefix)
    for name, p in moe.named_parameters():
        M._fill(f"{prefix}.{name}", p.data, rank, ep=False)
    with set_current_vllm_config(vc):
        process_weights_after_loading(moe, vc.model_config, device)
    assert moe.akr_shared is not None
    max_rows = RELU2_MLP_MAX_ROWS[L.si(tp)]
    failures = []
    for s in (1, 7, max_rows, max_rows + 1):
        g = torch.Generator(device=device).manual_seed(s)  # alike on every rank
        x = torch.randn(s, L.HIDDEN, generator=g, device=device).to(M.BF16)
        with set_current_vllm_config(vc), set_forward_context(None, vc):
            _, shared = moe(x)
        want = _shared_reference(x, moe, tp)
        assert M.same_on_every_rank(shared), s
        c, r = M.cos(shared, want), M.rel(shared, want)
        if not (c >= BOUND[0] and r < BOUND[1]):
            failures.append((s, c, r))
    assert not failures, failures


def _remote(tp: int, *checks):
    @ray.remote(num_gpus=1, max_calls=1)
    def worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
        with monkeypatch.context() as m:
            device = M.init_worker(m, tp_size, pp_size, rank, distributed_init_port)
            for check in checks:
                check(tp_size, rank, device)

    return worker


@pytest.mark.skipif(not M.on_gfx950(), reason="AITER's MXFP4 experts on gfx950")
@pytest.mark.parametrize("tp", L.SUPPORTED_TPS)
def test_tp_experts_match_the_reference(monkeypatch: pytest.MonkeyPatch, tp: int):
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    multi_process_parallel(monkeypatch, tp, 1, _remote(tp, _check_loader, _check_layer))


@pytest.mark.skipif(not M.on_gfx950(), reason="the route's kernel targets gfx950")
@pytest.mark.parametrize(
    # the TP sizes whose shared-expert shard the route has a kernel for
    "tp",
    [tp for tp in L.SUPPORTED_TPS if L.si(tp) in RELU2_MLP_MAX_ROWS],
)
def test_tp_shared_ffn_matches_the_reference(monkeypatch: pytest.MonkeyPatch, tp: int):
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    pytest.importorskip("amd_kernels")
    multi_process_parallel(monkeypatch, tp, 1, _remote(tp, _check_shared_ffn))
