# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The drafter's context projection (`CTXPROJ`) and dense MLP (`DMLP`) past the
kernels' 256 rows (CPU only, the kernels faked): a call of more rows runs as kernel
calls of at most 256 rows, the staging holds what those calls need, the results match
one call over all rows, and the set-up no longer turns the routes off for
`max_num_seqs` 128 with 4 speculative tokens. The kernels themselves are checked in
tests/kernels/models/amd/.

Run: python -m pytest tests/models/kimi_k3/akr/test_akr_draft_chunk.py
"""

import sys
import types

import pytest
import torch
from torch import nn

from vllm.models.kimi_k3.amd import akr_draft

ROWS = (1, 255, 256, 257, 512, 640)
H, NUM_AUX, INTER = 32, 5, 16  # hidden, aux states (K = 160), MLP shard width
LIMIT = 256

# the context projection kernel's tiers: (rows up to, row tiles a workgroup)
CTX_TIERS = ((16, 1), (32, 2), (48, 3), (80, 5), (128, 8), (192, 12), (240, 15))
CTX_TIERS += ((256, 16),)


def _tiles(rows: int, tiers=None) -> int:
    assert 1 <= rows <= LIMIT, rows
    if tiers is None:
        return -(-rows // 16)
    mt = next(mt for limit, mt in tiers if rows <= limit)
    return -(-rows // (16 * mt)) * mt


def _pack(x: torch.Tensor, out: torch.Tensor, tiles: int) -> None:
    """The kernels' tile layout: out [tiles, K / 32, 64, 8], lane l of a tile holds row
    16 tile + l % 16, columns 32 kstep + 8 (l // 16) .. + 8; rows past x: 0."""
    rows, k = x.shape
    full = torch.zeros(tiles * 16, k, dtype=x.dtype)
    full[:rows] = x
    t = full.view(tiles, 16, k // 32, 4, 8).permute(0, 2, 3, 1, 4)
    out.view(-1)[: out.numel()].copy_(t.reshape(-1)[: out.numel()])


def _unpack(x: torch.Tensor, rows: int) -> torch.Tensor:
    tiles, ks = x.shape[0], x.shape[1]
    t = x.reshape(tiles, ks, 4, 16, 8).permute(0, 3, 1, 2, 4)
    return t.reshape(tiles * 16, ks * 32)[:rows]


def test_row_chunks():
    expect = {
        1: [(0, 1)],
        255: [(0, 255)],
        256: [(0, 256)],
        257: [(0, 256), (256, 257)],
        512: [(0, 256), (256, 512)],
        640: [(0, 256), (256, 512), (512, 640)],
    }
    for rows in ROWS:
        assert akr_draft.row_chunks(rows, LIMIT) == expect[rows]
    assert akr_draft.row_chunks(0, LIMIT) == []


# ------------------------------------------------------------------ dense MLP
class _DenseLib:
    """`bf16_dense_mlp_common` faked: a row-wise MLP on the unpacked rows."""

    def __init__(self, gu: torch.Tensor, dn: torch.Tensor):
        self.gu, self.dn = gu, dn
        self.calls: list[tuple[int, int, int]] = []  # rows, x_packed ptr, out ptr

    def available(self):
        return True

    def bf16_dense_mlp_shapes(self):
        return frozenset({tuple(self.dn.shape)})

    def dense_mlp_packed_tiles(self, rows, *, down):
        return _tiles(rows)

    def dense_mlp_pack_gate_up(self, w):
        return w.clone()

    def dense_mlp_pack_down(self, w):
        return w.clone()

    def dense_mlp_workspace_unsupported_reason(self, device, **kw):
        return None

    def dense_mlp_workspace(self, device, **kw):
        return object()

    def bf16_dense_mlp_unsupported_reason(self, ws, x, gu, dn, rows, out=None):
        return None if 1 <= rows <= LIMIT else f"{rows} rows"

    def bf16_dense_mlp(self, ws, x_packed, gate_up, down, rows, out=None):
        assert 1 <= rows <= LIMIT
        assert x_packed.shape[0] == _tiles(rows)
        assert out is not None and out.shape == (rows, down.shape[0])
        assert out.is_contiguous()
        self.calls.append((rows, x_packed.data_ptr(), out.data_ptr()))
        out.copy_(_mlp_ref(_unpack(x_packed, rows), gate_up, down))
        return out


def _mlp_ref(x, gu, dn):
    h = x.float() @ gu.float().t()
    act = (torch.nn.functional.silu(h[:, :INTER]) * h[:, INTER:]).to(torch.bfloat16)
    return (act.float() @ dn.float().t()).to(torch.bfloat16)


class SiluAndMul(nn.Module):  # the name `_mlp_reason` checks
    pass


def _mlp_module(gu, dn):
    mlp = nn.Module()
    mlp.gate_up_proj = types.SimpleNamespace(weight=nn.Parameter(gu.clone()), bias=None)
    mlp.down_proj = types.SimpleNamespace(
        weight=nn.Parameter(dn.clone()), bias=None, reduce_results=False, tp_size=1
    )
    mlp.act_fn = SiluAndMul()
    return mlp


@pytest.fixture
def dense(monkeypatch):
    g = torch.Generator().manual_seed(3)
    gu = (torch.randn(2 * INTER, H, generator=g) * 0.1).to(torch.bfloat16)
    dn = (torch.randn(H, INTER, generator=g) * 0.1).to(torch.bfloat16)
    lib = _DenseLib(gu, dn)
    monkeypatch.setattr(akr_draft, "_dense", lambda: lib)
    ops = types.ModuleType("vllm.models.kimi_k3.amd.akr_draft_ops")

    def pack_tiles(x, out, tiles):
        assert x.is_contiguous() and tiles * 16 >= x.shape[0]
        _pack(x, out[: tiles * (x.shape[1] // 32) * 512], tiles)
        return out

    ops.pack_tiles = pack_tiles
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(akr_draft, "_MLPS", {})
    return lib, gu, dn


@pytest.mark.parametrize("rows", ROWS)
def test_dense_mlp_chunks(dense, rows):
    """Calls of at most 256 rows, all on the one 256-row staging, each writing its own
    rows of one output; the result is the row-wise MLP of every row (one call for
    <= 256 rows, so the same as before)."""
    lib, gu, dn = dense
    stage = torch.zeros(akr_draft._x_numel(dn, LIMIT), dtype=torch.bfloat16)
    m = akr_draft._Mlp(_mlp_module(gu, dn), object(), stage)
    x = torch.randn(rows, H).to(torch.bfloat16)
    out = m(x)
    chunks = akr_draft.row_chunks(rows, LIMIT)
    assert [c[0] for c in lib.calls] == [e - s for s, e in chunks]
    assert {c[1] for c in lib.calls} == {stage.data_ptr()}
    row_bytes = H * out.element_size()
    assert [c[2] for c in lib.calls] == [
        out.data_ptr() + s * row_bytes for s, _ in chunks
    ]
    assert out.shape == (rows, H) and out.dtype == torch.bfloat16
    assert torch.equal(out, _mlp_ref(x, gu, dn))
    # the calls are fixed by the row count (what a captured size records)
    first = list(lib.calls)
    lib.calls.clear()
    assert torch.equal(m(x), out)
    assert [c[0] for c in lib.calls] == [c[0] for c in first]


def _mlp_model(gu, dn, layers: int = 2):
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList()
    for _ in range(layers):
        layer = nn.Module()
        layer.mlp = _mlp_module(gu, dn)
        model.model.layers.append(layer)
    return model


def test_dense_mlp_setup_takes_mns128_nst4(dense):
    """`max_num_seqs` 128, 4 speculative tokens: 512 draft rows a step. The set-up
    used to refuse (`mns * k > 256`); now every layer takes the kernel and a 512-row
    call runs as two 256-row calls through the op."""
    lib, gu, dn = dense
    model = _mlp_model(gu, dn)
    spec = types.SimpleNamespace(
        max_num_reqs=128, num_speculative_steps=4, device=torch.device("cpu")
    )
    assert akr_draft._mlp_reason(spec, model) is None
    spec.num_query_per_req = 5  # a fill-in block: 640 rows
    assert akr_draft._mlp_reason(spec, model) is None
    assert akr_draft._install_mlp(spec, model) == 2
    assert all(
        isinstance(layer.mlp, akr_draft.AkrDenseMlp) for layer in model.model.layers
    )
    lib.calls.clear()
    x = torch.randn(512, H).to(torch.bfloat16)
    key = model.model.layers[1].mlp.key
    out = akr_draft._dense_mlp_op(x, key)
    assert [c[0] for c in lib.calls] == [256, 256]
    assert torch.equal(out, _mlp_ref(x, gu, dn))


# ------------------------------------------------------------------ context proj
class _GemmLib:
    """`bf16_common`'s linear gather faked: the tier table of the real kernel, the
    packed tiles, and a row-wise projection + RMSNorm on the unpacked rows."""

    def __init__(self):
        self.packs: list[tuple[int, int]] = []  # rows, stage ptr
        self.gathers: list[tuple[int, int, int]] = []  # rows, x ptr, out ptr

    def linear_gather_pack_weight(self, w):
        return w.clone()

    def linear_gather_comm(self, rank, group, device, *, n_shard, k):
        return types.SimpleNamespace(close=lambda: None)

    def linear_gather_packed_tiles(self, rows, *, w_packed):
        return _tiles(rows, CTX_TIERS)

    def _numel(self, rows, k):
        return _tiles(rows, CTX_TIERS) * (k // 32) * 512

    def linear_gather_pack_aux(self, aux, out, rows, *, w_packed):
        k = w_packed.shape[1]
        assert 1 <= rows <= LIMIT and out.numel() == self._numel(rows, k)
        assert all(h.shape[0] >= rows for h in aux)
        self.packs.append((rows, out.data_ptr()))
        x = torch.cat([h[:rows] for h in aux], dim=-1)
        _pack(x, out, _tiles(rows, CTX_TIERS))

    def bf16_linear_gather(self, comm, x, w_packed, norm_weight, rows, eps, out):
        k = w_packed.shape[1]
        assert 1 <= rows <= LIMIT and x.numel() == self._numel(rows, k)
        assert out.shape == (rows, w_packed.shape[0]) and out.is_contiguous()
        self.gathers.append((rows, x.data_ptr(), out.data_ptr()))
        out.copy_(_ctx_ref(_unpack(x, rows), w_packed, norm_weight, eps))

    def linear_gather_pack_aux_unsupported_reason(self, aux, out, rows, *, w_packed):
        return None if 1 <= rows <= LIMIT else f"{rows} rows"

    def bf16_linear_gather_unsupported_reason(self, comm, x, w, nw, rows, eps, out):
        return None if 1 <= rows <= LIMIT else f"{rows} rows"


def _ctx_ref(x, w, nw, eps=1e-5):
    y = (x.float() @ w.float().t()).to(torch.bfloat16).float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * nw.float()
    return y.to(torch.bfloat16)


def _ctx_model():
    from vllm.model_executor.layers.linear import ReplicatedLinear

    proj = ReplicatedLinear.__new__(ReplicatedLinear)
    nn.Module.__init__(proj)
    g = torch.Generator().manual_seed(5)
    w = (torch.randn(H, NUM_AUX * H, generator=g) * 0.05).to(torch.bfloat16)
    proj.weight = nn.Parameter(w, requires_grad=False)
    proj.bias = None
    norm = types.SimpleNamespace(
        weight=torch.rand(H, generator=g).to(torch.bfloat16) + 0.5,
        variance_epsilon=1e-5,
    )
    m = nn.Module()
    m.context_proj = proj  # the preview's layout: its combine norms
    m.context_norm = norm
    model = nn.Module()
    model.model = m
    return model


@pytest.fixture
def gemm(monkeypatch):
    lib = _GemmLib()
    monkeypatch.setattr(akr_draft, "_gemm", lambda: lib)
    group = types.SimpleNamespace(rank_in_group=0, world_size=1, cpu_group=None)
    monkeypatch.setattr(akr_draft.akr_nonlayer, "tp_group", lambda: group)
    return lib


def _aux(rows: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(rows, H, generator=g).to(torch.bfloat16) for _ in range(5)]


@pytest.mark.parametrize("graph_rows", ROWS)
def test_context_graph_staging_and_chunks(gemm, graph_rows):
    """The graph staging holds one 256-row slot per call of the largest graph (the
    old size for <= 256 rows); every captured size below it packs and projects in
    calls of <= 256 rows, call c on slot c, and matches one projection of all rows."""
    model = _ctx_model()
    ctx = akr_draft.ContextProj(model, torch.device("cpu"), graph_rows)
    k = NUM_AUX * H
    numel = [gemm._numel(r, k) for r in range(1, LIMIT + 1)]
    calls = akr_draft.row_chunks(graph_rows, LIMIT)
    last = calls[-1][1] - calls[-1][0]
    assert ctx.graph_stage.numel() == (len(calls) - 1) * max(numel) + max(numel[:last])
    if graph_rows <= LIMIT:  # unchanged for the configurations that fit
        assert ctx.graph_stage.numel() == max(numel[:graph_rows])
    assert ctx.tmp_stage.numel() == gemm._numel(LIMIT, k)
    w, nw = ctx.w_packed, ctx.norm_weight
    base = ctx.graph_stage.data_ptr()
    elt = ctx.graph_stage.element_size()
    sizes = sorted({1, 16, 255, 256, 257, 300, 511, 512, 600, 640, graph_rows})
    for rows in [r for r in sizes if r <= graph_rows]:
        gemm.packs.clear()
        gemm.gathers.clear()
        aux = _aux(rows + 3, seed=rows)
        out = torch.zeros(rows, H, dtype=torch.bfloat16)
        ctx.pack_graph(aux, rows)
        ctx.combine_graph(rows, out)
        chunks = akr_draft.row_chunks(rows, LIMIT)
        slots = [base + c * ctx._slot * elt for c in range(len(chunks))]
        assert gemm.packs == [(e - s, p) for (s, e), p in zip(chunks, slots)]
        row_bytes = H * out.element_size()
        assert gemm.gathers == [
            (e - s, p, out.data_ptr() + s * row_bytes)
            for (s, e), p in zip(chunks, slots)
        ]
        x = torch.cat([h[:rows] for h in aux], dim=-1)
        assert torch.equal(out, _ctx_ref(x, w, nw))


def test_context_graph_packs_fewer_rows_than_it_projects(gemm):
    """A step with fewer target rows than the graph's context rows packs only its rows
    (the rest keep their previous content); the projected rows it has are exact."""
    ctx = akr_draft.ContextProj(_ctx_model(), torch.device("cpu"), 640)
    aux = _aux(300, seed=1)
    out = torch.zeros(640, H, dtype=torch.bfloat16)
    ctx.pack_graph(aux, 300)
    assert [p[0] for p in gemm.packs] == [256, 44]
    ctx.combine_graph(640, out)
    assert [g[0] for g in gemm.gathers] == [256, 256, 128]
    x = torch.cat(aux, dim=-1)
    assert torch.equal(out[:300], _ctx_ref(x, ctx.w_packed, ctx.norm_weight))
    assert bool(out.isfinite().all())


@pytest.mark.parametrize("rows", ROWS)
def test_context_eager_chunks(gemm, rows):
    """The prefill path (`combine_rows`): the same 256-row calls on the one eager
    staging, from any start row."""
    ctx = akr_draft.ContextProj(_ctx_model(), torch.device("cpu"), 16)
    aux = _aux(rows + 7, seed=2)
    out = torch.zeros(rows, H, dtype=torch.bfloat16)
    akr_draft.combine_rows(ctx, aux, 7, 7 + rows, out)
    assert [g[0] for g in gemm.gathers] == [
        e - s for s, e in akr_draft.row_chunks(rows, LIMIT)
    ]
    assert {p[1] for p in gemm.packs} == {ctx.tmp_stage.data_ptr()}
    x = torch.cat([h[7 : 7 + rows] for h in aux], dim=-1)
    assert torch.equal(out, _ctx_ref(x, ctx.w_packed, ctx.norm_weight))


def test_context_setup_takes_mns128_nst4(gemm):
    """`max_num_seqs` 128, 4 speculative tokens: 640 graph context rows. The set-up
    used to refuse (`mns * (k + 1) > 256`); now the route builds, with a staging of
    two 256-row slots and one slot for the last 128 rows."""
    model = _ctx_model()
    spec = types.SimpleNamespace(
        max_num_reqs=128,
        num_speculative_steps=4,
        device=torch.device("cpu"),
        _aux_staging=torch.zeros(640, NUM_AUX * H, dtype=torch.bfloat16),
        _num_graph_context_tokens=lambda n: n * 5,
    )
    assert akr_draft._ctx_reason(spec, model) is None
    gemm.linear_gather_comm_unsupported_reason = lambda *a, **k: None
    ctx = akr_draft._context_proj(spec, model)
    assert ctx is not None
    assert ctx.graph_stage.numel() == 2 * ctx._slot + ctx._max_numel(128)
    assert ctx._max_numel(128) < ctx._slot
