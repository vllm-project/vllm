# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Op-level tests of the fused FFN launch (TP=1 builds unless noted) against
vLLM's and AITER's native ops, with MXFP4 weights from vLLM's real post-load
path: stage parity, routing ties, padding, residency, graph replay, fail-stop
sites, epoch reset, the gfx950 hand-off ISA, and the hand-off stresses (one-GPU
cross-XCD; TP4 over XGMI, optional)."""

import glob
import os
import shutil
import subprocess
import tempfile
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)

from vllm.models.minimax_m3.amd.specialized_decode.runtime.guards import (  # noqa: E402
    launch_arch,
)

ARCH = launch_arch()
if ARCH is None:
    pytest.skip("gfx950, or gfx942 on MI300X, only", allow_module_level=True)
GFX942 = ARCH == "gfx942"

import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from aiter.ops.flydsl.kernels import buffer_ops as bo  # noqa: E402
from flydsl.expr import range_constexpr  # noqa: E402
from flydsl.expr.typing import T  # noqa: E402

from tests.models.minimax_m3.amd_specialized_decode import (  # noqa: E402
    _xcd_stress as xs,
)
from tests.models.minimax_m3.amd_specialized_decode._reference import (  # noqa: E402
    dequant_mxfp4,
    reference_experts,
)
from vllm.models.deepseek_v41.amd.mono.common.ops import rsrc  # noqa: E402
from vllm.models.minimax_m3.amd.ops.gemma_rmsnorm import (  # noqa: E402
    gemma_fused_add_rmsnorm,
)
from vllm.models.minimax_m3.amd.specialized_decode.mono import (  # noqa: E402
    a16w4,
    ffn,
    sync,
)
from vllm.models.minimax_m3.amd.specialized_decode.mono.residency import (  # noqa: E402
    code_object,
)
from vllm.models.minimax_m3.amd.specialized_decode.mono.runner import (  # noqa: E402
    FfnRunner,
    _writable_flydsl_cache,
)

E = ffn.EXPERTS + 1
H, INTER = ffn.HIDDEN, ffn.INTER
SHORT_WAIT = 10_000_000  # 100 ms of the 100 MHz clock


def _metrics(got, want):
    got, want = got.float().flatten(), want.float().flatten()
    cos = torch.nn.functional.cosine_similarity(got, want, dim=0).item()
    rel = ((got - want).norm() / want.norm()).item()
    return cos, rel


@pytest.fixture(scope="module")
def weights():
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
    )

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)

    def codes(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device=dev, generator=g)

    def scales(*shape):
        # e8m0 codes around 2^-7: gate/up pre-activations of a few units
        return torch.randint(
            119, 123, shape, dtype=torch.uint8, device=dev, generator=g
        )

    def param(t):
        return torch.nn.Parameter(t.clone(), requires_grad=False)

    raw = SimpleNamespace(
        w13=codes(E, 2 * INTER, H // 2),
        w2=codes(E, H, INTER // 2),
        s13=scales(E, 2 * INTER, H // 32),
        s2=scales(E, H, INTER // 32),
    )
    if GFX942:
        # the launch reads the copy the runtime makes of these raw tensors
        from vllm.models.minimax_m3.amd.specialized_decode.runtime.weights import (
            gfx942_expert_copy,
        )

        copy = gfx942_expert_copy(raw.w13, raw.s13, raw.w2, raw.s2)
        w13, w2, s13, s2 = copy.w13, copy.w2, copy.s13, copy.s2
    else:
        w13, w2, s13, s2, _, _ = convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
            layer=torch.nn.Module(),
            w13_weight=param(raw.w13),
            w2_weight=param(raw.w2),
            w13_weight_scale=param(raw.s13),
            w2_weight_scale=param(raw.s2),
        )
    return SimpleNamespace(
        raw=raw,
        w13=w13,
        w2=w2,
        s13=s13,
        s2=s2,
        post_norm=torch.randn(H, device=dev, generator=g).mul(0.1).bfloat16(),
        router=torch.randn(ffn.EXPERTS, H, device=dev, generator=g).mul(0.02),
        router_bias=torch.randn(ffn.EXPERTS, device=dev, generator=g).mul(0.01),
    )


def _native_route(logits, bias):
    from aiter import biased_grouped_topk

    s = logits.shape[0]
    ids = torch.empty(s, ffn.TOPK, dtype=torch.int32, device=logits.device)
    wts = torch.empty(s, ffn.TOPK, dtype=torch.float32, device=logits.device)
    biased_grouped_topk(logits, bias, wts, ids, 1, 1, True, ffn.ROUTED_SCALE)
    return ids, wts


def _clear_choices(logits, bias, margin):
    """Rows whose 4th and 5th biased scores differ by more than `margin`."""
    top = (logits.sigmoid() + bias).topk(ffn.TOPK + 1, dim=-1).values
    return (top[:, ffn.TOPK - 1] - top[:, ffn.TOPK]) > margin


def _pairs(region, n):
    return region[: n * 8].view(torch.int32).view(n, 2)[:, 0].contiguous()


class _TestFfnRunner(FfnRunner):
    peer_bufs: list[torch.Tensor]


def _runner(weights, s, tp=1, widths=None, **build):
    dev = torch.device("cuda")
    bufs = [torch.zeros(ffn.peer_bytes(tp), dtype=torch.uint8, device=dev)]
    bufs += [torch.zeros_like(bufs[0]) for _ in range(tp - 1)]
    peers = torch.tensor([b.data_ptr() for b in bufs], dtype=torch.int64, device=dev)
    runner = _TestFfnRunner(
        tp, 0, bufs[0].data_ptr(), peers, dev, widths or (s,), **build
    )
    runner.warm(weights)
    runner.peer_bufs = bufs
    return runner


def _error(buf):
    return buf[: 4 * ffn.ERROR_WORDS].view(torch.int32).tolist()


def _inputs(s, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    part = torch.randn(s, H, device="cuda", generator=g).bfloat16()
    residual = torch.randn(s, H, device="cuda", generator=g).mul(4).bfloat16()
    return part, residual


def _slots(s):
    return torch.arange(s, dtype=torch.int64, device="cuda")


def _run(weights, s, seed=1, inputs=None, slots=None):
    part, residual = _inputs(s, seed) if inputs is None else inputs
    runner = _runner(weights, s)
    out, res_out = runner(
        part, residual, weights, _slots(s) if slots is None else slots
    )
    torch.accelerator.synchronize()
    assert _error(runner.peer_bufs[0])[0] == 0
    x = runner.region(s, "xn")[: s * H * 2].view(torch.bfloat16).view(s, H)
    parts = _pairs(runner.region(s, "logit"), s * ffn.EXPERTS * ffn.ROUTER_PARTS)
    parts = parts.view(torch.float32).view(s, ffn.EXPERTS, ffn.ROUTER_PARTS)
    route = _pairs(runner.region(s, "route"), s * 2 * ffn.TOPK).view(s, 2 * ffn.TOPK)
    return SimpleNamespace(
        part=part,
        residual=residual,
        out=out,
        res_out=res_out,
        x=x,
        logits=parts.sum(-1),
        ids=route[:, : ffn.TOPK].contiguous(),
        wts=route[:, ffn.TOPK :].contiguous().view(torch.float32),
    )


@pytest.mark.parametrize("s", [1, 3, 16])
def test_ffn_stages_match_native(weights, s):
    """Seam residual (exact), Gemma norm, FP32 router, top-4 and the shared +
    routed A16W4 experts, each against its native op or an FP32 reference."""
    r = _run(weights, s)
    want_x, want_res = gemma_fused_add_rmsnorm(
        r.part, r.residual, weights.post_norm, ffn.EPS
    )
    torch.testing.assert_close(r.res_out, want_res, rtol=0, atol=0)
    cos, rel = _metrics(r.x, want_x)
    assert cos > 0.99999 and rel < 4e-3

    want_logits = r.x.float() @ weights.router.T
    torch.testing.assert_close(r.logits, want_logits, rtol=1e-4, atol=1e-4)

    ids, wts = _native_route(r.logits, weights.router_bias)
    clear = _clear_choices(r.logits, weights.router_bias, 1e-4)
    assert clear.any()
    got_ids, order = r.ids.sort(-1)
    want_ids, want_order = ids.sort(-1)
    assert torch.equal(got_ids[clear], want_ids[clear])
    torch.testing.assert_close(
        r.wts.gather(1, order)[clear],
        wts.gather(1, want_order)[clear],
        rtol=1e-5,
        atol=1e-6,
    )

    shared = torch.full((s, 1), ffn.SHARED, dtype=torch.int32, device=r.x.device)
    all_ids = torch.cat([r.ids, shared], 1)
    all_wts = torch.cat([r.wts, torch.ones_like(r.wts[:, :1])], 1)
    cos, rel = _metrics(r.out, reference_experts(r.x, weights.raw, all_ids, all_wts))
    assert cos > 0.9999 and rel < 1e-2


def test_route_ties_and_near_ties(weights):
    """Experts 0 and 1 share a router row and bias: an exact 4th-place tie,
    which the kernel gives to the lower expert. Elsewhere the selection matches
    AITER's on native FP32 logits wherever the 4th/5th margin exceeds the
    logits' measured difference times the maximal sigmoid slope, twice."""
    w = SimpleNamespace(**vars(weights))
    w.router = weights.router.clone()
    w.router_bias = weights.router_bias.clone()
    w.router[1] = w.router[0]
    w.router_bias[:2] = 0.5
    w.router_bias[[10, 11, 12]] = 2.0
    w.router_bias[2:10] = -1.0
    w.router_bias[13:] = -1.0
    r = _run(w, 16)
    assert (r.ids[:, :3].sort(-1).values == torch.tensor([10, 11, 12]).cuda()).all()
    assert (r.ids[:, 3] == 0).all()

    r = _run(weights, 16, seed=3)
    logits = r.x.float() @ weights.router.T
    bound = (r.logits - logits).abs().max().item() * 0.25 * 2
    ids, _ = _native_route(logits, weights.router_bias)
    clear = _clear_choices(logits, weights.router_bias, bound)
    assert clear.float().mean() > 0.5
    assert torch.equal(r.ids.sort(-1).values[clear], ids.sort(-1).values[clear])


def test_padded_rows_are_inert(weights):
    """Rows whose slot is -1 (graph padding) hold NaN: the real rows match a
    launch without them bit for bit, the padded rows pick no expert and return
    zeros; an all-padded launch completes."""
    real, pad = 3, 5
    part, residual = _inputs(real)
    nan = torch.full((pad, H), float("nan"), device="cuda").bfloat16()
    slots = torch.tensor([7, 9, 11] + [-1] * pad, dtype=torch.int64, device="cuda")
    padded = _run(
        weights,
        real + pad,
        inputs=(torch.cat([part, nan]), torch.cat([residual, nan])),
        slots=slots,
    )
    alone = _run(weights, real, inputs=(part, residual))
    assert torch.equal(padded.out[:real], alone.out)
    assert torch.equal(padded.res_out[:real], alone.res_out)
    assert torch.equal(padded.ids[:real], alone.ids)
    assert (padded.ids[real:] == -1).all() and (padded.out[real:] == 0).all()

    r = _run(weights, 4, slots=torch.full((4,), -1, dtype=torch.int64, device="cuda"))
    assert (r.ids == -1).all() and (r.out == 0).all()


def test_every_width_is_resident(weights):
    """The driver's occupancy of every production (TP4) build: one 512-thread
    CTA per CU on each of the 256 CUs."""
    dev = torch.device("cuda")
    peer = torch.zeros(ffn.peer_bytes(4), dtype=torch.uint8, device=dev)
    peers = torch.tensor([peer.data_ptr()] * 4, dtype=torch.int64, device=dev)
    runner = FfnRunner(4, 0, peer.data_ptr(), peers, dev)
    cus = current_platform.num_compute_units(torch.accelerator.current_device_index())
    runner.warm(weights, compute_units=cus)
    assert sorted(runner.residency) == list(range(1, ffn.MAX_TOKENS + 1))
    assert all(n * cus >= ffn.BLOCKS for n in runner.residency.values())


def test_graph_replay_is_bit_stable(weights):
    """Widths captured once and replayed 300 rounds in alternation: each replay
    matches an eager launch bit for bit, also after the persistent slot buffer
    marks a different set of rows as padding."""
    widths = (1, 4, 16)
    runner = _runner(weights, 1, widths=widths)
    inputs = {s: _inputs(s, seed=s) for s in widths}
    slots = {s: _slots(s) for s in widths}

    def eager(s):
        out, res = runner(*inputs[s], weights, slots[s])
        return out.clone(), res.clone()

    graphs, outs = {}, {}
    for s in widths:
        eager(s)
        graphs[s] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[s]):
            outs[s] = runner(*inputs[s], weights, slots[s])
    refs = {s: eager(s) for s in widths}
    for _ in range(300):
        for s in widths:
            graphs[s].replay()
        for s in widths:
            assert torch.equal(outs[s][0], refs[s][0])
            assert torch.equal(outs[s][1], refs[s][1])

    for s in widths[1:]:
        slots[s][s // 2 :] = -1
        ref = eager(s)
        graphs[s].replay()
        assert torch.equal(outs[s][0], ref[0])
        assert (outs[s][0][s // 2 :] == 0).all()
    torch.accelerator.synchronize()
    assert _error(runner.peer_bufs[0])[0] == 0
    assert runner.epoch[0].item() > 300 * len(widths)


@pytest.mark.parametrize(
    "build, arm, final, want",
    [
        ({}, None, True, [0, 0, 0, 0]),
        ({"tp": 2}, None, False, [1, 0, 0, None]),
        ({"drop_mark": 7}, None, False, [1, 0, 0, ffn.SITE_EPOCH]),
        ({}, "inject", True, [1, 0, 0, ffn.SITE_INJECT]),
        ({}, "wrap", False, [1, 0, None, ffn.SITE_WRAP]),
    ],
    ids=["handshake", "missing_peer", "missing_epoch_mark", "late_fault", "wrap"],
)
def test_fail_stop_sites(weights, build, arm, final, want):
    """Every bounded wait and backstop sets the sticky error word [failed,
    rank, epoch, site] on every rank and the launch still completes; a clean
    step-end handshake sets nothing. A missing epoch mark does not advance the
    epoch."""
    runner = _runner(weights, 1, wait_ticks=SHORT_WAIT, **build)
    if arm == "inject":
        runner.inject.copy_(torch.tensor([1, 100_000], dtype=torch.int32))
    if arm == "wrap":
        runner.epoch[0] = ffn.EPOCH_LIMIT
    runner(*_inputs(1), weights, _slots(1), final=final)
    torch.accelerator.synchronize()
    for buf in runner.peer_bufs:
        got = _error(buf)
        assert [g if w is not None else None for g, w in zip(got, want)] == want
        # stages that start waiting together race to report their site
        assert got[3] > 0 or not got[0]
    if "drop_mark" in build:
        assert runner.epoch[0].item() == 0


def _reset_executor(runner, monkeypatch, agree):
    """A TP1 FfnExecutor over `runner` that resets every 3 output steps, its
    TP agreement `agree`."""
    from vllm.models.minimax_m3.amd.specialized_decode.runtime import executor as ex

    monkeypatch.setattr(ex, "tp_agree", agree)
    executor = object.__new__(ex.FfnExecutor)
    executor.rank, executor.runner, executor.resets = 0, runner, 0
    executor.peer = SimpleNamespace(bytes=runner.peer_bufs[0], addresses=runner.peers)
    executor._layers = dict.fromkeys(range(3, 60))
    executor.outputs, executor._since_reset = 0, 0
    executor._reset_launches = 3 * len(executor._layers)
    executor._epoch_event = None
    executor._epoch_host = torch.zeros(1, dtype=torch.int32)
    return executor


def _broken(*_):
    raise RuntimeError("injected")


@pytest.mark.parametrize(
    "where, msg, marked",
    [
        ("clear", r"\(clear\) failed on this TP rank", True),
        ("agreement", r"\(drain\) failed on this TP rank", True),
        ("peer", r"\(drain\) failed on another TP rank", False),
    ],
)
def test_failed_epoch_reset_fails_every_rank(weights, monkeypatch, where, msg, marked):
    """A reset phase failing here (a clear or an agreement that raises) or on
    another rank raises on this rank and does not resume; the failing rank
    marks every rank's error word."""
    runner = _runner(weights, 1)
    runner(*_inputs(1), weights, _slots(1))
    torch.accelerator.synchronize()
    agree = {"agreement": _broken, "peer": lambda ok: False}.get(where, lambda ok: ok)
    executor = _reset_executor(runner, monkeypatch, agree)
    if where == "clear":
        monkeypatch.setattr(runner, "reset", _broken)
    epoch = runner.epoch[0].item()
    executor.output_step()
    executor.output_step()
    with pytest.raises(RuntimeError, match=msg):
        executor.output_step()
    torch.accelerator.synchronize()
    assert executor.resets == 0 and executor._since_reset == 3
    assert runner.epoch[0].item() == epoch
    assert _error(runner.peer_bufs[0]) == ([1, 0, -1, 0] if marked else [0] * 4)


def test_forced_epoch_reset_clears_and_resumes(weights, monkeypatch):
    """The executor's step hook resets every region and the epoch once the
    launches since the last reset reach its bound; launches then resume from
    tag one with the same results, the error word kept."""
    runner = _runner(weights, 2)
    inputs = _inputs(2)
    before = runner(*inputs, weights, _slots(2))[0].clone()
    executor = _reset_executor(runner, monkeypatch, lambda ok: ok)
    runner.peer_bufs[0][4] = 7  # an error-word field the reset must keep
    for _ in range(3):
        runner(*inputs, weights, _slots(2))
        executor.output_step()
    torch.accelerator.synchronize()
    assert executor.resets == 1 and runner.epoch[0].item() == 0
    assert runner.peer_bufs[0][4].item() == 7
    assert not runner.peer_bufs[0][4 * ffn.ERROR_WORDS :].any()
    assert not any(buf.any() for buf in runner.scratch.values())
    runner.peer_bufs[0][4] = 0
    after = runner(*inputs, weights, _slots(2))[0]
    torch.accelerator.synchronize()
    assert torch.equal(before, after) and _error(runner.peer_bufs[0])[0] == 0


OBJDUMP = shutil.which("llvm-objdump") or next(
    iter(
        glob.glob(
            "/usr/local/lib/python3.12/dist-packages/_rocm_sdk_*/lib/llvm/bin/llvm-objdump"
        )
    ),
    None,
)


def _disassemble(compiled):
    """The linked code object's instructions, each split into words."""
    if OBJDUMP is None:
        pytest.skip("needs llvm-objdump")
    assert OBJDUMP is not None
    elf = Path(tempfile.mkdtemp()) / "kernel.elf"
    elf.write_bytes(code_object(compiled._keepalive._ir_text))
    isa = subprocess.run(
        [OBJDUMP, "-d", f"--mcpu={ARCH}", str(elf)], capture_output=True, text=True
    ).stdout
    ops = [line.split("//")[0].split() for line in isa.splitlines() if "\t" in line]
    return [op for op in ops if op]


def test_isa_encodes_the_handoff_contract(weights):
    """The linked TP4 S=1 kernel has the shapes `mono/sync.py` argues from:
    every system-scope access one aligned 64-bit pair or the 32-bit error
    word; no buffer op carries cache bits; every global access (only hand-offs
    use them) carries `sc1`, alone for agent scope, and every agent store /
    load form `mono/sync.py` uses is lowered that way; the handshake's
    system release is a write-back then a drain, its acquire a drain then an
    invalidate, and (performance policy) no other L2 maintenance remains."""
    dev = torch.device("cuda")
    peer = torch.zeros(ffn.peer_bytes(4), dtype=torch.uint8, device=dev)
    peers = torch.tensor([peer.data_ptr()] * 4, dtype=torch.int64, device=dev)
    runner = FfnRunner(4, 0, peer.data_ptr(), peers, dev, (1,))
    runner.warm(weights)
    ops = _disassemble(runner._compiled[1])

    system = [op[0] for op in ops if "sc0" in op and "sc1" in op]
    assert {o for o in system if "store" in o} == {"global_store_dwordx2"}
    assert {o for o in system if "load" in o} <= {
        "global_load_dwordx2",
        "global_load_dword",
    }
    data = [op for op in ops if op[0].startswith(("buffer_load", "buffer_store"))]
    assert data and not [op for op in data if "sc0" in op or "sc1" in op]

    accesses = [op for op in ops if op[0].startswith(("global_load", "global_store"))]
    assert accesses and all("sc1" in op for op in accesses)
    assert {
        "global_store_dword",
        "global_store_dwordx2",
        "global_store_short",
        "global_load_dword",
        "global_load_dwordx2",
        "global_load_dwordx4",
    } <= {op[0] for op in accesses if "sc0" not in op}

    for i, op in enumerate(ops):
        if op[0] == "buffer_wbl2":
            assert ops[i + 1][:2] == ["s_waitcnt", "vmcnt(0)"]
        if op[0] == "buffer_inv":
            assert ops[i - 1][0] == "s_waitcnt" and "vmcnt(0)" in ops[i - 1][1]
    kinds = {" ".join(op) for op in ops if op[0] in ("buffer_wbl2", "buffer_inv")}
    assert kinds == {"buffer_wbl2 sc0 sc1", "buffer_inv sc0 sc1"}


_STREAM = fx.Stream(None)


@flyc.kernel(name="handoff_probe", known_block_size=[64, 1, 1])
def _handoff_probe(data: fx.Int64, pair: fx.Int64, out: fx.Int64, v: fx.Int32):
    tid = fx.Int32(fx.thread_idx.x)
    at = data + fx.Int64(tid) * 64
    sync.store_dev(at, 0, [v])
    sync.store_dev(at, 2, [v, tid])
    sync.store16(at + 16, 0, fx.Float32(v).to(fx.BFloat16), "agent")
    sync.sync_release("agent")
    sync.store64(pair, tid, sync.pack(v, tid), "agent")
    got = sync.load64(pair, 63 - tid, "agent")
    sync.sync_acquire("agent")
    back = data + fx.Int64(63 - tid) * 64
    a = sync.load_dev(back, 0)
    b = sync.load_dev(back, 2, 2)
    c = sync.load_dev(back, 4, 4)
    sync.store32(out, tid, a + b[1] + c[3] + fx.Int32(got), "agent")


@flyc.jit
def _launch_handoff_probe(
    data: fx.Int64,
    pair: fx.Int64,
    out: fx.Int64,
    v: fx.Int32,
    stream: fx.Stream = _STREAM,
):
    _handoff_probe(data, pair, out, v).launch(grid=(1,), block=(64,), stream=stream)


def test_isa_orders_handoff_data_around_av_none_fences():
    """The agent `av none` release / acquire on gfx950: a completion wait,
    not an L2 write-back / invalidate, between the data stores and the pair
    store, and between the pair load and the data loads (the data's addresses
    do not depend on the pair, so only the acquire orders them)."""
    buf = torch.zeros(1 << 14, dtype=torch.uint8, device="cuda")
    base = buf.data_ptr()
    stream = torch.cuda.current_stream()
    ops = _disassemble(
        flyc.compile(_launch_handoff_probe, base, base + 8192, base + 12288, 7, stream)
    )
    stores = [i for i, op in enumerate(ops) if op[0].startswith("global_store")]
    loads = [i for i, op in enumerate(ops) if op[0].startswith("global_load")]
    assert all("sc1" in ops[i] and "sc0" not in ops[i] for i in stores + loads)
    *data_stores, pair_store, _out = stores
    pair_load, *data_loads = loads
    assert ops[pair_store][0] == "global_store_dwordx2"
    assert ops[pair_load][0] == "global_load_dwordx2"
    assert {ops[i][0] for i in data_loads} == {
        "global_load_dword",
        "global_load_dwordx2",
        "global_load_dwordx4",
    }

    def drained(lo, hi):
        return any(
            ops[i][0] == "s_waitcnt" and "vmcnt(0)" in ops[i][1] for i in range(lo, hi)
        )

    assert max(data_stores) < pair_store < pair_load < min(data_loads)
    assert drained(max(data_stores) + 1, pair_store)
    assert drained(pair_load + 1, min(data_loads))
    assert not [op for op in ops if op[0] in ("buffer_wbl2", "buffer_inv")]


gfx942_only = pytest.mark.skipif(not GFX942, reason="gfx942's FP4 conversion and copy")


@gfx942_only
def test_gfx942_copy_is_the_gfx950_layout(weights):
    """The copy the gfx942 launch reads is gfx950's post-load layout of the
    same raw tensors byte for byte, except that every -0 weight is +0."""
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
    )
    from vllm.models.minimax_m3.amd.specialized_decode.runtime.weights import (
        GFX942_COPY_LAYOUT,
        gfx942_expert_copy,
    )

    raw = weights.raw
    before = [t.clone() for t in (raw.w13, raw.s13, raw.w2, raw.s2)]
    copy = gfx942_expert_copy(raw.w13, raw.s13, raw.w2, raw.s2)
    after = (raw.w13, raw.s13, raw.w2, raw.s2)
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert copy.layout == GFX942_COPY_LAYOUT

    def param(t):
        return torch.nn.Parameter(t.clone(), requires_grad=False)

    w13, w2, s13, s2, _, _ = convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
        mxfp4_backend=Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
        layer=torch.nn.Module(),
        w13_weight=param(raw.w13),
        w2_weight=param(raw.w2),
        w13_weight_scale=param(raw.s13),
        w2_weight_scale=param(raw.s2),
    )
    assert torch.equal(copy.s13, s13) and torch.equal(copy.s2, s2)
    negative_zeros = 0
    for got, want in ((copy.w13, w13), (copy.w2, w2)):
        assert got.dtype == want.dtype and got.shape == want.shape
        got, want = got.view(torch.uint8), want.view(torch.uint8)
        low, high = (want & 0x0F) == 0x08, (want & 0xF0) == 0x80
        negative_zeros += int(low.sum()) + int(high.sum())
        want = torch.where(low, want & 0xF0, want)
        want = torch.where(high, want & 0x0F, want)
        assert torch.equal(got, want)
    assert copy.negative_zeros == negative_zeros > 0
    # the fixture's tensors are this copy
    assert torch.equal(copy.w13.view(torch.uint8), weights.w13.view(torch.uint8))
    assert torch.equal(copy.w2.view(torch.uint8), weights.w2.view(torch.uint8))


@flyc.kernel(name="dequant_probe", known_block_size=[64, 1, 1])
def _dequant_probe(words: fx.Int64, scales: fx.Int64, out: fx.Int64):
    """Thread i: fp4x2 dword i through `a16w4.dequant`, once with each byte of
    scale dword i (`a16w4.scale_f32`'s byte for an even / odd step and row
    group) -> 16 dwords of bf16 pairs."""
    i = fx.Int32(fx.block_idx.x) * 64 + fx.Int32(fx.thread_idx.x)
    word = fx.Int32(bo.buffer_load(rsrc(words), i, vec_width=1, dtype=T.i32))
    codes = fx.Int32(bo.buffer_load(rsrc(scales), i, vec_width=1, dtype=T.i32))
    for st in range_constexpr(2):
        for rg in range_constexpr(2):
            v = a16w4.dequant(word, a16w4.scale_f32([codes], rg, st))
            for q in range_constexpr(4):
                at = (i * 4 + st * 2 + rg) * 4 + q
                bo.buffer_store(fx.Int32(v[q]), rsrc(out), at)


@flyc.jit
def _launch_dequant_probe(
    words: fx.Int64,
    scales: fx.Int64,
    out: fx.Int64,
    blocks: fx.Int32,
    stream: fx.Stream = _STREAM,
):
    _dequant_probe(words, scales, out).launch(
        grid=(blocks,), block=(64,), stream=stream
    )


@gfx942_only
def test_gfx942_dequant_matches_reference():
    """gfx942's `a16w4.dequant` (no FP4 conversion instruction there): for
    every e2m1 code in every nibble and every E8M0 code of
    `GFX942_SCALE_CODES` in every scale byte, bit for bit the bf16 of the
    reference's FP32 value (`_reference.dequant_mxfp4`), on weights without
    -0 as the runtime's copy holds them; against the raw weights (with -0)
    every value is equal."""
    from vllm.models.minimax_m3.amd.specialized_decode.runtime.weights import (
        _drop_negative_zero_,
    )

    _writable_flydsl_cache()
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    blocks = 256
    n = blocks * 64
    first, last = a16w4.GFX942_SCALE_CODES
    raw = torch.randint(0, 256, (n, 4), dtype=torch.uint8, device=dev, generator=g)
    for nibble in range(8):
        for code in range(16):
            row, byte, shift = nibble * 16 + code, nibble // 2, 4 * (nibble % 2)
            raw[row, byte] = (raw[row, byte] & ~(0xF << shift)) | (code << shift)
    scales = torch.randint(
        first, last + 1, (n, 4), dtype=torch.uint8, device=dev, generator=g
    )
    every = torch.arange(first, last + 1, device=dev).repeat_interleave(4)
    scales.view(-1)[: every.numel()] = every.to(torch.uint8)
    assert all(scales[:, b].unique().numel() == last - first + 1 for b in range(4)), (
        "every code in every scale byte"
    )

    words = raw.clone()
    assert _drop_negative_zero_(words) == int(
        ((raw & 0x0F) == 0x08).sum() + ((raw & 0xF0) == 0x80).sum()
    )
    out = torch.zeros(n * 16, dtype=torch.int32, device=dev)
    stream = torch.cuda.current_stream()
    args = (words.data_ptr(), scales.data_ptr(), out.data_ptr(), blocks, stream)
    flyc.compile(_launch_dequant_probe, *args)(*args)
    torch.accelerator.synchronize()
    got = out.view(n, 4, 4).view(torch.bfloat16).view(n, 4, 8)

    def reference(codes, byte):
        # a 32-value group of the dword repeated, under its one scale
        values = dequant_mxfp4(codes.repeat(1, 4), scales[:, byte : byte + 1])
        return values[:, :8].bfloat16()

    for byte in range(4):
        want = reference(words, byte)
        assert torch.equal(got[:, byte].view(torch.int16), want.view(torch.int16))
        assert (got[:, byte] == reference(raw, byte)).all()


XCD_LAUNCHES = int(os.environ.get("MINIMAX_M3_XCD_STRESS_LAUNCHES", "200"))


def test_handoffs_between_xcds():
    """The same-GPU hand-off protocol under the adversarial one-GPU stress
    (`_xcd_stress.py`): every hand-off between CTAs on different XCDs
    delivers the producer's current payload, and no wait times out."""
    _writable_flydsl_cache()
    cus = current_platform.num_compute_units(torch.accelerator.current_device_index())
    assert cus >= xs.BLOCKS, "every CTA must be resident"
    err, out = xs.run(XCD_LAUNCHES)
    assert err[0].item() == 0, err.tolist()
    bad = out[:, 2]
    assert bad.sum().item() == 0, out[bad.nonzero().flatten()][:8].tolist()

    xcc = out[:, 0]
    assert sorted(set(xcc.tolist())) == list(range(8))
    # every round's producer / consumer pair on two XCDs
    blocks = torch.arange(xs.BLOCKS)
    for k in range(1, 128, 2):
        assert (xcc != xcc[(blocks + xs.BLOCKS - k) % xs.BLOCKS]).all(), k


@pytest.mark.parametrize("stores, loads", [(False, True), (True, False)])
def test_plain_payload_accesses_are_caught(stores, loads):
    """The stress has teeth: with either side of the payload a plain cached
    access, consumers read stale data."""
    _writable_flydsl_cache()
    err, out = xs.run(4, stores, loads, stop_on_error=False)
    assert err[0].item() == 0, err.tolist()
    assert (out[:, 2] > 0).any()


STRESS_LAUNCHES = int(os.environ.get("MINIMAX_M3_STRESS_LAUNCHES", "120000"))
STRESS_WIDTHS = (1, 4, 16)
MAX_SKEW_CYCLES = 200_000  # ~0.1 ms at the shader clock
RESET_EVERY = 997  # launches between collective epoch resets


def _stress_rank(rank, port, results):
    from vllm.models.deepseek_v41.amd.mono.common import peer_memory
    from vllm.models.minimax_m3.amd.specialized_decode.runtime import executor as ex

    torch.accelerator.set_device_index(rank)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=4
    )
    dev = torch.device("cuda", rank)
    w = weights.__wrapped__()
    peer = peer_memory.PeerBuffer(ffn.peer_bytes(4), dist.group.WORLD, rank, 4, dev)
    peer.bytes.zero_()
    runner = FfnRunner(4, rank, peer.local, peer.addresses, dev, STRESS_WIDTHS)
    runner.warm(w)
    torch.accelerator.synchronize()
    dist.barrier()

    def inputs(s, which):
        g = torch.Generator(device=dev).manual_seed(zlib.crc32(f"{s}/{which}".encode()))
        residual = torch.randn(s, H, device=dev, generator=g).bfloat16()
        g.manual_seed(zlib.crc32(f"{s}/{which}/{rank}".encode()))
        part = torch.randn(s, H, device=dev, generator=g).bfloat16()
        return part, residual, torch.arange(s, dtype=torch.int64, device=dev)

    cases, graphs, outs, refs, keep = [], {}, {}, {}, {}
    for s in STRESS_WIDTHS:
        for which in (0, 1):
            case = (s, which)
            cases.append(case)
            # graphs read their inputs by address: they must outlive them
            keep[case] = part, residual, slots = inputs(s, which)
            final = which == 1
            refs[case] = runner(part, residual, w, slots, final)[0].clone()
            graphs[case] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[case]):
                outs[case] = runner(part, residual, w, slots, final)[0]
    torch.accelerator.synchronize()
    dist.barrier()

    # the executor's step hook, its epoch reset agreed over this group
    ex.tp_agree = lambda ok: peer_memory.tp_agree(ok, dist.group.WORLD)
    executor = object.__new__(ex.FfnExecutor)
    executor.rank, executor.runner, executor.peer = rank, runner, peer
    executor._layers = {0: None}
    executor.outputs = executor._since_reset = executor.resets = 0
    executor._reset_launches = RESET_EVERY
    executor._epoch_event = None
    executor._epoch_host = torch.zeros(1, dtype=torch.int32)

    order = torch.Generator().manual_seed(1234)
    skew = torch.Generator().manual_seed(rank)
    mismatches = torch.zeros((), dtype=torch.int64, device=dev)
    for n in range(STRESS_LAUNCHES):
        case = cases[int(torch.randint(len(cases), (1,), generator=order))]
        torch.cuda._sleep(int(torch.randint(MAX_SKEW_CYCLES, (1,), generator=skew)))
        graphs[case].replay()
        mismatches += (outs[case] != refs[case]).any()
        executor.output_step()
        if n % 4096 == 4095:
            torch.accelerator.synchronize()
    torch.accelerator.synchronize()

    outs_cpu = torch.cat([refs[c].flatten() for c in cases]).view(torch.int32).cpu()
    gathered = [torch.zeros_like(outs_cpu) for _ in range(4)]
    dist.all_gather(gathered, outs_cpu)
    results[rank] = SimpleNamespace(
        mismatches=int(mismatches.item()),
        error=_error(peer.bytes),
        epoch=int(runner.epoch[0].item()),
        resets=executor.resets,
        same_across_ranks=all(torch.equal(gathered[0], g) for g in gathered),
    )
    dist.barrier()
    graphs.clear()
    peer.close()
    dist.destroy_process_group()


@pytest.mark.optional
@pytest.mark.distributed(num_gpus=4)
@pytest.mark.skipif(torch.accelerator.device_count() < 4, reason="needs 4 GPUs")
def test_peer_handoffs_under_rank_skew():
    """TP4 over XGMI: four ranks replay graphs of three widths, alternating two
    payload sets (half ending in the step-end fault handshake), with random
    per-rank device delays before every launch and the executor's collective
    epoch reset every `RESET_EVERY` launches. Every launch reproduces its
    first result bit for bit, the reduced output matches across ranks, and no
    wait times out."""
    from vllm.utils.network_utils import get_open_port

    timeout = 600 + STRESS_LAUNCHES // 1000
    results = mp.Manager().dict()
    ranks = mp.start_processes(
        _stress_rank, args=(get_open_port(), results), nprocs=4, join=False
    )
    deadline = time.monotonic() + timeout
    while not ranks.join(timeout=10):
        if time.monotonic() > deadline:
            for p in ranks.processes:
                p.kill()
            pytest.fail(f"TP4 stress ranks still running after {timeout} s")
    for rank in range(4):
        r = results[rank]
        assert r.error[0] == 0, r.error
        assert r.mismatches == 0
        assert r.same_across_ranks
        # every replayed launch since the last reset moved the epoch on
        assert r.resets == STRESS_LAUNCHES // RESET_EVERY
        eager = 0 if r.resets else 2 * len(STRESS_WIDTHS)
        assert r.epoch == STRESS_LAUNCHES % RESET_EVERY + eager
