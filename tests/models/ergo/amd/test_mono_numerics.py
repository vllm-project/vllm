# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerics of the Ergo mono decode launch (`ergo_layer`, `--monokernel` on
ROCm) at TP8 on CDNA4 against vLLM's own modules: one MoE layer's launch on
random real-shape weights loaded as vLLM loads them, every stage against
vLLM's op for it, each on the launch's own input so a failure names the
stage:

- the attention boundary (wo, its all-reduce, post_attention_norm, the residual
  mix, ffn_norm) against vLLM's `RowParallelLinear` and `residual_norm`;
- x in MXFP8 bit for bit against the launch's quantizer rule;
- the routed experts, the shared expert and the FFN boundary against a float64
  W4A8 reference of the routed experts (`mono_reference.routed_reference`),
  vLLM's shared expert and `residual_norm`;
- the next layer's front (wqkv, QK norm, RoPE) against `ErgoAttention.core`,
  and its KV insert byte for byte against vLLM's `reshape_and_cache_flash`.

Then: the outputs are bit for bit alike on every rank and run to run, and two
step widths' launches replayed in one CUDA graph with the ranks out of step.

`tests/models/ergo/amd/test_mono_launch.py` holds the launch against a float64
reference of the whole layer at TP4 / TP8 for every build option (TP-sharded
experts, the MXFP8 shared expert, packed wo / wqkv, a KV cache past 4 GiB).
"""

import pytest
import ray
import torch

from tests.models.ergo.amd import mono_reference as M
from tests.utils import multi_process_parallel

TP = 8
ROWS = (1, 7, 14, 16)  # decode; verify of 1 and 2 sequences (k = 6); 2 x 7 + 2
REPLAYS = 100
MAX_SKEW_CYCLES = 200_000  # torch.cuda._sleep cycles


def _layer_checks(mono, model, experts, inp, i, s, kv, tag):
    """Layer `i`'s launch at `s` rows against the stock layer and the routed
    reference -> its outputs and the cache it wrote into."""
    from vllm.config import get_current_vllm_config
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.forward_context import set_forward_context
    from vllm.models.ergo.amd.ops.norm import residual_norm

    tp, rank = mono.tp_size, mono.rank
    layer, nxt = model.layers[i], model.layers[i + 1]
    moe = layer.feed_forward
    eps = layer.post_attention_norm.variance_epsilon
    out = M.launch(mono, i, s, inp["core"], inp["residual"], inp["positions"], kv)
    view = M.scratch_views(mono, s)
    # with row owners a rank computes the residual of its own rows only: the
    # checks take every row from its owner
    view["res1"] = M.owned_rows(mono, s, view["res1"])
    res_out = M.owned_rows(mono, s, out["res_out"])
    with set_forward_context(None, get_current_vllm_config()):
        # ---- the attention boundary. The launch sums the ranks' bf16 wo
        # partials in fp32 and rounds once; vLLM's all-reduce rounds each
        # step: a few bf16 ulps of the attention output apart, which the
        # norms carry into res1 / x at about 2^-9 of their scale.
        attn, _ = layer.attention.wo(inp["core"])
        # Layers whose boundaries reduce (sequence parallelism, the
        # `ergo_boundary_*` routes) leave the projections' partials unreduced.
        if not layer.attention.wo.reduce_results:
            attn = tensor_model_parallel_all_reduce(attn)
        res1, x = residual_norm(
            attn, inp["residual"], layer.post_attention_norm.weight,
            layer.post_attention_residual.branch_coefficient,
            layer.post_attention_residual.residual_coefficient,
            layer.ffn_norm.weight, eps,
        )  # fmt: skip
        assert M.cos(view["res1"], res1) > 0.99999, tag
        assert M.rel(view["res1"], res1) < 2e-3, tag
        assert M.cos(view["x"], x) > 0.99998 and M.rel(view["x"], x) < 6e-3, tag
        # ---- the MXFP8 activations: exact, from the launch's own x
        xq, xqs = M.mxfp8(view["x"].float())
        assert torch.equal(view["xq"], xq) and torch.equal(view["xqs"], xqs), tag
        # ---- the FFN half on the launch's own x and res1. The reference rounds
        # where the launch does (y, each pick's term, the sum) but accumulates
        # in float64; an intermediate within an fp32 accumulation error of an
        # e4m3 rounding boundary may round the other way, one in ~1e5. Both
        # stay well under 2^-8 of the routed output.
        routed = M.routed_reference(view, moe, experts[i], tp, rank, eps)
        shared = moe._shared_expert(view["x"])
        if not moe.shared_down_proj.reduce_results:
            shared = tensor_model_parallel_all_reduce(shared)
        res_ref, out_ref = residual_norm(
            routed, view["res1"].contiguous(), layer.post_ffn_norm.weight,
            layer.post_ffn_residual.branch_coefficient,
            layer.post_ffn_residual.residual_coefficient,
            nxt.attention_norm.weight, eps, shared=shared,
            shared_scale=moe.shared_expert_output_norm.scale,
        )  # fmt: skip
    # rows whose top-8 is decided by more than the logits' fp32 error; a row
    # at a near tie may route differently in the launch. At most a quarter of
    # the rows (one at two or three) are set aside, none of a one-row step.
    _, _, sure = M.route(view["x"], moe)
    allowed = 0 if s == 1 else max(1, s // 4)
    assert int((~sure).sum()) <= allowed, (
        f"{tag}: {int((~sure).sum())} rows at a near top-8 tie (at most "
        f"{allowed}); the inputs' seed puts them there, pick another"
    )
    got_res, got_out = res_out[sure], out["out"][sure]
    assert M.cos(got_res, res_ref[sure]) > 0.99999, tag
    assert M.rel(got_res, res_ref[sure]) < 3e-3, tag
    assert M.cos(got_out, out_ref[sure]) > 0.99998, tag
    assert M.rel(got_out, out_ref[sure]) < 6e-3, tag
    # ---- the next layer's front on the launch's `out`: `ErgoAttention.core`
    # (vLLM's fused QK norm and RoPE) on the wqkv product rounded once to bf16
    # from float64. The launch sums each dot in fp32 and rounds once: within
    # a bf16 ulp of that product, plus the fp32 sum's own error where the dot
    # cancels to far below its terms (bounded by 2^-20 of the sum of the
    # terms' magnitudes). vLLM's own GEMM is not within an ulp at every width,
    # which would make it the looser side of the check. q / k / v then differ
    # by that ulp, carried through the norm and RoPE.
    wqkv = nxt.attention.wqkv
    exact = (out["out"].double() @ wqkv.weight.double().t()).to(out["out"].dtype)
    nv = out["v"].shape[1]
    v_ulp = 2.0 ** (torch.frexp(exact[:, -nv:].float())[1] - 8)
    terms = out["out"].double().abs() @ wqkv.weight[-nv:].double().abs().t()
    bound = v_ulp + 2.0**-20 * terms.float()
    assert ((out["v"].float() - exact[:, -nv:].float()).abs() <= bound).all(), tag
    captured = {}

    def capture(q, k, v, *args, **kwargs):
        captured.update(q=q, k=k, v=v)
        return q

    saved = nxt.attention.attn.forward, wqkv.forward
    nxt.attention.attn.forward = capture
    wqkv.forward = lambda x: (exact.clone(), None)
    try:
        nxt.attention.core(inp["positions"], out["out"])
    finally:
        nxt.attention.attn.forward, wqkv.forward = saved
    for n in ("q", "k", "v"):
        torch.testing.assert_close(
            out[n], captured[n], rtol=2**-6, atol=2**-6, msg=lambda m, n=n: f"{n}: {m}"
        )
    # ---- the KV insert: vLLM's insert of the launch's own k / v, byte for byte
    mode, cache, slots, ks, vs = kv
    want = torch.zeros_like(cache)
    M.insert_kv(want, out["k"], out["v"], slots, mode == 2, ks, vs)
    assert torch.equal(cache.view(torch.uint8), want.view(torch.uint8)), tag
    # q / k / v are each rank's own heads; the layer's outputs are replicated,
    # with row owners the residual rounded to bf16 on every rank but its row's
    for name, t in (("out", out["out"]), ("res_out", res_out)):
        assert M.same_on_every_rank(t), (tag, name)
    if mono.keys[s].row_owners:
        mine = torch.arange(s, device=res_out.device)[:, None] % tp == rank
        rounded = res_out.bfloat16().float()
        assert torch.equal(out["res_out"], torch.where(mine, res_out, rounded)), tag
        # fp32 at its owner: next to no value is a bf16 one by chance
        assert (res_out != rounded).float().mean() > 0.999, tag
    return out, cache.clone()


def _kv(tp, i, device, slots):
    """The next layer's cache as the recipe has it: sliding-window layers
    bf16 (`--kv-cache-dtype-skip-layers sliding_window`), global ones fp8."""
    fp8 = not M.is_local(i + 1)
    scales = [torch.tensor([s], device=device) for s in (M.K_SCALE, M.V_SCALE)]
    return (2 if fp8 else 1, M.kv_cache(tp, 16, fp8, device), slots, *scales)


def _check(tp: int, rank: int, device) -> None:
    from vllm.config import set_current_vllm_config

    vc, model, experts = M.build_model(tp, rank, device)

    def run(mono, s, i, seed=0):
        inp = M.step_inputs(s, tp, rank, device, seed)
        kv = _kv(tp, i, device, inp["slots"])
        tag = f"tp{tp} rows {s} layer {i} {mono.keys[s]}"
        out, cache = _layer_checks(mono, model, experts, inp, i, s, kv, tag)
        # run to run: a new step epoch, the same outputs
        kv[1].zero_()
        again = M.launch(mono, i, s, inp["core"], inp["residual"], inp["positions"], kv)
        assert all(torch.equal(out[n], again[n]) for n in out), tag
        assert torch.equal(kv[1], cache), tag

    with set_current_vllm_config(vc):
        ep = M.make_mono(vc, model, range(1, 17))
        assert ep.widths == tuple(range(1, 17))
        assert not any(k.tpx for k in ep.keys.values())
        # layer 1 -> 2 (sliding window: RoPE, bf16 KV), layer 2 -> 3 (global:
        # no position encoding, fp8 KV)
        for s in ROWS:
            for i in (1, 2):
                run(ep, s, i)
        _replay(ep, rank, tp, device)
        ep.close()


def _replay(mono, rank: int, tp: int, device) -> None:
    """Two step widths, each a step of layers 1 and 2 (with their fronts and
    KV inserts), replayed in one CUDA graph: every replay bit for bit the eager
    run. Layer 1's launch is a step's usual one, layer 2's the one before an
    auxiliary layer of the drafter (`aux`). Inside the graph each rank is late
    into each step by its own amount, and before each replay every rank sleeps a
    random time, so the ranks reach every hand-off out of step."""
    steps, usual = [], []
    for s in (7, 14):
        inp = M.step_inputs(s, tp, rank, device, seed=s)
        kvs = {i: _kv(tp, i, device, inp["slots"]) for i in (1, 2)}
        # not cleared in the graph: that would part the launches in time
        res = {i: torch.zeros_like(inp["residual"]) for i in (1, 2)}
        usual.append(res[1])
        outs = {}

        def step(s=s, inp=inp, kvs=kvs, res=res, outs=outs):
            # one epoch a step, as the step's first launch bumps it
            # (`ErgoMono._layer`)
            mono.epoch[:1].add_(1)
            for i in (1, 2):
                outs[i] = M.launch(
                    mono, i, s, inp["core"], inp["residual"], inp["positions"],
                    kvs[i], new_step=False, aux=i == 2, res_out=res[i],
                )  # fmt: skip
            return [t for o in outs.values() for t in o.values()] + [
                kv[1] for kv in kvs.values()
            ]

        steps.append(step)
    ref = [t.clone() for step in steps for t in step()]
    torch.accelerator.synchronize()
    for t in usual:  # nothing in the rows other ranks own
        assert not t[torch.arange(t.shape[0], device=device) % tp != rank].any()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = []
        for j, step in enumerate(steps):
            torch.cuda._sleep((rank + j) % tp * MAX_SKEW_CYCLES // tp)
            got += step()
    gen = torch.Generator().manual_seed(rank)
    for r in range(REPLAYS):
        checked = r % 25 == 24
        if checked:
            # the outputs and caches the replay must write, cleared first
            torch.accelerator.synchronize()
            for t in got:
                t.zero_()
        torch.cuda._sleep(int(torch.randint(MAX_SKEW_CYCLES, (), generator=gen)))
        graph.replay()
        if checked:
            torch.accelerator.synchronize()
            bad = [j for j, (a, b) in enumerate(zip(got, ref)) if not torch.equal(a, b)]
            assert not bad, f"replay {r}: outputs {bad} differ from the eager run"


@ray.remote(num_gpus=1, max_calls=1)
def _worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    with monkeypatch.context() as m:
        device = M.init_worker(m, tp_size, pp_size, rank, distributed_init_port)
        _check(tp_size, rank, device)


@pytest.mark.skipif(not M.on_gfx950(), reason="the launch targets gfx950")
def test_mono_launch_matches_the_layer(monkeypatch: pytest.MonkeyPatch):
    if torch.accelerator.device_count() < TP:
        pytest.skip(f"needs {TP} GPUs")
    pytest.importorskip("flydsl")
    multi_process_parallel(monkeypatch, TP, 1, _worker)
