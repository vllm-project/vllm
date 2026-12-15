# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Ergo mono decode path through the model at TP8 on CDNA4: a four-layer
Ergo (the dense layer 0, MoE layers 1-3) on random real-shape weights, one
decode or verify step of `ErgoModel.forward` with the launch serving it -- the
embedding and the dense layer on vLLM's modules, every MoE layer's attention
up to wo's input and its launch (from `ErgoDecoderLayer.forward`), each
launch's front feeding the next layer's attention and KV cache -- against the
same `ErgoModel.forward` on the stock layers, on the same weights.

The attention op returns its query (`mono_reference.stand_in_attention`), so
the step needs no KV metadata; the fronts' KV inserts go to caches of the
recipe's dtypes (`_kv_target` is pointed at them) and are checked byte for
byte against vLLM's insert of the k / v the launch computed, and, with the
routed experts off, against the stock path's k / v.

Both with the routed experts expert-parallel and TP-sharded
(`monokernel_tp_experts`, the widths of at most 15 rows).

`test_mono_numerics.py` checks each stage of one launch against its
reference; this checks the glue: the weights `ErgoMono` takes off the layers,
the per-layer dispatch, the front / KV hand-off between layers and the step.
"""

import pytest
import ray
import torch

from tests.models.ergo.amd import mono_reference as M
from tests.utils import multi_process_parallel

TP = 8
ROWS = (1, 7, 14, 16)


def _step(tp: int, rank: int, device, tpx: bool, quant: dict | None) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.ergo.amd.mono import layer as mono_layer
    from vllm.models.ergo.amd.mono import runtime

    vc, model, _ = M.build_model(tp, rank, device, quant)
    # the recipe's experts pass the check made before the weights load
    assert runtime.expert_refusals(model) == []
    norm_scales = [
        model.layers[i].feed_forward.experts.routed_experts.expert_output_norm_scale
        for i in M.MOE_LAYERS
    ]
    saved = [t.data.clone() for t in norm_scales]
    vc.kernel_config.monokernel_tp_experts = tpx
    with set_current_vllm_config(vc):
        mono = M.make_mono(vc, model, ROWS)
    assert [k.tpx for k in mono.keys.values()] == [tpx and s <= 15 for s in ROWS]
    tpx_norm_scales = [mono.tpx_tensors[i]["enorm"] for i in M.MOE_LAYERS if tpx]
    tpx_saved = [t.clone() for t in tpx_norm_scales]
    assert all(model.layers[i].mono is mono for i in M.MOE_LAYERS)
    serving = False
    mono.serves = lambda rows: serving and rows in mono.keys
    caches = {}
    stock_kv = {}
    names = {i: model.layers[i].attention.attn.layer_name for i in (2, 3)}

    def kv_target(attn, kvh, block_size):
        return caches[attn.layer_name]

    def record(q, k, v, layer_name):
        assert (k is None) == (v is None)
        if k is not None:
            stock_kv[layer_name] = (k.clone(), v.clone())
        return q.contiguous().clone()

    for layer in model.layers:
        attn = layer.attention.attn
        attn.forward = lambda q, k, v, *a, _n=attn.layer_name, **kw: record(q, k, v, _n)

    # the k / v each launch's front computed for the next layer
    mono_kv = {}
    run_layer = mono_layer.run_layer

    def record_launch(key, t, **kw):
        run_layer(key, t, **kw)
        if kw["front"]:
            mono_kv[names[kw["layer"] + 1]] = (t["k_out"], t["v_out"])
        i = kw["layer"]
        x = M.scratch_views(mono, key.tokens)["x"]
        mono_picks[i] = M.route(x, model.layers[i].feed_forward)[0].sort(-1)[0]

    # each MoE layer's top-8 per row, from its MoE input (the stock layer's,
    # the launch's own `x`)
    stock_picks, mono_picks = {}, {}
    routed_rows = [0, 0]  # routed alike in every layer, all rows

    def record_route(moe, args, i):
        stock_picks[i] = M.route(args[0], moe)[0].sort(-1)[0]

    for i in M.MOE_LAYERS:
        moe = model.layers[i].feed_forward
        moe.register_forward_pre_hook(lambda m, a, _i=i: record_route(m, a, _i))

    for routed in (False, True):
        # The routed experts off (their output norm scales 0: both paths' routed
        # outputs exactly 0), then on. Off, the paths differ only where they
        # round to bf16 in another order -- the all-reduces and GEMV sums, about
        # 2^-9 a boundary, 8 boundaries; on, the launch runs the experts on
        # MXFP8 activations (W4A8) where vLLM's AITER experts take bf16 ones
        # (W4A16), several % of each layer's routed output, and a pick near a
        # tie may route another way.
        for t, v in zip(norm_scales, saved):
            t.data.copy_(v if routed else torch.zeros_like(v))
        # the TP-sharded experts read every rank's scales from their own
        # all-gathered copy (`runtime._tpx_tensors`)
        for t, v in zip(tpx_norm_scales, tpx_saved):
            t.copy_(v if routed else torch.zeros_like(v))
        for s in ROWS:
            tag = f"rows {s}, routed {routed}"
            inp = M.step_inputs(s, tp, rank, device, seed=s)
            for i, name in names.items():
                fp8 = not M.is_local(i)
                scales = [
                    torch.tensor([x], device=device) for x in (M.K_SCALE, M.V_SCALE)
                ]
                cache = M.kv_cache(tp, 16, fp8, device)
                caches[name] = (2 if fp8 else 1, cache, inp["slots"], *scales)
            with set_current_vllm_config(vc), set_forward_context(None, vc):
                stock_kv.clear()
                serving = False
                want = model(inp["input_ids"], inp["positions"])
                ref_kv = dict(stock_kv)
                stock_kv.clear()
                mono_kv.clear()
                orig = runtime._kv_target, mono_layer.run_layer
                runtime._kv_target, mono_layer.run_layer = kv_target, record_launch
                serving = True
                try:
                    got = model(inp["input_ids"], inp["positions"])
                finally:
                    runtime._kv_target, mono_layer.run_layer = orig
                    serving = False
                # the fronts wrote layers 2 and 3's k / v: their attention took
                # none; the dense layer 0 and the first MoE layer (no launch
                # before it) still pass theirs, as the stock path does
                fronted = set(names.values())
                assert set(stock_kv) == set(ref_kv) - fronted, (tag, sorted(stock_kv))
                assert fronted <= set(ref_kv), (tag, sorted(ref_kv))
            assert M.same_on_every_rank(got), tag
            if routed:
                # The launch's W4A8 experts move each MoE layer's output by a
                # few % (rel ~3e-2 a row after three layers); the next layers'
                # routers see that, and a row whose 8th and 9th scores are
                # closer than it picks another expert, which moves the row by
                # ~20-30 %. Rows routed alike in every layer are held to the
                # W4A8 bound, the others to a sanity bound. (The launch's own
                # route is checked on its own input in the numerics test.)
                alike = torch.stack(
                    [(stock_picks[i] == mono_picks[i]).all(-1) for i in M.MOE_LAYERS]
                ).all(0)
                routed_rows[0] += int(alike.sum())
                routed_rows[1] += got.shape[0]
                for j in range(got.shape[0]):
                    c, r = M.cos(got[j], want[j]), M.rel(got[j], want[j])
                    if alike[j]:
                        assert c > 0.999 and r < 5e-2, (tag, j, c, r)
                    else:
                        # other experts in up to three layers (and vLLM's MoE
                        # sums its picks in a run-dependent order, so which
                        # rows flip varies): finite and the same direction
                        assert got[j].isfinite().all() and c > 0.8, (tag, j, c, r)
            else:
                assert M.cos(got, want) > 0.9999 and M.rel(got, want) < 1.5e-2, tag
            # the fronts' inserts: the launch's k / v as vLLM inserts them,
            # byte for byte, and nothing else of the cache written (padding
            # rows included)
            assert set(mono_kv) == set(caches), (tag, sorted(mono_kv))
            for name, (mode, cache, slots, ks, vs) in caches.items():
                own = torch.zeros_like(cache)
                M.insert_kv(own, *mono_kv[name], slots, mode == 2, ks, vs)
                assert torch.equal(cache.view(torch.uint8), own.view(torch.uint8)), (
                    tag,
                    name,
                )
                k, v = mono_kv[name]
                written = M.kv_cache(tp, 16, False, device)
                one = torch.ones(1, device=device)
                M.insert_kv(
                    written, torch.ones_like(k), torch.ones_like(v), slots, False, one,
                    one,
                )  # fmt: skip
                assert (
                    not cache.view(torch.uint8)
                    .view(*written.shape, -1)[written == 0]
                    .any()
                ), (tag, name)
                if routed:
                    # layer 1's W4A8 experts (vs the stock W4A16) move the next
                    # layers' k / v by about as much as this bound
                    continue
                ref = torch.zeros_like(cache)
                M.insert_kv(ref, *ref_kv[name], slots, mode == 2, ks, vs)
                a, b = (
                    c.view(torch.float8_e4m3fn).float() if mode == 2 else c.float()
                    for c in (cache, ref)
                )
                assert M.rel(a, b) < (5e-2 if mode == 2 else 2e-2), (tag, name)
    # the inputs' seeds route 23 of the 38 rows alike; the bound has to hold
    # on most of the routed rows
    assert 2 * routed_rows[0] >= routed_rows[1], routed_rows
    mono.close()


def _remote(tpx: bool, quant: dict | None = None):
    @ray.remote(num_gpus=1, max_calls=1)
    def worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
        with monkeypatch.context() as m:
            device = M.init_worker(m, tp_size, pp_size, rank, distributed_init_port)
            _step(tp_size, rank, device, tpx, quant)

    return worker


MXFP8 = {"moe": {"activation": "mxfp8"}}


@pytest.mark.skipif(not M.on_gfx950(), reason="the launch targets gfx950")
@pytest.mark.parametrize(
    "tpx, quant",
    [(False, None), (True, None), (False, MXFP8)],
    ids=["ep", "tp_experts", "ep_moe_activation_mxfp8"],
)
def test_mono_step_matches_the_model(
    monkeypatch: pytest.MonkeyPatch, tpx: bool, quant: dict | None
):
    """With `quantization_config.moe.activation=mxfp8` the stock layers keep
    BF16 activations (the higher-precision fallback) and the launch MXFP8."""
    if torch.accelerator.device_count() < TP:
        pytest.skip(f"needs {TP} GPUs")
    pytest.importorskip("flydsl")
    multi_process_parallel(monkeypatch, TP, 1, _remote(tpx, quant))


@ray.remote(num_gpus=1, max_calls=1)
def _strict_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    with monkeypatch.context() as m:
        device = M.init_worker(m, tp_size, pp_size, rank, distributed_init_port)
        m.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
        with pytest.raises(ValueError, match="activation"):
            M.build_model(tp_size, rank, device, MXFP8)


@pytest.mark.skipif(not M.on_gfx950(), reason="the launch targets gfx950")
def test_strict_quant_scheme_refuses_the_bf16_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    """Under VLLM_STRICT_QUANT_SCHEME an explicit mxfp8 the stock experts
    cannot run is refused instead of falling back to BF16."""
    if torch.accelerator.device_count() < TP:
        pytest.skip(f"needs {TP} GPUs")
    multi_process_parallel(monkeypatch, TP, 1, _strict_worker)
