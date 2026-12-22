# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When the Ergo mono decode (`--monokernel` on ROCm) runs, and on what.

It runs only the steps it was built for: decode and verify steps of at most
`runtime.MAX_ROWS` rows (DSpark k = 6 verifies 7 rows a sequence) whose width
vLLM captures as a FULL decode graph, inside that capture, never a PIECEWISE
one, which is replayed for mixed batches. Every other step runs the stock
model. A deployment it cannot serve is refused at startup with every reason,
and the launch inserts the next layer's KV only into a cache laid out as it
addresses it.

Everything here runs on a CPU; the build checks need FlyDSL (compile only).
The refusals on real `VllmConfig`s, which need the ROCm platform's CUDA-graph
settings, are in `test_mono_launch.py`.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono import runtime

K = 6  # DSpark draft tokens: a verify step is K + 1 rows a sequence


# ---------------------------------------------------------------- dispatch


@pytest.fixture
def step(monkeypatch):
    """`ErgoMono.serves` for a step of `rows` rows in forward context `mode`
    (None: no forward context), with the launches built for `widths` (every
    width up to `MAX_ROWS` by default)."""

    def serves(rows, mode=CUDAGraphMode.FULL, widths=None):
        ctx = SimpleNamespace(cudagraph_runtime_mode=mode)
        monkeypatch.setattr(runtime, "is_forward_context_available", lambda: bool(mode))
        monkeypatch.setattr(runtime, "get_forward_context", lambda: ctx)
        if widths is None:
            widths = range(1, runtime.MAX_ROWS + 1)
        mono = SimpleNamespace(keys=dict.fromkeys(widths))
        return runtime.ErgoMono.serves(mono, rows)

    return serves


@pytest.mark.parametrize("seqs", [1, 2])
def test_verify_steps_of_one_and_two_sequences_run_mono(step, seqs):
    assert step(seqs * (K + 1))


def test_decode_steps_run_mono_up_to_max_rows(step):
    assert all(step(rows) for rows in range(1, runtime.MAX_ROWS + 1))
    assert not step(runtime.MAX_ROWS + 1)
    assert not step(3 * (K + 1))  # 21 rows: the stock model


def test_only_built_widths_run_mono(step):
    widths = (1, 2, 4, 8, 16)
    assert all(step(rows, widths=widths) for rows in widths)
    assert not any(step(rows, widths=widths) for rows in (3, 7, 15))


@pytest.mark.parametrize("mode", [None, CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE])
def test_only_full_graph_captures_run_mono(step, mode):
    """Replays never call the model; a PIECEWISE graph is replayed for mixed
    batches and an eager step may be a prefill, so neither records it."""
    assert not step(K + 1, mode)


# ---------------------------------------------------------------- refusals
# `test_mono_launch.py` checks the refusals on real VllmConfigs
# (TP, EP, shapes, eager, DBO, the watchdog); these are
# the rest, on a stand-in config.


def _config(**over):
    """The recipe's configuration (TP8 + EP8, FULL decode graphs)."""
    shapes = dict(zip(L.SHAPE_NAMES, L.SHAPES))
    par = dict(
        tensor_parallel_size=8, enable_expert_parallel=True, pipeline_parallel_size=1,
        data_parallel_size=1, enable_eplb=False, use_sequence_parallel_moe=False,
        use_ubatching=False,
    )  # fmt: skip
    for k in list(over):
        if k in par:
            par[k] = over.pop(k)
        elif k in shapes:
            shapes[k] = over.pop(k)
    mode = over.pop("cudagraph_mode", CUDAGraphMode.FULL_AND_PIECEWISE)
    timeout = over.pop("watchdog_timeout", 600.0)
    transfer = over.pop("weight_transfer_config", None)
    assert not over, over
    return SimpleNamespace(
        parallel_config=SimpleNamespace(**par),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(**shapes),
            enable_sleep_mode=False,
            quantization_config=None,
        ),
        aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
        watchdog_config=SimpleNamespace(timeout=timeout),
        weight_transfer_config=transfer,
        kernel_config=SimpleNamespace(monokernel_tp_experts=False),
    )


@pytest.fixture
def refusals(monkeypatch):
    # the GPU and FlyDSL checks: test_mono_launch.py runs on the device
    monkeypatch.setattr(runtime, "_device_refusals", lambda: [])

    def run(gfx942=False, tp_experts=False, **over):
        monkeypatch.setattr(runtime, "on_gfx942", lambda: gfx942)
        config = _config(**over)
        config.kernel_config.monokernel_tp_experts = tp_experts
        return runtime.config_refusals(config)

    return run


@pytest.mark.parametrize(
    "over",
    [
        {},
        {"tensor_parallel_size": 4},
        {"cudagraph_mode": CUDAGraphMode.FULL_DECODE_ONLY},
    ],
)
def test_the_recipe_is_served(refusals, over):
    assert refusals(**over) == []


@pytest.mark.parametrize(
    "over, reason",
    [
        ({"pipeline_parallel_size": 2}, "no pipeline or data parallelism"),
        ({"data_parallel_size": 2}, "no pipeline or data parallelism"),
        ({"enable_eplb": True}, "no EPLB"),
        ({"use_sequence_parallel_moe": True}, "no EPLB or sequence-parallel"),
        # a PIECEWISE decode graph is replayed for mixed batches
        ({"cudagraph_mode": CUDAGraphMode.PIECEWISE}, "needs FULL CUDA graphs"),
        # one routine for every batch: no decode graphs of their own
        ({"cudagraph_mode": CUDAGraphMode.FULL}, "single graph routine"),
        # RL weight updates would leave the launch's derived weights stale
        ({"weight_transfer_config": object()}, "no weight transfer"),
    ],
)
def test_unservable_deployments_are_refused(refusals, over, reason):
    got = refusals(**over)
    assert len(got) == 1 and reason in got[0], got


def test_gfx942_takes_tp8_with_whole_experts(refusals):
    """A gfx942 CTA has 64 KB of LDS: a TP8 rank's experts, not TP-sharded."""
    assert refusals(gfx942=True) == []
    got = refusals(gfx942=True, tensor_parallel_size=4)
    assert got == ["needs TP in (8,) with expert parallelism"], got
    got = refusals(gfx942=True, tp_experts=True)
    assert got == ["monokernel_tp_experts is not supported on gfx942"], got
    assert refusals(tp_experts=True) == []


def test_every_reason_is_reported(refusals, monkeypatch):
    monkeypatch.setattr(runtime, "_device_refusals", lambda: ["needs CDNA4 (gfx950)"])
    got = refusals(
        pipeline_parallel_size=2,
        enable_eplb=True,
        cudagraph_mode=CUDAGraphMode.PIECEWISE,
    )
    assert got == [
        "needs CDNA4 (gfx950)",
        "no pipeline or data parallelism",
        "no EPLB or sequence-parallel MoE",
        "needs FULL CUDA graphs for decode",
    ], got


# ---------------------------------------------------------------- KV insert


SLOTS = torch.zeros(4, dtype=torch.int64)


@pytest.fixture
def kv_target(monkeypatch):
    """`_kv_target` of an attention layer whose cache and slot mapping are
    `cache` / `slots`, for a launch built for KV blocks of 64; `bypass`: its
    backend takes a model-written cache (`kv_cache_update_bypass`);
    `kv_dtype`: the layer's `kv_cache_dtype` (by default the recipe's for a
    cache of that element type)."""
    from vllm.model_executor.layers.attention import attention

    def target(cache, kvh=1, slots=SLOTS, bypass=True, kv_dtype=None):
        if kv_dtype is None:
            kv_dtype = "auto" if cache.dtype == torch.bfloat16 else "fp8"
        layer = SimpleNamespace(
            head_size=L.HEAD_DIM, _k_scale="k", _v_scale="v", kv_cache_dtype=kv_dtype
        )
        monkeypatch.setattr(
            attention, "get_attention_context", lambda name: (None, layer, cache, slots)
        )
        attn = SimpleNamespace(layer_name="l", kv_cache_update_bypass=bypass)
        return runtime._kv_target(attn, kvh, 64)

    return target


def _cache(blocks=4, kvh=1, block=64, d=2 * L.HEAD_DIM, dtype=torch.bfloat16):
    return torch.zeros(blocks, kvh, block, d, dtype=dtype)


def test_kv_insert_follows_the_cache_dtype(kv_target):
    """bf16 caches (the sliding-window layers) take mode 1, fp8 e4m3 ones
    mode 2 with the layer's scales; the formats the launch does not write
    (fp8 e5m2, float16) are left to the attention's own insert."""
    cache = _cache()
    assert kv_target(cache)[:2] == (1, cache)
    assert kv_target(cache, kv_dtype="bfloat16")[0] == 1
    for kv_dtype in ("fp8", "fp8_e4m3"):
        got = kv_target(_cache(dtype=torch.uint8), kv_dtype=kv_dtype)
        assert got[0] == 2 and got[3:] == ("k", "v")
    assert kv_target(_cache(dtype=torch.uint8), kv_dtype="fp8_e5m2") == (0,)
    assert kv_target(_cache(dtype=torch.float16), kv_dtype="auto") == (0,)
    assert kv_target(_cache(dtype=torch.float16), kv_dtype="float16") == (0,)


def test_one_kv_head_takes_any_block_size(kv_target):
    """TP8 holds one KV head: a slot's row is `slot * 2 D` whatever the block
    size (the sliding-window layers may get their own)."""
    assert kv_target(_cache(block=128))[0] == 1
    assert kv_target(_cache(kvh=2, block=128), kvh=2) == (0,)
    assert kv_target(_cache(kvh=2), kvh=2)[0] == 1


@pytest.mark.parametrize(
    "cache, slots",
    [
        (_cache(kvh=2), SLOTS),  # another head count
        (_cache(d=L.HEAD_DIM), SLOTS),  # k and v apart
        (_cache().transpose(1, 2), SLOTS),
        (_cache()[0], SLOTS),
        (_cache(), None),  # no slot mapping (profiling)
    ],
)
def test_other_caches_are_left_to_the_attention(kv_target, cache, slots):
    assert kv_target(cache, slots=slots) == (0,)


def test_kv_insert_needs_a_backend_that_takes_a_model_written_cache(kv_target):
    """Without `kv_cache_update_bypass` (e.g. AITER's shuffled KV layout,
    which the launch does not write) the attention updates its cache."""
    assert kv_target(_cache(), bypass=False) == (0,)


def test_the_launch_writes_kv_of_moe_layers_after_a_moe_layer():
    """Layer i + 1's q / k / v come from layer i's launch: both MoE layers
    (the first `num_dense_blocks` are dense)."""
    from vllm.models.ergo.configs import ErgoConfig

    config = ErgoConfig.__new__(ErgoConfig)
    config.num_experts, config.num_dense_blocks = L.EXPERTS, 1
    got = [runtime.launch_writes_kv(config, i) for i in range(4)]
    assert got == [False, False, True, True]
    config.num_experts = 0
    assert not any(runtime.launch_writes_kv(config, i) for i in range(4))


def test_weight_reload_is_refused():
    """The launch keeps weights derived once after loading (the MXFP8 shared
    expert, TP-sharded experts), which a reload would leave stale."""
    from vllm.model_executor.model_loader.reload.inplace import reload_weights
    from vllm.models.ergo.amd.model import ErgoForCausalLM, ErgoModel

    backbone = ErgoModel.__new__(ErgoModel)
    torch.nn.Module.__init__(backbone)
    backbone.mono = None
    backbone.validate_weight_reload()  # before the launches are built
    backbone.mono = object()
    with pytest.raises(NotImplementedError, match="reloading or updating"):
        # refused before the reload resets any layer
        reload_weights(None, backbone, iter(()), None, True)
    with pytest.raises(NotImplementedError, match="reloading or updating"):
        ErgoForCausalLM.load_weights(SimpleNamespace(model=backbone), iter([]))


# ---------------------------------------------------------------- weights


def _weights(rank=0, tp=8, gfx942=False, **over):
    """One MoE layer's weights as the recipe loads them (meta tensors; on
    gfx942 the checkpoint-layout experts, whose scales the launch checks)."""
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
        AiterW4A16Experts,
    )
    from vllm.models.ergo.amd.moe import ErgoAiterMxfp4Experts, ErgoMoE

    meta = dict(device="meta")
    local = L.local(tp)
    expert_map = [-1] * L.EXPERTS
    expert_map[rank * local : (rank + 1) * local] = range(local)
    t = lambda *shape, dtype=torch.bfloat16: torch.empty(*shape, dtype=dtype, **meta)  # noqa: E731
    if gfx942:
        experts = AiterW4A16Experts.__new__(AiterW4A16Experts)
        scales = (
            torch.full((local, L.INTER, L.HIDDEN // 32), 120, dtype=torch.uint8),
            torch.full((local, L.HIDDEN, L.INTER // 32), 120, dtype=torch.uint8),
        )
        scales = over.pop("scales", scales)
        experts.quant_config = SimpleNamespace(w1_scale=scales[0], w2_scale=scales[1])
    else:
        experts = ErgoAiterMxfp4Experts.__new__(ErgoAiterMxfp4Experts)
        experts.quant_config = SimpleNamespace(w1_scale=t(1), w2_scale=t(1))
    routed = SimpleNamespace(
        _expert_map=torch.tensor(over.pop("expert_map", expert_map)),
        quant_method=SimpleNamespace(
            moe_kernel=SimpleNamespace(fused_experts=over.pop("experts", experts))
        ),
        w13_weight=over.pop("w13", t(local * L.w1_expert_bytes(), dtype=torch.uint8)),
        w2_weight=over.pop("w2", t(local * L.w2_expert_bytes(), dtype=torch.uint8)),
        expert_output_norm_scale=t(1),
    )
    moe = ErgoMoE.__new__(ErgoMoE)
    torch.nn.Module.__init__(moe)
    moe.experts = SimpleNamespace(routed_experts=routed)
    moe.gate = SimpleNamespace(weight=t(1))
    moe.router_bias = t(1)
    moe.shared_up_proj = SimpleNamespace(weight=over.pop("w_su", t(1)))
    moe.shared_down_proj = SimpleNamespace(weight=t(1))
    moe.shared_expert_output_norm = SimpleNamespace(scale=t(1))
    norm = SimpleNamespace(weight=t(1))
    res = SimpleNamespace(branch_coefficient=t(1), residual_coefficient=t(1))
    layer = SimpleNamespace(
        feed_forward=moe,
        attention=SimpleNamespace(wo=SimpleNamespace(weight=over.pop("w_o", t(1)))),
        post_attention_norm=norm, post_attention_residual=res, ffn_norm=norm,
        post_ffn_norm=norm, post_ffn_residual=res,
    )  # fmt: skip
    assert not over
    return SimpleNamespace(layers=[layer], norm=norm)


@pytest.fixture
def weight_refusals(monkeypatch):
    def run(rank=0, tp=8, mx=(False, False), gfx942=False, **over):
        monkeypatch.setattr(
            runtime, "get_tp_group", lambda: SimpleNamespace(rank_in_group=rank)
        )
        monkeypatch.setattr(runtime, "on_gfx942", lambda: gfx942)
        return runtime._weight_refusals(_weights(rank, tp, gfx942, **over), tp, mx)

    return run


@pytest.mark.parametrize("rank, tp", [(0, 8), (5, 8), (3, 4)])
def test_the_recipes_weights_are_taken(weight_refusals, rank, tp):
    assert weight_refusals(rank, tp) == []


def test_gfx942_takes_the_checkpoint_layout_experts(weight_refusals):
    """gfx942 reads `AiterW4A16Experts`: the e8m0 codes in place (row-major,
    no code past 254), not AITER's shuffled experts."""
    from vllm.models.ergo.amd.moe import ErgoAiterMxfp4Experts

    assert weight_refusals(gfx942=True) == []
    shuffled = ErgoAiterMxfp4Experts.__new__(ErgoAiterMxfp4Experts)
    shuffled.quant_config = SimpleNamespace(w1_scale=None, w2_scale=None)
    got = weight_refusals(gfx942=True, experts=shuffled)
    assert len(got) == 1 and "not AiterW4A16Experts" in got[0], got
    local = L.local(8)
    w1s = torch.full((local, L.INTER, L.HIDDEN // 32), 120, dtype=torch.uint8)
    w2s = torch.full((local, L.HIDDEN, L.INTER // 32), 120, dtype=torch.uint8)
    got = weight_refusals(gfx942=True, scales=(w1s.flatten(1), w2s))
    assert len(got) == 1 and "w13s: MXFP4 scales" in got[0], got
    w2s[3, 5, 7] = 255
    got = weight_refusals(gfx942=True, scales=(w1s, w2s))
    assert len(got) == 1 and "w2s: an MXFP4 scale code past 254" in got[0], got


def test_mxfp8_shared_expert_weights_are_taken(weight_refusals):
    fp8 = torch.empty(1, dtype=torch.float8_e4m3fn, device="meta")
    assert weight_refusals(mx=(True, False), w_su=fp8) == []
    assert "must be bf16" in weight_refusals(w_su=fp8)[0]


@pytest.mark.parametrize(
    "over, reason",
    [
        ({"expert_map": list(range(L.EXPERTS))}, "not contiguous by rank"),
        ({"expert_map": [-1] * 32 + list(range(32)) + [-1] * 192}, "not contiguous"),
        # another backend's experts (Triton's take the same weight attributes)
        (
            {
                "experts": SimpleNamespace(
                    quant_config=SimpleNamespace(w1_scale=None, w2_scale=None)
                )
            },
            "not ErgoAiterMxfp4Experts",
        ),
        ({"w13": torch.empty(7, dtype=torch.uint8, device="meta")}, "Mxfp4Experts"),
        ({"w2": torch.empty(7, dtype=torch.uint8, device="meta")}, "Mxfp4Experts"),
        (
            {"w_o": torch.empty(1, dtype=torch.float8_e4m3fn, device="meta")},
            "wo and the shared expert must be bf16",
        ),
    ],
)
def test_weights_the_launch_cannot_read_are_refused(weight_refusals, over, reason):
    got = weight_refusals(**over)
    assert len(got) == 1 and reason in got[0], got


# ---------------------------------------------------------------- the build


def test_expert_addressing_matches_aiters_shuffle():
    """`layout.fp4_tile_dword` / `scale_dword` / `scale_byte` address the
    bytes AITER's `shuffle_weight_a16w4` / `shuffle_scale_a16w4` (the layout
    of vLLM's AITER MXFP4 experts) put each weight and scale at."""
    shuffle = pytest.importorskip("aiter.ops.shuffle")
    g = torch.Generator().manual_seed(0)
    e, n, k = 2, 64, 512  # rows a multiple of 32, K of 256
    w = torch.randint(0, 256, (e, n, k // 2), generator=g, dtype=torch.uint8)
    s = torch.randint(0, 256, (e * n, k // 32), generator=g, dtype=torch.uint8)
    ws = shuffle.shuffle_weight_a16w4(w.view(torch.float4_e2m1fn_x2), 16, False)
    ss = shuffle.shuffle_scale_a16w4(s.view(torch.float8_e8m0fnu), e, False)
    ws, ss = ws.view(torch.uint8).reshape(e, -1), ss.view(torch.uint8).reshape(-1)
    for x in range(e):
        dw = ws[x].view(torch.int32)
        for rg in range(n // 16):
            for st in range(k // 128):
                for lane in range(64):
                    gq, r = divmod(lane, 16)
                    row, col = rg * 16 + r, (st * 128 + 32 * gq) // 2
                    at = L.fp4_tile_dword(rg, k, st, lane)
                    got = dw[at : at + 4].view(torch.uint8)
                    assert torch.equal(got, w[x, row, col : col + 16])
                    word = int(
                        ss.view(torch.int32)[L.scale_dword(x, n, k, rg, st, lane)]
                    )
                    byte = (word >> (8 * L.scale_byte(rg, st))) & 0xFF
                    assert byte == int(s[x * n + row, st * 4 + gq])


@pytest.mark.parametrize("tp", [4, 8])
def test_scratch_and_peer_regions_do_not_overlap(tp):
    pytest.importorskip("flydsl")
    from vllm.models.ergo.amd.mono.common import guard
    from vllm.models.ergo.amd.mono.layer import (
        peer_buffer_bytes,
        peer_layout,
        scratch_bytes,
        scratch_layout,
    )

    for lay, start in [
        (scratch_layout(s, tp), 0) for s in range(1, runtime.MAX_ROWS + 1)
    ] + [(peer_layout(tp), guard.FLAG_BYTES)]:
        spans = sorted(lay.values())
        assert spans[0][0] >= start
        assert all(o % 8 == 0 for o, _ in spans)
        assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:])), spans
    assert peer_buffer_bytes(tp) >= guard.FLAG_BYTES + 2 * (
        scratch_bytes(peer_layout(tp)) - guard.FLAG_BYTES
    )


@pytest.mark.parametrize(
    "over, what",
    [
        ({"tokens": 0}, "rows"),
        ({"tokens": L.MAX_TOKENS + 1}, "rows"),
        ({"tp": 2}, "tp 2"),
        ({"tokens": 16, "tpx": True}, "TPX takes"),
    ],
)
def test_unbuildable_launches_are_refused(over, what):
    pytest.importorskip("flydsl")
    from vllm.models.ergo.amd.mono.layer import LayerBuild, build_layer

    with pytest.raises(ValueError, match=what):
        build_layer(LayerBuild(**{"tokens": 7, **over}))


@pytest.mark.parametrize(
    "key",
    [
        dict(tokens=1),
        dict(tokens=7),
        dict(tokens=14),
        dict(tokens=16),
        dict(tokens=7, tpx=True),
        dict(tokens=14, tpx=True),
        dict(tokens=7, shared_up_mxfp8=True, shared_down_mxfp8=True),
        dict(tokens=7, wo_packed=True, wqkv_packed=True),
        dict(tokens=7, tp=4),
    ],
)
def test_launch_compiles(key, monkeypatch):
    """The builds the recipe and its options take compile (no launch: the GPU
    tests run them): for gfx950 on any host but a gfx942 one (FlyDSL's own
    target override), which compiles its own paths (`common.arch`) for the
    builds it takes (TP8, whole experts)."""
    flyc = pytest.importorskip("flydsl.compiler")
    from vllm.models.ergo.amd.mono.common.arch import GFX942
    from vllm.models.ergo.amd.mono.layer import ABI, LayerBuild, build_layer

    if GFX942 and (key.get("tpx") or key.get("tp", 8) != 8):
        with pytest.raises(ValueError, match="gfx942"):
            build_layer(LayerBuild(**{"kv_block_size": 64, "eps": 1e-12, **key}))
        return
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942" if GFX942 else "gfx950")
    launch = build_layer(LayerBuild(**{"kv_block_size": 64, "eps": 1e-12, **key}))
    flyc.compile(launch, *[0] * len(ABI), compile_only=True)
