# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's amd_kernels routes.

Host: route selection and the per-call decisions that must agree across ranks
or across the target and draft models. GPU (one gfx950): each route against
the stock vLLM path it replaces, on both sides of its row range, eager and
under graph replay. These check the glue (argument order, layouts, fallbacks);
the kernels' own numerics are amd-kernels' tests. The stock references are the
served ROCm path, so the GPU tests need `VLLM_ROCM_USE_AITER=1` in the
environment (read at import time)."""

import sys
import types

import pytest
import torch

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.config.kernel import AmdKernelsConfig
from vllm.model_executor import amd_kernels_routes
from vllm.models.deepseek_v41.amd import (
    akr_experts,
    akr_indexer,
    akr_mhc,
    akr_mla,
    akr_moe,
    akr_routes,
    akr_sample,
)
from vllm.models.deepseek_v41.amd.akr_routes import ROUTES
from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention
from vllm.platforms import current_platform

# the GPU module fixture owns the distributed state for all its tests
pytestmark = pytest.mark.skip_global_cleanup

H = 5120
HC = 4


@pytest.fixture
def routes(monkeypatch):
    """Resolve the process's routes from a config, as model build does."""
    monkeypatch.setattr(amd_kernels_routes, "available", lambda: True)

    def set_routes(disabled=()):
        ROUTES.reset()
        cfg = VllmConfig(
            kernel_config=KernelConfig(
                amd_kernels=AmdKernelsConfig(disabled_routes=list(disabled))
            )
        )
        with set_current_vllm_config(cfg):
            ROUTES.routes()

    set_routes()
    yield set_routes
    ROUTES.reset()


def test_off_routes_need_no_amd_kernels(monkeypatch):
    """Without the package every route is off, and the per-step entry points
    the model always calls return before importing it."""
    monkeypatch.setitem(sys.modules, "amd_kernels", None)
    amd_kernels_routes.available.cache_clear()
    ROUTES.reset()
    with set_current_vllm_config(VllmConfig()):
        assert ROUTES.routes() == frozenset()
    logits = torch.zeros(1, 6, 8)
    assert (
        akr_sample.markov_chain(None, None, logits, None, None, None, None, logits)
        is None
    )
    ROUTES.reset()
    amd_kernels_routes.available.cache_clear()


def test_fused_ep8_branch_follows_the_dp_max(monkeypatch):
    """Every rank must take the same branch: a rank with 3 rows falls back to
    MegaMoE when another rank of its DP group has more than 1024."""
    dp_max = {"rows": 700}
    monkeypatch.setattr(akr_experts, "dp_max_tokens", lambda m: max(m, dp_max["rows"]))
    experts = types.SimpleNamespace(akr=object())
    assert akr_experts.serves(experts, 3)
    dp_max["rows"] = akr_routes.MAX_ROWS + 1
    assert not akr_experts.serves(experts, 3)
    assert not akr_experts.serves(types.SimpleNamespace(akr=None), 3)


def test_draft_post_load_keeps_the_target_routes(routes):
    """The DSpark draft (128 experts) has no 384-expert layer; its post_load
    must not take the target's routes out (the failure is process-wide)."""
    model = types.SimpleNamespace(modules=lambda: [])
    akr_moe.post_load(model, draft=True)
    akr_experts.post_load(model, draft=True)
    assert ROUTES.failed() == {}
    akr_moe.post_load(model, draft=False)
    assert {"router", "shared_expert"} <= set(ROUTES.failed())
    assert not ROUTES.on("mhc_ffn")


def test_aux_hidden_state_deferral(routes, monkeypatch):
    monkeypatch.setattr(akr_mhc, "seam_rows_ok", lambda m, with_aux=False: True)
    layers = [
        types.SimpleNamespace(
            akr_mhc=types.SimpleNamespace(ready=True), engram=None, mono=None
        )
        for _ in range(40)
    ]
    layers[1].engram = object()
    model = types.SimpleNamespace(
        layers=layers,
        end_layer=40,
        use_sequence_parallel=False,
        decoder_replay_layers=None,
        decoder_replay_start=40,
        akr_tail_ready=True,
    )
    layer_ids = range(40)
    assert akr_mhc.defer_aux(model, 37, layer_ids, 192)
    # Engram injects between the post-mix and the seam
    assert not akr_mhc.defer_aux(model, 1, layer_ids, 192)
    # the model tail emits the last one, on decode rows only
    assert akr_mhc.defer_aux(model, 40, layer_ids, 192)
    assert not akr_mhc.defer_aux(model, 40, layer_ids, 2048)
    routes(disabled=("mhc_seam",))
    assert not akr_mhc.defer_aux(model, 37, layer_ids, 192)


def test_indexer_route_skip_decode_ends_with_its_call(monkeypatch):
    cls = DeepseekV41ROCMAiterMLAAttention
    op = types.SimpleNamespace(skip_decode=False)
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.akr = object()
    layer.indexer = types.SimpleNamespace(indexer_op=op)
    seen = []

    def dispatch(*args):
        op.skip_decode = True
        return True

    monkeypatch.setattr(akr_indexer, "dispatch", dispatch)
    monkeypatch.setattr(
        cls.__mro__[1],
        "_sparse_indexer_and_attn",
        lambda *args: seen.append(op.skip_decode),
    )
    cls._sparse_indexer_and_attn(layer, None, 0, *[None] * 6)
    assert seen == [True] and not op.skip_decode


def _prefill_chunk(rows: int, width: int, k: int = 512):
    """A `_dense_prefill` call on CPU stand-ins: the scorer writes a fixed
    pattern; `prefill_topk` and the stock `_topk` are the callers' fakes."""
    layer = types.SimpleNamespace(
        q=torch.zeros(rows, 1),
        q_scale=torch.zeros(rows, 1),
        kv=None,
        weights=torch.zeros(rows, 1),
        block=64,
        candidates=None,
        topk_buffer=torch.full((rows, k + 8), -7, dtype=torch.int32),
        topk_tokens=k,
    )
    chunk = types.SimpleNamespace(token_start=0, token_end=rows, block_table=None)
    plan = types.SimpleNamespace(
        width=width,
        row_ends=torch.full((rows,), width, dtype=torch.int32),
        context_lens=None,
        query_start_loc=None,
        block_ends=None,
    )
    return layer, chunk, plan


@pytest.mark.parametrize("served", [True, False])
def test_prefill_topk_route_hook(monkeypatch, served):
    """`_dense_prefill` hands the chunk's logits, row ends and top-k rows to
    `prefill_topk` (rows 16-byte aligned) and runs the stock top-k only where
    it declines."""
    from vllm.v1.attention.ops import rocm_paged_mxfp4_indexer as ops

    rows, width = 4, 1001
    layer, chunk, plan = _prefill_chunk(rows, width)

    def scorer(*args, out_logits, **kwargs):
        out_logits.copy_(torch.arange(width, dtype=torch.float32).expand(rows, -1))

    monkeypatch.setattr(
        ops, "_aiter", lambda: types.SimpleNamespace(paged_mxfp4_mqa_logits=scorer)
    )
    stock, calls = [], []
    monkeypatch.setattr(
        ops, "_topk", lambda logits, ends, out, k: stock.append((out, k))
    )

    def prefill_topk(logits, row_ends, out):
        calls.append((logits, row_ends, out))
        if served:
            out.copy_(torch.topk(logits, out.shape[1]).indices.sort(dim=1).values)
        return served

    ops._dense_prefill(layer, chunk, plan, False, prefill_topk)
    ((logits, row_ends, out),) = calls
    assert logits.shape == (rows, width) and logits.stride(0) % 4 == 0
    assert row_ends is plan.row_ends and out.shape == (rows, 512)
    assert out.data_ptr() == layer.topk_buffer.data_ptr()
    if served:
        assert not stock
        assert torch.equal(
            out, torch.arange(width - 512, width, dtype=torch.int32).expand(rows, -1)
        )
    else:
        assert (
            len(stock) == 1
            and stock[0][0].data_ptr() == out.data_ptr()
            and stock[0][1] == 512
        )
    assert bool((layer.topk_buffer[:, 512:] == -7).all())


def test_prefill_topk_declines_off_range_calls(monkeypatch):
    """`PrefillTopk` serves chunks of `PREFILL_TOPK_MIN_ROWS`+ rows over
    `PREFILL_TOPK_MIN_ENTRIES`+ entries at k = 512 that the entry's blocker
    accepts; everything else returns False for the stock top-k."""
    served = []
    fake = types.ModuleType("amd_kernels.indexer")
    vars(fake).update(
        mxfp4_prefill_topk_blocker=lambda logits, ks, ke, out: (
            "no kernel" if logits.dtype != torch.float32 else None
        ),
        mxfp4_prefill_topk=lambda logits, ks, ke, out: served.append(ks.clone()),
    )
    monkeypatch.setitem(sys.modules, "amd_kernels", types.ModuleType("amd_kernels"))
    monkeypatch.setitem(sys.modules, "amd_kernels.indexer", fake)
    topk = akr_indexer.PrefillTopk(torch.device("cpu"))
    rows, width = akr_routes.PREFILL_TOPK_MIN_ROWS, akr_routes.PREFILL_TOPK_MIN_ENTRIES

    def call(r=rows, w=width, k=512, dtype=torch.float32):
        ends = torch.full((r,), w, dtype=torch.int32)
        return topk(
            torch.zeros(r, w, dtype=dtype), ends, torch.zeros(r, k, dtype=torch.int32)
        )

    assert not call(r=rows - 1) and not call(w=width - 1) and not call(k=256)
    assert not call(dtype=torch.float64)
    assert not served
    assert call() and call(r=2 * rows)
    assert [len(ks) for ks in served] == [rows, 2 * rows]
    assert all(int(ks.abs().sum()) == 0 for ks in served)


def test_prefill_topk_binds_without_attention_routes(monkeypatch):
    """Route `prefill_topk` binds the ROCm MXFP4 top-512 index layers on its
    own: it needs none of the attention routes' per-layer state (`akr`, None
    while those routes are off)."""
    fake = types.ModuleType("amd_kernels.indexer")
    vars(fake).update(mxfp4_prefill_topk_shapes=lambda: frozenset({(512,)}))
    monkeypatch.setitem(sys.modules, "amd_kernels", types.ModuleType("amd_kernels"))
    monkeypatch.setitem(sys.modules, "amd_kernels.indexer", fake)

    def attn(prefix, mxfp4=True, indexer=True):
        layer = DeepseekV41ROCMAiterMLAAttention.__new__(
            DeepseekV41ROCMAiterMLAAttention
        )
        torch.nn.Module.__init__(layer)
        layer.prefix, layer.akr = prefix, None
        layer.topk_indices_buffer = torch.zeros(1, 512, dtype=torch.int32)
        op = types.SimpleNamespace(prefill_topk=None, topk_tokens=512)
        layer.indexer = (
            types.SimpleNamespace(
                k_cache=types.SimpleNamespace(rocm_mxfp4=mxfp4),
                use_fp4_kv=True,
                indexer_op=op,
            )
            if indexer
            else None
        )
        return layer, op

    (a, op_a), (b, op_b), (c, _) = (
        attn("l2"),
        attn("l3", mxfp4=False),
        attn("l4", indexer=False),
    )
    akr_indexer.post_load_prefill_topk(
        types.SimpleNamespace(modules=lambda: [a, b, c]), False
    )
    assert isinstance(op_a.prefill_topk, akr_indexer.PrefillTopk)
    assert op_b.prefill_topk is None


# ---------------------------------------------------------------- GPU


def _gpu_ready() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950() or not rocm_aiter_ops.is_enabled():
        return False
    try:
        import amd_kernels.gemm as gemm
    except ImportError:
        return False
    return hasattr(gemm, "prepare_mxfp8_linear")


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().flatten(), b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


@pytest.fixture(scope="module")
def vllm_config():
    # without AITER the stock MXFP8 linears keep no preshuffled weight and the
    # stock routers and shared-expert activation take paths DSv4.1 on ROCm
    # does not serve
    if not _gpu_ready():
        pytest.skip("needs gfx950, the amd_kernels op entries and AITER")
    from vllm.config import ModelConfig
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.utils.network_utils import get_open_port

    model_config = ModelConfig(
        "deepseek-ai/DeepSeek-V4.1-Flash",
        language_model_only=True,
        max_model_len=4096,
    )
    cfg = VllmConfig(model_config=model_config)
    with set_current_vllm_config(cfg):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
        )
        initialize_model_parallel(1, 1)
        ROUTES.reset()
        assert ROUTES.routes() == frozenset(ROUTES.names)
        yield cfg
        ROUTES.reset()
        cleanup_dist_env_and_memory()


def _check_replay(fn, refill):
    """fn() captured once in a CUDA graph, replayed after refill() writes new
    inputs in place: the same result as an eager call on them."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        fn()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = fn()
    refill()
    graph.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(out, fn(), rtol=0, atol=0)


def _load_random(module: torch.nn.Module, seed: int) -> None:
    """Random MXFP8 codes and E8M0 scales, then the stock post-processing."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for p in module.parameters():
        if p.dtype == torch.float8_e4m3fn:
            values = torch.randn(p.shape, device="cuda", generator=gen) * 0.5
            p.data.copy_(values.to(p.dtype))
        elif p.element_size() == 1:
            # E8M0 scales of 32 x 32 blocks (2^-9 .. 2^-4), expanded per row
            # as the checkpoint loader does
            shape = (-(-p.shape[0] // 32), *p.shape[1:])
            blocks = torch.randint(118, 124, shape, device="cuda", generator=gen)
            rows = blocks.repeat_interleave(32, dim=0)[: p.shape[0]]
            p.data.copy_(rows.to(torch.uint8).view(p.dtype))
        else:
            p.data.copy_(torch.randn(p.shape, device="cuda", generator=gen) * 0.02)
    for sub in module.modules():
        method = getattr(sub, "quant_method", None)
        if method is not None:
            method.process_weights_after_loading(sub)


def _mxfp8_linear(vllm_config, n, k, prefix, seed, bmm_batch_size=None):
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.utils.torch_utils import set_default_torch_dtype

    with set_default_torch_dtype(torch.bfloat16):
        linear = ReplicatedLinear(
            k, n, bias=False, quant_config=vllm_config.quant_config, prefix=prefix
        ).cuda()
    if bmm_batch_size is not None:
        linear.bmm_batch_size = bmm_batch_size
    _load_random(linear, seed)
    return linear


def _codes(x: torch.Tensor):
    """`norm_dual`'s output form: MXFP8 rows whose scales are the first rows of a
    buffer padded to 32 rows."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    codes, scale = mxfp8_e4m3_quantize(x)
    m = x.shape[0]
    padded = torch.empty(
        (m + 31) // 32 * 32, scale.shape[1], dtype=torch.uint8, device=x.device
    )
    padded[:m] = scale.view(torch.uint8)
    return akr_routes.quant_activation(codes, padded[:m], x.dtype)


@pytest.mark.parametrize(
    "prefix, n, k, codes, m",
    [
        ("model.layers.0.attn.wq_a", 1792, 5120, False, 128),
        ("model.layers.2.attn.indexer.wq_b", 4096, 1280, True, 32),
        # the entry from 769 rows, AITER's GEMM on the same codes below
        ("model.layers.0.attn.wq_b", 32768, 1280, True, 768),
        ("model.layers.0.attn.wq_b", 32768, 1280, True, 769),
    ],
)
def test_dense_mxfp8_matches_stock(vllm_config, prefix, n, k, codes, m):
    """`dense_gemm` on bf16 rows or on `norm_dual`'s MXFP8 codes."""
    from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input

    linear = _mxfp8_linear(vllm_config, n, k, prefix, 1)
    gemm = akr_routes.mxfp8_linear(linear)
    assert not isinstance(gemm, str | None)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    if codes:
        assert takes_rocm_mxfp8_input(linear)
        x = _codes(x)
    out = akr_routes.linear_call(gemm, x)
    assert (out is not None) == (m != 768)
    if out is not None:
        ref, _ = linear(x)
        assert cos(out, ref) > 0.99999


def _e4m3_steps(a: torch.Tensor, b: torch.Tensor) -> int:
    """The largest distance between two e4m3 tensors in representable values
    (+0 and -0 being one)."""
    a, b = (t.view(torch.uint8).int() for t in (a, b))
    a, b = (torch.where(t >= 128, 128 - t, t) for t in (a, b))
    return int((a - b).abs().max())


@pytest.mark.parametrize("m", [79, 80, 260, 666])
def test_wq_b_rope_matches_stock(vllm_config, m):
    """`wq_b_rope` on `norm_dual`'s rows against the stock wq_b on them, then
    the stock q RoPE + fp8 cast and KV insert: with amd_kernels on (route
    `rope_insert`), the same fp8 q and KV cache bytes; with it off (the `_C`
    op), the same bytes but in the RoPE dims, which that op rounds in another
    fp32 order (one e4m3 value apart at most). None, having launched nothing,
    at the rows the entry declines (below 80 and 257-287) and on rows without
    the shuffled scales. The handoff from `norm_dual` under graph replay."""
    from vllm.models.deepseek_v41.amd import akr_attn
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention

    gen = torch.Generator(device="cuda").manual_seed(m)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    cache = torch.zeros(m // 32 + 4, 32, 512, dtype=torch.float8_e4m3fn, device="cuda")
    layer = types.SimpleNamespace(
        wq_b=_mxfp8_linear(vllm_config, 32768, 1280, "model.layers.0.attn.wq_b", 3),
        indexer=None,
        q_lora_rank=1280,
        n_local_heads=64,
        head_dim=512,
        eps=1e-6,
        q_norm=types.SimpleNamespace(weight=(1 + 0.1 * randn(1280)).bfloat16()),
        kv_norm=types.SimpleNamespace(weight=(1 + 0.1 * randn(512)).bfloat16()),
        accepts_unnormed_unroped_query=False,
        rotary_emb=types.SimpleNamespace(cos_sin_cache=randn(4096, 64)),
        swa_cache_layer=types.SimpleNamespace(prefix="swa", kv_cache=cache),
        _flashinfer_fp8_kv_scale=torch.ones(1, device="cuda"),
        _flashinfer_fp8_q_scale_inv=torch.ones(1, device="cuda"),
    )
    handle = akr_attn._prepare_wq_b_rope(layer)
    assert not isinstance(handle, str), handle
    layer.akr = types.SimpleNamespace(
        norm_dual=None, wq_b_rope=handle, rope_insert=True
    )
    x = randn(m, 1280 + 512).bfloat16()
    qr, kv = akr_attn.norm_dual(layer, x)
    positions = torch.randint(0, 4096, (m,), device="cuda", generator=gen)
    slots = torch.randperm(cache.shape[0] * 32, device="cuda", generator=gen)[:m]
    md = {
        "swa": types.SimpleNamespace(
            slot_mapping=slots, block_size=32, pcp_partitioned=False
        )
    }
    plain = akr_routes.quant_activation(qr.data, qr.scale, qr.orig_dtype)
    assert akr_attn.wq_b_rope_insert(layer, plain, kv, positions, md) is None
    q_fp8 = akr_attn.wq_b_rope_insert(layer, qr, kv, positions, md)
    assert (q_fp8 is not None) == (80 <= m <= 256 or m >= 288)
    if q_fp8 is None:
        return
    q = layer.wq_b(qr)[0].view(m, 64, 512)
    got = (q_fp8, cache.clone())
    cache.zero_()
    ref = (akr_attn.rope_insert(layer, q, kv, positions, md), cache.clone())
    for a, b in zip(got, ref):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    cache.zero_()
    ref = (
        DeepseekV4Attention._fused_qnorm_rope_kv_insert(layer, q, kv, positions, md),
        cache,
    )
    for a, b in zip(got, ref):
        assert torch.equal(
            a[..., :448].view(torch.uint8), b[..., :448].view(torch.uint8)
        )
        assert _e4m3_steps(a[..., 448:], b[..., 448:]) <= 1
    _check_replay(
        lambda: akr_attn.wq_b_rope_insert(
            layer, *akr_attn.norm_dual(layer, x), positions, md
        ).view(torch.uint8),
        x.normal_,
    )


def _attn(vllm_config, seed):
    """An attention layer's state with the wo_a / wo_b routes bound as at load."""
    from amd_kernels.gemm import prepare_mxfp8_grouped_gemm

    wo_a = _mxfp8_linear(
        vllm_config,
        8 * 1024,
        4096,
        "model.layers.0.attn.wo_a",
        seed,
        bmm_batch_size=8,
    )
    wo_b = _mxfp8_linear(vllm_config, 5120, 8192, "model.layers.0.attn.wo_b", seed + 1)
    w = getattr(wo_a, "weight_preshuffled", None)
    if w is None:
        pytest.skip("the stock wo_a kept no AITER-preshuffled weight")
    akr = types.SimpleNamespace(
        wo_a=prepare_mxfp8_grouped_gemm(w, wo_a.weight_scale, 8),
        wo_a_bf16=prepare_mxfp8_grouped_gemm(w, wo_a.weight_scale, 8, mxfp8_out=False),
        wo_b=akr_routes.mxfp8_linear(wo_b),
        want_codes=False,
    )
    assert not isinstance(akr.wo_a, str) and not isinstance(akr.wo_b, str | None)
    layer = types.SimpleNamespace(akr=akr, gemm_rs=None, n_local_groups=8)
    return layer, wo_a, wo_b


@pytest.mark.parametrize("m", [768, 769])
def test_wo_a_wo_b_chain_matches_stock(vllm_config, m):
    """The `wo_b` route through `akr_mla.wo_a_wo_b` (wo_a's bf16 output, then
    the dense entry) against the stock chain; None, having launched nothing,
    below 769 rows."""
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_mxfp8_wo_a_bmm

    layer, wo_a, wo_b = _attn(vllm_config, 7)
    qx = _codes(torch.randn(m, 8 * 4096, device="cuda", dtype=torch.bfloat16))
    out = akr_mla.wo_a_wo_b(layer, qx)
    assert (out is not None) == (m >= 769)
    if out is None:
        return
    assert out.shape == (m, 5120) and out.dtype == torch.bfloat16
    z = rocm_mxfp8_wo_a_bmm(qx.data, qx.scale, wo_a, 8, 1024)
    ref, _ = wo_b(z.flatten(1).contiguous())
    assert cos(out, ref) > 0.999

    def refill():
        new = _codes(torch.randn(m, 8 * 4096, device="cuda", dtype=torch.bfloat16))
        qx.data.copy_(new.data)
        qx.scale.copy_(new.scale)

    _check_replay(lambda: akr_mla.wo_a_wo_b(layer, qx), refill)


@pytest.mark.parametrize("m", [16, 1024])
def test_grouped_wo_a_matches_stock(vllm_config, m):
    """wo_a with the MXFP8 epilogue vs the stock grouped GEMM (bf16 out)."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
    )
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_mxfp8_wo_a_bmm

    layer, wo_a, _ = _attn(vllm_config, 4)
    assert akr_mla.wo_a_rows_ok(layer, m)
    qx = _codes(torch.randn(m, 8 * 4096, device="cuda", dtype=torch.bfloat16))
    z = akr_mla.wo_a(layer, qx)
    assert z is not None
    ref = rocm_mxfp8_wo_a_bmm(qx.data, qx.scale, wo_a, 8, 1024)
    out = dequant_mxfp8_to_bf16(z.data, z.scale)
    assert cos(out, ref.flatten(1)) > 0.999


def test_lm_head_matches_logits_processor(vllm_config):
    from amd_kernels.gemm import prepare_bf16_gemm

    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.models.deepseek_v41.amd import akr_draft

    weight = torch.randn(129280, H, device="cuda", dtype=torch.bfloat16) * 0.02
    head = types.SimpleNamespace(
        weight=weight,
        tp_size=1,
        akr_lm_head=prepare_bf16_gemm(weight, shuffle=False),
    )
    processor = LogitsProcessor(129280)
    x = torch.randn(128, H, device="cuda", dtype=torch.bfloat16)
    out = akr_draft.lm_head_logits(processor, head, x)
    assert out is not None and cos(out, x @ weight.T) > 0.9999
    # vLLM's dispatch wins at 64 rows
    assert akr_draft.lm_head_logits(processor, head, x[:64]) is None


def _eplb_experts(vllm_config):
    """MegaMoE experts of a 384-expert layer with 8 redundant slots, for the
    EPLB tables the router reads (their weights are never used)."""
    from vllm.models.deepseek_v4.amd.mega_moe import DeepseekV4AiterMegaMoEExperts

    return DeepseekV4AiterMegaMoEExperts(
        vllm_config,
        num_experts=392,
        top_k=6,
        hidden_size=64,
        intermediate_size=64,
        swiglu_limit=None,
        num_logical_experts=384,
    )


@pytest.fixture(scope="module")
def moe(vllm_config):
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    gate = GateLinear(
        input_size=H,
        output_size=384,
        bias=False,
        out_dtype=torch.float32,
        params_dtype=torch.bfloat16,
    ).cuda()
    gen = torch.Generator(device="cuda").manual_seed(5)
    gate.weight.data.copy_(torch.randn(384, H, device="cuda", generator=gen) * 0.05)
    gate.e_score_correction_bias = torch.randn(384, device="cuda", generator=gen) * 0.1
    gate.tid2eid = None
    gate.bias_vl = None
    module = types.SimpleNamespace(
        gate=gate,
        n_activated_experts=6,
        scoring_func="sqrtsoftplus",
        renormalize=True,
        routed_scaling_factor=1.5,
        image_sentinel_lo=0,
        experts=_eplb_experts(vllm_config),
    )
    module.akr_router = akr_moe._router(module)
    assert module.akr_router is not None and not isinstance(module.akr_router, str)
    return module


def _stock_router(moe, x):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        fused_topk_bias,
    )

    logits, _ = moe.gate(x)
    return fused_topk_bias(
        hidden_states=x,
        gating_output=logits,
        scoring_func="sqrtsoftplus",
        e_score_correction_bias=moe.gate.e_score_correction_bias,
        topk=6,
        renormalize=True,
        input_tokens=None,
        hash_indices_table=None,
        routed_scaling_factor=1.5,
        bias_vl=None,
        image_sentinel_lo=0,
    )


@pytest.mark.parametrize("m", [1, 1024, 1025])
def test_router_matches_stock(moe, m):
    x = torch.randn(m, H, device="cuda", dtype=torch.bfloat16)
    out = akr_moe.router_topk(moe, x)
    if m > 1024:
        assert out is None
        return
    assert out is not None
    weights, ids, placed = out
    assert not placed
    ref_weights, ref_ids = _stock_router(moe, x)
    # the 6th and 7th scores may tie within the GEMMs' fp32 rounding
    same = (ids.sort(dim=1).values == ref_ids.sort(dim=1).values).all(dim=1)
    assert same.float().mean() >= 0.99
    exact = (ids == ref_ids).all(dim=1)
    torch.testing.assert_close(weights[exact], ref_weights[exact], rtol=1e-4, atol=1e-5)
    _check_replay(lambda: akr_moe.router_topk(moe, x), x.normal_)


@pytest.mark.parametrize("record", [True, False])
def test_router_places_eplb_routes(moe, vllm_config, monkeypatch, record):
    """EPLB placement in the router: the physical slots and load counts of
    MegaMoE's own placement of the router's logical ids."""
    from vllm.distributed.eplb.eplb_state import compute_logical_maps

    m, num_logical, num_physical = 132, 384, 392
    gen = torch.Generator().manual_seed(3)
    phys2log = torch.cat(
        [torch.arange(num_logical), torch.randperm(num_logical, generator=gen)[:8]]
    )[torch.randperm(num_physical, generator=gen)]
    mapping, replicas = compute_logical_maps(phys2log[None], num_logical)
    experts = _eplb_experts(vllm_config)
    load = torch.zeros(1, num_physical, dtype=torch.int32, device="cuda")
    experts.set_eplb_state(0, load, mapping.cuda(), replicas.cuda())
    state = experts.eplb_state
    state.should_record_tensor = torch.tensor(record, device="cuda")
    state.num_unpadded_tokens_tensors = [
        torch.tensor(m - 4, dtype=torch.int32, device="cuda")
    ]
    x = torch.randn(m, H, device="cuda", dtype=torch.bfloat16)
    # the fixture's experts have no EPLB tables: logical ids
    out = akr_moe.router_topk(moe, x)
    assert out is not None
    weights, logical_ids, placed = out
    assert not placed
    _, ref_ids = experts.place_experts(weights, logical_ids)
    ref_load = load.clone()
    load.zero_()

    monkeypatch.setattr(moe, "experts", experts)
    out = akr_moe.router_topk(moe, x)
    assert out is not None
    eplb_weights, ids, placed = out
    assert placed
    torch.testing.assert_close(eplb_weights, weights, rtol=0, atol=0)
    torch.testing.assert_close(ids, ref_ids, rtol=0, atol=0)
    torch.testing.assert_close(load, ref_load, rtol=0, atol=0)


@pytest.fixture(scope="module")
def mlp(vllm_config):
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP
    from vllm.utils.torch_utils import set_default_torch_dtype

    hf = vllm_config.model_config.hf_config
    with set_default_torch_dtype(torch.bfloat16):
        module = DeepseekV4MLP(
            hidden_size=hf.hidden_size,
            intermediate_size=hf.moe_intermediate_size * hf.n_shared_experts,
            hidden_act=hf.hidden_act,
            swiglu_limit=hf.swiglu_limit,
            quant_config=vllm_config.quant_config,
            reduce_results=False,
            prefix="model.layers.5.ffn.shared_experts",
        ).cuda()
    _load_random(module, seed=3)
    gate_up = akr_moe._shared_gate_up(module)
    if gate_up is None or isinstance(gate_up, str):
        pytest.skip("the stock linears did not keep a preshuffled MXFP8 weight")
    module.akr = akr_moe.SharedExpert(module, gate_up)
    module.akr.warmup(module)
    return module


# up to 16 rows the "swiglu" plan, up to 192 the "stock" one, then off
@pytest.mark.parametrize("m", [16, 192, 193])
def test_shared_expert_matches_stock(mlp, m):
    """The mhc_ffn epilogue's input (gate_up + clamped SiLU-mul as MXFP8, here
    through the stock down) vs the stock chain."""
    gen = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, H, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.5
    ref = mlp(x)
    for x_quant in (None, _codes(x)):
        out = mlp.akr.chain(mlp, x, x_quant)
        if m > 192:
            assert out is None
            continue
        assert out is not None and out.shape == ref.shape and out.dtype == ref.dtype
        assert cos(out, ref) > 0.9999
    if m <= 192:
        _check_replay(lambda: mlp.akr.chain(mlp, x, None), x.normal_)


@pytest.fixture(scope="module")
def seam(vllm_config):
    from vllm.model_executor.layers.mhc import MHCPreDelayedOp

    gen = torch.Generator(device="cuda").manual_seed(0)
    fn = torch.randn(24, HC * H, device="cuda", generator=gen) * 0.02
    layer = types.SimpleNamespace(
        hc_attn_fn=fn,
        hc_ffn_fn=fn.flip(0).contiguous(),
        attn_norm=types.SimpleNamespace(
            weight=(1 + 0.1 * torch.randn(H, device="cuda", generator=gen)).bfloat16()
        ),
    )
    mhc = akr_mhc.AkrMhc(layer, vllm_config)
    mhc.post_load()
    assert mhc.ready
    return types.SimpleNamespace(mhc=mhc, layer=layer, stock=MHCPreDelayedOp())


def _seam_call(seam, m, *, ours, aux=False, quant=False):
    gen = torch.Generator(device="cuda").manual_seed(m)
    residual = (torch.randn(m, HC, H, device="cuda", generator=gen) * 2).bfloat16()
    sublayer_out = torch.randn(m, H, device="cuda", generator=gen).bfloat16()
    post = torch.sigmoid(torch.randn(m, HC, 1, device="cuda", generator=gen)) * 2
    comb = torch.softmax(torch.randn(m, HC, HC, device="cuda", generator=gen), -1)
    pre = torch.sigmoid(torch.randn(m, HC, device="cuda", generator=gen)) + 1e-6
    args = (
        residual,
        seam.layer.hc_ffn_fn,
        torch.tensor([0.5, 0.7, 0.9], device="cuda"),
        torch.linspace(-0.5, 0.5, 24, device="cuda"),
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
    )
    kwargs = dict(
        pre_mix=pre,
        norm_weight=seam.layer.attn_norm.weight,
        norm_eps=1e-6,
        sublayer_out=sublayer_out,
        post_layer_mix=post,
        comb_res_mix=comb,
    )
    if not ours:
        return seam.stock(*args, **kwargs)
    seam.mhc.want_aux, seam.mhc.want_quant = aux, quant
    return seam.mhc.pre(seam.stock, *args, **kwargs)


@pytest.mark.parametrize("m", [16, 384, 385])
def test_mhc_seam_matches_stock(seam, m):
    ref = _seam_call(seam, m, ours=False)
    out = _seam_call(seam, m, ours=True)
    for got, want in zip(out, ref):
        assert got.shape == want.shape and got.dtype == want.dtype
        assert cos(got, want) > 0.9999


@pytest.mark.parametrize("m", [16, 768])
def test_mhc_seam_extra_outputs(seam, m):
    """The stream mean (DSpark aux hidden state) at any row count, and the
    MXFP8 copy of the layer input for the MoE."""
    ref = _seam_call(seam, m, ours=False)
    out = _seam_call(seam, m, ours=True, aux=True, quant=m <= 384)
    assert cos(seam.mhc.last_aux, ref[0].float().mean(dim=1)) > 0.9999
    assert cos(out[3], ref[3]) > 0.9999
    if m <= 384:
        codes = seam.mhc.quant_output(torch.bfloat16)
        assert codes is not None and codes.data.shape == (m, H)


def test_prefill_topk_matches_stock_as_sets():
    """Route `prefill_topk` against the stock top-k (`_topk`) on a prefill
    chunk's logits: the same set of columns per row (the route's order is
    ascending, the stock kernel's unspecified)."""
    if not current_platform.is_rocm():
        pytest.skip("ROCm only")
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("gfx950 only")
    try:
        from amd_kernels.indexer import mxfp4_prefill_topk_shapes
    except ImportError:
        pytest.skip("amd_kernels not installed")
    if (512,) not in mxfp4_prefill_topk_shapes():
        pytest.skip("amd_kernels without the prefill top-512")
    from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import _topk

    topk = akr_indexer.PrefillTopk(torch.device("cuda"))
    gen = torch.Generator(device="cuda").manual_seed(0)
    for rows, width in ((128, 16384), (1859, 72256), (300, 70001)):
        pitch = (width + 3) // 4 * 4
        logits = torch.relu(torch.randn(rows, pitch, device="cuda", generator=gen))[
            :, :width
        ]
        ends = (width - rows + 1 + torch.arange(rows, device="cuda")).to(torch.int32)
        ours = torch.full((rows, 512), -7, dtype=torch.int32, device="cuda")
        stock = torch.full((rows, 512), -7, dtype=torch.int32, device="cuda")
        assert topk(logits, ends, ours)
        _topk(logits, ends, stock, 512)
        assert torch.equal(ours.sort(dim=1).values, stock.sort(dim=1).values)
        assert bool((ours[:, 1:] > ours[:, :-1]).all())
    small = torch.randn(64, 20000, device="cuda")
    assert not topk(
        small,
        torch.full((64,), 20000, dtype=torch.int32, device="cuda"),
        torch.empty(64, 512, dtype=torch.int32, device="cuda"),
    )


def test_prefill_topk_skips_candidate_masked_rows(monkeypatch):
    """A candidate consumer's dense walk masks its logits to the source's pool
    (mostly -inf rows): the stock top-k runs, `prefill_topk` is not asked."""
    from vllm.v1.attention.ops import rocm_paged_mxfp4_indexer as ops

    rows, width = 4, 1000
    layer, chunk, plan = _prefill_chunk(rows, width)
    layer.candidates = torch.zeros(rows, 8, dtype=torch.int32)
    monkeypatch.setattr(
        ops,
        "_aiter",
        lambda: types.SimpleNamespace(paged_mxfp4_mqa_logits=lambda *a, **k: None),
    )
    masked, stock = [], []
    monkeypatch.setattr(
        ops, "apply_candidate_mask", lambda *args: masked.append(args[0])
    )
    monkeypatch.setattr(ops, "_topk", lambda logits, ends, out, k: stock.append(out))

    def prefill_topk(logits, row_ends, out):
        raise AssertionError("asked on masked rows")

    ops._dense_prefill(layer, chunk, plan, False, prefill_topk)
    assert len(masked) == 1 and len(stock) == 1
