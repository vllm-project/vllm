# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route selection and per-call dispatch of DeepSeek-V4.1's amd_kernels routes.

CPU only: these guard the decisions that must agree across ranks or across
the target and draft models, not the kernels."""

import sys
import types

import pytest
import torch

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.config.kernel import AmdKernelsConfig
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor import amd_kernels_routes
from vllm.model_executor.layers import rocm_paged_mxfp4_indexer as indexer_layers
from vllm.models.deepseek_v41.amd import (
    akr_experts,
    akr_indexer,
    akr_mhc,
    akr_moe,
    akr_routes,
    akr_sample,
    akr_warmup,
    mono_decode,
)
from vllm.models.deepseek_v41.amd.akr_routes import ROUTES
from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention
from vllm.v1.attention.backends.mla import rocm_paged_mxfp4_indexer as indexer_backend
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerPrefillMetadata,
)
from vllm.v1.attention.ops import rocm_paged_mxfp4_indexer as indexer_ops

ALL = frozenset(ROUTES.names)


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


def test_warmup_switch_stays_out_of_compile_hash():
    on, off = AmdKernelsConfig(), AmdKernelsConfig(prefill_warmup=False)
    assert on.compile_factors() == off.compile_factors()
    assert on.compile_factors() != AmdKernelsConfig(indexer_max_ctx=4).compile_factors()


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


def test_prerequisites():
    on = ROUTES.resolve(True, ("wo_a",), True)
    assert "mhc_wo_b" not in on and "wo_b" not in on and "mhc_ffn" in on
    assert "wq_b" not in ROUTES.resolve(True, ("norm_dual",), True)
    assert "mhc_ffn" not in ROUTES.resolve(True, ("shared_expert",), True)
    on = ROUTES.resolve(True, ("mhc_seam",), True)
    assert not {"mhc_wo_b", "mhc_ffn"} & on and "mhc_tail" in on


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


def test_shared_expert_plan():
    assert akr_moe.shared_plan(193) is None
    kinds = {m: akr_moe.shared_plan(m) for m in (1, 16, 17, 192)}
    assert kinds == {1: "swiglu", 16: "swiglu", 17: "stock", 192: "stock"}
    codes = {m for m in range(1, 1025) if akr_moe.shared_takes_codes(m)}
    assert codes == set(range(1, 193))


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


def _model(end=40, replay=None):
    layers = [
        types.SimpleNamespace(
            akr_mhc=types.SimpleNamespace(ready=True), engram=None, mono=None
        )
        for _ in range(end)
    ]
    layers[1].engram = object()
    return types.SimpleNamespace(
        layers=layers,
        end_layer=end,
        use_sequence_parallel=False,
        decoder_replay_layers=replay,
        decoder_replay_start=end if replay is None else 20,
        akr_tail_ready=True,
    )


def test_aux_hidden_state_deferral(routes, monkeypatch):
    monkeypatch.setattr(akr_mhc, "seam_rows_ok", lambda m, with_aux=False: True)
    layer_ids = range(40)
    model = _model()
    assert akr_mhc.defer_aux(model, 37, layer_ids, 192)
    # Engram injects between the post-mix and the seam
    assert not akr_mhc.defer_aux(model, 1, layer_ids, 192)
    # the model tail emits the last one, on decode rows only
    assert akr_mhc.defer_aux(model, 40, layer_ids, 192)
    assert not akr_mhc.defer_aux(model, 40, layer_ids, 2048)
    assert not akr_mhc.defer_aux(_model(replay=object()), 40, layer_ids, 192)
    model.use_sequence_parallel = True
    assert not akr_mhc.defer_aux(model, 37, layer_ids, 192)
    routes(disabled=("mhc_seam",))
    assert not akr_mhc.defer_aux(_model(), 37, layer_ids, 192)


def test_mhc_step_plan_is_consumed_once():
    mhc = akr_mhc.AkrMhc.__new__(akr_mhc.AkrMhc)
    mhc._step = akr_mhc.Step(False, None, False)
    nxt = object()
    mhc.plan_step(want_aux=True, next_layer=nxt, chain_aux=True)
    assert mhc.begin_step() == akr_mhc.Step(True, nxt, True)
    assert mhc.begin_step() == akr_mhc.Step(False, None, False)


def test_prefill_warmup_sizes():
    # one size per AITER GEMM bucket above the captured sizes
    sizes = akr_warmup.gemm_sizes(32768, 1024)
    assert sizes[0] > 1024 and sizes[-1] == 32768
    assert len(sizes) == len(set(sizes)) == 272
    assert akr_warmup.model_sizes(32768, 1024)[0] == 1536
    assert akr_warmup.model_sizes(8192, 1024)[-1] == 8192
    assert akr_warmup.model_sizes(1024, 1024) == []


NEXT_N, HEADS, HEAD_DIM, TOPK = 6, 2, 64, 512
STOCK, ROUTE = 111, 333  # what each side's (stubbed) top-k launch writes


class _RouteTopk:
    """The `prepare_mxfp4_indexer_topk` handle of a candidate consumer."""

    op = "indexer"

    def blocker(self, q):
        return None

    def candidate_topk(self, *args, ragged):
        args[-1][:] = ROUTE


@pytest.fixture
def consumer(monkeypatch):
    """A candidate-consumer index layer with the `indexer` route bound as
    `akr_indexer.post_load` leaves it. The layer's own method, `dispatch`, the
    indexer op and the mono select are the real ones; the top-k launches of
    both sides only mark the rows they would write."""
    launches: list[int] = []

    def stock_topk(layer, *args, **kwargs):
        rows = layer.metadata.decode_row_lens.shape[0]
        layer.topk_buffer[:rows] = STOCK
        launches.append(rows)

    monkeypatch.setattr(indexer_ops, "_gather_decode", stock_topk)
    monkeypatch.setattr(indexer_ops, "_dense_decode", stock_topk)
    ragged = types.SimpleNamespace(mxfp4_indexer_ragged=types.SimpleNamespace)
    monkeypatch.setitem(sys.modules, "amd_kernels", types.ModuleType("amd_kernels"))
    monkeypatch.setitem(sys.modules, "amd_kernels.indexer", ragged)

    k_cache = types.SimpleNamespace(
        prefix="l.indexer.k_cache",
        kv_cache=torch.zeros(2, 128, HEAD_DIM // 2 + HEAD_DIM // 32, dtype=torch.uint8),
        compress_ratio=1,
    )
    topk_buffer = torch.zeros(256, TOPK, dtype=torch.int32)
    candidates = torch.zeros(256, 8, dtype=torch.int32)
    config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(max_model_len=4096)
    )
    monkeypatch.setattr(indexer_layers, "get_current_vllm_config", lambda: config)
    op = indexer_layers.RocmSparseMQAIndexer(
        k_cache, TOPK, HEAD_DIM, 0, topk_buffer, candidates, 8
    )

    def forward_q(qr, qr_scale, weights, positions, rotary_emb):
        rows = qr.shape[0]
        q = torch.zeros(rows, HEADS, HEAD_DIM // 2, dtype=torch.uint8)
        return q, torch.zeros(rows, HEADS, dtype=torch.int32), weights

    layer = DeepseekV41ROCMAiterMLAAttention.__new__(DeepseekV41ROCMAiterMLAAttention)
    torch.nn.Module.__init__(layer)
    state = akr_indexer.IndexerState(_RouteTopk(), 4096, candidates, write=False)
    state.buffers = akr_indexer.Buffers(torch.device("cpu"))
    layer.akr = types.SimpleNamespace(indexer=state, ragged_fresh=False)
    layer.indexer = types.SimpleNamespace(
        indexer_op=op,
        k_cache=k_cache,
        weights_proj=lambda normed: (torch.zeros(normed.shape[0], HEADS), None),
        forward_q=forward_q,
    )
    layer.compressor = layer.rotary_emb = layer.indexer_rotary_emb = None
    layer.compress_ratio = 1
    layer.topk_indices_buffer = topk_buffer
    layer.swa_cache_layer = types.SimpleNamespace(prefix="l.swa")
    layer.compressed_cache_prefix = "l.comp"
    layer.forward_mqa = lambda q, kv, positions, out: None
    return layer, launches


def _step(layer, requests, prefill_tokens=0):
    """Forward context of a step with `requests` uniform decode requests."""
    rows = requests * NEXT_N
    lens = torch.full((rows,), 4096, dtype=torch.int32)
    block_table = torch.zeros(rows, 4, dtype=torch.int32)
    indexer = indexer_backend.RocmMxfp4IndexerMetadata(
        seq_lens=lens,
        max_seq_len=4096,
        slot_mapping=torch.zeros(rows + prefill_tokens, dtype=torch.int64),
        num_decodes=requests,
        num_decode_tokens=rows,
        num_prefills=int(prefill_tokens > 0),
        num_prefill_tokens=prefill_tokens,
        decode=DeepSeekV32IndexerDecodeMetadata(
            block_table=block_table,
            seq_lens=lens[:, None],
            decode_lens=lens,
            requires_padding=False,
            schedule_metadata=torch.empty(0),
        ),
        prefill=DeepseekV32IndexerPrefillMetadata(chunks=[])
        if prefill_tokens
        else None,
        decode_row_lens=lens,
        decode_native=indexer_backend.native_decode(
            lens, block_table, [NEXT_N] * requests, NEXT_N, lens[::NEXT_N]
        ),
    )
    swa = types.SimpleNamespace(
        is_valid_token=torch.ones(rows, dtype=torch.bool), num_decode_tokens=rows
    )
    comp = types.SimpleNamespace(
        block_table=torch.zeros(requests, 4, dtype=torch.int32), block_size=128
    )
    metadata = {
        layer.indexer.k_cache.prefix: indexer,
        layer.swa_cache_layer.prefix: swa,
        layer.compressed_cache_prefix: comp,
    }
    return override_forward_context(
        ForwardContext(no_compile_layers={}, attn_metadata=metadata, slot_mapping={})
    )


def _stock_forward(layer, requests, prefill_tokens=0):
    """The stock forward's indexer and attention call of one step."""
    tokens = requests * NEXT_N + prefill_tokens
    q = torch.zeros(tokens, HEADS, HEAD_DIM // 2, dtype=torch.uint8)
    q_scale = torch.zeros(tokens, HEADS, dtype=torch.int32)
    with _step(layer, requests, prefill_tokens):
        layer._sparse_indexer_and_attn(
            torch.zeros(tokens, 8),
            q,
            q_scale,
            torch.zeros(tokens, HEADS),
            None,
            None,
            None,
            None,
        )


def _mono_select(layer, requests):
    """The mono decode layer's index selection of one step: it calls the
    indexer op itself, not through `akr_indexer.dispatch`."""
    rows = requests * NEXT_N
    x = torch.zeros(rows, 8)
    with _step(layer, requests):
        mono_decode._select(
            types.SimpleNamespace(attn=layer),
            torch.zeros(rows, dtype=torch.int64),
            x,
            x,
        )


@pytest.mark.parametrize("mono_first", [False, True])
def test_indexer_route_does_not_skip_the_mono_select_top_k(consumer, mono_first):
    """A step the `indexer` route served (60 rows, the last stock decode graph
    captured before the mono ones) must not turn off the decode top-k of the
    mono select steps after it: they would keep another layer's selection."""
    layer, launches = consumer
    buffer = layer.topk_indices_buffer
    if mono_first:
        _mono_select(layer, 8)
        assert launches == [48]
        launches.clear()
    _stock_forward(layer, 10)
    assert not launches and (buffer[:60] == ROUTE).all()
    for requests in (8, 1):
        rows = requests * NEXT_N
        _mono_select(layer, requests)
        assert launches == [rows] and (buffer[:rows] == STOCK).all()
        launches.clear()


def test_indexer_route_skips_only_its_own_step_stock_decode_rows(consumer):
    """On a step with prefill rows the stock op still runs after the route:
    it must leave the decode rows the route wrote and reset the prefill rows,
    also when the call raises."""
    layer, launches = consumer
    op = layer.indexer.indexer_op
    buffer = layer.topk_indices_buffer
    # from 128 decode rows on, the stock op would reset them to -1
    _stock_forward(layer, 22, prefill_tokens=8)
    assert not launches and not op.skip_decode
    assert (buffer[:132] == ROUTE).all() and (buffer[132:140] == -1).all()

    def failing_attention(q, kv, positions, out):
        assert op.skip_decode
        raise RuntimeError("attention")

    layer.forward_mqa = failing_attention
    with pytest.raises(RuntimeError, match="attention"):
        _stock_forward(layer, 22, prefill_tokens=8)
    assert not op.skip_decode
