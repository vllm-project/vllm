# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 mono decode layer runs only where its kernels are exact:
decode-only steps of at most MAX_ROWS rows (MAX_ROWS_GFX942 on gfx942) with
causal SWA windows, eager or in a FULL graph. A PIECEWISE capture is replayed
for mixed batches, so it must never record the mono launches. Layers outside
the whole-layer kernels run the FFN launch on the same steps, from wo_b's
unreduced output."""

import sys
from collections import defaultdict
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.models.deepseek_v41.amd import mono_decode as md
from vllm.platforms import current_platform

M = 6


class _Runner:
    def __init__(self):
        self.calls = []
        self.draft = None
        self.plain_fp8_kv = False
        self.merge = False

    def merges(self, rows):
        return self.merge

    def forward(self, *args, **kwargs):
        self.calls.append((args, {**kwargs, "draft_runner": self.draft}))
        return ("mono outputs",)

    def first_pre_mix(self, rows):
        return torch.zeros(rows, 4)

    def ffn(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return ("ffn outputs",)


def _layer(comp="comp", indexer=None):
    cache = lambda: torch.zeros(4, 128 * md.RECORD, dtype=torch.uint8)  # noqa: E731
    attn = SimpleNamespace(
        swa_cache_layer=SimpleNamespace(prefix="swa", kv_cache=cache()),
        compressed_cache_prefix=comp,
        topk_indices_buffer=torch.zeros(64, 512, dtype=torch.int32),
        compress_ratio=1,
        indexer=indexer,
        _compressed_kv_cache=cache,
    )
    return SimpleNamespace(attn=attn, engram=None, hc_mult=4)


def _swa(**overrides):
    fields = dict(
        num_prefills=0,
        num_decodes=1,
        num_decode_tokens=M,
        decode_swa_width=md.SWA_WIDTH,
        decode_swa_indices=torch.zeros(64, 1, md.SWA_WIDTH, dtype=torch.int32),
        decode_swa_lens=torch.zeros(64, dtype=torch.int32),
        token_to_req_indices=torch.zeros(64, dtype=torch.int32),
        slot_mapping=torch.zeros(64, dtype=torch.int64),
        block_size=32,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _inputs(rows=M):
    return dict(
        x=torch.zeros(rows, 5120, dtype=torch.bfloat16),
        positions=torch.zeros(rows, dtype=torch.int64),
        residual=torch.zeros(rows, 4, 5120, dtype=torch.bfloat16),
        post_mix=torch.zeros(rows, 4, 1),
        res_mix=torch.zeros(rows, 4, 4),
        pre_mix=torch.zeros(rows, 4),
    )


@pytest.fixture
def run(monkeypatch):
    """Call the mono path for one layer under a forward context built from
    `mode` and `metadata`; returns (result, runner calls)."""

    def _run(
        mode=CUDAGraphMode.FULL,
        metadata=None,
        ffn_only=False,
        entry=None,
        layer=None,
        max_rows=md.MAX_ROWS,
        mono=None,
        merges=False,
        **inputs,
    ):
        # The row limit depends on the GPU (MAX_ROWS_GFX942 on gfx942), so the
        # test sets it and does not ask the GPU of the machine it runs on.
        monkeypatch.setattr(md, "_max_rows", lambda: max_rows)
        if metadata is None:
            metadata = {
                "swa": _swa(),
                "comp": SimpleNamespace(block_size=128, block_table=None),
            }
        fc = SimpleNamespace(cudagraph_runtime_mode=mode, attn_metadata=metadata)
        runner = _Runner()
        runner.merge = merges
        monkeypatch.setattr(md, "is_forward_context_available", lambda: True)
        monkeypatch.setattr(md, "get_forward_context", lambda: fc)

        def pick(device, draft=None, plain_fp8_kv=False):
            runner.draft = draft
            runner.plain_fp8_kv = plain_fp8_kv
            return runner

        monkeypatch.setattr(md, "_mono_runner", pick)
        monkeypatch.setattr(md.MonoDecodeLayer, "weights", lambda self, layer: None)
        args = {**_inputs(), **inputs}
        mono = mono or md.MonoDecodeLayer(ffn_only)
        if (entry or ("ffn" if ffn_only else "layer")) == "ffn":
            # x stands for wo_b's unreduced output; the first layer's attention
            # has no compressed cache
            part, _ = args.pop("x"), args.pop("positions")
            return mono.ffn(_layer(comp=None), part, **args), runner.calls
        return mono(layer or _layer(), **args), runner.calls

    return _run


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_decode_step_runs_mono(run, mode):
    out, calls = run(mode)
    assert out == ("mono outputs",) and len(calls) == 1
    args, kwargs = calls[0]
    # the caches reach the kernels as [blocks, block, record] bytes
    assert args[8].shape == (4, 32, md.RECORD) and args[8].stride() == (
        128 * md.RECORD,
        md.RECORD,
        1,
    )
    assert kwargs["comp_cache"].shape == (4, 128, md.RECORD)
    assert kwargs["fold"] and "select" not in kwargs


def test_first_layer_runs_mono_from_the_embedding(run):
    """The first layer's residual is the embedding broadcast to the four
    streams, which K1 takes as it is (no owed post to fold)."""
    out, calls = run(residual=None, post_mix=None, res_mix=None, pre_mix=None)
    assert out == ("mono outputs",) and len(calls) == 1
    args, kwargs = calls[0]
    assert args[2].shape == (M, 4, 5120) and not kwargs["fold"]


DRAFT_WIDTH = 192  # the DSpark draft's non-causal SWA rows: window 128 + 5 drafts


def _draft(**overrides):
    """A DSpark draft layer's mono path, and the metadata its step carries."""
    layer = _layer(comp=None)
    layer.attn.compress_ratio = 0
    swa = _swa(
        decode_swa_width=DRAFT_WIDTH,
        decode_swa_indices=torch.zeros(64, 1, DRAFT_WIDTH, dtype=torch.int32),
    )
    mono = md.MonoDecodeLayer(draft=True, experts=128, topk=3, swa_width=DRAFT_WIDTH)
    return dict(layer=layer, mono=mono, metadata={"swa": swa}, **overrides)


def test_draft_layer_runs_mono_on_its_own_runner(run):
    out, calls = run(**_draft())
    assert out == ("mono outputs",) and len(calls) == 1
    assert calls[0][0][9].stride(0) == DRAFT_WIDTH  # the non-causal SWA rows
    assert calls[0][1]["draft_runner"] is not None  # not the target's runner


def test_draft_first_layer_takes_the_broadcast_embedding(run):
    """The draft hands its first layer the embedding already repeated to the
    hc copies: K1 takes it as the settled residual."""
    x = torch.zeros(M, 4, 5120, dtype=torch.bfloat16)
    out, calls = run(
        **_draft(residual=None, post_mix=None, res_mix=None, pre_mix=None, x=x)
    )
    assert out == ("mono outputs",)
    args, kwargs = calls[0]
    assert args[1].shape == (M, 5120) and args[2] is x and not kwargs["fold"]


def test_draft_and_target_layers_take_only_their_own_swa_rows(run):
    causal = {"swa": _swa(), "comp": SimpleNamespace(block_size=128)}
    out, calls = run(**{**_draft(), "metadata": causal})
    assert out is None and not calls
    target = {"swa": _draft()["metadata"]["swa"], "comp": causal["comp"]}
    out, calls = run(metadata=target)
    assert out is None and not calls


def test_index_source_selects_between_the_kernels(run):
    """An index source hands the runner its compressor and indexer to run
    between K1 and K2."""
    out, calls = run(layer=_layer(indexer=object()))
    assert out == ("mono outputs",) and callable(calls[0][1]["select"])


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs a GPU")
def test_index_source_compressor_writes_its_main_cache_rows():
    calls = []
    rotary, indexer_rotary = object(), object()

    class Compressor:
        fused_wkv_wgate = SimpleNamespace(
            weight=torch.randn(4, 16, dtype=torch.bfloat16, device="cuda")
        )

        def __call__(self, kv_score, positions, *args, **kwargs):
            calls.append(("compress", kv_score.dtype, args))
            return "latent"

        def insert_cache(self, *args):
            calls.append(("insert_cache",))

    indexer = SimpleNamespace(
        _produce_k=lambda latent, positions, rope: calls.append(
            ("produce_k", latent, rope)
        ),
        weights_proj=lambda normed: ("weights", None),
        forward_q=lambda qr, qr_scale, weights, positions, rope: ("q", None, weights),
        indexer_op=lambda *args: calls.append(("indexer_op",)),
    )
    attn = SimpleNamespace(
        compressor=Compressor(),
        indexer=indexer,
        rotary_emb=rotary,
        indexer_rotary_emb=indexer_rotary,
    )
    normed = torch.randn(7, 16, dtype=torch.bfloat16, device="cuda")
    md._select(
        SimpleNamespace(attn=attn), torch.arange(7, device="cuda"), normed, normed
    )

    assert calls == [
        ("compress", torch.float32, (rotary,)),
        ("produce_k", "latent", indexer_rotary),
        ("indexer_op",),
    ]


needs_gpu = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs a GPU"
)


class _Fork:
    """Stands in for `execute_in_parallel`: runs the default function, then the
    side ones, and records how the fork was asked for."""

    def __init__(self):
        self.forks = []

    def __call__(self, default_fn, aux_fns, start, done, streams, **kwargs):
        self.forks.append((len(aux_fns), streams, kwargs.get("enable", False)))
        return default_fn(), [fn() for fn in aux_fns]


def _index_layer(calls, *, source):
    """An index layer's attention for `select`; `calls` records its launches."""
    indexer = SimpleNamespace(
        weights_proj=lambda x: (calls.append("weights_proj"), ("weights", None))[1],
        forward_q=lambda qr, scale, w, pos, rope: (
            calls.append("forward_q"),
            ("q", "q_scale", w),
        )[1],
        _produce_k=lambda latent, pos, rope: calls.append(("produce_k", rope)),
        indexer_op=lambda *args: calls.append(("indexer_op", args[1])),
    )

    class Compressor:
        fused_wkv_wgate = SimpleNamespace(
            weight=torch.zeros(4, 16, dtype=torch.bfloat16, device="cuda")
        )

        def __call__(self, kv_score, positions, rope, **kwargs):
            calls.append(("compress", rope, kwargs))
            return "latent"

    attn = SimpleNamespace(
        compressor=Compressor() if source else None,
        indexer=indexer,
        rotary_emb="rope",
        indexer_rotary_emb="indexer_rope",
        aux_stream_list=["s0", "s1", "s2"],
        ln_events=["e0", "e1", "e2", "e3"],
    )
    return SimpleNamespace(attn=attn)


@pytest.fixture
def select(monkeypatch):
    """`index_select.select` of a layer, with side streams or without; the
    forks it asks for."""
    from vllm.models.deepseek_v41.amd import index_select

    def go(layer, side_streams):
        fork = _Fork()
        monkeypatch.setattr(index_select, "execute_in_parallel", fork)
        monkeypatch.setattr(
            index_select,
            "_side_streams",
            lambda attn: attn.aux_stream_list if side_streams else None,
        )
        normed = torch.zeros(6, 16, dtype=torch.bfloat16, device="cuda")
        index_select.select(layer, torch.arange(6), normed, normed)
        return fork.forks

    return go


@needs_gpu
def test_index_source_runs_its_chains_in_order_without_side_streams(select):
    calls: list = []
    assert select(_index_layer(calls, source=True), False) == [(1, None, False)]
    assert calls == [
        ("compress", "rope", {}),
        ("produce_k", "indexer_rope"),
        "weights_proj",
        "forward_q",
        ("indexer_op", ("q", "q_scale")),
    ]


@needs_gpu
def test_index_source_forks_its_query_chain(select):
    calls: list = []
    assert select(_index_layer(calls, source=True), True) == [(1, ["s0"], True)]
    assert calls[-1] == ("indexer_op", ("q", "q_scale"))


@needs_gpu
def test_index_consumer_has_one_chain(select):
    calls: list = []
    assert select(_index_layer(calls, source=False), True) == []
    assert calls == ["weights_proj", "forward_q", ("indexer_op", ("q", "q_scale"))]


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("tuned", [False, True])
@pytest.mark.parametrize("rows", [6, 24, 48])
def test_index_qx_bytes_sit_last_in_the_scratch(tp, tuned, rows):
    """K1's QX8B region (an index source's E8M0 qr scale bytes) is placed after
    every other region, so no region moves where it is not used, and it is
    disjoint from them."""
    from vllm.models.deepseek_v41.amd.mono.layer import scratch_layout

    layout = scratch_layout(rows, tp, tuned=tuned, front=tuned)
    off, nbytes = layout["qx8b"]
    assert nbytes == rows * 1280 // 32
    others = [(o, o + n) for k, (o, n) in layout.items() if k != "qx8b"]
    assert off >= max(end for _, end in others)


@pytest.mark.parametrize("takes", [True, False])
def test_index_select_gives_the_indexer_k1s_mxfp8_qr(takes):
    """K1's MXFP8 qr (data, scale bytes) is the indexer wq_b's input when that
    projection reads a pre-quantized activation; else it gets the bf16 qr."""
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )
    from vllm.models.deepseek_v41.amd import index_select

    seen: list = []

    def forward_q(qr, scale, w, pos, rope):
        seen.append(qr)
        return ("q", "q_scale", w)

    indexer = SimpleNamespace(
        _mono_takes_mxfp8_qr=takes,  # as `_takes_mxfp8_qr` caches it
        weights_proj=lambda x: ("weights", None),
        forward_q=forward_q,
        indexer_op=lambda *args: None,
    )
    layer = SimpleNamespace(
        attn=SimpleNamespace(
            compressor=None, indexer=indexer, indexer_rotary_emb="rope"
        )
    )
    normed = torch.zeros(6, 16, dtype=torch.bfloat16)
    qr = torch.zeros(6, 1280, dtype=torch.bfloat16)
    data = torch.zeros(6, 1280, dtype=torch.float8_e4m3fn)
    scale = torch.zeros(6, 40, dtype=torch.uint8)
    index_select.select(layer, torch.arange(6), normed, qr, (data, scale))
    (got,) = seen
    if not takes:
        assert got is qr
        return
    assert isinstance(got, QuantizedActivation)
    assert got.data is data and got.scale is scale
    assert got.quant_key == kMxfp8Dynamic
    assert got.orig_dtype == torch.bfloat16 and got.orig_shape == qr.shape


def test_padded_decode_step_runs_mono(run):
    """A FULL graph pads the step to its capture size: the kernels take it and
    skip the pad rows (their slot is -1)."""
    swa = _swa(num_decode_tokens=M - 2)
    comp = SimpleNamespace(block_size=128, block_table=None)
    out, calls = run(metadata={"swa": swa, "comp": comp})
    assert out == ("mono outputs",) and len(calls) == 1


@pytest.mark.parametrize(
    "case",
    [
        dict(mode=CUDAGraphMode.PIECEWISE),
        dict(
            metadata={
                "swa": _swa(num_prefills=1),
                "comp": SimpleNamespace(block_size=128),
            }
        ),
        dict(
            metadata={
                "swa": _swa(decode_swa_width=256),
                "comp": SimpleNamespace(block_size=128),
            }
        ),
        dict(
            metadata={
                "swa": _swa(num_decode_tokens=M + 1),
                "comp": SimpleNamespace(block_size=128),
            }
        ),
        dict(metadata={}),  # a profile / dummy run: no attention metadata
        dict(**_inputs(md.MAX_ROWS + 6)),
        # a later pipeline stage's first layer: its stream arrives without
        # the mixes
        dict(residual=None, x=torch.zeros(M, 4, 5120, dtype=torch.bfloat16)),
    ],
    ids=[
        "piecewise",
        "prefill",
        "noncausal-window",
        "tokens-past-rows",
        "no-metadata",
        "rows",
        "stage-input",
    ],
)
def test_other_steps_take_the_original_path(run, case):
    out, calls = run(**case)
    assert out is None and not calls


def _link(case):
    layer, nxt = _layer(), _layer()
    layer.attn.layer_id, nxt.attn.layer_id = 0, 1
    layer.mono, nxt.mono = md.MonoDecodeLayer(), md.MonoDecodeLayer()
    md.link_layers([layer, nxt])
    kwargs = case(layer, nxt) or {}
    md.link_layers([layer, nxt], blocked=(2,))
    return dict(layer=layer, mono=layer.mono, merges=True) | kwargs


@pytest.mark.parametrize(
    ("case", "defers"),
    [
        pytest.param(lambda layer, nxt: None, True, id="linked"),
        pytest.param(lambda layer, nxt: dict(merges=False), False, id="width"),
        pytest.param(
            lambda layer, nxt: setattr(nxt, "engram", object()),
            False,
            id="next-engram",
        ),
        pytest.param(
            lambda layer, nxt: setattr(nxt.attn, "layer_id", 2), False, id="next-aux"
        ),
        pytest.param(
            lambda layer, nxt: setattr(nxt, "mono", md.MonoDecodeLayer(True)),
            False,
            id="next-ffn",
        ),
        pytest.param(
            lambda layer, nxt: setattr(nxt, "mono", md.MonoDecodeLayer(draft=True)),
            False,
            id="next-draft",
        ),
        pytest.param(
            lambda layer, nxt: setattr(nxt.attn.swa_cache_layer, "prefix", "other"),
            False,
            id="next-declines",
        ),
        pytest.param(
            lambda layer, nxt: setattr(layer, "_forward_hooks", {0: print}),
            False,
            id="hook",
        ),
        pytest.param(
            lambda layer, nxt: setattr(nxt, "_forward_pre_hooks", {0: print}),
            False,
            id="next-pre-hook",
        ),
    ],
)
def test_layer_defers_k2_to_the_next_layers_k1(run, case, defers):
    out, calls = run(**_link(case))
    assert out == ("mono outputs",) and calls[0][1]["defer"] is defers


def _logged(events, name, out=lambda x, *args: x):
    def call(*args):
        events.append(name)
        return out(*args)

    return call


def _engram_layer(monkeypatch, run, events):
    layer = _layer()
    layer.mhc_post = _logged(events, "mhc_post")
    layer.engram = _logged(events, "engram")
    layer.engram.layer_hash_index = 0
    run(layer=layer, engram_hashes=torch.zeros(M, 2, dtype=torch.int64))


def _layers(events, n):
    return [_logged(events, f"layer {i}", lambda x, *args: (x,) * 5) for i in range(n)]


def _target_model(monkeypatch, events, **attrs):
    from vllm.models.deepseek_v41.amd import model as model_mod

    pp = SimpleNamespace(is_first_rank=True, is_last_rank=False)
    monkeypatch.setattr(model_mod, "get_pp_group", lambda: pp)
    model = SimpleNamespace(
        layers=_layers(events, 4),
        start_layer=0,
        end_layer=4,
        aux_hidden_state_layers=(2,),
        decoder_replay_layers=None,
        mhc_post=_logged(events, "mhc_post", lambda x, *args: x.unsqueeze(1)),
        use_sequence_parallel=False,
        use_mega_moe=False,
        engram_hash=None,
        _link_mono=lambda: None,
        **attrs,
    )
    cls = model_mod.DeepseekV4Model
    model._run_layers = lambda *args, **kwargs: cls._run_layers(model, *args, **kwargs)
    return cls, model, torch.zeros(M, 8)


def _target_forward(monkeypatch, run, events):
    cls, model, x = _target_model(monkeypatch, events, decoder_replay_start=4)
    cls.forward(model, None, x, None, inputs_embeds=x)


def _target_replay_layers(monkeypatch, run, events):
    cls, model, x = _target_model(monkeypatch, events, decoder_replay_start=2)
    cls._run_replay_layers(model, x, x, None, x, x, x, x)


def _draft_forward(monkeypatch, run, events):
    from vllm.models.deepseek_v41.amd import dspark

    monkeypatch.setattr(
        dspark.DeepseekV4DecoderLayer, "_hc_collapse", lambda x, pre_mix: x
    )
    layers = _layers(events, 1)
    layers[-1].mhc_post = _logged(events, "mhc_post")
    model = SimpleNamespace(
        layers=layers,
        use_sequence_parallel=False,
        fused_glue=False,
        hc_mult=4,
        _mono_linked=True,
    )
    dspark.DSparkDeepseekV4Model.forward(model, None, torch.zeros(M), torch.zeros(M, 8))


@pytest.mark.parametrize(
    ("case", "want"),
    [
        pytest.param(
            lambda monkeypatch, run, events: run(mode=CUDAGraphMode.PIECEWISE),
            ["flush"],
            id="declines",
        ),
        pytest.param(
            lambda monkeypatch, run, events: run(
                residual=None, x=torch.zeros(M, 4, 5120, dtype=torch.bfloat16)
            ),
            ["flush"],
            id="stage-input",
        ),
        pytest.param(
            lambda monkeypatch, run, events: run(ffn_only=True, entry="layer"),
            ["flush"],
            id="ffn-layer",
        ),
        pytest.param(_engram_layer, ["flush", "mhc_post", "engram"], id="engram"),
        pytest.param(
            _target_forward,
            ["layer 0", "layer 1", "flush", "mhc_post"]
            + ["layer 2", "layer 3", "flush", "mhc_post"],
            id="target-forward",
        ),
        pytest.param(
            _target_replay_layers,
            ["flush", "mhc_post", "layer 2", "layer 3", "flush", "mhc_post"],
            id="target-replay-layers",
        ),
        pytest.param(
            _draft_forward, ["layer 0", "flush", "mhc_post"], id="draft-forward"
        ),
    ],
)
def test_reading_a_layers_outputs_flushes_a_deferred_k2(monkeypatch, run, case, want):
    events: list[str] = []
    pending = SimpleNamespace(pending=True, flush=lambda: events.append("flush"))
    monkeypatch.setattr(md, "_runner", pending)
    case(monkeypatch, run, events)
    assert events == want


def _linear():
    """A dense linear whose weights vLLM processes at load."""
    return SimpleNamespace(
        weight=object(),
        weight_scale=object(),
        quant_method=SimpleNamespace(process_weights_after_loading=lambda layer: None),
    )


# The routed experts and picks a token of the target's MoE layers and of the
# DSpark draft's 3 layers (dspark_n_routed_experts, dspark_num_experts_per_tok).
TARGET_ROUTING = (384, 6)
DRAFT_ROUTING = (128, 3)


def _decoder_layer(engram=None, routing=TARGET_ROUTING, **attn):
    attn = (
        dict(
            layer_id=21,
            compressor=None,
            indexer=None,
            compress_ratio=1,
            kv_mxfp8=False,
            kv_cache_dtype="fp8_ds_mla",
        )
        | {name: _linear() for name in md.ATTN_LINEARS_942}
        | attn
    )
    backend = Mxfp4MoeBackend.AITER_MXFP4_BF16
    # On gfx942, create wraps process_weights_after_loading to copy the experts.
    quant_method = SimpleNamespace(
        mxfp4_backend=backend,
        weight_dtype="mxfp4",
        activation_key=None,
        process_weights_after_loading=lambda layer: None,
    )
    ffn = SimpleNamespace(
        experts=SimpleNamespace(
            routed_experts=SimpleNamespace(quant_method=quant_method)
        ),
        shared_experts=SimpleNamespace(gate_up_proj=_linear(), down_proj=_linear()),
        gate=SimpleNamespace(tid2eid=None),
        n_routed_experts=routing[0],
        n_activated_experts=routing[1],
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
        scoring_func="sqrtsoftplus",
        renormalize=True,
    )
    return SimpleNamespace(
        attn=SimpleNamespace(**attn),
        ffn=ffn,
        engram=engram,
        use_sequence_parallel=False,
        fuse_seam_norm=True,
    )


def _indexer():
    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41RocmMxfp4Indexer

    return object.__new__(DeepseekV41RocmMxfp4Indexer)


@pytest.mark.parametrize(
    "layer, path",
    [
        (_decoder_layer(), "whole"),
        (_decoder_layer(compress_ratio=0), "whole"),
        (_decoder_layer(engram=object()), "whole"),
        (_decoder_layer(compressor=object(), indexer=_indexer()), "whole"),
        (_decoder_layer(indexer=_indexer()), "whole"),
        (_decoder_layer(compressor=object()), "ffn"),
        (_decoder_layer(indexer=object()), "ffn"),
        (_decoder_layer(kv_cache_dtype="auto"), "ffn"),
        (_decoder_layer(layer_id=40), None),
    ],
    ids=[
        "standard",
        "window",
        "engram",
        "kv-source",
        "index-source",
        "compressor-only",
        "other-indexer",
        "kv",
        "draft",
    ],
)
def test_layers_take_whole_or_ffn_launch(monkeypatch, layer, path):
    """The whole-layer kernels serve every backbone layer of the checkpoint (an
    index source's compressor and indexer run between them); a layer outside
    them keeps vLLM's attention and runs its FFN half as one launch."""
    _deployment(monkeypatch)
    mono = md.MonoDecodeLayer.create(layer, _config())
    got = None if mono is None else "ffn" if mono.ffn_only else "whole"
    assert got == path


@pytest.mark.parametrize(
    "layer, path",
    [
        (_decoder_layer(kv_cache_dtype="fp8_e4m3"), "whole"),
        (_decoder_layer(kv_cache_dtype="fp8_e4m3", compress_ratio=0), "whole"),
        (
            _decoder_layer(
                kv_cache_dtype="fp8_e4m3", compressor=object(), indexer=_indexer()
            ),
            "whole",
        ),
        (_decoder_layer(kv_cache_dtype="fp8_e4m3", kv_mxfp8=True), "ffn"),
        (_decoder_layer(kv_cache_dtype="fp8_e4m3", compressor=object()), "ffn"),
    ],
    ids=["standard", "window", "kv-source", "mxfp8-record", "compressor-only"],
)
def test_plain_fp8_kv_layers(monkeypatch, layer, path):
    """A plain fp8 KV cache (--kv-cache-dtype fp8_e4m3) takes the whole-layer
    kernels on gfx950 too; every layer, the FFN-only ones included, records it
    for the runner the layers share."""
    _deployment(monkeypatch)
    mono = md.MonoDecodeLayer.create(layer, _config(cache_dtype="fp8_e4m3"))
    got = None if mono is None else "ffn" if mono.ffn_only else "whole"
    assert got == path
    assert mono is not None and mono.plain_fp8_kv


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_decode_step_runs_ffn_launch(run, mode):
    out, calls = run(mode, ffn_only=True, metadata={"swa": _swa()})
    assert out == ("ffn outputs",) and len(calls) == 1
    assert calls[0][0][1].shape == (M, 5120)  # wo_b's unreduced output
    assert calls[0][1] == {"topk": TARGET_ROUTING[1]}


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("draft", [False, True])
def test_merge_widths_cover_every_step_width(tp, draft):
    """K2 of a layer and K1 of the next run as one launch at every step width
    of 1..8 requests (6 rows a request, 5 for the draft's layers), and at the
    one and two request widths of 6 drafts (7 and 14 rows, 6 and 12 for the
    draft's layers)."""
    from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS
    from vllm.models.deepseek_v41.amd.mono.layer import SLICES

    step = 5 if draft else 6
    widths = md.MERGE_WIDTHS[(tp, draft)]
    six = step + 1
    assert widths == tuple(sorted({*range(step, md.MAX_ROWS + 1, step), six, 2 * six}))
    assert all(SLICES + 2 * rows <= BLOCKS for rows in widths)


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_ug_groups_are_one_or_two(tp):
    from vllm.models.deepseek_v41.amd.mono.runner import ug_groups_at

    groups = {ug_groups_at(tp, rows) for rows in range(1, md.MAX_ROWS + 1)}
    assert groups <= {1, 2}
    if tp == 2:  # the tuned ratio-2 builds are built for 2 groups
        assert groups == {2}


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("rows", [6, 12, 24, 48])
def test_down_y_units_and_lds_budget(monkeypatch, tp, rows):
    """The MoE down stage by queue units (`moe.run_down_y`): its units tile the
    hidden rows, its regions exist only with the flag, and its LDS fits."""
    pytest.importorskip("flydsl")
    from vllm.models.deepseek_v41.amd.mono.common.plan import WAVES
    from vllm.models.deepseek_v41.amd.mono.stages import moe
    from vllm.models.deepseek_v41.amd.mono.stages.dims import Dims
    from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import (
        MoeBuild,
        route_shape,
    )

    d = Dims(tp)
    tasks, blocks = moe.down_y_wave_tasks(d), moe.down_y_unit_blocks(d)
    assert tasks % 2 == 0 and tasks // 2 <= moe.DOWN_R_MAX
    assert blocks * WAVES * tasks == moe.DOWN_TASKS
    key = MoeBuild(tokens=rows, tp=tp)
    monkeypatch.setenv("VLLM_DSV41_MONO_DOWN_Y", "0")
    assert not any(n in moe.scratch_layout(key) for n in ("dy", "sdo", "dnq"))
    monkeypatch.setenv("VLLM_DSV41_MONO_DOWN_Y", "1")
    assert all(n in moe.scratch_layout(key) for n in ("dy", "sdo", "dnq"))
    rs = route_shape(key)
    assert moe.shared_down_units(rs) * moe.shared_down_tasks(rs) == moe.DOWN_TASKS
    assert moe.stage_lds(rows, rs)["words"]["all"] * 4 <= 160 * 1024
    # `load_mid_rows` polls code position p = group % 4 * steps + group // 4
    steps, groups = d.inter // 128, d.inter // 32
    assert {p % steps * 4 + p // steps for p in range(groups)} == set(range(groups))


def test_record_view_covers_both_kv_layouts():
    """The kernels index a cache as bytes: fp8_ds_mla records, or the rows of a
    per-tensor fp8_e4m3 cache, in place."""
    plain = torch.zeros(3, 32, md.PLAIN_ROW, dtype=torch.float8_e4m3fn)
    view = md._record_view(plain, 32, plain_fp8_kv=True)
    assert view.dtype == torch.uint8 and view.shape == plain.shape
    assert view.data_ptr() == plain.data_ptr() and view.stride() == plain.stride()
    records = torch.zeros(3, 32 * md.RECORD, dtype=torch.uint8)
    assert md._record_view(records, 32).shape == (3, 32, md.RECORD)


def test_ffn_layer_never_runs_whole(run):
    out, calls = run(ffn_only=True, entry="layer")
    assert out is None and not calls


@pytest.mark.parametrize(
    "case",
    [
        dict(mode=CUDAGraphMode.PIECEWISE),
        dict(metadata={"swa": _swa(num_prefills=1)}),
        dict(metadata={"swa": _swa(num_decode_tokens=M + 1)}),
        dict(metadata={}),
        dict(**_inputs(md.MAX_ROWS + 6)),
    ],
    ids=["piecewise", "prefill", "tokens-past-rows", "no-metadata", "rows"],
)
def test_other_steps_reduce_wo_b_themselves(run, case):
    """None: the layer all-reduces wo_b's partial and runs the FFN as before."""
    case.setdefault("metadata", {"swa": _swa()})
    out, calls = run(ffn_only=True, **case)
    assert out is None and not calls


def _config(monokernel=True, cache_dtype="auto", **parallel):
    parallel = (
        dict(enable_expert_parallel=False, enable_eplb=False, data_parallel_size=1)
        | parallel
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                num_hidden_layers=40,
                dspark_n_routed_experts=DRAFT_ROUTING[0],
                dspark_num_experts_per_tok=DRAFT_ROUTING[1],
            )
        ),
        parallel_config=SimpleNamespace(**parallel),
        kernel_config=SimpleNamespace(monokernel=monokernel),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
    )


def _deployment(monkeypatch, cdna=4, cus=256, tp=2, target=None):
    """A deployment the kernels take (the runner module stubbed: no FlyDSL).
    `target` is the architecture FlyDSL compiles for, by default the GPU's."""
    import vllm.platforms.rocm as rocm

    monkeypatch.delenv("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4", raising=False)
    monkeypatch.setattr(rocm, "get_cdna_version", lambda: cdna)
    monkeypatch.setattr(md, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(md, "_compute_units", lambda: cus)
    gpu = "gfx942" if cdna == 3 else "gfx950"
    monkeypatch.setattr(md, "_gpu_arch", lambda: gpu)
    arch = ModuleType("vllm.models.deepseek_v41.amd.mono.common.arch")
    arch.target_arch = lambda: target or gpu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, arch.__name__, arch)
    # On gfx942, create builds the top-k extension with hipcc. These tests do
    # not need it, so they skip the build.
    from vllm.models.deepseek_v41.amd import ops
    from vllm.models.deepseek_v41.amd.ops import topk

    monkeypatch.setattr(topk, "build", lambda: True)
    # create records --monokernel for the gfx942 helper ops. The test puts the
    # recorded value back afterwards, so that no later test sees this one's.
    monkeypatch.setattr(ops, "_monokernel", ops._monokernel)
    name = "vllm.models.deepseek_v41.amd.mono.runner"
    runner = ModuleType(name)
    runner.BLOCKS = 256  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, name, runner)


def test_off_without_the_flag(monkeypatch):
    """No --monokernel: no mono layer, whatever the deployment."""
    _deployment(monkeypatch)
    assert (
        md.MonoDecodeLayer.create(_decoder_layer(), _config(monokernel=False)) is None
    )


@pytest.mark.parametrize("on", [True, False])
def test_create_records_the_flag_for_the_gfx942_helpers(monkeypatch, on):
    """The gfx942 decode helpers (amd/ops) run in forward passes, where vLLM's
    current config is not set, so create records --monokernel for them."""
    from vllm.models.deepseek_v41.amd import ops

    _deployment(monkeypatch, cdna=3, tp=4)
    md.MonoDecodeLayer.create(_decoder_layer(), _config(monokernel=on))
    assert ops._monokernel is on


@pytest.mark.parametrize("cdna", [2, 5])
def test_opt_in_outside_the_kernels_cdna_raises(monkeypatch, cdna):
    _deployment(monkeypatch, cdna=cdna)
    with pytest.raises(ValueError, match="needs CDNA3/4"):
        md.MonoDecodeLayer.create(_decoder_layer(), _config())


@pytest.mark.parametrize(
    "cdna, tp, target", [(3, 4, "gfx950"), (4, 2, "gfx942")], ids=["gfx942", "gfx950"]
)
def test_opt_in_with_another_arch_for_flydsl_raises(monkeypatch, cdna, tp, target):
    """An ARCH environment variable that names another architecture than the
    GPU's would make FlyDSL build kernels that do not match the weight copies,
    so the opt-in stops the server."""
    _deployment(monkeypatch, cdna=cdna, tp=tp, target=target)
    with pytest.raises(ValueError, match=f"makes it compile for {target}"):
        md.MonoDecodeLayer.create(_decoder_layer(), _config())


def _other_backend():
    layer = _decoder_layer()
    experts = layer.ffn.experts.routed_experts
    experts.quant_method.mxfp4_backend = Mxfp4MoeBackend.TRITON
    return layer


def _fp8_experts():
    """A Quark FP8 checkpoint, as `weight_dtype` names it on its MoE method."""
    layer = _decoder_layer()
    qm = layer.ffn.experts.routed_experts.quant_method
    qm.weight_dtype = "fp8"
    return layer


def _mxfp4_activation_experts():
    """An MXFP4 checkpoint that asks for MXFP4 activations."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Dynamic,
    )

    layer = _decoder_layer()
    qm = layer.ffn.experts.routed_experts.quant_method
    qm.activation_key = kMxfp4Dynamic
    return layer


@pytest.mark.parametrize(
    "case, match",
    [
        (dict(parallel=dict(enable_expert_parallel=True)), "no expert"),
        (dict(parallel=dict(data_parallel_size=2)), "no expert"),
        (dict(parallel=dict(enable_eplb=True)), "no expert"),
        (dict(a4w4=True), "A8W4"),
        (dict(layer=_other_backend), "AITER_MXFP4_BF16"),
        (dict(cus=128), "256 compute units"),
        (
            dict(cdna=3, layer=_fp8_experts),
            "MXFP4 routed experts, not 'fp8'",
        ),
        (
            dict(cdna=3, layer=_mxfp4_activation_experts),
            "needs an MXFP8 MoE activation",
        ),
    ],
    ids=[
        "expert-parallel",
        "data-parallel",
        "eplb",
        "a4w4",
        "moe-backend",
        "cus",
        "fp8-experts",
        "mxfp4-activation",
    ],
)
def test_opt_in_outside_the_kernels_moe_raises(monkeypatch, case, match):
    """The kernels read all 384 experts on each rank in AITER's A8W4 layout, with
    all 256 CTAs resident: any other deployment is an error, not garbage."""
    _deployment(monkeypatch, cdna=case.get("cdna", 4), cus=case.get("cus", 256))
    if case.get("a4w4"):
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4", "1")
    layer = case.get("layer", _decoder_layer)()
    with pytest.raises(ValueError, match=match):
        md.MonoDecodeLayer.create(layer, _config(**case.get("parallel", {})))


@pytest.mark.parametrize("rows, runs", [(md.MAX_ROWS_GFX942, True), (48, False)])
def test_gfx942_decode_steps_of_up_to_42_rows(run, rows, runs):
    """On gfx942 the kernels take steps of up to MAX_ROWS_GFX942 rows. A step of
    48 rows, which gfx950 takes, runs vLLM's path there."""
    swa = _swa(num_decode_tokens=rows)
    comp = SimpleNamespace(block_size=128, block_table=None)
    out, calls = run(
        metadata={"swa": swa, "comp": comp},
        max_rows=md.MAX_ROWS_GFX942,
        **_inputs(rows),
    )
    assert (out == ("mono outputs",)) == runs and len(calls) == int(runs)


def _kind(mono):
    if mono is None:
        return None
    return f"ffn top {mono.topk}" if mono.ffn_only else "whole"


def _indexer_942():
    from vllm.models.deepseek_v41.attention import DeepseekV4Indexer

    return object.__new__(DeepseekV4Indexer)


@pytest.mark.parametrize(
    "layer, kind",
    [
        (_decoder_layer(), "whole"),
        (_decoder_layer(compress_ratio=0), "whole"),
        (_decoder_layer(compress_ratio=0, engram=object()), "whole"),
        (_decoder_layer(engram=object()), "whole"),
        (_decoder_layer(compressor=object(), indexer=_indexer_942()), "whole"),
        (_decoder_layer(indexer=_indexer_942()), "whole"),
        (_decoder_layer(compressor=object()), "ffn top 6"),
        (_decoder_layer(indexer=object()), "ffn top 6"),
        (_decoder_layer(kv_cache_dtype="auto"), "ffn top 6"),
        (_decoder_layer(layer_id=40, routing=DRAFT_ROUTING), "ffn top 3"),
        (_decoder_layer(layer_id=40), None),
    ],
    ids=[
        "standard",
        "first",
        "window-engram",
        "engram",
        "kv-source",
        "index-source",
        "compressor-only",
        "other-indexer",
        "kv",
        "draft",
        "draft-target-routing",
    ],
)
def test_gfx942_layers(monkeypatch, layer, kind):
    """On gfx942 every backbone layer runs whole, as on gfx950. Its index
    layers have vLLM's FP8 indexer, because the MXFP4 indexer cache needs
    CDNA4. The DSpark draft layers run the FFN launch with the draft's routing
    of 128 experts and top 3."""
    _deployment(monkeypatch, cdna=3, tp=4)
    assert _kind(md.MonoDecodeLayer.create(layer, _config())) == kind


def test_gfx942_plain_fp8_kv_takes_ffn_launch(monkeypatch):
    """Plain fp8 rows are served on gfx950 only: on gfx942 such a layer keeps
    vLLM's attention and runs the FFN launch, on a runner without plain_fp8_kv."""
    _deployment(monkeypatch, cdna=3, tp=4)
    layer = _decoder_layer(kv_cache_dtype="fp8_e4m3")
    mono = md.MonoDecodeLayer.create(layer, _config(cache_dtype="fp8_e4m3"))
    assert mono is not None and _kind(mono) == "ffn top 6" and not mono.plain_fp8_kv


def test_gfx942_tp2_runs_vllm_path(monkeypatch):
    """The gfx942 kernels are built for TP4 only. At TP2 every layer runs
    vLLM's path, and that is not an error."""
    _deployment(monkeypatch, cdna=3, tp=2)
    assert md.MonoDecodeLayer.create(_decoder_layer(), _config()) is None


def test_gfx942_takes_any_moe_backend(monkeypatch):
    """The gfx942 kernels read their own copies of the experts, made before
    vLLM's MoE backend converts them, so a backend other than AITER_MXFP4_BF16
    is not an error there."""
    _deployment(monkeypatch, cdna=3, tp=4)
    assert _kind(md.MonoDecodeLayer.create(_other_backend(), _config())) == "whole"


@pytest.mark.parametrize(
    "make, copied",
    [
        (_decoder_layer, ("gate_up_proj", "down_proj", *md.ATTN_LINEARS_942)),
        (
            lambda: _decoder_layer(layer_id=40, routing=DRAFT_ROUTING),
            ("gate_up_proj", "down_proj"),
        ),
    ],
    ids=["standard", "draft"],
)
def test_gfx942_copies_dense_linears_at_load(monkeypatch, make, copied):
    """On gfx942 the kernels' copies of the dense linears are made when vLLM
    processes each linear's weights at load, so that vLLM counts them as model
    memory when it sizes the KV cache. A draft layer runs vLLM's attention, so
    its attention linears get no copies."""
    _deployment(monkeypatch, cdna=3, tp=4)
    weights942 = ModuleType("vllm.models.deepseek_v41.amd.mono.weights942")
    weights942.linear_copy = lambda w, s: ("copy", w, s)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, weights942.__name__, weights942)
    layer = make()
    assert md.MonoDecodeLayer.create(layer, _config()) is not None
    sh = layer.ffn.shared_experts
    linears = {"gate_up_proj": sh.gate_up_proj, "down_proj": sh.down_proj}
    linears |= {name: getattr(layer.attn, name) for name in md.ATTN_LINEARS_942}
    for linear in linears.values():
        linear.quant_method.process_weights_after_loading(linear)
    made = {name for name, linear in linears.items() if hasattr(linear, "mono942")}
    assert made == set(copied)
    for name in copied:
        linear = linears[name]
        assert linear.mono942 == ("copy", linear.weight, linear.weight_scale)


def test_gfx942_copies_the_checkpoint_before_online_requantization(monkeypatch):
    """With `--quantization-config`, an online method requantizes the MXFP8
    checkpoint at load and replaces its weights. The kernels read the MXFP8
    weights, so the copy is made from the checkpoint before the method runs.
    The layerwise loader runs the method as each layer loads and the model
    loader calls it again at the end, which keeps the first copies."""
    _deployment(monkeypatch, cdna=3, tp=4)
    weights942 = ModuleType("vllm.models.deepseek_v41.amd.mono.weights942")
    weights942.linear_copy = lambda w, s: ("copy", w, s)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, weights942.__name__, weights942)

    def requantize(layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        layer.weight, layer.weight_scale = object(), object()
        layer._already_called_process_weights_after_loading = True

    layer = _decoder_layer()
    linear = layer.attn.wq_b
    linear.quant_method = SimpleNamespace(
        requantization_source=object(), process_weights_after_loading=requantize
    )
    assert md.MonoDecodeLayer.create(layer, _config()) is not None
    checkpoint = (linear.weight, linear.weight_scale)
    for _ in range(2):
        linear.quant_method.process_weights_after_loading(linear)
        assert linear.weight is not checkpoint[0]
        assert linear.mono942 == ("copy", *checkpoint)


def test_gfx942_reload_writes_the_copies_in_place(monkeypatch):
    """A reload of the weights (reload_weights, or a weight update in RL) runs
    process_weights_after_loading again. The kernels and captured CUDA graphs
    read the first copies by their addresses, so the copies of the reload are
    written into the first copies instead of replacing them."""
    _deployment(monkeypatch, cdna=3, tp=4)
    weights942 = ModuleType("vllm.models.deepseek_v41.amd.mono.weights942")
    weights942.linear_copy = lambda w, s: (w.clone(), s.clone())  # type: ignore[attr-defined]
    weights942.moe_copies = lambda w13, w13_s, w2, w2_s, inter: tuple(  # type: ignore[attr-defined]
        t.clone() for t in (w13, w13_s, w2, w2_s)
    )
    monkeypatch.setitem(sys.modules, weights942.__name__, weights942)
    layer = _decoder_layer()
    assert md.MonoDecodeLayer.create(layer, _config()) is not None
    experts, linear = layer.ffn.experts.routed_experts, layer.attn.wo_a

    def load(value):
        u8 = dict(dtype=torch.uint8)
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            setattr(experts, name, torch.full((2, 4), value, **u8))
        linear.weight = torch.full((4, 8), value, **u8)
        linear.weight_scale = torch.full((4, 1), value, **u8)
        for module in (experts, linear):
            module.quant_method.process_weights_after_loading(module)

    load(1)
    first = (experts.mono942, linear.mono942)
    load(2)
    assert experts.mono942 is first[0] and linear.mono942 is first[1]
    assert all(bool((t == 2).all()) for t in (*first[0], *first[1]))


# With --monokernel on gfx942 the indexer layer and the DSpark draft sampling
# run gfx942 launches from the model folder. vLLM's ROCm indexer op and its
# DSpark speculator loop stay as they are, and they run every step that the
# gfx942 code does not take.


@pytest.mark.parametrize(
    "case, gfx942_path",
    [
        ("decode", True),
        ("profiling", False),
        ("prefill", False),
        ("mixed", False),
        ("no rows", False),
        ("writes its own K", False),
        ("without the flag", False),
    ],
)
def test_gfx942_indexer_runs_vllm_op_off_decode_steps(monkeypatch, case, gfx942_path):
    """Only a step of only decode rows, whose K cache the model already wrote,
    takes the gfx942 decode path. The profiling run, prefill and mixed steps,
    a layer that writes its own K cache and a process without --monokernel on
    gfx942 call vLLM's op with the same arguments."""
    from vllm.models.deepseek_v41.amd.ops import sparse_indexer as si

    prefills, decodes = {"prefill": (1, 0), "mixed": (1, 1), "no rows": (0, 0)}.get(
        case, (0, 1)
    )
    meta = SimpleNamespace(num_prefills=prefills, num_decodes=decodes)
    attn_metadata = None if case == "profiling" else {"idx": meta}
    monkeypatch.setattr(si, "DeepseekV32IndexerMetadata", SimpleNamespace)
    monkeypatch.setattr(
        si, "get_forward_context", lambda: SimpleNamespace(attn_metadata=attn_metadata)
    )
    monkeypatch.setattr(si, "enabled", lambda: case != "without the flag")
    calls = []

    def vllm_op(*args, **kwargs):
        calls.append(("vllm", args, kwargs))
        return "vllm"

    def decode_step(*args):
        calls.append(("gfx942", args, {}))
        return "gfx942"

    monkeypatch.setattr(si, "rocm_aiter_sparse_attn_indexer", vllm_op)
    monkeypatch.setattr(si, "_decode_step", decode_step)
    buffer = torch.zeros(6, 512, dtype=torch.int32)
    args = (torch.zeros(6, 4), "idx", torch.zeros(1), torch.zeros(1), None)
    args += (torch.zeros(1), 128, "ue8m0", 512, 128, 1024, 1024, buffer)
    kwargs = dict(
        skip_k_cache_insert=case != "writes its own K",
        compress_ratio=4,
        candidate_blocks=None,
        candidate_block_size=0,
        candidate_write=False,
    )
    out = si.gfx942_sparse_attn_indexer(*args, **kwargs)
    assert out == ("gfx942" if gfx942_path else "vllm")
    assert len(calls) == 1
    if not gfx942_path:
        assert calls[0][1] == args and calls[0][2] == kwargs


@pytest.mark.parametrize(
    "monokernel, gfx942, takes_gfx942_indexer",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_rocm_attention_takes_the_gfx942_indexer_with_the_flag(
    monkeypatch, monokernel, gfx942, takes_gfx942_indexer
):
    """The attention builds its indexer before the mono decode layer records
    the flag for ops.enabled(), so it reads --monokernel from the config of
    the model that is being built. Without the flag, and on gfx950, the layer
    keeps vLLM's indexer."""
    import vllm.platforms.rocm as rocm_platform
    from vllm.models.deepseek_v41.amd import rocm
    from vllm.models.deepseek_v41.amd.ops.sparse_indexer import (
        Gfx942SparseAttnIndexer,
    )
    from vllm.models.deepseek_v41.attention import DeepseekV4Indexer

    config = SimpleNamespace(kernel_config=SimpleNamespace(monokernel=monokernel))
    monkeypatch.setattr(rocm, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(rocm_platform, "on_gfx942", lambda: gfx942)
    attn_cls = rocm.DeepseekV41ROCMAiterMLAAttention
    indexer_cls = attn_cls._indexer_cls(
        attn_cls.__new__(attn_cls), SimpleNamespace(rocm_mxfp4=False)
    )
    expected = (
        rocm.DeepseekV41Gfx942Indexer if takes_gfx942_indexer else DeepseekV4Indexer
    )
    assert indexer_cls is expected
    assert rocm.DeepseekV41Gfx942Indexer.attn_cls is Gfx942SparseAttnIndexer


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm attention")
@pytest.mark.parametrize("cdna_version", [3, 4])
def test_rocm_attention_wo_a_with_online_quant(
    default_vllm_config, dist_init, monkeypatch, cdna_version
):
    """With online quantization (`--quantization-config`) of the MXFP8
    checkpoint, CDNA3 builds wo_a on the checkpoint's method, since its
    einsum path reads the MXFP8 weight itself; the other layers keep the
    online quantization. The other CDNA versions read the MXFP8 block scales
    too, so a requantized wo_a is refused."""
    import vllm.platforms.rocm as rocm_platform
    from vllm.config.model import ModelConfig
    from vllm.config.quantization import _ONLINE_SHORTHANDS
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
    from vllm.models.deepseek_v41.amd import rocm
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention
    from vllm.models.deepseek_v41.quant_config import (
        DeepseekV4FP8Config,
        _mxfp8_linear_method_cls,
    )

    monkeypatch.setattr(rocm_platform, "get_cdna_version", lambda: cdna_version)
    default_vllm_config.model_config = ModelConfig(dtype="bfloat16")
    quant_config = DeepseekV4FP8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        }
    )
    online_config = OnlineQuantizationConfig(_ONLINE_SHORTHANDS["fp8_per_channel"])
    quant_config.online_quantization_config = online_config
    attn_cls = rocm.DeepseekV41ROCMAiterMLAAttention

    wo_a = DeepseekV4GroupedWoA(
        512,
        512,
        n_groups=2,
        bias=False,
        quant_config=attn_cls._wo_a_quant_config(quant_config),
        return_bias=False,
        prefix="model.layers.0.attn.wo_a",
    )

    assert quant_config.online_quantization_config is online_config
    if cdna_version == 3:
        assert type(wo_a.quant_method) is _mxfp8_linear_method_cls()
    else:

        def build_wo_a(self, *args, **kwargs):
            torch.nn.Module.__init__(self)
            self.wo_a = wo_a

        monkeypatch.setattr(DeepseekV4Attention, "__init__", build_wo_a)
        with pytest.raises(ValueError, match="only supported on CDNA3"):
            attn_cls(default_vllm_config)


def test_cdna4_monokernel_refuses_requantized_linears(monkeypatch):
    """With wo_a in the online config's `ignore`, the other linears the CDNA4
    kernels read as MXFP8 are still requantized, so --monokernel refuses."""
    _deployment(monkeypatch)
    layer = _decoder_layer()
    linear = layer.ffn.shared_experts.gate_up_proj
    linear.prefix = "model.layers.0.ffn.shared_experts.gate_up_proj"
    linear.quant_method.requantization_source = object()
    with pytest.raises(ValueError, match="gate_up_proj on CDNA4"):
        md.MonoDecodeLayer.create(layer, _config())


@pytest.mark.parametrize(
    "cdna, monokernel, taken",
    [
        (4, False, True),
        (4, True, True),
        (3, True, True),
        (3, False, False),
        (2, True, False),
    ],
)
def test_swa_decode_meta_runs_on_gfx950_and_gfx942_with_the_flag(
    monkeypatch, cdna, monokernel, taken
):
    """swa_decode_meta builds a decode batch's SWA metadata on CDNA4 (gfx950),
    and on CDNA3 (gfx942) with --monokernel. Otherwise the builder keeps
    vLLM's build."""
    import vllm.platforms.rocm as rocm_platform
    from vllm.models.deepseek_v41.amd import ops, rocm
    from vllm.models.deepseek_v41.amd.ops import swa_decode_meta

    monkeypatch.setattr(swa_decode_meta, "_ON_GFX950", cdna == 4)
    monkeypatch.setattr(ops, "current_platform", SimpleNamespace(is_rocm=lambda: True))
    monkeypatch.setattr(rocm_platform, "get_cdna_version", lambda: cdna)
    monkeypatch.setattr(ops, "_monokernel", ops._monokernel)
    ops.record_monokernel(_config(monokernel=monokernel))
    launches = []
    monkeypatch.setattr(
        swa_decode_meta, "launch", lambda *args, noncausal: launches.append(noncausal)
    )
    ints = lambda *shape: torch.zeros(shape, dtype=torch.int32)  # noqa: E731
    builder = SimpleNamespace(
        decode_threshold=M,
        window_size=md.SWA_WIDTH,
        block_size=128,
        decode_swa_indices=ints(64, 1, md.SWA_WIDTH),
        decode_swa_lens=ints(64),
        is_valid_token=torch.zeros(64, dtype=torch.bool),
        token_to_req_indices=ints(64),
        no_replay_start=ints(2),
        decode_swa_ragged_indices_buffer=ints(64 * md.SWA_WIDTH),
        decode_swa_ragged_indptr_buffer=ints(65),
        decode_swa_ragged_counts_buffer=ints(64),
        build_tile_scheduler=lambda rows: defaultdict(lambda: None),
        _build_deepseek_v4_metadata=lambda *args: {},
    )
    query_start_loc = torch.tensor([0, M], dtype=torch.int32)
    cam = SimpleNamespace(
        causal=True,
        max_query_len=M,
        num_reqs=1,
        num_actual_tokens=M,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=torch.tensor([1000], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([1000], dtype=torch.int32),
        slot_mapping=torch.arange(M),
        block_table_tensor=ints(1, 8),
        token_to_req_indices=lambda buffer: buffer[:M],
    )
    out = swa_decode_meta.build(
        builder, 0, cam, False, None, rocm.DeepseekV41ROCMAiterSparseSWAMetadata
    )
    # No later test may see this test's cached gate.
    ops.record_monokernel(_config(monokernel=False))
    assert launches == ([False] if taken else [])
    assert (out is not None) is taken


def test_dspark_speculator_asks_the_draft_model_first():
    """A draft model that samples a step itself returns True, and vLLM's
    loop then does not run. The stub speculator has none of the loop's
    buffers, so the loop would fail here."""
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    calls = []

    def sample_sequential(s, n, h):
        calls.append((s, n, h))
        return True

    spec = DSparkSpeculator.__new__(DSparkSpeculator)
    spec._draft_topk = None
    spec.model = SimpleNamespace(sample_sequential=sample_sequential)
    hidden = torch.zeros(4, 8)
    DSparkSpeculator._sample_sequential(spec, 2, hidden)
    assert calls == [(spec, 2, hidden)]


@pytest.mark.parametrize(
    "cdna, monokernel, rows, taken",
    [
        (4, True, 5, True),
        (4, True, 6, False),
        (3, True, 8, True),
        (4, False, 1, False),
    ],
)
def test_dspark_draft_model_samples_with_fused_markov(
    monkeypatch, cdna, monokernel, rows, taken
):
    """The DSv4.1 draft model answers the speculator with fused_markov, which
    returns False for a step that the fused launches do not take."""
    import vllm.platforms.rocm as rocm_platform
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )
    from vllm.models.deepseek_v41.amd import dspark, ops
    from vllm.models.deepseek_v41.amd.ops import fused_markov
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    monkeypatch.setattr(ops, "current_platform", SimpleNamespace(is_rocm=lambda: True))
    monkeypatch.setattr(rocm_platform, "get_cdna_version", lambda: cdna)
    monkeypatch.setattr(ops, "_monokernel", ops._monokernel)
    ops.record_monokernel(_config(monokernel=monokernel))
    launches = []

    class _Kernel:
        def __getitem__(self, grid):
            return lambda *args, num_warps=None, **kw: launches.append(num_warps)

    monkeypatch.setattr(fused_markov, "_markov_step_kernel", _Kernel())
    monkeypatch.setattr(fused_markov, "_markov_last_kernel", _Kernel())
    monkeypatch.setattr(fused_markov, "_buffers", {})
    n_spec, vocab = 2, 512
    bf16 = lambda *shape: torch.zeros(shape, dtype=torch.bfloat16)  # noqa: E731
    head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=bf16(vocab, 4)),
        markov_w2=SimpleNamespace(
            weight=bf16(vocab, 4), quant_method=UnquantizedEmbeddingMethod()
        ),
    )
    spec = SimpleNamespace(
        num_speculative_steps=n_spec,
        model=SimpleNamespace(
            model=SimpleNamespace(markov_head=head),
            compute_draft_logits=lambda hidden: bf16(len(hidden), vocab),
        ),
        draft_logits=DraftLogitsCache(
            rows, n_spec, vocab, dtype=torch.bfloat16, fill=0.0, device="cpu"
        ),
        draft_watermarker=None,
        _d2t_scatter_index=None,
        use_confidence_head=False,
        acceptance_estimator=None,
        sample_indices=torch.arange(rows * n_spec),
        sample_idx_mapping=torch.zeros(rows * n_spec, dtype=torch.int64),
        sample_pos=torch.zeros(rows * n_spec, dtype=torch.int64),
        draft_tokens=torch.zeros(rows, n_spec + 1, dtype=torch.int64),
        use_fp64_gumbel=False,
        input_buffers=SimpleNamespace(input_ids=None),
        _anchor_idx=None,
        temperature=None,
        seeds=None,
    )
    model_cls = dspark.DSparkDeepseekV4ForCausalLM
    try:
        got = model_cls.sample_sequential(
            None, spec, rows, torch.zeros(rows * n_spec, 8)
        )
    finally:
        ops.record_monokernel(_config(monokernel=False))
    assert got is taken
    assert launches == ([fused_markov.NUM_WARPS] * n_spec + [None] if taken else [])


_TRACE = "trace replay, sampling masks or fp64 Gumbel noise"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({}, None),
        ({"enable_batch_sharded_sampling": True}, "batch-sharded sampling"),
        ({"enable_trace_replay": True}, _TRACE),
        ({"return_sampling_mask": True}, _TRACE),
        ({"use_fp64_gumbel": True}, _TRACE),
        ({"compute_nans": True}, "NaN counting in logits"),
        ({"fly_window_size": 4}, "adaptive verification or fly rejection"),
        ({"rejection_sample_method": "fly"}, "adaptive verification or fly rejection"),
    ],
)
def test_fused_lm_head_leaves_unsupported_engines_to_vllms_sampler(
    monkeypatch, change, reason
):
    """The gfx950 fused LM head serves no step of an engine whose sampler does
    work the head does not do (it skips `Sampler.__call__` on the steps it
    serves), nor of a batch-sharded one (the runner then samples itself)."""
    import vllm.envs as envs
    import vllm.platforms as platforms
    from vllm.models.deepseek_v41.amd import model_state as ms

    monkeypatch.setattr(ms, "step_glue_on", lambda: True)
    monkeypatch.setattr(ms, "item_enabled", lambda item: True)
    monkeypatch.delenv("VLLM_DSV41_MONO_STEP_GLUE", raising=False)
    monkeypatch.setattr(
        platforms,
        "current_platform",
        SimpleNamespace(is_rocm=lambda: True),
        raising=False,
    )
    monkeypatch.setattr(
        envs,
        "VLLM_COMPUTE_NANS_IN_LOGITS",
        change.get("compute_nans", False),
        raising=False,
    )
    state = object.__new__(ms.DeepseekV41RocmModelState)
    state.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_batch_sharded_sampling=change.get(
                "enable_batch_sharded_sampling", None
            ),
        ),
        model_config=SimpleNamespace(
            enable_trace_replay=change.get("enable_trace_replay", False),
            return_sampling_mask=change.get("return_sampling_mask", False),
            use_fp64_gumbel=change.get("use_fp64_gumbel", False),
        ),
        speculative_config=SimpleNamespace(
            enable_adaptive_verification=False,
            rejection_sample_method=change.get("rejection_sample_method", "synthetic"),
            fly_window_size=change.get("fly_window_size"),
        ),
        watermark_config=None,
    )
    state.model = SimpleNamespace(
        compute_logits_local=None,
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    got = state._mono_head_unsupported()
    if reason is None:
        assert got is None, got
    else:
        assert got is not None and got.startswith(reason), got


# --- the two runner hooks of the gfx950 step glue ------------------------------
# `DeepseekV41RocmModelState.prepare_step_inputs` builds a decode step's input
# batch, block tables, slot mappings and engram lookback windows in one launch
# (`mono/step_meta.py`), `num_drafted_and_verified` the per-step draft counts in
# one (`mono/lm_head/bookkeeping.py`). Both must give exactly what the runner's
# own code gives, which these cases run as the reference.

SM_MAX_REQS = 16
SM_MAX_TOKENS = 5000
SM_MAX_LEN = 8192
SM_BLOCK_SIZES = [128, 64, 32, 128]
SM_REACH = [0, 130, 0, 0]
SM_DRAFTS = 5
SM_LOOKBACK = 3


def _sm_setup(seed):
    """Request state and block tables of SM_MAX_REQS decoding requests with
    random lengths, block ids, token history, sampled and draft tokens."""
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.states import RequestState

    device = torch.device("cuda")
    g = torch.Generator().manual_seed(seed)
    states = RequestState(
        SM_MAX_REQS, SM_MAX_LEN, SM_MAX_TOKENS, SM_DRAFTS, 1000, device
    )
    blocks = [SM_MAX_LEN // b + 1 for b in SM_BLOCK_SIZES]
    tables = BlockTables(
        SM_BLOCK_SIZES,
        SM_MAX_REQS,
        SM_MAX_TOKENS,
        blocks,
        device,
        sliding_window_reach=SM_REACH,
    )
    num_computed = []
    for idx in range(SM_MAX_REQS):
        n = int(torch.randint(8, SM_MAX_LEN - 64, (1,), generator=g))
        num_computed.append(n)
        states.add_request(f"r{idx}", 8, list(range(8)), n, 100)
    for req_id, idx in states.req_id_to_index.items():
        n = num_computed[int(req_id[1:])]
        ids = tuple(
            torch.randint(1, 1 << 20, (n // b + 2,), generator=g).tolist()
            for b in SM_BLOCK_SIZES
        )
        tables.append_block_ids(idx, ids, overwrite=True)
        states.all_token_ids.stage_write(
            idx, 0, torch.randint(0, 1 << 17, (n,), generator=g).tolist()
        )
    states.apply_staged_writes()
    tables.apply_staged_writes()
    states.last_sampled_tokens.copy_(
        torch.randint(0, 1000, (SM_MAX_REQS, 1), generator=g, dtype=torch.int64)
    )
    states.draft_tokens.copy_(
        torch.randint(0, 1000, (SM_MAX_REQS, SM_DRAFTS), generator=g, dtype=torch.int64)
    )
    return g, states, tables


def _sm_batch(g, drafts):
    """A decode batch: the request rows, query lengths and draft counts."""
    num_reqs = int(torch.randint(1, 9, (1,), generator=g))
    idx_mapping_np = (
        torch.randperm(SM_MAX_REQS, generator=g)[:num_reqs].numpy().astype(np.int32)
    )
    if drafts == "none":
        num_drafts = None
        q_lens = np.ones(num_reqs, dtype=np.int32)
    else:
        if drafts == "mixed":
            # each request its own number of drafts, as a grammar leaves them
            num_drafts = torch.randint(0, SM_DRAFTS + 1, (num_reqs,), generator=g)
            num_drafts = num_drafts.numpy().astype(np.int32)
        else:
            num_drafts = np.full(num_reqs, SM_DRAFTS, dtype=np.int32)
        q_lens = num_drafts + 1
    return idx_mapping_np, q_lens.astype(np.int32), num_drafts


def _sm_runner(states, tables, buffers, bonus=1):
    """The attributes `GPUModelRunner.prepare_inputs` / `prepare_attn` and the
    fused path read, for a single-rank decode engine."""
    return SimpleNamespace(
        input_buffers=buffers,
        req_states=states,
        block_tables=tables,
        device=torch.device("cuda"),
        max_num_reqs=SM_MAX_REQS,
        decode_query_len=SM_DRAFTS + 1,
        model_state=SimpleNamespace(num_new_sampled_tokens_per_step=bonus),
        adaptive_verification=None,
        fast_prefill=None,
        pcp_manager=None,
        dcp_size=1,
        lora_config=None,
        model_config=SimpleNamespace(rswa_window=None),
    )


def _sm_poison(buffers, tables, num_dirty_rows):
    """The same garbage in every buffer the step writes, before each side."""
    buffers.input_ids.fill_(-7)
    buffers.positions.fill_(-7)
    buffers.query_start_loc.fill_(-7)
    buffers.seq_lens.fill_(-7)
    buffers.is_padding.copy_(torch.arange(buffers.is_padding.numel()) % 3 == 0)
    tables.slot_mappings.fill_(-7)
    for t in tables.input_block_tables:
        t.fill_(-7)
    tables._num_dirty_rows = num_dirty_rows


def _sm_assert_same(got, want, what):
    if isinstance(want, torch.Tensor):
        assert isinstance(got, torch.Tensor), what
        assert got.dtype == want.dtype and got.device == want.device, what
        torch.testing.assert_close(got, want, rtol=0, atol=0, msg=what)
    elif isinstance(want, np.ndarray):
        assert isinstance(got, np.ndarray) and got.dtype == want.dtype, what
        np.testing.assert_array_equal(got, want, err_msg=what)
    else:
        assert got == want, what


@needs_gpu
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("drafts", ["none", "full", "mixed"])
def test_step_meta_matches_runner_ops(seed, drafts):
    """`launch_step_meta` against the runner's ops it replaces: the staging
    copies, `expand_idx_mapping`, `prepare_pos_seq_lens`,
    `combine_sampled_and_draft_tokens`, `gather_block_tables` (sliding-window
    null blocks, rows left by a larger batch), `compute_slot_mappings` and the
    engram lookback gather."""
    from vllm.models.deepseek_v41.amd.mono.step_meta import launch_step_meta
    from vllm.models.deepseek_v41.nvidia.model_state import _gather_lookback_kernel
    from vllm.triton_utils import triton
    from vllm.utils.torch_utils import async_tensor_h2d
    from vllm.v1.worker.gpu.input_batch import (
        InputBuffers,
        combine_sampled_and_draft_tokens,
        expand_idx_mapping,
        prepare_pos_seq_lens,
    )

    device = torch.device("cuda")
    g, states, tables = _sm_setup(seed)
    idx_mapping_np, q_lens, _ = _sm_batch(g, drafts)
    num_reqs = len(idx_mapping_np)
    padded = num_reqs + int(torch.randint(0, 3, (1,), generator=g))
    num_tokens = int(q_lens.sum())
    num_padded = num_tokens + int(torch.randint(0, 5, (1,), generator=g))
    cu_np = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
    qsl_np = np.full(SM_MAX_REQS + 1, num_tokens, dtype=np.int32)
    qsl_np[: num_reqs + 1] = cu_np
    dirty = num_reqs + 2  # rows left by a larger batch before this one

    # The runner's ops.
    ref = InputBuffers(SM_MAX_REQS, SM_MAX_TOKENS, device)
    _sm_poison(ref, tables, dirty)
    idx_mapping = async_tensor_h2d(idx_mapping_np, device=device, dtype=torch.int64)
    cu = async_tensor_h2d(cu_np, device=device)
    async_tensor_h2d(qsl_np, out=ref.query_start_loc)
    qsl = ref.query_start_loc[: padded + 1]
    exp_idx, exp_pos = expand_idx_mapping(idx_mapping, num_tokens, cu, SM_DRAFTS + 1)
    prepare_pos_seq_lens(
        idx_mapping, qsl, states.num_computed_tokens.gpu, ref.positions, ref.seq_lens
    )
    logits_indices = combine_sampled_and_draft_tokens(
        ref.input_ids,
        idx_mapping,
        states.last_sampled_tokens,
        qsl,
        ref.seq_lens[:padded],
        states.prefill_len.gpu,
        states.draft_tokens,
        cu,
        num_tokens,
        1,
    )
    ref.is_padding[:num_tokens] = False
    ref.is_padding[num_tokens:num_padded] = True
    tables.gather_block_tables(
        idx_mapping, padded, num_computed_tokens=states.num_computed_tokens.gpu
    )
    tables.compute_slot_mappings(idx_mapping, qsl, ref.positions, num_padded)
    ref_tables = [t.clone() for t in tables.input_block_tables]
    ref_slots = tables.slot_mappings.clone()
    ref_lookback = torch.full((SM_MAX_REQS, SM_LOOKBACK), -5, dtype=torch.int32)
    ref_lookback = ref_lookback.to(device)
    _gather_lookback_kernel[(SM_MAX_REQS,)](
        ref_lookback,
        idx_mapping,
        qsl,
        ref.positions,
        states.all_token_ids.gpu,
        states.all_token_ids.gpu.stride(0),
        num_reqs,
        DEPTH=SM_LOOKBACK,
        BLOCK_DEPTH=triton.next_power_of_2(SM_LOOKBACK),
    )

    # The fused launch, from the same garbage.
    buffers = InputBuffers(SM_MAX_REQS, SM_MAX_TOKENS, device)
    _sm_poison(buffers, tables, dirty)
    lookback = torch.full((SM_MAX_REQS, SM_LOOKBACK), -9, dtype=torch.int32)
    lookback = lookback.to(device)
    stage = async_tensor_h2d(
        np.concatenate([idx_mapping_np, cu_np, qsl_np]).astype(np.int32),
        device=device,
    )
    out = launch_step_meta(
        stage,
        num_reqs,
        num_tokens,
        num_tokens,
        num_padded,
        padded,
        states,
        tables,
        buffers,
        1,
        True,
        lookback,
    )
    for got, want, what in zip(
        out,
        (idx_mapping, cu, logits_indices, exp_idx, exp_pos),
        ("idx_mapping", "cu_num_logits", "logits_indices", "exp_idx", "exp_pos"),
    ):
        _sm_assert_same(got, want, what)
    for name in ("input_ids", "positions", "query_start_loc", "seq_lens"):
        _sm_assert_same(getattr(buffers, name), getattr(ref, name), name)
    _sm_assert_same(buffers.is_padding[:num_padded], ref.is_padding[:num_padded], "pad")
    _sm_assert_same(lookback, ref_lookback, "lookback")
    _sm_assert_same(tables.slot_mappings, ref_slots, "slot_mappings")
    for i, (got, want) in enumerate(zip(tables.input_block_tables, ref_tables)):
        _sm_assert_same(got, want, f"block table {i}")


@needs_gpu
@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("drafts", ["none", "full", "mixed"])
@pytest.mark.parametrize("skip_padding", ["0", "1"])
def test_fused_step_inputs_match_prepare_inputs_and_attn(
    monkeypatch, seed, pad, drafts, skip_padding
):
    """The model-state hook against `GPUModelRunner.prepare_inputs` and
    `prepare_attn` themselves: every field of the input batch, every value of
    the shared input, block-table and slot-mapping buffers (written or not),
    and the lookback windows `_fill_lookback` then leaves as they are."""
    from vllm.models.deepseek_v41.amd import model_state as ms
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner

    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", skip_padding)
    device = torch.device("cuda")
    g, states, tables = _sm_setup(seed)
    idx_mapping_np, q_lens, num_drafts = _sm_batch(g, drafts)
    num_reqs = len(idx_mapping_np)
    num_tokens = int(q_lens.sum())
    req_ids = [states.index_to_req_id[int(i)] for i in idx_mapping_np]
    batch_req_state = BatchReqState(
        req_ids=req_ids,
        num_scheduled_tokens=q_lens,
        num_tokens=num_tokens,
        num_draft_tokens_np=num_drafts,
        idx_mapping_np=idx_mapping_np,
        prefill_len_np=states.prefill_len.np[idx_mapping_np],
        num_computed_prefill_tokens_np=states.num_computed_prefill_tokens[
            idx_mapping_np
        ],
        is_prefilling_np=np.zeros(num_reqs, dtype=bool),
        max_seq_len_np=None,
        has_prefill=False,
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=True,
    )
    spec = {}
    if num_drafts is not None:
        spec = {r: [1] * int(n) for r, n in zip(req_ids, num_drafts) if n}
    scheduler_output = SimpleNamespace(
        scheduled_spec_decode_tokens=spec,
        has_structured_output_requests=False,
        mamba_prefill_checkpoints=None,
    )
    batch_desc = SimpleNamespace(
        num_tokens=num_tokens + (3 if pad else 0),
        num_reqs=num_reqs + 2 if pad else None,
    )
    buffers = InputBuffers(SM_MAX_REQS, SM_MAX_TOKENS, device)
    runner = _sm_runner(states, tables, buffers)
    dirty = SM_MAX_REQS - 1

    def snapshot(batch, block_tables, slot_mappings):
        fields = {}
        for name in InputBatch.__dataclass_fields__:
            v = getattr(batch, name)
            fields[name] = v.clone() if isinstance(v, torch.Tensor) else v
        bufs = {
            name: getattr(buffers, name).clone()
            for name in ("input_ids", "positions", "is_padding", "query_start_loc")
        }
        bufs["seq_lens"] = buffers.seq_lens.clone()
        bufs["slot_mappings"] = tables.slot_mappings.clone()
        for i, t in enumerate(tables.input_block_tables):
            bufs[f"block_table_{i}"] = t.clone()
        views = [t.data_ptr() for t in block_tables]
        views.append(slot_mappings.data_ptr())
        shapes = [tuple(t.shape) for t in (*block_tables, slot_mappings)]
        return fields, bufs, (views, shapes), tables._num_dirty_rows

    _sm_poison(buffers, tables, dirty)
    batch = GPUModelRunner.prepare_inputs(
        runner, scheduler_output, batch_req_state, batch_desc, 0
    )
    want = snapshot(batch, *GPUModelRunner.prepare_attn(runner, batch))
    want_lookback = torch.full((SM_MAX_REQS, SM_LOOKBACK), -5, dtype=torch.int32)
    want_lookback = want_lookback.to(device)
    DeepseekV41ModelState._fill_lookback(
        SimpleNamespace(lookback_token_ids=want_lookback), batch, states
    )

    monkeypatch.setattr(ms, "step_glue_on", lambda: True)
    monkeypatch.setattr(ms, "item_enabled", lambda item: True)
    monkeypatch.delenv("VLLM_DSV41_MONO_STEP_GLUE", raising=False)
    state = object.__new__(ms.DeepseekV41RocmModelState)
    state._fused_inputs = None
    state._lookback_filled_for = None
    state._served = set()
    state.lookback_token_ids = torch.full_like(want_lookback, -9)
    _sm_poison(buffers, tables, dirty)
    fused = state.prepare_step_inputs(
        runner, scheduler_output, batch_req_state, batch_desc
    )
    assert fused is not None
    got = snapshot(*fused)
    for name in want[0]:
        _sm_assert_same(got[0][name], want[0][name], name)
    for name in want[1]:
        _sm_assert_same(got[1][name], want[1][name], name)
    assert got[2:] == want[2:]
    _sm_assert_same(state.lookback_token_ids, want_lookback, "lookback")

    # The runner then fills this batch's lookback: the fused launch did.
    state.lookback_token_ids.fill_(-3)
    state._fill_lookback(fused[0], states)
    assert (state.lookback_token_ids == -3).all()
    # Any other batch is gathered as before.
    state._fill_lookback(batch, states)
    _sm_assert_same(state.lookback_token_ids, want_lookback, "lookback, runner")


@needs_gpu
def test_fused_step_inputs_staging_waits_for_its_reader():
    """A staging slot is rewritten only after the step kernel that reads it has
    run. A caller may queue steps without synchronizing (the warm-up decode
    steps do): with the GPU held back, `depth` more batches staged after a
    step's launch must not change that step's outputs. The same run without
    the wait (the hazard of a plain round-robin pool) does change them."""
    from vllm.models.deepseek_v41.amd.mono.step_meta import (
        StagingRing,
        launch_step_meta,
    )
    from vllm.utils.torch_utils import async_tensor_h2d
    from vllm.v1.worker.gpu.input_batch import InputBuffers

    device = torch.device("cuda")
    _, states, tables = _sm_setup(0)
    size = 3 * SM_MAX_REQS + 2

    def chunks(rows):
        n = len(rows)
        cu = np.arange(n + 1, dtype=np.int32)
        qsl = np.full(SM_MAX_REQS + 1, n, dtype=np.int32)
        qsl[: n + 1] = cu
        return [np.asarray(rows, dtype=np.int32), cu, qsl], 2 * n + 2 + SM_MAX_REQS

    batch = [3, 9, 14, 0, 7, 5]
    others = [[1], [2, 4], [6, 8, 10], [11], [12, 13]]

    def launch(stage, buffers):
        n = len(batch)
        out = launch_step_meta(
            stage, n, n, n, n, n, states, tables, buffers, 1, True, None
        )
        return [*out, buffers.positions[:n], buffers.input_ids[:n]] + [
            t[:n] for t in tables.input_block_tables
        ]

    buffers = InputBuffers(SM_MAX_REQS, SM_MAX_TOKENS, device)
    data, n = chunks(batch)
    stage = async_tensor_h2d(np.concatenate(data), device=device)
    want = [t.clone() for t in launch(stage, buffers)]
    torch.accelerator.synchronize()

    def run(guarded, cycles=200_000_000):
        ring = StagingRing(size, depth=2)
        torch.cuda._sleep(cycles)  # hold the GPU back
        data, n = chunks(batch)
        got = launch(ring.write(data, n), buffers)
        ring.mark_read()
        if not guarded:
            ring._events = [None] * len(ring._events)
        for rows in others:
            ring.write(*chunks(rows))
        torch.accelerator.synchronize()
        return all(torch.equal(a, b) for a, b in zip(got, want))

    assert run(guarded=True)
    # the case reproduces the hazard the wait removes; it needs the GPU still
    # held when the slot is rewritten, so a descheduled host gets a longer hold
    assert any(not run(guarded=False, cycles=200_000_000 << k) for k in range(3))


@needs_gpu
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("bonus", [1, 0])
def test_fused_draft_bookkeeping_matches_the_runner(monkeypatch, seed, bonus):
    """`num_drafted_and_verified` against
    `GPUModelRunner._get_num_drafted_and_verified`: draft rows with -1 holes,
    a random request order, mixed logits counts; values and dtypes."""
    from vllm.models.deepseek_v41.amd import model_state as ms
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    device = torch.device("cuda")
    g = torch.Generator().manual_seed(seed)
    draft_tokens = torch.randint(0, 1000, (SM_MAX_REQS, SM_DRAFTS), generator=g)
    draft_tokens[torch.rand(SM_MAX_REQS, SM_DRAFTS, generator=g) < 0.3] = -1
    draft_tokens = draft_tokens.to(device)
    num_reqs = int(torch.randint(1, 13, (1,), generator=g))
    idx_mapping = torch.randperm(SM_MAX_REQS, generator=g)[:num_reqs].to(device)
    num_logits = bonus + torch.randint(0, SM_DRAFTS + 1, (num_reqs,), generator=g)
    cu = torch.zeros(num_reqs + 1, dtype=torch.int32)
    cu[1:] = num_logits.cumsum(0)
    input_batch = SimpleNamespace(
        idx_mapping=idx_mapping,
        cu_num_logits=cu.to(device),
        num_draft_tokens_per_req=np.ones(num_reqs, dtype=np.int32),
    )
    runner = SimpleNamespace(
        speculator=object(),
        req_states=SimpleNamespace(draft_tokens=draft_tokens),
        model_state=SimpleNamespace(num_new_sampled_tokens_per_step=bonus),
    )
    want = GPUModelRunner._get_num_drafted_and_verified(runner, input_batch)

    monkeypatch.setattr(ms, "step_glue_on", lambda: True)
    monkeypatch.setattr(ms, "item_enabled", lambda item: True)
    monkeypatch.delenv("VLLM_DSV41_MONO_STEP_GLUE", raising=False)
    state = object.__new__(ms.DeepseekV41RocmModelState)
    state._served = set()
    state.num_new_sampled_tokens_per_step = bonus
    runner.model_state = state
    got = GPUModelRunner._get_num_drafted_and_verified(runner, input_batch)
    assert "bookkeeping" in state._served
    for a, b, what in zip(got, want, ("num_drafted", "num_verified")):
        _sm_assert_same(a, b, what)


@needs_gpu
def test_deferred_aux_means_keep_the_means_an_akr_seam_emitted():
    """The deferred aux means (`glue.mean_hc`) take [T, hc, dim] streams; the
    aux states an amd_kernels mHC seam appends are [T, dim] means already and
    must come back as they are, in their place."""
    from vllm.models.deepseek_v41.amd.mono import glue

    g = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16).cuda()

    streams = [rand(6, 4, 640), rand(6, 640), rand(6, 4, 640), rand(6, 4, 640)]
    streams += [rand(6, 640), rand(6, 4, 640), rand(6, 4, 640)]
    got = glue.mean_hc(streams)
    assert len(got) == len(streams)
    for s, o in zip(streams, got):
        if s.dim() == 2:
            assert o is s
        else:
            assert torch.equal(o, s.mean(dim=1))
    assert glue.mean_hc([streams[1]])[0] is streams[1]


@pytest.mark.parametrize(
    "off", ["platform", "env", "step_inputs", "bookkeeping", "uva"]
)
def test_step_glue_hooks_leave_the_runner_its_code_when_off(monkeypatch, off):
    """Both hooks return None (the runner's own code runs) off gfx950 or
    without --monokernel, with VLLM_DSV41_MONO_STEP_GLUE=0, and for the item
    VLLM_DSV41_MONO_GLUE_OFF names; the step inputs also without UVA (their
    staging is read over it). The base model state does not define them."""
    from vllm.models.deepseek_v41.amd import model_state as ms
    from vllm.models.deepseek_v41.amd.mono import glue
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    assert not hasattr(ModelState, "prepare_step_inputs")
    assert not hasattr(ModelState, "num_drafted_and_verified")

    monkeypatch.setattr(ms, "step_glue_on", lambda: off != "platform")
    monkeypatch.setattr(ms, "is_uva_available", lambda: off != "uva")
    monkeypatch.setenv("VLLM_DSV41_MONO_STEP_GLUE", "0" if off == "env" else "1")
    if off in ("step_inputs", "bookkeeping"):
        monkeypatch.setenv("VLLM_DSV41_MONO_GLUE_OFF", f"head,{off}")
    glue.item_enabled.cache_clear()
    try:
        state = object.__new__(ms.DeepseekV41RocmModelState)
        state._fused_inputs = None
        if off != "bookkeeping":
            assert state.prepare_step_inputs(None, None, None, None) is None
            assert state._fused_inputs is None
        if off not in ("step_inputs", "uva"):
            assert state.num_drafted_and_verified(None, None) is None
    finally:
        glue.item_enabled.cache_clear()
