# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side logic of the MiniMax-M3 mono decode path that needs no GPU.

The kernel package imports flydsl at module import, so these tests run where it
is installed (the ROCm images); elsewhere they are skipped.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import KVTransferConfig

pytest.importorskip("flydsl")

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (  # noqa: E402
    MXFP8_VALUE_DTYPE,
)
from vllm.models.minimax_m3.amd.mono import config as mono_config  # noqa: E402
from vllm.models.minimax_m3.amd.mono import dispatch as mono_dispatch  # noqa: E402
from vllm.models.minimax_m3.amd.mono.config import (  # noqa: E402
    BLOCKS,
    MAX_CONTEXT,
    MAX_TOKENS,
    SPARSE_BLOCK,
    TP,
    MonoUnsupported,
)
from vllm.models.minimax_m3.amd.mono.dispatch import (  # noqa: E402
    _step_refusal,
    config_refusal,
)
from vllm.models.minimax_m3.amd.mono.runner import (  # noqa: E402
    dense_prefix,
    token_rows,
)


def _selection_config(**extra):
    return SimpleNamespace(additional_config=extra)


def _linear(dtype: torch.dtype, scale_cols: int):
    return SimpleNamespace(
        weight=torch.empty(8, 64, dtype=dtype),
        weight_scale=torch.empty(8, scale_cols, dtype=torch.uint8),
    )


def _layer(
    moe: bool,
    sparse: bool,
    attn_dtype: torch.dtype = MXFP8_VALUE_DTYPE,
    scale_cols: int = 2,  # one scale per 32 of the 64 inputs
    sparse_pa: bool = True,
):
    attn = (
        SimpleNamespace(
            layer_name="attn",
            indexer=SimpleNamespace(index_cache=SimpleNamespace(prefix="idx")),
            qkv_proj=_linear(attn_dtype, scale_cols),
            o_proj=_linear(attn_dtype, scale_cols),
            use_aiter_sparse_pa=sparse_pa,
        )
        if sparse
        else SimpleNamespace()
    )
    return SimpleNamespace(is_moe_layer=moe, self_attn=attn)


def test_token_rows_single_query_token_passes_tables_through():
    bt = torch.arange(12, dtype=torch.int32).view(3, 4)
    seq = torch.tensor([10, 20, 30], dtype=torch.int32)
    rows_bt, rows_seq = token_rows(bt, seq, q=1, n=3)
    assert rows_bt is bt and rows_seq is seq


def test_token_rows_expands_speculative_verify_rows():
    bt = torch.arange(8, dtype=torch.int32).view(2, 4)
    seq = torch.tensor([10, 20], dtype=torch.int32)
    rows_bt, rows_seq = token_rows(bt, seq, q=3, n=6)
    # token j of a request sees seq_len - (q - 1 - j) keys
    assert rows_seq.tolist() == [8, 9, 10, 18, 19, 20]
    assert rows_bt.shape == (6, 4) and torch.equal(rows_bt[:3], bt[0].expand(3, 4))
    assert rows_bt.stride(0) == rows_bt.shape[1]


def test_dense_prefix_counts_leading_dense_ffn_layers():
    layers = [_layer(False, True)] * 3 + [_layer(True, True)] * 5
    assert dense_prefix(layers) == 3
    assert dense_prefix([_layer(True, True)] * 2) == 0


@pytest.mark.parametrize(
    "layers",
    [
        [_layer(False, True)] * 3,  # no MoE layer at all
        [
            _layer(True, True),
            _layer(False, True),
            _layer(True, True),
        ],  # dense after MoE
        [
            _layer(False, True),
            _layer(True, False),
        ],  # MoE layer without sparse attention
    ],
)
def test_dense_prefix_refuses_other_layer_mixes(layers):
    with pytest.raises(MonoUnsupported):
        dense_prefix(layers)


def test_configure_accepts_only_the_two_kv_page_strides():
    saved = (mono_config.KV_PAGE_STRIDE, mono_config.STATIC_KV_SCALE)
    try:
        mono_config.configure(kv_page_stride=16, static_kv_scale=True)
        assert (mono_config.KV_PAGE_STRIDE, mono_config.STATIC_KV_SCALE) == (16, True)
        with pytest.raises(AssertionError):
            mono_config.configure(kv_page_stride=4, static_kv_scale=True)
    finally:
        mono_config.configure(kv_page_stride=saved[0], static_kv_scale=saved[1])


def test_configure_nvfp4_takes_one_page_id_per_eighth_block():
    saved = (mono_config.KV_PAGE_STRIDE, mono_config.STATIC_KV_SCALE)
    try:
        mono_config.configure(
            kv_page_stride=8,
            static_kv_scale=True,
            nvfp4=True,
            nvfp4_kv_block_bytes=18432,
            nvfp4_index_block_bytes=9216,
        )
        assert mono_config.NVFP4
        assert mono_config.NVFP4_KV_BLOCK_BYTES == 18432
        assert mono_config.NVFP4_INDEX_BLOCK_BYTES == 9216
        with pytest.raises(AssertionError):
            mono_config.configure(kv_page_stride=16, static_kv_scale=True, nvfp4=True)
    finally:
        mono_config.configure(kv_page_stride=saved[0], static_kv_scale=saved[1])
    assert not mono_config.NVFP4


def _vllm_config(**overrides):
    cg = SimpleNamespace(requires_piecewise_compilation=lambda: False)
    cfg = SimpleNamespace(
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=TP,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            enable_expert_parallel=False,
        ),
        cache_config=SimpleNamespace(cache_dtype="fp8", block_size=SPARSE_BLOCK),
        compilation_config=SimpleNamespace(cudagraph_mode=cg),
        model_config=SimpleNamespace(
            max_model_len=32768, hf_text_config=SimpleNamespace()
        ),
        attention_config=SimpleNamespace(
            resolve_indexer_kv_dtype=lambda default: "fp8"
        ),
        weight_transfer_config=None,
    )
    for path, value in overrides.items():
        obj, _, attr = path.rpartition(".")
        setattr(eval(f"cfg.{obj}") if obj else cfg, attr, value)
    return cfg


def _model(fse: bool = True, shared_mlp: bool = True, aux=(), **attn):
    moe = _layer(True, True, **attn)
    moe.block_sparse_moe = SimpleNamespace(
        is_fused_shared_expert_enabled=fse,
        shared_experts=object() if shared_mlp else None,
    )
    return SimpleNamespace(
        aux_hidden_state_layers=aux,
        layers=[_layer(False, True)] * 3 + [moe] * 2,
    )


@pytest.fixture(autouse=True)
def _mi355x(monkeypatch):
    monkeypatch.setattr(mono_dispatch, "_compute_units", lambda: BLOCKS)


@pytest.mark.parametrize("fse", [True, False])
@pytest.mark.parametrize("aux", [(), (2, 30, 57)])
def test_config_refusal_accepts_the_supported_deployment(fse, aux):
    assert config_refusal(_vllm_config(), _model(fse=fse, aux=aux)) is None


def _nvfp4_config(index_dtype="nvfp4"):
    return _vllm_config(
        **{
            "cache_config.cache_dtype": "nvfp4",
            "attention_config.resolve_indexer_kv_dtype": lambda default: index_dtype,
        }
    )


def test_config_refusal_accepts_nvfp4_caches():
    # the NVFP4 pages are read by the kernels themselves, not the AITER sparse PA
    assert config_refusal(_nvfp4_config(), _model(sparse_pa=False)) is None


def test_config_refusal_refuses_mixed_cache_dtypes():
    nvfp4_index = _vllm_config(
        **{"attention_config.resolve_indexer_kv_dtype": lambda default: "nvfp4"}
    )
    for cfg, why in (
        (_nvfp4_config("fp8"), "index cache fp8"),
        (nvfp4_index, "index cache nvfp4"),
    ):
        reason = config_refusal(cfg, _model())
        assert reason is not None and why in reason


@pytest.mark.parametrize(
    "connector, children, accepted",
    [
        ("UMBPStoreConnector", None, True),
        ("ExampleConnector", None, False),
        ("MultiConnector", ["UMBPStoreConnector"], True),
        ("MultiConnector", ["UMBPStoreConnector", "ExampleConnector"], False),
        ("MultiConnector", [], False),
    ],
)
def test_whole_layer_decode_requires_canonical_kv(
    tmp_path, connector, children, accepted
):
    from transformers import MiniMaxM3VLConfig

    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        CompilationConfig,
        ModelConfig,
        ParallelConfig,
        VllmConfig,
    )

    MiniMaxM3VLConfig(
        architectures=["MiniMaxM3SparseForConditionalGeneration"],
        text_config={"layer_types": ["minimax_m3_sparse"] * 60},
    ).save_pretrained(tmp_path)
    extra = {}
    if children is not None:
        extra["connectors"] = [
            {"kv_connector": child, "kv_role": "kv_both"} for child in children
        ]
    config = VllmConfig(
        model_config=ModelConfig(
            str(tmp_path), skip_tokenizer_init=True, max_model_len=32768
        ),
        parallel_config=ParallelConfig(tensor_parallel_size=4),
        cache_config=CacheConfig(cache_dtype="fp8", block_size=128),
        attention_config=AttentionConfig(indexer_kv_dtype="fp8"),
        compilation_config=CompilationConfig(mode=0, cudagraph_mode="NONE"),
        kv_transfer_config=KVTransferConfig(
            kv_connector=connector,
            kv_role="kv_both",
            kv_connector_extra_config=extra,
        ),
    )
    reason = config_refusal(config, _model(fse=False))
    assert reason == (None if accepted else "KV connector with noncanonical KV")


@pytest.mark.parametrize(
    "cfg, model, why",
    [
        (_vllm_config(**{"parallel_config.tensor_parallel_size": 8}), _model(), "TP"),
        (_vllm_config(**{"cache_config.cache_dtype": "auto"}), _model(), "kv cache"),
        (_vllm_config(**{"cache_config.block_size": 64}), _model(), "block size"),
        (
            _vllm_config(**{"model_config.max_model_len": MAX_CONTEXT + 1}),
            _model(),
            "max_model_len",
        ),
        (_vllm_config(), _model(fse=False, shared_mlp=False), "neither fused nor"),
        (_vllm_config(), _model(attn_dtype=torch.bfloat16), "not MXFP8"),
        (_vllm_config(), _model(scale_cols=1), "not MXFP8"),  # per-channel FP8
        (_vllm_config(), _model(sparse_pa=False), "SHUFFLE_KV_CACHE_LAYOUT"),
        (_vllm_config(weight_transfer_config=object()), _model(), "weight transfer"),
    ],
)
def test_config_refusal_names_the_unmet_condition(cfg, model, why):
    reason = config_refusal(cfg, model)
    assert reason is not None and why in reason


@pytest.mark.parametrize(
    "connector, expected_reason",
    [
        (
            "ExampleConnector",
            "KV connector ExampleConnector requires wait_for_layer_load",
        ),
        ("OffloadingConnector", None),
    ],
)
def test_drafter_config_refusal_checks_kv_connector_hooks(
    monkeypatch, connector, expected_reason
):
    from vllm.models.minimax_m3.amd.mono.drafter import dispatch as drafter_dispatch

    monkeypatch.setattr(drafter_dispatch, "on_gfx950", lambda: True)
    monkeypatch.setattr(drafter_dispatch, "_flydsl_available", lambda: True)
    cfg = _vllm_config(
        **{
            "parallel_config.tensor_parallel_size": 4,
            "speculative_config": SimpleNamespace(
                method="dspark",
                num_speculative_tokens=drafter_dispatch.layout.QPR,
            ),
            "kv_transfer_config": KVTransferConfig(
                kv_connector=connector, kv_role="kv_both"
            ),
        }
    )
    reason = drafter_dispatch.config_refusal(cfg)
    if expected_reason is None:
        assert reason is None
    else:
        assert reason is not None and expected_reason in reason


@pytest.mark.parametrize(
    "mono_why, ffn_why, drafter_why, want",
    [
        (None, "why-ffn", "why-drafter", "mono"),
        ("why-mono", None, "why-drafter", "ffn"),
        ("why-mono", "why-ffn", None, "drafter"),
        ("why-mono", "why-ffn", "why-drafter", "refused"),
    ],
)
def test_init_monokernel_falls_back_in_order(
    monkeypatch, mono_why, ffn_why, drafter_why, want
):
    """Whole-layer mono decode, else FFN-only decode, else the drafter kernels
    alone; refused with every reason when none fits."""
    from vllm.models.minimax_m3.amd import model as model_mod
    from vllm.models.minimax_m3.amd.mono.drafter import dispatch as drafter_dispatch

    def ffn_config(cfg):
        if ffn_why is not None:
            raise ValueError(ffn_why)
        return "ffn-config"

    monkeypatch.setattr(mono_dispatch, "config_refusal", lambda cfg, m: mono_why)
    monkeypatch.setattr(mono_dispatch, "MonoDecode", lambda m, cfg: "mono-decode")
    monkeypatch.setattr(model_mod, "specialized_decode_config", ffn_config)
    monkeypatch.setattr(drafter_dispatch, "config_refusal", lambda cfg: drafter_why)
    m = SimpleNamespace(_mono=None, specialized_decode_config=None)
    m._init_mono_decode = lambda cfg: model_mod.MiniMaxM3Model._init_mono_decode(m, cfg)
    cfg = _selection_config()
    if want == "refused":
        with pytest.raises(ValueError) as err:
            model_mod.MiniMaxM3Model._init_monokernel(m, cfg)
        assert all(why in str(err.value) for why in (mono_why, ffn_why, drafter_why))
        return
    model_mod.MiniMaxM3Model._init_monokernel(m, cfg)
    assert (m._mono == "mono-decode") == (want == "mono")
    assert (m.specialized_decode_config == "ffn-config") == (want == "ffn")


def _fwd(n: int, q: int = 1, reqs: int | None = None, prefills: int = 0):
    reqs = n // q if reqs is None else reqs
    decode = SimpleNamespace(
        decode_query_len=q,
        block_table=torch.zeros(reqs, 8, dtype=torch.int32),
        seq_lens=torch.ones(reqs, dtype=torch.int32),
    )
    md = SimpleNamespace(decode=decode, num_prefills=prefills)
    return SimpleNamespace(
        ubatch_slices=None,
        attn_metadata={"attn": md},
        slot_mapping={"attn": torch.zeros(n, dtype=torch.int64)},
    )


def test_step_refusal_accepts_a_pure_decode():
    pos = torch.zeros(4, dtype=torch.int64)
    assert _step_refusal(_fwd(4), "attn", 4, pos) is None
    assert _step_refusal(_fwd(6, q=3), "attn", 6, pos) is None


def _step_reason(fwd, n: int, positions: torch.Tensor) -> str:
    reason = _step_refusal(fwd, "attn", n, positions)
    assert reason is not None
    return reason


def test_step_refusal_rejects_what_the_kernels_cannot_serve():
    pos = torch.zeros(4, dtype=torch.int64)
    assert "tokens" in _step_reason(_fwd(MAX_TOKENS + 1), MAX_TOKENS + 1, pos)
    assert "prefill" in _step_reason(_fwd(4, prefills=1), 4, pos)
    assert "per request" in _step_reason(_fwd(4, q=3, reqs=2), 4, pos)
    assert "shorter" in _step_reason(_fwd(4, reqs=2), 4, pos)
    assert "positions" in _step_reason(_fwd(4), 4, pos.to(torch.int32))
    fwd = _fwd(4)
    fwd.attn_metadata["attn"].decode.block_table = fwd.attn_metadata[
        "attn"
    ].decode.block_table.t()
    assert "contiguous" in _step_reason(fwd, 4, pos)


# ---- MonoDecode host contract: runner life cycle, slot check, routing ----
# Everything the kernels are not: these pin the dispatcher's behaviour so a refactor
# of the host side must keep passing them.


class _FakeRunner:
    built = 0

    def __init__(self, model, config, *, stale=False, fp8=False):
        _FakeRunner.built += 1
        self._stale = stale
        self.shared_fp8 = fp8
        self.sparse = []
        self.rank = 0
        self.closed = False
        self.calls = []

    def stale(self):
        return self._stale

    def close(self):
        self.closed = True

    def forward(self, input_ids, positions, inputs_embeds):
        self.calls.append(positions.numel())
        return "mono-out"


@pytest.fixture
def mono(monkeypatch):
    """A dispatcher on a supported deployment, outside graph capture, with the
    runner build stubbed."""
    monkeypatch.setattr(mono_dispatch, "MonoDecodeRunner", _FakeRunner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _FakeRunner.built = 0
    return mono_dispatch.MonoDecode(_model(), _vllm_config())


def _fwd_shared(n: int, shared: bool = True):
    fwd = _fwd(n)
    slots = fwd.slot_mapping["attn"]
    fwd.slot_mapping["idx"] = slots.clone() if shared else slots + 1
    return fwd


def test_dispatcher_reads_the_first_sparse_layer(mono):
    assert mono._enabled
    assert mono._layer_name == "attn" and mono._index_prefix == "idx"
    assert mono._runner is None  # built lazily, on the first eligible step


def test_runner_is_built_once_outside_capture(mono):
    assert mono._ensure_runner() and _FakeRunner.built == 1
    assert mono._ensure_runner() and _FakeRunner.built == 1


def test_runner_is_not_built_inside_capture(mono, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not mono._ensure_runner() and _FakeRunner.built == 0
    assert mono._enabled  # not a refusal: the next uncaptured step builds it


def test_stale_runner_is_rebuilt_after_a_kv_rebind(mono, monkeypatch):
    first = _FakeRunner(None, None, stale=True)
    mono._runner, mono._slots_verified = first, True
    assert mono._ensure_runner()
    assert first.closed and mono._runner is not first
    assert not mono._slots_verified  # the new cache's slots are checked again


def test_stale_runner_is_kept_while_capturing(mono, monkeypatch):
    first = _FakeRunner(None, None, stale=True)
    mono._runner = first
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not mono._ensure_runner() and not first.closed


@pytest.mark.parametrize("exc", [MonoUnsupported("no CUs"), RuntimeError("boom")])
def test_runner_build_failure_disables_mono(mono, monkeypatch, exc):
    def boom(model, config):
        raise exc

    monkeypatch.setattr(mono_dispatch, "MonoDecodeRunner", boom)
    assert not mono._ensure_runner()
    assert not mono._enabled and mono._runner is None


def test_slot_check_runs_once_and_caches(mono):
    assert mono._slots_shared(_fwd_shared(4), 4) and mono._slots_verified
    assert mono._slots_shared(_fwd_shared(4, shared=False), 4)  # cached verdict


@pytest.mark.parametrize("missing", [True, False])
def test_unshared_index_slots_disable_mono(mono, missing):
    fwd = _fwd_shared(4, shared=False)  # mismatched ids ...
    if missing:
        del fwd.slot_mapping["idx"]  # ... or no index slots at all
    assert not mono._slots_shared(fwd, 4) and not mono._enabled


def test_supports_routes_only_pure_decodes(mono, monkeypatch):
    pos = torch.zeros(4, dtype=torch.int64)
    monkeypatch.setattr(mono_dispatch, "get_forward_context", lambda: _fwd_shared(4))
    assert mono.supports(None, pos, None, None) and _FakeRunner.built == 1
    assert not mono.supports(None, pos, object(), None)  # pipeline-parallel input
    monkeypatch.setattr(
        mono_dispatch, "get_forward_context", lambda: _fwd_shared(4, shared=True)
    )
    fwd = _fwd(4, prefills=1)
    monkeypatch.setattr(mono_dispatch, "get_forward_context", lambda: fwd)
    assert not mono.supports(None, pos, None, None) and mono._enabled  # just declined


def test_refused_step_does_not_build_the_runner(mono, monkeypatch):
    fwd = _fwd(MAX_TOKENS + 1)
    monkeypatch.setattr(mono_dispatch, "get_forward_context", lambda: fwd)
    pos = torch.zeros(MAX_TOKENS + 1, dtype=torch.int64)
    assert not mono.supports(None, pos, None, None) and _FakeRunner.built == 0


def test_forward_runs_the_runner(mono):
    mono._ensure_runner()
    pos = torch.zeros(2, dtype=torch.int64)
    assert mono.forward(None, pos, None) == "mono-out" and mono._runner.calls == [2]
