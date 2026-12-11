# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ2 checkpoints: recipe checks, per-layer dispatch next to other
formats, weight loading, and the B12X W2A4 runtimes on GPU."""

import gc
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm.model_executor.layers.quantization.modelopt_prq as prq
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptLinearMethod,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4EmbeddingMethod,
)
from vllm.model_executor.layers.quantization.modelopt_block_quant import (
    ModelOptBlockQuantLinearMethod,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)

EXPERTS = "model.layers.0.mixer.experts"
SHARED = "model.layers.0.mixer.shared_experts.up_proj"


def _mixed_precision_config(quantized_layers):
    return ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": quantized_layers,
            }
        }
    )


def _recipe(group=128, algo="PRQ2"):
    return {"quant_algo": algo, "group_size": group}


G128 = prq.PrqRecipe(prq.PRQ2, 128, 128)
# B12X dense recipe names -> PRQ codecs.
_DENSE_RECIPE_CODECS = {c.dense_recipe: c for c in prq.PRQ_CODECS.values()}


def _moe_config(tp_size=1, tp_rank=0):
    return SimpleNamespace(
        moe_backend="auto",
        in_dtype=torch.bfloat16,
        activation=MoEActivation.RELU2_NO_MUL,
        has_bias=False,
        experts_per_token=2,
        tp_rank=tp_rank,
        moe_parallel_config=SimpleNamespace(
            use_ep=False, ep_size=1, enable_eplb=False, tp_size=tp_size
        ),
    )


@pytest.fixture
def b12x_stub(monkeypatch):
    """Load-time tests: no B12X package or engine config needed."""
    monkeypatch.setattr(
        prq, "get_b12x_fused_moe", lambda: SimpleNamespace(is_supported=lambda: True)
    )
    monkeypatch.setattr(prq, "_require_prq_b12x", lambda codec: None)
    monkeypatch.setattr(
        prq, "get_b12x_blockscaled", lambda: SimpleNamespace(is_supported=lambda: True)
    )
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={})
    )
    monkeypatch.setattr(prq, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(prq, "_check_parallel", lambda config: None)
    monkeypatch.setattr(prq, "_graph_sizes", lambda config: ())
    monkeypatch.setattr(prq, "_decode_capacity", lambda config: 8)
    monkeypatch.setattr(prq, "_decode_query", lambda config: 1)
    monkeypatch.setattr(prq, "_decode_bound", lambda config: 8)
    return config


@pytest.mark.parametrize("group", [None, 48, 64])
def test_prq2_rejects_unsupported_group_sizes(group):
    with pytest.raises(ValueError, match="unsupported PRQ2 recipe"):
        _mixed_precision_config({EXPERTS: _recipe(group)})


def test_prq2_dispatches_routed_and_dense_layers(b12x_stub):
    config = _mixed_precision_config({EXPERTS: _recipe(), SHARED: _recipe()})
    experts = MagicMock(spec=RoutedExperts)
    experts.moe_config = _moe_config()
    method = config.get_quant_method(experts, EXPERTS)
    assert isinstance(method, prq.ModelOptPrqMoEMethod)
    assert method.recipe == G128
    dense = config.get_quant_method(MagicMock(spec=LinearBase), SHARED)
    assert isinstance(dense, prq.ModelOptPrqLinearMethod)


@pytest.mark.parametrize("algo", ["PRQ1", "PRQ2", "PRQ3"])
@pytest.mark.parametrize("form", ["hf_quant_config", "config_json", "config_json_flat"])
def test_uniform_prq_config_quantizes_unexcluded_layers(b12x_stub, algo, form):
    """ModelOpt writes a uniform PRQ recipe at the top level (no
    quantized_layers): hf_quant_config.json `quantization`, or config.json
    `quantization_config`, with config_groups (older ModelOpt) or with only
    the top-level fields (newer ModelOpt). Every linear and routed-experts
    layer that exclude_modules / ignore does not name uses it; PRQ1 means
    dual32."""
    excluded = ["lm_head", "model.layers.*.mixer.shared_experts*"]
    if form == "hf_quant_config":
        cfg = {
            "producer": {"name": "modelopt"},
            "quantization": {
                "quant_algo": algo,
                "group_size": 128,
                "exclude_modules": excluded,
            },
        }
    else:
        cfg = {
            "ignore": excluded,
            "producer": {"name": "modelopt"},
            "quant_algo": algo,
            "group_size": 128,
            "quant_method": "modelopt",
        }
        if form == "config_json":
            cfg["config_groups"] = {
                "group_0": {
                    "quant_algo": algo,
                    "group_size": 128,
                    "targets": ["Linear"],
                }
            }
    hf_cfg = cfg | {"quant_method": "modelopt"}
    assert (
        ModelOptMixedPrecisionConfig.override_quantization_method(hf_cfg, None)
        == "modelopt_mixed"
    )
    config = ModelOptMixedPrecisionConfig.from_config(cfg)
    experts = MagicMock(spec=RoutedExperts)
    experts.moe_config = _moe_config()
    moe = config.get_quant_method(experts, EXPERTS)
    assert isinstance(moe, prq.ModelOptPrqMoEMethod)
    expected = prq.prq_recipe(_recipe(algo=algo), EXPERTS)
    assert moe.recipe == expected
    assert expected.codebook == ("dual32" if algo == "PRQ1" else None)
    attn = "model.layers.0.self_attn.qkv_proj"
    dense = config.get_quant_method(MagicMock(spec=LinearBase), attn)
    assert isinstance(dense, prq.ModelOptPrqLinearMethod)
    assert isinstance(
        config.get_quant_method(MagicMock(spec=LinearBase), SHARED),
        UnquantizedLinearMethod,
    )
    embedding = MagicMock(spec=VocabParallelEmbedding)
    assert config.get_quant_method(embedding, "model.embed_tokens") is None
    with pytest.raises(ValueError, match="unsupported PRQ2 recipe"):
        ModelOptMixedPrecisionConfig.from_config(
            {"quantization": {"quant_algo": "PRQ2", "group_size": 48}}
        )


@pytest.mark.parametrize(
    "extra,error",
    [
        ({"scale_kind": "reciprocal"}, "scale_kind 'reciprocal' is not supported"),
        ({"quant_algo": "PRQ1", "seed_decode_codebook": "lcg64"}, "dual32"),
        ({"moe_w2_group_size": 48}, "unsupported PRQ2 recipe"),
    ],
)
@pytest.mark.parametrize("form", ["hf_quant_config", "config_json"])
def test_uniform_prq_config_checks_recipe_fields(b12x_stub, extra, error, form):
    """Recipe fields beside quant_algo at the top level get the checks of a
    MIXED_PRECISION entry: unsupported values fail at load."""
    top = {"quant_algo": "PRQ2", "group_size": 128} | extra
    cfg = (
        {"quantization": top}
        if form == "hf_quant_config"
        else top | {"quant_method": "modelopt"}
    )
    with pytest.raises(ValueError, match=error):
        ModelOptMixedPrecisionConfig.from_config(cfg)


@pytest.mark.parametrize("algo", ["PRQ2", "nrv2"])
def test_uniform_prq_in_producer_config_json(algo):
    """config.json in the ModelOpt producer form (`quantization` inside
    `quantization_config`) with a top-level PRQ or old NRV name selects the
    mixed-precision method."""
    from transformers import PreTrainedConfig

    from vllm.transformers_utils.model_arch_config_convertor import (
        ModelArchConfigConvertorBase,
    )

    quant = {
        "producer": {"name": "modelopt"},
        "quantization": {"quant_algo": algo, "group_size": 128},
    }
    hf_config = PreTrainedConfig(quantization_config=quant)
    convertor = ModelArchConfigConvertorBase(hf_config, hf_config)
    convertor._normalize_quantization_config(hf_config)
    assert hf_config.quantization_config["quant_method"] == "modelopt_mixed"


@pytest.mark.parametrize("form", ["hf_quant_config", "config_json"])
def test_uniform_old_nrv_name_loads_as_prq(b12x_stub, form):
    """A top-level NRV2 (the old name) selects the mixed-precision config and
    the PRQ2 recipe, as in quantized_layers."""
    top = {"quant_algo": "nrv2", "group_size": 128}
    cfg = (
        {"quantization": top}
        if form == "hf_quant_config"
        else top | {"quant_method": "modelopt"}
    )
    hf_cfg = cfg | {"quant_method": "modelopt"}
    assert (
        ModelOptMixedPrecisionConfig.override_quantization_method(hf_cfg, None)
        == "modelopt_mixed"
    )
    config = ModelOptMixedPrecisionConfig.from_config(cfg)
    assert isinstance(config, ModelOptMixedPrecisionConfig)
    assert config.uniform_recipe == {"quant_algo": "PRQ2", "group_size": 128}
    dense = config.get_quant_method(MagicMock(spec=LinearBase), SHARED)
    assert isinstance(dense, prq.ModelOptPrqLinearMethod)
    assert dense.codec is prq.PRQ2


@pytest.mark.parametrize(
    "old,new", [("NRV1", "PRQ1"), ("NRV2", "PRQ2"), ("NRV3", "PRQ3")]
)
def test_old_nrv_quant_algo_names_load_as_prq(b12x_stub, old, new):
    """Checkpoints exported before the rename name the
    formats NRV1/NRV2/NRV3: they resolve to the same PRQ codec and method."""
    for name in (old, old.lower()):
        assert prq.prq_codec(name) is prq.prq_codec(new) is prq.PRQ_CODECS[new]
        assert prq.prq_recipe(_recipe(algo=name), SHARED) == prq.prq_recipe(
            _recipe(algo=new), SHARED
        )
    methods = []
    for algo in (old, new):
        config = _mixed_precision_config(
            {EXPERTS: _recipe(algo=algo), SHARED: _recipe(algo=algo)}
        )
        experts = MagicMock(spec=RoutedExperts)
        experts.moe_config = _moe_config()
        moe = config.get_quant_method(experts, EXPERTS)
        dense = config.get_quant_method(MagicMock(spec=LinearBase), SHARED)
        assert isinstance(moe, prq.ModelOptPrqMoEMethod)
        assert isinstance(dense, prq.ModelOptPrqLinearMethod)
        methods.append((moe.recipe, dense.recipe))
    assert methods[0] == methods[1]
    assert methods[1][0].codec.quant_algo == new
    # Old and new names of one format may sit side by side in one routed layer.
    mixed = _mixed_precision_config(
        {f"{EXPERTS}.0.up_proj": _recipe(algo=old)}
        | {f"{EXPERTS}.1.up_proj": _recipe(algo=new)}
    )
    experts = MagicMock(spec=RoutedExperts)
    experts.moe_config = _moe_config()
    assert isinstance(
        mixed.get_quant_method(experts, EXPERTS), prq.ModelOptPrqMoEMethod
    )
    # The same for the shards of a fused dense layer: one format, one GEMM.
    attn = "model.layers.0.self_attn"
    fused = _mixed_precision_config(
        {
            f"{attn}.q_proj": _recipe(algo=old),
            f"{attn}.k_proj": _recipe(algo=new),
            f"{attn}.v_proj": _recipe(algo=new),
        }
    )
    method = fused.get_quant_method(MagicMock(spec=LinearBase), f"{attn}.qkv_proj")
    assert method.recipe == methods[1][1]  # the dense recipe of the PRQ name
    assert fused.get_linear_format(f"{attn}.q_proj") == fused.get_linear_format(
        f"{attn}.k_proj"
    )
    # Any spelling gives one format key (Mamba2 in_proj slices group by it).
    spellings = _mixed_precision_config(
        {
            f"{attn}.{n}": _recipe(algo=a)
            for n, a in zip("qkv", (old.lower(), new.lower(), new))
        }
    )
    assert len({spellings.get_linear_format(f"{attn}.{n}") for n in "qkv"}) == 1


@pytest.mark.parametrize(
    "algo,dtype,columns",
    [
        ("PRQ1", torch.uint16, 512 // 16),
        ("PRQ2", torch.uint16, 512 // 8),
        ("PRQ3", torch.int32, 3 * 512 // 32),
    ],
)
def test_prq_codecs_set_seed_layouts(b12x_stub, monkeypatch, algo, dtype, columns):
    """Each bit width: dense and routed seed tensors of K = 512 inputs, loaded
    as their bytes (uint8) and read by B12X as `dtype` columns."""
    import vllm.model_executor.parameter as parameter_module

    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )
    recipe = prq.prq_recipe(_recipe(algo=algo), SHARED)
    assert recipe.codec is prq.PRQ_CODECS[algo]
    dense = torch.nn.Module()
    prq.ModelOptPrqLinearMethod(recipe, SHARED).create_weights(
        dense, 512, [256], 512, 256, torch.bfloat16, weight_loader=lambda *a: None
    )
    width = columns * dtype.itemsize
    assert recipe.codec.seed_dtype == dtype
    assert (dense.weight.dtype, dense.weight.shape) == (torch.uint8, (256, width))
    assert dense.weight_scale.shape == (256, 4)
    experts = torch.nn.Module()
    experts.apply_router_weight_on_input = False
    prq.ModelOptPrqMoEMethod(_moe_config(), recipe, EXPERTS).create_weights(
        experts, 2, 512, 512, torch.bfloat16
    )
    assert experts.w13_weight.shape == (2, 512, width)
    assert experts.w2_weight.shape == (2, 512, width)
    assert recipe.codec.in_features(width) == 512


def test_prq_rejects_reciprocal_scales(b12x_stub):
    """B12X decodes seed x g. A recipe with reciprocal group scales (ModelOpt
    AutoQuant: seed x G / g with weight_scale_2) fails at dispatch."""
    assert prq.prq_recipe(_recipe() | {"scale_kind": "direct"}, SHARED).group_size
    reciprocal = _recipe(algo="PRQ1") | {"scale_kind": "reciprocal"}
    with pytest.raises(ValueError, match="scale_kind"):
        prq.prq_recipe(reciprocal, SHARED)
    with pytest.raises(ValueError, match="scale_kind"):
        _mixed_precision_config({SHARED: reciprocal}).get_quant_method(
            MagicMock(spec=LinearBase), SHARED
        )


def test_prq_fused_shards_omitting_scale_kind_match_direct(b12x_stub):
    """A fused q/k/v layer whose q entry states scale_kind direct and whose k
    and v entries omit it loads: an omitted scale_kind means direct."""
    attn = "model.layers.0.self_attn"
    direct = _recipe() | {"scale_kind": "direct"}
    config = _mixed_precision_config(
        {
            f"{attn}.q_proj": direct,
            f"{attn}.k_proj": _recipe(),
            f"{attn}.v_proj": _recipe(),
        }
    )
    method = config.get_quant_method(MagicMock(spec=LinearBase), f"{attn}.qkv_proj")
    assert method.recipe == prq.PrqRecipe(prq.PRQ2, 128, 128)
    # The same through a model's packed-module mapping (a name the fused-shard
    # fallback does not know).
    mapped = _mixed_precision_config(
        {
            f"{attn}.q_proj": direct,
            f"{attn}.k_proj": _recipe(),
            f"{attn}.g_proj": _recipe(),
        }
    )
    mapped.packed_modules_mapping = {"qkg_proj": ["q_proj", "k_proj", "g_proj"]}
    method = mapped.get_quant_method(MagicMock(spec=LinearBase), f"{attn}.qkg_proj")
    assert method.recipe == prq.PrqRecipe(prq.PRQ2, 128, 128)
    with pytest.raises(ValueError, match="scale_kind"):
        _mixed_precision_config(
            {
                f"{attn}.q_proj": _recipe() | {"scale_kind": "reciprocal"},
                f"{attn}.k_proj": _recipe(),
                f"{attn}.v_proj": _recipe(),
            }
        ).get_quant_method(MagicMock(spec=LinearBase), f"{attn}.qkv_proj")


def _b12x_dense_stub(calls):
    """CPU stand-in for B12X gemm.blockscaled that enforces B12X's own call
    rules (b12x has no CPU build): BlockscaledQuery defaults as in B12X
    (output_mode "functional"), and every mm / mm_nvfp4_input call must pass
    out= if and only if its plan's output_mode is "provided"; the result is
    written into out. Each call is recorded as (name, rows, activation_mode)."""

    def check(plan, out, rows):
        if (out is None) != (plan.query.output_mode == "functional"):
            raise ValueError("packed output form differs from the plan")
        if out is not None and out.shape[0] != rows:
            raise ValueError("out rows differ from the source")

    def mm(x, weight, out=None, *, plan, bias=None, **options):
        check(plan, out, x.shape[0])
        calls.append(("mm", x.shape[0], plan.query.activation_mode))
        result = (
            out if out is not None else x.new_empty(x.shape[0], weight.out_features)
        )
        return result.fill_(1.0 if plan.query.activation_mode == "a16" else 4.0)

    def mm_nvfp4_input(values, scales, weight, *, plan, out=None, **options):
        check(plan, out, values.shape[0])
        if plan.query.activation_mode != "quantized":
            raise ValueError("mm_nvfp4_input needs the A4 plan")
        calls.append(("mm_nvfp4_input", values.shape[0], "quantized"))
        return out.fill_(4.0)

    def query(**fields):
        defaults = {"output_mode": "functional", "workspace_form": "owned"}
        return SimpleNamespace(**(defaults | fields))

    return SimpleNamespace(
        BlockscaledQuery=query,
        pack_weight=lambda seeds, scales, recipe: SimpleNamespace(
            codec=recipe,
            in_features=_DENSE_RECIPE_CODECS[recipe].in_features(seeds.shape[1]),
            out_features=seeds.shape[0],
            values=seeds,
            metadata=scales,
        ),
        plan_regimes=lambda query, exact_m: SimpleNamespace(query=query),
        workspace_size=lambda plan: 0,
        mm=mm,
        mm_nvfp4_input=mm_nvfp4_input,
    )


def _forward_context(monkeypatch, mode, metadata):
    import vllm.forward_context as forward_context

    context = SimpleNamespace(cudagraph_runtime_mode=mode, attn_metadata=metadata)
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)


def test_prq2_decode_rows_come_from_host_step_data(monkeypatch):
    from vllm.config import CUDAGraphMode

    def rows(n, decode_query=1):
        return prq._decode_rows(n, capacity=8, decode_query=decode_query)

    # Load-time warmup (no forward context): decode-size calls are decode.
    assert (rows(8), rows(9)) == (8, 0)
    # A FULL graph step is a uniform decode batch.
    _forward_context(monkeypatch, CUDAGraphMode.FULL, None)
    assert rows(4) == 4
    # Other steps: the split of a backend that reports one (Mamba, FlashInfer),
    # also next to a backend that does not (FlashAttention: num_decode_tokens 0).
    split = SimpleNamespace(num_decodes=3, num_decode_tokens=3, num_prefills=1)
    flash = SimpleNamespace(num_decode_tokens=0, max_query_len=97)
    mixed = {"attn": flash, "mamba": split}
    for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.NONE):
        _forward_context(monkeypatch, mode, mixed)
        assert rows(100) == 3
    _forward_context(monkeypatch, CUDAGraphMode.NONE, [{"attn": None}, mixed])
    assert rows(100) == 3
    # GDN counts speculative decode rows apart.
    gdn = SimpleNamespace(
        num_decodes=1, num_decode_tokens=0, num_prefills=1, num_spec_decode_tokens=4
    )
    _forward_context(monkeypatch, CUDAGraphMode.NONE, {"gdn": gdn})
    assert rows(100) == 4
    # Another backend's zero does not hide GDN's decode rows (either order).
    zero = SimpleNamespace(num_decodes=0, num_decode_tokens=0, num_prefills=1)
    for order in ((gdn, zero), (zero, gdn)):
        metadata = dict(zip(("a", "b"), order))
        _forward_context(monkeypatch, CUDAGraphMode.NONE, metadata)
        assert rows(100) == 4
    # The most decode rows that any split reports (never fewer A16 rows).
    _forward_context(monkeypatch, CUDAGraphMode.NONE, {"gdn": gdn, "mamba": split})
    assert rows(100) == 4
    # No split: a decode-only step (longest query <= 1 + K) is all decode. A
    # step with prefill tokens may hold decode rows too, which never run A4:
    # all its rows run A16, unless one request is scheduled (pure prefill, A4).
    _forward_context(monkeypatch, CUDAGraphMode.NONE, {"attn": flash})
    assert rows(100) == 100
    assert prq._decode_rows(100, 8, 1, single_request=True) == 0
    decode_only = SimpleNamespace(max_query_len=3)
    _forward_context(monkeypatch, CUDAGraphMode.NONE, {"attn": decode_only})
    assert (rows(6, decode_query=3), rows(6, decode_query=2)) == (6, 6)
    assert prq._decode_rows(6, 8, 2, single_request=True) == 0
    # No metadata at all (dummy and profile runs, no real tokens): prefill.
    _forward_context(monkeypatch, CUDAGraphMode.NONE, None)
    assert rows(100) == 0
    # A prefill-size step stays A4 even when a graph of that size exists: the
    # cap is the decode capacity, never the largest graph size.
    prefill = {
        "mamba": SimpleNamespace(num_decodes=0, num_decode_tokens=0, num_prefills=1)
    }
    _forward_context(monkeypatch, CUDAGraphMode.PIECEWISE, prefill)
    assert rows(1024) == 0
    # Decode steps above the capacity stay decode (the runtimes run them A16
    # in pieces of the capacity).
    _forward_context(monkeypatch, CUDAGraphMode.FULL, None)
    assert rows(16) == 16


def _engine_config(mode, splitting_ops, breakable=False):
    from vllm.config import CUDAGraphMode

    return SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        speculative_config=None,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode[mode],
            cudagraph_capture_sizes=[1, 2, 4, 512],
            max_cudagraph_capture_size=512,
            splitting_ops=splitting_ops,
            use_breakable_cudagraph=breakable,
        ),
    )


def test_prq2_graph_modes_split_piecewise_graphs_around_prq2_ops():
    config = _engine_config("FULL_AND_PIECEWISE", ["vllm::unified_attention"])
    assert prq._graph_sizes(config) == (1, 2, 4, 512)
    ops = config.compilation_config.splitting_ops
    assert ops == ["vllm::unified_attention", *prq._PRQ_SPLITTING_OPS]
    prq._graph_sizes(config)
    assert len(ops) == 1 + len(prq._PRQ_SPLITTING_OPS)
    # The runner can still turn FULL_DECODE_ONLY into PIECEWISE after loading
    # (speculative decoding with a single-token decode attention backend).
    decode_only = _engine_config("FULL_DECODE_ONLY", [])
    prq._graph_sizes(decode_only)
    assert decode_only.compilation_config.splitting_ops == [*prq._PRQ_SPLITTING_OPS]
    with pytest.raises(ValueError, match="cudagraph_mode=FULL"):
        prq._graph_sizes(_engine_config("FULL", []))
    breakable = _engine_config("FULL_AND_PIECEWISE", None, breakable=True)
    assert prq._graph_sizes(breakable) == (1, 2, 4, 512)
    assert prq._breakable(breakable)
    # Speculative sizes round to whole 1 + K requests, not to drafting slots.
    speculative = _engine_config("FULL_DECODE_ONLY", [])
    speculative.speculative_config = SimpleNamespace(
        num_speculative_tokens=3, max_num_new_slots_for_drafting=1
    )
    assert prq._graph_sizes(speculative) == (1, 2, 4, 512)


def test_prq2_mixes_with_other_formats_per_layer(b12x_stub, monkeypatch):
    """A Nemotron-H checkpoint where each layer has its own format: PRQ2 routed
    and shared experts, NVFP4 W4A16 Mamba projections, FP8 weight-only shared
    experts, Q8_0 attention and lm_head, an NVFP4 embedding, BF16 elsewhere."""
    import vllm.model_executor.kernels.linear as linear_kernels
    import vllm.utils.b12x as b12x_utils

    monkeypatch.setattr(
        b12x_utils,
        "get_b12x_blockscaled",
        lambda: SimpleNamespace(
            BlockQuantLinearWeight=object, is_supported=lambda: True
        ),
    )
    monkeypatch.setattr(linear_kernels, "_get_linear_backend", lambda **kw: "auto")
    q8_0 = {
        "quant_algo": "Q8_0",
        "group_size": 32,
        "block_payload_bytes": 34,
        "packing": "ggml",
    }
    config = _mixed_precision_config(
        {
            EXPERTS: _recipe(),
            SHARED: _recipe(),
            "model.layers.1.mixer.shared_experts.down_proj": {"quant_algo": "FP8"},
            "model.layers.2.mixer.in_proj": {
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16,
            },
            "model.layers.3.mixer.q_proj": q8_0,
            "lm_head": q8_0,
            "model.embed_tokens": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        }
    )
    experts = MagicMock(spec=RoutedExperts)
    experts.moe_config = _moe_config()
    linear = MagicMock(spec=LinearBase)
    expected = [
        (experts, EXPERTS, prq.ModelOptPrqMoEMethod),
        (linear, SHARED, prq.ModelOptPrqLinearMethod),
        (
            linear,
            "model.layers.1.mixer.shared_experts.down_proj",
            ModelOptLinearMethod,
        ),
        (linear, "model.layers.2.mixer.in_proj", ModelOptLinearMethod),
        (linear, "model.layers.3.mixer.q_proj", ModelOptBlockQuantLinearMethod),
        (MagicMock(spec=ParallelLMHead), "lm_head", ModelOptBlockQuantLinearMethod),
        (
            MagicMock(spec=VocabParallelEmbedding),
            "model.embed_tokens",
            ModelOptNvFp4EmbeddingMethod,
        ),
        (linear, "model.layers.3.mixer.o_proj", UnquantizedLinearMethod),
    ]
    for layer, prefix, method_type in expected:
        method = config.get_quant_method(layer, prefix)
        assert type(method) is method_type, (prefix, type(method).__name__)


def test_prq_routed_recipes_named_on_the_moe_module(b12x_stub):
    """ModelOpt may name routed projections on the MoE module ("...mixer.up_proj")
    instead of "...mixer.experts": they are the routed experts' own recipe, and a
    shared-expert sibling listed first does not set it."""
    mixer = EXPERTS.rsplit(".experts", 1)[0]
    config = _mixed_precision_config(
        {
            SHARED: _recipe(group=16, algo="PRQ3"),
            f"{mixer}.up_proj": _recipe(),
            f"{mixer}.down_proj": _recipe(),
        }
    )
    experts = MagicMock(spec=RoutedExperts)
    experts.moe_config = _moe_config()
    method = config.get_quant_method(experts, EXPERTS)
    assert isinstance(method, prq.ModelOptPrqMoEMethod)
    assert method.recipe == G128
    # One routed method serves both projections: a second format fails.
    mixed = _mixed_precision_config(
        {f"{mixer}.up_proj": _recipe(), f"{mixer}.down_proj": {"quant_algo": "FP8"}}
    )
    with pytest.raises(ValueError, match="Mixed quant_algo"):
        mixed.get_quant_method(experts, EXPERTS)


def test_group_replicated_mamba_in_proj_keeps_the_prq_tensor_check(
    b12x_stub, monkeypatch
):
    """A group-replicated Mamba2 in_proj (TP does not divide n_groups) gets the
    Mamba sharding loader; the PRQ dtype and full-width check still runs first."""
    import vllm.model_executor.parameter as parameter_module
    from vllm.model_executor.layers.mamba import mamba_mixer2

    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 2
    )

    method = prq.ModelOptPrqLinearMethod(G128, "model.layers.1.mixer.in_proj")
    layer = torch.nn.Module()
    method.create_weights(
        layer, 512, [128], 512, 128, torch.bfloat16, weight_loader=lambda *a: None
    )
    loaded = []
    mamba_mixer2._set_in_proj_weight_loader(
        layer, lambda param, tensor: loaded.append(tensor)
    )
    scale = layer.weight_scale
    for bad in (
        torch.zeros(128, 16, dtype=torch.float8_e4m3fn),  # a G32 scale
        torch.zeros(128, 4),  # not E4M3
    ):
        with pytest.raises(ValueError, match="invalid PRQ tensor"):
            scale.weight_loader(scale, bad)
    assert loaded == []
    good = torch.zeros(128, 4, dtype=torch.float8_e4m3fn)
    scale.weight_loader(scale, good)
    assert len(loaded) == 1 and loaded[0] is good


@pytest.mark.parametrize("named_on_moe", [False, True])
def test_prq_routed_entries_must_share_one_recipe(b12x_stub, named_on_moe):
    """One routed plan serves every expert: entries with another group size,
    per expert or named on the MoE module, fail instead of the first winning."""
    mixer = EXPERTS.rsplit(".experts", 1)[0]
    if named_on_moe:
        layers = {
            f"{mixer}.up_proj": _recipe(),
            f"{mixer}.down_proj": _recipe(group=32),
        }
    else:
        layers = {
            f"{EXPERTS}.0.up_proj": _recipe(),
            f"{EXPERTS}.1.up_proj": _recipe(group=32),
        }
    experts = MagicMock(spec=RoutedExperts)
    experts.moe_config = _moe_config()
    with pytest.raises(ValueError, match="Mixed PRQ recipes"):
        _mixed_precision_config(layers).get_quant_method(experts, EXPERTS)


def test_prq_moe_requires_a_supported_device(b12x_stub, monkeypatch):
    """Routed-only PRQ checkpoints fail at layer init off SM12x, not at the
    profile run's first B12X call."""
    monkeypatch.setattr(
        prq, "get_b12x_fused_moe", lambda: SimpleNamespace(is_supported=lambda: False)
    )
    with pytest.raises(ValueError, match="require B12X on SM12x"):
        prq.ModelOptPrqMoEMethod(_moe_config(), G128, EXPERTS)


def test_prq2_moe_rejects_gated_experts(b12x_stub):
    moe = _moe_config()
    moe.activation = MoEActivation.SWIGLUOAI
    with pytest.raises(ValueError, match="do not support activation swigluoai"):
        prq.ModelOptPrqMoEMethod(moe, G128, EXPERTS)


_CODECS_ALL = pytest.mark.parametrize(
    "codec", list(prq.PRQ_CODECS.values()), ids=lambda c: c.quant_algo
)


def _random(shape, dtype):
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, dtype=torch.uint8)
    if dtype == torch.uint16:
        return torch.randint(0, 65536, shape, dtype=torch.int32).to(torch.uint16)
    return (torch.rand(shape) + 0.5).to(dtype)


@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
def test_prq2_moe_loads_tp_slices(b12x_stub, tp_size, tp_rank):
    hidden, inter, group = 256, 512, 128
    local_i = inter // tp_size
    method = prq.ModelOptPrqMoEMethod(_moe_config(tp_size, tp_rank), G128, EXPERTS)
    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    layer.layer_name = EXPERTS
    layer.is_fused_checkpoint_transposed = False
    layer.shared_expert_online_loader = None
    layer._orient_fused_weight = RoutedExperts._orient_fused_weight
    layer.get_expert_mapping = lambda **kwargs: (
        RoutedExperts.build_expert_params_mapping(
            "up_proj",
            "down_proj",
            None,
            num_experts=2,
            routed_experts_prefix="",
            **kwargs,
        )
    )
    method.create_weights(layer, 2, hidden, local_i, torch.bfloat16)
    for projection, name, full in (
        ("up", "w13_weight", (inter, hidden // 4)),
        ("up", "w13_weight_scale", (inter, hidden // group)),
        ("down", "w2_weight", (hidden, inter // 4)),
        ("down", "w2_weight_scale", (hidden, inter // group)),
    ):
        param = getattr(layer, name)
        param.data.view(torch.uint8).zero_()
        source = _random(full, param.dtype)
        suffix = "weight_scale" if name.endswith("scale") else "weight"
        loaded = list(
            RoutedExperts.load_weights(
                layer, [(f"1.{projection}_proj.{suffix}", source)]
            )
        )
        assert loaded == [name]
        if projection == "up":
            expected = source[tp_rank * local_i : (tp_rank + 1) * local_i]
        else:
            cols = full[1] // tp_size
            expected = source[:, tp_rank * cols : (tp_rank + 1) * cols]
        assert torch.equal(param[1].view(torch.uint8), expected.view(torch.uint8))
        assert param[0].view(torch.uint8).count_nonzero() == 0
    with pytest.raises(ValueError, match="invalid PRQ tensor"):
        layer.w2_weight.weight_loader(
            layer.w2_weight, torch.zeros(hidden, inter // 4), "w2_weight", "w2", 0
        )


@pytest.mark.parametrize("parallel", ["row", "column"])
@pytest.mark.parametrize("tp_rank", [0, 1])
def test_prq2_dense_loads_tp_slices(b12x_stub, monkeypatch, parallel, tp_rank):
    import vllm.model_executor.parameter as parameter_module

    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_rank", lambda: tp_rank
    )
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 2
    )
    method = prq.ModelOptPrqLinearMethod(G128, SHARED)
    layer = torch.nn.Module()
    n, k = (128, 256) if parallel == "row" else (64, 512)
    method.create_weights(
        layer, k, [n], 512, 128, torch.bfloat16, weight_loader=lambda *args: None
    )
    assert b12x_stub.compilation_config.static_forward_context[SHARED] is layer
    for name, width in (("weight", 512 // 4), ("weight_scale", 512 // 128)):
        param = getattr(layer, name)
        source = _random((128, width), param.dtype)
        if parallel == "row":
            param.load_row_parallel_weight(source)
            part = width // 2
            expected = source[:, tp_rank * part : (tp_rank + 1) * part]
        else:
            param.load_column_parallel_weight(source)
            expected = source[tp_rank * n : (tp_rank + 1) * n]
        assert torch.equal(param.view(torch.uint8), expected.view(torch.uint8))


@_CODECS_ALL
def test_prq_uint8_seeds_reach_b12x_as_the_old_layout(b12x_stub, monkeypatch, codec):
    """Checkpoints store seeds as their little-endian bytes (uint8), and B12X
    takes the same bytes: a dense row-parallel rank (K sliced on seed
    boundaries) and routed experts. Old uint16/int32 tensors and wrong byte
    widths are rejected."""
    import vllm.model_executor.parameter as parameter_module

    seen = []

    class Stop(Exception):
        pass

    def runtime(*args, **kwargs):
        seen.append(args)
        raise Stop

    monkeypatch.setattr(prq, "PrqLinearRuntime", runtime)
    monkeypatch.setattr(prq, "PrqMoERuntime", runtime)
    monkeypatch.setattr(prq, "_token_capacity", lambda config, sizes: 8)
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 2
    )
    algo = _recipe(algo=codec.quant_algo)
    k, width = 512, codec.seed_bytes(512)
    seeds, scales = _planes((), 64, k, "cpu", codec)
    method = prq.ModelOptPrqLinearMethod(prq.prq_recipe(algo, SHARED), SHARED)
    layer = torch.nn.Module()
    method.create_weights(
        layer,
        k // 2,
        [64],
        k,
        64,
        torch.bfloat16,
        weight_loader=lambda param, w: param.load_row_parallel_weight(w),
    )
    weight = layer.weight
    for bad in (seeds.view(codec.seed_dtype), seeds[:, :-4]):
        with pytest.raises(ValueError, match="invalid PRQ tensor"):
            weight.weight_loader(weight, bad)
    weight.weight_loader(weight, seeds)
    layer.weight_scale.weight_loader(layer.weight_scale, scales)
    with pytest.raises(Stop):
        method.process_weights_after_loading(layer)
    assert seen[-1][0].dtype == torch.uint8
    assert torch.equal(seen[-1][0], seeds[:, width // 2 :])

    experts = prq.ModelOptPrqMoEMethod(
        _moe_config(), prq.prq_recipe(algo, EXPERTS), EXPERTS
    )
    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    experts.create_weights(layer, 2, k, k, torch.bfloat16)
    planes = {}
    for name, projection in (("w13", "w1"), ("w2", "w2")):
        planes[name] = _planes((2,), k, k, "cpu", codec)
        weight = getattr(layer, f"{name}_weight")
        scale = getattr(layer, f"{name}_weight_scale")
        with pytest.raises(ValueError, match="prq_repack"):
            old = planes[name][0][0].view(codec.seed_dtype)
            weight.weight_loader(weight, old, name, projection, 0)
        for e in range(2):
            source = planes[name][0][e]
            weight.weight_loader(weight, source, name, projection, e)
            scale.weight_loader(scale, planes[name][1][e], name, projection, e)
    with pytest.raises(Stop):
        experts.process_weights_after_loading(layer)
    assert torch.equal(seen[-1][0], planes["w13"][0])
    assert torch.equal(seen[-1][2], planes["w2"][0])


def _b12x_gpu():
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        return False
    try:
        prq._require_prq_b12x(prq.PRQ2)  # the uint8 seed-byte API
    except ValueError:
        return False
    return True


def _prq2_reference():
    """B12X reference decode and its codec objects by PRQ codec name, or None.
    PRQ1 also has one entry per seed codebook ("p1_knuth64", ...)."""
    try:
        from b12x._lib.prq_codec import P2, P3, decode, p1_active
    except ImportError:
        return None
    codecs = {"p1": p1_active(), "p2": P2, "p3": P3}
    try:
        from b12x._lib.prq_codec import P1_CODEBOOKS
    except ImportError:
        P1_CODEBOOKS = {}
    codecs |= {f"p1_{book}": c for book, c in P1_CODEBOOKS.items()}
    return decode, codecs


def _planes(lead, rows, k, device, codec=prq.PRQ2):
    """Random seeds (every bit pattern is valid) and signed E4M3 scales."""
    halves = 2 if codec.seed_dtype == torch.int32 else 1
    columns = codec.seed_columns(k) * halves
    seeds = torch.randint(0, 65536, (*lead, rows, columns), dtype=torch.int32)
    seeds = seeds.to(torch.uint16).view(torch.uint8)  # the seed bytes
    signs = torch.randint(0, 2, (*lead, rows, k // 128)) * 2 - 1
    scales = (signs / (2.64 * k**0.5)).to(torch.float8_e4m3fn)
    return seeds.to(device), scales.to(device)


def _dequant(seeds, scales, codec=prq.PRQ2, book=None, group=128):
    decode, codecs = _prq2_reference()
    name = codec.b12x_codec if book is None else f"{codec.b12x_codec}_{book}"
    weights = decode(codecs[name], seeds.cpu(), scales.cpu(), group)
    return weights.to(torch.float32).to(seeds.device)


def _assert_rel_close(out, reference, tol=0.05):
    """Largest relative error of a row: an elementwise atol near the output RMS
    would pass a halved output, and a whole-output norm a dropped row."""
    reference = reference.float()
    norm = reference.norm(dim=-1).clamp_min(1e-12)  # an all-zero row needs 0
    err = (out.float() - reference).norm(dim=-1) / norm
    worst = err.max().item()
    assert worst < tol, f"relative row error {worst:.4f} >= {tol}"


_CODECS = pytest.mark.parametrize("codec", list(prq.PRQ_CODECS.values()), ids=str)


def _nvfp4_round_trip(x, divide=True):
    """BF16 -> FP32 values of a B12X NVFP4 activation quantizer (unit global
    scale): E4M3 block scale amax / 6 per 16 values, E2M1 round to nearest with
    ties to even. B12X has two quantizers: the routed MoE kernels divide by the
    scale exactly (`divide=True`); the dense Triton quantizer multiplies by a
    rounded reciprocal (`divide=False`), which can move an exact tie onto the
    odd code."""
    blocks = x.float().reshape(*x.shape[:-1], -1, 16)
    scale = (blocks.abs().amax(-1, keepdim=True) / 6).to(torch.float8_e4m3fn).float()
    if divide:
        scaled = torch.where(scale == 0, 0.0, blocks / scale)
    else:
        scaled = blocks * torch.where(scale == 0, 0.0, 1 / scale)
    z = scaled.abs().clamp_max(6)
    code = sum(
        (z > t if strict else z >= t).to(torch.int64)
        for t, strict in (
            (0.25, True),
            (0.75, False),
            (1.25, True),
            (1.75, False),
            (2.5, True),
            (3.5, False),
            (5.0, True),
        )
    )
    e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=x.device)
    return (e2m1[code] * blocks.sign() * scale).reshape(x.shape)


def _nvfp4_dense(x):
    return _nvfp4_round_trip(x, divide=False)


_GPU_SKIP = pytest.mark.skipif(
    not _b12x_gpu() or _prq2_reference() is None,
    reason="requires B12X with the PRQ reference decode on an SM12x GPU",
)


def _routes(tokens, experts, top_k, device):
    ids = torch.stack(
        [torch.randperm(experts, device=device)[:top_k] for _ in range(tokens)]
    ).to(torch.int32)
    return ids, torch.softmax(torch.randn(tokens, top_k, device=device), -1)


def _moe_reference(x, probs, ids, up, down, a4):
    quant = _nvfp4_round_trip if a4 else (lambda t: t.float())
    reference = torch.zeros(x.shape, device=x.device)
    for t in range(x.shape[0]):
        for slot in range(ids.shape[1]):
            e = ids[t, slot]
            h = torch.relu(quant(x[t]) @ up[e].T) ** 2
            reference[t] += probs[t, slot] * (quant(h.bfloat16()) @ down[e].T)
    return reference


@_GPU_SKIP
@_CODECS
@torch.inference_mode()
@pytest.mark.parametrize(
    "tokens,decode", [(1, True), (512, True), (8, False), (129, False)]
)
def test_prq_moe_matches_dequantized_reference(codec, tokens, decode):
    """Decode-size calls (load-time warmup rule: rows <= decode capacity) run
    A16, up to the 512-row capacity; longer calls run A4, staged at 129 rows
    where B12X admits the shape."""
    if codec.staged_prefill_required and tokens > 128 and not decode:
        pytest.skip("PRQ1/PRQ3 prefill above 128 tokens needs a staged geometry")
    torch.manual_seed(0)
    experts, hidden, inter, top_k, device = 4, 512, 256, 2, "cuda"
    w13 = _planes((experts,), inter, hidden, device, codec)
    w2 = _planes((experts,), hidden, inter, device, codec)
    capacity = 512 if decode else tokens - 1
    runtime = prq.PrqMoERuntime(
        *w13,
        *w2,
        recipe=prq.PrqRecipe(codec, 128, 128),
        graph_sizes=(),
        decode_capacity=max(capacity, 1),
    )
    try:
        x = (torch.randn(tokens, hidden, device=device) * 0.125).bfloat16()
        ids, probs = _routes(tokens, experts, top_k, device)
        out = runtime(x, probs, ids).float()
        key = runtime.execution_key
        assert key is not None and key[3] is decode
        up, down = _dequant(*w13, codec), _dequant(*w2, codec)
        reference = _moe_reference(x, probs, ids, up, down, not decode)
        _assert_rel_close(out, reference)
    finally:
        runtime.close()


@_GPU_SKIP
@torch.inference_mode()
def test_prq_moe_eager_decode_reuses_power_of_two_plans():
    """Without CUDA graphs, decode calls of varying sizes run on one capacity
    plan per power of two (no B12X preparation per new size) and stay A16
    exact."""
    torch.manual_seed(0)
    experts, hidden, inter, top_k, device = 4, 512, 256, 2, "cuda"
    w13 = _planes((experts,), inter, hidden, device)
    w2 = _planes((experts,), hidden, inter, device)
    runtime = prq.PrqMoERuntime(*w13, *w2, graph_sizes=(), decode_capacity=64)
    try:
        up, down = _dequant(*w13), _dequant(*w2)
        for tokens in (9, 10, 11, 12, 9, 20, 40, 64, 3):
            x = (torch.randn(tokens, hidden, device=device) * 0.125).bfloat16()
            ids, probs = _routes(tokens, experts, top_k, device)
            out = runtime(x, probs, ids).float()
            reference = _moe_reference(x, probs, ids, up, down, False)
            _assert_rel_close(out, reference)
        # Plans of 16, 32, 64 and 4 rows.
        assert runtime.prepared_calls == 4
    finally:
        runtime.close()


def test_prq_moe_eager_decode_keys_are_powers_of_two():
    runtime = object.__new__(prq.PrqMoERuntime)
    runtime.graph_sizes, runtime.decode_capacity, runtime.prefill_rows = (), 48, 0
    ids = torch.zeros(1, 2, dtype=torch.int32)
    weights = torch.zeros(1, 2)

    def key(rows, graph_sizes=()):
        runtime.graph_sizes = graph_sizes
        return runtime._key(torch.zeros(rows, 8), ids, weights, True)[0]

    rows = (1, 3, 5, 9, 16, 17, 33, 48)
    assert [key(r) for r in rows] == [1, 4, 8, 16, 16, 32, 48, 48]
    # Graph sizes keep exact decode plans (graphs replay them); other counts
    # snap up to the smallest warmed graph size that holds them.
    assert [key(r, (1, 2, 4, 8)) for r in (4, 5, 8, 9)] == [4, 8, 8, 16]
    assert key(30, (1, 2, 4, 8, 64)) == 32  # 64 exceeds the decode capacity


@_GPU_SKIP
@torch.inference_mode()
def test_prq_moe_prefill_capacity_plans_serve_new_lengths():
    """Prompt chunks of new lengths reuse the two prefill capacity plans (no
    B12X preparation after the first call of each) and stay correct."""
    torch.manual_seed(0)
    experts, hidden, inter, top_k, device = 4, 512, 256, 2, "cuda"
    w13 = _planes((experts,), inter, hidden, device)
    w2 = _planes((experts,), hidden, inter, device)
    runtime = prq.PrqMoERuntime(*w13, *w2, graph_sizes=(), decode_capacity=1)
    try:
        runtime.prefill_rows = 600
        up, down = _dequant(*w13), _dequant(*w2)
        for tokens in (8, 50, 128, 129, 333, 600):
            x = (torch.randn(tokens, hidden, device=device) * 0.125).bfloat16()
            ids, probs = _routes(tokens, experts, top_k, device)
            out = runtime(x, probs, ids).float()
            reference = _moe_reference(x, probs, ids, up, down, True)
            _assert_rel_close(out, reference)
        assert runtime.prepared_calls == 2
    finally:
        runtime.close()


def test_prq_moe_short_prefill_warmup_does_not_restore_a_closed_session(
    monkeypatch,
):
    """If preparing the short prefill plan grows the workspace and closes the
    selected execution, the warmup leaves the short plan selected."""
    runtime = object.__new__(prq.PrqMoERuntime)
    runtime.prefill_rows = 8192
    decode = SimpleNamespace(close=lambda: None)
    short_session = SimpleNamespace(close=lambda: None)
    decode_key = (1, 6, torch.float32, True, 0)
    short_key = (128, 6, torch.float32, False, 0)
    runtime._graph_executions = {decode_key: (decode, 0, 0)}
    runtime._prefill_executions = {}
    runtime._executions, runtime._decode_executions = {}, {}
    runtime.session, runtime.execution, runtime.scratch = decode, 0, 0
    runtime.execution_key = decode_key
    monkeypatch.setattr(runtime, "_inputs", lambda *args: (None, None, None))
    monkeypatch.setattr(runtime, "_scratch_current", lambda scratch, lane: True)

    def prepare(*args, **kwargs):  # grows the workspace: drops the decode plan
        runtime._graph_executions.clear()
        runtime._prefill_executions[short_key] = (short_session, 1, 1)
        runtime.session, runtime.execution, runtime.scratch = short_session, 1, 1
        runtime.execution_key = short_key

    monkeypatch.setattr(runtime, "_prepare", prepare)
    runtime._warm_short_prefill(6)
    assert runtime.session is short_session and runtime.execution_key == short_key


@_GPU_SKIP
@torch.inference_mode()
def test_prq_moe_short_prefill_plan_survives_workspace_growth(monkeypatch):
    """A long prefill grows vLLM's shared workspace and closes the short plan;
    the short plan is prepared again during that call, so the next short
    prompt prepares nothing."""
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        reset_workspace_manager,
    )

    torch.manual_seed(0)
    experts, hidden, inter, top_k, device = 4, 512, 256, 2, "cuda"
    w13 = _planes((experts,), inter, hidden, device)
    w2 = _planes((experts,), hidden, inter, device)
    init_workspace_manager(torch.device(device))
    try:
        runtime = prq.PrqMoERuntime(*w13, *w2, graph_sizes=(), decode_capacity=1)
        runtime.prefill_rows = 4096
        runtime.warmup(top_k)
        up, down = _dequant(*w13), _dequant(*w2)
        for tokens in (50, 4096, 60):
            x = (torch.randn(tokens, hidden, device=device) * 0.125).bfloat16()
            ids, probs = _routes(tokens, experts, top_k, device)
            out = runtime(x, probs, ids).float()
            if tokens == 4096:
                after_long = runtime.prepared_calls
            else:
                reference = _moe_reference(x, probs, ids, up, down, True)
                _assert_rel_close(out, reference)
        assert runtime.prepared_calls == after_long
        runtime.close()
    finally:
        reset_workspace_manager()


@_GPU_SKIP
@torch.inference_mode()
def test_prq_moe_staged_capacity_plan_matches_exact_plans():
    """A staged prefill plan (a Nemotron-H MoE geometry: 256 experts, hidden
    1024, I 1280, top-k 9) serves chunks of fewer rows than it was planned
    for; each output matches the plan for that exact count."""
    torch.manual_seed(0)
    experts, hidden, inter, top_k, device = 256, 1024, 1280, 9, "cuda"
    w13 = _planes((experts,), inter, hidden, device)
    w2 = _planes((experts,), hidden, inter, device)
    capacity = prq.PrqMoERuntime(*w13, *w2, graph_sizes=(), decode_capacity=1)
    if not capacity._staged_geometry(top_k):
        capacity.close()
        pytest.skip("B12X staged prefill needs SM121")
    exact = prq.PrqMoERuntime(*w13, *w2, graph_sizes=(), decode_capacity=1)
    capacity.prefill_rows = 1024
    for tokens in (200, 333):
        x = (torch.randn(tokens, hidden, device=device) * 0.125).bfloat16()
        ids, probs = _routes(tokens, experts, top_k, device)
        # Same staged kernels and deterministic routing: equal BF16 outputs.
        assert torch.equal(capacity(x, probs, ids), exact(x, probs, ids))
        capacity_key, exact_key = capacity.execution_key, exact.execution_key
        assert capacity_key is not None and capacity_key[0] == 1024
        assert exact_key is not None and exact_key[0] == tokens
    assert capacity.prepared_calls == 1
    capacity.close()
    exact.close()


@_GPU_SKIP
@torch.inference_mode()
def test_prq2_mixed_step_runs_decode_rows_a16_and_prefill_rows_a4(monkeypatch):
    from vllm.config import CUDAGraphMode

    torch.manual_seed(0)
    experts, hidden, inter, top_k, device = 4, 512, 256, 2, "cuda"
    w13 = _planes((experts,), inter, hidden, device)
    w2 = _planes((experts,), hidden, inter, device)
    runtime = prq.PrqMoERuntime(*w13, *w2, graph_sizes=(), decode_capacity=8)
    try:
        dense_seeds, dense_scales = _planes((), 512, hidden, device)
        dense = prq.PrqLinearRuntime(
            dense_seeds,
            dense_scales,
            capacity=512,
            graph_sizes=(),
            decode_capacity=8,
        )
        x = (torch.randn(200, hidden, device=device) * 0.125).bfloat16()
        ids, probs = _routes(200, experts, top_k, device)
        metadata = {
            "layer": SimpleNamespace(num_decodes=5, num_decode_tokens=5, num_prefills=1)
        }
        _forward_context(monkeypatch, CUDAGraphMode.PIECEWISE, metadata)
        moe_out, dense_out = runtime(x, probs, ids).float(), dense(x).float()
        up, down = _dequant(*w13), _dequant(*w2)
        weight = _dequant(dense_seeds, dense_scales)
        for rows, a4 in ((slice(0, 5), False), (slice(5, 200), True)):
            quant = _nvfp4_dense if a4 else (lambda t: t.float())
            _assert_rel_close(
                moe_out[rows],
                _moe_reference(x[rows], probs[rows], ids[rows], up, down, a4),
            )
            _assert_rel_close(dense_out[rows], quant(x[rows]) @ weight.T)
    finally:
        runtime.close()


@_GPU_SKIP
@_CODECS
@torch.inference_mode()
@pytest.mark.parametrize("rows,decode", [(1, True), (32, True), (300, False)])
def test_prq_dense_matches_dequantized_reference(codec, rows, decode):
    torch.manual_seed(0)
    n, k, device = 256, 512, "cuda"
    seeds, scales = _planes((), n, k, device, codec)
    runtime = prq.PrqLinearRuntime(
        seeds,
        scales,
        codec=codec,
        capacity=512,
        graph_sizes=(),
        decode_capacity=32,
    )
    x = (torch.randn(rows, k, device=device) * 0.125).bfloat16()
    quant = (lambda t: t.float()) if decode else _nvfp4_dense
    reference = quant(x) @ _dequant(seeds, scales, codec).T
    _assert_rel_close(runtime(x).float(), reference)


@_GPU_SKIP
@torch.inference_mode()
def test_prq_dense_call_above_the_a4_capacity_matches_the_reference():
    """A call above the A4 plan's capacity (a multimodal encoder can exceed the
    decoder token budget) runs A4 in pieces, including a partial last piece."""
    torch.manual_seed(0)
    n, k, device = 256, 512, "cuda"
    seeds, scales = _planes((), n, k, device, prq.PRQ2)
    runtime = prq.PrqLinearRuntime(
        seeds, scales, capacity=64, graph_sizes=(), decode_capacity=8
    )
    x = (torch.randn(150, k, device=device) * 0.125).bfloat16()
    reference = _nvfp4_dense(x) @ _dequant(seeds, scales, prq.PRQ2).T
    _assert_rel_close(runtime(x).float(), reference)


def test_prq_breakable_graphs_run_prq_calls_as_eager_breaks(monkeypatch):
    """Under a breakable capture the PRQ call is recorded as an eager break that
    writes into the caller's output, so the decode/prefill choice reruns at
    every replay."""
    from vllm.compilation import breakable_cudagraph

    recorded = []
    capture = SimpleNamespace(_capturing=True, add_eager=recorded.append)
    monkeypatch.setattr(breakable_cudagraph, "_weak_ref_capture_arg", lambda a: a)
    monkeypatch.setattr(
        breakable_cudagraph.BreakableCUDAGraphCapture, "current", lambda: capture
    )

    def run(x, bias=None, out=None):
        result = torch.ones(2, 4)
        return result if out is None else out.copy_(result)

    runtime = MagicMock(side_effect=run)
    method = object.__new__(prq.ModelOptPrqLinearMethod)
    method.runtime, method.breakable = runtime, True
    runtime.outputs, runtime.static_input = 4, False
    out = method.apply(None, torch.zeros(2, 8))
    assert out.shape == (2, 4) and len(recorded) == 1 and not runtime.called
    recorded[0]()  # replay: the runtime runs and fills the same output
    assert runtime.call_count == 1 and torch.equal(out, torch.ones(2, 4))
    # A producer-quantized input is an eager break too (no capture of the
    # NVFP4-input GEMM inside a breakable piecewise graph).
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )

    runtime.call_nvfp4_input = MagicMock(
        side_effect=lambda x, bias, out: out.fill_(3.0)
    )
    qa = QuantizedActivation(
        torch.zeros(2, 4, dtype=torch.uint8),
        torch.zeros(128, 4),
        torch.bfloat16,
        torch.Size((2, 8)),
        kNvfp4Dynamic,
        unquantized=torch.zeros(2, 8),
    )
    out = method.apply(None, qa)
    assert len(recorded) == 2 and not runtime.call_nvfp4_input.called
    recorded[1]()
    assert torch.equal(out, torch.full((2, 4), 3.0).bfloat16())
    # Outside a capture (eager steps) the runtime runs directly: no output copy.
    capture._capturing = False
    direct = method.apply(None, torch.zeros(2, 8))
    assert len(recorded) == 2 and runtime.call_count == 2
    assert torch.equal(direct, torch.ones(2, 4))


def test_prq_decode_capacity_stays_within_the_graph_sizes():
    def config(max_num_seqs, sizes, k=0):
        return SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
            speculative_config=SimpleNamespace(
                num_speculative_tokens=k, max_num_new_slots_for_drafting=0
            )
            if k
            else None,
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=sizes),
        )

    assert prq._decode_capacity(config(4, [1, 2, 8, 16])) == 8
    assert prq._decode_capacity(config(4, [1, 2, 8, 16], k=3)) == 16
    # More sequences than the largest graph: the largest graph size.
    assert prq._decode_capacity(config(1024, [1, 256, 512])) == 512
    assert prq._decode_capacity(config(7, [])) == 7
    assert prq._pieces(0, 5, 2) == [slice(0, 2), slice(2, 4), slice(4, 5)]


def test_prq_dense_takes_a_producer_quantized_nvfp4_input(monkeypatch):
    """A QuantizedActivation (kNvfp4Dynamic) runs the A4 plan through
    mm_nvfp4_input on all rows; the decode rows (the first ones) are replaced
    by A16 results on the unquantized rows, which a flagged layer needs."""
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
        kNvfp4Dynamic,
    )

    calls = []
    runtime = object.__new__(prq.PrqLinearRuntime)
    runtime.api = SimpleNamespace(
        # The A4 plan has a provided output: every call passes out=.
        mm_nvfp4_input=lambda v, s, w, plan, out, **o: (
            calls.append((v.shape, plan)) or out.fill_(1.0)
        )
    )
    runtime.k, runtime.outputs, runtime.decode_capacity = 32, 4, 2
    runtime.decode_query, runtime.capacity = 1, 64
    runtime.packed, runtime.plans = "packed", {False: "a4", True: "a16"}
    runtime.workspace_bytes = {False: 0, True: 0}
    runtime.graph_sizes, runtime.warmed = frozenset(), set()
    a16 = []

    def run(x, bias, decode, out=None):
        a16.append(x.shape)
        return torch.zeros(x.shape[0], 4) if out is None else out.zero_()

    runtime._run = run
    method = object.__new__(prq.ModelOptPrqLinearMethod)
    method.runtime, method.breakable = runtime, False
    decode_rows = []
    monkeypatch.setattr(
        prq, "_decode_rows", lambda rows, cap, q, single=False: decode_rows[0]
    )

    def activation(rows, key=kNvfp4Dynamic, unquantized=True):
        data = torch.zeros(1, rows, 16, dtype=torch.uint8)
        return QuantizedActivation(
            data,
            torch.zeros(1),
            torch.bfloat16,
            torch.Size((1, rows, 32)),
            key,
            unquantized=torch.ones(1, rows, 32) if unquantized else None,
        )

    decode_rows[:] = [0]  # prefill only: all rows from the NVFP4 data
    out = method.apply(None, activation(12), bias=torch.ones(4))
    assert torch.equal(out, torch.full((1, 12, 4), 2.0)) and not a16
    assert calls == [((12, 16), "a4")]
    decode_rows[:] = [3]  # mixed: 3 decode rows in A16 pieces of 2 rows
    out = method.apply(None, activation(12))
    assert torch.equal(out[0, :3], torch.zeros(3, 4))
    assert torch.equal(out[0, 3:], torch.ones(9, 4))
    assert a16 == [(2, 32), (1, 32)]
    with pytest.raises(RuntimeError, match="unquantized rows"):
        method.apply(None, activation(12, unquantized=False))
    with pytest.raises(ValueError, match="cannot consume"):
        method.apply(None, activation(12, kFp8DynamicTokenSym))


def test_prq_dense_nvfp4_input_above_the_a4_capacity_runs_bf16_pieces():
    """A producer-quantized input above the A4 plan's capacity (a compiled
    multimodal encoder) runs its 16-bit rows A4 in pieces of the capacity: the
    swizzled scales cannot be sliced."""
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )

    runtime = object.__new__(prq.PrqLinearRuntime)
    runtime.k, runtime.outputs, runtime.capacity = 32, 4, 4
    runtime.decode_capacity, runtime.decode_query, runtime.decode_bound = 2, 1, None
    runtime.graph_sizes, runtime.warmed = (), set()
    runtime.api = SimpleNamespace(mm_nvfp4_input=lambda *a, **k: pytest.fail("A4"))
    calls = []
    runtime._run = lambda x, bias, decode, out: calls.append((x.shape[0], decode))
    rows = torch.zeros(10, 32, dtype=torch.bfloat16)
    qa = QuantizedActivation(
        torch.zeros(10, 16, dtype=torch.uint8),
        torch.zeros(128, 4),
        rows.dtype,
        rows.shape,
        kNvfp4Dynamic,
        unquantized=rows,
    )
    runtime.call_nvfp4_input(qa)
    assert calls == [(4, False), (4, False), (2, False)]
    qa.unquantized = None
    with pytest.raises(ValueError, match="exceeds the A4 plan capacity"):
        runtime.call_nvfp4_input(qa)


def test_prq_dense_offers_the_nvfp4_input_only_for_prefill_steps(monkeypatch):
    import vllm.forward_context as forward_context
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )

    runtime = object.__new__(prq.PrqLinearRuntime)
    runtime.decode_capacity, runtime.decode_query = 8, 1
    assert runtime.nvfp4_input_key() is None  # no forward context
    context = SimpleNamespace(batch_descriptor=SimpleNamespace(num_tokens=64))
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)
    decode_rows = [64]
    monkeypatch.setattr(
        prq, "_decode_rows", lambda rows, cap, q, single=False: decode_rows[0]
    )
    assert runtime.nvfp4_input_key() is None  # decode-only step keeps BF16
    decode_rows[:] = [5]
    assert runtime.nvfp4_input_key() == kNvfp4Dynamic
    # A traced graph serves every step: offer the key, the splitting op splits.
    decode_rows[:] = [64]
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert runtime.nvfp4_input_key() == kNvfp4Dynamic


def test_prq_dense_dual_input_under_compile_is_a_splitting_op(monkeypatch):
    """Under torch.compile a dual producer output goes to
    vllm::prq_linear_nvfp4_out (a splitting op) with an output allocated in
    traced code; the runtime gets the NVFP4 data and all unquantized rows."""
    import vllm.forward_context as forward_context
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )

    seen = []

    def call(qa, bias=None, out=None):
        seen.append((qa, out))
        return out.fill_(3.0)

    runtime = SimpleNamespace(outputs=4, call_nvfp4_input=call, static_input=False)
    method = object.__new__(prq.ModelOptPrqLinearMethod)
    method.runtime, method.breakable, method.prefix = runtime, False, "layer.0"
    layer = SimpleNamespace(quant_method=method)
    context = SimpleNamespace(no_compile_layers={"layer.0": layer})
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    y = torch.randn(2, 3, 32).bfloat16()
    data = torch.zeros(2, 3, 16, dtype=torch.uint8)
    scale = torch.zeros(128, 4)
    qa = QuantizedActivation(data, scale, y.dtype, y.shape, kNvfp4Dynamic, y)
    out = method.apply(None, qa)
    assert out.shape == (2, 3, 4) and out.dtype == torch.bfloat16
    assert torch.equal(out, torch.full((2, 3, 4), 3.0, dtype=torch.bfloat16))
    got, target = seen[0]
    assert target.data_ptr() == out.data_ptr()
    assert got.quant_key == kNvfp4Dynamic and got.scale is scale
    assert torch.equal(got.data, data.view(6, 16))
    assert torch.equal(got.unquantized, y.view(6, 32)) and got.orig_shape == (6, 32)
    assert "vllm::prq_linear_nvfp4_out" in prq._PRQ_SPLITTING_OPS
    # An NVFP4-only input cannot reach the decode rows under compile either.
    with pytest.raises(ValueError, match="unquantized rows"):
        method.apply(
            None, QuantizedActivation(data, scale, y.dtype, y.shape, kNvfp4Dynamic)
        )


def test_prq_dense_dual_input_traces_to_the_splitting_op(monkeypatch):
    """torch.compile(fullgraph=True) of the consumer on a dual producer output:
    the captured graph holds vllm::prq_linear_nvfp4_out (fake impl traced) and
    no BF16 prq_linear_out; the compiled call reaches the runtime."""
    import vllm.forward_context as forward_context
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )

    calls = []

    def call(qa, bias=None, out=None):
        calls.append(qa.unquantized.shape)
        return out.fill_(5.0)

    runtime = SimpleNamespace(outputs=4, call_nvfp4_input=call, static_input=False)
    method = object.__new__(prq.ModelOptPrqLinearMethod)
    method.runtime, method.breakable, method.prefix = runtime, False, "layer.0"
    context = SimpleNamespace(
        no_compile_layers={"layer.0": SimpleNamespace(quant_method=method)}
    )
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    def fn(data, scale, y):
        qa = QuantizedActivation(data, scale, y.dtype, y.shape, kNvfp4Dynamic, y)
        return method.apply(None, qa)

    torch.compiler.reset()
    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    y = torch.randn(6, 32).bfloat16()
    out = compiled(torch.zeros(6, 16, dtype=torch.uint8), torch.zeros(128, 4), y)
    targets = {str(n.target) for g in graphs for n in g.graph.nodes}
    assert any("prq_linear_nvfp4_out" in t for t in targets), targets
    assert not any("prq_linear_out.default" in t for t in targets), targets
    assert calls == [(6, 32)] and torch.equal(out, torch.full((6, 4), 5.0).bfloat16())


def _dual_input(producer, rows, k, device):
    """A dual producer output (QuantizedActivation with the unquantized rows)
    for a PRQ layer (global scale 1): from scaled_fp4_quant, the ReLU2 dual
    producer or the RMSNorm dual producer."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )

    one = torch.ones(1, dtype=torch.float32, device=device)
    x = (torch.randn(rows, k, device=device) * 0.125).bfloat16()
    if producer == "relu2":
        data, block_scale, x = torch.ops.vllm.act_nvfp4_quant_dual(
            x * 8, one, "relu2", None
        )
    elif producer == "rms_norm":
        import vllm.model_executor.layers.fusion.rms_nvfp4_quant  # noqa: F401

        weight = (torch.rand(k, device=device) * 2).bfloat16()
        residual = torch.randn(rows, k, device=device).bfloat16()
        data, block_scale, x = torch.ops.vllm.rms_norm_nvfp4_dual(
            x, residual, weight, 1e-5, one
        )
    elif producer == "gated_norm":
        import vllm.model_executor.layers.fusion.rms_nvfp4_quant  # noqa: F401

        weight = (torch.rand(k, device=device) * 2).bfloat16()
        gate = torch.randn(rows, k, device=device).bfloat16()
        data, block_scale, x = torch.ops.vllm.gated_rms_norm_nvfp4_dual(
            x, gate, weight, 1e-5, 128, one, False, True, True
        )
    else:
        data, block_scale = ops.scaled_fp4_quant(x, one)
    return QuantizedActivation(
        data, block_scale, x.dtype, x.shape, kNvfp4Dynamic, unquantized=x
    )


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize(
    "producer", ["scaled_fp4_quant", "relu2", "rms_norm", "gated_norm"]
)
def test_prq_dense_nvfp4_input_mixed_step_matches_both_paths(monkeypatch, producer):
    """One mixed call on a dual producer output: decode rows bitwise equal to
    the BF16 (A16) path, prefill rows bitwise equal to the NVFP4-input path."""
    from vllm.config import CUDAGraphMode

    torch.manual_seed(0)
    n, k, rows, decode, device = 256, 512, 200, 5, "cuda"
    seeds, scales = _planes((), n, k, device)
    runtime = prq.PrqLinearRuntime(
        seeds, scales, capacity=512, graph_sizes=(), decode_capacity=8
    )
    if not hasattr(runtime.api, "mm_nvfp4_input"):
        pytest.skip("B12X without mm_nvfp4_input")
    qa = _dual_input(producer, rows, k, device)
    x = qa.unquantized

    def split(d):
        meta = {
            "m": SimpleNamespace(num_decodes=d, num_decode_tokens=d, num_prefills=1)
        }
        _forward_context(monkeypatch, CUDAGraphMode.PIECEWISE, meta)

    split(decode)
    mixed = runtime.call_nvfp4_input(qa)
    split(0)
    prefill = runtime.call_nvfp4_input(qa)
    a16 = runtime._run(x[:decode].contiguous(), None, True)
    assert torch.equal(mixed[:decode], a16)
    assert torch.equal(mixed[decode:], prefill[decode:])
    # A decode-only step (as under torch.compile, where the producer always
    # writes both outputs) runs every row A16 on the unquantized rows.
    split(rows)
    assert torch.equal(runtime.call_nvfp4_input(qa), runtime(x))


def test_prq_dense_splitting_op_writes_into_a_traced_output(monkeypatch):
    """Under torch.compile the dense call is vllm::prq_linear_out, a splitting op
    that writes into an output allocated in traced code (stable address across
    piecewise capture and replay), and the runtime writes into it directly."""
    import vllm.forward_context as forward_context

    seen = []

    def run(x, bias=None, out=None):
        seen.append(out)
        return out.fill_(7.0)

    runtime = MagicMock(side_effect=run)
    runtime.outputs, runtime.static_input = 4, False
    method = object.__new__(prq.ModelOptPrqLinearMethod)
    method.runtime, method.prefix = runtime, "layer.0"
    layer = SimpleNamespace(quant_method=method)
    context = SimpleNamespace(no_compile_layers={"layer.0": layer})
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    out = method.apply(None, torch.zeros(2, 3, 8))
    assert out.shape == (2, 3, 4) and torch.equal(out, torch.full((2, 3, 4), 7.0))
    assert seen[0].data_ptr() == out.data_ptr()
    assert "vllm::prq_linear_out" in prq._PRQ_SPLITTING_OPS


def test_prq_dense_calls_follow_the_b12x_output_rule(monkeypatch):
    """A real PrqLinearRuntime on the B12X stub: every GEMM (A4 prefill, A16
    decode, mixed decode pieces, NVFP4 input with and without a caller output)
    passes out= to a plan with a provided output, as B12X requires."""
    from vllm.config import CUDAGraphMode
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )

    calls = []
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: _b12x_dense_stub(calls))
    seeds = torch.zeros(16, 32 // 4, dtype=torch.uint8)
    scales = torch.zeros(16, 1, dtype=torch.float8_e4m3fn)
    runtime = prq.PrqLinearRuntime(
        seeds, scales, capacity=64, graph_sizes=(), decode_capacity=2
    )
    x = torch.zeros(6, 32, dtype=torch.bfloat16)

    def step(decode):
        meta = {
            "m": SimpleNamespace(
                num_decodes=decode, num_decode_tokens=decode, num_prefills=1
            )
        }
        _forward_context(monkeypatch, CUDAGraphMode.NONE, meta)

    step(3)  # 3 decode rows (A16 pieces of 2 + 1), 3 prefill rows (A4)
    out = runtime(x)
    assert calls == [("mm", 2, "a16"), ("mm", 1, "a16"), ("mm", 3, "quantized")]
    assert out[:3].eq(1.0).all() and out[3:].eq(4.0).all()
    calls.clear()
    given = torch.empty(6, 16, dtype=torch.bfloat16)
    assert runtime(x, out=given) is given
    qa = QuantizedActivation(
        torch.zeros(6, 16, dtype=torch.uint8),
        torch.zeros(128, 4),
        torch.bfloat16,
        torch.Size((6, 32)),
        kNvfp4Dynamic,
        unquantized=x,
    )
    for out in (None, torch.empty(6, 16, dtype=torch.bfloat16)):
        calls.clear()
        result = runtime.call_nvfp4_input(qa, out=out)
        assert out is None or result is out
        assert calls == [
            ("mm_nvfp4_input", 6, "quantized"),
            ("mm", 2, "a16"),
            ("mm", 1, "a16"),
        ]
        assert result[:3].eq(1.0).all() and result[3:].eq(4.0).all()
    # The stub keeps B12X's rule: a functional plan rejects out=.
    api = _b12x_dense_stub([])
    plan = api.plan_regimes(api.BlockscaledQuery(activation_mode="a16"), ())
    with pytest.raises(ValueError, match="output form"):
        api.mm(x, runtime.packed, given, plan=plan)


def test_prq_moe_entry_writes_into_traced_outputs(monkeypatch):
    """PRQ MoE layers run through vllm::prq_moe_forward_out (a splitting op):
    the MoERunner entry allocates out and shared_out in traced code and the op
    writes the layer results into exactly those tensors."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    method = object.__new__(prq.ModelOptPrqMoEMethod)
    assert method.moe_forward_entry(False) is prq._prq_moe_entry
    assert method.moe_forward_entry(True) is prq._prq_moe_shared_entry
    assert "vllm::prq_moe_forward_out" in prq._PRQ_SPLITTING_OPS
    assert "vllm::moe_forward" not in prq._PRQ_SPLITTING_OPS

    seen = {}

    class Layer:
        def _forward_impl(self, hidden, logits, shared_in, ids):
            seen["args"] = (hidden, logits, shared_in, ids)
            routed = torch.full_like(hidden, 2.0)
            return (
                routed
                if shared_in is None
                else (torch.full_like(shared_in, 3.0), routed)
            )

    monkeypatch.setattr(prq, "get_layer_from_name", lambda name: Layer())
    calls = []
    real_op = prq._prq_moe_forward_out

    def op(hidden, logits, shared_in, ids, name, out, shared_out):
        calls.append(
            (out.data_ptr(), None if shared_out is None else shared_out.data_ptr())
        )
        real_op(hidden, logits, shared_in, ids, name, out, shared_out)

    monkeypatch.setattr(torch.ops.vllm, "prq_moe_forward_out", op, raising=False)
    hidden, logits = torch.zeros(3, 8), torch.zeros(3, 4)
    out = prq._prq_moe_entry(hidden, logits, None, None, "layer", 0)
    assert calls[-1] == (out.data_ptr(), None) and out.eq(2.0).all()
    shared_in = torch.zeros(3, 6)
    shared_out, routed = prq._prq_moe_shared_entry(
        hidden, logits, shared_in, None, "layer", 0
    )
    assert calls[-1] == (routed.data_ptr(), shared_out.data_ptr())
    assert (
        routed.eq(2.0).all() and shared_out.eq(3.0).all() and shared_out.shape == (3, 6)
    )
    # MoERunner takes the entry from the quant method.
    runner = object.__new__(moe_runner.MoERunner)
    monkeypatch.setattr(
        moe_runner.MoERunner, "_quant_method", property(lambda self: method)
    )
    runner._shared_experts = None
    assert runner._select_forward() is prq._prq_moe_entry
    # PRQ shared experts next to non-PRQ routed experts: the PRQ splitting op
    # keeps the shared PRQ linears out of piecewise graphs.
    monkeypatch.setattr(
        moe_runner.MoERunner, "_quant_method", property(lambda self: object())
    )
    shared = torch.nn.Module()
    shared.up_proj = torch.nn.Module()
    shared.up_proj.quant_method = object.__new__(prq.ModelOptPrqLinearMethod)
    object.__setattr__(runner, "_shared_experts", torch.nn.Sequential(shared))
    assert runner._select_forward() is prq._prq_moe_shared_entry


def test_prq_moe_rejects_lora(b12x_stub):
    b12x_stub.lora_config = object()
    method = prq.ModelOptPrqMoEMethod(_moe_config(), G128, EXPERTS)
    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    with pytest.raises(ValueError, match="LoRA"):
        method.create_weights(layer, 2, 256, 256, torch.bfloat16)


def test_prq_requires_a_b12x_build_with_the_prq_api(monkeypatch):
    """The pinned FlashInfer release has no PRQ API, and 0.7.8 takes seed
    words, not bytes: fail at config time. The uint8 API comes with
    weight_scale_2 (PRQ2Weights and pack_weight) and pack_weight's
    p1_codebook."""

    def old_pack_weight(weight, scale=None, *, recipe=None, p1_codebook=None):
        return None

    def new_pack_weight(
        weight, scale=None, *, recipe=None, p1_codebook=None, weight_scale_2=None
    ):
        return None

    def weights(w13_seeds, w13_scales, w2_seeds, w2_scales, w13_weight_scale_2=None):
        return None

    def check(moe, pack_weight, codec, recipes=("prq1", "prq2", "prq3")):
        dense = SimpleNamespace(pack_weight=pack_weight)
        monkeypatch.setattr(prq, "get_b12x_fused_moe", lambda: moe)
        monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: dense)
        monkeypatch.setattr(prq, "_prq_dense_recipes", lambda: recipes)
        prq._require_prq_b12x(codec)

    old_moe = SimpleNamespace(PRQ2Weights=lambda w13_seeds, w13_scales: None)
    prq_moe = SimpleNamespace(PRQ2Weights=weights)
    for moe, pack_weight, codec, recipes in (
        (None, new_pack_weight, prq.PRQ2, ("prq2",)),
        (SimpleNamespace(), new_pack_weight, prq.PRQ2, ("prq2",)),
        (old_moe, new_pack_weight, prq.PRQ2, ("prq2",)),  # 0.7.8: seed words
        (prq_moe, old_pack_weight, prq.PRQ2, ("prq2",)),
        (prq_moe, new_pack_weight, prq.PRQ3, ("prq2",)),  # a PRQ2-only build
    ):
        with pytest.raises(ValueError, match="newer than 0.7.8"):
            check(moe, pack_weight, codec, recipes)
    check(prq_moe, new_pack_weight, prq.PRQ1)


def test_prq_b12x_without_the_recipe_registry_packs_prq2(monkeypatch):
    """B12X builds from before PRQ_RECIPES pack dense PRQ2 only."""
    import sys

    monkeypatch.setitem(sys.modules, "b12x.gemm.blockscaled._tuning", None)
    assert prq._prq_dense_recipes() == ("prq2",)


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_prq_dense_loader_checks_the_full_checkpoint_width(
    b12x_stub, monkeypatch, tp_rank
):
    """A row-parallel layer checks the unsliced width before the TP loader
    narrows it: G32 scales (16 columns at K 512) must not load into a G128
    layer (4 columns); valid tensors load this rank's slice."""
    import vllm.model_executor.parameter as parameter_module

    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_rank", lambda: tp_rank
    )
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 2
    )
    method = prq.ModelOptPrqLinearMethod(G128, SHARED)
    layer = torch.nn.Module()
    method.create_weights(
        layer,
        256,
        [128],
        512,
        128,
        torch.bfloat16,
        # RowParallelLinear.weight_loader_v2 for vLLM parameters.
        weight_loader=lambda param, w: param.load_row_parallel_weight(w),
    )
    scale = layer.weight_scale
    with pytest.raises(ValueError, match="invalid PRQ tensor"):
        scale.weight_loader(scale, _random((128, 512 // 32), torch.float8_e4m3fn))
    with pytest.raises(ValueError, match="invalid PRQ tensor"):
        scale.weight_loader(scale, _random((128, 512 // 128), torch.bfloat16))
    seeds = layer.weight
    with pytest.raises(ValueError, match="prq_repack"):  # uint16 seeds
        seeds.weight_loader(seeds, _random((128, 512 // 8), torch.uint16))
    with pytest.raises(ValueError, match="invalid PRQ tensor"):  # PRQ1 width
        seeds.weight_loader(seeds, _random((128, 512 // 8), torch.uint8))
    for param, width in ((scale, 512 // 128), (seeds, 512 // 4)):
        source = _random((128, width), param.dtype)
        param.weight_loader(param, source)
        part = width // 2
        expected = source[:, tp_rank * part : (tp_rank + 1) * part]
        assert torch.equal(param.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("skip", ["one_expert", "whole_plane"])
def test_prq_moe_requires_every_expert_projection(b12x_stub, skip):
    """A checkpoint that misses one expert's seeds, or the seeds of every
    expert, fails at load; a load that wrote nothing (dummy weights) passes."""
    method = prq.ModelOptPrqMoEMethod(_moe_config(), G128, EXPERTS)
    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    method.create_weights(layer, 2, 256, 256, torch.bfloat16)
    method._check_coverage(layer)
    for name, projection, shape in (
        ("w13_weight", "w1", (256, 256 // 4)),
        ("w13_weight_scale", "w1", (256, 256 // 128)),
        ("w2_weight", "w2", (256, 256 // 4)),
        ("w2_weight_scale", "w2", (256, 256 // 128)),
    ):
        param = getattr(layer, name)
        for expert in (0, 1):
            if name == "w2_weight" and (skip == "whole_plane" or expert == 1):
                continue
            param.weight_loader(
                param, _random(shape, param.dtype), name, projection, expert
            )
    with pytest.raises(ValueError, match=r"w2_weight: .*\(1, 'w2'\)"):
        method._check_coverage(layer)


def test_prq_moe_prefill_runs_on_two_capacity_plans():
    """Prefill chunks plan 128 rows (fused A4 loop) or the largest prefill call
    (staged kernels), so new prompt lengths prepare nothing; decode calls that
    CUDA graphs replay keep exact counts."""
    runtime = object.__new__(prq.PrqMoERuntime)
    runtime.prefill_rows = 8192
    runtime.graph_sizes, runtime.decode_capacity = (1, 200, 256), 256
    ids = torch.zeros(1, 6, dtype=torch.int32)
    weights = torch.zeros(1, 6)

    def key(rows, decode=False):
        return runtime._key(torch.empty(rows, 0), ids, weights, decode)[0]

    assert [key(r) for r in (1, 7, 8, 128)] == [128] * 4
    assert [key(r) for r in (129, 3000, 8192)] == [8192] * 3
    assert key(9000) == 9000  # above the largest call: exact
    assert [key(r, True) for r in (1, 200)] == [1, 200]
    assert runtime._prefill_capacities() == (128, 8192)
    runtime.prefill_rows = 0  # a runtime outside a vLLM layer
    assert (key(5), key(300)) == (128, 300)


def test_prq_moe_prepares_the_short_prefill_plan_again_after_workspace_growth(
    monkeypatch,
):
    """The profile run of vLLM grows the shared workspace and closes executions
    on the old buffer; the short prefill plan is prepared again at once, so the
    first short prompt does not prepare it while serving."""
    runtime = object.__new__(prq.PrqMoERuntime)
    runtime.prefill_rows = 8192
    closed, warmed = [], []
    session = SimpleNamespace(close=lambda: closed.append(1))
    short, long = (128, 6, torch.float32, False, 0), (8192, 6, torch.float32, False, 0)
    runtime._graph_executions = {(1, 6, torch.float32, True, 0): (session, 0, 0)}
    runtime._prefill_executions = {short: (session, 0, 0), long: (session, 0, 0)}
    runtime._executions = {}
    runtime._decode_executions = {}
    runtime.session, runtime.execution, runtime.scratch = session, 0, 0
    runtime.execution_key = long
    monkeypatch.setattr(runtime, "_scratch_current", lambda scratch, lane: False)
    monkeypatch.setattr(
        runtime, "_warm_short_prefill", lambda *args: warmed.append(args)
    )
    # An execution of another workspace lane (a speculator's) views another
    # buffer: growing lane 0 leaves it open.
    other_lane = (1, 6, torch.float32, True, 1)
    other = SimpleNamespace(close=lambda: closed.append("lane 1"))
    runtime._graph_executions[other_lane] = (other, 0, 0)
    runtime._drop_stale(0)
    assert closed == [1, 1, 1] and runtime.execution_key is None
    assert warmed == [(6, torch.float32)]
    assert runtime._graph_executions == {other_lane: (other, 0, 0)}


def test_prq_shared_expert_recipe_does_not_quantize_routed_experts(b12x_stub):
    """Only the shared experts are PRQ: the routed experts have no entry of their
    own and must not take a sibling's recipe."""
    config = _mixed_precision_config({SHARED: _recipe()})
    experts = MagicMock(spec=RoutedExperts)
    experts.moe_config = _moe_config()
    method = config.get_quant_method(experts, EXPERTS)
    assert not isinstance(method, prq.ModelOptPrqMoEMethod)
    assert config._has_own_recipe(SHARED) and not config._has_own_recipe(EXPERTS)
    per_expert = _mixed_precision_config({f"{EXPERTS}.0.up_proj": _recipe()})
    assert per_expert._has_own_recipe(EXPERTS)


def test_prq_routed_experts_check_every_expert_entry(b12x_stub):
    """One routed plan serves every expert: an expert entry of another format
    fails at dispatch, even when the lookup finds a matching one. A
    reciprocal-scale expert entry fails when the config is built."""
    routed = MagicMock(spec=RoutedExperts)
    routed.moe_config = _moe_config()
    config = _mixed_precision_config(
        {EXPERTS: _recipe(), f"{EXPERTS}.0.down_proj": _recipe(algo="PRQ1")}
    )
    with pytest.raises(ValueError, match="Mixed quant_algo"):
        config.get_quant_method(routed, EXPERTS)
    nvfp4 = {"quant_algo": "NVFP4", "group_size": 16}
    config = _mixed_precision_config(
        {EXPERTS: _recipe(), f"{EXPERTS}.0.down_proj": nvfp4}
    )
    with pytest.raises(ValueError, match="Mixed quant_algo"):
        config.get_quant_method(routed, EXPERTS)
    # Without a parent entry the first expert entry is not PRQ: still rejected.
    config = _mixed_precision_config(
        {
            f"{EXPERTS}.0.up_proj": {"quant_algo": "FP8"},
            f"{EXPERTS}.0.down_proj": _recipe(),
        }
    )
    with pytest.raises(ValueError, match="Mixed quant_algo"):
        config.get_quant_method(routed, EXPERTS)
    # An explicit module entry without a format next to a PRQ expert entry.
    config = _mixed_precision_config({EXPERTS: {}, f"{EXPERTS}.0.down_proj": _recipe()})
    with pytest.raises(ValueError, match="Mixed quant_algo"):
        config.get_quant_method(routed, EXPERTS)
    # A first expert entry without a format next to a PRQ one: rejected too.
    config = _mixed_precision_config(
        {f"{EXPERTS}.0.up_proj": {}, f"{EXPERTS}.0.down_proj": _recipe()}
    )
    with pytest.raises(ValueError, match="Mixed quant_algo"):
        config.get_quant_method(routed, EXPERTS)
    with pytest.raises(ValueError, match="scale_kind"):
        _mixed_precision_config(
            {
                EXPERTS: _recipe(),
                f"{EXPERTS}.0.down_proj": _recipe() | {"scale_kind": "reciprocal"},
            }
        )


def test_prq1_fused_shards_omitting_the_codebook_match_dual32(b12x_stub):
    """A fused q/k/v layer whose q entry states the default PRQ1 codebook and
    whose k and v entries omit it loads with dual32."""
    attn = "model.layers.0.self_attn"
    prq1 = _recipe(algo="PRQ1")
    config = _mixed_precision_config(
        {
            f"{attn}.q_proj": prq1 | {"seed_decode_codebook": "dual32"},
            f"{attn}.k_proj": prq1,
            f"{attn}.v_proj": prq1,
        }
    )
    method = config.get_quant_method(MagicMock(spec=LinearBase), f"{attn}.qkv_proj")
    assert method.recipe.codebook == "dual32"
    # Other codebooks (lcg64, knuth64) are not supported here.
    with pytest.raises(ValueError, match="seed_decode_codebook must be dual32"):
        _mixed_precision_config(
            {f"{attn}.q_proj": prq1 | {"seed_decode_codebook": "knuth64"}}
        )


@pytest.mark.parametrize("checkpoint_format", [True, False])
@pytest.mark.parametrize(
    "method_class", [prq.ModelOptPrqLinearMethod, prq.ModelOptPrqMoEMethod]
)
def test_prq_weight_reload_is_refused_before_any_write(method_class, checkpoint_format):
    """PRQ packs its weights into B12X buffers: the reload entry refuses both
    formats before it writes any parameter, including earlier layers."""
    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Module()
            self.embed.weight = torch.nn.Parameter(
                torch.zeros(4, 4), requires_grad=False
            )
            self.proj = torch.nn.Module()
            self.proj.quant_method = object.__new__(method_class)

        def load_weights(self, weights):
            params = dict(self.named_parameters())
            for name, tensor in weights:
                params[name].data.copy_(tensor)
            return {name for name, _ in weights}

    model = Model()
    config = SimpleNamespace(
        model_config=SimpleNamespace(quantization="modelopt"),
        load_config=LoadConfig(),
        device_config=SimpleNamespace(device="cpu"),
        lora_config=None,
    )
    weights = [("embed.weight", torch.ones(4, 4))]
    with pytest.raises(RuntimeError, match="PRQ layers"):
        reload_weights(config, model, iter(weights), None, checkpoint_format)
    assert torch.equal(model.embed.weight, torch.zeros(4, 4))


def test_prq_rejects_sleep_mode_and_weight_transfer():
    """PRQ refuses weight reloads, so the features that need one fail at load."""
    sleeping = SimpleNamespace(
        parallel_config=SimpleNamespace(),
        model_config=SimpleNamespace(enable_sleep_mode=True),
    )
    with pytest.raises(ValueError, match="sleep mode"):
        prq._check_parallel(sleeping)
    transfer = SimpleNamespace(
        parallel_config=SimpleNamespace(), weight_transfer_config=object()
    )
    with pytest.raises(ValueError, match="weight transfer"):
        prq._check_parallel(transfer)


def test_prq_rejects_weight_offloading():
    """PRQ replaces the loaded parameters with packed buffers that the weight
    offloaders do not track."""
    from vllm.config.offload import (
        OffloadConfig,
        PrefetchOffloadConfig,
        UVAOffloadConfig,
    )

    def config(offload):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(), offload_config=offload
        )

    for offload in (
        OffloadConfig(uva=UVAOffloadConfig(cpu_offload_gb=4)),
        OffloadConfig(prefetch=PrefetchOffloadConfig(offload_group_size=4)),
    ):
        with pytest.raises(ValueError, match="weight offloading"):
            prq._check_parallel(config(offload))
    prq._check_parallel(config(OffloadConfig()))
    # An explicit backend without an offload budget offloads nothing.
    prq._check_parallel(config(OffloadConfig(offload_backend="uva")))


def test_prq_linear_op_finds_its_layer_without_a_forward_context(monkeypatch):
    """A compiled multimodal encoder calls vllm::prq_linear_out before the
    decoder step sets a forward context."""
    calls = []
    layer = torch.nn.Module()
    layer.quant_method = SimpleNamespace(
        runtime=lambda x, bias, out: calls.append((x, bias, out))
    )
    monkeypatch.setattr(prq, "_LINEAR_LAYERS", {})
    prq._register_linear_layer("visual.blocks.0.mlp.fc1", layer)
    x, out = torch.ones(2, 4), torch.empty(2, 8)
    torch.ops.vllm.prq_linear_out(x, None, out, "visual.blocks.0.mlp.fc1")
    assert len(calls) == 1 and calls[0][0] is not None
    # A second live model with the same layer name: refuse, do not pick one.
    other = torch.nn.Module()
    prq._register_linear_layer("visual.blocks.0.mlp.fc1", other)
    with pytest.raises(RuntimeError, match="several models"):
        torch.ops.vllm.prq_linear_out(x, None, out, "visual.blocks.0.mlp.fc1")
    # Once that model is gone, the remaining layer serves the call again.
    del other
    gc.collect()
    torch.ops.vllm.prq_linear_out(x, None, out, "visual.blocks.0.mlp.fc1")
    assert len(calls) == 2


def test_prq_dense_long_calls_run_a4_in_capacity_pieces():
    """A call above the A4 plan's capacity (a multimodal encoder call can exceed
    the decoder token budget) runs A4 in pieces of at most that capacity."""
    runtime = object.__new__(prq.PrqLinearRuntime)
    runtime.k, runtime.outputs, runtime.capacity = 4, 2, 8
    runtime.decode_capacity, runtime.decode_query = 4, 1
    runtime.graph_sizes, runtime.warmed = (), set()
    calls = []
    runtime._run = lambda x, bias, decode, out: calls.append((x.shape[0], decode))
    x = torch.zeros(20, 4, dtype=torch.bfloat16)
    runtime(x[:3])
    assert calls == [(3, True)]  # rows within the decode capacity: A16
    calls.clear()
    runtime(x)
    assert calls == [(8, False), (8, False), (4, False)]


def test_prq_moe_entries_follow_an_unpadded_routed_width(monkeypatch):
    """Next to routed experts that write an unpadded hidden size (TRT-LLM
    MXFP4), the routed output has that width, as in the moe_forward fakes."""
    routed_width = 6
    layer = SimpleNamespace(
        _forward_impl=lambda hs, logits, shared_in, ids: (
            hs + 1,
            hs.new_full((*hs.shape[:-1], routed_width), 2.0),
        )
    )
    monkeypatch.setattr(prq, "get_layer_from_name", lambda name: layer)
    # The op is registered for the platform's device only.
    from vllm.platforms import current_platform

    device = current_platform.device_type or "cpu"
    hidden = torch.zeros(4, 8, device=device)
    shared, routed = prq._prq_moe_shared_entry(
        hidden,
        torch.zeros(4, 2, device=device),
        None,
        None,
        "layers.0.mlp",
        routed_width,
    )
    assert shared.shape == (4, 8) and torch.equal(shared, hidden + 1)
    assert routed.shape == (4, routed_width) and bool((routed == 2).all())
    assert prq._routed_out(hidden, 0).shape == (4, 8)  # the usual full width


def test_prq_moe_warms_up_in_the_b12x_warmup_after_the_profile_run():
    """The routed executions are prepared by vLLM's b12x warm-up (after the
    profile run sized the shared workspace), not at load."""
    calls = []
    method = object.__new__(prq.ModelOptPrqMoEMethod)
    method.runtime = SimpleNamespace(warmup=calls.append)
    method.moe = SimpleNamespace(experts_per_token=6)
    unit = method.get_b12x_warmup_unit(None, (1, 8), torch.bfloat16)
    assert unit.key == (prq.ModelOptPrqMoEMethod, id(method.runtime))
    assert calls == []
    unit.compile()
    assert calls == [6]


def test_prq_workspace_refuses_the_shared_experts_stream(monkeypatch):
    """The vLLM workspace is keyed by ubatch, not by stream: a PRQ call on the
    shared-experts stream (shared experts outside MoERunner) is refused. On
    the main stream no environment variable is needed."""
    import vllm.v1.worker.workspace as workspace

    monkeypatch.delenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", raising=False)
    monkeypatch.setattr(workspace, "is_workspace_manager_initialized", lambda: True)
    manager = SimpleNamespace(
        get_simultaneous=lambda *specs: [torch.empty(s, dtype=d) for s, d in specs]
    )
    monkeypatch.setattr(workspace, "current_workspace_manager", lambda: manager)
    spec = (((16,), torch.uint8),)
    on_aux = [False]
    monkeypatch.setattr(prq, "_on_shared_experts_stream", lambda: on_aux[0])
    assert prq._workspace_views(spec, "cpu")[0].shape == (16,)
    on_aux[0] = True
    with pytest.raises(RuntimeError, match="auxiliary CUDA stream"):
        prq._workspace_views(spec, "cpu")


def test_prq_step_split_is_read_once_per_step(monkeypatch):
    from vllm.config import CUDAGraphMode

    reads = []

    class Meta:
        num_decodes, num_prefills = 2, 1

        @property
        def num_decode_tokens(self):
            reads.append(1)
            return 2

    _forward_context(monkeypatch, CUDAGraphMode.NONE, {"a": Meta(), "b": Meta()})
    for _ in range(5):
        assert prq._decode_rows(10, capacity=8, decode_query=1) == 2
    assert len(reads) == 2  # each metadata object once, for the whole step


def test_prq_moe_runner_installs_the_prq_entry(monkeypatch):
    """A MoERunner built normally takes its forward entry from the PRQ method."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    method = object.__new__(prq.ModelOptPrqMoEMethod)
    monkeypatch.setattr(
        moe_runner, "register_layer_for_moe_forward_op", lambda *a: None
    )
    monkeypatch.setattr(moe_runner, "get_current_vllm_config", lambda: None)
    runner = moe_runner.MoERunner(
        "layer",
        moe_config=MagicMock(),
        router=MagicMock(),
        routed_experts=SimpleNamespace(quant_method=method),
    )
    assert runner._forward_entry is prq._prq_moe_entry


def test_prq_moe_runner_keeps_shared_experts_on_the_main_stream(monkeypatch):
    """The shared experts of a MoE layer with PRQ routed or shared experts never
    overlap on the aux stream (they share vLLM's workspace with the PRQ
    kernels), without VLLM_DISABLE_SHARED_EXPERTS_STREAM. Other custom forward
    entries keep the overlap."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
        SharedExpertsOrder,
    )

    monkeypatch.delenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", raising=False)
    monkeypatch.setattr(
        moe_runner, "register_layer_for_moe_forward_op", lambda *a: None
    )
    monkeypatch.setattr(moe_runner, "get_current_vllm_config", lambda: None)
    moe_config = MagicMock()
    moe_config.moe_parallel_config.enable_eplb = False
    moe_config.moe_parallel_config.use_fi_nvl_two_sided_kernels = False

    def runner(method, shared_method=None):
        shared = torch.nn.Identity()
        shared.quant_method = shared_method
        return moe_runner.MoERunner(
            "layer",
            moe_config=moe_config,
            router=MagicMock(),
            routed_experts=SimpleNamespace(quant_method=method),
            shared_experts=shared,
        )

    prq_runner = runner(object.__new__(prq.ModelOptPrqMoEMethod))
    assert prq_runner._forward_entry is prq._prq_moe_shared_entry
    order = prq_runner._shared_experts._determine_shared_experts_order
    assert order(torch.zeros(1, 8)) == SharedExpertsOrder.NO_OVERLAP
    shared_prq = runner(MagicMock(spec=[]), object.__new__(prq.ModelOptPrqLinearMethod))
    assert shared_prq._forward_entry is prq._prq_moe_shared_entry
    assert shared_prq._shared_experts.on_main_stream
    assert not runner(MagicMock(spec=[]))._shared_experts.on_main_stream
    other_entry = SimpleNamespace(moe_forward_entry=prq.prq_moe_forward_entry)
    assert not runner(other_entry)._shared_experts.on_main_stream


def test_prq_speculative_steps_keep_decode_rows_a16(monkeypatch):
    """With speculative decoding only a pure prefill chunk runs A4; every other
    step runs all rows A16. The splits come from vLLM's own batch order (Model
    Runner V2) and split function, with the decode thresholds of Mamba2
    (max_decode_query_len) and of FlashInfer without a speculative decode
    kernel (1). Mamba2 proves a pure prefill chunk; FlashInfer alone does not."""
    from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backend import max_decode_query_len
    from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata
    from vllm.v1.attention.backends.utils import split_decodes_and_prefills
    from vllm.v1.worker.gpu.model_runner import sort_batch_req_ids

    spec = SimpleNamespace(num_speculative_tokens=3, max_num_new_slots_for_drafting=0)
    decode_query = max_decode_query_len(SimpleNamespace(speculative_config=spec))

    def split(cls, requests, threshold, mamba):
        """requests: {id: (query tokens, drafts, prefilling)}, in the runner's
        order; the split fields of a real `cls` metadata object."""
        lengths = {r: q for r, (q, _, _) in requests.items()}
        drafts = {r: [0] * d for r, (_, d, _) in requests.items()}
        order = sort_batch_req_ids(lengths, drafts, decode_query)
        common = create_common_attn_metadata(
            BatchSpec(
                seq_lens=[lengths[r] + 64 for r in order],
                query_lens=[lengths[r] for r in order],
            ),
            block_size=16,
            device=torch.device("cpu"),
        )
        if mamba:
            prefilling = torch.tensor([requests[r][2] for r in order])
            common = common.replace(is_prefilling=prefilling)
        counts = split_decodes_and_prefills(
            common,
            decode_threshold=threshold,
            require_uniform=not mamba,
            treat_short_extends_as_decodes=not mamba,
        )
        meta = cls.__new__(cls)  # the real type, carrying the split fields
        meta.num_decodes, meta.num_prefills, meta.num_decode_tokens = counts[:3]
        # A Mamba builder with acceptance counts uses the speculative threshold.
        meta.num_accepted_tokens = torch.ones(1) if threshold > 1 else None
        return meta

    def rows(requests, mamba_cls=Mamba2AttentionMetadata, single_request=False):
        metadata = {"attn": split(SimpleNamespace, requests, 1, mamba=False)}
        if mamba_cls is not None:
            threshold = decode_query if mamba_cls is Mamba2AttentionMetadata else 1
            metadata["mamba"] = split(mamba_cls, requests, threshold, mamba=True)
        _forward_context(monkeypatch, CUDAGraphMode.NONE, metadata)
        total = sum(q for q, _, _ in requests.values())
        decode = prq._decode_rows(
            total, capacity=64, decode_query=decode_query, single_request=single_request
        )
        assert decode in (0, total)
        return "A4" if decode == 0 else "A16"

    verify, short_verify = (4, 3, False), (3, 2, False)
    prompt = (40, 0, True)
    # A mixed step: the verification rows must not run A4.
    assert rows({"v": verify, "p": prompt}) == "A16"
    # A verification query shorter than another request's.
    assert rows({"v": verify, "s": short_verify, "p": prompt}) == "A16"
    assert rows({"v": verify, "s": short_verify}) == "A16"
    assert rows({"p": prompt, "q": (24, 0, True)}) == "A4"  # pure prefill chunk
    # A one-token prompt chunk ordered before a decode without drafts: Mamba2
    # stops at the prompt, FlashInfer counts both rows as decode.
    assert rows({"p": (1, 0, True), "d": (1, 0, False)}) == "A16"
    # Decode rows of metadata without a full split (TurboQuant) also count.
    mamba = split(Mamba2AttentionMetadata, {"p": prompt}, decode_query, mamba=True)
    turbo = SimpleNamespace(num_decode_tokens=1)
    _forward_context(monkeypatch, CUDAGraphMode.NONE, {"m": mamba, "t": turbo})
    assert prq._decode_rows(41, capacity=64, decode_query=decode_query) == 41
    # Mamba2 built without acceptance counts (a standalone drafter: threshold
    # 1) proves nothing: a verification query may look like a prompt chunk.
    no_counts = split(Mamba2AttentionMetadata, {"v": verify}, 1, mamba=True)
    _forward_context(monkeypatch, CUDAGraphMode.NONE, {"m": no_counts})
    assert prq._decode_rows(4, capacity=64, decode_query=decode_query) == 4
    # FlashInfer counts verification rows as prefill: never A4.
    assert rows({"p": prompt}, None) == "A16"
    assert rows({"v": verify, "p": prompt}, None) == "A16"
    # GDN counts the speculative rows apart, but its zero proves no pure
    # prefill: a builder without draft counts (spec_sequence_masks None, e.g.
    # a standalone drafter) counts a verification query as prefill.
    gdn = SimpleNamespace(
        num_decodes=0, num_decode_tokens=0, num_prefills=1, num_spec_decode_tokens=0
    )
    _forward_context(monkeypatch, CUDAGraphMode.NONE, {"gdn": gdn})
    assert prq._decode_rows(40, capacity=64, decode_query=decode_query) == 40
    gdn.num_spec_decode_tokens, gdn.spec_sequence_masks = 8, torch.ones(2)
    _forward_context(monkeypatch, CUDAGraphMode.NONE, {"gdn": gdn})
    assert prq._decode_rows(48, capacity=64, decode_query=decode_query) == 48
    # No split, only the longest query (FlashAttention): one request only.
    flash = SimpleNamespace(max_query_len=36)
    for single_request, expected in ((False, 36), (True, 0)):
        _forward_context(monkeypatch, CUDAGraphMode.NONE, {"attn": flash})
        assert (
            prq._decode_rows(
                36, capacity=64, decode_query=4, single_request=single_request
            )
            == expected
        )
    # FlashInfer / Mamba metadata without max_query_len: one prefill request's
    # unpadded token count tells a prompt chunk from a verification query.
    chunk = SimpleNamespace(
        num_decodes=0, num_decode_tokens=0, num_prefills=1, num_prefill_tokens=40
    )
    _forward_context(monkeypatch, CUDAGraphMode.NONE, {"m": chunk})
    assert prq._decode_rows(40, 64, decode_query=4, single_request=True) == 0
    chunk.num_prefill_tokens = 4
    _forward_context(monkeypatch, CUDAGraphMode.NONE, {"m": chunk})
    assert prq._decode_rows(4, 64, decode_query=4, single_request=True) == 4


def test_prq_decode_query_includes_drafting_slots():
    from vllm.v1.attention.backend import max_decode_query_len

    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3, max_num_new_slots_for_drafting=2
        )
    )
    assert prq._decode_query(config) == max_decode_query_len(config) == 6


def test_prq_rejects_context_parallelism():
    for field in ("decode_context_parallel_size", "prefill_context_parallel_size"):
        config = SimpleNamespace(parallel_config=SimpleNamespace(**{field: 2}))
        with pytest.raises(ValueError, match=field):
            prq._check_parallel(config)


def test_prq_rejects_batch_invariant_mode(monkeypatch):
    """A row runs A16 or A4 by the step's split: not batch invariant."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    config = SimpleNamespace(parallel_config=SimpleNamespace())
    with pytest.raises(ValueError, match="VLLM_BATCH_INVARIANT"):
        prq._check_parallel(config)


def test_gpu_decode_count_and_row_select():
    """Model Runner V2 counts the leading decode-like requests' tokens from the
    device query_start_loc; the select keeps A16 rows below the count."""
    from vllm.model_executor.layers.quantization.utils import phase_split

    def count(starts, decode_query=1):
        out = torch.full((1,), -1, dtype=torch.int32)
        loc = torch.tensor(starts, dtype=torch.int32)
        phase_split.count_decode_tokens(loc, decode_query, out=out)
        return int(out)

    assert count([0, 1, 2, 3, 4100, 4103]) == 3  # 3 decodes, 2 prefill chunks
    assert count([0, 1, 2, 3]) == 3  # decode only
    assert count([0, 4096, 4097]) == 0  # a prefill chunk first: no decode rows
    assert count([0, 4096]) == 0
    assert count([0, 3, 5, 6, 11], decode_query=3) == 6  # verification queries
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4), speculative_config=None
    )
    assert phase_split.decode_bound(config) == 4

    out = torch.full((6, 2), 2.0)
    phase_split.select_decode_rows(
        out, torch.ones(4, 2), torch.tensor([3], dtype=torch.int32)
    )
    assert out[:, 0].tolist() == [1, 1, 1, 2, 2, 2]
    phase_split.select_decode_rows(
        out, torch.zeros(4, 2), torch.tensor([0], dtype=torch.int32)
    )
    assert out[:, 0].tolist() == [1, 1, 1, 2, 2, 2]


def test_step_decode_count_is_written_only_for_steps_that_read_it():
    """Model Runner V2 writes the decode-row count into one persistent buffer
    only for non-FULL steps with prefill rows; a decode-only or FULL graph step
    writes nothing (its layers keep the host rule: all rows A16)."""
    from vllm.model_executor.layers.quantization.utils import phase_split

    buffer = torch.full((1,), -1, dtype=torch.int32)

    def count(has_prefill, starts, full_graph=False, decode_query=1):
        loc = torch.tensor(starts, dtype=torch.int32)
        out = phase_split.step_decode_count(
            buffer, has_prefill, full_graph, loc, decode_query
        )
        assert out is None or out is buffer  # the same buffer every time
        return None if out is None else int(buffer)

    assert count(True, [0, 4, 8, 108], decode_query=4) == 8  # mixed, K=3
    assert count(True, [0, 100]) == 0  # pure prefill
    assert count(True, [0, 1, 2, 3, 4100]) == 3  # mixed, no speculation
    assert int(buffer) == 3
    assert count(False, [0, 4, 8], decode_query=4) is None  # decode only
    assert count(True, [0, 1, 2, 3, 4100], full_graph=True) is None
    assert int(buffer) == 3  # not written


def test_device_split_uses_the_step_count():
    """Without a count (decode-only, FULL, capture and warm-up steps) PRQ and
    NVFP4 hybrid layers keep their host rule; with one they split on it."""
    import vllm.forward_context as forward_context
    from vllm.config import DeviceConfig, VllmConfig
    from vllm.model_executor.layers.quantization.utils import phase_split

    count = torch.tensor([3], dtype=torch.int32)
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with forward_context.set_forward_context(None, config):
        assert phase_split.device_split(20, 8) is None
    with forward_context.set_forward_context(None, config, num_decode_tokens=count):
        assert phase_split.device_split(20, 8) == (8, count)
        assert phase_split.device_split(6, 8) == (6, None)
        assert phase_split.device_split(20, None) is None  # built outside an engine


def test_prq_runtimes_split_rows_on_the_gpu_count(monkeypatch):
    """With the GPU decode count, a call of more rows than the decode bound runs
    A4 on all rows and A16 on the first `bound` rows (pieces of the decode
    capacity); rows below the count keep A16. Smaller calls run all rows A16.
    The host split is not read."""
    import vllm.forward_context as forward_context
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )

    count = torch.tensor([3], dtype=torch.int32)
    context = SimpleNamespace(num_decode_tokens=count, batch_descriptor=None)
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        prq, "_decode_rows", lambda *a, **k: pytest.fail("host split read")
    )
    calls = []

    # Dense: A16 rows get 1, A4 rows get 2.
    dense = object.__new__(prq.PrqLinearRuntime)
    dense.k, dense.outputs, dense.decode_capacity, dense.decode_query = 32, 4, 2, 1
    dense.capacity = 64
    dense.decode_bound, dense.graph_sizes, dense.warmed = 4, frozenset(), set()

    def run(x, bias, decode, out=None):
        calls.append((x.shape[0], "a16" if decode else "a4"))
        return out.fill_(1.0 if decode else 2.0)

    dense._run = run
    out = dense(torch.zeros(10, 32, dtype=torch.bfloat16))
    assert out[:, 0].tolist() == [1] * 3 + [2] * 7
    assert calls == [(10, "a4"), (2, "a16"), (2, "a16")]
    calls.clear()
    assert dense(torch.zeros(4, 32, dtype=torch.bfloat16))[:, 0].tolist() == [1] * 4
    assert calls == [(2, "a16"), (2, "a16")]

    # Dense on a producer-quantized input: A4 from the NVFP4 data on all rows.
    dense.api = SimpleNamespace(
        mm_nvfp4_input=lambda v, s, w, plan, out, **o: out.fill_(2.0)
    )
    dense.packed, dense.plans = "packed", {False: "a4", True: "a16"}
    dense.workspace_bytes = {False: 0, True: 0}
    data = QuantizedActivation(
        torch.zeros(1, 10, 16, dtype=torch.uint8),
        torch.zeros(1),
        torch.bfloat16,
        torch.Size((1, 10, 32)),
        kNvfp4Dynamic,
        unquantized=torch.ones(1, 10, 32),
    )
    count.fill_(1)
    out = dense.call_nvfp4_input(data)
    assert out[0, :, 0].tolist() == [1] + [2] * 9
    context.batch_descriptor = SimpleNamespace(num_tokens=10)
    assert dense.nvfp4_input_key() == kNvfp4Dynamic
    context.batch_descriptor = SimpleNamespace(num_tokens=4)
    assert dense.nvfp4_input_key() is None

    # Routed experts.
    moe = object.__new__(prq.PrqMoERuntime)
    moe.hidden, moe.decode_capacity, moe.decode_query = 32, 8, 1
    moe.single_request, moe.decode_bound = False, 4
    calls.clear()

    def moe_run(x, topk_weights, topk_ids, decode):
        calls.append((x.shape[0], "a16" if decode else "a4"))
        return torch.full_like(x, 1.0 if decode else 2.0)

    moe._run = moe_run
    ids = torch.zeros(10, 2, dtype=torch.int32)
    count.fill_(2)
    out = moe(torch.zeros(10, 32, dtype=torch.bfloat16), ids.float(), ids)
    assert out[:, 0].tolist() == [1] * 2 + [2] * 8
    assert calls == [(10, "a4"), (4, "a16")]
    count.fill_(0)
    out = moe(torch.zeros(10, 32, dtype=torch.bfloat16), ids.float(), ids)
    assert out[:, 0].tolist() == [2] * 10


@pytest.mark.parametrize(
    "speculative,budget,slots,extra",
    [
        (False, 4096, 1, False),
        (True, 4096, 1, True),
        (True, 4096, 0, False),  # DFlash/DSpark: the main pass held the budget
        # Below the decode bound too: one prompt can schedule more target rows
        # than the drafting-slot profile batch held.
        (True, 16, 1, True),
    ],
)
def test_profile_run_adds_a_full_budget_target_pass(
    monkeypatch, speculative, budget, slots, extra
):
    """Model Runner V2 profile_run adds one target-only forward of the whole
    token budget (where a split layer runs A4 on all rows + A16 + select) only
    with speculative drafting in extra slots, whatever the budget. The runner
    itself needs CUDA, so a stub carries the attributes profile_run reads; the
    path is the real one."""
    from vllm.model_executor.layers.quantization.utils import phase_split
    from vllm.v1.worker.gpu import model_runner as mr

    spec = SimpleNamespace(
        num_speculative_tokens=3, max_num_new_slots_for_drafting=slots
    )
    config = SimpleNamespace(
        aux_output_config=SimpleNamespace(enabled=False),
        speculative_config=spec if speculative else None,
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=budget),
    )
    monkeypatch.setattr(phase_split, "decode_query", lambda c: 4 if speculative else 1)
    import weakref

    runs, first = [], []
    runner = object.__new__(mr.GPUModelRunner)
    runner.vllm_config, runner.max_num_tokens = config, budget
    runner.device_split = True
    runner.supports_mm_inputs, runner.pooling_runner = False, None
    runner.__dict__["is_last_pp_rank"] = True

    def dummy_run(num_tokens, **kwargs):
        runs.append((num_tokens, kwargs.get("target_only", False)))
        if first:
            # The main pass's outputs are released before the extra pass.
            assert all(ref() is None for ref in first)
        outputs = torch.zeros(1), torch.zeros(1)
        first.extend(weakref.ref(t) for t in outputs)
        return outputs

    runner._dummy_run = dummy_run
    runner._dummy_sampler_run = lambda h: runs.append(("sampler",))
    runner.reset_encoder_cache = lambda: None
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    mr.GPUModelRunner.profile_run(runner)
    assert runs == [(budget, False), ("sampler",)] + ([(budget, True)] if extra else [])


def test_prq_repack_rewrites_only_seed_headers(tmp_path):
    """`prq_repack` turns uint16/int32 seeds into uint8 with the same bytes,
    leaves every other tensor and file alone and never writes in place."""
    from safetensors.torch import load_file, save_file

    from vllm.model_executor.layers.quantization.utils.prq_repack import repack

    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "sub").mkdir(parents=True)
    old = {
        "a.weight": _random((16, 8), torch.uint16),  # PRQ1/PRQ2 seeds
        "a.weight_scale": _random((16, 2), torch.float8_e4m3fn),
        "b.weight": torch.randint(-(2**31), 2**31 - 1, (16, 3), dtype=torch.int32),
        "b.weight_scale": _random((16, 1), torch.float8_e4m3fn),
        "c.weight": _random((16, 8), torch.uint16),  # no scales: not PRQ
        "d.weight": _random((16, 8), torch.bfloat16),
    }
    # b's seeds and scales sit in two shards, one of them in a subfolder.
    first = {k: v for k, v in old.items() if k != "b.weight_scale"}
    save_file(first, src / "model.safetensors", metadata={"format": "pt"})
    save_file({"b.weight_scale": old["b.weight_scale"]}, src / "sub" / "s.safetensors")
    (src / "config.json").write_text("{}")
    assert repack(src, dst) == 2
    new = load_file(dst / "model.safetensors") | load_file(
        dst / "sub" / "s.safetensors"
    )
    assert (dst / "config.json").read_text() == "{}"
    for key, tensor in old.items():
        if key in ("a.weight", "b.weight"):
            assert new[key].dtype == torch.uint8
            assert new[key].shape == (16, tensor.shape[1] * tensor.element_size())
            assert torch.equal(new[key].view(tensor.dtype), tensor)
        else:
            assert new[key].dtype == tensor.dtype
            assert torch.equal(new[key].view(torch.uint8), tensor.view(torch.uint8))
    with pytest.raises(FileExistsError):
        repack(src, dst)
    # A shard without seeds is copied as it is (copy2 keeps the mtime).
    shard = "sub/s.safetensors"
    assert (dst / shard).read_bytes() == (src / shard).read_bytes()
    assert (dst / shard).stat().st_mtime_ns == (src / shard).stat().st_mtime_ns


def test_prq_repack_rejects_bad_headers(tmp_path):
    """A file shorter than the 8-byte header size and a seed tensor with an
    empty shape fail with a clear error."""
    from safetensors.torch import save_file

    from vllm.model_executor.layers.quantization.utils.prq_repack import repack

    (tmp_path / "short").mkdir()
    (tmp_path / "short" / "model.safetensors").write_bytes(b"1234")
    with pytest.raises(ValueError, match="truncated"):
        repack(tmp_path / "short", tmp_path / "short-out")
    (tmp_path / "scalar").mkdir()
    tensors = {
        "a.weight": torch.tensor(7, dtype=torch.uint16),
        "a.weight_scale": _random((1,), torch.float8_e4m3fn),
    }
    save_file(tensors, tmp_path / "scalar" / "model.safetensors")
    with pytest.raises(ValueError, match="empty shape"):
        repack(tmp_path / "scalar", tmp_path / "scalar-out")
