# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Selection and fallback of the MiniMax-M3 gfx1250 decode launches
(`--monokernel` on gfx1250) that need no GPU: what keeps the stock path."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.models.minimax_m3.amd.gfx1250_mono import (
    front,
    launches,
    lm_head_stream,
    moe_tail,
    qkv,
)


def _vllm_config(tp=4, pp=1, dp=1, ep=False):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            enable_expert_parallel=ep,
        )
    )


@pytest.fixture
def gfx1250(monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms import rocm

    monkeypatch.setattr(rocm, "on_gfx1250", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: True)


def _layer(moe=True, sparse=True, fuse_input_norm_mxfp8=True):
    attn = SimpleNamespace(indexer=object()) if sparse else SimpleNamespace()
    return SimpleNamespace(
        is_moe_layer=moe,
        _m3_glue=None,
        self_attn=attn,
        fuse_input_norm_mxfp8=fuse_input_norm_mxfp8,
    )


class _Model(SimpleNamespace):
    """`Gfx1250Launches` keeps a weak reference, which SimpleNamespace refuses."""


def _launches(monkeypatch, layers, available=True):
    monkeypatch.setattr(
        launches,
        "import_refusal",
        lambda modules: None if available else f"cannot import {modules[0]}",
    )
    model = _Model(layers=layers, start_layer=0, end_layer=len(layers))
    return model, launches.Gfx1250Launches(model)


def test_config_refusal_off_gfx1250(monkeypatch):
    from vllm.platforms import rocm

    monkeypatch.setattr(rocm, "on_gfx1250", lambda: False)
    assert launches.config_refusal(_vllm_config()) == "not gfx1250"


@pytest.mark.parametrize(
    "cfg, why",
    [
        (dict(tp=8), "tensor parallel size 8"),
        (dict(pp=2), "pipeline parallelism"),
        (dict(dp=2), "data or expert parallelism"),
        (dict(ep=True), "data or expert parallelism"),
    ],
)
def test_config_refusal_names_the_unmet_condition(gfx1250, cfg, why):
    assert why in launches.config_refusal(_vllm_config(**cfg))


def test_config_refusal_accepts_tp4(gfx1250):
    assert launches.config_refusal(_vllm_config()) is None


def test_import_refusal_names_the_missing_module():
    assert launches.import_refusal(("torch",)) is None
    why = launches.import_refusal(("torch", "aiter_module_that_does_not_exist"))
    assert "aiter_module_that_does_not_exist" in why


def test_launches_attach_to_the_backbone_layers_only(monkeypatch):
    layers = [_layer(), _layer(sparse=False)]
    _, ls = _launches(monkeypatch, layers)
    assert all(layer._gfx1250_launches is ls for layer in layers)
    assert layers[0].self_attn._gfx1250_launches is ls
    assert not hasattr(layers[1].self_attn, "_gfx1250_launches")


def test_missing_aiter_symbols_keep_every_launch_stock(monkeypatch):
    layer = _layer()
    _, ls = _launches(monkeypatch, [layer], available=False)
    residual = torch.zeros(launches.ROWS, front.HIDDEN, dtype=torch.bfloat16)
    assert not ls.front_takes(layer, residual)
    assert ls.qkv_chain(layer.self_attn, None, None) is None
    assert ls.tail_why is not None and not ls.front_layers


@pytest.mark.parametrize("rows", [1, 4, 16])
def test_front_serves_eight_rows_only(monkeypatch, rows):
    layer = _layer()
    _, ls = _launches(monkeypatch, [layer])
    residual = torch.zeros(rows, front.HIDDEN, dtype=torch.bfloat16)
    assert not ls.front_takes(layer, residual)
    assert not ls.front_layers  # decided on shapes, before any layer setup


@pytest.mark.parametrize(
    "layer, why",
    [
        (_layer(moe=False), "not a MoE layer"),
        (_layer(sparse=False), "not a sparse-attention layer"),
    ],
)
def test_front_refusal_names_the_layer_structure(layer, why):
    assert front.refusal(layer) == why


def test_front_refusal_with_the_glue():
    layer = _layer()
    layer._m3_glue = object()
    assert front.refusal(layer) == "the decode glue runs this layer"


def test_refused_layer_is_decided_once(monkeypatch):
    layer = _layer(moe=False)
    _, ls = _launches(monkeypatch, [layer])
    residual = torch.zeros(launches.ROWS, front.HIDDEN, dtype=torch.bfloat16)
    assert not ls.front_takes(layer, residual)
    assert ls.front_layers == {id(layer): None}
    assert not ls.front_takes(layer, residual)


@pytest.mark.parametrize("bound", [True, False])
def test_front_skips_the_run_without_caches(monkeypatch, bound):
    import vllm.forward_context as fc

    layer = _layer()
    layer.self_attn.layer_name = "layers.3.self_attn.attn"
    _, ls = _launches(monkeypatch, [layer])
    ls.front_layers[id(layer)] = object()  # already built
    slots = {layer.self_attn.layer_name: None} if bound else {}
    monkeypatch.setattr(
        fc, "get_forward_context", lambda: SimpleNamespace(slot_mapping=slots)
    )
    residual = torch.zeros(launches.ROWS, front.HIDDEN, dtype=torch.bfloat16)
    assert ls.front_takes(layer, residual) is bound


@pytest.mark.parametrize(
    "layers, idx, why",
    [
        ([_layer(), _layer()], 1, "last layer"),
        ([_layer(), _layer(moe=False)], 0, "next layer is dense"),
        (
            [_layer(), _layer(fuse_input_norm_mxfp8=False)],
            0,
            "does not take MXFP8 input",
        ),
    ],
)
def test_tail_keeps_the_stock_path_at_boundaries(monkeypatch, layers, idx, why):
    for i, layer in enumerate(layers):
        layer.layer_id = i
    _, ls = _launches(monkeypatch, layers)
    moe_tail.prepare(ls, layers[idx])
    assert ls.tail_plans[id(layers[idx])] is None
    assert any(why in key for key in ls._logged)


def test_qkv_chain_takes_mxfp8_input_only(monkeypatch):
    layer = _layer()
    _, ls = _launches(monkeypatch, [layer])
    x = torch.zeros(launches.ROWS, qkv.HIDDEN, dtype=torch.bfloat16)
    assert not qkv.takes(ls, layer.self_attn, x)
    assert not ls.qkv_layers


def test_qkv_chain_needs_the_aiter_nvfp4_path():
    attn = SimpleNamespace(nvfp4_kv_aiter=False)
    assert "AITER NVFP4" in qkv.refusal(attn)


def test_lm_head_install_replaces_only_the_unquantized_method():
    head = SimpleNamespace(quant_method=UnquantizedEmbeddingMethod())
    lm_head_stream.install(head)
    assert isinstance(head.quant_method, lm_head_stream.StreamedLMHeadMethod)
    other = object()
    head = SimpleNamespace(quant_method=other)
    lm_head_stream.install(head)
    assert head.quant_method is other
