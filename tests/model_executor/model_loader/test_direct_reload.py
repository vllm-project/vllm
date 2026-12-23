# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct weight reload (`VLLM_RELOAD_MODE=direct`) on a toy model whose
post-load processing has the hazards found on real models:

(a) a parent derives a separate tensor from a child's weight (MLA W_UK/W_UV
    from a quantized kv_b_proj);
(b) post-load processing changes a weight's layout;
(c) the model's loader writes a weight without its `weight_loader` (MiMo);
(d) post-load processing consumes a checkpoint tensor, which stays
    registered as a retired parameter (NVFP4 `weight_scale_2`);
(e) post-load processing that must never run on converted bytes (packing);
(f) post-load processing grows a weight (padding): a reload writes it into
    the existing storage to keep its address;
(g) online quantization: the kernel dtype cannot hold the checkpoint tensor,
    which its loader quantizes as it arrives.

Invariant: a reload equals a cold start on the new weights, at the startup
addresses.
"""

import gc
import hashlib
import weakref
from types import SimpleNamespace

import pytest
import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    MergedColumnParallelLinear,
)
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PerTensorOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.online.loading import quantize_on_load
from vllm.model_executor.model_loader.reload import direct, finish_reload, start_reload
from vllm.model_executor.model_loader.reload.direct import (
    begin_direct_reload,
    direct_reload_enabled,
    finish_direct_reload,
    record_checkpoint_layout,
    reloads_directly,
    track_loaded_params,
)
from vllm.model_executor.model_loader.reload.padding import (
    PaddingSpec,
    get_padding_specs,
    set_padding_specs,
)
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import replace_parameter, retire_parameter

_MODEL_CONFIG = SimpleNamespace(
    word_embeddings_untied_by_checkpoint=False, quantization=None, dtype=torch.bfloat16
)
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_output_padding_reload_keeps_unpadded_parameters_and_addresses(dist_init):
    with _DEVICE:
        model = torch.nn.ModuleDict(
            {
                "padded": MergedColumnParallelLinear(4, [4, 4], padding_size=3),
                "plain": MergedColumnParallelLinear(4, [4, 4]),
            }
        )
    record_checkpoint_layout(model)
    addresses = {name: param.data_ptr() for name, param in model.named_parameters()}
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1.0)

    begin_direct_reload(model)

    for param in model["plain"].parameters():
        assert (param == 1).all()
    for param in model["padded"].parameters():
        # Region-level PaddingSpec never zeroes valid checkpoint rows at begin.
        assert (param[:8] == 1).all()
    weight = torch.full((8, 4), 2.0, device=_DEVICE)
    bias = torch.full((8,), 3.0, device=_DEVICE)
    with torch.no_grad():
        # Write valid rows directly (bypassing weight_loader, as LoadPlan does).
        model["padded"].weight[:8].copy_(weight)
        model["padded"].bias[:8].copy_(bias)
    finish_direct_reload(model, _MODEL_CONFIG, _DEVICE)
    torch.testing.assert_close(model["padded"].weight[:8], weight, rtol=0, atol=0)
    torch.testing.assert_close(model["padded"].bias[:8], bias, rtol=0, atol=0)
    assert not model["padded"].weight[8:].any()
    assert not model["padded"].bias[8:].any()
    assert addresses == {
        name: param.data_ptr() for name, param in model.named_parameters()
    }


@pytest.mark.parametrize("bias", [True, False])
def test_output_padding_flagged_for_reload_fill(dist_init, bias):
    padded = MergedColumnParallelLinear(4, [4, 4], bias=bias, padding_size=3)
    plain = MergedColumnParallelLinear(4, [4, 4], bias=bias)
    declared = {
        n: get_padding_specs(p)
        for n, p in padded.named_parameters()
        if get_padding_specs(p)
    }
    expected_spec = (PaddingSpec(slices=(slice(-3, None),), fill_value=0),)
    expected_names = {"weight", "bias"} if bias else {"weight"}
    assert declared == {name: expected_spec for name in expected_names}
    assert not any(hasattr(p, "fill_on_reload") for p in padded.parameters())
    assert not any(get_padding_specs(p) for p in plain.parameters())


class _Method(LinearMethodBase):
    """Post-load processing given as a function of the layer; counts runs."""

    def __init__(self, fn):
        self.fn = fn
        self.runs = 0

    def create_weights(self, layer, *weight_args, **extra_weight_attrs):
        pass

    def apply(self, layer, *args, **kwargs):
        raise NotImplementedError

    def process_weights_after_loading(self, layer):
        self.runs += 1
        self.fn(layer)


def _derive_w_uk(layer):  # (a): a separate tensor derived from the child
    w_uk = (layer.kv_b.weight.float() * layer.k_scale).t().contiguous()
    if hasattr(layer, "W_UK"):  # refilled in place: graphs keep its address
        layer.W_UK.copy_(w_uk)
    else:
        layer.W_UK = w_uk


def _transpose(layer):  # (b): kernel layout differs from the checkpoint's
    replace_parameter(layer, "weight", layer.weight.t().contiguous())


def _requantize(layer):  # (c): fused-FP8-like rescale
    scale = layer.weight.float().abs().amax()
    replace_parameter(layer, "weight", (layer.weight / scale).to(layer.weight.dtype))
    replace_parameter(layer, "weight_scale", scale.reshape(1))


def _consume_scale_2(layer):  # (d): NVFP4 weight_scale_2 folded in, retired
    ws2 = layer.weight_scale_2
    replace_parameter(layer, "global_scale", (1.0 / ws2).reshape(1))
    replace_parameter(layer, "weight", (layer.weight * ws2).to(layer.weight.dtype))
    retire_parameter(layer, "weight_scale_2")


def _pack(layer):  # (e): not idempotent, must never run on converted bytes
    replace_parameter(layer, "weight", (layer.weight * 2).t().contiguous())


def _pad(layer):  # (f): kernel layout larger than the checkpoint's
    replace_parameter(layer, "weight", torch.nn.functional.pad(layer.weight, (0, 4)))


def _quantize_int8(weight):  # (g): bf16 checkpoint tensor, int8 kernel tensor
    scale = weight.float().abs().amax() / 127
    return (weight / scale).round().to(torch.int8), scale


_SHAPES = {
    "attn.kv_b.weight": ((8, 4), torch.bfloat16),
    "proj.weight": ((4, 6), torch.bfloat16),
    "mimo.weight": ((4, 4), torch.bfloat16),
    "nvfp4.weight": ((4, 4), torch.bfloat16),
    "nvfp4.weight_scale_2": ((), torch.float32),
    "engram.weight": ((3, 5), torch.bfloat16),
    "pad.weight": ((4, 4), torch.bfloat16),
    "online.weight": ((4, 6), torch.bfloat16),
}
_PWAL = {
    "attn.kv_b": None,
    "proj": _transpose,
    "mimo": _requantize,
    "nvfp4": _consume_scale_2,
    "engram": _pack,
    "pad": _pad,
    "online": _transpose,
}


class _Layer(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.quant_method = _Method(fn) if fn is not None else None


class _ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _Layer(_derive_w_uk)
        self.attn.register_buffer("k_scale", torch.tensor(0.5))  # not in checkpoint
        for name, (shape, dtype) in _SHAPES.items():
            *path, local = name.split(".")
            parent = self
            for i, part in enumerate(path):
                if not hasattr(parent, part):
                    parent.add_module(part, _Layer(_PWAL[".".join(path[: i + 1])]))
                parent = getattr(parent, part)
            if name.startswith("online."):  # as an int8 checkpoint
                parent.params_dtype, dtype = dtype, torch.int8
                scale = torch.nn.Parameter(torch.empty(()), False)
                parent.register_parameter("weight_scale", scale)
            param = torch.nn.Parameter(torch.empty(shape, dtype=dtype), False)
            parent.register_parameter(local, param)
        quantize_on_load(self.online, "weight", _quantize_int8, "weight_scale")

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        for name, weight in weights:
            param = params[name]
            if name.startswith("mimo."):
                param.data.copy_(weight)  # (c): bypasses param.weight_loader
            else:
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded


def _checkpoint(scale: float = 1.0) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    return {
        name: ((torch.rand(shape, generator=gen) + 0.5) * scale).to(dtype)
        for name, (shape, dtype) in _SHAPES.items()
    }


def _cold_start(weights: dict[str, torch.Tensor]) -> _ToyModel:
    """As `BaseModelLoader.load_model` does."""
    with _DEVICE:
        model = _ToyModel()
    track_loaded_params(model)
    model.load_weights(weights.items())
    process_weights_after_loading(model, _MODEL_CONFIG, _DEVICE)
    return model


def _reload(
    model: _ToyModel, weights: dict[str, torch.Tensor], allow_partial=False
) -> None:
    begin_direct_reload(model)
    model.load_weights(weights.items())
    finish_direct_reload(model, _MODEL_CONFIG, _DEVICE, allow_partial)


def _state(model: torch.nn.Module) -> dict[str, tuple]:
    """Every parameter, buffer and tensor attribute: layout, bytes, address."""
    tensors: dict[str, torch.Tensor] = {}
    for module_name, module in model.named_modules():
        prefix = f"{module_name}." if module_name else ""
        for attr, value in vars(module).items():
            if isinstance(value, torch.Tensor):
                tensors[prefix + attr] = value
    tensors.update(model.named_parameters())
    tensors.update(model.named_buffers())
    return {
        name: (
            (tuple(t.shape), t.stride(), t.dtype),
            t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().clone(),
            t.data_ptr(),
        )
        for name, t in tensors.items()
    }


def _assert_same(actual: dict, expected: dict, names=None, addresses=False) -> None:
    """Layout and bytes (and addresses) equal, for `names` or every tensor."""
    if names is None:
        assert sorted(actual) == sorted(expected)
        names = sorted(expected)
    for name in names:
        (layout, data, ptr), (exp_layout, exp_data, exp_ptr) = (
            actual[name],
            expected[name],
        )
        assert layout == exp_layout, name
        assert torch.equal(data, exp_data), f"{name} differs"
        assert not addresses or ptr == exp_ptr, f"{name} moved"


def _ptrs(state: dict, names=None) -> dict[str, int]:
    return {n: state[n][2] for n in (state if names is None else names)}


def _runs(model: _ToyModel) -> dict[str, int]:
    return {
        name: m.quant_method.runs
        for name, m in model.named_modules()
        if getattr(m, "quant_method", None) is not None
    }


@pytest.fixture(autouse=True)
def _direct_mode(monkeypatch):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")


class TestReloadEqualsColdStart:
    def test_same_checkpoint_is_bit_identical(self):
        model = _cold_start(_checkpoint())
        before = _state(model)
        _reload(model, _checkpoint())
        _assert_same(_state(model), before, addresses=True)
        assert set(_runs(model).values()) == {2}

    def test_new_checkpoint_matches_fresh_cold_start(self):
        model = _cold_start(_checkpoint())
        before = _state(model)
        _reload(model, _checkpoint(1.01))
        after = _state(model)
        _assert_same(after, _state(_cold_start(_checkpoint(1.01))))
        assert _ptrs(after) == _ptrs(before)
        assert model.nvfp4.weight_scale_2.retired  # as at cold start

    @pytest.mark.parametrize(
        "names",
        [
            ["attn.W_UK"],
            ["proj.weight"],
            ["mimo.weight", "mimo.weight_scale"],
            ["nvfp4.weight", "nvfp4.global_scale"],
            ["engram.weight"],
            ["pad.weight"],
            ["online.weight", "online.weight_scale"],
        ],
        ids=[
            "a-parent-derived",
            "b-layout-change",
            "c-loader-bypass",
            "d-consumed-scale",
            "e-not-idempotent",
            "f-grows",
            "g-online-quant",
        ],
    )
    def test_new_checkpoint_hazard(self, names):
        model = _cold_start(_checkpoint())
        before = _state(model)
        _reload(model, _checkpoint(1.01))
        after = _state(model)
        assert any(not torch.equal(after[n][1], before[n][1]) for n in names)
        _assert_same(after, _state(_cold_start(_checkpoint(1.01))), names=names)
        assert _ptrs(after, names) == _ptrs(before, names)


class TestUnsent:
    def test_draft_update_only_requires_its_own_parameters(self):
        target = _cold_start(_checkpoint())
        draft = _cold_start(_checkpoint())
        # Sharing happens after both cold starts. This weight keeps its layout.
        draft.attn.kv_b = target.attn.kv_b
        before = _state(target)
        updated = _checkpoint(1.01)
        del updated["attn.kv_b.weight"]
        _reload(draft, updated)
        _assert_same(_state(target), before, addresses=True)
        _assert_same(
            _state(draft), _state(_cold_start(_checkpoint(1.01))), names=["proj.weight"]
        )
        del updated["proj.weight"]
        with pytest.raises(RuntimeError, match=r"did not load 1 .*proj\.weight"):
            _reload(draft, updated)

    def test_missing_parameter_raises_before_post_processing(self):
        model = _cold_start(_checkpoint())
        before = _state(model)
        begin_direct_reload(model)
        for name, weight in _checkpoint(1.01).items():  # one bucket per tensor
            if name != "engram.weight":
                model.load_weights([(name, weight)])
        with pytest.raises(RuntimeError, match=r"did not load 1 .*engram\.weight"):
            finish_direct_reload(model, _MODEL_CONFIG, _DEVICE)
        assert set(_runs(model).values()) == {1}  # post-load processing not rerun
        _reload(model, _checkpoint())  # a new full update repairs it
        _assert_same(_state(model), before)

    def test_partial_update_keeps_weights_it_leaves_out(self):
        model = _cold_start(_checkpoint())
        updated = _checkpoint(1.01)
        del updated["attn.kv_b.weight"]  # no post-load processing: left as is
        _reload(model, updated, allow_partial=True)
        expected = _checkpoint(1.01)
        expected["attn.kv_b.weight"] = _checkpoint()["attn.kv_b.weight"]
        _assert_same(_state(model), _state(_cold_start(expected)))
        model.attn.kv_b.weight.fill_on_reload = True  # zero-filled at begin
        with pytest.raises(RuntimeError, match=r"did not load 1 .*kv_b\.weight"):
            _reload(model, updated, allow_partial=True)

    def test_partial_update_skips_layers_it_leaves_out_whole(self):
        model = _cold_start(_checkpoint())
        updated = _checkpoint(1.01)
        for name in ("engram.weight", "proj.weight"):  # processed in place
            del updated[name]
        _reload(model, updated, allow_partial=True)
        expected = _checkpoint(1.01)
        for name in ("engram.weight", "proj.weight"):
            expected[name] = _checkpoint()[name]
        _assert_same(_state(model), _state(_cold_start(expected)))
        assert _runs(model)["engram"] == _runs(model)["proj"] == 1
        del updated["nvfp4.weight"]  # its weight_scale_2 is still sent
        with pytest.raises(NotImplementedError, match="nvfp4 got only some"):
            _reload(model, updated, allow_partial=True)

    def test_first_update_after_dummy_start_sets_what_is_required(self):
        with _DEVICE:
            model = _ToyModel()
        track_loaded_params(model)  # a dummy cold start loads nothing
        process_weights_after_loading(model, _MODEL_CONFIG, _DEVICE)
        _reload(model, _checkpoint())  # the first update sets the record
        _assert_same(_state(model), _state(_cold_start(_checkpoint())))
        begin_direct_reload(model)
        model.load_weights(list(_checkpoint().items())[1:])
        with pytest.raises(RuntimeError, match="attn.kv_b.weight"):
            finish_direct_reload(model, _MODEL_CONFIG, _DEVICE)

    def test_tensor_without_post_processing_keeps_its_bytes(self):
        # a frozen table the trainer does not send (Engram, an n-gram
        # embedding), kept by level 2 sleep: its module has no post-load
        # processing, so a reload keeps its cold-start bytes
        model = _cold_start(_checkpoint())
        old = _checkpoint()
        new = _checkpoint(1.01)
        sent = {n: t for n, t in new.items() if n != "attn.kv_b.weight"}
        before = _state(model)
        config = SimpleNamespace(
            **vars(_MODEL_CONFIG), sleep_preserve_parameter_names=["attn.kv_b.*"]
        )
        begin_direct_reload(model)
        model.load_weights(sent.items())
        finish_direct_reload(model, config, _DEVICE)
        after = _state(model)
        _assert_same(after, before, names=["attn.kv_b.weight"], addresses=True)
        expected = dict(new, **{"attn.kv_b.weight": old["attn.kv_b.weight"]})
        _assert_same(after, _state(_cold_start(expected)))


class TestRefusals:
    def test_refused_begin_leaves_the_model_untouched(self):
        # proj is viewed back first, in module order; mimo's storage is short
        model = _cold_start(_checkpoint())
        owner, (_, _, dtype, offset), attrs, storage = model.mimo.weight._ckpt
        layout = ((64, 64), (64, 1), dtype, offset)
        model.mimo.weight._ckpt = (owner, layout, attrs, storage)
        before = _state(model)
        with pytest.raises(RuntimeError, match="checkpoint layout needs"):
            begin_direct_reload(model)
        _assert_same(_state(model), before, addresses=True)

    @pytest.mark.parametrize("wrapped", [False, True])
    def test_online_quantization_refused(self, monkeypatch, wrapped):
        # finish clears the guard that keeps online quantization from
        # quantizing its converted bytes again
        from vllm.model_executor.layers.quantization.input_hadamard import (
            InputHadamardLinearMethod,
        )

        online = object.__new__(Fp8PerTensorOnlineLinearMethod)
        if wrapped:
            wrapper = object.__new__(InputHadamardLinearMethod)
            wrapper.quant_method = online
            online = wrapper
        init = _ToyModel.__init__

        def with_online_layer(self):
            init(self)
            self.proj.quant_method = online

        monkeypatch.setattr(_ToyModel, "__init__", with_online_layer)
        with pytest.raises(RuntimeError, match="online quantization"):
            _cold_start(_checkpoint())

    def test_online_shared_experts_refused(self, monkeypatch):
        # post-load processing deletes the staging parameters a reload loads
        init = _ToyModel.__init__

        def with_online_shared_experts(self):
            init(self)
            self.proj.shared_expert_online_loader = object()

        monkeypatch.setattr(_ToyModel, "__init__", with_online_shared_experts)
        with pytest.raises(RuntimeError, match="online quantization"):
            _cold_start(_checkpoint())

    @pytest.mark.parametrize("method_cls", ["HummingLinearMethod", "HummingMoEMethod"])
    def test_humming_refused(self, monkeypatch, method_cls):
        # its post-load processing runs only once per quant method
        from vllm.model_executor.layers.quantization import humming as humming_mod

        humming = object.__new__(getattr(humming_mod, method_cls))
        init = _ToyModel.__init__

        def with_humming_layer(self):
            init(self)
            self.proj.quant_method = humming

        monkeypatch.setattr(_ToyModel, "__init__", with_humming_layer)
        with pytest.raises(RuntimeError, match="humming"):
            _cold_start(_checkpoint())

    def test_replaced_param_refused(self):
        # a new Parameter under a checkpoint name has no checkpoint layout:
        # the loader would write checkpoint bytes into its runtime layout
        model = _cold_start(_checkpoint())
        model.proj.weight = torch.nn.Parameter(model.proj.weight.data, False)
        before = _state(model)
        with pytest.raises(RuntimeError, match=r"replaced .*proj\.weight"):
            begin_direct_reload(model)
        _assert_same(_state(model), before, addresses=True)
        assert "_direct_reload_begun" not in model.__dict__


def test_retry_after_aborted_update_matches_cold_start():
    # Direct reload has no rollback: a failed update leaves the model partly
    # updated and pending (nothing refuses to run it), and the next full
    # update repairs it.
    model = _cold_start(_checkpoint())
    assert "_direct_reload_begun" not in model.__dict__
    begin_direct_reload(model)
    model.load_weights(list(_checkpoint(1.01).items())[:3])  # update aborts
    assert "_direct_reload_begun" in model.__dict__
    _reload(model, _checkpoint(1.01))
    assert "_direct_reload_begun" not in model.__dict__
    _assert_same(_state(model), _state(_cold_start(_checkpoint(1.01))))


def test_start_and_finish_reload_run_direct_reload():
    model = _cold_start(_checkpoint())
    before = _state(model)
    start_reload(model)
    model.load_weights(_checkpoint().items())
    finish_reload(model, _MODEL_CONFIG, _DEVICE)
    _assert_same(_state(model), before, addresses=True)


def test_finish_keeps_guards_of_modules_without_quant_method():
    # e.g. MoERunnerInterface sets the guard in __init__ for other reasons
    model = _cold_start(_checkpoint())
    model.attn.kv_b._already_called_process_weights_after_loading = True
    model.proj._already_called_process_weights_after_loading = True
    _reload(model, _checkpoint())
    assert model.attn.kv_b._already_called_process_weights_after_loading
    assert "_already_called_process_weights_after_loading" not in vars(model.proj)


def test_finish_retry_after_failed_direct_finish_raises(monkeypatch):
    # some modules may already be processed: only a new full update repairs it
    model = _cold_start(_checkpoint())
    start_reload(model)
    model.load_weights(_checkpoint(1.01).items())

    def fail(layer):
        raise ValueError("boom")

    monkeypatch.setattr(model.nvfp4.quant_method, "fn", fail)
    with pytest.raises(ValueError, match="boom"):
        finish_reload(model, _MODEL_CONFIG, _DEVICE)
    with pytest.raises(RuntimeError, match="finish without a begin"):
        finish_reload(model, _MODEL_CONFIG, _DEVICE)


def test_begin_restores_loader_metadata(monkeypatch):
    # AWQ retags the kept parameter's packed/output dims; loaders shard with them
    init = _ToyModel.__init__

    def retag(layer):
        new = layer.weight.t().contiguous()
        new._output_dim, new._packed_dim = 1, 1
        replace_parameter(layer, "weight", new)

    def with_loader_metadata(self):
        init(self)
        self.proj.weight._output_dim = 0
        self.proj.quant_method = _Method(retag)

    monkeypatch.setattr(_ToyModel, "__init__", with_loader_metadata)
    model = _cold_start(_checkpoint())
    weight = model.proj.weight
    assert (weight._output_dim, weight._packed_dim) == (1, 1)
    begin_direct_reload(model)
    assert weight._output_dim == 0 and not hasattr(weight, "_packed_dim")
    model.load_weights(_checkpoint(1.01).items())
    finish_direct_reload(model, _MODEL_CONFIG, _DEVICE)
    assert (weight._output_dim, weight._packed_dim) == (1, 1)
    _assert_same(_state(model), _state(_cold_start(_checkpoint(1.01))))


def test_shared_tensor_with_changed_layout_refused():
    # a draft sharing the target's lm_head after its cold start: the draft's
    # finish would reprocess it although a draft update does not resend it
    target = _cold_start(_checkpoint())
    draft = _cold_start(_checkpoint())
    draft.proj = target.proj  # its post-load processing transposes it
    before = _state(target)
    with pytest.raises(RuntimeError, match="shared from another model"):
        begin_direct_reload(draft)
    assert "_direct_reload_begun" not in draft.__dict__
    _assert_same(_state(target), before, addresses=True)


def test_modules_dropped_after_cold_start_are_freed():
    # a drafter drops its own embed_tokens for the target's after cold start
    draft = _cold_start(_checkpoint())
    dropped = weakref.ref(draft.attn.kv_b)
    draft.attn.kv_b = _cold_start(_checkpoint()).attn.kv_b
    gc.collect()
    assert dropped() is None
    _reload(draft, _checkpoint(1.01))
    assert set(_runs(draft).values()) == {2}


@pytest.mark.parametrize(
    "fn",
    [
        # ROCm FP8 padding: a view with gaps, padded rows apart
        lambda w: torch.nn.functional.pad(w, (0, 4))[..., :-4],
        # a released weight: its checkpoint bytes stay for the next reload
        lambda w: w.new_empty(0),
    ],
    ids=["padded-view", "emptied"],
)
def test_reload_keeps_address_of_padded_or_emptied_weight(monkeypatch, fn):
    init = _ToyModel.__init__

    def with_fn(self):
        init(self)
        self.proj.quant_method = _Method(
            lambda layer: replace_parameter(layer, "weight", fn(layer.weight))
        )

    monkeypatch.setattr(_ToyModel, "__init__", with_fn)
    model = _cold_start(_checkpoint())
    ptrs = _ptrs(_state(model))
    _reload(model, _checkpoint(1.01))
    _assert_same(_state(model), _state(_cold_start(_checkpoint(1.01))))
    assert _ptrs(_state(model)) == ptrs


def test_reload_into_weight_moved_to_an_offset(monkeypatch):
    def move(layer):  # DeepSeek-V4 ROCm GEMM fusion: `set_` into a shared buffer
        w = layer.weight
        if w.storage_offset() == 0:  # once; reloads refill it there
            w.data = torch.cat((torch.zeros_like(w), w))[len(w) :]

    init = _ToyModel.__init__

    def with_move(self):
        init(self)
        self.proj.quant_method = _Method(move)

    monkeypatch.setattr(_ToyModel, "__init__", with_move)
    model = _cold_start(_checkpoint())
    ptrs = _ptrs(_state(model))
    _reload(model, _checkpoint(1.01))
    _assert_same(_state(model), _state(_cold_start(_checkpoint(1.01))))
    assert _ptrs(_state(model)) == ptrs


def test_replace_parameter_keeps_the_target_checkpoint_layout():
    # post-load processing may pass another checkpoint parameter as new_tensor
    model = _cold_start(_checkpoint())
    ckpt = model.proj.weight._ckpt
    replace_parameter(model.proj, "weight", model.mimo.weight)
    assert model.proj.weight._ckpt == ckpt


def test_replace_parameter_keeps_only_the_target_reload_fill_flag():
    model = _cold_start(_checkpoint())
    model.mimo.weight.fill_on_reload = True
    replace_parameter(model.proj, "weight", model.mimo.weight)
    assert not hasattr(model.proj.weight, "fill_on_reload")
    weight = model.mimo.weight
    replace_parameter(model.mimo, "weight", weight.data.t().contiguous())  # kept
    assert model.mimo.weight is weight and weight.fill_on_reload


def test_replace_parameter_keeps_only_the_target_padding_specs():
    model = _cold_start(_checkpoint())
    spec = (PaddingSpec(slices=(slice(-1, None),), fill_value=0),)
    set_padding_specs(model.mimo.weight, spec)
    replace_parameter(model.proj, "weight", model.mimo.weight)
    assert not get_padding_specs(model.proj.weight)
    weight = model.mimo.weight
    replace_parameter(model.mimo, "weight", weight.data.t().contiguous())
    assert model.mimo.weight is weight and get_padding_specs(weight) == spec


def test_padding_specs_refill_only_declared_slices_with_custom_values():
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.full((6, 4), 7.0), requires_grad=False)
    model.scale = torch.nn.Parameter(torch.full((6,), 7.0), requires_grad=False)
    model.sink = torch.nn.Parameter(torch.full((6,), 7.0), requires_grad=False)
    model.plain = torch.nn.Parameter(torch.full((4,), 7.0), requires_grad=False)
    set_padding_specs(
        model.weight, (PaddingSpec(slices=(slice(4, None),), fill_value=0),)
    )
    set_padding_specs(
        model.scale, (PaddingSpec(slices=(slice(4, None),), fill_value=1),)
    )
    set_padding_specs(
        model.sink,
        (PaddingSpec(slices=(slice(4, None),), fill_value=float("-inf")),),
    )

    record_checkpoint_layout(model)
    ptrs = {n: p.data_ptr() for n, p in model.named_parameters()}
    begin_direct_reload(model)
    # Valid regions stay untouched across begin.
    assert (model.weight[:4] == 7.0).all()
    assert (model.scale[:4] == 7.0).all()
    assert (model.sink[:4] == 7.0).all()
    assert (model.plain == 7.0).all()

    finish_direct_reload(model, _MODEL_CONFIG, _DEVICE)
    assert (model.weight[:4] == 7.0).all()
    assert (model.weight[4:] == 0.0).all()
    assert (model.scale[:4] == 7.0).all()
    assert (model.scale[4:] == 1.0).all()
    assert (model.sink[:4] == 7.0).all()
    assert torch.isneginf(model.sink[4:]).all()
    assert (model.plain == 7.0).all()
    assert ptrs == {n: p.data_ptr() for n, p in model.named_parameters()}


def test_padding_specs_validation_and_overlap_semantics():
    p = torch.nn.Parameter(torch.full((4, 4), 3.0), requires_grad=False)
    with pytest.raises(IndexError, match="out of bounds"):
        set_padding_specs(p, (PaddingSpec(slices=(slice(-5, None),), fill_value=0),))
    with pytest.raises(IndexError, match="indices for 2D"):
        set_padding_specs(
            p, (PaddingSpec(slices=(slice(None), slice(None), 0), fill_value=0),)
        )
    with pytest.raises(ValueError, match="step"):
        set_padding_specs(p, (PaddingSpec(slices=(slice(0, 4, -1),), fill_value=0),))
    with pytest.raises(ValueError, match="start > stop"):
        set_padding_specs(p, (PaddingSpec(slices=(slice(3, 1),), fill_value=0),))
    with pytest.raises(ValueError, match="NaN"):
        set_padding_specs(
            p, (PaddingSpec(slices=(slice(2, None),), fill_value=float("nan")),)
        )
    with pytest.raises(ValueError, match="Conflicting PaddingSpec"):
        set_padding_specs(
            p,
            (
                PaddingSpec(slices=(slice(2, None), slice(None)), fill_value=0),
                PaddingSpec(slices=(slice(None), slice(2, None)), fill_value=1),
            ),
        )

    int_p = torch.nn.Parameter(torch.zeros((4,), dtype=torch.int8), requires_grad=False)
    with pytest.raises(ValueError, match="incompatible"):
        set_padding_specs(
            int_p, (PaddingSpec(slices=(slice(2, None),), fill_value=float("-inf")),)
        )
    if hasattr(torch, "float8_e4m3fn"):
        fp8_p = torch.nn.Parameter(
            torch.zeros((4,), dtype=torch.float8_e4m3fn), requires_grad=False
        )
        with pytest.raises(ValueError, match="not representable"):
            set_padding_specs(
                fp8_p,
                (PaddingSpec(slices=(slice(2, None),), fill_value=float("-inf")),),
            )

    # Overlapping specs with the same fill_value (e.g. 2D row + col padding) are valid.
    model = torch.nn.Module()
    model.weight = p
    set_padding_specs(
        model.weight,
        (
            PaddingSpec(slices=(slice(3, None), slice(None)), fill_value=0),
            PaddingSpec(slices=(slice(None), slice(3, None)), fill_value=0),
        ),
    )
    record_checkpoint_layout(model)
    begin_direct_reload(model)
    finish_direct_reload(model, _MODEL_CONFIG, _DEVICE)
    assert (model.weight[:3, :3] == 3.0).all()
    assert (model.weight[3:, :] == 0.0).all()
    assert (model.weight[:, 3:] == 0.0).all()


def test_padding_specs_take_precedence_over_legacy_fill_on_reload():
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.full((6, 4), 5.0), requires_grad=False)
    model.weight.fill_on_reload = True
    set_padding_specs(
        model.weight, (PaddingSpec(slices=(slice(4, None),), fill_value=1),)
    )
    record_checkpoint_layout(model)
    begin_direct_reload(model)
    # Must not whole-tensor zero when PaddingSpec is also declared.
    assert (model.weight[:4] == 5.0).all()
    finish_direct_reload(model, _MODEL_CONFIG, _DEVICE)
    assert (model.weight[:4] == 5.0).all()
    assert (model.weight[4:] == 1.0).all()


def test_padding_specs_with_pwal_layout_change_and_shared_owner(monkeypatch):
    _with_padded_rows(monkeypatch, fn=_pack, flag=False)
    init = _ToyModel.__init__

    def with_spec(self):
        init(self)
        set_padding_specs(
            self.rows.weight, (PaddingSpec(slices=(slice(4, None),), fill_value=0),)
        )

    monkeypatch.setattr(_ToyModel, "__init__", with_spec)
    target = _cold_start(_checkpoint())
    ptrs = _ptrs(_state(target))
    _reload(target, _checkpoint(1.01))
    _assert_same(_state(target), _state(_cold_start(_checkpoint(1.01))))
    assert _ptrs(_state(target)) == ptrs

    # Shared parameter: draft reload must not touch target-owned PaddingSpec tensor.
    _with_padded_rows(monkeypatch, fn=None, flag=False)
    init2 = _ToyModel.__init__

    def with_spec_no_pwal(self):
        init2(self)
        set_padding_specs(
            self.rows.weight, (PaddingSpec(slices=(slice(4, None),), fill_value=0),)
        )

    monkeypatch.setattr(_ToyModel, "__init__", with_spec_no_pwal)
    target2 = _cold_start(_checkpoint())
    draft = _cold_start(_checkpoint())
    draft.rows = target2.rows
    with torch.no_grad():
        target2.rows.weight[4:].fill_(9.0)
    before = _state(target2)
    updated = _checkpoint(1.01)
    del updated["rows.weight"]
    _reload(draft, updated)
    _assert_same(_state(target2), before, addresses=True)


def test_padding_specs_partial_reload_and_sleep_preserve(monkeypatch):
    # Partial reload leaving out a PWAL-repacked PaddingSpec layer keeps its
    # runtime layout and bytes untouched and skips PWAL.
    _with_padded_rows(monkeypatch, fn=_pack, flag=False)
    init = _ToyModel.__init__

    def with_spec(self):
        init(self)
        set_padding_specs(
            self.rows.weight, (PaddingSpec(slices=(slice(4, None),), fill_value=0),)
        )

    monkeypatch.setattr(_ToyModel, "__init__", with_spec)
    model = _cold_start(_checkpoint())
    before = _state(model)
    updated = _checkpoint(1.01)
    del updated["rows.weight"]
    _reload(model, updated, allow_partial=True)
    _assert_same(_state(model), before, names=["rows.weight"], addresses=True)
    assert _runs(model)["rows"] == 1

    # Sleep-preserved PaddingSpec parameter keeps its bytes when not resent.
    model2 = _cold_start(_checkpoint())
    set_padding_specs(
        model2.attn.kv_b.weight,
        (PaddingSpec(slices=(slice(6, None),), fill_value=0),),
    )
    before2 = _state(model2)
    sent = {n: t for n, t in _checkpoint(1.01).items() if n != "attn.kv_b.weight"}
    config = SimpleNamespace(
        **vars(_MODEL_CONFIG), sleep_preserve_parameter_names=["attn.kv_b.*"]
    )
    begin_direct_reload(model2)
    model2.load_weights(sent.items())
    finish_direct_reload(model2, config, _DEVICE)
    _assert_same(_state(model2), before2, names=["attn.kv_b.weight"], addresses=True)


def _tensor_sha256(t: torch.Tensor) -> str:
    data = t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return hashlib.sha256(data.tobytes()).hexdigest()


def test_fused_padded_parameter_omitted_zero_shard_detected(dist_init):
    """Omitting an all-zero fused shard (up_proj.bias) of a padded
    MergedColumnParallelLinear must remain detectable via weight checksum."""

    class _FusedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = MergedColumnParallelLinear(
                4, [4, 4], bias=True, padding_size=3
            )

        def load_weights(self, weights):
            loaded = set()
            for name, tensor in weights:
                if name == "gate_proj.weight":
                    self.gate_up_proj.weight.weight_loader(
                        self.gate_up_proj.weight, tensor, 0
                    )
                    loaded.add("gate_up_proj.weight")
                elif name == "up_proj.weight":
                    self.gate_up_proj.weight.weight_loader(
                        self.gate_up_proj.weight, tensor, 1
                    )
                    loaded.add("gate_up_proj.weight")
                elif name == "gate_proj.bias":
                    self.gate_up_proj.bias.weight_loader(
                        self.gate_up_proj.bias, tensor, 0
                    )
                    loaded.add("gate_up_proj.bias")
                elif name == "up_proj.bias":
                    self.gate_up_proj.bias.weight_loader(
                        self.gate_up_proj.bias, tensor, 1
                    )
                    loaded.add("gate_up_proj.bias")
            return loaded

    ckpt = {
        "gate_proj.weight": torch.full((4, 4), 1.5, device=_DEVICE),
        "up_proj.weight": torch.full((4, 4), -0.5, device=_DEVICE),
        "gate_proj.bias": torch.full((4,), 0.25, device=_DEVICE),
        "up_proj.bias": torch.zeros((4,), device=_DEVICE),  # legitimately all-zero
    }
    with _DEVICE:
        model = _FusedModel()
    track_loaded_params(model)
    model.load_weights(ckpt.items())
    process_weights_after_loading(model, _MODEL_CONFIG, _DEVICE)
    baseline_bias_sha = _tensor_sha256(model.gate_up_proj.bias)
    baseline_weight_sha = _tensor_sha256(model.gate_up_proj.weight)
    bias_ptr = model.gate_up_proj.bias.data_ptr()

    # Deterministic perturbation across the entire parameter (valid + padding).
    with torch.no_grad():
        model.gate_up_proj.bias.fill_(42.0)

    # Omit up_proj.bias: PaddingSpec must NOT zero the omitted valid shard [4:8].
    begin_direct_reload(model)
    assert (model.gate_up_proj.bias[4:8] == 42.0).all()
    model.load_weights([(k, v) for k, v in ckpt.items() if k != "up_proj.bias"])
    assert (model.gate_up_proj.bias[4:8] == 42.0).all()
    finish_direct_reload(model, _MODEL_CONFIG, _DEVICE)
    assert not model.gate_up_proj.bias[8:].any()
    assert (model.gate_up_proj.bias[4:8] == 42.0).all()
    assert _tensor_sha256(model.gate_up_proj.bias) != baseline_bias_sha

    # Complete transfer restores bit-exact baseline at the same address.
    with torch.no_grad():
        model.gate_up_proj.bias.fill_(42.0)
        model.gate_up_proj.weight.fill_(42.0)
    begin_direct_reload(model)
    model.load_weights(ckpt.items())
    finish_direct_reload(model, _MODEL_CONFIG, _DEVICE)
    assert _tensor_sha256(model.gate_up_proj.bias) == baseline_bias_sha
    assert _tensor_sha256(model.gate_up_proj.weight) == baseline_weight_sha
    assert model.gate_up_proj.bias.data_ptr() == bias_ptr


def _with_padded_rows(monkeypatch, fn=_pack, flag=True):
    """Adds `rows.weight`: (6, 4), zero at construction; its loader writes
    rows [:4] only."""
    monkeypatch.setitem(_SHAPES, "rows.weight", ((4, 4), torch.float32))
    monkeypatch.setitem(_PWAL, "rows", fn)
    init = _ToyModel.__init__

    def with_rows(self):
        init(self)
        weight = torch.nn.Parameter(torch.zeros(6, 4), requires_grad=False)
        weight.weight_loader = lambda param, w: param.data[:4].copy_(w)
        if flag:
            weight.fill_on_reload = True
        self.rows.weight = weight

    monkeypatch.setattr(_ToyModel, "__init__", with_rows)


@pytest.mark.parametrize("dummy", [False, True], ids=["real", "dummy"])
def test_flagged_padding_zeroed_at_begin(monkeypatch, dummy):
    # (e) at runtime: viewed back, the padding rows hold transposed bytes,
    # which the loader skips
    _with_padded_rows(monkeypatch)
    if dummy:  # `load_format=dummy`: no loader runs
        with _DEVICE:
            model = _ToyModel()
        for param in model.parameters():
            param.data.fill_(7)
        process_weights_after_loading(model, _MODEL_CONFIG, _DEVICE)
    else:
        model = _cold_start(_checkpoint())
    assert model.rows.weight.fill_on_reload  # survives `replace_parameter`
    ptrs = _ptrs(_state(model))
    _reload(model, _checkpoint(1.01))
    _assert_same(_state(model), _state(_cold_start(_checkpoint(1.01))))
    assert _ptrs(_state(model)) == ptrs


def test_unflagged_padding_keeps_stale_bytes(monkeypatch):
    _with_padded_rows(monkeypatch, flag=False)
    model = _cold_start(_checkpoint())
    _reload(model, _checkpoint(1.01))
    expected = _state(_cold_start(_checkpoint(1.01)))
    assert not torch.equal(_state(model)["rows.weight"][1], expected["rows.weight"][1])


def test_flagged_tensor_shared_from_another_model_not_zeroed(monkeypatch):
    # a draft sharing a target layer: the target owns its flagged weight
    _with_padded_rows(monkeypatch, fn=None)
    target = _cold_start(_checkpoint())
    draft = _cold_start(_checkpoint())
    draft.rows = target.rows
    before = _state(target)
    begin_direct_reload(draft)
    _assert_same(_state(target), before, addresses=True)


def _config(**overrides) -> SimpleNamespace:
    offload = SimpleNamespace(
        offload_backend="auto",
        prefetch=SimpleNamespace(offload_group_size=0),
        uva=SimpleNamespace(cpu_offload_gb=0),
    )
    fields = dict(
        offload_config=offload,
        model_config=SimpleNamespace(quantization=None),
        quant_config=None,
        lora_config=None,
        speculative_config=None,
        weight_transfer_config=None,
    )
    return SimpleNamespace(**(fields | overrides))


@pytest.mark.parametrize(
    "mode,overrides,match",
    [
        ("direct", {}, None),
        ("direct", {"lora_config": object()}, None),
        (
            "direct",
            {
                "offload_config": SimpleNamespace(
                    offload_backend="uva",
                    prefetch=SimpleNamespace(offload_group_size=0),
                    uva=SimpleNamespace(cpu_offload_gb=0),
                )
            },
            "weight offloading",
        ),
        (
            "direct",
            {
                "offload_config": SimpleNamespace(
                    offload_backend="auto",
                    prefetch=SimpleNamespace(offload_group_size=2),
                    uva=SimpleNamespace(cpu_offload_gb=0),
                )
            },
            "weight offloading",
        ),
        (
            "direct",
            {
                "offload_config": SimpleNamespace(
                    offload_backend="auto",
                    prefetch=SimpleNamespace(offload_group_size=0),
                    uva=SimpleNamespace(cpu_offload_gb=1),
                )
            },
            "weight offloading",
        ),
        (
            "direct",
            {"model_config": SimpleNamespace(quantization="torchao")},
            "torchao",
        ),
        (
            "direct",
            {"speculative_config": SimpleNamespace(draft_lm_head_quantization="fp8")},
            "draft_lm_head_quantization",
        ),
        (
            "direct",
            {"weight_transfer_config": SimpleNamespace(backend="sharded_rdt")},
            None,
        ),
        (
            "layerwise",
            {"weight_transfer_config": SimpleNamespace(backend="sharded_rdt")},
            "sharded_rdt",
        ),
        (
            "auto",
            {
                "weight_transfer_config": SimpleNamespace(backend="sharded_rdt"),
                "lora_config": object(),
            },
            None,
        ),
        (
            "layerwise",
            {"weight_transfer_config": SimpleNamespace(backend="sharded_nixl")},
            "sharded_nixl",
        ),
        (
            "auto",
            {
                "weight_transfer_config": SimpleNamespace(backend="sharded_nixl"),
                "lora_config": object(),
            },
            None,
        ),
    ],
    ids=[
        "defaults",
        "lora",
        "offload-backend",
        "offload-prefetch",
        "offload-uva",
        "torchao",
        "draft-lm-head-quant",
        "sharded-rdt",
        "layerwise-sharded-rdt",
        "auto-lora-sharded-rdt",
        "layerwise-sharded-nixl",
        "auto-lora-sharded-nixl",
    ],
)
def test_verify_direct_reload_compat(monkeypatch, mode, overrides, match):
    monkeypatch.setenv("VLLM_RELOAD_MODE", mode)
    config = _config(**overrides)
    if match is None:
        VllmConfig._verify_direct_reload_compat(config)
    else:
        with pytest.raises(ValueError, match=match):
            VllmConfig._verify_direct_reload_compat(config)


_IPC = SimpleNamespace(backend="ipc")


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"weight_transfer_config": _IPC}, True),
        ({}, True),
        ({"weight_transfer_config": _IPC, "lora_config": object()}, True),
        ({"lora_config": object()}, True),
    ],
    ids=["updates", "no-weight-transfer-config", "lora-with-updates", "lora"],
)
def test_direct_reload_enabled(monkeypatch, overrides, expected):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "auto")
    config = _config(**overrides)
    monkeypatch.setattr(direct, "get_current_vllm_config_or_none", lambda: config)
    assert direct_reload_enabled() is expected


def test_auto_refused_model_reloads_layerwise(monkeypatch):
    from vllm.model_executor.model_loader.reload import lifecycle

    monkeypatch.setenv("VLLM_RELOAD_MODE", "auto")
    config = _config(weight_transfer_config=_IPC)
    monkeypatch.setattr(direct, "get_current_vllm_config_or_none", lambda: config)
    target = _ToyModel()
    target.proj.shared_expert_online_loader = object()  # refused in direct mode
    record_checkpoint_layout(target)
    calls = []
    monkeypatch.setattr(
        lifecycle, "initialize_layerwise_reload", lambda m: calls.append("init")
    )
    monkeypatch.setattr(
        lifecycle, "finalize_layerwise_reload", lambda m, c: calls.append("finalize")
    )
    start_reload(target)
    finish_reload(target, _MODEL_CONFIG, _DEVICE)
    assert calls == ["init", "finalize"]
    assert reloads_directly(_cold_start(_checkpoint()))
