# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import (
    _CUSTOMIZED_METHOD_TO_QUANT_CONFIG,
    get_quantization_config,
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.experts_int8 import ExpertsInt8Config
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PtpcOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.online.lm_head import (
    lm_head_quant_method,
    quantized_lm_head_copy,
    refresh_quantized_lm_heads,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.platforms import current_platform
from vllm.v1.worker.gpu_worker import Worker

# Not a multiple of the vocab padding, so the head has padded rows.
VOCAB, HIDDEN = 4000, 512
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Marlin needs CUDA"
)
# NVFP4 needs a CUDA W4A16 kernel; ROCm only runs the fp8 cases.
requires_nvfp4 = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="nvfp4 needs a CUDA W4A16 kernel"
)
NVFP4 = pytest.param("nvfp4", marks=requires_nvfp4)


def _target_head(monkeypatch, seed: int = 0) -> ParallelLMHead:
    # Online methods read the model dtype from the current config.
    model_config = SimpleNamespace(dtype=torch.bfloat16)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config",
        lambda: SimpleNamespace(model_config=model_config),
    )
    head = ParallelLMHead(VOCAB, HIDDEN, disable_tp=True)
    gen = torch.Generator().manual_seed(seed)
    head.weight.data.copy_(torch.randn(head.weight.shape, generator=gen) * 0.02)
    return head.to("cuda", torch.bfloat16)


def _tensors(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return dict(module.named_parameters()) | dict(module.named_buffers())


@requires_cuda
@pytest.mark.parametrize(
    ("quantization", "max_rel_err", "min_top1"),
    [("fp8", 0.05, 0.9), pytest.param("nvfp4", 0.15, 0.75, marks=requires_nvfp4)],
)
def test_tracks_bf16_head_through_logits_processor(
    default_vllm_config, dist_init, monkeypatch, quantization, max_rel_err, min_top1
):
    head = _target_head(monkeypatch)
    target_weight = head.weight.detach().clone()
    draft_head = quantized_lm_head_copy(head, quantization)

    assert isinstance(draft_head, ParallelLMHead)
    # The source head keeps its bf16 weight, and no bf16 copy is kept around.
    assert torch.equal(head.weight, target_weight)
    assert draft_head.weight.dtype != torch.bfloat16

    logits_processor = LogitsProcessor(VOCAB)
    hidden = torch.randn(2048, HIDDEN, device="cuda", dtype=torch.bfloat16)
    ref = logits_processor(head, hidden).float()
    out = logits_processor(draft_head, hidden).float()
    assert out.shape == ref.shape == (2048, VOCAB)
    rel_err = ((out - ref).norm() / ref.norm()).item()
    top1 = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
    assert rel_err < max_rel_err
    assert top1 > min_top1


@requires_cuda
@pytest.mark.skipif(not current_platform.is_cuda(), reason="FP8 W8A16 needs CUDA")
def test_builtin_fp8_draft_head_keeps_activations_without_fp8_gemm(
    default_vllm_config, dist_init, monkeypatch
):
    monkeypatch.setattr(current_platform, "supports_fp8", lambda: False)
    head = _target_head(monkeypatch)

    method = lm_head_quant_method("fp8")
    assert isinstance(method, Fp8PtpcOnlineLinearMethod)
    assert method.activation_quant_key is None
    draft_head = quantized_lm_head_copy(head, "fp8")
    assert isinstance(draft_head.quant_method, Fp8PtpcOnlineLinearMethod)
    assert draft_head.quant_method.activation_quant_key is None
    assert draft_head.weight.dtype != head.weight.dtype
    with pytest.raises(ValueError, match="needs an unquantized fp16/bf16 lm_head"):
        quantized_lm_head_copy(draft_head, "fp8")


_FP8_FACTORY = (
    "vllm.model_executor.layers.quantization.online.fp8.Fp8PtpcOnlineLinearMethod"
)


class _DraftFP8Config(OnlineQuantizationConfig):
    _LM_HEAD_METHODS = {"custom-fp8": _FP8_FACTORY, "nvfp4": _FP8_FACTORY}


@requires_cuda
@pytest.mark.parametrize(
    ("format_name", "checkpoint_quantized"),
    [("custom-fp8", False), ("nvfp4", True)],
)
def test_quantized_lm_head_copy_uses_quantization_config(
    default_vllm_config, dist_init, monkeypatch, format_name, checkpoint_quantized
):
    """An added or overridden format uses the selected config, including refresh."""
    head = _target_head(monkeypatch)
    expected = _tensors(quantized_lm_head_copy(head, "fp8"))
    checkpoint_config = ExpertsInt8Config() if checkpoint_quantized else None
    default_vllm_config.quant_config = checkpoint_config
    with monkeypatch.context() as registry:
        registry.setitem(
            _CUSTOMIZED_METHOD_TO_QUANT_CONFIG,
            "online",
            get_quantization_config("online"),
        )
        register_quantization_config("online")(_DraftFP8Config)
        draft_head = quantized_lm_head_copy(head, format_name)
        assert default_vllm_config.quant_config is checkpoint_config
    actual = _tensors(draft_head)
    assert actual.keys() == expected.keys()
    for name in actual.keys() - {"workspace"}:
        assert torch.equal(actual[name], expected[name]), name

    refresh_quantized_lm_heads(draft_head)
    for name in actual.keys() - {"workspace"}:
        assert torch.equal(_tensors(draft_head)[name], expected[name]), name


@pytest.mark.parametrize(
    ("methods", "format_name", "available"),
    [
        ({}, "bogus", "['fp8', 'nvfp4']"),
        (
            {"custom-fp8": _FP8_FACTORY, "custom-fp4": _FP8_FACTORY},
            "bogus",
            "['custom-fp4', 'custom-fp8']",
        ),
        ({"custom-fp8": _FP8_FACTORY}, "fp8", "['custom-fp8']"),
        ({"custom-fp8": _FP8_FACTORY, "fp8": None}, "fp8", "['custom-fp8']"),
        ({"custom-fp8": _FP8_FACTORY, "nvfp4": None}, "nvfp4", "['custom-fp8']"),
        ({"fp8": None, "nvfp4": None}, "fp8", "none"),
    ],
)
def test_draft_quantization_config_lists_only_supported_formats(
    methods, format_name, available
):
    class DraftConfig(OnlineQuantizationConfig):
        _LM_HEAD_METHODS = methods

    with pytest.raises(ValueError) as exc_info:
        DraftConfig.get_draft_lm_head_quantization_method(format_name)
    assert str(exc_info.value) == (
        f"Unsupported draft_lm_head_quantization {format_name!r}; "
        f"supported formats on this platform: {available}"
    )


@requires_cuda
@pytest.mark.parametrize("quantization", ["fp8", NVFP4])
def test_refresh_follows_target_update(
    default_vllm_config, dist_init, monkeypatch, quantization
):
    """After the target's weights change, the copy is re-derived in place: it
    equals a fresh quantization of the new target, keeps its storage, and
    frees the temporary copy without waiting for the cycle collector."""
    head = _target_head(monkeypatch)
    drafter = torch.nn.Module()
    drafter.lm_head = quantized_lm_head_copy(head, quantization)
    ptrs = {k: t.data_ptr() for k, t in _tensors(drafter.lm_head).items()}

    new_weight = _target_head(monkeypatch, seed=1).weight.detach()
    head.weight.data.copy_(new_weight)
    gc.disable()
    try:
        allocated = torch.accelerator.memory_allocated()
        refresh_quantized_lm_heads(drafter)
        assert torch.accelerator.memory_allocated() == allocated
    finally:
        gc.enable()

    expected = _tensors(quantized_lm_head_copy(head, quantization))
    for name, tensor in _tensors(drafter.lm_head).items():
        assert tensor.data_ptr() == ptrs[name]
        if name != "workspace":
            assert torch.equal(tensor, expected[name]), name
    assert torch.equal(head.weight, new_weight)


def _draft_update_worker(vllm_config, drafter: torch.nn.Module, **engine) -> Worker:
    worker = object.__new__(Worker)
    worker.vllm_config = vllm_config
    worker.weight_transfer_engine = SimpleNamespace(
        supports_draft_weight_update=True,
        reset_weight_update_target=lambda: None,
        **engine,
    )
    worker.model_runner = SimpleNamespace(get_draft_model=lambda: drafter)
    worker._weight_update_active = False
    worker._incomplete_weight_updates = set()
    worker._kv_cache_reclaimable = False
    worker._weight_update_kv_cache_loan = ExitStack()
    worker._set_draft_weight_update_target = lambda: None  # type: ignore[method-assign]
    return worker


@requires_cuda
def test_draft_weight_update_refreshes_copy(
    default_vllm_config, dist_init, monkeypatch
):
    """A draft weight update can write a target weight the drafter shares, such
    as an embedding tied to the lm_head; the copy must follow it."""
    head = _target_head(monkeypatch)
    drafter = torch.nn.Module()
    drafter.lm_head = quantized_lm_head_copy(head, "fp8")
    worker = _draft_update_worker(
        default_vllm_config,
        drafter,
        start_weight_update=lambda: None,
        finish_weight_update=lambda: None,
    )

    worker.start_draft_weight_update()
    head.weight.data.copy_(_target_head(monkeypatch, seed=1).weight)
    worker.finish_weight_update()

    expected = _tensors(quantized_lm_head_copy(head, "fp8"))
    for name, tensor in _tensors(drafter.lm_head).items():
        assert torch.equal(tensor, expected[name]), name


@requires_cuda
@pytest.mark.parametrize("quantization", ["fp8", NVFP4])
def test_draft_weight_update_loads_lm_head(
    default_vllm_config, dist_init, monkeypatch, quantization
):
    """A draft update carrying lm_head.weight loads the shared target head, as
    without quantization, and the copy is re-derived from it in place."""
    head = _target_head(monkeypatch)
    record_metadata_for_reloading(head)
    drafter = torch.nn.Module()
    draft_head = quantized_lm_head_copy(head, quantization)
    drafter.lm_head = draft_head
    ptrs = {k: t.data_ptr() for k, t in _tensors(draft_head).items()}
    new_weight = torch.randn(VOCAB, HIDDEN, device="cuda", dtype=torch.bfloat16)

    def load(update_info):
        param = drafter.get_parameter("lm_head.weight")
        getattr(param, "weight_loader", default_weight_loader)(param, new_weight)

    worker = _draft_update_worker(
        default_vllm_config,
        drafter,
        start_weight_update=lambda: initialize_layerwise_reload(drafter),
        update_weights=load,
        finish_weight_update=lambda: finalize_layerwise_reload(drafter, None),
    )
    worker.start_draft_weight_update()
    worker.update_weights({})
    worker.finish_weight_update()

    assert drafter.lm_head is draft_head
    assert torch.equal(head.weight[:VOCAB], new_weight)
    expected = _tensors(quantized_lm_head_copy(head, quantization))
    for name, tensor in _tensors(draft_head).items():
        assert tensor.data_ptr() == ptrs[name]
        if name != "workspace":
            assert torch.equal(tensor, expected[name]), name
    hidden = torch.randn(64, HIDDEN, device="cuda", dtype=torch.bfloat16)
    assert LogitsProcessor(VOCAB)(draft_head, hidden).isfinite().all()


@requires_cuda
@requires_nvfp4
def test_layerwise_reload_of_drafter_keeps_copy(
    default_vllm_config, dist_init, monkeypatch
):
    """A drafter weight update reloads the drafter layerwise; the derived copy
    must come back unchanged, not be re-quantized."""
    head = _target_head(monkeypatch)
    drafter = torch.nn.Module()
    record_metadata_for_reloading(drafter)
    drafter.lm_head = quantized_lm_head_copy(head, "nvfp4")
    before = {k: t.clone() for k, t in _tensors(drafter.lm_head).items()}

    def fail(*args, **kwargs):
        raise AssertionError("the copy was re-quantized")

    monkeypatch.setattr(
        drafter.lm_head.quant_method, "process_weights_after_loading", fail
    )
    initialize_layerwise_reload(drafter)
    finalize_layerwise_reload(drafter, None)

    after = _tensors(drafter.lm_head)
    assert after.keys() == before.keys()
    for name, tensor in before.items():
        assert torch.equal(after[name], tensor), name
