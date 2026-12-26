# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import (
    _CUSTOMIZED_METHOD_TO_QUANT_CONFIG,
)
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.online.lm_head import (
    lm_head_quant_config,
    quantized_lm_head_copy,
    refresh_quantized_lm_heads,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.weight_checksum import compute_tensor_digests
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.eagle.utils import share_target_lm_head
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
NVFP4 = pytest.param("nvfp4_weight_only", marks=requires_nvfp4)
# ROCm's FP8 W8A16 kernel dequantizes, which weight-only PTPC rejects.
requires_cuda_w8a16 = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="FP8 W8A16 needs a CUDA kernel"
)
FP8_WEIGHT_ONLY = {"weight": "fp8_per_channel_static", "activation": None}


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


def _copy(head: ParallelLMHead, quantization: str | dict) -> ParallelLMHead:
    """`quantized_lm_head_copy` with a `quantization_config.draft_lm_head`."""
    spec = QuantizationConfigArgs(draft_lm_head=quantization).draft_lm_head
    assert spec is not None
    return quantized_lm_head_copy(head, spec)


def _tensors(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return dict(module.named_parameters()) | dict(module.named_buffers())


def test_draft_int8_alias():
    spec = QuantizationConfigArgs(draft_lm_head="int8").draft_lm_head
    assert spec == QuantSpec(weight="int8_per_channel_static")
    assert SpeculativeConfig._parse_draft_lm_head_quantization("int8") == spec


def test_draft_fp8_fallback_respects_explicit_activation(monkeypatch):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "supports_fp8", lambda: False)
    spec = QuantSpec(weight="fp8_per_channel_static")
    config = OnlineQuantizationConfig.for_draft_lm_head(spec)
    assert config.args.lm_head is not None
    assert config.args.lm_head.activation is None
    assert "activation" in config.args.lm_head.fields_set
    assert "activation" not in spec.fields_set

    explicit = QuantSpec(weight=spec.weight, activation="fp8_per_token")
    config = OnlineQuantizationConfig.for_draft_lm_head(explicit)
    assert config.args.lm_head == explicit


def test_draft_head_uses_registered_online_config(monkeypatch):
    class CustomOnlineConfig(OnlineQuantizationConfig):
        pass

    monkeypatch.setitem(
        _CUSTOMIZED_METHOD_TO_QUANT_CONFIG, "online", CustomOnlineConfig
    )
    spec = QuantSpec(weight="mxfp8")
    config = lm_head_quant_config(spec)
    assert isinstance(config, CustomOnlineConfig)
    assert config.args.lm_head == spec
    assert lm_head_quant_config(spec) is not config


@requires_cuda
@pytest.mark.parametrize(
    ("quantization", "max_rel_err", "min_top1"),
    [
        ("fp8_per_channel", 0.05, 0.9),
        # Weight-only (W8A16).
        pytest.param(FP8_WEIGHT_ONLY, 0.05, 0.9, marks=requires_cuda_w8a16),
        pytest.param("nvfp4_weight_only", 0.15, 0.75, marks=requires_nvfp4),
        # Mixed-precision kernels, which need the copy's weight layout.
        ("int8_per_channel_static", 0.05, 0.9),
        ("int8_per_group_32", 0.05, 0.9),
        ("int4_per_group_32_asym", 0.15, 0.75),
    ],
)
def test_tracks_bf16_head_through_logits_processor(
    default_vllm_config, dist_init, monkeypatch, quantization, max_rel_err, min_top1
):
    head = _target_head(monkeypatch)
    target_weight = head.weight.detach().clone()
    draft_head = _copy(head, quantization)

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
@pytest.mark.skipif(not current_platform.is_rocm(), reason="a ROCm model")
def test_dsv41_target_logits_run_on_the_draft_fp8_copy(
    default_vllm_config, dist_init, monkeypatch
):
    from vllm.models.deepseek_v41.amd.model import DeepseekV41LLMForCausalLM

    target = object.__new__(DeepseekV41LLMForCausalLM)
    torch.nn.Module.__init__(target)
    target.lm_head = _target_head(monkeypatch)
    target.logits_processor = LogitsProcessor(VOCAB)
    hidden = torch.randn(12, HIDDEN, device="cuda", dtype=torch.bfloat16)
    bf16 = target.logits_processor(target.lm_head, hidden)
    assert torch.equal(target.compute_logits(hidden), bf16)

    drafter = torch.nn.Module()
    drafter.lm_head = _copy(target.lm_head, "fp8_per_channel")
    target.use_quantized_lm_head(drafter.lm_head)

    fp8 = target.logits_processor(drafter.lm_head, hidden)
    assert not torch.equal(fp8, bf16)
    assert torch.equal(target.compute_logits(hidden), fp8)
    assert torch.equal(target.compute_logits_local(hidden)[:, :VOCAB], fp8)
    assert drafter.lm_head not in target.modules()


@requires_cuda
@pytest.mark.parametrize("quantization", ["fp8_per_channel", NVFP4])
def test_refresh_follows_target_update(
    default_vllm_config, dist_init, monkeypatch, quantization
):
    """After the target's weights change, the copy is re-derived in place: it
    equals a fresh quantization of the new target, keeps its storage, and
    frees the temporary copy without waiting for the cycle collector."""
    head = _target_head(monkeypatch)
    drafter = torch.nn.Module()
    drafter.lm_head = _copy(head, quantization)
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

    expected = _tensors(_copy(head, quantization))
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
    worker._staging_future = None
    worker._asleep_tags = set()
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
    drafter.lm_head = _copy(head, "fp8_per_channel")
    worker = _draft_update_worker(
        default_vllm_config,
        drafter,
        start_weight_update=lambda: None,
        finish_weight_update=lambda: None,
    )

    worker.start_draft_weight_update()
    head.weight.data.copy_(_target_head(monkeypatch, seed=1).weight)
    worker.finish_weight_update()

    expected = _tensors(_copy(head, "fp8_per_channel"))
    for name, tensor in _tensors(drafter.lm_head).items():
        assert torch.equal(tensor, expected[name]), name


@requires_cuda
@pytest.mark.parametrize("quantization", ["fp8_per_channel", NVFP4])
def test_draft_reset_recovers_quantized_head_without_loading_source(
    default_vllm_config, dist_init, monkeypatch, quantization
):
    """A draft reset zeroes the head copy; a draft update without lm_head
    re-derives it from the untouched target head."""
    target, drafter = torch.nn.Module(), torch.nn.Module()
    target.lm_head = _target_head(monkeypatch)
    drafter.private = torch.nn.Linear(1, 1, bias=False, device="cuda")
    torch.nn.init.ones_(drafter.private.weight)
    record_metadata_for_reloading(target)
    record_metadata_for_reloading(drafter)
    drafter.lm_head = draft_head = _copy(target.lm_head, quantization)
    ptrs = {name: t.data_ptr() for name, t in _tensors(draft_head).items()}
    target_before, draft_before = (
        compute_tensor_digests(target),
        compute_tensor_digests(drafter),
    )
    private_weight = drafter.private.weight.detach().clone()

    worker = _draft_update_worker(
        default_vllm_config,
        drafter,
        start_weight_update=lambda: initialize_layerwise_reload(drafter),
        update_weights=lambda _: drafter.private.weight.weight_loader(
            drafter.private.weight, private_weight
        ),
        finish_weight_update=lambda: finalize_layerwise_reload(drafter, None),
    )
    worker.speculative_config = SimpleNamespace(
        draft_model_config=object(), prefill_context_kv_only=False
    )
    worker.model_runner = SimpleNamespace(
        get_model=lambda: target, get_draft_model=lambda: drafter
    )
    worker.reset_weights("draft")
    assert (
        compute_tensor_digests(drafter)["lm_head.weight"]
        != draft_before["lm_head.weight"]
    )
    assert compute_tensor_digests(target) == target_before

    worker.start_draft_weight_update()
    worker.update_weights({})
    worker.finish_weight_update()

    assert drafter.lm_head is draft_head
    assert compute_tensor_digests(target) == target_before
    assert compute_tensor_digests(drafter) == draft_before
    assert {name: t.data_ptr() for name, t in _tensors(draft_head).items()} == ptrs


@requires_cuda
@pytest.mark.parametrize("quantization", ["fp8_per_channel", NVFP4])
def test_draft_weight_update_loads_lm_head(
    default_vllm_config, dist_init, monkeypatch, quantization
):
    """A draft update carrying lm_head.weight loads the shared target head, as
    without quantization, and the copy is re-derived from it in place."""
    head = _target_head(monkeypatch)
    record_metadata_for_reloading(head)
    drafter = torch.nn.Module()
    draft_head = _copy(head, quantization)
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
    expected = _tensors(_copy(head, quantization))
    for name, tensor in _tensors(draft_head).items():
        assert tensor.data_ptr() == ptrs[name]
        if name != "workspace":
            assert torch.equal(tensor, expected[name]), name
    hidden = torch.randn(64, HIDDEN, device="cuda", dtype=torch.bfloat16)
    assert LogitsProcessor(VOCAB)(draft_head, hidden).isfinite().all()


@requires_cuda
def test_failed_draft_weight_update_restores_copy(
    default_vllm_config, dist_init, monkeypatch
):
    """A failed draft update ends the session with the quantized copy back in
    place; the engine's abort runs while the drafter still shares the source
    head, so it can restore that head too."""
    head = _target_head(monkeypatch)
    drafter = torch.nn.Module()
    draft_head = quantized_lm_head_copy(head, "fp8")
    drafter.lm_head = draft_head
    shared_during_abort = []

    def fail(update_info):
        raise RuntimeError("bad chunk")

    worker = _draft_update_worker(
        default_vllm_config,
        drafter,
        start_weight_update=lambda: None,
        update_weights=fail,
        abort_weight_update=lambda: shared_during_abort.append(drafter.lm_head is head),
    )
    worker.start_draft_weight_update()
    assert drafter.lm_head is head

    with pytest.raises(RuntimeError, match="bad chunk"):
        worker.update_weights({})

    assert shared_during_abort == [True]
    assert drafter.lm_head is draft_head
    assert not worker._weight_update_active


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
    drafter.lm_head = _copy(head, "nvfp4_weight_only")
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


@requires_cuda
@pytest.mark.parametrize(
    ("quantization", "min_top1"),
    [
        ("fp8_per_channel", 0.9),
        pytest.param("nvfp4_weight_only", 0.75, marks=requires_nvfp4),
    ],
)
def test_quantized_draft_head_with_fp32_target_head(
    default_vllm_config, dist_init, monkeypatch, quantization, min_top1
):
    """With an fp32 target head (`head_dtype=float32`), the drafter's quantized
    copy runs its own kernel and returns fp32 logits like the target head. The
    target's own logits still need an unquantized head."""
    head = _target_head(monkeypatch)
    target_processor = LogitsProcessor(VOCAB)
    drafter = torch.nn.Module()
    drafter.logits_processor = LogitsProcessor(VOCAB)
    for processor in (target_processor, drafter.logits_processor):
        processor.head_dtype = torch.float32
    spec = QuantizationConfigArgs(lm_head=quantization).lm_head
    draft_head = share_target_lm_head(drafter, head, spec)

    hidden = torch.randn(2048, HIDDEN, device="cuda", dtype=torch.bfloat16)
    ref = target_processor(head, hidden)
    out = drafter.logits_processor(draft_head, hidden)
    assert ref.dtype == out.dtype == torch.float32
    assert (out.argmax(-1) == ref.argmax(-1)).float().mean().item() > min_top1
    with pytest.raises(ValueError, match="unquantized"):
        target_processor(draft_head, hidden)


@requires_cuda
def test_quantized_target_head_with_fp32_head_dtype_raises(
    default_vllm_config, dist_init, monkeypatch
):
    """Only the drafter is exempt: a quantized target head cannot run in
    `head_dtype`, so it must not silently fall back to the model dtype."""
    _target_head(monkeypatch)
    spec = QuantizationConfigArgs(lm_head="fp8_per_channel").lm_head
    assert spec is not None
    head = ParallelLMHead(
        VOCAB, HIDDEN, disable_tp=True, quant_config=lm_head_quant_config(spec)
    )
    logits_processor = LogitsProcessor(VOCAB)
    logits_processor.head_dtype = torch.float32
    hidden = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="unquantized lm_head"):
        logits_processor(head, hidden)
