# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.online.lm_head import (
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
NVFP4 = pytest.param("nvfp4_weight_only", marks=requires_nvfp4)
# Forcing b12x only fails where b12x is a registered candidate. On ROCm,
# torch.cuda.is_available() is also True but the registry has no b12x entry.
requires_b12x_platform = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="b12x is CUDA-only"
)
# The automatic baseline for the fp8 copy needs per-token FP8.
requires_fp8 = pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.supports_fp8()),
    reason="needs per-token FP8 on CUDA",
)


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


def _copy(
    head: ParallelLMHead, quantization: str, linear_backend: str | None = None
) -> ParallelLMHead:
    """`quantized_lm_head_copy` with a `quantization_config.draft_lm_head`."""
    spec = QuantizationConfigArgs(lm_head=quantization).lm_head
    assert spec is not None
    return quantized_lm_head_copy(head, spec, linear_backend)


def _tensors(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return dict(module.named_parameters()) | dict(module.named_buffers())


@requires_cuda
@pytest.mark.parametrize(
    ("quantization", "max_rel_err", "min_top1"),
    [
        ("fp8_per_channel", 0.05, 0.9),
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


_FORCED_B12X = KernelConfig(linear_backend="b12x")


@requires_b12x_platform
def test_forced_linear_backend_error_names_drafter_option(
    default_vllm_config, dist_init, monkeypatch
):
    """The copy is derived at runtime, so --linear-backend (chosen for the
    checkpoint) may have no kernel for it: b12x's FP8 kernel needs static
    activation scales and only runs on SM12x. The error then names the option
    that selects the drafter's backend."""
    head = _target_head(monkeypatch)
    with (
        set_current_vllm_config(VllmConfig(kernel_config=_FORCED_B12X)),
        pytest.raises(ValueError, match="speculative_config.linear_backend"),
    ):
        _copy(head, "fp8_per_channel")


@requires_fp8
def test_drafter_linear_backend_selects_copy_kernel(
    default_vllm_config, dist_init, monkeypatch
):
    """The drafter's linear_backend replaces --linear-backend for the copy, and
    a refresh re-derives the copy with the same backend."""
    head = _target_head(monkeypatch)
    expected = _tensors(_copy(head, "fp8_per_channel"))

    drafter = torch.nn.Module()
    with set_current_vllm_config(VllmConfig(kernel_config=_FORCED_B12X)):
        drafter.lm_head = _copy(head, "fp8_per_channel", linear_backend="auto")
        for name, tensor in _tensors(drafter.lm_head).items():
            assert torch.equal(tensor, expected[name]), name
        refresh_quantized_lm_heads(drafter)
    for name, tensor in _tensors(drafter.lm_head).items():
        assert torch.equal(tensor, expected[name]), name


@requires_b12x_platform
def test_per_quant_override_applies_to_copy(
    default_vllm_config, dist_init, monkeypatch
):
    """An explicit fp8_w8a8 override takes precedence over the drafter's
    linear_backend, as it does over --linear-backend."""
    head = _target_head(monkeypatch)
    config = VllmConfig(
        kernel_config=KernelConfig(linear_backend_per_quant={"fp8_w8a8": "b12x"})
    )
    with (
        set_current_vllm_config(config),
        pytest.raises(ValueError, match=r"linear_backend_per_quant\['fp8_w8a8'\]"),
    ):
        _copy(head, "fp8_per_channel", linear_backend="auto")


@requires_b12x_platform
def test_unrelated_per_quant_override_keeps_drafter_hint(
    default_vllm_config, dist_init, monkeypatch
):
    """An entry for another quantization key is not blamed for the fp8 copy."""
    head = _target_head(monkeypatch)
    config = VllmConfig(
        kernel_config=KernelConfig(
            linear_backend="b12x",
            linear_backend_per_quant={"nvfp4_w4a16": "marlin"},
        )
    )
    with (
        set_current_vllm_config(config),
        pytest.raises(ValueError, match="Set speculative_config.linear_backend"),
    ):
        _copy(head, "fp8_per_channel")


@requires_nvfp4
def test_nvfp4_width_error_is_not_blamed_on_per_quant_entry(
    default_vllm_config, dist_init, monkeypatch
):
    """NVFP4 rejects a width not divisible by 16 before selecting a kernel, so
    a valid linear_backend_per_quant entry is not blamed for it."""
    model_config = SimpleNamespace(dtype=torch.bfloat16)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config",
        lambda: SimpleNamespace(model_config=model_config),
    )
    head = ParallelLMHead(VOCAB, HIDDEN + 8, disable_tp=True).to("cuda", torch.bfloat16)
    config = VllmConfig(
        kernel_config=KernelConfig(linear_backend_per_quant={"nvfp4_w4a16": "marlin"})
    )
    with (
        set_current_vllm_config(config),
        pytest.raises(ValueError, match="divisible by") as exc,
    ):
        _copy(head, "nvfp4_weight_only")
    assert "linear_backend_per_quant" not in str(exc.value)
