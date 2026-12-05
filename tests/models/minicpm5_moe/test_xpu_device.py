# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import builtins
from contextlib import contextmanager

import pytest
import torch

from vllm.config import (
    DeviceConfig,
    KernelConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.kernel import IrOpPriorityConfig
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.models.minicpm5_moe.xpu.specialized_decode.config import (
    SHAPES,
    configure,
    unsupported,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.minicpm5_moe import MiniCPM5MoEConfig


def _minicpm5_config(tmp_path, *, mono=False):
    model_path = tmp_path / "model"
    MiniCPM5MoEConfig(
        architectures=["MiniCPM5MoEForCausalLM"], **SHAPES
    ).save_pretrained(model_path)
    return VllmConfig(
        model_config=ModelConfig(
            model=str(model_path),
            dtype="bfloat16",
            max_model_len=2048,
            enforce_eager=True,
            quantization="fp8_per_tensor",
            skip_tokenizer_init=True,
        ),
        kernel_config=KernelConfig(
            monokernel=mono,
            ir_op_priority=IrOpPriorityConfig(
                rms_norm=["vllm_c"], fused_add_rms_norm=["vllm_c"]
            ),
        ),
    )


@pytest.mark.parametrize(
    ("arc", "eager", "rejected"),
    [(None, False, False), ("0", False, False), ("1", False, True), ("1", True, False)],
)
def test_arc_validation_requires_graph(tmp_path, monkeypatch, arc, eager, rejected):
    from vllm.config import CompilationMode, CUDAGraphMode

    config = _minicpm5_config(tmp_path, mono=True)
    config.model_config.enforce_eager = eager
    config.compilation_config.mode = CompilationMode.NONE
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    if arc is None:
        monkeypatch.delenv("CCL_SYCL_ALLREDUCE_ARC", raising=False)
    else:
        monkeypatch.setenv("CCL_SYCL_ALLREDUCE_ARC", arc)
    reasons = unsupported(config)
    assert any("CCL_SYCL_ALLREDUCE_ARC=0" in reason for reason in reasons) is rejected


@contextmanager
def _cpu_model_parallel(config, tmp_path):
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            backend="gloo",
            distributed_init_method=(tmp_path / "rendezvous").as_uri(),
        )
        initialize_model_parallel(1, 1)
        try:
            yield
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def test_non_battlemage_rejects_mono_before_provider_import(tmp_path, monkeypatch):
    config = _minicpm5_config(tmp_path, mono=True)
    with _cpu_model_parallel(config, tmp_path):
        monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
        monkeypatch.setattr(torch.xpu, "current_device", lambda: 4)
        queried = []

        def is_bmg(index):
            queried.append(index)
            return False

        monkeypatch.setattr(torch.ops._xpu_C, "is_bmg", is_bmg, raising=False)
        import_module = builtins.__import__

        def reject_provider(name, *args, **kwargs):
            if name == "vllm_xpu_kernels.minicpm5_mono":
                raise AssertionError("Mono provider imported before XPU qualification")
            return import_module(name, *args, **kwargs)

        with monkeypatch.context() as refusing_import:
            refusing_import.setattr(builtins, "__import__", reject_provider)
            with pytest.raises(ValueError, match="requires a Battlemage"):
                configure(config)
            config.kernel_config.monokernel = False
            config.additional_config = {}
            assert configure(config) is None
        assert queried == [4]


@pytest.mark.parametrize("is_checkpoint_format", [False, True])
@pytest.mark.parametrize("mode", ["mono", "ordinary"])
def test_mini_mono_rejects_weight_reload_before_mutation(
    tmp_path, mode, is_checkpoint_format
):
    from vllm.model_executor.model_loader.reload.inplace import reload_weights
    from vllm.model_executor.model_loader.reload.layerwise import (
        record_metadata_for_reloading,
    )
    from vllm.models.minicpm5_moe.xpu.model import MiniCPM5MoEForCausalLM

    config = _minicpm5_config(tmp_path, mono=mode == "mono")
    config.device_config = DeviceConfig(device="cpu")
    # Use one real parameter to exercise the loader and the model's validator.
    model = MiniCPM5MoEForCausalLM.__new__(MiniCPM5MoEForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = torch.nn.Linear(1, 1, bias=False)
    record_metadata_for_reloading(model)
    if mode == "mono":
        model.model.specialized_decode = object()
    previous = model.model.weight.detach().clone()
    read = False

    def checkpoint():
        nonlocal read
        read = True
        yield "model.weight", previous + 1

    with torch.inference_mode():
        if mode == "mono":
            with pytest.raises(NotImplementedError, match="MiniCPM5 XPU mono"):
                reload_weights(config, model, checkpoint(), None, is_checkpoint_format)
            assert not read
            torch.testing.assert_close(model.model.weight, previous, atol=0, rtol=0)

            original_path = config.model_config.model
            with pytest.raises(NotImplementedError, match="MiniCPM5 XPU mono"):
                reload_weights(config, model, None, "other", is_checkpoint_format)
            assert config.model_config.model == original_path
        else:
            reload_weights(config, model, checkpoint(), None, is_checkpoint_format)
            assert read
            torch.testing.assert_close(model.model.weight, previous + 1, atol=0, rtol=0)
