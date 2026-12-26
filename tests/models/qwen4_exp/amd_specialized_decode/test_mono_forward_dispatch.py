# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which steps `Qwen4ExpModel.mono_forward` hands to the --monokernel launches."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.models.qwen4_exp.amd.model import Qwen4ExpModel


def _model():
    mono = MagicMock()
    mono.plan.return_value = "step"
    mono.forward.return_value = torch.ones(4, 8)
    mono.capture_warmup.return_value = False
    return SimpleNamespace(mono=mono)


def _call(model, input_ids, inputs_embeds=None, intermediate_tensors=None):
    return Qwen4ExpModel.mono_forward(
        model,
        input_ids,
        torch.arange(4),
        intermediate_tensors,
        inputs_embeds,
        None,
        None,
    )


def test_takes_step_with_vision_encoder_inputs_embeds():
    """The multimodal runner passes `inputs_embeds` with the token ids on
    every step; the launches embed the ids themselves and must still run."""
    model = _model()
    ids = torch.arange(4)
    out = _call(model, ids, inputs_embeds=torch.zeros(4, 8))
    assert out is model.mono.forward.return_value
    assert model.mono.forward.call_args.args[1] is ids


@pytest.mark.parametrize(
    "input_ids, intermediate_tensors",
    [(None, None), (torch.arange(4), object())],
    ids=["no-token-ids", "pp-intermediate"],
)
def test_declines(input_ids, intermediate_tensors):
    model = _model()
    out = _call(
        model,
        input_ids,
        inputs_embeds=torch.zeros(4, 8),
        intermediate_tensors=intermediate_tensors,
    )
    assert out is None
    model.mono.forward.assert_not_called()


def _vllm_config() -> SimpleNamespace:
    """A deployment `runtime.unsupported` accepts: TP1, MTP with 3 draft tokens,
    the Qwen4-35B-A3B shapes."""
    from vllm.models.qwen4_exp.amd.specialized_decode.mono import config as C

    text = SimpleNamespace(
        hidden_size=C.HIDDEN, hc_count=C.HC, hc_lowrank=C.HC_LOWRANK,
        linear_num_value_heads=C.GDN_HV, linear_num_key_heads=C.GDN_HK,
        linear_key_head_dim=C.GDN_DK, linear_value_head_dim=C.GDN_DV,
        linear_conv_kernel_dim=C.GDN_CONV_K, num_experts=C.N_EXPERTS,
        num_experts_per_tok=C.TOPK, moe_intermediate_size=C.MOE_INTER,
        shared_expert_intermediate_size=C.MOE_INTER, output_gate_type="sigmoid",
    )  # fmt: skip
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
        ),
        model_config=SimpleNamespace(hf_text_config=text, dtype=torch.bfloat16),
        cache_config=SimpleNamespace(),
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=3),
    )


_GPU_ONLY = "(gfx950, or an MI300X, only)"


@pytest.mark.parametrize(
    "cdna, name, target, want",
    [
        (4, None, "gfx950", None),
        (3, "AMD_Instinct_MI300X", "gfx942", None),
        (3, "AMD_Instinct_MI325X", "gfx942", f"AMD_Instinct_MI325X {_GPU_ONLY}"),
        (3, "AMD_Instinct_MI300X_HF", "gfx942", f"MI300X_HF {_GPU_ONLY}"),
        (3, "AMD_Instinct_MI308X", "gfx942", f"MI308X {_GPU_ONLY}"),
        (3, RuntimeError("amdsmi"), "gfx942", f"unknown device {_GPU_ONLY}"),
        (2, "AMD_Instinct_MI250X", "gfx90a", f"MI250X {_GPU_ONLY}"),
        (3, "AMD_Instinct_MI300X", "gfx950", "FlyDSL compiles for gfx950, GPU 0 is"),
        (4, None, "gfx942", "FlyDSL compiles for gfx942, GPU 0 is gfx950"),
    ],
)
def test_unsupported_gpu_and_flydsl_target(monkeypatch, cdna, name, target, want):
    """`runtime.unsupported` gives no reason on gfx950 and on an MI300X (the gfx942
    GPU the launches were validated on), the GPU reason for the other gfx942 GPUs
    (also when the device name cannot be read) and the FlyDSL reason when FlyDSL
    compiles for another architecture. The platform's answers are replaced; gfx950
    does not ask for the device name."""
    pytest.importorskip("flydsl")
    from vllm.models.qwen4_exp.amd.specialized_decode import runtime
    from vllm.platforms import current_platform, rocm

    try:  # imported under the host's own target, then its answer is replaced
        from vllm.models.qwen4_exp.amd.specialized_decode.mono.common import arch
    except RuntimeError:
        pytest.skip("FlyDSL finds no ROCm GPU here and FLYDSL_GPU_ARCH is not set")

    name_reads = []

    def device_name(device_id=0):
        name_reads.append(device_id)
        if isinstance(name, Exception):
            raise name
        return name

    gcn = {4: "gfx950", 3: "gfx942", 2: "gfx90a"}[cdna] + ":sramecc+:xnack-"
    props = SimpleNamespace(gcnArchName=gcn, multi_processor_count=304)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True, raising=False)
    monkeypatch.setattr(current_platform, "get_device_name", device_name, raising=False)
    monkeypatch.setattr(rocm, "get_cdna_version", lambda: cdna)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.setattr(arch, "target_arch", lambda: target)
    reasons = runtime.unsupported(_vllm_config())
    if cdna == 4:
        assert name_reads == [], "gfx950 must not need the device name"
    if want is None:
        assert reasons == []
    else:
        assert len(reasons) == 1 and want in reasons[0], reasons
