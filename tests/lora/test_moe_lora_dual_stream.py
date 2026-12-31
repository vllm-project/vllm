# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoE LoRA dual stream: experts that fork LoRA onto the aux stream must return
what they return when LoRA runs inline, whichever stream lags behind.
"""

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from tests.lora.test_humming_lora_moe import (
    LOCAL_E,
    TOPK,
    E,
    K,
    N,
    _make_context,
    _make_inputs,
    _make_lora,
    _reference,
    _rel_err,
    _run,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_triton_kernels
from vllm.utils.torch_utils import set_random_seed

pytestmark = [
    pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA"),
    pytest.mark.skip_global_cleanup,
]


def _make_experts(backend: str, activation: MoEActivation, num_local_experts: int):
    """The experts, a layer holding their weights, and the float64 weights."""
    w13 = torch.randn(num_local_experts, 2 * N, K, device="cuda") / K**0.5
    w2 = torch.randn(num_local_experts, K, N, device="cuda") / N**0.5
    w13, w2 = w13.bfloat16(), w2.bfloat16()
    quant_config = FusedMoEQuantConfig.make()
    if backend == "triton":
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
            TritonExperts as experts_cls,
        )

        weights = w13, w2
    elif backend == "gpt_oss":
        if not has_triton_kernels():
            pytest.skip("Requires triton_kernels")
        from vllm.model_executor.layers.fused_moe.experts import (
            gpt_oss_triton_kernels_moe as gpt_oss,
        )

        experts_cls = gpt_oss.UnfusedOAITritonExperts
        if gpt_oss.triton_kernels_version == "3.8":
            pytest.skip("LoRA always runs inline with triton_kernels 3.8")
        weights = tuple(w.transpose(1, 2).contiguous() for w in (w13, w2))
    else:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            MarlinExperts as experts_cls,
        )
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
            marlin_quant_fp8_torch,
        )

        def quantize(w):
            refs, packed, scales = zip(*(marlin_quant_fp8_torch(e, -1) for e in w))
            return torch.stack(refs).mT, torch.stack(packed), torch.stack(scales)

        w13, w13_packed, w13_scale = quantize(w13)
        w2, w2_packed, w2_scale = quantize(w2)
        weights = w13_packed, w2_packed
        quant_config = FusedMoEQuantConfig.make(
            w1_scale=w13_scale, w2_scale=w2_scale, weight_dtype=torch.float8_e4m3fn
        )
    if not experts_cls._supports_current_device():
        pytest.skip(f"{experts_cls.__name__} does not support this device")

    moe_config = make_dummy_moe_config(
        num_experts=E,
        num_local_experts=num_local_experts,
        experts_per_token=TOPK,
        hidden_dim=K,
        intermediate_size=N,
        activation=activation,
    )
    layer = torch.nn.Module()
    layer.local_num_experts = num_local_experts
    layer.w13_weight, layer.w2_weight = weights
    reference = {"quantized_input": False, "w13": w13.double(), "w2": w2.double()}
    return experts_cls(moe_config, quant_config), layer, reference


def _stall() -> None:
    """Keep the current stream busy for longer than `apply()` takes to enqueue."""
    a = torch.ones(8192, 8192, device="cuda")
    for _ in range(16):
        a = a @ a


class _StallingEvent(torch.cuda.Event):
    """Delays the stream that waits on it: aux at a fork, main at a join."""

    def wait(self, stream=None) -> None:
        super().wait(stream)
        _stall()


@pytest.mark.parametrize("num_local_experts", [E, LOCAL_E], ids=["no_ep", "ep"])
@pytest.mark.parametrize(
    ("backend", "activation"),
    [
        ("triton", MoEActivation.SILU),
        ("marlin", MoEActivation.SILU),
        ("gpt_oss", MoEActivation.SWIGLUOAI),
    ],
)
@torch.inference_mode()
def test_dual_stream_matches_inline(
    backend: str, activation: MoEActivation, num_local_experts: int
):
    set_random_seed(0)
    experts, layer, reference = _make_experts(backend, activation, num_local_experts)
    x, ids, weights, expert_map = _make_inputs(num_local_experts)
    lora = _make_lora(num_local_experts)
    ref_out = _reference(reference, activation, x, ids, weights, expert_map, lora)
    ctx = _make_context(lora, num_local_experts)

    def run(x):
        return _run(experts, layer, activation, x, ids, weights, expert_map)

    base = run(x)
    experts.set_lora_context(ctx)
    inline = run(x)
    assert _rel_err(base, ref_out) > 0.3
    assert _rel_err(inline, ref_out) < 0.02

    ctx.aux_stream = torch.cuda.Stream()
    ctx.events = tuple(torch.cuda.Event() for _ in range(4))
    # Also compiles the kernels, so that the stalls below outlast `apply()`.
    torch.testing.assert_close(run(x), inline, rtol=0, atol=0)
    # Event handles are created on first record.
    assert all(event.cuda_event for event in ctx.events), "LoRA was not forked"

    # The main stream lags: the forks must wait for their inputs.
    ctx.events = tuple(cls() for cls in (torch.cuda.Event, _StallingEvent) * 2)
    late_x = torch.zeros_like(x)
    torch.accelerator.synchronize()
    _stall()
    late_x.copy_(x)
    out = run(late_x)
    assert not torch.cuda.current_stream().query(), "The stall was too short"
    torch.testing.assert_close(out, inline, rtol=0, atol=0)

    # The aux stream lags: the joins must wait for the deltas.
    ctx.events = tuple(cls() for cls in (_StallingEvent, torch.cuda.Event) * 2)
    out = run(x)
    assert not ctx.aux_stream.query(), "The stall was too short"
    torch.testing.assert_close(out, inline, rtol=0, atol=0)
