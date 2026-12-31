# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the gfx115x symmetric int4 Triton MoE experts.

Run `pytest tests/kernels/moe/test_gfx115x_int4_moe.py`.
"""

import pytest
import torch

import vllm.model_executor.layers.fused_moe.experts.gfx115x_int4_moe as gfx115x_module
import vllm.model_executor.layers.fused_moe.experts.triton_moe as triton_moe_module
import vllm.model_executor.layers.fused_moe.fused_moe as fused_moe_module
from tests.kernels.moe.utils import make_dummy_moe_config, modular_triton_fused_moe
from tests.kernels.utils import torch_moe
from vllm.model_executor.layers.fused_moe import MoEActivation, fused_topk
from vllm.model_executor.layers.fused_moe.config import int4_w4a16_moe_quant_config
from vllm.model_executor.layers.fused_moe.experts.gfx115x_int4_moe import (
    Gfx115xInt4Experts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonWNA16Experts,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    quantize_weights,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.triton_utils import tl

GROUP_SIZE = 128

pytestmark = pytest.mark.skipif(
    not Gfx115xInt4Experts._supports_current_device(),
    reason="Gfx115xInt4Experts runs on ROCm gfx115x only",
)


def _quantize_experts(w: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """[E, N, K] -> (dequantized reference, uint8 [E, N, K // 2], scales
    [E, N, K // GROUP_SIZE]), symmetric uint4b8."""
    ref = torch.empty_like(w)
    qweight = torch.empty(
        (w.size(0), w.size(1), w.size(2) // 2), device=w.device, dtype=torch.uint8
    )
    scales = torch.empty(
        (w.size(0), w.size(1), w.size(2) // GROUP_SIZE), device=w.device, dtype=w.dtype
    )
    for e in range(w.size(0)):
        weight, q, s, _ = quantize_weights(
            w[e].T, scalar_types.uint4b8, GROUP_SIZE, False, False
        )
        q = q.T.contiguous().to(torch.uint8)
        ref[e] = weight.T
        qweight[e] = q[:, 1::2] * 16 + q[:, ::2]
        scales[e] = s.T
    return ref, qweight, scales


@pytest.fixture(scope="module")
def qwen35_a3b_experts():
    """Routed experts with the Qwen3.5-35B-A3B shapes: E=256, hidden 2048,
    expert intermediate 512, group 128."""
    torch.manual_seed(0)
    e, n, k = 256, 512, 2048
    dev = current_platform.device_type
    w1 = torch.randn((e, 2 * n, k), device=dev, dtype=torch.bfloat16) / 10
    w2 = torch.randn((e, k, n), device=dev, dtype=torch.bfloat16) / 10
    w1_ref, w1_q, w1_s = _quantize_experts(w1)
    w2_ref, w2_q, w2_s = _quantize_experts(w2)
    return w1_ref, w2_ref, w1_q, w2_q, w1_s, w2_s


def _record_launches(monkeypatch) -> list[str]:
    """Spy on the gfx115x and generic kernels. A gfx115x launch is recorded
    as "decode" (1 wave per program) or "batch" (2 waves)."""
    launches: list[str] = []

    def spy(module, name, label):
        kernel = getattr(module, name)

        class Spy:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    launches.append(label(kwargs))
                    return kernel[grid](*args, **kwargs)

                return launch

        monkeypatch.setattr(module, name, Spy())

    spy(
        gfx115x_module,
        "fused_moe_kernel_gptq_int4",
        lambda kw: "decode" if kw["num_warps"] == 1 else "batch",
    )
    spy(fused_moe_module, "fused_moe_kernel_gptq_awq", lambda kw: "generic")
    return launches


# m: routed rows m * topk; the decode configuration takes up to 32 * E = 8192
# rows (m <= 1024 at topk 8), the batch configuration the rest. m = 33 and 64
# give BLOCK_SIZE_M 32 and 64, where the K=512 GEMM uses one program per
# sub-block.
@pytest.mark.parametrize(
    "m,kernel",
    [
        (1, "decode"),
        (3, "decode"),
        (16, "decode"),
        (33, "decode"),
        (64, "decode"),
        (512, "decode"),
        (1100, "batch"),
        (2048, "batch"),
    ],
)
@pytest.mark.parametrize("ep_size", [1, 2])
def test_gfx115x_int4_moe(
    m: int,
    kernel: str,
    ep_size: int,
    qwen35_a3b_experts,
    monkeypatch,
    workspace_init,
    default_vllm_config,
):
    w1_ref, w2_ref, w1_q, w2_q, w1_s, w2_s = qwen35_a3b_experts
    e, topk, k = w1_q.size(0), 8, w1_q.size(2) * 2
    dev = w1_q.device
    a = torch.randn((m, k), device=dev, dtype=torch.bfloat16) / 10
    score = torch.randn((m, e), device=dev, dtype=torch.bfloat16)

    expert_map = None
    if ep_size > 1:
        # Every other expert is local: the rest take the zero-output path.
        local = torch.arange(0, e, ep_size, device=dev)
        expert_map = torch.full((e,), -1, device=dev, dtype=torch.int32)
        expert_map[local] = torch.arange(local.numel(), device=dev, dtype=torch.int32)
        w1_ref, w2_ref = w1_ref[local], w2_ref[local]
        w1_q, w2_q, w1_s, w2_s = w1_q[local], w2_q[local], w1_s[local], w2_s[local]

    quant_config = int4_w4a16_moe_quant_config(
        w1_scale=w1_s, w2_scale=w2_s, w1_zp=None, w2_zp=None, block_shape=[0, 128]
    )
    topk_weights, topk_ids, _ = fused_topk(a, score.float(), topk, False)

    def run(experts_cls) -> torch.Tensor:
        moe_fn = modular_triton_fused_moe(
            make_dummy_moe_config(), quant_config, experts_cls=experts_cls
        )
        return moe_fn.apply(
            a,
            w1_q,
            w2_q,
            topk_weights,
            topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=expert_map,
            apply_router_weight_on_input=False,
        )

    launches = _record_launches(monkeypatch)
    out = run(Gfx115xInt4Experts)
    assert launches == [kernel] * 2

    launches.clear()
    generic_out = run(TritonWNA16Experts)
    assert launches == ["generic"] * 2

    ref_out = torch_moe(
        a, w1_ref, w2_ref, score, topk, global_num_experts=e, expert_map=expert_map
    )
    # Same products as the generic kernel, summed in another order.
    torch.testing.assert_close(out, generic_out, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=0)


def _gemm_args(**overrides) -> dict:
    e, n, k = 4, 128, 256
    args = dict(
        A=torch.empty((16, k), dtype=torch.bfloat16),
        B=torch.empty((e, n, k // 2), dtype=torch.uint8),
        C=torch.empty((16, 1, n), dtype=torch.bfloat16),
        B_scale=torch.empty((e, n, k // GROUP_SIZE), dtype=torch.bfloat16),
        B_zp=None,
        topk_weights=None,
        sorted_token_ids=torch.zeros(64, dtype=torch.int32),
        expert_ids=torch.zeros(4, dtype=torch.int32),
        num_tokens_post_padded=torch.ones(1, dtype=torch.int32),
        mul_routed_weight=False,
        top_k=1,
        config={"BLOCK_SIZE_M": 16},
        compute_type=tl.bfloat16,
    )
    args.update(overrides)
    return args


@pytest.mark.parametrize(
    "overrides,reason",
    [
        pytest.param({}, None, id="covered"),
        pytest.param(
            {"B_zp": torch.empty((4, 64, 2), dtype=torch.uint8)},
            "zero points",
            id="zero_points",
        ),
        pytest.param(
            {"A": torch.empty((16, 256), dtype=torch.float16)},
            "activations and output must be bfloat16",
            id="a_fp16",
        ),
        pytest.param({"group_size": 64}, "group size 64", id="group_64"),
        pytest.param(
            {"B": torch.empty((4, 120, 128), dtype=torch.uint8)}, "N=120", id="n_120"
        ),
        pytest.param(
            {"C": torch.empty((16, 2, 128), dtype=torch.bfloat16)[:, :1, :]},
            "output is not laid out",
            id="c_padded",
        ),
        pytest.param(
            {"C": torch.empty((16, 128), dtype=torch.bfloat16)},
            "output is not laid out",
            id="c_2d",
        ),
        pytest.param(
            {"C": torch.empty((16, 1, 128), dtype=torch.float16)},
            "activations and output must be bfloat16",
            id="c_fp16",
        ),
        pytest.param(
            {"compute_type": tl.float16}, "compute type", id="compute_type_fp16"
        ),
        pytest.param(
            {"mul_routed_weight": True, "topk_weights": None},
            "routed weights",
            id="routed_weights_missing",
        ),
        pytest.param(
            {
                "mul_routed_weight": True,
                "topk_weights": torch.empty(32, dtype=torch.float32)[::2],
            },
            "routed weights",
            id="routed_weights_strided",
        ),
        # Few elements, but the strides address more than 2**31 of them.
        pytest.param(
            {
                "A": torch.empty_strided(
                    (16, 256), (2**28, 1), dtype=torch.bfloat16, device="meta"
                )
            },
            "2**31",
            id="a_extent",
        ),
        pytest.param(
            {
                "B": torch.empty_strided(
                    (4, 128, 128), (2**20, 2**30, 1), dtype=torch.uint8, device="meta"
                )
            },
            "2**31",
            id="b_extent",
        ),
    ],
)
def test_gfx115x_int4_moe_falls_back(overrides, reason, monkeypatch):
    """GEMMs the kernel does not cover run on the generic kernel, and the reason
    is logged."""
    launches, messages = [], []

    class FakeKernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append("gfx115x")

    monkeypatch.setattr(gfx115x_module, "fused_moe_kernel_gptq_int4", FakeKernel())
    monkeypatch.setattr(
        triton_moe_module,
        "invoke_fused_moe_wna16_triton_kernel",
        lambda *args, **kwargs: launches.append("generic"),
    )
    monkeypatch.setattr(
        gfx115x_module.logger,
        "info_once",
        lambda msg, *args: messages.append(msg % args),
    )
    overrides = dict(overrides)
    group_size = overrides.pop("group_size", GROUP_SIZE)
    args = _gemm_args(**overrides)
    experts = Gfx115xInt4Experts(
        make_dummy_moe_config(),
        int4_w4a16_moe_quant_config(
            w1_scale=args["B_scale"],
            w2_scale=args["B_scale"],
            w1_zp=None,
            w2_zp=None,
            block_shape=[0, group_size],
        ),
    )
    experts._invoke_gemm(**args)
    if reason is None:
        assert launches == ["gfx115x"] and not messages
    else:
        assert launches == ["generic"]
        assert len(messages) == 1 and reason in messages[0]
