# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoE LoRA on the Humming indexed experts (`HummingIndexedExperts`) against a
float64 reference, with the real punica MoE LoRA kernels and every other token
on the adapter.

The w2 LoRA must read the unquantized activation, whether Humming quantizes the
w2 input (W8A8 INT8) or not (weight-only FP8), and its delta must be weighted
once by the router.
"""

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.config import VllmConfig
from vllm.config.lora import LoRAConfig
from vllm.forward_context import set_forward_context
from vllm.lora.layers import LoRAMapping
from vllm.lora.punica_wrapper import get_punica_wrapper
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming
from vllm.utils.torch_utils import set_random_seed

pytestmark = [
    pytest.mark.skipif(
        not current_platform.is_cuda() or not has_humming(),
        reason="Requires CUDA and the humming package",
    ),
    pytest.mark.skip_global_cleanup,
]

E, N, K, T, TOPK, RANK = 16, 256, 512, 96, 4, 8
LOCAL_E = 8  # With expert parallelism, half of the experts are local.
LORA_IDS = [1 if t % 2 == 0 else 0 for t in range(T)]


def _local_experts(
    topk_ids: torch.Tensor, expert_map: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    local = topk_ids.long()
    if expert_map is not None:
        local = expert_map.long()[local]
    return local.clamp(min=0), local >= 0


def _make_experts(fmt: str, activation: MoEActivation, num_local_experts: int):
    """Humming indexed experts with FP8 per-tensor (weight-only) or INT8
    per-channel (W8A8) weights, and the float64 dequantized weights."""
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.quantization.utils import humming as humming_utils
    from vllm.utils import humming

    has_bias = activation == MoEActivation.SWIGLUOAI
    moe_config = make_dummy_moe_config(
        num_experts=E,
        num_local_experts=num_local_experts,
        experts_per_token=TOPK,
        hidden_dim=K,
        intermediate_size=N,
        activation=activation,
    )
    moe_config.has_bias = has_bias
    layer = torch.nn.Module()
    layer.moe_config = moe_config
    layer.params_dtype = torch.bfloat16

    if fmt == "fp8":
        weight_schema = humming.Fp8WeightSchema()
        a_dtype = humming.dtypes.bfloat16
    else:
        weight_schema = humming.CompressedTensorsWeightSchema(
            format="int-quantized", type="int", num_bits=8, strategy="channel"
        )
        a_dtype = humming.dtypes.int8
    reference: dict = {}
    for sublayer, shape_n, shape_k, stacks in (("w13", 2 * N, K, 2), ("w2", K, N, 1)):
        attrs = weight_schema.get_tensors_attrs(
            shape_n=shape_n,
            shape_k=shape_k,
            param_dtype=layer.params_dtype,
            num_experts=num_local_experts,
            has_bias=has_bias,
            stack_size=stacks,
        )
        shape, scale_shape = attrs["weight"]["shape"], attrs["weight_scale"]["shape"]
        if fmt == "fp8":
            weight = torch.randn(shape, device="cuda").to(torch.float8_e4m3fn)
            # One scale per expert, repeated per stack: the gate/up rows share
            # it whatever their order (interleaved for gpt-oss).
            per_expert = torch.rand(num_local_experts, 1, device="cuda") + 1
            per_expert = per_expert / shape_k**0.5
            scale = per_expert.expand(-1, stacks).reshape(scale_shape)
            reference[sublayer] = weight.double() * per_expert.double()[..., None]
        else:
            weight = torch.randint(-127, 128, shape, dtype=torch.int8, device="cuda")
            scale = (torch.rand(scale_shape, device="cuda") + 1) / (73 * shape_k**0.5)
            scale = scale.to(attrs["weight_scale"]["dtype"])
            reference[sublayer] = weight.double() * scale.double()
        tensors = {"weight": weight, "weight_scale": scale}
        if has_bias:
            bias = torch.randn(attrs["bias"]["shape"], device="cuda") / 4
            tensors["bias"] = bias.to(attrs["bias"]["dtype"])
            reference[f"{sublayer}_bias"] = tensors["bias"].double()
        for name, tensor in tensors.items():
            layer.register_parameter(
                f"{sublayer}_{name}",
                torch.nn.Parameter(tensor.clone(), requires_grad=False),
            )

    humming_utils.convert_to_humming_moe_kernel_format(
        layer,
        weight_schema=weight_schema,
        input_schema=humming.HummingInputSchema(a_dtype=a_dtype),
    )
    layer.local_num_experts = num_local_experts
    layer.global_num_experts = E
    layer.hidden_size = K
    layer.intermediate_size_per_partition = N
    experts = HummingIndexedExperts(
        moe_config=moe_config,
        quant_config=humming_utils.get_humming_moe_quant_config(layer),
    )
    # Humming runs INT8 activations unquantized on some devices (e.g. SM100).
    input_modes = [c.input_quant_mode for c in experts.humming_configs.values()]
    reference["quantized_input"] = input_modes[0].should_quantize
    assert all(m.should_quantize == input_modes[0].should_quantize for m in input_modes)
    return experts, layer, reference


def _make_lora(num_local_experts: int):
    def rand(*shape, fan_in):
        return (torch.randn(*shape, device="cuda") / fan_in**0.5).to(torch.bfloat16)

    w13_a = tuple(rand(1, num_local_experts, RANK, K, fan_in=K) for _ in range(2))
    w13_b = tuple(rand(1, num_local_experts, N, RANK, fan_in=RANK) for _ in range(2))
    w2_a = (rand(1, num_local_experts, RANK, N, fan_in=N),)
    w2_b = (rand(1, num_local_experts, K, RANK, fan_in=RANK),)
    return w13_a, w13_b, w2_a, w2_b


def _make_context(lora, num_local_experts: int) -> MoELoRAContext:
    punica = get_punica_wrapper(
        T, 1, "cuda", lora_config=LoRAConfig(max_loras=1, max_lora_rank=RANK)
    )
    punica.update_metadata(LoRAMapping(LORA_IDS, [1], is_prefill=True), [1], 1, 128)
    w13_a, w13_b, w2_a, w2_b = lora
    return MoELoRAContext(
        w13_lora_a_stacked=w13_a,
        w13_lora_b_stacked=w13_b,
        w2_lora_a_stacked=w2_a,
        w2_lora_b_stacked=w2_b,
        adapter_enabled=torch.ones(2, dtype=torch.int32, device="cuda"),
        max_loras=1,
        top_k=TOPK,
        w13_num_slices=2,
        fully_sharded=False,
        tp_rank=0,
        tp_size=1,
        local_num_experts=num_local_experts,
        punica_wrapper=punica,
        use_tuned_config=False,
    )


def _make_inputs(num_local_experts: int):
    x = torch.randn(T, K, device="cuda").to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device="cuda")[:TOPK] for _ in range(T)])
    weights = torch.rand(T, TOPK, device="cuda") + 0.1
    expert_map = None
    if num_local_experts < E:
        expert_map = torch.full((E,), -1, dtype=torch.int32, device="cuda")
        local = torch.randperm(E, device="cuda")[:num_local_experts]
        expert_map[local] = torch.arange(
            num_local_experts, dtype=torch.int32, device="cuda"
        )
    return x, ids.to(torch.int32), weights, expert_map


def _activate(h: torch.Tensor, activation: MoEActivation) -> torch.Tensor:
    if activation == MoEActivation.SWIGLUOAI:
        gate = h[..., 0::2].clamp(max=7.0)
        up = h[..., 1::2].clamp(-7.0, 7.0)
        return gate * torch.sigmoid(1.702 * gate) * (up + 1)
    return torch.nn.functional.silu(h[..., :N]) * h[..., N:]


def _lora_delta(x, lora_a, lora_b, local):
    """`x @ A[e].T @ B[e].T` per routed slot; `x` is `(T, K)` or `(T, TOPK, K)`."""
    x = x.unsqueeze(1).expand(-1, TOPK, -1) if x.dim() == 2 else x
    shrunk = torch.einsum("tjk,tjrk->tjr", x, lora_a[0].double()[local])
    return torch.einsum("tjr,tjnr->tjn", shrunk, lora_b[0].double()[local])


def _quantize_per_token(x: torch.Tensor) -> torch.Tensor:
    """Symmetric dynamic per-token INT8 quantize-dequantize."""
    scale = x.abs().amax(dim=-1, keepdim=True) / 127
    return (x / scale).round().clamp(-127, 127) * scale


def _reference(reference, activation, x, ids, weights, expert_map, lora=None):
    """Float64 MoE; the tokens with LoRA id 1 in `LORA_IDS` use the adapter.
    If Humming quantizes the GEMM inputs, it does so per token; the LoRA inputs
    are never quantized."""
    local, valid = _local_experts(ids, expert_map)
    on = torch.tensor(LORA_IDS, device=x.device, dtype=torch.float64)[:, None, None]
    gemm_input = _quantize_per_token if reference["quantized_input"] else lambda t: t
    x = x.double()
    h = torch.einsum("tk,tjnk->tjn", gemm_input(x), reference["w13"][local])
    if "w13_bias" in reference:
        h = h + reference["w13_bias"][local]
    if lora is not None:
        w13_a, w13_b, w2_a, w2_b = lora
        gate, up = (on * _lora_delta(x, a, b, local) for a, b in zip(w13_a, w13_b))
        if activation == MoEActivation.SWIGLUOAI:
            h[..., 0::2] += gate
            h[..., 1::2] += up
        else:
            h = h + torch.cat([gate, up], dim=-1)
    act = _activate(h, activation)
    out = torch.einsum("tjn,tjkn->tjk", gemm_input(act), reference["w2"][local])
    if "w2_bias" in reference:
        out = out + reference["w2_bias"][local]
    if lora is not None:
        out = out + on * _lora_delta(act, w2_a[0], w2_b[0], local)
    return (out * (weights.double() * valid)[..., None]).sum(1)


def _run(experts, layer, activation, x, ids, weights, expert_map):
    _, _, n, k, _ = experts.moe_problem_size(x, layer.w13_weight, layer.w2_weight, ids)
    workspace13_shape, workspace2_shape, _ = experts.workspace_shapes(
        M=T,
        N=n,
        K=k,
        topk=TOPK,
        global_num_experts=E,
        local_num_experts=layer.local_num_experts,
        expert_tokens_meta=None,
        activation=activation,
    )
    output = torch.full((T, K), torch.nan, dtype=torch.bfloat16, device="cuda")
    with set_forward_context(None, VllmConfig(), num_tokens=T):
        experts.apply(
            output=output,
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=weights,
            topk_ids=ids,
            activation=activation,
            global_num_experts=E,
            expert_map=expert_map,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.empty(workspace13_shape, dtype=x.dtype, device="cuda"),
            workspace2=torch.empty(workspace2_shape, dtype=x.dtype, device="cuda"),
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
    return output


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.double(), expected.double()
    return float((actual - expected).norm() / expected.norm())


@pytest.mark.parametrize("num_local_experts", [E, LOCAL_E], ids=["no_ep", "ep"])
@pytest.mark.parametrize(
    ("fmt", "activation"),
    [
        ("fp8", MoEActivation.SILU),
        ("fp8", MoEActivation.SWIGLUOAI),
        ("int8", MoEActivation.SILU),
    ],
)
@torch.inference_mode()
def test_lora_matches_reference(
    fmt: str, activation: MoEActivation, num_local_experts: int
):
    set_random_seed(0)
    experts, layer, reference = _make_experts(fmt, activation, num_local_experts)
    x, ids, weights, expert_map = _make_inputs(num_local_experts)
    lora = _make_lora(num_local_experts)
    ref_out = _reference(reference, activation, x, ids, weights, expert_map, lora)
    ref_base = _reference(reference, activation, x, ids, weights, expert_map)
    # The deltas have to matter for the placement check to mean anything.
    assert _rel_err(ref_out[0::2], ref_base[0::2]) > 0.3

    experts.set_lora_context(_make_context(lora, num_local_experts))
    out = _run(experts, layer, activation, x, ids, weights, expert_map)
    assert _rel_err(out[0::2], ref_out[0::2]) < 0.02
    assert _rel_err(out[1::2], ref_base[1::2]) < 0.02
