# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch

from vllm.model_executor.warmup.triton_moe_warmup import _warmup_expert_gemms

_HIDDEN_SIZE = 8
_INTERMEDIATE_SIZE = 16
_NUM_EXPERTS = 4
_TOP_K = 2
_MAX_TOKENS = 8


def _fp8_quantize(hidden_states, *args, **kwargs):
    scale = torch.ones(
        (hidden_states.shape[0], 1),
        dtype=torch.float32,
        device=hidden_states.device,
    )
    return hidden_states.to(torch.float8_e4m3fn), scale


def _workspace_shapes(m, n, k, topk, *args, **kwargs):
    return (m, topk, k), (m, topk, max(n, k)), (m, k)


def _make_layer() -> SimpleNamespace:
    return SimpleNamespace(
        w13_weight=torch.zeros(
            (_NUM_EXPERTS, 2 * _INTERMEDIATE_SIZE, _HIDDEN_SIZE),
            dtype=torch.bfloat16,
        ),
        w2_weight=torch.zeros(
            (_NUM_EXPERTS, _HIDDEN_SIZE, _INTERMEDIATE_SIZE),
            dtype=torch.bfloat16,
        ),
        top_k=_TOP_K,
        params_dtype=torch.bfloat16,
        global_num_experts=_NUM_EXPERTS,
        local_num_experts=_NUM_EXPERTS,
        expert_map=None,
        activation="silu",
    )


def _make_experts(*, apply, lora_context) -> SimpleNamespace:
    return SimpleNamespace(
        quant_config=SimpleNamespace(
            a1_scale=None,
            a2_scale=None,
            quant_dtype=torch.float8_e4m3fn,
            per_act_token_quant=False,
            block_shape=None,
        ),
        block_shape=None,
        expects_unquantized_inputs=False,
        quantization_emulation=False,
        workspace_shapes=_workspace_shapes,
        workspace_dtype=lambda act_dtype: act_dtype,
        apply=apply,
        _lora_context=lora_context,
    )


def test_warmup_stashes_unquantized_hidden_states_for_lora(monkeypatch) -> None:
    """FP8 warmup must hand LoRA the bf16 activations, then clear the stash."""
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.utils.moe_kernel_quantize_input",
        _fp8_quantize,
    )
    lora_ctx = SimpleNamespace(original_hidden_states=None)
    apply_calls: list[tuple[torch.dtype, torch.Tensor]] = []

    def apply(**kwargs):
        hidden_states = kwargs["hidden_states"]
        original = lora_ctx.original_hidden_states
        assert original is not None
        apply_calls.append((hidden_states.dtype, original))
        assert hidden_states.dtype == torch.float8_e4m3fn
        assert original.dtype == torch.bfloat16
        assert original.shape == (hidden_states.shape[0], _HIDDEN_SIZE)

    experts = _make_experts(apply=apply, lora_context=lora_ctx)
    _warmup_expert_gemms(experts, _make_layer(), _MAX_TOKENS)

    assert apply_calls
    assert lora_ctx.original_hidden_states is None
