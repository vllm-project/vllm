# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's AITER MXFP4 experts, which hand each route's unnormalized GEMM2 row to
the per-expert RMSNorm hook, score prompts like its BF16 Triton experts on the
same expert weights."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.models.ergo.test_mega_moe import (
    ENGINE_ARGS,
    MEAN_GAP,
    SAMPLING_PARAMS,
    _assert_close,
    _prompt_logprobs,
    _spawned,
    _write_checkpoint,
)
from tests.utils import multi_gpu_marks
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform


def _aiter_experts() -> tuple[str, str | None, dict] | None:
    """This GPU's AITER MXFP4 experts for Ergo, their activation format and the
    engine args both arms need."""
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950, on_gfx1250

        if on_gfx950():
            return "ErgoAiterMxfp4Experts", None, {}
        if on_gfx1250():
            # The default, ROCM_ATTN, raises a hardware exception on gfx1250.
            return (
                "AiterTritonMxfp4Mxfp8Experts",
                "mxfp8",
                {"attention_backend": "TRITON_ATTN"},
            )
    return None


AITER_EXPERTS = _aiter_experts()
pytestmark = pytest.mark.skipif(
    AITER_EXPERTS is None, reason="gfx950 or gfx1250 ROCm only"
)

_FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _mxfp4_grid_weight(shape: torch.Size, g: torch.Generator) -> torch.Tensor:
    """`[E, in, out]` BF16 weights that MXFP4 represents exactly: every 32-wide
    block along `in` is a power-of-two scale times E2M1 values, one of them
    ±6, so online quantization picks that scale and loses nothing."""
    num_experts, k, n = shape
    values = _FP4_GRID[torch.randint(len(_FP4_GRID), (num_experts, k, n), generator=g)]
    values.view(num_experts, k // 32, 32, n)[:, :, 0] = 6.0
    signs = torch.randint(2, (num_experts, k, n), generator=g) * 2 - 1
    # Roughly unit-variance outputs, as in the BF16 checkpoint.
    scale = 2.0 ** torch.randint(-6, -4, (num_experts, k // 32, 1, n), generator=g)
    blocks = (values * signs).view(num_experts, k // 32, 32, n) * scale
    return blocks.view(shape).to(torch.bfloat16)


def _write_mxfp4_grid_checkpoint(path: Path) -> list[list[int]]:
    prompts = _write_checkpoint(path)
    file = str(path / "model.safetensors")
    state = load_file(file)
    g = torch.Generator().manual_seed(1)
    for name, weight in state.items():
        if name.endswith(("feed_forward.up_proj", "feed_forward.down_proj")):
            state[name] = _mxfp4_grid_weight(weight.shape, g)
    save_file(state, file)
    return prompts


def _experts_types(model) -> set[str]:
    from vllm.models.ergo.amd.moe import ErgoMoE

    return {
        type(m.experts.routed_experts.quant_method.moe_kernel.fused_experts).__name__
        for m in model.modules()
        if isinstance(m, ErgoMoE)
    }


@pytest.mark.parametrize(
    "tp_size", [1, pytest.param(2, marks=multi_gpu_marks(num_gpus=2))]
)
@_spawned
def test_aiter_mxfp4_matches_triton_experts(
    vllm_runner, tmp_path: Path, monkeypatch, tp_size
):
    # `apply_model` sends a function to the workers.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    prompts = [
        TokensPrompt(prompt_token_ids=p) for p in _write_mxfp4_grid_checkpoint(tmp_path)
    ]
    assert AITER_EXPERTS is not None
    aiter_experts, activation, device_args = AITER_EXPERTS
    arms = {
        "TritonExperts": dict(moe_backend="triton"),
        aiter_experts: dict(
            moe_backend="aiter",
            quantization="online",
            quantization_config={"moe": {"weight": "mxfp4", "activation": activation}},
        ),
    }
    bf16_args = {k: v for k, v in ENGINE_ARGS.items() if "quantization" not in k}
    bf16_args |= device_args
    outputs = {}
    for experts, args in arms.items():
        with vllm_runner(
            str(tmp_path),
            tensor_parallel_size=tp_size,
            enable_expert_parallel=True,
            **(bf16_args | args),
        ) as llm:
            types = llm.llm.apply_model(_experts_types)
            assert all(t == {experts} for t in types), types
            outputs[experts] = _prompt_logprobs(
                llm.llm.generate(prompts, SAMPLING_PARAMS)
            )
    # MXFP8 activations alone move the BF16 Triton arm by a mean of 0.08-0.09.
    mean_gap = MEAN_GAP if activation is None else 0.15
    _assert_close(outputs["TritonExperts"], outputs[aiter_experts], mean_gap=mean_gap)
