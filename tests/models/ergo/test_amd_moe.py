# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's AITER MXFP4 experts, which hand each route's unnormalized GEMM2 row to
the per-expert RMSNorm hook, score prompts like its BF16 Triton experts on the
same expert weights."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.models.ergo.test_mega_moe import (
    ENGINE_ARGS,
    SAMPLING_PARAMS,
    _assert_close,
    _prompt_logprobs,
    _spawned,
    _spawned_multi_gpu_test,
    _write_checkpoint,
)
from tests.utils import multi_gpu_marks
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


pytestmark = pytest.mark.skipif(not _on_gfx950(), reason="gfx950 ROCm only")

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
    arms = {
        "TritonExperts": dict(moe_backend="triton"),
        "ErgoAiterMxfp4Experts": dict(
            moe_backend="aiter",
            quantization="online",
            quantization_config={"moe": {"weight": "mxfp4", "activation": None}},
        ),
    }
    bf16_args = {k: v for k, v in ENGINE_ARGS.items() if "quantization" not in k}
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
    _assert_close(outputs["TritonExperts"], outputs["ErgoAiterMxfp4Experts"])


@pytest.mark.parametrize("quick_reduce, sharded", [("NONE", True), ("INT4", False)])
def test_token_sharded_stream_off_under_quick_reduce(
    monkeypatch, quick_reduce: str, sharded: bool
):
    from vllm.models.ergo.amd.token_shard import token_sharded_stream_supported

    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", quick_reduce)
    monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "1")
    parallel_config = SimpleNamespace(
        enable_expert_parallel=True,
        tensor_parallel_size=8,
        data_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        use_sequence_parallel_moe=False,
    )
    vllm_config = SimpleNamespace(parallel_config=parallel_config)
    assert token_sharded_stream_supported(vllm_config) is sharded


_reduce_scatters = [0]


def _count_reduce_scatters(model) -> None:
    """Counts this worker's `sp_reduce_scatter` calls in Ergo's attention and
    MoE from here on."""
    from vllm.models.ergo.amd import attention, moe

    _reduce_scatters[0] = 0
    for module in (attention, moe):
        reduce_scatter = module.sp_reduce_scatter

        def counted(x: torch.Tensor, reduce_scatter=reduce_scatter) -> torch.Tensor:
            _reduce_scatters[0] += 1
            return reduce_scatter(x)

        module.sp_reduce_scatter = counted


def _num_reduce_scatters(model) -> int:
    return _reduce_scatters[0]


@_spawned_multi_gpu_test(num_gpus=2)
def test_token_sharded_stream_matches_all_reduce(
    vllm_runner, tmp_path: Path, monkeypatch
):
    """TP2 + EP scores prompts the same with every forward token-sharded
    (reduce-scatter / all-gather) as with the all-reduced residual stream,
    including a five-token prompt run alone, which leaves rank 1 a padding
    row. The sharded decode steps decode the same captured in CUDA graphs as
    run eagerly."""
    # `apply_model` sends a function to the workers.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "NONE")
    prompts = [
        TokensPrompt(prompt_token_ids=p) for p in _write_mxfp4_grid_checkpoint(tmp_path)
    ]
    (odd,) = [p for p in prompts if len(p["prompt_token_ids"]) == 5]
    first_token = SamplingParams(
        max_tokens=1, temperature=0.0, logprobs=0, detokenize=False
    )
    greedy = SamplingParams(max_tokens=4, temperature=0.0, logprobs=0, detokenize=False)
    args = {k: v for k, v in ENGINE_ARGS.items() if "quantization" not in k} | dict(
        moe_backend="aiter",
        quantization="online",
        quantization_config={"moe": {"weight": "mxfp4", "activation": None}},
    )
    graphs = dict(compilation_config={"cudagraph_capture_sizes": [len(prompts)]})
    outputs, first, decoded = {}, {}, {}
    for min_tokens, eager in ((0, True), (1, True), (1, False)):
        monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", str(min_tokens))
        with vllm_runner(
            str(tmp_path),
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            # Eager forwards run in Python, so the counts below see them.
            enforce_eager=eager,
            **args,
            **({} if eager else graphs),
        ) as llm:
            if min_tokens:
                decoded[eager] = _greedy(llm.llm.generate(prompts, greedy))
            if not eager:
                continue
            llm.llm.apply_model(_count_reduce_scatters)
            outputs[min_tokens] = _prompt_logprobs(
                llm.llm.generate(prompts, SAMPLING_PARAMS)
            )
            (out,) = llm.llm.generate([odd], first_token)[0].outputs
            first[min_tokens] = (out.token_ids[0], out.logprobs[0][out.token_ids[0]])
            calls = llm.llm.apply_model(_num_reduce_scatters)
            assert len(calls) == 2, calls
            assert all((n > 0) is (min_tokens > 0) for n in calls), calls
    _assert_close(outputs[0], outputs[1])
    assert first[0][0] == first[1][0], first
    _assert_close(
        torch.tensor([first[0][1].logprob]), torch.tensor([first[1][1].logprob])
    )
    assert decoded[True][0] == decoded[False][0], decoded
    _assert_close(decoded[True][1], decoded[False][1])


def _greedy(request_outputs) -> tuple[list[list[int]], torch.Tensor]:
    """The generated tokens of every prompt and their logprobs."""
    outs = [o.outputs[0] for o in request_outputs]
    logprobs = [lp[t].logprob for o in outs for lp, t in zip(o.logprobs, o.token_ids)]
    return [list(o.token_ids) for o in outs], torch.tensor(logprobs)
