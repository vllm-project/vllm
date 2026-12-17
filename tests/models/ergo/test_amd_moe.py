# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's AITER MXFP4 experts, which hand each route's unnormalized GEMM2 row to
the per-expert RMSNorm hook, score prompts like its BF16 Triton experts on the
same expert weights."""

from functools import partial
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.models.ergo.test_mega_moe import (
    CONFIG,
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
def test_sequence_parallel_matches_all_reduce(vllm_runner, tmp_path: Path, monkeypatch):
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


def _packed_experts() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(42)
    weights = {}
    for name, n, k in (("up_proj", 4096, 8192), ("down_proj", 8192, 4096)):
        weights[name] = torch.randint(
            256, (8, n, k // 2), dtype=torch.uint8, generator=g
        )
        weights[name + "_scale"] = torch.randint(
            115, 121, (8, n, k // 32), dtype=torch.uint8, generator=g
        )
    return weights


def _check_local_experts(model, *, use_mxfp8: bool):
    from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import reference

    from vllm.distributed import get_ep_group
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    moe = model.model.layers[0].feed_forward
    layer = moe.experts.routed_experts
    experts = layer.quant_method.moe_kernel.fused_experts
    # Cross the rank-local launch limit with an odd number of gathered rows.
    n = 32769 if use_mxfp8 else 1025
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(n, 8192, dtype=torch.bfloat16, device="cuda", generator=g)
    ids = torch.arange(8, device="cuda", dtype=torch.int32).repeat(len(x), 1)
    weights = (ids.float() + 1) / 32
    ids[-1] = ids[-1].roll(1)

    def run(scores):
        out = torch.empty_like(x)
        empty = x.new_empty(0)
        experts.apply(
            out,
            x,
            layer.w13_weight,
            layer.w2_weight,
            scores,
            ids,
            MoEActivation.RELU2_NO_MUL,
            8,
            layer.expert_map,
            None,
            None,
            empty,
            empty,
            None,
            False,
        )
        return out

    actual = run(weights)
    if not use_mxfp8:
        # Both calls use BF16 activations and exactly representable scores.
        torch.testing.assert_close(actual, run(weights.bfloat16()), rtol=0, atol=0)
        return

    with pytest.raises(RuntimeError, match=r"moe\.activation=mxfp8"):
        moe.validate_weight_reload()

    rank = get_ep_group().rank_in_group
    local = [w.chunk(2)[rank].cuda() for w in _packed_experts().values()]
    rows = [0, n // 2, n // 2 + 1, n - 1]
    expected = reference.experts_reference(
        *reference.quantize_mxfp8(x[rows]),
        *local,
        weights[rows],
        ids[rows] - 4 * rank,
        layer.expert_output_norm_scale,
        moe.eps,
    )
    similarity = torch.nn.functional.cosine_similarity(
        actual[rows].float(), expected.float()
    )
    assert similarity.min() >= 0.9999, similarity
    with pytest.raises(ValueError, match="topk_weights"):
        run(weights.bfloat16())


def _write_rank_local_checkpoint(tmp_path: Path):
    config = dict(
        CONFIG,
        hidden_size=8192,
        moe_intermediate_size=4096,
        num_experts_per_tok=8,
        num_hidden_layers=1,
        num_dense_blocks=0,
        global_attention_every_n_layers=1,
        quantization_config={"quant_method": "mxfp4"},
    )
    _write_checkpoint(tmp_path, config, _packed_experts())


@_spawned
def test_rank_local_mxfp8_requires_ep(vllm_runner, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    _write_rank_local_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="requires expert parallelism"):
        vllm_runner(
            str(tmp_path),
            moe_backend="aiter",
            skip_tokenizer_init=True,
            max_model_len=128,
            enforce_eager=True,
            quantization_config={"moe": {"activation": "mxfp8"}},
        )


@_spawned_multi_gpu_test(2)
def test_rank_local_bf16_and_mxfp8(
    vllm_runner, tmp_path: Path, monkeypatch, enable_pickle
):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    _write_rank_local_checkpoint(tmp_path)
    for activation in (None, "mxfp8"):
        with vllm_runner(
            str(tmp_path),
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            dtype="bfloat16",
            skip_tokenizer_init=True,
            max_model_len=128,
            max_num_seqs=2,
            max_num_batched_tokens=128,
            kv_cache_memory_bytes=64 << 20,
            enforce_eager=True,
            moe_backend="aiter",
            quantization_config={"moe": {"activation": activation}},
        ) as llm:
            check = partial(_check_local_experts, use_mxfp8=activation is not None)
            assert len(llm.llm.apply_model(check)) == 2
