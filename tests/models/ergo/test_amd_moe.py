# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's AITER MXFP4 experts, which hand each route's unnormalized GEMM2 row to
the per-expert RMSNorm hook, score prompts like its BF16 Triton experts on the
same expert weights."""

import json
from pathlib import Path

import pytest
import regex as re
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
from tests.utils import multi_gpu_marks, multi_gpu_only
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM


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


@torch.no_grad()
def _rescale_dummy_weights(model):
    # Dummy gains and head weights near 1e-3 would leave logits nearly flat.
    model.model.layers[0].ffn_norm.weight.fill_(1.0)
    model.model.norm.weight.fill_(1.0)
    model.lm_head.weight.mul_(20.0)


def _fused_ep_args(tmp_path: Path, activation: str | None):
    # The kernel requires the released expert geometry, but one layer suffices.
    config = dict(
        CONFIG,
        num_hidden_layers=1,
        num_dense_blocks=0,
        hidden_size=8192,
        moe_intermediate_size=4096,
        num_experts=256,
        num_experts_per_tok=8,
        rms_norm_eps=1e-12,
        head_dim=128,
        global_attention_every_n_layers=1,
        quantization_config={"quant_method": "mxfp4"},
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    return dict(
        load_format="dummy",
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=128,
        max_num_seqs=8,
        max_num_batched_tokens=128,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=64 << 20,
        moe_backend="aiter",
        attention_backend="ROCM_AITER_FA",
        quantization_config={"moe": {"activation": activation}} if activation else None,
    )


@_spawned
def test_mxfp8_requires_available_experts(vllm_runner, tmp_path, monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    rocm_aiter_ops.refresh_env_variables()
    args = _fused_ep_args(tmp_path, "mxfp8")
    with pytest.raises(ValueError, match="Ergo MXFP8 requires an available"):
        vllm_runner(
            str(tmp_path), kernel_config={"amd_kernels": {"enabled": False}}, **args
        )


@multi_gpu_only(num_gpus=8)
@pytest.mark.asyncio
@pytest.mark.parametrize("activation", [None, "mxfp8"])
async def test_fused_ep_decode_matches_staged_prefill(
    tmp_path, monkeypatch, caplog_mp_spawn, caplog_vllm, activation
):
    """Compare DP8/EP8 decode with staged prefill, with and without MXFP8."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # ROCm workers need time to release device memory between engines.
    monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "60")
    vocab_size = CONFIG["vocab_size"]
    with caplog_mp_spawn("INFO") as logs:
        args = AsyncEngineArgs(
            model=str(tmp_path),
            **_fused_ep_args(tmp_path, activation),
            max_logprobs=vocab_size,
            cudagraph_metrics=True,
            data_parallel_size=8,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            compilation_config={
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 2, 4, 8],
            },
        )
        engine = AsyncLLM.from_engine_args(args)
    try:
        await engine.collective_rpc("apply_model", args=(_rescale_dummy_weights,))
        fused = "fused expert parallelism for Ergo decode" in logs.text
        assert fused == (activation is not None)

        async def generate(ids, params, request_id):
            prompt = TokensPrompt(prompt_token_ids=ids)
            (output,) = [o async for o in engine.generate(prompt, params, request_id)]
            return output

        prompt = [2, 3, 4, 5]
        params = SamplingParams(
            temperature=0,
            max_tokens=8,
            ignore_eos=True,
            logprobs=vocab_size,
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        sample = (await generate(prompt, params, "decode")).outputs[0]
        tokens = list(sample.token_ids)
        assert len(tokens) == params.max_tokens
        teacher_params = SamplingParams(
            max_tokens=1,
            prompt_logprobs=vocab_size,
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        reference = await generate(prompt + tokens, teacher_params, "prefill")
        await engine.do_log_stats()
        for mode in ("FULL", "NONE"):
            assert re.search(rf"\|\s+{mode}\s+\|", caplog_vllm.text)

        assert sample.logprobs is not None and reference.prompt_logprobs is not None
        teacher = reference.prompt_logprobs[len(prompt) :]
        assert len(teacher) == len(sample.logprobs) == len(tokens)

        def scores(steps):
            return torch.tensor(
                [[row[i].logprob for i in range(vocab_size)] for row in steps]
            )

        actual, expected = scores(sample.logprobs), scores(teacher)
        # Both requests use staged BF16 prefill for the first token.
        first = tokens[0]
        torch.testing.assert_close(
            actual[0, first], expected[0, first], rtol=0, atol=1e-2
        )
        actual, expected = actual[1:], expected[1:]
        kl = torch.nn.functional.kl_div(
            actual, expected, reduction="none", log_target=True
        ).sum(-1)
        print(
            f"Peak decode logprob gap: {(actual - expected).abs().max():.6f}, "
            f"peak KL: {kl.max():.6f} nats"
        )
        # One-row decode vs 12-row prefill peaked at 0.0761 (MXFP8) and
        # 0.0234 (BF16) on MI350X. Bound even the least likely tokens.
        torch.testing.assert_close(actual, expected, rtol=0, atol=0.1)
        # Bound extra log loss from errors spread across the distribution.
        # Per-step KL peaked at 0.000246 (MXFP8) and 0.000031 (BF16) nats.
        max_kl = 1e-3 if fused else 1e-4
        assert torch.all(kl < max_kl), kl
    finally:
        engine.shutdown()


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
