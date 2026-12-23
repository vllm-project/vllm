# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.utils import multi_gpu_marks, multi_gpu_only
from vllm import LLM, SamplingParams
from vllm.config import CompilationConfig
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.metrics.reader import Counter, Metric

from .utils import compute_acceptance_len

DEEPSEEK_MTP_MAIN_RANDOM = "vllm/deepseek_mtp_main_random"
DEEPSEEK_MTP_DRAFT_RANDOM = "vllm/deepseek_mtp_draft_random"
QWEN3_NEXT = "Qwen/Qwen3-Next-80B-A3B-Instruct"
MIMO = "XiaomiMiMo/MiMo-7B-Base"

PROMPT = "The capital of France is"
MAX_TOKENS = 8
MAX_MODEL_LEN = 2048
GPU_MEM_UTIL = 0.85
# Spec / no-spec greedy output should match, but exact match is not guaranteed
# across parallelism layouts (reduction order can flip near-tie argmaxes), so
# gate on a similarity ratio like the spec-decode E2E tests.
MIN_MATCH_RATIO = 0.8


def _token_match_ratio(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    n = min(len(a), len(b))
    return sum(x == y for x, y in zip(a, b)) / n if n else 0.0


@dataclass(frozen=True, slots=True)
class InlineConfig:
    id: str
    tp_size: int = 1
    pp_size: int = 1
    enable_expert_parallel: bool = False
    enable_eplb: bool = False
    skip_reason: str | None = None


INLINE_CONFIGS = [
    InlineConfig(id="tp2", tp_size=2),
    InlineConfig(id="ep2", tp_size=2, enable_expert_parallel=True),
    InlineConfig(
        id="ep2_eplb",
        tp_size=2,
        enable_expert_parallel=True,
        enable_eplb=True,
    ),
    InlineConfig(id="pp2", pp_size=2),
]


def _inline_kwargs(config: InlineConfig, *, with_spec: bool) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": DEEPSEEK_MTP_MAIN_RANDOM,
        "tensor_parallel_size": config.tp_size,
        "pipeline_parallel_size": config.pp_size,
        "enable_expert_parallel": config.enable_expert_parallel,
        "max_model_len": MAX_MODEL_LEN,
        "gpu_memory_utilization": GPU_MEM_UTIL,
        "enforce_eager": True,
        "disable_log_stats": False,
        # MLA + batch invariance currently disables prefix caching at runtime
        # (see vllm/v1/attention/backends/mla/common.py); set explicitly so the
        # configuration is unambiguous.
        "enable_prefix_caching": False,
    }
    if config.enable_eplb:
        kwargs["enable_eplb"] = True
        # Rearrangement first fires after step_interval // 4 forward steps
        # (the step counter starts at 3/4 of step_interval, see
        # vllm/distributed/eplb/eplb_state.py). Keep these small so the EPLB
        # routine actually runs within the short MAX_TOKENS generation instead
        # of never triggering.
        kwargs["eplb_config"] = {
            "num_redundant_experts": config.tp_size,
            "window_size": 2,
            "step_interval": 4,
            "log_balancedness": False,
        }
    if with_spec:
        kwargs["speculative_config"] = {
            "method": "mtp",
            "model": DEEPSEEK_MTP_DRAFT_RANDOM,
            "num_speculative_tokens": 1,
        }
    return kwargs


def _draft_expert_samples(worker) -> list[list[float]]:
    draft = worker.get_draft_model()
    assert draft is not None and draft.num_redundant_experts == 2
    # Linear EP2 puts replicas of experts 0 and 1 at the end of rank 1.
    rows = slice(0, 2) if worker.rank == 0 else slice(-2, None)
    return draft.expert_weights[0][0][rows, :64].tolist()


def _generate_token_ids_inline(llm: LLM) -> tuple[int, ...]:
    outputs = llm.generate(
        [PROMPT],
        SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True),
    )
    assert outputs and outputs[0].outputs, "expected one completion"
    token_ids = tuple(outputs[0].outputs[0].token_ids)
    assert len(token_ids) == MAX_TOKENS, (
        f"expected {MAX_TOKENS} generated tokens, got {len(token_ids)}: {token_ids}"
    )
    return token_ids


def _spec_decode_num_drafts(metrics: list[Metric]) -> int:
    name2metric = {m.name: m for m in metrics}
    counter = name2metric.get("vllm:spec_decode_num_drafts")
    assert counter is not None, (
        "spec_decode_num_drafts metric missing; check disable_log_stats=False"
    )
    assert isinstance(counter, Counter)
    return int(counter.value)


def _enable_batch_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    # This test exercises DeepSeek MLA prefill. ROCm's upstream FlashAttention
    # varlen API lacks the num_splits argument used by batch invariance, so
    # explicitly override any ambient setting on that path.
    if current_platform.is_cuda():
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    else:
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(c, id=c.id, marks=multi_gpu_marks(num_gpus=2))
        for c in INLINE_CONFIGS
    ],
)
def test_deepseek_mtp_load_inline(
    monkeypatch: pytest.MonkeyPatch,
    config: InlineConfig,
    vllm_runner,
    enable_pickle,
):
    """MTP loads and drafts under TP/EP/EPLB; spec output matches no-spec greedy."""
    if config.skip_reason is not None:
        pytest.skip(config.skip_reason)

    # Reduces run-to-run nondeterminism so spec / no-spec stay close;
    # see tests/v1/distributed/test_eagle_dp.py for the same pattern.
    _enable_batch_invariance(monkeypatch)

    spec_kwargs = _inline_kwargs(config, with_spec=True)
    spec_model = spec_kwargs.pop("model")
    with vllm_runner(
        spec_model,
        block_size=None,
        enable_chunked_prefill=None,
        compilation_config=CompilationConfig(),
        **spec_kwargs,
    ) as spec_runner:
        if config.enable_eplb:
            # Check the checkpoint layout before generation can rebalance it.
            primary, replicas = spec_runner.collective_rpc(_draft_expert_samples)
            assert primary[0] != primary[1]
            assert replicas == primary
        spec_tokens = _generate_token_ids_inline(spec_runner.llm)
        n_drafts = _spec_decode_num_drafts(spec_runner.llm.get_metrics())

    no_spec_kwargs = _inline_kwargs(config, with_spec=False)
    no_spec_model = no_spec_kwargs.pop("model")
    with vllm_runner(
        no_spec_model,
        block_size=None,
        enable_chunked_prefill=None,
        compilation_config=CompilationConfig(),
        **no_spec_kwargs,
    ) as no_spec_runner:
        no_spec_tokens = _generate_token_ids_inline(no_spec_runner.llm)

    # Non-vacuity: a silently-broken MTP drafter that falls back to
    # verifier-only decoding would still produce matching output below.
    assert n_drafts > 0, (
        f"MTP drafter never fired under {config.id}: vllm:spec_decode_num_drafts == 0"
    )
    match_ratio = _token_match_ratio(spec_tokens, no_spec_tokens)
    print(f"\n{config.id}: spec/no-spec match_ratio={match_ratio:.3f}")
    assert match_ratio >= MIN_MATCH_RATIO, (
        f"Spec / no-spec output divergence under {config.id}: "
        f"match_ratio={match_ratio:.2f} < {MIN_MATCH_RATIO}.\n"
        f"  spec_tokens   = {spec_tokens}\n"
        f"  no_spec_tokens= {no_spec_tokens}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dp_size",
    [
        pytest.param(2, marks=pytest.mark.distributed(num_gpus=2), id="dp2"),
        pytest.param(1, id="dp1"),
    ],
)
async def test_deepseek_mtp_load_dp(monkeypatch: pytest.MonkeyPatch, dp_size: int):
    """MTP loads under DP (on and off) via AsyncLLM; spec matches no-spec greedy."""
    if torch.accelerator.device_count() < dp_size:
        pytest.skip(f"dp{dp_size} requires at least {dp_size} GPUs")

    _enable_batch_invariance(monkeypatch)

    base_args = AsyncEngineArgs(
        model=DEEPSEEK_MTP_MAIN_RANDOM,
        tensor_parallel_size=1,
        data_parallel_size=dp_size,
        data_parallel_backend="mp",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEM_UTIL,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    spec_args = replace(
        base_args,
        speculative_config={
            "method": "mtp",
            "model": DEEPSEEK_MTP_DRAFT_RANDOM,
            "num_speculative_tokens": 1,
        },
    )

    sampling_params = SamplingParams(
        max_tokens=MAX_TOKENS,
        ignore_eos=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
        temperature=0.0,
    )

    async def _generate(args: AsyncEngineArgs, request_id: str) -> tuple[int, ...]:
        try:
            async with AsyncExitStack() as stack:
                engine = AsyncLLM.from_engine_args(args)
                stack.callback(engine.shutdown)
                async for out in engine.generate(
                    request_id=request_id,
                    prompt=PROMPT,
                    sampling_params=sampling_params,
                ):
                    token_ids = tuple(out.outputs[0].token_ids)
                    assert len(token_ids) == MAX_TOKENS, (
                        f"{request_id}: expected {MAX_TOKENS} generated tokens, "
                        f"got {len(token_ids)}: {token_ids}"
                    )
                    return token_ids
            raise AssertionError("AsyncLLM produced no output")
        finally:
            torch.accelerator.empty_cache()
            cleanup_dist_env_and_memory()

    spec_tokens = await asyncio.wait_for(
        _generate(spec_args, f"deepseek-mtp-dp{dp_size}-spec"), timeout=600
    )
    no_spec_tokens = await asyncio.wait_for(
        _generate(base_args, f"deepseek-mtp-dp{dp_size}-no-spec"), timeout=600
    )

    match_ratio = _token_match_ratio(spec_tokens, no_spec_tokens)
    print(f"\ndp{dp_size}: spec/no-spec match_ratio={match_ratio:.3f}")
    assert match_ratio >= MIN_MATCH_RATIO, (
        f"Spec / no-spec output divergence under dp{dp_size}: "
        f"match_ratio={match_ratio:.2f} < {MIN_MATCH_RATIO}.\n"
        f"  spec_tokens   = {spec_tokens}\n"
        f"  no_spec_tokens= {no_spec_tokens}"
    )


@multi_gpu_only(num_gpus=2)
def test_mtp_drafter_runs_as_one_pp_stage(vllm_runner):
    """The drafter runs whole on the last PP rank, as one pipeline stage.

    Qwen3-Next's MTP head branches on its pipeline stage. Built and run with the
    target's stage, the last rank's drafter expects intermediate tensors and the
    engine fails to start.
    """
    with vllm_runner(
        QWEN3_NEXT,
        block_size=None,
        enable_chunked_prefill=None,
        compilation_config=CompilationConfig(),
        load_format="dummy",
        # Leaves a full-attention layer on each of the two stages.
        hf_overrides={"num_hidden_layers": 8},
        pipeline_parallel_size=2,
        distributed_executor_backend="mp",
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEM_UTIL,
        enforce_eager=True,
        enable_prefix_caching=False,
        disable_log_stats=False,
    ) as runner:
        _generate_token_ids_inline(runner.llm)
        assert _spec_decode_num_drafts(runner.llm.get_metrics()) > 0


def _mtp_only_draft(model: str, path: Path) -> str:
    """Copy of `model` that keeps only the MTP layers' weights, as in a draft-only
    checkpoint: it has no input embedding of its own."""
    src = Path(download_weights_from_hf(model, None, allow_patterns=["*"]))
    index = src / "model.safetensors.index.json"
    tensors = {}
    for name, shard in json.loads(index.read_text())["weight_map"].items():
        if ".mtp_layers." in name:
            with safe_open(src / shard, framework="pt") as f:
                tensors[name] = f.get_tensor(name)
    save_file(tensors, path / "model.safetensors", metadata={"format": "pt"})
    for file in src.iterdir():
        if file.suffix != ".safetensors" and file != index:
            (path / file.name).symlink_to(file)
    return str(path)


@multi_gpu_only(num_gpus=2)
def test_mtp_only_draft_shares_target_embedding_under_pp(tmp_path: Path, vllm_runner):
    """Under PP the drafter runs on the last stage, where the target must build
    its input embedding for the drafter to share. MiMo's embedding is not tied
    to its LM head, so the target builds it only for the drafter."""
    draft = _mtp_only_draft(MIMO, tmp_path)
    prompts = [
        f"{template} {topic}"
        for topic in ("the ocean", "a robot", "Rome", "volcanoes")
        for template in ("Write a story about", "List five facts about")
    ]
    acceptance_len = {}
    for pp_size in (1, 2):
        with vllm_runner(
            MIMO,
            trust_remote_code=True,
            pipeline_parallel_size=pp_size,
            distributed_executor_backend="mp",
            speculative_config={
                "method": "mtp",
                "model": draft,
                "num_speculative_tokens": 1,
            },
            max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=GPU_MEM_UTIL,
            enforce_eager=True,
            disable_log_stats=False,
        ) as runner:
            runner.llm.generate(
                prompts, SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
            )
            acceptance_len[pp_size] = compute_acceptance_len(runner.llm.get_metrics())
    print(f"\nacceptance length: {acceptance_len}")
    assert acceptance_len[2] >= 0.9 * acceptance_len[1], acceptance_len
