# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import gc
from collections.abc import Generator

import numpy as np
import pytest
import torch

from vllm import LLM, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.v1.core.sched.copula import CopulaGroupManager
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.request import Request
from vllm.v1.worker.gpu.sample.copula import CopulaSamplerState, gumbel_multi_sample
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

MODEL = maybe_model_redirect("Qwen/Qwen3-1.7B")
PROMPT = "Write a concise Python function to compute factorial(n):\n```python\n"


def _sp(**kwargs) -> SamplingParams:
    return SamplingParams(copula_mode="independent", **kwargs)


def _sched_out(
    req_ids: list[str], new_reqs: tuple[Request, ...] = ()
) -> SchedulerOutput:
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs = [
        NewRequestData.from_request(r, (), [10, 11]) for r in new_reqs
    ]
    out.num_scheduled_tokens = dict.fromkeys(req_ids, 1)
    out.total_num_scheduled_tokens = len(req_ids)
    return out


def test_sampling_params_copula_mode_validation():
    assert SamplingParams().copula_mode == "off"
    assert (
        SamplingParams.from_optional(n=4, copula_mode="independent").copula_mode
        == "independent"
    )
    with pytest.raises(VLLMValidationError, match="copula_mode"):
        SamplingParams(copula_mode="invalid")  # type: ignore[arg-type]


def test_copula_group_manager_lifecycle():
    mgr = CopulaGroupManager()
    params = _sp(temperature=0.8, max_tokens=5, seed=100, stop_token_ids=[99])
    params.update_from_generation_config({}, eos_token_id=999)
    leader = Request(
        request_id="0_p",
        prompt_token_ids=[10, 11],
        sampling_params=params,
        pooling_params=None,
        copula_lanes=[("1_p", 101), ("2_p", 102), ("3_p", 103), ("4_p", 104)],
    )
    mgr.register_request(leader)
    assert mgr.has_groups and mgr.has_follower("1_p") and not mgr.has_follower("0_p")

    s1, s2 = _sched_out(["0_p"], (leader,)), _sched_out(["0_p"])
    mgr.prepare_scheduled_step(s1)
    mgr.prepare_scheduled_step(s2)
    assert s1.copula_follower_seeds == {"0_p": [101, 102, 103, 104]}
    assert s2.copula_follower_seeds is None

    def run_step(tok: int, pref: int, sched_out: SchedulerOutput, draws: list[int]):
        leader.append_output_token_ids(tok)
        snap = mgr.pop_step_snapshot(sched_out)
        assert snap is not None
        outs: list[EngineCoreOutput] = []
        forked: list[Request] = []
        eo = EngineCoreOutput(request_id="0_p", new_token_ids=[tok])
        mgr.process_leader_step(
            leader, eo, pref, False, snap["0_p"], {"0_p": draws}, 32, outs, forked
        )
        return outs, forked

    # Step 1: lane 1 stays (5), lanes 2&3 diverge together (7), lane 4 stops (99).
    outs1, forked1 = run_step(5, 0, s1, [5, 7, 7, 99])
    by_id = {o.request_id: o for o in outs1}
    assert by_id["1_p"].new_token_ids == [5] and by_id["1_p"].finish_reason is None
    assert by_id["2_p"].new_token_ids == [7] and by_id["3_p"].new_token_ids == [7]
    assert by_id["4_p"].finish_reason == FinishReason.STOP
    assert by_id["4_p"].stop_reason == 99
    assert len(forked1) == 1 and forked1[0].request_id == "2_p"
    assert forked1[0].copula_lanes == [("3_p", 103)]
    assert list(forked1[0].output_token_ids) == [7]

    # Step 2 (in flight with old snapshot): stale draws for 2/3/4 ignored.
    outs2, forked2 = run_step(6, 1, s2, [6, 9, 9, 9])
    assert [o.request_id for o in outs2] == ["1_p"] and not forked2

    # Aborting only the leader promotes surviving follower 1_p.
    promoted = mgr.handle_finish_requests(["0_p"], {"0_p": leader})
    assert [r.request_id for r in promoted] == ["1_p"]
    assert list(promoted[0].output_token_ids) == [5, 6]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_fp64", [False, True])
@pytest.mark.parametrize("vocab_size", [257, 152064])
@pytest.mark.parametrize("num_followers", [1, 31, 65])
def test_gumbel_multi_sample_matches_gumbel_sample_bitwise(
    use_fp64: bool, vocab_size: int, num_followers: int
):
    dev = torch.device("cuda")
    torch.manual_seed(1234)
    logits = torch.randn(3, vocab_size, device=dev)
    logits[1, 64:] = float("-inf")
    temp = torch.tensor([0.7, 0.9, 1.0], device=dev)
    pos = torch.tensor([12, 45, 7], device=dev, dtype=torch.int64)

    state = CopulaSamplerState()
    s0 = [1000 + i for i in range(num_followers)]
    s2 = [2000 + i for i in range(max(1, num_followers // 2))]
    state.set_follower_seeds(0, s0)
    state.set_follower_seeds(2, s2)
    plan = state.prepare_batch(np.array([0, 1, 2], dtype=np.intp))
    assert plan is not None
    got = gumbel_multi_sample(logits, plan, temp, pos, use_fp64=use_fp64)

    expected = torch.cat(
        [
            gumbel_sample(
                logits[r : r + 1].expand(len(s), vocab_size).contiguous(),
                torch.arange(len(s), device=dev, dtype=torch.int32),
                torch.full((len(s),), temp[r].item(), device=dev),
                torch.tensor(s, device=dev, dtype=torch.int64),
                torch.full((len(s),), pos[r].item(), device=dev, dtype=torch.int64),
                apply_temperature=False,
                is_drafting=False,
                use_fp64=use_fp64,
            )
            for r, s in [(0, s0), (2, s2)]
        ]
    )
    assert torch.equal(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gumbel_multi_sample_statistical_independence():
    dev = torch.device("cuda")
    probs = torch.tensor([0.1, 0.25, 0.4, 0.25], device=dev)
    logits, temp = probs.log().unsqueeze(0), torch.tensor([1.0], device=dev)
    n_trials, n_lanes = 4000, 4
    state = CopulaSamplerState()
    state.set_follower_seeds(0, [100 + i for i in range(n_lanes)])
    plan = state.prepare_batch(np.array([0], dtype=np.intp))
    assert plan is not None

    pos_all = torch.arange(n_trials, device=dev, dtype=torch.int64).unsqueeze(1)
    draws = np.array(
        [
            gumbel_multi_sample(logits, plan, temp, pos_all[t]).cpu().numpy()
            for t in range(n_trials)
        ]
    )
    p = probs.cpu().numpy()
    for lane in range(n_lanes):
        freq = np.bincount(draws[:, lane], minlength=4) / n_trials
        assert np.all(np.abs(freq - p) < 4.5 * np.sqrt(p * (1.0 - p) / n_trials))
    joint = np.bincount(draws[:, 0] * 4 + draws[:, 1], minlength=16).reshape(4, 4)
    exp = np.outer(p, p)
    se = np.sqrt(exp * (1.0 - exp) / n_trials)
    assert np.all(np.abs(joint / n_trials - exp) < 4.5 * se)


@pytest.fixture(scope="module")
def llm() -> Generator[LLM, None, None]:
    engine = LLM(
        model=MODEL,
        max_model_len=256,
        max_num_seqs=32,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.3,
        kv_cache_memory_bytes=512 << 20,
    )
    try:
        yield engine
    finally:
        del engine
        gc.collect()
        if torch.accelerator.is_available():
            torch.accelerator.empty_cache()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n=1, temperature=0.7, max_tokens=16),
        dict(n=8, temperature=0.6, top_k=0, top_p=1.0, max_tokens=24),
        dict(n=8, temperature=0.7, top_k=50, top_p=0.95, min_p=0.05, max_tokens=24),
        dict(
            n=8,
            temperature=0.7,
            top_k=32,
            presence_penalty=0.4,
            frequency_penalty=0.2,
            repetition_penalty=1.05,
            max_tokens=24,
        ),
    ],
)
def test_e2e_copula_sampling_modes(llm: LLM, kwargs: dict):
    native = llm.generate(PROMPT, SamplingParams(seed=100, **kwargs))[0].outputs
    copula = llm.generate(PROMPT, _sp(seed=100, **kwargs))[0].outputs
    assert [o.index for o in copula] == list(range(kwargs["n"]))
    assert [o.token_ids[0] for o in copula] == [o.token_ids[0] for o in native]


def test_e2e_copula_stops_agreement_and_validation(llm: LLM):
    outs = llm.generate(
        [PROMPT, "def add(a, b):\n    return"],
        _sp(n=6, temperature=0.6, max_tokens=32, stop=["\n\n"]),
    )
    assert len(outs) == 2
    assert all(len(r.outputs) == 6 for r in outs)
    assert all("\n\n" not in s.text for r in outs for s in r.outputs)

    agreed = llm.generate(
        "Complete: 1, 2, 3, 4, 5,",
        _sp(n=16, temperature=0.5, top_k=1, max_tokens=12, seed=7),
    )[0].outputs
    assert len(agreed) == 16 and all(o.token_ids == agreed[0].token_ids for o in agreed)

    for bad in (
        dict(structured_outputs=StructuredOutputsParams(choice=["yes", "no"])),
        dict(logprobs=1),
        dict(prompt_logprobs=1),
    ):
        with pytest.raises(VLLMValidationError, match="copula_mode"):
            llm.generate(PROMPT, _sp(n=4, temperature=0.7, **bad))


def test_e2e_copula_async_llm_streaming_and_abort():
    async def _run() -> None:
        engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                model=MODEL,
                max_model_len=256,
                max_num_seqs=16,
                max_num_batched_tokens=32,
                enforce_eager=True,
                gpu_memory_utilization=0.3,
                kv_cache_memory_bytes=256 << 20,
            )
        )
        try:
            sp_delta = _sp(
                n=6,
                temperature=0.7,
                max_tokens=16,
                seed=31,
                output_kind=RequestOutputKind.DELTA,
            )
            collected: dict[int, list[int]] = {}
            async for out in engine.generate(PROMPT, sp_delta, request_id="c-stream"):
                for comp in out.outputs:
                    collected.setdefault(comp.index, []).extend(comp.token_ids)
            assert sorted(collected) == list(range(6)) and all(collected.values())

            gen = engine.generate(PROMPT, sp_delta, request_id="c-abort")
            assert await anext(gen) is not None
            await gen.aclose()
            await engine.abort("c-abort")

            sp_ok = _sp(n=4, temperature=0.6, max_tokens=8, seed=33)
            final = [out async for out in engine.generate(PROMPT, sp_ok, "c-ok")][-1]
            assert len(final.outputs) == 4
        finally:
            engine.shutdown()

    asyncio.run(_run())
    gc.collect()
    if torch.accelerator.is_available():
        torch.accelerator.empty_cache()
