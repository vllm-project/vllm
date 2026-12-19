# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`--prefix-caching-mode snapshot` through `LLM` on multi-turn sessions of a
hybrid model (full attention is covered by the CPU tests).

Without memory pressure, snapshot mode must hit exactly like block mode, and
then generate exactly like it: the sessions share no prefix and nothing is
evicted, so every hit has one cached copy to read in both modes, and equal
hits keep both runs' batches the same. (Where a hit can read another copy of
a block, greedy outputs can differ in rare tokens.) Under pressure, its
evictions must never return wrong KV, and no cached block may be left that no
request can resume from."""

from tests.models.utils import check_logprobs_close
from tests.v1.core.prefix_cache.snapshot_cache_utils import check_cache
from vllm import LLM, SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.snapshot_prefix_cache import SnapshotKVCacheCoordinator
from vllm.v1.engine.core_client import InprocClient

MODEL = "Qwen/Qwen3.5-0.8B"
NUM_SESSIONS = 4
NUM_TURNS = 3
MAX_MODEL_LEN = 4096
MAX_TOKENS = 32
SAMPLING_PARAMS = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, logprobs=5)


def _user_turn(session: int, turn: int) -> str:
    lines = 80 if turn == 0 else 25
    records = "\n".join(
        f"Station {session}-{turn}-{i}: wind {3 + i % 7} m/s, "
        f"pressure {990 + (i * 7) % 40} hPa."
        for i in range(lines)
    )
    return f"Session {session}, turn {turn}. Summarize briefly:\n{records}\n"


def _run(llm: LLM, prompts: list[list[int]]):
    outputs = llm.generate(
        [{"prompt_token_ids": p} for p in prompts], SAMPLING_PARAMS, use_tqdm=False
    )
    return [
        (
            (list(o.outputs[0].token_ids), o.outputs[0].text, o.outputs[0].logprobs),
            o.num_cached_tokens,
        )
        for o in outputs
    ]


def _build_turns(llm: LLM) -> list[list[list[int]]]:
    """Per turn, every session's prompt: the previous prompt, its greedy
    reply and a new user message."""
    tokenizer = llm.get_tokenizer()
    turns: list[list[list[int]]] = []
    previous: list[list[int]] = [[] for _ in range(NUM_SESSIONS)]
    for turn in range(NUM_TURNS):
        prompts = [
            previous[s] + tokenizer.encode(_user_turn(s, turn))
            for s in range(NUM_SESSIONS)
        ]
        turns.append(prompts)
        previous = [
            prompt + output[0]
            for prompt, (output, _) in zip(prompts, _run(llm, prompts))
        ]
    assert len(turns[-1][-1]) < MAX_MODEL_LEN - MAX_TOKENS
    return turns


def _replay(llm: LLM, turns: list[list[list[int]]]):
    return [_run(llm, prompts) for prompts in turns]


def _check_no_dead_kv(llm: LLM) -> int:
    """Check the index after the drain; return the number of cached blocks."""
    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient)
    scheduler = client.engine_core.scheduler
    assert isinstance(scheduler, Scheduler)
    coordinator = scheduler.kv_cache_manager.coordinator
    assert isinstance(coordinator, SnapshotKVCacheCoordinator)
    check_cache(coordinator.snapshot_cache, quiescent=True)
    return sum(b.cache_ref_cnt > 0 for b in coordinator.block_pool.blocks)


def test_snapshot_mode_matches_block_mode(vllm_runner, monkeypatch):
    """(a) Same hits and tokens as block mode with room for every session;
    (b) with room for 3/4 of what (a) cached, outputs stay close to a run
    without prefix caching and every cached block stays resumable."""
    # In-process engine, so the test can check the snapshot index.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    common = dict(
        max_model_len=MAX_MODEL_LEN,
        block_size=None,
        enforce_eager=True,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.4,
    )

    with vllm_runner(MODEL, enable_prefix_caching=False, **common) as runner:
        turns = _build_turns(runner.get_llm())
        reference = _replay(runner.get_llm(), turns)

    results = {}
    for mode in ("block", "snapshot"):
        with vllm_runner(
            MODEL, enable_prefix_caching=True, prefix_caching_mode=mode, **common
        ) as runner:
            results[mode] = _replay(runner.get_llm(), turns)
            if mode == "snapshot":
                num_cached_blocks = _check_no_dead_kv(runner.get_llm())
    for turn, (block, snapshot) in enumerate(
        zip(results["block"], results["snapshot"])
    ):
        for session, ((b_out, b_hit), (s_out, s_hit)) in enumerate(
            zip(block, snapshot)
        ):
            context = f"{turn=} {session=}"
            assert s_hit == b_hit, f"{context}: {s_hit=} {b_hit=}"
            assert s_out[0] == b_out[0], context
    no_pressure_hits = sum(hit for turn in results["snapshot"] for _, hit in turn)
    assert no_pressure_hits > 0

    with vllm_runner(
        MODEL,
        enable_prefix_caching=True,
        # Exercise the default under pressure. _check_no_dead_kv verifies
        # that the engine really selected the snapshot coordinator.
        num_gpu_blocks_override=num_cached_blocks * 3 // 4,
        **common,
    ) as runner:
        pressure = _replay(runner.get_llm(), turns)
        _check_no_dead_kv(runner.get_llm())
    pressure_hits = sum(hit for turn in pressure for _, hit in turn)
    # Evictions happened, but the cache still served hits.
    assert 0 < pressure_hits < no_pressure_hits
    check_logprobs_close(
        outputs_0_lst=[out for turn in reference for out, _ in turn],
        outputs_1_lst=[out for turn in pressure for out, _ in turn],
        name_0="no_prefix_caching",
        name_1="snapshot_under_pressure",
    )
