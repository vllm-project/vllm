# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live changes of the plugin `vllm_add_dummy_live_change`, on a running engine."""

import asyncio
from contextlib import ExitStack

import pytest

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM

MAX_TOKENS = 500


def start_engine(after: ExitStack, **engine_args) -> AsyncLLM:
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model="facebook/opt-125m",
            enforce_eager=True,  # reduce test time
            **engine_args,
        )
    )
    after.callback(engine.shutdown)
    return engine


class Requests:
    """One request on each data parallel rank, with its output tokens so far."""

    def __init__(self, engine: AsyncLLM, num_ranks: int = 1):
        self.engine = engine
        self.num_tokens = [0] * num_ranks

    async def start(self) -> "Requests":
        """Return once every request generates."""
        self.tasks = [
            asyncio.create_task(self._generate(rank))
            for rank in range(len(self.num_tokens))
        ]
        async with asyncio.timeout(60):
            while not all(self.num_tokens):
                await asyncio.sleep(0.01)
        return self

    async def _generate(self, rank: int) -> None:
        async for output in self.engine.generate(
            {"prompt_token_ids": [1, 2, 3]},
            SamplingParams(max_tokens=MAX_TOKENS, ignore_eos=True),
            request_id=f"rank-{rank}",
            data_parallel_rank=rank,
        ):
            self.num_tokens[rank] = len(output.outputs[0].token_ids)

    async def finish(self) -> None:
        """Every request gets all its tokens, with no other message to the engine."""
        await asyncio.wait_for(asyncio.gather(*self.tasks), 60)
        assert self.num_tokens == [MAX_TOKENS] * len(self.num_tokens)

    async def is_stopped(self, rank: int) -> bool:
        await asyncio.sleep(0.5)  # outputs on their way
        num_tokens = self.num_tokens[rank]
        await asyncio.sleep(1)
        return self.num_tokens[rank] == num_tokens < MAX_TOKENS


@pytest.mark.asyncio
@pytest.mark.parametrize("num_ranks", [1, 2])
async def test_requests_in_flight_finish_after_a_pausing_change(num_ranks: int):
    """The change runs on every engine core with the scheduler paused, no step in
    flight and the requests kept."""
    with ExitStack() as after:
        engine = start_engine(after, data_parallel_size=num_ranks)
        requests = await Requests(engine, num_ranks).start()

        results = await engine.call_live_change("report_core", 7)

        found = {
            "value": 7,
            "pause_state": "PAUSED_ALL",
            "steps_in_flight": 0,
            "running_requests": 1,
        }
        assert [(r.rank, r.status, r.value) for r in results] == [
            (rank, "applied", found) for rank in range(num_ranks)
        ]
        await requests.finish()


@pytest.mark.asyncio
async def test_one_engine_core_fails_after_another_applied():
    """The caller sees what each engine core did. A core that is as it was serves
    on; a core in an unknown state serves again only when the client resumes it."""
    with ExitStack() as after:
        engine = start_engine(after, data_parallel_size=2)

        requests = await Requests(engine, 2).start()
        applied, failed = await engine.call_live_change("fail_on_rank", 1, True)
        assert (applied.rank, applied.status) == (0, "applied")
        assert (failed.rank, failed.status) == (1, "not_applied")
        assert failed.error == "planted failure"
        await requests.finish()

        requests = await Requests(engine, 2).start()
        applied, failed = await engine.call_live_change("fail_on_rank", 1, False)
        assert (applied.rank, applied.status) == (0, "applied")
        assert (failed.rank, failed.status) == (1, "unknown")
        assert await requests.is_stopped(rank=1)
        await engine.resume_generation()
        await requests.finish()


@pytest.mark.asyncio
async def test_a_change_ends_only_its_own_pause():
    """A pause or a sleep stays in force, whether it comes before the change or
    while the change waits for the step in flight."""
    with ExitStack() as after:
        engine = start_engine(after, enable_sleep_mode=True)

        requests = await Requests(engine).start()
        await engine.pause_generation(mode="keep")
        [result] = await engine.call_live_change("report_core", 7)
        assert result.status == "not_applied"
        assert await requests.is_stopped(rank=0)
        await engine.resume_generation()
        await requests.finish()

        for method, kwargs, end in [
            (
                "pause_scheduler",
                {"mode": "keep", "clear_cache": False},
                engine.resume_generation,
            ),
            ("sleep", {"level": 1, "mode": "keep"}, engine.wake_up),
        ]:
            requests = await Requests(engine).start()
            [waited] = await engine.call_live_change(
                "interrupt_waiting_change", method, kwargs
            )
            assert waited.value
            assert await requests.is_stopped(rank=0)
            [interrupted] = await engine.call_live_change("interrupted_change")
            assert interrupted.value == "not_applied"
            await end()
            await requests.finish()


@pytest.mark.asyncio
async def test_a_failed_pause_ends():
    """The change does not run, and the engine core serves on."""
    with ExitStack() as after:
        engine = start_engine(after)
        requests = await Requests(engine).start()

        await engine.call_live_change("fail_next_pause")
        [result] = await engine.call_live_change("report_core", 7)

        assert result.status == "not_applied"
        assert "planted pause failure" in result.error
        await requests.finish()
