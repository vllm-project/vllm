# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import pytest

from vllm.utils.async_utils import make_async_with_semaphore, merge_async_iterators


async def _mock_async_iterator(idx: int):
    try:
        while True:
            yield f"item from iterator {idx}"
            await asyncio.sleep(0.1)
    except asyncio.CancelledError:
        print(f"iterator {idx} cancelled")


@pytest.mark.asyncio
async def test_merge_async_iterators():
    iterators = [_mock_async_iterator(i) for i in range(3)]
    merged_iterator = merge_async_iterators(*iterators)

    async def stream_output(generator: AsyncIterator[tuple[int, str]]):
        async for idx, output in generator:
            print(f"idx: {idx}, output: {output}")

    task = asyncio.create_task(stream_output(merged_iterator))
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    for iterator in iterators:
        try:
            await asyncio.wait_for(anext(iterator), 1)
        except StopAsyncIteration:
            # All iterators should be cancelled and print this message.
            print("Iterator was cancelled normally")
        except (Exception, asyncio.CancelledError) as e:
            raise AssertionError() from e


@pytest.mark.asyncio
async def test_merge_async_iterators_single_closes_underlying():
    # The single-iterator fast path must close the underlying generator when
    # the merged generator is closed, matching the multi-iterator path. On the
    # buggy fast path the underlying generator is left running.
    closed = False

    async def gen():
        nonlocal closed
        try:
            while True:
                yield "x"
                await asyncio.sleep(0.01)
        finally:
            closed = True

    merged = merge_async_iterators(gen())
    assert await anext(merged) == (0, "x")
    await merged.aclose()
    assert closed


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_raises", [False, True])
@pytest.mark.parametrize("workers", [1, 2])
async def test_cancelled_worker_keeps_capacity_until_finished(worker_raises, workers):
    """A disconnected caller must not queue more work behind its live worker."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = Event()
    order = []

    def work(first: bool) -> bool:
        if first:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5), "Worker was not released"
            if worker_raises:
                raise ValueError("Cancelled caller's worker failed")
        else:
            order.append("parser")
        return first

    with ThreadPoolExecutor(max_workers=workers) as executor:
        semaphore = asyncio.Semaphore(1)
        run_first = make_async_with_semaphore(work, executor, semaphore=semaphore)
        run_next = make_async_with_semaphore(work, executor, semaphore=semaphore)
        first = asyncio.ensure_future(run_first(True))
        second = None
        try:
            await asyncio.wait_for(started.wait(), 5)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first

            entered = asyncio.Event()

            async def next_parse() -> bool:
                entered.set()
                return await run_next(False)

            second = asyncio.create_task(next_parse())
            await asyncio.wait_for(entered.wait(), 5)
            # This executor job stands for another renderer operation. It must
            # be queued before the next parser job while the first still runs.
            renderer = executor.submit(order.append, "renderer")
            if workers > 1:
                await asyncio.wait_for(asyncio.wrap_future(renderer), 5)
            release.set()
            assert await asyncio.wait_for(second, 5) is False
            await asyncio.wrap_future(renderer)
            assert order == ["renderer", "parser"]
        finally:
            release.set()
            first.cancel()
            if second is not None:
                second.cancel()
            await asyncio.gather(
                first,
                *([second] if second is not None else []),
                return_exceptions=True,
            )


@pytest.mark.asyncio
async def test_cancelled_queued_worker_does_not_run():
    """A cancelled parse queued behind renderer work must not delay live work."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    entered = asyncio.Event()
    release = Event()
    calls = []

    def renderer_work() -> None:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5), "Renderer was not released"

    def parse(value: str) -> str:
        calls.append(value)
        return value

    with ThreadPoolExecutor(max_workers=1) as executor:
        renderer = executor.submit(renderer_work)
        run = make_async_with_semaphore(parse, executor)
        queued = None
        try:
            await asyncio.wait_for(started.wait(), 5)

            async def queued_parse() -> str:
                entered.set()
                return await run("cancelled")

            queued = asyncio.create_task(queued_parse())
            # With a free permit, run submits before yielding to this waiter.
            await asyncio.wait_for(entered.wait(), 5)
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued

            live_renderer = executor.submit(calls.append, "renderer")
            release.set()
            await asyncio.wait_for(asyncio.wrap_future(live_renderer), 5)
            assert await asyncio.wait_for(run("live"), 5) == "live"
            assert calls == ["renderer", "live"]
        finally:
            release.set()
            if queued is not None:
                queued.cancel()
                await asyncio.gather(queued, return_exceptions=True)
            await asyncio.wait_for(asyncio.wrap_future(renderer), 5)


@pytest.mark.asyncio
async def test_cancelled_semaphore_waiter_does_not_run():
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = Event()
    calls = []

    def work(value: int) -> int:
        calls.append(value)
        if value == 1:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5), "Worker was not released"
        return value

    with ThreadPoolExecutor(max_workers=1) as executor:
        run = make_async_with_semaphore(work, executor)
        first = asyncio.ensure_future(run(1))
        try:
            await asyncio.wait_for(started.wait(), 5)
            entered = asyncio.Event()

            async def waiting() -> int:
                entered.set()
                return await run(2)

            waiter = asyncio.create_task(waiting())
            await asyncio.wait_for(entered.wait(), 5)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            release.set()
            assert await asyncio.wait_for(first, 5) == 1
            assert await asyncio.wait_for(run(3), 5) == 3
            assert calls == [1, 3]
        finally:
            release.set()
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)


@pytest.mark.asyncio
async def test_semaphore_worker_error_releases_capacity():
    def work(fail: bool) -> str:
        if fail:
            raise ValueError("Parser failed")
        return "parsed"

    with ThreadPoolExecutor(max_workers=1) as executor:
        run = make_async_with_semaphore(work, executor)
        with pytest.raises(ValueError, match="Parser failed"):
            await run(True)
        assert await asyncio.wait_for(run(False), 5) == "parsed"


@pytest.mark.asyncio
async def test_semaphore_submission_error_releases_capacity():
    with ThreadPoolExecutor(max_workers=1) as executor:
        semaphore = asyncio.Semaphore(1)
        run = make_async_with_semaphore(lambda: None, executor, semaphore=semaphore)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="cannot schedule new futures"):
            await asyncio.wait_for(run(), 5)


@pytest.mark.asyncio
async def test_shared_semaphore_limits_jobs_across_wrappers():
    """A parser permit is shared even when handlers have separate wrappers."""
    loop = asyncio.get_running_loop()
    first_started = asyncio.Event()
    second_started = asyncio.Event()
    second_requested = asyncio.Event()
    release_first = Event()
    active_lock = Lock()
    active = 0
    max_active = 0

    def parse(name: str) -> str:
        nonlocal active, max_active
        with active_lock:
            active += 1
            max_active = max(max_active, active)
        if name == "first":
            loop.call_soon_threadsafe(first_started.set)
            assert release_first.wait(5), "First parser was not released"
        else:
            loop.call_soon_threadsafe(second_started.set)
        with active_lock:
            active -= 1
        return name

    with ThreadPoolExecutor(max_workers=2) as executor:
        semaphore = asyncio.Semaphore(1)
        first_parse = make_async_with_semaphore(parse, executor, semaphore=semaphore)
        second_parse = make_async_with_semaphore(parse, executor, semaphore=semaphore)
        first: asyncio.Task[str] = asyncio.create_task(first_parse("first"))
        second = None
        renderer_job = None
        try:
            await asyncio.wait_for(first_started.wait(), 5)

            async def parse_from_second_handler() -> str:
                second_requested.set()
                return await second_parse("second")

            second = asyncio.create_task(parse_from_second_handler())
            await asyncio.wait_for(second_requested.wait(), 5)

            # The first parse owns one worker. The second handler waits before
            # submitting its parse, leaving the other worker for tokenization.
            renderer_job = executor.submit(lambda: "tokenized")
            assert (
                await asyncio.wait_for(asyncio.wrap_future(renderer_job), 5)
                == "tokenized"
            )
            assert not second_started.is_set()

            release_first.set()
            assert await asyncio.wait_for(first, 5) == "first"
            assert await asyncio.wait_for(second, 5) == "second"
            assert max_active == 1
        finally:
            release_first.set()
            first.cancel()
            if second is not None:
                second.cancel()
            await asyncio.gather(
                first,
                *([second] if second is not None else []),
                return_exceptions=True,
            )
            if renderer_job is not None:
                await asyncio.wrap_future(renderer_job)


@pytest.mark.asyncio
async def test_cancelled_shared_semaphore_waiter_does_not_block_next_handler():
    """Cancelling a waiter from one handler preserves the shared permit."""
    loop = asyncio.get_running_loop()
    first_started = asyncio.Event()
    cancelled_started = asyncio.Event()
    release_first = Event()
    calls = []

    def first_parse() -> str:
        loop.call_soon_threadsafe(first_started.set)
        assert release_first.wait(5), "First parser was not released"
        calls.append("first")
        return "first"

    def other_parse(value: str) -> str:
        calls.append(value)
        if value == "cancelled":
            loop.call_soon_threadsafe(cancelled_started.set)
        return value

    with ThreadPoolExecutor(max_workers=2) as executor:
        semaphore = asyncio.Semaphore(1)
        first_run = make_async_with_semaphore(
            first_parse, executor, semaphore=semaphore
        )
        other_run = make_async_with_semaphore(
            other_parse, executor, semaphore=semaphore
        )
        first: asyncio.Task[str] = asyncio.create_task(first_run())
        waiter = None
        try:
            await asyncio.wait_for(first_started.wait(), 5)
            entered = asyncio.Event()

            async def queued_parse() -> str:
                entered.set()
                return await other_run("cancelled")

            waiter = asyncio.create_task(queued_parse())
            await asyncio.wait_for(entered.wait(), 5)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter

            release_first.set()
            assert await asyncio.wait_for(first, 5) == "first"
            assert await asyncio.wait_for(other_run("live"), 5) == "live"
            assert not cancelled_started.is_set()
            assert calls == ["first", "live"]
        finally:
            release_first.set()
            first.cancel()
            if waiter is not None:
                waiter.cancel()
            await asyncio.gather(
                first,
                *([waiter] if waiter is not None else []),
                return_exceptions=True,
            )


@pytest.mark.asyncio
async def test_shared_semaphore_worker_error_releases_other_wrapper():
    """A failed parser releases admission for every handler using it."""

    def fail() -> None:
        raise ValueError("Parser failed")

    with ThreadPoolExecutor(max_workers=1) as executor:
        semaphore = asyncio.Semaphore(1)
        failing_parse = make_async_with_semaphore(fail, executor, semaphore=semaphore)
        next_parse = make_async_with_semaphore(
            lambda: "parsed", executor, semaphore=semaphore
        )
        with pytest.raises(ValueError, match="Parser failed"):
            await failing_parse()
        assert await asyncio.wait_for(next_parse(), 5) == "parsed"
