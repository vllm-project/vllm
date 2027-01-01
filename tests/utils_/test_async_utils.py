# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from collections.abc import AsyncIterator

import pytest

from vllm.utils.async_utils import (
    merge_async_iterators,
    ordered_merge_async_iterators,
)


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
async def test_ordered_merge_async_iterators_concurrent_and_ordered():
    later_started = asyncio.Event()

    async def gen0():
        # Fails if generators are not started concurrently.
        await asyncio.wait_for(later_started.wait(), timeout=2.0)
        yield "a0"
        yield "a1"

    async def gen1():
        later_started.set()
        yield "b0"

    async def gen2():
        yield "c0"
        yield "c1"

    items = [
        item async for item in ordered_merge_async_iterators(gen0(), gen1(), gen2())
    ]
    assert items == [(0, "a0"), (0, "a1"), (1, "b0"), (2, "c0"), (2, "c1")]


@pytest.mark.asyncio
@pytest.mark.parametrize("num_iterators", [1, 3])
async def test_ordered_merge_async_iterators_closes_all_on_early_close(num_iterators):
    closed = [False] * num_iterators
    started = [asyncio.Event() for _ in range(num_iterators)]

    async def gen(idx: int):
        started[idx].set()
        try:
            while True:
                yield f"item-{idx}"
                await asyncio.Event().wait()
        finally:
            closed[idx] = True

    merged = ordered_merge_async_iterators(*(gen(i) for i in range(num_iterators)))
    assert await anext(merged) == (0, "item-0")
    await asyncio.wait_for(
        asyncio.gather(*(ev.wait() for ev in started)),
        timeout=2.0,
    )
    await merged.aclose()
    assert closed == [True] * num_iterators


@pytest.mark.asyncio
async def test_ordered_merge_async_iterators_propagates_error_and_cancels_siblings():
    sibling_closed = asyncio.Event()

    async def failing():
        yield "ok"
        raise RuntimeError("boom")

    async def sibling():
        try:
            await asyncio.Event().wait()
            yield "never"
        finally:
            sibling_closed.set()

    seen = []
    with pytest.raises(RuntimeError, match="boom"):
        async for item in ordered_merge_async_iterators(failing(), sibling()):
            seen.append(item)

    assert seen == [(0, "ok")]
    await asyncio.wait_for(sibling_closed.wait(), timeout=2.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("num_iterators", [1, 2])
async def test_ordered_merge_async_iterators_propagates_cancellation(num_iterators):
    async def cancelled_clip():
        if False:
            yield "never"
        raise asyncio.CancelledError()

    async def second_clip():
        yield "b0"

    iterators = [cancelled_clip()]
    if num_iterators == 2:
        iterators.append(second_clip())

    seen = []
    with pytest.raises(asyncio.CancelledError):
        async for item in ordered_merge_async_iterators(*iterators):
            seen.append(item)

    assert seen == []
