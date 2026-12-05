# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contains helpers related to asynchronous code.

This is similar in concept to the `asyncio` module.
"""

import asyncio
import contextlib
from asyncio import FIRST_COMPLETED, AbstractEventLoop, Future, Task
from collections.abc import AsyncGenerator, Awaitable, Callable
from concurrent.futures import Executor, ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, TypeVar

from typing_extensions import ParamSpec

P = ParamSpec("P")
T = TypeVar("T")


def cancel_task_threadsafe(task: Task):
    if task and not task.done():
        run_in_loop(task.get_loop(), task.cancel)


def make_async(
    func: Callable[P, T],
    executor: Executor | None = None,
) -> Callable[P, Awaitable[T]]:
    """Take a blocking function, and run it on in an executor thread.

    This function prevents the blocking function from blocking the
    asyncio event loop.
    The code in this function needs to be thread safe.
    """

    def _async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Future[T]:
        loop = asyncio.get_event_loop()
        p_func = partial(func, *args, **kwargs)
        return loop.run_in_executor(executor=executor, func=p_func)

    return _async_wrapper


def make_async_with_semaphore(
    func: Callable[P, T],
    executor: Executor,
    *,
    max_concurrency: int | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> Callable[P, Awaitable[T]]:
    """Offload blocking work while bounding submitted, unfinished calls.

    A supplied semaphore can coordinate calls wrapped by multiple functions.
    Cancellation skips work that has not started, including queued executor jobs.
    Running workers retain their slots until completion, even after cancellation.
    The function must be thread safe. By default, use the thread pool's size;
    other executor implementations require an explicit `max_concurrency`.
    """
    if semaphore is None:
        if max_concurrency is None:
            if not isinstance(executor, ThreadPoolExecutor):
                raise ValueError("max_concurrency is required for this executor")
            max_concurrency = executor._max_workers
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        semaphore = asyncio.Semaphore(max_concurrency)
    elif max_concurrency is not None:
        raise ValueError("Specify either semaphore or max_concurrency, not both")

    shared_semaphore = semaphore

    def release(future: Future[T]) -> None:
        shared_semaphore.release()
        # Observe errors even if the caller disconnected before completion.
        if not future.cancelled():
            future.exception()

    async def _async_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        await shared_semaphore.acquire()
        try:
            loop = asyncio.get_running_loop()
            worker = executor.submit(partial(func, *args, **kwargs))
            future = asyncio.wrap_future(worker, loop=loop)
        except BaseException:
            shared_semaphore.release()
            raise
        future.add_done_callback(release)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            # Cancel queued work, but retain running workers' slots until done.
            worker.cancel()
            raise

    return _async_wrapper


def run_in_loop(loop: AbstractEventLoop, function: Callable, *args):
    if in_loop(loop):
        function(*args)
    elif not loop.is_closed():
        loop.call_soon_threadsafe(function, *args)


def in_loop(event_loop: AbstractEventLoop) -> bool:
    try:
        return asyncio.get_running_loop() == event_loop
    except RuntimeError:
        return False


# A hack to pass mypy
if TYPE_CHECKING:

    def anext(it: AsyncGenerator[T, None]):
        return it.__anext__()


async def merge_async_iterators(
    *iterators: AsyncGenerator[T, None],
) -> AsyncGenerator[tuple[int, T], None]:
    """Merge multiple asynchronous iterators into a single iterator.

    This method handle the case where some iterators finish before others.
    When it yields, it yields a tuple (i, item) where i is the index of the
    iterator that yields the item.
    """
    if len(iterators) == 1:
        # Fast-path single iterator case.
        iterator: AsyncGenerator[T, None] | None = iterators[0]
        try:
            async for item in iterator:  # type: ignore[union-attr]
                yield 0, item
            iterator = None
        finally:
            if iterator is not None:
                with contextlib.suppress(BaseException):
                    await iterator.aclose()
        return

    loop = asyncio.get_running_loop()

    awaits = {loop.create_task(anext(it)): (i, it) for i, it in enumerate(iterators)}
    try:
        while awaits:
            done, _ = await asyncio.wait(awaits.keys(), return_when=FIRST_COMPLETED)
            for d in done:
                pair = awaits.pop(d)
                try:
                    item = await d
                    i, it = pair
                    awaits[loop.create_task(anext(it))] = pair
                    yield i, item
                except StopAsyncIteration:
                    pass
    finally:
        # Cancel any remaining iterators
        for f, (_, it) in awaits.items():
            with contextlib.suppress(BaseException):
                f.cancel()
                await it.aclose()


async def collect_from_async_generator(iterator: AsyncGenerator[T, None]) -> list[T]:
    """Collect all items from an async generator into a list."""
    items = []
    async for item in iterator:
        items.append(item)
    return items
