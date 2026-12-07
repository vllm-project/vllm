# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

_shard_callback: ContextVar[Callable[[Sequence[int]], None] | None] = ContextVar(
    "encoder_shard_callback", default=None
)


@contextmanager
def use_encoder_shard_callback(
    callback: Callable[[Sequence[int]], None],
) -> Iterator[None]:
    """Receive the local item order for a single encoder call."""
    token = _shard_callback.set(callback)
    try:
        yield
    finally:
        _shard_callback.reset(token)


def publish_encoder_shard(indices: Sequence[int]) -> None:
    """Report which items the local encoder will process, in execution order."""
    if (callback := _shard_callback.get()) is not None:
        callback(indices)
