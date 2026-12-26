# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from unittest.mock import patch

import numpy as np
import torch

from vllm.v1.attention.backends.mla.sparse_utils import dbo_ubatch_rows_property
from vllm.v1.worker import ubatching
from vllm.v1.worker.ubatch_utils import maybe_create_ubatch_slices
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_context,
    dbo_current_ubatch_token_offset,
    make_ubatch_contexts,
)


class _SharedRows:
    buffer = dbo_ubatch_rows_property("buffer")

    def __init__(self, ubatch_rows: bool) -> None:
        self.ubatch_rows = ubatch_rows
        self.buffer = torch.arange(10)


def test_token_offset_without_dbo_context():
    assert dbo_current_ubatch_token_offset() == 0
    assert dbo_current_ubatch_context() is None


def test_token_offset_defaults_to_zero():
    ready_barrier = threading.Barrier(3)
    ctxs = make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=object(),
        comm_stream=object(),
        forward_contexts=[object(), object()],  # type: ignore[list-item]  # stand-ins
        ready_barrier=ready_barrier,
    )
    assert [ctx.token_offset for ctx in ctxs] == [0, 0]


def test_token_offset_per_ubatch_thread():
    """Each microbatch thread sees its own token offset, and opted-in shared
    buffers read as that microbatch's rows."""
    compute_stream = object()
    ready_barrier = threading.Barrier(3)
    ctxs = make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=compute_stream,
        comm_stream=object(),
        forward_contexts=[object(), object()],  # type: ignore[list-item]  # stand-ins
        ready_barrier=ready_barrier,
        token_offsets=[0, 7],
        request_offsets=[0, 3],
    )
    assert [ctx.token_offset for ctx in ctxs] == [0, 7]

    offsets_seen: dict[int, int] = {}
    first_rows_seen: dict[int, tuple[int, int]] = {}
    opted_in, opted_out = _SharedRows(True), _SharedRows(False)
    request_offsets_seen: dict[int, int] = {}

    def run(ctx: ubatching.UBatchContext) -> None:
        with ctx:
            offsets_seen[ctx.id] = dbo_current_ubatch_token_offset()
            first_rows_seen[ctx.id] = (
                int(opted_in.buffer[0]),
                int(opted_out.buffer[0]),
            )
            current = dbo_current_ubatch_context()
            assert current is ctx
            request_offsets_seen[ctx.id] = current.request_offset

    # Keep torch.cuda.set_stream out of the way. Patch once here rather than
    # per thread: a per-thread patch exit would restore the real function
    # while the other thread is still inside its context.
    with patch.object(ubatching, "current_stream", return_value=compute_stream):
        threads = [threading.Thread(target=run, args=(ctx,)) for ctx in ctxs]
        for thread in threads:
            thread.start()
        ready_barrier.wait()
        ctxs[0].cpu_wait_event.set()
        for thread in threads:
            thread.join()

    assert offsets_seen == {0: 0, 1: 7}
    assert first_rows_seen == {0: (0, 0), 1: (7, 0)}
    assert request_offsets_seen == {0: 0, 1: 3}


def test_ubatch_slice_bounds_are_python_ints():
    # The last bound comes from np.cumsum; numpy scalars leaking into the
    # per-ubatch metadata break Triton argument specialization.
    ubatch_slices, ubatch_slices_padded = maybe_create_ubatch_slices(
        should_ubatch=True,
        num_scheduled_tokens=np.array([5, 9, 6], dtype=np.int32),
        num_tokens_padded=20,
        num_reqs_padded=3,
        num_ubatches=2,
    )
    for slices in (ubatch_slices, ubatch_slices_padded):
        assert slices is not None
        for s in slices:
            for bound in (s.token_slice.start, s.token_slice.stop):
                assert type(bound) is int
