# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx950 only. A full wave of independent device-scope tickets per row."""

from vllm.triton_utils import tl, triton


@triton.jit
def _words(words, row):
    # Explicit addresses select flat global atomics instead of the
    # unsupported AMD buffer.atomic.exch lowering with vector addptr.
    lane = tl.arange(0, 64)
    address = words.to(tl.int64) + (row * 64 + lane).to(tl.int64) * 4
    return address.to(tl.pointer_type(tl.int32))


@triton.jit
def release_row(words, row, generation):
    # One wave per context row. Every lane publishes after its stores to
    # all five caches, including for masked slots with no stores.
    tl.debug_barrier()
    lane = tl.arange(0, 64)
    tl.atomic_xchg(
        _words(words, row), generation + lane * 0, sem="release", scope="gpu"
    )


@triton.jit
def wait_row(words, row, generation):
    addr = _words(words, row)
    seen = tl.atomic_add(addr, 0, sem="acquire", scope="gpu")
    ok = tl.min((seen == generation).to(tl.int32), axis=0)
    spins = 0
    while (ok == 0) & (spins < 1048576):
        tl.inline_asm_elementwise(
            "s_sleep 1", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
        seen = tl.atomic_add(addr, 0, sem="acquire", scope="gpu")
        ok = tl.min((seen == generation).to(tl.int32), axis=0)
        spins += 1
    if ok == 0:
        # After a failed device-side rendezvous it is unsafe to run draft.
        tl.inline_asm_elementwise(
            "s_trap 2", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
