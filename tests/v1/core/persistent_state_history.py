# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded-history checks of persistent state streams: a walk of the host
bytes a structure retains, and the bound
its size must keep over many turns or inputs.

Shared by the scheduler, output processor and worker tests; it imports nothing
that needs a device, so the CPU tests that use it run anywhere.
"""

import gc
import sys
import types

import numpy as np
import torch

from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import EngineCoreRequest

SHARED_OBJECT_MODULES = ("vllm.config", "vllm.tokenizers", "transformers", "tokenizers")
"""Objects every request shares, which a walk stops at: they are not a
request's retained history, and they reach the rest of the engine."""


def retained_bytes(*roots, exclude=()) -> int:
    """Host bytes reachable from `roots`, not through `exclude`: `sys.getsizeof`
    of every object, plus the whole backing storage of each tensor and NumPy
    array once, deduplicated by address, so a small view that keeps a large
    buffer alive counts the buffer. The walk stops at classes, modules,
    functions and the shared config and tokenizer objects."""
    seen: set[int] = {id(obj) for obj in exclude}
    storages: dict[int, int] = {}
    total = 0
    stack = list(roots)
    skipped = (
        type,
        types.ModuleType,
        types.FunctionType,
        types.BuiltinFunctionType,
        types.MethodType,
    )
    while stack:
        obj = stack.pop()
        if (
            id(obj) in seen
            or isinstance(obj, skipped)
            or type(obj).__module__.startswith(SHARED_OBJECT_MODULES)
        ):
            continue
        seen.add(id(obj))
        total += sys.getsizeof(obj)
        if isinstance(obj, torch.Tensor):
            storage = obj.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        elif isinstance(obj, np.ndarray):
            base = obj
            while isinstance(base.base, np.ndarray):
                base = base.base
            address = base.__array_interface__["data"][0]
            storages[address] = max(storages.get(address, 0), base.nbytes)
        stack.extend(gc.get_referents(obj))
    return total + sum(storages.values())


NUM_TURNS = 10_000
"""Turns each stream runs, as the design asks; a leak of one token a turn
grows a structure by tens of kilobytes over them."""
MEASURE_EVERY = 1
"""Turns between two walks of the retained structures: every turn, so a
structure that holds more for a few turns is seen."""
WARMUP_SAMPLES = 32
"""Walks skipped before the reference window, while queues and the detokenizer
tail first fill."""
WINDOW = 24
"""Walks in the reference window: one full cycle of the input and output
lengths, straight after the queues fill, so a structure that grows for a while
and then levels off exceeds it."""
SLACK = 1024
"""Bytes a structure may exceed its reference-window size by: the allocated
capacity of a container holding the same content varies by up to one deque
block (64 slots). A leak of one token a turn passes it within a few hundred
turns."""
EARLY_ALLOWANCE = 8 * SLACK
"""Bytes a structure may exceed its first walk by before its reference window
ends: the first turns fill the detokenizer tail and vary the input and output
lengths, each a few hundred bytes at most."""
MAX_INPUT = 24
MAX_PENDING = 8
"""The default `max_pending_stream_inputs`: the inputs pending, and the turns
undelivered, that the credits allow."""


def _input_len(turn: int) -> int:
    return 1 + turn * 7 % MAX_INPUT


def _check_bounded(sizes: dict[str, list[int]]) -> None:
    """No walk after the reference window exceeds that window's largest size
    by more than `SLACK`: a structure's size depends on its bounded content,
    never on the number of turns."""
    for name, structure_sizes in sizes.items():
        reference = max(structure_sizes[WARMUP_SAMPLES : WARMUP_SAMPLES + WINDOW])
        # Nor may any walk up to the window's end outgrow the first walk, taken
        # with the queues already full, by more than the content allowance, so
        # a structure that grows early and then shrinks or levels off fails.
        early = max(structure_sizes[: WARMUP_SAMPLES + WINDOW])
        assert early <= structure_sizes[0] + EARLY_ALLOWANCE, (
            f"{name} retained {early} bytes before its reference window ended, "
            f"over {structure_sizes[0]} bytes at its first walk plus "
            f"{EARLY_ALLOWANCE}"
        )
        later = structure_sizes[WARMUP_SAMPLES + WINDOW :]
        assert later, f"{name} has no walk after its reference window"
        worst = max(later)
        assert worst <= reference + SLACK, (
            f"{name} retained {worst} bytes, over {reference} bytes in its "
            f"reference window plus {SLACK}, by walk {later.index(worst)} of "
            f"{len(later)}"
        )


def _measured(turn: int) -> bool:
    return turn % MEASURE_EVERY == MEASURE_EVERY - 1


def _chunk(prompt: list[int]) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id="stream",
        prompt_token_ids=prompt,
        mm_features=None,
        sampling_params=SamplingParams(output_kind=RequestOutputKind.DELTA),
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=True,
        external_req_id="stream-ext",
    )
