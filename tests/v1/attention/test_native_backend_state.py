# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A native backend instance outlives its steps. `__init__` sets what is fixed
for its lifetime; `prepare` must assign every other attribute on every path,
or a step reads what an earlier step left behind, and must not reassign what
`__init__` set."""

from collections.abc import Callable
from typing import Any

import pytest
import torch

from tests.v1.attention.test_gdn_metadata_builder import (
    _common_attn_metadata,
    _create_gdn_backend,
)
from tests.v1.attention.test_triton_attn_metadata_builder import (
    TRITON_BACKENDS,
    _draft_backend,
)
from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.v1.attention.backend import AttentionBackend


def _recording(backend: AttentionBackend) -> set[str]:
    """Make `backend` record every attribute assigned from now on into the
    returned set."""
    assigned: set[str] = set()
    cls = type(backend)

    def setattr_(self: Any, name: str, value: Any) -> None:
        assigned.add(name)
        object.__setattr__(self, name, value)

    backend.__class__ = type(cls.__name__, (cls,), {"__setattr__": setattr_})
    return assigned


def _check_prepare_paths(
    backend: AttentionBackend, paths: dict[str, Callable[[], None]]
) -> None:
    init_names = set(vars(backend))
    assigned: dict[str, set[str]] = {}
    for path, prepare in paths.items():
        names = _recording(backend)
        prepare()
        backend.__class__ = type(backend).__mro__[1]
        assigned[path] = names

    for path, names in assigned.items():
        assert not names & init_names, (
            f"prepare ({path}) reassigns construction state: "
            f"{sorted(names & init_names)}"
        )
    step_names = set().union(*assigned.values())
    for path, names in assigned.items():
        assert names == step_names, (
            f"prepare ({path}) leaves stale state: {sorted(step_names - names)}"
        )


def _batch(seq_lens: list[int], query_lens: list[int]) -> BatchSpec:
    return BatchSpec(seq_lens=seq_lens, query_lens=query_lens)


BATCHES = {
    "decode": _batch([5, 9], [1, 1]),
    "mixed": _batch([5, 40], [1, 16]),
    "prefill": _batch([32, 64], [32, 64]),
}


@pytest.mark.parametrize("backend_cls", TRITON_BACKENDS)
@pytest.mark.parametrize("rswa_window", [None, 64])
def test_triton_prepare_assigns_the_same_state_on_every_path(backend_cls, rswa_window):
    backend = _draft_backend(backend_cls, rswa_window)

    def prepare(batch: BatchSpec, capture: bool = False) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, 16, "cpu")
        if rswa_window is not None:
            common.rswa_prefix_lens = torch.zeros(batch.batch_size, dtype=torch.int32)
        return lambda: backend.prepare(common, for_cudagraph_capture=capture)

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["capture"] = prepare(BATCHES["decode"], capture=True)
    _check_prepare_paths(backend, paths)


def test_gdn_prepare_assigns_the_same_state_on_every_path():
    backend = _create_gdn_backend(num_speculative_tokens=2, full_cuda_graph=True)

    def prepare(
        batch: BatchSpec,
        draft_tokens: list[int] | None = None,
        capture: bool = False,
    ) -> Callable[[], None]:
        common = _common_attn_metadata(backend, batch)
        kwargs: dict[str, Any] = {}
        if draft_tokens is not None:
            kwargs["num_decode_draft_tokens_cpu"] = torch.tensor(
                draft_tokens, dtype=torch.int32
            )
            kwargs["num_accepted_tokens"] = torch.ones(
                batch.batch_size, dtype=torch.int32
            )
        return lambda: backend.prepare(common, for_cudagraph_capture=capture, **kwargs)

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["spec_decode"] = prepare(_batch([5, 9], [3, 3]), [2, 2])
    paths["spec_mixed"] = prepare(_batch([5, 40], [3, 16]), [2, -1])
    paths["capture"] = prepare(_batch([5, 9], [3, 3]), capture=True)
    _check_prepare_paths(backend, paths)
