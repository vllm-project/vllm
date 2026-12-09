# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A native backend instance outlives its steps. `__init__` sets what is fixed
for its lifetime; `prepare` must assign every other attribute on every path,
or a step reads what an earlier step left behind, and must not reassign what
`__init__` set."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.v1.attention.test_triton_attn_metadata_builder import (
    TRITON_BACKENDS,
    _draft_backend,
)
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_standard_kv_cache_spec,
    create_vllm_config,
)
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
from vllm.v1.attention.backends.rocm_attn import RocmAttentionBackend
from vllm.v1.attention.backends.rocm_octave_attn import RocmOctaveAttentionBackend
from vllm.v1.attention.backends.xpu_attn import XpuAttentionBackend
from vllm.v1.kv_cache_interface import AttentionSpec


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


@pytest.mark.parametrize("rswa_window", [None, 64])
def test_flash_attn_prepare_assigns_the_same_state_on_every_path(
    monkeypatch, rswa_window
):
    vllm_config = create_vllm_config()
    monkeypatch.setattr(type(vllm_config.model_config), "rswa_window", rswa_window)
    spec = create_standard_kv_cache_spec(vllm_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = FlashAttentionBackend(spec, ["layer.0"], vllm_config, device)

    def prepare(batch: BatchSpec, capture: bool = False) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, spec.block_size, device)
        if rswa_window is not None:
            common.rswa_prefix_lens = torch.zeros(
                batch.batch_size, dtype=torch.int32, device=device
            )
        return lambda: backend.prepare(common, for_cudagraph_capture=capture)

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["capture"] = prepare(BATCHES["decode"], capture=True)
    _check_prepare_paths(backend, paths)


@pytest.mark.parametrize(
    "backend_cls", [RocmAttentionBackend, RocmOctaveAttentionBackend]
)
def test_rocm_prepare_assigns_the_same_state_on_every_path(backend_cls):
    vllm_config = create_vllm_config()
    spec = create_standard_kv_cache_spec(vllm_config)
    backend = backend_cls(spec, ["layer.0"], vllm_config, torch.device("cpu"))

    def prepare(batch: BatchSpec, capture: bool = False) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, spec.block_size, "cpu")
        return lambda: backend.prepare(common, for_cudagraph_capture=capture)

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["capture"] = prepare(BATCHES["decode"], capture=True)
    _check_prepare_paths(backend, paths)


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


def test_xpu_prepare_assigns_the_same_state_on_every_path():
    vllm_config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, cp_kv_cache_interleave_size=1
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
    )
    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    backend = XpuAttentionBackend(spec, ["layer.0"], vllm_config, torch.device("cpu"))

    def prepare(batch: BatchSpec) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, 16, "cpu")
        return lambda: backend.prepare(common)

    _check_prepare_paths(
        backend, {name: prepare(batch) for name, batch in BATCHES.items()}
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer needs CUDA")
@pytest.mark.parametrize("use_trtllm_attention", [None, False])
def test_flashinfer_prepare_assigns_the_same_state_on_every_path(
    monkeypatch, use_trtllm_attention
):
    pytest.importorskip("flashinfer")
    from vllm.config import set_current_vllm_config
    from vllm.v1.attention.backends import flashinfer
    from vllm.v1.attention.backends.utils import PerLayerParameters

    monkeypatch.setattr(
        flashinfer,
        "get_per_layer_parameters",
        lambda *args: {
            "layer.0": PerLayerParameters(
                window_left=-1, logits_soft_cap=0.0, sm_scale=0.125
            )
        },
    )
    vllm_config = create_vllm_config()
    vllm_config.attention_config.use_trtllm_attention = use_trtllm_attention
    spec = create_standard_kv_cache_spec(vllm_config)
    device = torch.device("cuda")
    with set_current_vllm_config(vllm_config):
        backend = flashinfer.FlashInferBackend(spec, ["layer.0"], vllm_config, device)

    def prepare(batch: BatchSpec, capture: bool = False) -> Callable[[], None]:
        common = create_common_attn_metadata(batch, spec.block_size, device)

        def run() -> None:
            with set_current_vllm_config(vllm_config):
                backend.prepare(common, for_cudagraph_capture=capture)

        return run

    paths = {name: prepare(batch) for name, batch in BATCHES.items()}
    paths["capture"] = prepare(BATCHES["decode"], capture=True)
    _check_prepare_paths(backend, paths)
