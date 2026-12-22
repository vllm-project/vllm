# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in eager prefill for the V4.1 Flash TP8 layout on SM80.

Scope the choice to one target layer call. Draft layers and graph replay
do not inherit a mode from an earlier step, even if that step failed.
"""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.config.compilation import CompilationMode

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

_KERNELS = {
    "compact": "dsv41_sm80_candidate_logits",
    "mqa": "dsv41_sm80_mqa_logits",
    "mhc": "dsv41_sm80_mhc_post_norm",
    "marlin": "dsv41_sm80_routes",
}
_OFF: frozenset[str] = frozenset()
_layer = ContextVar[tuple[frozenset[str], int]]("ds41_prefill", default=(_OFF, -1))


def requested_ops(additional_config: object) -> frozenset[str]:
    if not isinstance(additional_config, dict):
        return _OFF
    names = additional_config.get("sm80_prefill", [])
    if not isinstance(names, list) or any(
        not isinstance(name, str) or name not in _KERNELS for name in names
    ):
        raise ValueError(f"sm80_prefill must be a list drawn from {list(_KERNELS)}")
    return frozenset(names)


def prefill_ops(config: "VllmConfig") -> frozenset[str]:
    names = requested_ops(config.additional_config)
    if not names:
        return _OFF

    from .specialized_decode.ampere import is_ampere

    p = config.parallel_config
    hf = config.model_config.hf_config
    if not (
        is_ampere()
        and p.tensor_parallel_size == 8
        and p.pipeline_parallel_size == p.data_parallel_size == 1
        and p.prefill_context_parallel_size == p.decode_context_parallel_size == 1
        and not p.enable_expert_parallel
        and not p.use_ubatching
        and config.lora_config is None
        and not envs.VLLM_BATCH_INVARIANT
        and config.compilation_config.mode == CompilationMode.NONE
        and hf.hidden_size == 5120
        and hf.num_hidden_layers == 40
        and tuple(hf.kv_source_layer_ids) == (2, 8, 14, 20)
        and hf.candidate_source_layer_id == 20
        and hf.index_n_heads == 32
        and hf.index_head_dim == 128
    ):
        raise ValueError(
            "sm80_prefill requires V4.1 Flash on SM80, TP8, no other parallelism, "
            "LoRA, microbatching, batch invariance or torch.compile"
        )
    if "compact" in names and not (
        config.kernel_config.sparse_indexer_topk_backend == "auto"
        and hf.index_topk == 512
        and hf.candidate_topk_blocks == 2048
        and hf.candidate_block_size == 8
        and tuple(hf.index_source_layer_ids) == (2, 8, 14, 20, 24, 28, 32, 36)
        and all(hf.compress_ratios[i] == 1 for i in (20, 24, 28, 32, 36))
    ):
        raise ValueError(
            "compact requires the Flash 2048 x 8 candidate layout, "
            "index_topk=512 and sparse_indexer_topk_backend=auto"
        )
    for name in names:
        if not hasattr(torch.ops._C, _KERNELS[name]):
            raise RuntimeError(f"Rebuild vLLM with SM80 support for {_KERNELS[name]}")
    return names


def step_ops(
    requested: frozenset[str],
    metadata: "DeepseekSparseSWAMetadata | None",
    *,
    capturing: bool,
) -> frozenset[str]:
    if capturing or metadata is None or not metadata.num_prefill_tokens:
        return _OFF
    if metadata.num_decode_tokens:
        # Only the candidate scorer explicitly slices away the decode rows.
        return requested.intersection(("compact",))
    return requested


@contextmanager
def layer_scope(enabled: frozenset[str], index: int) -> Generator[None, None, None]:
    token = _layer.set((enabled, index))
    try:
        yield
    finally:
        _layer.reset(token)


def use_grouped_mqa() -> bool:
    enabled, index = _layer.get()
    return "mqa" in enabled and index in (2, 8, 14)


def use_mhc() -> bool:
    enabled, index = _layer.get()
    # The last KV source can still mix a full prefill without bounded replay.
    return "mhc" in enabled and 0 <= index <= 20


def use_marlin() -> bool:
    enabled, index = _layer.get()
    return "marlin" in enabled and 0 <= index < 20


def use_compact() -> bool:
    return "compact" in _layer.get()[0]
