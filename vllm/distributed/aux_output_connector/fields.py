# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Registry-driven capture of auxiliary output fields stored in shared objects.

Each entry in `FIELD_BINDERS` is a callable binder (plain `FieldBinder` or
`FieldSpec`) that returns a `FieldSnapshot` yielding `{array_name: tensor}`
GPU rows `[num_rows, ...]` and optional object metadata. Setting
`tp_collective=True` on a `FieldSpec` runs its snapshot in lockstep on every
TP rank of the output PP stage (e.g. vocab-parallel `topk_logprobs`).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from vllm.config import VllmConfig

HIDDEN_STATES = "hidden_states"
TOPK_LOGPROBS = "topk_logprobs"
TOPK_TOKEN_IDS = "topk_token_ids"


@dataclass(frozen=True, slots=True)
class FieldCaptureContext:
    """Per-step model outputs passed to every registered `FieldSnapshot`."""

    hidden_states: (
        torch.Tensor | tuple[torch.Tensor | None, list[torch.Tensor]] | None
    ) = None
    # The rows to snapshot; None for all of them.
    row_slices: list[slice] | None = None


def _unpack_hidden_states(
    ctx: FieldCaptureContext,
) -> tuple[torch.Tensor | None, list[torch.Tensor] | None]:
    if isinstance(ctx.hidden_states, tuple):
        return ctx.hidden_states
    return ctx.hidden_states, None


FieldSnapshot = Callable[
    [int, FieldCaptureContext], tuple[dict[str, torch.Tensor], dict[str, str]]
]
FieldBinder = Callable[[torch.nn.Module, "VllmConfig"], FieldSnapshot]


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """Callable binder with rank-participation metadata."""

    bind: FieldBinder
    tp_collective: bool = False

    def __call__(
        self, model: torch.nn.Module, vllm_config: VllmConfig
    ) -> FieldSnapshot:
        return self.bind(model, vllm_config)


def select_rows(rows: torch.Tensor, row_slices: list[slice] | None) -> torch.Tensor:
    """The rows of a nonempty `row_slices` in one new tensor; `rows` for None."""
    return rows if row_slices is None else torch.cat([rows[s] for s in row_slices])


def snapshot_field_tensor(
    field: str,
    tensor: torch.Tensor,
    num_rows: int,
    row_slices: list[slice] | None = None,
    *,
    copy: bool = True,
) -> tuple[torch.Tensor, dict[str, str]]:
    """Copy the first `num_rows` rows of `tensor` into a contiguous GPU snapshot.

    NumPy has no native bfloat16 dtype, so bfloat16 rows travel as contiguous
    int16 bit patterns paired with `f"{field}_dtype"` metadata for generic
    restoration by `read_aux_tensors(_batch)`.
    """
    rows = tensor[:num_rows]
    dtype_name = str(rows.dtype).removeprefix("torch.")
    if rows.dtype == torch.bfloat16:
        rows = rows.view(torch.int16)
    if row_slices is not None:
        rows = select_rows(rows, row_slices)
    elif copy:
        rows = rows.clone(memory_format=torch.contiguous_format)
    return rows, {f"{field}_dtype": dtype_name}


def _snapshot_hidden_states(
    num_rows: int,
    ctx: FieldCaptureContext,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    final_hidden, _ = _unpack_hidden_states(ctx)
    if final_hidden is None:
        raise ValueError("enable_return_hidden_states requires LM-head hidden_states.")
    tensor, meta = snapshot_field_tensor(
        HIDDEN_STATES, final_hidden, num_rows, ctx.row_slices
    )
    return {HIDDEN_STATES: tensor}, meta


def _snapshot_hidden_state_layers(
    num_rows: int,
    ctx: FieldCaptureContext,
    *,
    layer_ids: tuple[int, ...],
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    final_hidden, states = _unpack_hidden_states(ctx)
    include_final = layer_ids[-1] == -1
    num_intermediate = len(layer_ids) - int(include_final)
    selected: list[torch.Tensor] = []
    if num_intermediate > 0:
        if states is None or len(states) != num_intermediate:
            raise ValueError("Hidden states do not match the configured layer IDs.")
        if any(state.ndim != 2 or state.shape[0] < num_rows for state in states):
            raise ValueError("Hidden states must cover all scheduled rows.")
        selected.extend(state[:num_rows] for state in states)
    if include_final:
        if final_hidden is None:
            raise ValueError(
                "hidden_state_layer_ids=-1 requires LM-head hidden_states."
            )
        if final_hidden.ndim != 2 or final_hidden.shape[0] < num_rows:
            raise ValueError("Hidden states must cover all scheduled rows.")
        selected.append(final_hidden[:num_rows])
    rows = torch.stack(
        [select_rows(state, ctx.row_slices) for state in selected], dim=1
    )
    tensor, meta = snapshot_field_tensor(HIDDEN_STATES, rows, rows.shape[0], copy=False)
    meta["hidden_state_layer_ids"] = json.dumps(layer_ids)
    return {HIDDEN_STATES: tensor}, meta


def _bind_hidden_states(
    model: torch.nn.Module, vllm_config: VllmConfig
) -> FieldSnapshot:
    layers = getattr(vllm_config.aux_output_config, "hidden_state_layer_ids", None)
    if layers is None:
        return _snapshot_hidden_states
    return partial(_snapshot_hidden_state_layers, layer_ids=tuple(layers))


def _resolve_topk_head(model: torch.nn.Module, k: int) -> tuple[Any, Any]:
    """Locate and validate `(logits_processor, lm_head)` for vocab-parallel top-k."""
    from vllm.model_executor.models.utils import (
        PPMissingLayer,
        resolve_language_model,
        resolve_lm_head,
    )

    target: Any = model
    if getattr(target, "logits_processor", None) is None:
        target = resolve_language_model(target)
    logits_processor = getattr(target, "logits_processor", None)
    lm_head = resolve_lm_head(model, target)
    if (
        lm_head is None
        and not hasattr(target, "lm_head")
        and hasattr(target, "config")
        and getattr(target.config, "tie_word_embeddings", False)
        and hasattr(target, "model")
    ):
        embed = getattr(target.model, "embed_tokens", None)
        if embed is not None:
            from vllm.lora.layers.base import BaseLayerWithLoRA

            if isinstance(embed, BaseLayerWithLoRA):
                embed = embed.base_layer
            if not isinstance(embed, PPMissingLayer):
                lm_head = embed
    if (
        logits_processor is None
        or lm_head is None
        or not hasattr(logits_processor, "get_top_k_tokens")
    ):
        raise ValueError(
            "return_topk_logprobs requires a model exposing "
            "`logits_processor.get_top_k_tokens` and `lm_head`."
        )
    if getattr(logits_processor, "logits_as_input", False):
        raise ValueError(
            "return_topk_logprobs does not support logits_as_input models."
        )
    for limit, label in (
        (getattr(logits_processor, "org_vocab_size", None), "vocab_size"),
        (
            getattr(lm_head, "num_embeddings_per_partition", None),
            "per-TP-rank vocab shard size",
        ),
    ):
        if isinstance(limit, int) and k > limit:
            raise ValueError(f"return_topk_logprobs ({k}) exceeds {label} ({limit}).")
    return logits_processor, lm_head


def _compute_topk_logprobs(
    logits_processor: Any,
    lm_head: Any,
    rows: torch.Tensor,
    k: int,
    chunk_size: int,
) -> dict[str, torch.Tensor]:
    """Compute chunked vocab-parallel top-k token IDs (int32) and logprobs (float32)."""
    num_rows = rows.shape[0]
    if num_rows == 0:
        return {
            TOPK_TOKEN_IDS: torch.empty((0, k), dtype=torch.int32, device=rows.device),
            TOPK_LOGPROBS: torch.empty((0, k), dtype=torch.float32, device=rows.device),
        }
    embedding_bias = getattr(lm_head, "bias", None)
    token_ids: list[torch.Tensor] = []
    logprobs: list[torch.Tensor] = []
    for start in range(0, num_rows, chunk_size):
        ids, values = logits_processor.get_top_k_tokens(
            lm_head,
            rows[start : start + chunk_size],
            k,
            embedding_bias=embedding_bias,
            return_log_probs=True,
        )
        token_ids.append(ids.to(torch.int32))
        logprobs.append(values)
    all_ids = token_ids[0] if len(token_ids) == 1 else torch.cat(token_ids, dim=0)
    all_lps = logprobs[0] if len(logprobs) == 1 else torch.cat(logprobs, dim=0)
    return {
        TOPK_TOKEN_IDS: all_ids.contiguous(),
        TOPK_LOGPROBS: all_lps.contiguous(),
    }


# Per-rank workspace budget for local logits (2 B) + fp32 logsumexp (4 B).
_TOPK_LOGITS_BUDGET_BYTES = 512 << 20
_TOPK_LOGITS_BYTES_PER_ELEM = 6


def _bind_topk_logprobs(
    model: torch.nn.Module, vllm_config: VllmConfig
) -> FieldSnapshot:
    from vllm.v1.worker.gpu.sample.prompt_logprob import TOPK_MAX_ELEMENTS

    k = vllm_config.aux_output_config.return_topk_logprobs
    assert k is not None and k > 0
    logits_processor, lm_head = _resolve_topk_head(model, k)
    tp_size = max(1, int(getattr(lm_head, "tp_size", 1)))
    vocab_per_rank = getattr(lm_head, "num_embeddings_per_partition", None)
    if not isinstance(vocab_per_rank, int) or vocab_per_rank <= 0:
        vocab_per_rank = getattr(logits_processor, "org_vocab_size", 0) or 0
    max_rows_logits = (
        _TOPK_LOGITS_BUDGET_BYTES // (vocab_per_rank * _TOPK_LOGITS_BYTES_PER_ELEM)
        if isinstance(vocab_per_rank, int) and vocab_per_rank > 0
        else TOPK_MAX_ELEMENTS
    )
    chunk_size = max(1, min(max_rows_logits, TOPK_MAX_ELEMENTS // (k * tp_size)))

    def _snapshot(
        num_rows: int, ctx: FieldCaptureContext
    ) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        final_hidden, _ = _unpack_hidden_states(ctx)
        if final_hidden is None:
            raise ValueError("return_topk_logprobs requires LM-head hidden_states.")
        rows = select_rows(final_hidden[:num_rows], ctx.row_slices)
        tensors = _compute_topk_logprobs(logits_processor, lm_head, rows, k, chunk_size)
        return tensors, {}

    return _snapshot


FIELD_BINDERS: dict[str, FieldBinder] = {
    HIDDEN_STATES: _bind_hidden_states,
    TOPK_LOGPROBS: FieldSpec(_bind_topk_logprobs, tp_collective=True),
}


class AuxFieldCapturer:
    """Capture auxiliary fields enabled by `AuxOutputConfig.aux_fields`."""

    def __init__(
        self,
        model: torch.nn.Module,
        vllm_config: VllmConfig,
        *,
        is_output_rank: bool = True,
    ) -> None:
        self._snapshots: dict[str, FieldSnapshot] = {}
        for name in sorted(vllm_config.aux_output_config.aux_fields):
            binder = FIELD_BINDERS[name]
            if is_output_rank or getattr(binder, "tp_collective", False):
                self._snapshots[name] = binder(model, vllm_config)

    @property
    def has_fields(self) -> bool:
        return bool(self._snapshots)

    def snapshot(
        self,
        num_rows: int,
        ctx: FieldCaptureContext | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        """Capture stable GPU snapshots and metadata for all bound fields."""
        capture_ctx = ctx if ctx is not None else FieldCaptureContext()
        tensors: dict[str, torch.Tensor] = {}
        metadata: dict[str, str] = {}
        for take in self._snapshots.values():
            field_tensors, meta = take(num_rows, capture_ctx)
            if capture_ctx.row_slices is not None:
                # Existing custom binders can keep returning full-batch tensors.
                field_tensors = {
                    name: select_rows(tensor, capture_ctx.row_slices)
                    if tensor.shape[0] == num_rows
                    else tensor
                    for name, tensor in field_tensors.items()
                }
            tensors.update(field_tensors)
            if meta:
                metadata.update(meta)
        return tensors, metadata
