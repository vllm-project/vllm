# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step routing for the Qwen3 ROCm specialized decode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def layer_attn_metadata(attn_metadata: Any, layer_name: str | None) -> Any:
    if attn_metadata is None or isinstance(attn_metadata, list):
        return None
    if isinstance(attn_metadata, dict):
        if layer_name is None:
            return next(iter(attn_metadata.values()), None)
        return attn_metadata.get(layer_name)
    return attn_metadata


@dataclass(frozen=True, slots=True)
class StepDecision:
    use_specialized: bool
    reason: str = ""
    num_rows: int = 1
    block_table: torch.Tensor | None = None
    slot_mapping: torch.Tensor | None = None
    seq_lens: torch.Tensor | None = None


def decide_step(
    *,
    config,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor | None,
    intermediate_tensors: object | None,
    inputs_embeds: torch.Tensor | None,
    metadata: object,
    layer_name: str | None,
    slot_mapping: torch.Tensor | None = None,
) -> StepDecision:
    layer_metadata = layer_attn_metadata(metadata, layer_name)
    num_decodes = getattr(layer_metadata, "num_decodes", None)
    num_prefills = getattr(layer_metadata, "num_prefills", None)
    if not isinstance(num_decodes, int) or num_decodes not in config.widths:
        return StepDecision(False, f"num_decodes={num_decodes}")
    if num_prefills not in (0,):
        return StepDecision(False, f"num_prefills={num_prefills}")
    if input_ids is None:
        return StepDecision(False, "input_ids_missing")
    if positions is None:
        return StepDecision(False, "positions_missing")
    if intermediate_tensors is not None:
        return StepDecision(False, "intermediate_tensors_present")
    if inputs_embeds is not None:
        return StepDecision(False, "inputs_embeds_present")
    if input_ids.dtype != torch.int32:
        return StepDecision(False, f"input_ids_dtype={input_ids.dtype}")
    if positions.dtype != torch.int64:
        return StepDecision(False, f"positions_dtype={positions.dtype}")
    if input_ids.numel() != num_decodes:
        return StepDecision(False, f"token_count={input_ids.numel()}")
    if positions.numel() != num_decodes:
        return StepDecision(False, f"position_count={positions.numel()}")
    if getattr(layer_metadata, "max_query_len", None) != 1:
        return StepDecision(
            False, f"max_query_len={getattr(layer_metadata, 'max_query_len', None)}"
        )
    if getattr(layer_metadata, "num_actual_tokens", None) != num_decodes:
        return StepDecision(
            False,
            f"num_actual_tokens={getattr(layer_metadata, 'num_actual_tokens', None)}",
        )
    block_table = getattr(layer_metadata, "block_table", None)
    if slot_mapping is None:
        slot_mapping = getattr(layer_metadata, "slot_mapping", None)
    seq_lens = getattr(layer_metadata, "seq_lens", None)
    if (
        block_table is None
        or block_table.dtype != torch.int32
        or block_table.dim() != 2
        or block_table.size(0) != num_decodes
        or not block_table.is_contiguous()
    ):
        return StepDecision(False, "block_table_invalid")
    if (
        slot_mapping is None
        or slot_mapping.dtype != torch.int64
        or slot_mapping.dim() != 1
        or slot_mapping.numel() != num_decodes
    ):
        return StepDecision(False, "slot_mapping_invalid")
    if slot_mapping.device.type == "cpu":
        min_slot = int(slot_mapping.min().item())
        if min_slot < 0:
            return StepDecision(False, f"slot_mapping={min_slot}")
    if (
        seq_lens is None
        or seq_lens.dtype != torch.int32
        or seq_lens.dim() != 1
        or seq_lens.numel() != num_decodes
    ):
        return StepDecision(False, "seq_lens_invalid")
    seq_lens_cpu = getattr(layer_metadata, "seq_lens_cpu", None)
    if seq_lens_cpu is None and seq_lens.device.type == "cpu":
        seq_lens_cpu = seq_lens
    seq_len_gate: int | None
    if seq_lens_cpu is not None:
        seq_len_gate = int(seq_lens_cpu[:num_decodes].min().item())
    else:
        seq_len_gate = getattr(layer_metadata, "max_seq_len", None)
    if isinstance(seq_len_gate, int) and seq_len_gate < config.min_seq_len:
        return StepDecision(False, f"seq_len={seq_len_gate}")
    return StepDecision(
        True,
        num_rows=num_decodes,
        block_table=block_table,
        slot_mapping=slot_mapping,
        seq_lens=seq_lens,
    )
