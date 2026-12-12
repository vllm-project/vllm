# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

import torch

from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_tp_group,
)
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op


@dataclass
class PCPTokenMapping:
    """Index and padding masks mapping between rank-local and causal global tokens."""

    restore_indices: torch.Tensor
    restore_mask: torch.Tensor
    local_indices: torch.Tensor
    local_mask: torch.Tensor


def pcp_causal_gather(
    hidden_states: torch.Tensor, pcp_size: int, layer_name: str
) -> torch.Tensor:
    gathered = get_pcp_group().all_gather(hidden_states.contiguous(), dim=0)
    metadata = get_forward_context().attn_metadata
    if metadata is None:
        return gathered
    assert isinstance(metadata, dict)
    if layer_name not in metadata:
        return gathered
    pcp = getattr(metadata[layer_name], "pcp", None)
    if pcp is None:
        return gathered
    mask_shape = (-1,) + (1,) * (hidden_states.ndim - 1)
    return gathered.index_select(0, pcp.restore_indices).masked_fill(
        ~pcp.restore_mask.view(mask_shape), 0
    )


def pcp_causal_gather_fake(
    hidden_states: torch.Tensor, pcp_size: int, layer_name: str
) -> torch.Tensor:
    return hidden_states.new_empty(
        (hidden_states.shape[0] * pcp_size, *hidden_states.shape[1:])
    )


def pcp_causal_scatter(
    output: torch.Tensor, pcp_size: int, layer_name: str
) -> torch.Tensor:
    metadata = get_forward_context().attn_metadata
    if metadata is None:
        return output[: output.shape[0] // pcp_size].clone()
    assert isinstance(metadata, dict)
    if layer_name not in metadata:
        return output[: output.shape[0] // pcp_size].clone()
    pcp = getattr(metadata[layer_name], "pcp", None)
    if pcp is None:
        return output[: output.shape[0] // pcp_size].clone()
    mask_shape = (-1,) + (1,) * (output.ndim - 1)
    return output.index_select(0, pcp.local_indices).masked_fill(
        ~pcp.local_mask.view(mask_shape), 0
    )


def pcp_causal_scatter_fake(
    output: torch.Tensor, pcp_size: int, layer_name: str
) -> torch.Tensor:
    return output.new_empty((output.shape[0] // pcp_size, *output.shape[1:]))


direct_register_custom_op(
    op_name="pcp_causal_gather",
    op_func=pcp_causal_gather,
    mutates_args=[],
    fake_impl=pcp_causal_gather_fake,
)
direct_register_custom_op(
    op_name="pcp_causal_scatter",
    op_func=pcp_causal_scatter,
    mutates_args=[],
    fake_impl=pcp_causal_scatter_fake,
)


def _gather_prefill_cache_inputs(
    tensors: tuple[torch.Tensor, ...],
    slot_mapping: torch.Tensor,
    num_decode_tokens: int,
    shard_decode_requests: bool = False,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Gather PCP cache inputs while preserving replicated KV-cache state.

    PCP-only execution shards decode requests across ranks. In that mode each
    rank must gather the other owners' decode KV as well as partitioned prefill
    KV so every PCP rank retains a complete cache replica. DCP execution keeps
    decode requests replicated and uses the legacy prefill-only gather.
    """
    local_num_tokens = tensors[0].shape[0]
    assert all(tensor.shape[0] == local_num_tokens for tensor in tensors)
    assert 0 <= num_decode_tokens <= local_num_tokens

    # Replicated draft decodes use unexpanded slot mappings, even with DP padding.
    if slot_mapping.shape[0] <= local_num_tokens:
        return (
            tuple(tensor[:num_decode_tokens] for tensor in tensors),
            slot_mapping[:num_decode_tokens],
        )

    pcp_group = get_pcp_group()
    pcp_size = pcp_group.world_size
    gathered_slot_mapping = slot_mapping[: pcp_size * local_num_tokens]
    if shard_decode_requests:
        gathered_inputs = tuple(
            pcp_group.all_gather(tensor.contiguous(), dim=0) for tensor in tensors
        )
        return gathered_inputs, gathered_slot_mapping

    if num_decode_tokens == local_num_tokens:
        return tensors, slot_mapping[:num_decode_tokens]

    gathered_prefills = tuple(
        pcp_group.all_gather(tensor[num_decode_tokens:].contiguous(), dim=0)
        for tensor in tensors
    )
    if num_decode_tokens == 0:
        return gathered_prefills, gathered_slot_mapping

    cache_inputs = tuple(
        torch.cat((tensor[:num_decode_tokens], gathered_prefill), dim=0)
        for tensor, gathered_prefill in zip(tensors, gathered_prefills)
    )
    rank_slot_mappings = gathered_slot_mapping.view(pcp_size, local_num_tokens)
    cache_slot_mapping = torch.cat(
        (
            rank_slot_mappings[0, :num_decode_tokens],
            rank_slot_mappings[:, num_decode_tokens:].flatten(),
        )
    )
    return cache_inputs, cache_slot_mapping


def maybe_gather_mla_latent_cache_inputs(
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    slot_mapping: torch.Tensor | None,
    num_decode_tokens: int | None,
    use_pcp: bool,
    pcp_shard_decode_requests: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if not use_pcp or num_decode_tokens is None:
        return kv_c_normed, k_pe, slot_mapping
    assert slot_mapping is not None
    k_pe_flat = k_pe.flatten(start_dim=1)
    (cache_kv_c, cache_k_pe_flat), cache_slot_mapping = _gather_prefill_cache_inputs(
        (kv_c_normed, k_pe_flat),
        slot_mapping,
        num_decode_tokens,
        pcp_shard_decode_requests,
    )
    # GLM MLA has no separate positional key channels. With a zero-width
    # trailing dimension, the token count cannot be inferred from numel().
    cache_k_pe = cache_k_pe_flat.view(cache_kv_c.shape[0], *k_pe.shape[1:])
    return cache_kv_c, cache_k_pe, cache_slot_mapping


def maybe_gather_indexer_k(
    k: torch.Tensor,
    slot_mapping: torch.Tensor,
    num_decode_tokens: int,
    use_pcp: bool,
    pcp_shard_decode_requests: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not use_pcp:
        return k, slot_mapping
    (cache_k,), cache_slot_mapping = _gather_prefill_cache_inputs(
        (k,), slot_mapping, num_decode_tokens, pcp_shard_decode_requests
    )
    return cache_k, cache_slot_mapping


def sync_replicated_decode_rows(
    tensors: tuple[torch.Tensor | None, ...], num_decode_tokens: int
) -> None:
    """Overwrite every PCP rank's decode rows with PCP rank 0's.

    Under PCP+DCP each decode runs on every PCP rank. The copies are not
    bitwise reproducible across ranks and drift apart layer by layer, while DCP
    attends with each rank's own query and writes each decode token's KV from
    its owner's copy. Rank 0's copy is the one that is sampled.
    """
    present = [t for t in tensors if t is not None]
    rows = torch.cat([t[:num_decode_tokens] for t in present], dim=-1)
    get_pcp_group().broadcast(rows, src=0)
    for t, r in zip(present, rows.split([t.shape[-1] for t in present], dim=-1)):
        t[:num_decode_tokens].copy_(r)


def finalize_mla_pcp_decode(
    output: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    if output.shape[1] < num_heads:
        output = get_pcp_group().all_gather(output, dim=1)
    elif output.shape[1] > num_heads:
        head_start = get_tp_group().rank_in_group * num_heads
        output = output[:, head_start : head_start + num_heads]
    return output
