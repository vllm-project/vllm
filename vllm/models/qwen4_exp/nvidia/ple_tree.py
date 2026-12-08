# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-node PLE short-conv state slots for tree speculative decoding (q38 r19).

With a static draft tree (``speculative_token_tree``) the PLE short convolution keeps
one window per draft node: column i of a spec request's PLE state slots holds the last
``(kernel - 1) * dilation`` inputs ending at node i, at offset 0, and a step reads the
committed window from column ``num_accepted_tokens - 1`` (TREE_INTERFACE.md). After
prefill, column 0 holds the last inputs at offset 0, which is what the prefill writeback
leaves there.

The slots are the request's row of the PLE KV-cache group's block table (1 +
num_speculative_tokens blocks per request with prefix caching and ReplaySSM disabled),
but the PLE metadata builder keeps only column 0 for spec-decode requests. The model
state attaches the group's block table to the PLE layers' metadata
(``attach_tree_block_tables``) and the layer takes its spec requests' rows
(``tree_state_indices``). In a pure spec-decode batch these are a view of the persistent
block-table buffer, so a FULL CUDA graph captured with them reads the current step's
slots on replay.

Dynamic trees (``speculative_token_tree = "dynamic:N:D[:W]"``): ``verify_tree()`` is a
``DynamicTreeSpec`` and the verify batch's per-request topology is ``batch_topology()``
(row r = batch row r). The n-gram ids take it as is; the short convolution takes the
spec requests' rows (``tree_conv_kwargs``).
"""

import dataclasses
from typing import Any

import torch

from vllm.v1.worker.gpu.spec_decode.tree import batch_topology, verify_tree

TREE_BLOCK_TABLE_ATTR = "q38_tree_block_table"


def attach_tree_block_tables(
    attn_metadata: dict[str, Any],
    attn_groups: list[list[Any]],
    block_tables: tuple[torch.Tensor, ...],
) -> None:
    """Attach each PLE layer's block table (this batch's rows) to its metadata."""
    from vllm.v1.attention.backends.short_conv_attn import (
        PleShortConvAttentionBackend,
    )

    for group_id, groups in enumerate(attn_groups):
        for group in groups:
            if not issubclass(group.backend, PleShortConvAttentionBackend):
                continue
            for layer_name in group.layer_names:
                metadata = attn_metadata.get(layer_name)
                if metadata is not None:
                    setattr(metadata, TREE_BLOCK_TABLE_ATTR, block_tables[group_id])


def tree_state_indices(metadata: Any, num_nodes: int) -> torch.Tensor:
    """State slots [num_spec_decodes, num_nodes] of the spec requests' nodes."""
    block_table = getattr(metadata, TREE_BLOCK_TABLE_ATTR, None)
    if block_table is None:
        raise RuntimeError(
            "Tree speculative decoding: the PLE metadata carries no block table. "
            "Disable prefix caching and ReplaySSM so the request keeps "
            "one PLE state block per tree node."
        )
    if block_table.shape[1] < num_nodes:
        raise RuntimeError(
            f"Tree speculative decoding needs {num_nodes} PLE state slots per "
            f"request, the block table has {block_table.shape[1]} columns"
        )
    spec_req_idx = _spec_request_rows(metadata, block_table.device)
    if spec_req_idx is None:
        # Spec request i is batch row i; graph-padded rows are null blocks.
        return block_table[: metadata.num_spec_decodes, :num_nodes]
    return block_table[spec_req_idx, :num_nodes]


def _spec_request_rows(metadata: Any, device: torch.device) -> torch.Tensor | None:
    """Batch rows of the spec requests; None when spec request i is batch row i
    (a pure spec-decode batch)."""
    if metadata.num_decodes == 0 and metadata.num_prefills == 0:
        return None
    # Mixed batch: the builder's spec requests (draft count >= 0), batch order.
    from vllm.utils.torch_utils import async_tensor_h2d

    spec_mask = metadata.num_decode_draft_tokens_cpu[: metadata.num_reqs] >= 0
    spec_req_idx = spec_mask.nonzero(as_tuple=True)[0]
    assert spec_req_idx.numel() == metadata.num_spec_decodes
    return async_tensor_h2d(spec_req_idx, device=device)


def verify_tree_kwargs() -> dict[str, Any]:
    """Topology argument of the PLE tree kernels for the current forward, with
    rows = batch rows: {} outside a tree verify, {"tree": SpecTree} for a static
    tree, {"topology": batch_topology()} for a dynamic tree."""
    spec_tree = verify_tree()
    if spec_tree is None:
        return {}
    if not getattr(spec_tree, "is_dynamic", False):
        return {"tree": spec_tree}
    topology = batch_topology()
    if topology is None:
        raise RuntimeError(
            "Dynamic tree verify without a batch topology: the model runner "
            "publishes it with set_batch_topology() before the target forward."
        )
    if topology.num_nodes != spec_tree.num_nodes:
        raise RuntimeError(
            f"batch topology has {topology.num_nodes} nodes, the dynamic tree "
            f"{spec_tree.num_nodes}"
        )
    return {"topology": topology}


def tree_conv_kwargs(metadata: Any) -> dict[str, Any]:
    """verify_tree_kwargs() for the spec-request rows of the short convolution:
    a dynamic tree's topology rows are taken in spec-request order."""
    kwargs = verify_tree_kwargs()
    topology = kwargs.get("topology")
    if topology is not None:
        rows = _spec_request_rows(metadata, topology.depth.device)
        if rows is not None:
            kwargs["topology"] = dataclasses.replace(
                topology,
                parent=topology.parent[rows],
                depth=topology.depth[rows],
                anc=topology.anc[rows],
                children=topology.children[rows],
            )
    return kwargs


__all__ = [
    "TREE_BLOCK_TABLE_ATTR",
    "attach_tree_block_tables",
    "tree_conv_kwargs",
    "tree_state_indices",
    "verify_tree_kwargs",
]
