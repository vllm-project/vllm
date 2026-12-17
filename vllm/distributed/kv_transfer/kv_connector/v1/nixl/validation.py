# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validation of a remote NIXL peer against the local worker's layout."""

from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    StateLayout,
)
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout, MambaSpec

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )

logger = init_logger(__name__)


def validate_remote_parallel_config(
    local_pcp_size: int, local_dcp_size: int, agent_metadata: NixlAgentMetadata
) -> None:
    remote_pcp_size = agent_metadata.pcp_size
    remote_dcp_size = agent_metadata.dcp_size
    if remote_pcp_size > 1 and remote_dcp_size not in (1, remote_pcp_size):
        raise NotImplementedError(
            "Remote NixlConnector PCP+DCP does not span the full PCP group. "
            f"Remote PCP/DCP={remote_pcp_size}/{remote_dcp_size}."
        )
    # Replicated-KV PCP peers expose PCP rank 0 for transfers and notifications.
    # The remaining PCP ranks report send completions locally.
    if (local_pcp_size > 1 and local_dcp_size == 1 and remote_dcp_size > 1) or (
        remote_pcp_size > 1 and remote_dcp_size == 1 and local_dcp_size > 1
    ):
        raise NotImplementedError(
            "Replicated PCP cannot be paired with a DCP-sharded NIXL peer. "
            f"Local PCP/DCP={local_pcp_size}/{local_dcp_size}; "
            f"remote PCP/DCP={remote_pcp_size}/{remote_dcp_size}."
        )


def validate_csa_linear_tp_layout(
    local_tp_size: int, remote_tp_size: int, total_kv_heads: int
) -> None:
    """Reject P/D pairs whose main-KV pages have different head layouts.

    A rank at TP < total KV heads holds several heads per page, while a
    rank at TP >= total KV heads holds exactly one (replicated beyond
    that). CSA-linear pages are shared tensors that transfer as whole
    block units, so endpoints on opposite sides of that boundary lay
    them out differently and cannot exchange them.
    """
    if (local_tp_size < total_kv_heads) != (remote_tp_size < total_kv_heads):
        raise ValueError(
            "CSA-linear NIXL requires both endpoints on the same side of "
            f"the KV-head sharding boundary ({total_kv_heads} KV heads): "
            f"got local TP {local_tp_size}, remote TP {remote_tp_size}."
        )


def validate_push_block_sizes(
    worker: "NixlBaseConnectorWorker", agent_metadata: NixlAgentMetadata
) -> None:
    local = (worker.block_size, worker._physical_blocks_per_logical_kv_block)
    remote = (
        agent_metadata.block_size,
        max(agent_metadata.physical_blocks_per_group, default=1),
    )
    if local != remote:
        raise NotImplementedError(
            "NixlPushConnector requires identical P/D block sizes. Kernel "
            "block size and kernel blocks per logical block: local "
            f"{local}, remote engine {agent_metadata.engine_id} {remote}."
        )


def check_remote_pp_supported(
    worker: "NixlBaseConnectorWorker", nixl_agent_meta: NixlAgentMetadata
) -> None:
    """Refuse layouts that per-stage pulls from a pipeline-parallel producer
    do not support. Under HMA a stage may hold no layer of a cache group (a
    draft's group on the stages before the last); it then has no pair of
    that group, so its reads skip the group."""
    if (
        worker._has_packed_cache
        or KVCacheLayout[nixl_agent_meta.kv_cache_layout].is_block_outermost
    ):
        raise NotImplementedError(
            "NixlConnector (pull) does not support PP with packed KV cache layouts "
            f"(local {worker.kv_cache_layout}, "
            f"remote {nixl_agent_meta.kv_cache_layout}). "
            "Use supported non-packed layouts on both endpoints; "
            "NixlPushConnector has separate packed PP restrictions."
        )
    if (
        worker.pp_size > 1
        or (worker._is_hma_required and (worker.use_mla or worker._is_csa_linear))
        or worker.dcp_size > 1
        or nixl_agent_meta.dcp_size > 1
        or worker._mixed_mem_types
    ):
        raise NotImplementedError(
            "Pulling KV from a pipeline-parallel producer requires a PP=1 "
            "consumer without DCP or mixed-memory KV caches, and no MLA or "
            "CSA-linear caches under HMA."
        )


def validate_checkpoint_import(
    worker: "NixlBaseConnectorWorker",
    remote: NixlAgentMetadata,
    tp_size: int,
) -> None:
    """Check typed state and shard geometry before preparing a partial READ."""
    if remote.checkpoint_depth != worker.vllm_config.num_speculative_tokens:
        raise ValueError(
            "Checkpoint import requires a one-way Pull kv_producer with "
            "materialized state and matching speculative depth"
        )
    for name, (local, _) in worker._layer_views.items():
        group = remote.layer_group_ids[name]
        if not worker._is_state_group(group):
            continue
        views = remote.layer_meta_tensors.get(name, {})
        spec = worker._checkpoint_layers.get(name) or worker._layer_specs[name]
        layout = remote.state_layouts.get(name)
        if not isinstance(
            spec, (MambaSpec, AttentionSpec)
        ) or layout != StateLayout.from_spec(spec):
            raise ValueError(f"Incompatible state layout for {name} (shape or dtype)")
        if isinstance(spec, MambaSpec) and not spec.tp_replicated:
            # Unlike replicated heads, every shard contributes distinct data.
            if views.keys() != local.keys() or any(
                len(shape) != local[key].ndim
                or shape[1] * tp_size != local[key].size(1) * worker.transfer_tp_size
                or shape[2:] != local[key].shape[2:]
                for key, (_, shape, _) in views.items()
            ):
                raise ValueError(f"Incompatible checkpoint for {name}")
            continue
        # Circular buffers and replicated states move whole, at equal capacity.
        if views.keys() != local.keys() or any(
            shape[1:] != local[key].shape[1:] for key, (_, shape, _) in views.items()
        ):
            raise ValueError(f"Incompatible state layout for {name}")


def token_slice_incompatibility(
    worker: "NixlBaseConnectorWorker", remote: NixlAgentMetadata, pp_size: int
) -> str | None:
    """Reason a hybrid pull cannot pair tokens directly in the native layouts."""
    if (
        worker.use_mla
        or worker.use_host_buffer
        or worker._bidirectional_kv_xfer_enabled
        or worker.kv_transfer_config.kv_role != "kv_consumer"
        or pp_size != 1
        or worker.pp_size != 1
        or worker.dcp_size != 1
        or remote.dcp_size != 1
        or worker.pcp_size != 1
        or remote.pcp_size != 1
        or remote.kv_cache_layout != worker.transfer_kv_cache_layout
        or remote.layer_group_ids
        != worker.kv_cache_config.transfer_group_index_by_layer
        or len(remote.physical_blocks_per_group) != len(worker._group_spec_types)
    ):
        return (
            "Direct token slices require one-way hybrid Pull with PP=PCP=DCP=1 "
            "and matching KV layout and groups"
        )
    has_attention = False
    for name, (local, _) in worker._layer_views.items():
        group = remote.layer_group_ids[name]
        if worker._is_state_group(group):
            if (
                worker._physical_blocks_per_group[group] != 1
                or remote.physical_blocks_per_group[group] != 1
            ):
                return f"Expected one physical block per state for {name}"
            continue
        views = remote.layer_meta_tensors.get(name, {})
        spec = worker._layer_specs[name]
        # An integral number of states per block on both sides also makes
        # their greatest common divisor a whole number of compression groups.
        if (
            not isinstance(spec, AttentionSpec)
            or local.keys() != {""}
            or views.keys() != {""}
            or len(views[""][1]) != local[""].ndim
            or local[""].size(2) * spec.tokens_per_state != worker.block_size
            or views[""][1][2] * spec.tokens_per_state != remote.block_size
        ):
            return f"Incompatible block size or tokens_per_state for {name}"
        has_attention = True
    return None if has_attention else "No paged attention to pair"


def validate_remote_agent_handshake(
    worker: "NixlBaseConnectorWorker",
    nixl_agent_meta: NixlAgentMetadata,
    remote_tp_size: int,
    remote_dcp_size: int = 1,
    direct_token_slices: bool = False,
):
    """Validate the remote agent handshake metadata ensuring the
    invariants hold true."""
    remote_engine_id = nixl_agent_meta.engine_id

    assert worker.transfer_topo is not None
    remote_info = worker.transfer_topo.get_engine_info(remote_engine_id)
    assert remote_info.remote_tp_size == remote_tp_size
    assert remote_info.remote_dcp_size == remote_dcp_size
    # DCP sizes must divide one another; this is what keeps the
    # read-slicing math in pull_worker a closed form.
    assert (
        worker.dcp_size % remote_dcp_size == 0 or remote_dcp_size % worker.dcp_size == 0
    ), (
        f"DCP sizes must divide one another: local={worker.dcp_size}, "
        f"remote={remote_dcp_size} (engine {remote_engine_id})."
    )
    if worker._TRANSFER_MODE == "push" and worker.dcp_size != remote_dcp_size:
        # Push pairs rank to rank and block to block, like no DCP; unequal
        # shard counts have no such pairing.
        raise NotImplementedError(
            "NIXL push mode requires the same DCP size on both sides: "
            f"local={worker.dcp_size}, remote={remote_dcp_size}."
        )
    remote_physical_per_logical = max(
        nixl_agent_meta.physical_blocks_per_group, default=1
    )
    # DCP shares out a request's logical blocks among ranks, and they are only
    # paired with blocks of the same size.
    if (worker.dcp_size > 1 or remote_dcp_size > 1) and (
        worker.block_size * worker._physical_blocks_per_logical_kv_block
        != nixl_agent_meta.block_size * remote_physical_per_logical
    ):
        raise NotImplementedError("DCP requires matching P/D logical block sizes")
    if worker._has_mamba and worker.dcp_size != remote_dcp_size:
        raise RuntimeError(
            "Hybrid MLA+Mamba NIXL transfers require matching DCP sizes, "
            f"got local={worker.dcp_size}, remote={remote_dcp_size}."
        )
    if worker._dcp_replicated_groups and (
        worker.dcp_size > 1 or (remote_dcp_size > 1 and worker._TRANSFER_MODE != "pull")
    ):
        raise NotImplementedError(
            "NIXL with a DCP-replicated MLA draft cache only supports "
            "pulling from a DCP prefill into a non-DCP decode: "
            f"local DCP={worker.dcp_size}, remote DCP={remote_dcp_size}, "
            f"transfer_mode={worker._TRANSFER_MODE}."
        )

    block_size_ratio = worker.transfer_topo.block_size_ratio(nixl_agent_meta.block_size)
    groups_match = worker._groups_match(remote_engine_id)
    if not groups_match and worker._TRANSFER_MODE == "pull":
        # Blocks pair by group pair; these were never validated with a
        # remote that puts some layer in another cache group.
        if worker.block_size != nixl_agent_meta.block_size:
            raise NotImplementedError(
                "Different NIXL cache-group layouts require matching physical "
                "block sizes"
            )
        if (
            worker.dcp_size > 1 or remote_dcp_size > 1
        ) and worker._dcp_replicated_groups:
            raise NotImplementedError(
                "Different NIXL cache-group layouts with DCP do not support "
                "DCP-replicated MLA draft groups"
            )
    if (
        (worker.dcp_size > 1 or remote_dcp_size > 1)
        and not groups_match
        and (
            worker._physical_blocks_per_logical_kv_block != 1
            or remote_physical_per_logical != 1
        )
    ):
        raise NotImplementedError(
            "Different NIXL cache-group layouts with DCP require matching "
            "logical and physical block sizes"
        )
    # Only position-based pairing can skip a local hit with unequal page counts.
    if (
        worker._has_mamba
        and remote_physical_per_logical != worker._physical_blocks_per_logical_kv_block
        and worker.vllm_config.cache_config.enable_prefix_caching
        and not direct_token_slices
    ):
        raise RuntimeError(
            "Prefix caching with heterogeneous physical_blocks_per_logical "
            "is not supported for Mamba hybrid models. "
            f"Local: {worker._physical_blocks_per_logical_kv_block}, "
            f"Remote: {remote_physical_per_logical}. "
            "Disable prefix caching with --disable-prefix-caching."
        )

    if block_size_ratio != 1:
        # Heterogeneous block sizes transfer at remote-block granularity;
        # the untransferred tail of the last local attention block is
        # zeroed in the receive post-process, and mamba state pages
        # transfer 1:1 (never sub-split).
        assert not worker.use_host_buffer, (
            "Heterogeneous block sizes are not supported with host buffer"
        )
    kv_cache_layout = worker.transfer_kv_cache_layout
    # The layout orders a block's heads and tokens, which a single head
    # (e.g. MLA's latent) does not distinguish.
    multi_head = any(
        isinstance(spec, AttentionSpec) and spec.num_heads > 1
        for spec in worker._layer_specs.values()
    )
    if multi_head and nixl_agent_meta.kv_cache_layout != kv_cache_layout:
        if (
            worker.kv_transfer_config.enable_permute_local_kv
            and nixl_agent_meta.kv_cache_layout == "LBHNC"
            and kv_cache_layout == "LBNHC"
        ):
            logger.info(
                "Remote is LBHNC and local is LBNHC, enabled additional permute "
                "on local device KV."
            )
            assert not worker._is_hma_required, (
                "HMA does not support block size post processing"
            )
            worker.enable_permute_local_kv = True
        else:
            raise RuntimeError(
                "Heterogeneous TP expects same kv_cache_layout (local "
                f"{kv_cache_layout}, remote {nixl_agent_meta.kv_cache_layout}). "
                "Or enable experimental feature to receive LBHNC into a local "
                "LBNHC cache by setting 'enable_permute_local_kv'=True "
                "in --kv-transfer-config."
            )
    # if remote_agent used attn is not same as local,
    # hint heterogenuous attn post process
    if (
        nixl_agent_meta.attn_backend_name != worker.backend_name
        and worker.backend_name in ["CPU_ATTN"]
    ):
        if worker._is_hma_required:
            raise RuntimeError(
                "heterogeneous attn post process is not supported with HMA"
            )
        logger.info(
            "[Experimental] CPU_ATTN backend is used, "
            "hint heterogeneous attn post process"
        )
        worker.enable_heterogeneous_attn_post_process = True

    # Block lengths are checked against the specs in _tp_byte_ranges.
    # TP workers that handhshake with same remote have same #blocks.
    assert worker.dst_num_blocks[remote_engine_id] == nixl_agent_meta.num_blocks
    num_remote_regions = len(nixl_agent_meta.kv_caches_base_addr)
    if nixl_agent_meta.region_num_blocks is not None:
        assert len(nixl_agent_meta.region_num_blocks) == num_remote_regions
    assert len(nixl_agent_meta.block_strides) == num_remote_regions
    if nixl_agent_meta.region_group_ids is not None:
        assert len(nixl_agent_meta.region_group_ids) == num_remote_regions
    if nixl_agent_meta.region_mem_types is not None:
        assert len(nixl_agent_meta.region_mem_types) == num_remote_regions
