# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Import materialized GDN checkpoints into page-local ReplaySSM caches."""

from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, byte_view
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    ReplicatedStateLayout,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )


def gdn_checkpoint_dtypes(
    worker: "NixlBaseConnectorWorker",
) -> dict[str, tuple[str, str]] | None:
    """Advertise only ordinary, materialized GDN states on one-way producers."""
    if not worker._has_mamba or worker._TRANSFER_MODE != "pull":
        return None
    transfer = worker.kv_transfer_config
    if (
        transfer.kv_role != "kv_producer"
        or worker._bidirectional_kv_xfer_enabled
        or worker.vllm_config.cache_config.use_replayssm
        or transfer.kv_buffer_device != "cuda"
        or transfer.enable_kv_checksum
    ):
        return None
    return {
        name: (str(spec.dtypes[0]), str(spec.dtypes[1]))
        for name, spec in worker._layer_specs.items()
        if isinstance(spec, MambaSpec)
        and spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN
        and len(spec.shapes) == 2
        and not spec.tp_replicated
    } or None


def replicated_state_layout(spec: MambaSpec) -> ReplicatedStateLayout:
    return tuple(
        (shape, str(dtype))
        for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True)
    )


class GDNReplaySSMImport:
    """One receiver's transfer views and local tracker rows."""

    def __init__(self, worker: "NixlBaseConnectorWorker"):
        from vllm.model_executor.layers.mamba.mamba_utils import create_gdn_state_spec

        self.views: dict[str, dict[str, torch.Tensor]] = {}
        self.dtypes: dict[str, tuple[str, str]] = {}
        self.trackers: dict[int, list[torch.Tensor]] = defaultdict(list)
        self.circular_groups = {
            i
            for i, group in enumerate(worker.kv_cache_config.transfer_groups)
            if issubclass(group.manager_cls, CircularBufferManager)
        }
        groups = worker.kv_cache_config.transfer_group_index_by_layer
        for name, spec in worker._layer_specs.items():
            if (
                not isinstance(spec, MambaSpec)
                or spec.mamba_type != MambaAttentionBackendEnum.GDN_ATTN
            ):
                continue
            if (
                spec.tp_replicated
                or len(spec.shapes) not in (2, 6)
                or len(spec.shapes) != len(spec.dtypes)
                or worker._physical_blocks_per_group[groups[name]] != 1
            ):
                raise ValueError(f"Expected a GDN ReplaySSM page for {name}")
            self.dtypes[name] = (str(spec.dtypes[0]), str(spec.dtypes[1]))
            if len(spec.shapes) == 2:
                continue
            if spec.shapes[-1] != (2,) or spec.dtypes[-1] != torch.int32:
                raise ValueError(f"Invalid GDN ReplaySSM tracker for {name}")
            cache = worker.device_kv_caches[name]
            self.trackers[groups[name]].append(spec.split_states(cache)[-1])
            # Project only incoming reads. A live replay page must never
            # advertise its checkpoint as a materialized state to a peer.
            checkpoint = create_gdn_state_spec(
                replace(spec, shapes=spec.shapes[:2], dtypes=spec.dtypes[:2])
            )
            self.views[name] = checkpoint.slice_for_tp_transfer(byte_view(cache))
        if not self.trackers:
            raise ValueError("NIXL ReplaySSM requires GDN cache groups")

    def validate_producer(
        self,
        worker: "NixlBaseConnectorWorker",
        remote: NixlAgentMetadata,
        tp_size: int,
        pp_size: int,
    ) -> None:
        if remote.gdn_checkpoint_dtypes != self.dtypes:
            raise ValueError(
                "GDN ReplaySSM requires a one-way NIXL Pull kv_producer with "
                "ReplaySSM off and matching Conv and SSM dtypes"
            )
        if (
            pp_size != 1
            or remote.dcp_size != 1
            or remote.pcp_size != 1
            or remote.kv_cache_layout != worker.transfer_kv_cache_layout
            or remote.layer_group_ids
            != worker.kv_cache_config.transfer_group_index_by_layer
            or len(remote.physical_blocks_per_group) != len(worker._group_spec_types)
        ):
            raise ValueError(
                "GDN ReplaySSM requires PP=PCP=DCP=1 and matching KV layout and groups"
            )
        for name, (local, _) in worker._layer_views.items():
            views = remote.layer_meta_tensors.get(name, {})
            group = remote.layer_group_ids[name]
            spec = worker._layer_specs[name]
            if isinstance(spec, AttentionSpec) and group not in self.circular_groups:
                # Each stored key covers one compression group. The common
                # transfer interval must end on a group boundary on both sides.
                if (
                    local.keys() != {""}
                    or views.keys() != {""}
                    or local[""].size(2) * spec.tokens_per_state != worker.block_size
                    or views[""][1][2] * spec.tokens_per_state != remote.block_size
                ):
                    raise ValueError(
                        f"Incompatible block size or tokens_per_state for {name}"
                    )
                continue
            if worker._is_state_group(group) and (
                worker._physical_blocks_per_group[group] != 1
                or remote.physical_blocks_per_group[group] != 1
            ):
                raise ValueError(f"Expected one physical block per state for {name}")
            if isinstance(spec, MambaSpec) and spec.tp_replicated:
                layout = remote.replicated_state_layouts.get(name)
                if layout != replicated_state_layout(spec):
                    raise ValueError(f"Incompatible replicated state layout for {name}")
                continue
            if group in self.circular_groups:
                # Raw keys include the open compression group and speculative
                # rows. Transfer the entire ring at the same capacity.
                if views.keys() != local.keys() or any(
                    shape[1:] != local[key].shape[1:]
                    for key, (_, shape, _) in views.items()
                ):
                    raise ValueError(f"Incompatible circular state layout for {name}")
                continue
            if name not in self.views:
                continue
            local = self.views[name]
            if views.keys() != local.keys() or any(
                shape[1] * tp_size != local[key].shape[1] * worker.transfer_tp_size
                or shape[2:] != local[key].shape[2:]
                for key, (_, shape, _) in views.items()
            ):
                raise ValueError(
                    f"Incompatible GDN checkpoint for {name}. Match the P/D "
                    "conv state length and speculative depth."
                )

    def reset_trackers(self, reads: dict[int, tuple[BlockIds, BlockIds]]) -> None:
        # TP ranks can contribute different shards of the same physical slot.
        slots = {
            (group, slot)
            for local, _ in reads.values()
            if local
            for group in self.trackers
            for slot in local[group]
        }
        if slots:
            torch._foreach_zero_(
                [t[slot] for group, slot in slots for t in self.trackers[group]]
            )
