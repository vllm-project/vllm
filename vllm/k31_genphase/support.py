# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for vLLM standalone execution. Selected workspace and launch helpers.
from __future__ import annotations
import functools,logging,torch
from typing import Optional,Tuple
IS_CUTLASS_DSL_AVAILABLE=True
_SF_PADDING_BLOCK=128
def ceil_div(x,y):return (x+y-1)//y
def disagg_role():return "generation"
class Log:
    def __init__(self):
        self.log=logging.getLogger("k31_genphase")
        self.seen=set()
    def __getattr__(self,name):
        if name.endswith("_once"):
            def once(message,*args,key=None,**kwargs):
                if (key or message) not in self.seen:
                    self.seen.add(key or message)
                    getattr(self.log,name[:-5])(message,*args,**kwargs)
            return once
        return getattr(self.log,name)
logger=Log()

@functools.lru_cache(maxsize=None)
def _max_active_clusters(cluster_size: int, sm_version: Optional[int] = None) -> int:
    """Query occupancy, keyed by cluster size and active architecture."""
    del sm_version  # Cache-key discriminator; HardwareInfo queries the active device.
    import cutlass.utils as cutlass_utils

    return int(cutlass_utils.HardwareInfo().get_max_active_clusters(cluster_size))

def _launch_cluster_configuration(
    preferred_cluster_shape,
    fallback_cluster_shape=None,
    sm_version: Optional[int] = None,
) -> Tuple[int, Optional[int], Optional[int], int]:
    """Resolve canonical launch slots and physical mixed-CGA occupancy.

    The fallback occupancy probe describes a full fallback-only launch. A
    mixed launch first keeps every preferred cluster, then fills only the
    remaining CTA capacity with complete fixed groups of fallback clusters.
    One fixed group covers the same CTA count as one preferred cluster and is
    therefore one canonical scheduler slot.
    """
    preferred_size = int(preferred_cluster_shape[0]) * int(preferred_cluster_shape[1])
    if fallback_cluster_shape is None or tuple(fallback_cluster_shape[:2]) == tuple(
        preferred_cluster_shape[:2]
    ):
        launch_cluster_count = _max_active_clusters(preferred_size, sm_version)
        return (
            launch_cluster_count,
            None,
            None,
            launch_cluster_count * preferred_size,
        )

    fallback_size = int(fallback_cluster_shape[0]) * int(fallback_cluster_shape[1])
    preferred_cluster_count = _max_active_clusters(preferred_size, sm_version)
    fallback_only_count = _max_active_clusters(fallback_size, sm_version)
    preferred_cta_capacity = preferred_cluster_count * preferred_size
    fallback_cta_capacity = fallback_only_count * fallback_size
    if fallback_cta_capacity < preferred_cta_capacity:
        raise ValueError(
            "Fallback cluster CTA capacity must not be smaller than the "
            "preferred cluster CTA capacity."
        )

    split_factor = preferred_size // fallback_size
    remaining_fallback_clusters = (fallback_cta_capacity - preferred_cta_capacity) // fallback_size
    fallback_cluster_count = remaining_fallback_clusters // split_factor * split_factor
    launch_cluster_count = preferred_cluster_count + fallback_cluster_count // split_factor
    physical_cta_count = (
        preferred_cluster_count * preferred_size + fallback_cluster_count * fallback_size
    )
    return (
        launch_cluster_count,
        preferred_cluster_count,
        fallback_cluster_count,
        physical_cta_count,
    )

def _megamoe_barrier_reset_slices(kernel) -> Tuple[int, int, int, int, str]:
    local_bytes, shared_bytes = kernel.require_zero_workspace_leading_bytes
    return 0, int(local_bytes), 0, int(shared_bytes), f"export-{type(kernel).__name__}"

@functools.lru_cache(maxsize=1)
def _cute_launch_helpers():
    """Import the cutlass-dsl launch surface once per process and build the
    tensor/pointer converters (hoisted out of forward(); lazy so the
    module imports without cutlass-dsl / a GPU)."""
    import cutlass
    import cutlass.cute as cute
    import cutlass.torch as cutlass_torch
    from cutlass.cute.typing import AddressSpace

    from vllm.k31_genphase.cutedsl_megamoe.communication.nvlink_domain.symmetric_buffer import (
        SymmetricBufferHost as SymBufferHost,
    )

    def to_cute(t, assumed_align=16):
        ct = cutlass_torch.from_dlpack(t, assumed_align=assumed_align)
        return ct.mark_layout_dynamic(leading_dim=cutlass_torch.get_leading_dim(t))

    def to_cute_ptr(t, assumed_align=16):
        return cute.runtime.make_ptr(
            cutlass.Uint8, t.data_ptr(), AddressSpace.gmem, assumed_align=assumed_align
        )

    return to_cute, to_cute_ptr, SymBufferHost, cute
