# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Planning and worker bindings for the experimental ROCm MixedKV backend."""

from collections.abc import Mapping
from itertools import zip_longest
from typing import TYPE_CHECKING, Any

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.fa_utils import is_flash_attn_varlen_func_available
from vllm.v1.attention.ops.rocm_mixed_kv.attention import (
    FUSED_QUERY_TILE,
    RESTORE_QUERY_TILE,
)
from vllm.v1.attention.ops.rocm_mixed_kv.restore import restore_descriptor_bytes
from vllm.v1.attention.ops.rocm_mixed_kv.storage import (
    MixedKVCapacity,
    NativePagePolicy,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

logger = init_logger(__name__)

RESTORE_PLAN_BYTES = 32 * 1024


def _mixed_group(
    groups: list["KVCacheGroup"],
) -> tuple[int, "KVCacheGroup", AttentionSpec]:
    mixed = []
    for index, group in enumerate(groups):
        specs = set(group.kv_cache_specs.values())
        if (
            len(specs) == 1
            and isinstance(spec := next(iter(specs)), AttentionSpec)
            and spec.kv_quant_mode == KVQuantMode.CUSTOM
            and group.manager_cls is FullAttentionManager
        ):
            mixed.append((index, group, spec))
    if len(mixed) != 1:
        raise ValueError(
            "ROCM_MIXED_KV requires one homogeneous full-attention KV group"
        )
    return mixed[0]


def fused_workspace_bytes(tokens: int, heads: int, dim: int, splits: int) -> int:
    # FP32 split partials, logits, output and the query rotation.
    return (
        4 * min(tokens, FUSED_QUERY_TILE) * heads * ((dim + 1) * splits + 4 * dim + 1)
    )


def flash_restore_workspace_bytes(
    requests: int,
    tile_tokens: int,
    query_tokens: int,
    heads: int,
    kv_heads: int,
    dim: int,
) -> int:
    return requests * tile_tokens * (
        48 * kv_heads * dim + 32
    ) + query_tokens * heads * (8 * dim + 16)


def graph_restore_workspace_bytes(
    max_query_tokens: int,
    max_requests: int,
    tile: int,
    heads: int,
    kv_heads: int,
    dim: int,
    splits: int,
    *,
    max_seq_len: int,
) -> int:
    # One prefill may share a step with at most max_requests - 1 decodes.
    # Decode scratch increases up to FUSED_QUERY_TILE. Beyond it, the
    # prefill has fewer query outputs and the decode scratch stays bounded.
    decodes = max(0, min(max_requests - 1, FUSED_QUERY_TILE, max_query_tokens - 128))
    restore = (
        flash_restore_workspace_bytes(
            1, tile, max_query_tokens - decodes, heads, kv_heads, dim
        )
        + fused_workspace_bytes(decodes, heads, dim, splits)
        + RESTORE_PLAN_BYTES
    )
    # The BF16 K/V tile remains resident in the worker workspace even on a
    # packed fallback step. The restore estimate already includes the tile.
    packed = fused_workspace_bytes(max_query_tokens, heads, dim, splits)
    resident_tile = 4 * tile * kv_heads * dim
    workspace = max(restore, packed + resident_tile)
    if max_requests >= 2 and max_query_tokens >= 129:
        # An eligible step can mix two prefill rows with leading decode rows.
        # At least one prefill has 128 queries, and the other has at least one.
        decodes = min(max_requests - 2, FUSED_QUERY_TILE, max_query_tokens - 129)
        ragged = (
            flash_restore_workspace_bytes(
                2, tile, max_query_tokens - decodes, heads, kv_heads, dim
            )
            + fused_workspace_bytes(decodes, heads, dim, splits)
            + resident_tile
            # Bound rounded descriptor sizes separately from the scratch peak.
            + restore_descriptor_bytes(2, tile, max_query_tokens, max_seq_len)
        )
        workspace = max(workspace, ragged)
    return workspace


def plan_mixed_kv(
    config: "VllmConfig",
    groups: list["KVCacheGroup"],
    budget: int,
    packed_page_bytes: int,
) -> MixedKVCapacity:
    parallel = config.parallel_config
    if (
        parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or config.speculative_config is not None
        or config.kv_transfer_config is not None
        or config.cache_config.enable_extensible_kv_cache
        or config.cache_config.num_gpu_blocks_override is not None
        or config.cache_config.kv_sharing_fast_prefill
        or config.model_config.enable_sleep_mode
    ):
        raise ValueError(
            "ROCM_MIXED_KV requires TP1/PP1, a fixed local cache, and no "
            "speculative decoding, KV sharing or sleep mode"
        )

    _, group, spec = _mixed_group(groups)
    graph_mode = config.compilation_config.cudagraph_mode
    if graph_mode == CUDAGraphMode.FULL or (
        graph_mode.has_full_cudagraphs() and spec.head_size != 128
    ):
        raise ValueError(
            "ROCM_MIXED_KV full graphs only support D=128 single-token decode"
        )
    if spec.block_size % 16 or (spec.head_size == 128 and spec.block_size != 16):
        raise ValueError(
            "ROCM_MIXED_KV requires P16 for D=128 and a P16 multiple for D=256"
        )
    mixed = config.attention_config.rocm_mixed_kv
    tile = mixed.restore_tile_tokens or 1024
    if mixed.execution_mode == "restore" and (
        tile % spec.block_size
        or config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
    ):
        raise ValueError(
            "MixedKV restore requires eager mode and a tile multiple of its page size"
        )
    num_heads = config.model_config.get_num_attention_heads(parallel)
    num_layers = len(group.layer_names)
    dim = spec.head_size
    max_reqs = config.scheduler_config.max_num_seqs
    fused_bytes = fused_workspace_bytes(
        config.scheduler_config.max_num_batched_tokens,
        num_heads,
        dim,
        config.attention_config.tq_max_kv_splits_for_cuda_graph,
    )
    # Eager restore tensor reservation includes reconstruction intermediates,
    # merge intermediates and masks. This includes all request rows in one tile.
    restore_bytes = max_reqs * (
        48 * spec.num_kv_heads * tile * dim
        + 6 * 4 * num_heads * RESTORE_QUERY_TILE * (tile + dim)
    )
    flash_available = is_flash_attn_varlen_func_available()
    flash_bytes = flash_restore_workspace_bytes(
        max_reqs,
        tile,
        config.scheduler_config.max_num_batched_tokens,
        num_heads,
        spec.num_kv_heads,
        dim,
    )
    if mixed.execution_mode == "restore":
        workspace = flash_bytes if flash_available else restore_bytes
    elif mixed.execution_mode == "adaptive" and dim == 128 and flash_available:
        if graph_mode != CUDAGraphMode.NONE:
            flash_bytes = graph_restore_workspace_bytes(
                config.scheduler_config.max_num_batched_tokens,
                max_reqs,
                tile,
                num_heads,
                spec.num_kv_heads,
                dim,
                config.attention_config.tq_max_kv_splits_for_cuda_graph,
                max_seq_len=config.model_config.max_model_len,
            )
        workspace = max(fused_bytes, flash_bytes)
    else:
        workspace = fused_bytes
    # Eager tensors and allocator segment rounding are measured in model tests.
    native_page = num_layers * spec.block_size * spec.num_kv_heads * 4 * dim
    plan = MixedKVCapacity.from_budget(
        budget,
        packed_page_bytes,
        native_page,
        mixed.native_slots,
        workspace,
        # The ordinary ROCm allocator rounds its shared backing to 4 KiB.
        packed_alignment=4096,
    )
    logger.info(
        "MixedKV budget: %d blocks, %d packed bytes, %d native bytes, "
        "%d map bytes, %d reserved workspace bytes, %d backing padding bytes",
        plan.num_blocks,
        plan.packed_bytes,
        plan.native_bytes,
        plan.metadata_bytes,
        plan.workspace_bytes,
        plan.packed_padding_bytes,
    )
    return plan


class MixedKVWorkerState:
    def __init__(
        self,
        config: "VllmConfig",
        kv_config: "KVCacheConfig",
        layers: Mapping[str, Any],
        kv_caches: Mapping[str, torch.Tensor],
        device: torch.device,
    ) -> None:
        self.group_idx, group, spec = _mixed_group(kv_config.kv_cache_groups)
        mixed = config.attention_config.rocm_mixed_kv
        self.policy = NativePagePolicy(mixed.native_slots)
        self.block_size = spec.block_size
        self.recent_tokens = mixed.recent_tokens
        self.pages: dict[str, list[int]] = {}
        self.has_native_sidecar = mixed.native_slots > 0
        self.all_native_decode = False
        self.device_slots = torch.full(
            (kv_config.num_blocks,), -1, dtype=torch.int32, device=device
        )
        pool_storage = {
            cache.untyped_storage().data_ptr(): cache.untyped_storage().nbytes()
            for cache in kv_caches.values()
            if cache.device == device
        }
        native_bytes = 0
        for name in group.layer_names if mixed.native_slots else ():
            layer = layers[name]
            if layer.kv_cache.shape[2] != self.block_size:
                raise ValueError(
                    "ROCM_MIXED_KV cannot split manager pages into kernel pages"
                )
            impl = layer.impl
            shape = (
                mixed.native_slots,
                self.block_size,
                spec.num_kv_heads,
                spec.head_size,
            )
            impl.native_kv = (
                torch.empty(shape, dtype=torch.bfloat16, device=device),
                torch.empty(shape, dtype=torch.bfloat16, device=device),
            )
            impl.native_slot_by_block = self.device_slots
            impl.mixed_worker_state = self
            native_bytes += sum(tensor.nbytes for tensor in impl.native_kv)
        logger.info(
            "MixedKV allocated %d pool bytes, %d native bytes, %d map bytes "
            "with %d-token manager pages and %d cache groups",
            sum(pool_storage.values()),
            native_bytes,
            self.device_slots.nbytes,
            self.block_size,
            len(kv_config.kv_cache_groups),
        )

    def update(self, output: "SchedulerOutput") -> None:
        if not self.has_native_sidecar:
            return
        for req_id in output.finished_req_ids | (output.preempted_req_ids or set()):
            self.pages.pop(req_id, None)

        computed: dict[str, int] = {}
        for request in output.scheduled_new_reqs:
            self.pages[request.req_id] = list(request.block_ids[self.group_idx])
            computed[request.req_id] = request.num_computed_tokens
        cached = output.scheduled_cached_reqs
        for req_id, added, start in zip(
            cached.req_ids, cached.new_block_ids, cached.num_computed_tokens
        ):
            if added is not None:
                self.pages[req_id].extend(added[self.group_idx])
            computed[req_id] = start

        wanted: list[list[int]] = []
        started: list[int] = []
        for req_id, count in output.num_scheduled_tokens.items():
            start = computed[req_id]
            stop = start + count
            pages = self.pages[req_id]
            first_recent = max(0, stop - self.recent_tokens) // self.block_size
            last = cdiv(stop, self.block_size)
            wanted.append(pages[first_recent:last][::-1])
            started.extend(pages[cdiv(start, self.block_size) : last])

        # Interleave equally recent pages so a large prefill cannot take the
        # entire sidecar before other requests nominate their last page.
        recent = (page for row in zip_longest(*wanted) for page in row if page)
        changed = self.policy.update(
            output.new_block_ids_to_zero or (), recent, started
        )
        if changed:
            block_ids = torch.tensor(list(changed), device=self.device_slots.device)
            slots = torch.tensor(
                list(changed.values()),
                dtype=torch.int32,
                device=self.device_slots.device,
            )
            self.device_slots.index_copy_(0, block_ids, slots)

        # Every visible page has to map to a sidecar slot, including any
        # shared prefix. The default packed route covers partial availability.
        self.all_native_decode = bool(output.num_scheduled_tokens) and all(
            count == 1
            and cdiv(computed[req_id] + count, self.block_size)
            <= len(self.policy.slots)
            and all(
                block in self.policy.slots
                for block in self.pages[req_id][
                    : cdiv(computed[req_id] + count, self.block_size)
                ]
            )
            for req_id, count in output.num_scheduled_tokens.items()
        )
