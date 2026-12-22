# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Debug check for KV cache contents changing after they were written.

A downsampled mirror holds, per KV cache group and token slot, `K` 4-byte
samples of the slot's KV. After each forward, the slots the step wrote are
recorded, then the KV every request of the step attended to (its context before
the step) is compared with the mirror. A mismatch means bytes changed outside the
forward's own writes, e.g. by a stray RDMA write. Each request's first changed
position is added to the step's output, for the scheduler to fail the affected
requests before they return anything computed from it (except with pipeline
parallelism, where it is only logged).

Sample positions depend only on a slot's offset within its block, so copying a
block (copy-on-write) is mirrored by copying its mirror rows. The `K` samples of
the block's slots rotate over the group's layers, so a block with
`block_size * K >= num_layers` samples every layer.

Covers append-only attention groups (full, sink and sliding-window attention), and
Mamba states that prefix-cache hits read. A Mamba state block's mirror has a row
of samples per layer. It is recorded after the forward of the step that cached it,
which wrote it, and verified when a new request reads it from the prefix cache.
Ring buffers, HiSparse groups, sparse attention indexers and drafter layers are
not checked. KV loaded by a KV connector is recorded once its load finishes,
before any request's reads of it are verified. Whether it was loaded intact is for
KV checksums to verify (`enable_kv_checksum`), which read it right after it is
recorded, so that no later change is missed by both.

With context parallelism, each rank checks the KV it holds. Decode context
parallelism (DCP) stores only some token positions on each rank, packed densely:
slots and block offsets are rank-local, and positions are converted to global ones
when reported. Prefill context parallelism (PCP) splits the batch's queries into
rows, whose context includes the preceding tokens of the same step, and gathers
the KV they write to every PCP rank.
"""

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

import vllm.envs as envs
from vllm.distributed import get_pcp_group, get_tp_group
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d, current_stream
from vllm.v1.core.kv_integrity import KVToRecord
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SinkFullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec, SparseCacheRole
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.attn_utils import get_shared_kv_cache_layers
from vllm.v1.worker.gpu.input_batch import InputBatch

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

logger = init_logger(__name__)

_SUPPORTED_MANAGERS = (
    FullAttentionManager,
    SinkFullAttentionManager,
    SlidingWindowManager,
)
_MAX_RECORDS = 16
# row, group, block, token in block, sample, expected, actual
_RECORD_WIDTH = 7
_NO_MISMATCH = 2**31 - 1


@dataclass
class _GroupMirror:
    group_id: int
    # Slots per block: tokens on this rank, or layers for Mamba state.
    block_size: int
    # Tokens per block of a Mamba state group, else 0.
    state_block_size: int
    # (size, rank, interleave) of DCP if it shards the group's tokens, else (1, 0, 1).
    dcp: tuple[int, int, int]
    # [num_blocks, block_size * K] samples.
    mirror: torch.Tensor
    # [block_size * K, 4]: where each sample is read from, as (off, sb, sn, n).
    # The byte address for slot s is off + (s // n) * sb + (s % n) * sn.
    layout: torch.Tensor
    # Whether every sample address is 4-byte aligned (one 32-bit load).
    aligned: bool


class KVIntegrityChecker:
    def __init__(
        self,
        base: torch.Tensor,
        groups: list[_GroupMirror],
        num_samples: int,
        report_failures: bool,
        pcp_manager: "PCPManager | None",
    ):
        self.base = base
        self.groups = groups
        self.state_groups = [g for g in groups if g.state_block_size]
        self.num_samples = num_samples
        self.report_failures = report_failures
        self.pcp_manager = pcp_manager
        # The ranks holding other KV of the same requests (DCP spans these too).
        self.replica_groups = [
            group.device_group
            for group in (get_tp_group(), get_pcp_group())
            if group.world_size > 1
        ]
        device = base.device
        # The last checked step's first_bad_pos on the host, and its requests.
        self._step_results: tuple[torch.Tensor, list[str]] | None = None
        # Block IDs, per KV cache group, of async loads in progress, and of the
        # loads that the next check records.
        self._loading: dict[str, list[list[int]]] = {}
        self._loads_to_record: list[list[list[int]]] = []
        # The number of mismatches in the current step, and the first ones.
        self.num_bad = torch.zeros(1, dtype=torch.int64, device=device)
        self.records = torch.zeros(
            _MAX_RECORDS, _RECORD_WIDTH, dtype=torch.int64, device=device
        )
        # Host copies of these for steps in flight, and the steps' requests.
        self._pending: deque[
            tuple[torch.cuda.Event, torch.Tensor, torch.Tensor, list[str]]
        ] = deque()
        self.total_mismatches = 0
        self._enabled = False

    def warmup_and_enable(self) -> None:
        """Compile the kernels with empty inputs and start checking steps. Call
        after model warmup, whose steps read context they never wrote."""
        zeros = torch.zeros(2, dtype=torch.int32, device=self.base.device)
        first_bad_pos = self._no_mismatches(1)
        for g in self.groups:
            self._verify(g, zeros.view(1, 2), zeros, zeros, first_bad_pos)
            self._record(g, zeros[:1].long())
        if self.report_failures:
            # Set up the communicators outside serving.
            self._reduce_across_ranks(first_bad_pos)
        torch.accelerator.synchronize()
        self._enabled = True

    def bind_loads(self, loads: KVToRecord) -> None:
        """Take the step's news of KV loads, before its forward if any."""
        for req_id in loads.finished:
            # This worker's connector did not report it, e.g. as only some do.
            if (block_ids := self._loading.pop(req_id, None)) is not None:
                self._loads_to_record.append(block_ids)
        self._loading.update(loads.started)
        self._loads_to_record += loads.sync

    def record_finished_loads(
        self, finished_recving: Iterable[str], finished_req_ids: Iterable[str]
    ) -> None:
        """Record the KV of async loads that this worker finished."""
        for req_id in finished_recving:
            if (block_ids := self._loading.pop(req_id, None)) is not None:
                self._record_blocks(block_ids)
        for req_id in finished_req_ids:
            self._loading.pop(req_id, None)

    def check(
        self,
        scheduler_output: SchedulerOutput,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...] | None,
        slot_mappings: torch.Tensor | None,
    ) -> None:
        """Record the step's writes and verify its context reads. Call after
        the forward, on the forward's stream."""
        if not self._enabled:
            return
        assert block_tables is not None and slot_mappings is not None
        self._poll(block=False)

        for block_ids in self._loads_to_record:
            self._record_blocks(block_ids)
        self._loads_to_record.clear()

        if copies := scheduler_output.kv_cache_block_copies:
            src, dst = async_tensor_h2d(
                np.ascontiguousarray(np.array(copies, dtype=np.int64).T),
                device=self.base.device,
            )
            for g in self.groups:
                g.mirror.index_copy_(0, dst, g.mirror.index_select(0, src))

        self.num_bad.zero_()
        # Per request, or per row of a PCP rank's batch.
        first_bad_pos = self._no_mismatches(input_batch.num_reqs)
        if (news := scheduler_output.kv_to_record) is not None and news.cached:
            self._record_blocks(news.cached)
        self._verify_state_hits(scheduler_output, input_batch, first_bad_pos)
        for g in self.groups:
            if g.state_block_size:
                continue
            # Record first: a request's context can include slots another
            # request wrote in this step (blocks are cached when scheduled).
            self._record(g, slot_mappings[g.group_id])
            self._verify(
                g,
                block_tables[g.group_id],
                input_batch.seq_lens,
                input_batch.query_start_loc,
                first_bad_pos,
            )

        if self.report_failures:
            req_ids = input_batch.req_ids
            if self.pcp_manager is not None:
                # From this rank's rows to the requests of the whole batch.
                req_ids = self.pcp_manager.global_batch.req_ids
                index = {req_id: i for i, req_id in enumerate(req_ids)}
                rows = np.array([index[r] for r in input_batch.req_ids], np.int64)
                first_bad_pos = self._no_mismatches(len(req_ids)).scatter_reduce_(
                    0,
                    async_tensor_h2d(rows, device=self.base.device),
                    first_bad_pos,
                    "amin",
                )
            self._reduce_across_ranks(first_bad_pos)
            self._step_results = first_bad_pos.to("cpu", non_blocking=True), req_ids

        num_bad = self.num_bad.to("cpu", non_blocking=True)
        records = self.records.to("cpu", non_blocking=True)
        event = current_stream().record_event()
        self._pending.append((event, num_bad, records, input_batch.req_ids))

    def _no_mismatches(self, num_rows: int) -> torch.Tensor:
        return torch.full(
            (num_rows,), _NO_MISMATCH, dtype=torch.int32, device=self.base.device
        )

    def _reduce_across_ranks(self, first_bad_pos: torch.Tensor) -> None:
        for group in self.replica_groups:
            torch.distributed.all_reduce(
                first_bad_pos, torch.distributed.ReduceOp.MIN, group
            )

    def add_results_taker(
        self, take_results: Callable[[ModelRunnerOutput], None] | None
    ) -> Callable[[ModelRunnerOutput], None] | None:
        """Extend the results taker of the last checked step's output, run once
        the step's GPU work is done, to add the requests whose context changed.
        """
        step_results, self._step_results = self._step_results, None
        if step_results is None:
            return take_results
        first_bad_pos, req_ids = step_results

        def take(output: ModelRunnerOutput) -> None:
            if take_results is not None:
                take_results(output)
            output.corrupted_kv = {
                req_id: pos
                for req_id, pos in zip(req_ids, first_bad_pos.tolist(), strict=True)
                if pos != _NO_MISMATCH
            }

        return take

    def _verify(
        self,
        g: _GroupMirror,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        first_bad_pos: torch.Tensor,
    ) -> None:
        _verify_kernel[(len(first_bad_pos), 16)](
            block_table,
            block_table.stride(0),
            seq_lens,
            query_start_loc,
            self.base,
            g.mirror,
            g.layout,
            g.block_size,
            g.group_id,
            self.num_bad,
            self.records,
            first_bad_pos,
            *g.dcp,
            MAX_RECORDS=_MAX_RECORDS,
            K=self.num_samples,
            ALIGNED=g.aligned,
            BLOCK=256,
        )

    def _verify_state_hits(
        self,
        scheduler_output: SchedulerOutput,
        input_batch: InputBatch,
        first_bad_pos: torch.Tensor,
    ) -> None:
        """Verify the Mamba states that new requests read from the prefix cache."""
        groups = self.state_groups
        hits = [r for r in scheduler_output.scheduled_new_reqs if r.num_computed_tokens]
        if not groups or not hits:
            return
        rows = {req_id: i for i, req_id in enumerate(input_batch.req_ids)}
        cow_sources = {
            dst: src for src, dst in scheduler_output.kv_cache_block_copies or ()
        }
        num_rows = input_batch.num_reqs
        # The position each hit ends at, then per group the state block it read.
        hit_info = np.zeros((1 + len(groups), num_rows), dtype=np.int32)
        hit_info[0] = _NO_MISMATCH
        for req in hits:
            # With PCP, only some ranks have rows of a request.
            if (row := rows.get(req.req_id)) is None:
                continue
            end = req.num_computed_tokens
            hit_info[0, row] = end - 1
            for i, g in enumerate(groups, 1):
                block = int(
                    req.packed_block_ids[g.group_id][(end - 1) // g.state_block_size]
                )
                # A hit ending inside a block reads it through a private copy,
                # which the request goes on writing.
                if end % g.state_block_size:
                    block = cow_sources.get(block, 0)
                hit_info[i, row] = block
        hit_info_gpu = async_tensor_h2d(hit_info, device=self.base.device)
        hit_bad_pos = self._no_mismatches(num_rows)
        no_queries = torch.zeros(
            num_rows + 1, dtype=torch.int32, device=self.base.device
        )
        for i, g in enumerate(groups, 1):
            # Each request's context is one block: the state it read.
            num_slots = torch.full_like(no_queries[1:], g.block_size)
            self._verify(
                g, hit_info_gpu[i, :, None], num_slots, no_queries, hit_bad_pos
            )
        # A changed state makes the request's KV bad from the hit on.
        torch.minimum(
            first_bad_pos,
            torch.where(hit_bad_pos != _NO_MISMATCH, hit_info_gpu[0], _NO_MISMATCH),
            out=first_bad_pos,
        )

    def _record_blocks(self, block_ids: list[list[int]]) -> None:
        for g in self.groups:
            if ids := block_ids[g.group_id]:
                blocks = async_tensor_h2d(
                    np.array(ids, dtype=np.int64), device=self.base.device
                )
                tokens = torch.arange(g.block_size, device=self.base.device)
                slots = (blocks[:, None] * g.block_size + tokens).flatten()
                self._record(g, slots)

    def _record(self, g: _GroupMirror, slots: torch.Tensor) -> None:
        _record_kernel[(triton.cdiv(len(slots), 256),)](
            slots,
            len(slots),
            self.base,
            g.mirror,
            g.layout,
            g.block_size,
            K=self.num_samples,
            ALIGNED=g.aligned,
            BLOCK=256,
        )

    def num_mismatches(self) -> int:
        """Mismatches found so far, waiting for in-flight checks."""
        self._poll(block=True)
        return self.total_mismatches

    def _poll(self, block: bool) -> None:
        while self._pending:
            event, num_bad, records, req_ids = self._pending[0]
            if block:
                event.synchronize()
            elif not event.query():
                return
            self._pending.popleft()
            if count := num_bad.item():
                self.total_mismatches += count
                details = [
                    f"req={req_ids[row]} group={group} block={block} token={token} "
                    f"sample={k} expected={expected & 0xFFFFFFFF:#010x} "
                    f"actual={actual & 0xFFFFFFFF:#010x}"
                    for row, group, block, token, k, expected, actual in records[
                        :count
                    ].tolist()
                ]
                logger.error(
                    "KV cache integrity check: %d sampled KV value(s) changed since "
                    "they were written (%d in total so far). First mismatches:\n  %s",
                    count,
                    self.total_mismatches,
                    "\n  ".join(details),
                )


def maybe_create_kv_integrity_checker(
    model_runner: "GPUModelRunner",
) -> KVIntegrityChecker | None:
    """Create the checker if enabled; call once the KV caches are allocated."""
    num_samples = envs.VLLM_KV_INTEGRITY_CHECK_SAMPLES
    if num_samples <= 0:
        return None
    vllm_config = model_runner.vllm_config
    kv_cache_config = model_runner.kv_cache_config
    kv_caches = model_runner.kv_caches_by_layer
    forward_context = vllm_config.compilation_config.static_forward_context

    dcp = (model_runner.dcp_size, model_runner.dcp_rank, model_runner.cp_interleave)
    shared_layers = get_shared_kv_cache_layers(vllm_config)
    storage: torch.UntypedStorage | None = None
    groups: list[_GroupMirror] = []
    skipped: list[int] = []
    rng = np.random.default_rng(0)
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        # Prefix-cache hits read Mamba states that earlier steps wrote.
        states = group.manager_cls is MambaManager and getattr(
            group.manager_config.params, "enable_prefix_caching", False
        )
        layers = [
            kv_caches[name]
            for name, spec in group.kv_cache_specs.items()
            if (
                isinstance(spec, MambaSpec)
                if states
                else isinstance(spec, AttentionSpec)
                and spec.tokens_per_state == 1
                # Their layouts can interleave the tokens of a block.
                and spec.cache_role is not SparseCacheRole.INDEXER
            )
            and spec.has_layer_views
            and name in kv_caches
            and name in forward_context
            and name not in shared_layers
            and not getattr(forward_context[name], "is_draft_layer", False)
        ]
        # Exact classes: subclasses (R-SWA, HiSparse) free or move
        # blocks the gathered block tables still reference.
        if (
            not layers
            or group.host_resident
            or not (states or group.manager_cls in _SUPPORTED_MANAGERS)
        ):
            skipped.append(group_id)
            continue
        if storage is None:
            storage = layers[0].untyped_storage()
        # A state block has a slot per layer, each a whole page.
        block_size = len(layers) if states else group.block_size
        num_entries = block_size * num_samples
        layout = np.empty((num_entries, 4), dtype=np.int64)
        for i in range(num_entries):
            view = layers[i // num_samples if states else i % len(layers)]
            assert view.untyped_storage().data_ptr() == storage.data_ptr()
            assert view.dim() == 4 and view.stride(3) == 1
            es = view.element_size()
            num_heads, content_bytes = view.shape[1], view.shape[3] * es
            assert content_bytes >= 4
            head = int(rng.integers(num_heads))
            byte = 4 * int(rng.integers(content_bytes // 4))
            off = view.data_ptr() - storage.data_ptr() + head * view.stride(1) * es
            layout[i] = (
                off + byte,
                view.stride(0) * es,
                0 if states else view.stride(2) * es,
                block_size if states else view.shape[2],
            )
        groups.append(
            _GroupMirror(
                group_id=group_id,
                block_size=block_size,
                state_block_size=group.block_size if states else 0,
                dcp=dcp if group.dcp_sharded else (1, 0, 1),
                mirror=torch.zeros(
                    kv_cache_config.num_blocks,
                    num_entries,
                    dtype=torch.int32,
                    device=storage.device,
                ),
                layout=torch.from_numpy(layout).to(storage.device),
                aligned=not np.any(layout[:, :3] % 4),
            )
        )
    if storage is None:
        logger.warning("KV integrity check: no supported KV cache groups.")
        return None

    base = torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage)
    logger.info(
        "KV integrity check enabled: %d samples per token, groups %s checked, "
        "groups %s skipped, %.1f MiB of mirrors.",
        num_samples,
        [g.group_id for g in groups],
        skipped,
        sum(g.mirror.nbytes for g in groups) / 2**20,
    )
    report_failures = vllm_config.parallel_config.pipeline_parallel_size == 1
    if not report_failures:
        logger.warning(
            "KV integrity check: mismatches are only logged with pipeline "
            "parallelism; the affected requests are not failed."
        )
    return KVIntegrityChecker(
        base,
        groups,
        num_samples,
        report_failures=report_failures,
        pcp_manager=model_runner.pcp_manager,
    )


@triton.jit
def _sample(base_ptr, slot, idx, layout_ptr, mask, ALIGNED: tl.constexpr):
    """Load the 4 sampled bytes at sample index `idx` of `slot` as an int32."""
    off = tl.load(layout_ptr + idx * 4, mask=mask, other=0)
    sb = tl.load(layout_ptr + idx * 4 + 1, mask=mask, other=0)
    sn = tl.load(layout_ptr + idx * 4 + 2, mask=mask, other=0)
    n = tl.load(layout_ptr + idx * 4 + 3, mask=mask, other=1)
    ptr = base_ptr + off + (slot // n) * sb + (slot % n) * sn
    if ALIGNED:
        value = tl.load(ptr.to(tl.pointer_type(tl.int32)), mask=mask, other=0)
    else:
        b0 = tl.load(ptr, mask=mask, other=0).to(tl.int32)
        b1 = tl.load(ptr + 1, mask=mask, other=0).to(tl.int32)
        b2 = tl.load(ptr + 2, mask=mask, other=0).to(tl.int32)
        b3 = tl.load(ptr + 3, mask=mask, other=0).to(tl.int32)
        value = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    return value


@triton.jit(do_not_specialize=["num_tokens", "block_size"])
def _record_kernel(
    slot_mapping_ptr,  # [num_tokens], int64
    num_tokens,
    base_ptr,
    mirror_ptr,  # [num_blocks, block_size * K]
    layout_ptr,  # [block_size * K, 4], int64
    block_size,
    K: tl.constexpr,
    ALIGNED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slot_mapping_ptr + i, mask=i < num_tokens, other=-1)
    # Skips padding (negative) and the null block.
    mask = slot >= block_size
    for k in tl.static_range(K):
        idx = (slot % block_size) * K + k
        value = _sample(base_ptr, slot, idx, layout_ptr, mask, ALIGNED)
        tl.store(mirror_ptr + slot * K + k, value, mask=mask)


@triton.jit(do_not_specialize=["block_table_stride", "block_size", "group_id"])
def _verify_kernel(
    block_table_ptr,  # [num_reqs_padded, max_num_blocks], int32
    block_table_stride,
    seq_lens_ptr,  # [num_reqs]
    query_start_loc_ptr,  # [num_reqs + 1]
    base_ptr,
    mirror_ptr,  # [num_blocks, block_size * K]
    layout_ptr,  # [block_size * K, 4], int64
    block_size,
    group_id,
    num_bad_ptr,  # [1]
    records_ptr,  # [MAX_RECORDS, 7]
    first_bad_pos_ptr,  # [num_reqs], int32
    dcp_size,
    dcp_rank,
    cp_interleave,
    MAX_RECORDS: tl.constexpr,
    K: tl.constexpr,
    ALIGNED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    num_splits = tl.num_programs(1)
    query_len = tl.load(query_start_loc_ptr + row + 1) - tl.load(
        query_start_loc_ptr + row
    )
    # Tokens computed before this step: what the step's attention read.
    context_len = tl.load(seq_lens_ptr + row) - query_len
    # Those that this DCP rank holds, as in `_dcp_local_seq_lens_kernel`.
    cycle = dcp_size * cp_interleave
    rest = context_len % cycle - dcp_rank * cp_interleave
    rest = tl.minimum(tl.maximum(rest, 0), cp_interleave)
    context_len = context_len // cycle * cp_interleave + rest
    row_ptr = block_table_ptr + row * block_table_stride
    for start in range(split * BLOCK, context_len, num_splits * BLOCK):
        pos = start + tl.arange(0, BLOCK)
        in_range = pos < context_len
        block = tl.load(row_ptr + pos // block_size, mask=in_range, other=0)
        # Null entries: sliding-window blocks out of reach, or never allocated.
        mask = in_range & (block != 0)
        token = pos % block_size
        slot = block.to(tl.int64) * block_size + token
        for k in tl.static_range(K):
            idx = token * K + k
            actual = _sample(base_ptr, slot, idx, layout_ptr, mask, ALIGNED)
            expected = tl.load(mirror_ptr + slot * K + k, mask=mask, other=0)
            bad = mask & (actual != expected)
            if tl.sum(bad.to(tl.int32)) > 0:
                first_bad = tl.min(tl.where(bad, pos, 2**31 - 1))
                first_bad = (
                    first_bad // cp_interleave * cycle
                    + dcp_rank * cp_interleave
                    + first_bad % cp_interleave
                )
                tl.atomic_min(first_bad_pos_ptr + row, first_bad)
                rec = tl.atomic_add(num_bad_ptr + 0 * pos, 1, mask=bad)
                rec_mask = bad & (rec < MAX_RECORDS)
                rec_ptr = records_ptr + rec * 7
                tl.store(rec_ptr, row + 0 * pos, mask=rec_mask)
                tl.store(rec_ptr + 1, group_id + 0 * pos, mask=rec_mask)
                tl.store(rec_ptr + 2, block, mask=rec_mask)
                tl.store(rec_ptr + 3, token, mask=rec_mask)
                tl.store(rec_ptr + 4, k + 0 * pos, mask=rec_mask)
                tl.store(rec_ptr + 5, expected, mask=rec_mask)
                tl.store(rec_ptr + 6, actual, mask=rec_mask)
