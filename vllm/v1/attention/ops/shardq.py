# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ShardQ: Ulysses-style sequence sharding of sparse-MLA prefill under TP.

TP shards Q by heads, so every rank runs the indexer for all tokens and the
sparse-MLA kernel pads its few local heads. ShardQ gives each TP rank a slice of
the query tokens instead: the indexer scores only the rank's tokens, an
all-to-all moves Q from [T, H / tp, D] to [T_rank, H, D], attention runs with
all heads over the replicated KV cache, and a second all-to-all restores
[T, H / tp, D_v]. Tokens split zigzag: each request cuts into `2 * tp`
chunks and rank `r` owns chunks `r` and `2 * tp - 1 - r`, which balances
the causal work.

Both exchanges push tokens straight into peers' symmetric-memory buffers with
one Triton kernel, or fall back to NCCL when the TP group has no symmetric
memory.
"""

import functools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.symm_rendezvous import peer_rendezvous
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
    triton_scalar_specialization_rep,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.cp_common import (
    DirectCPWorkspace,
    direct_cp_enabled,
    symm_mem,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.config import CompilationConfig, VllmConfig
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadata,
    )
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.ops.dcp_shardq.context import DcpShardQContext


@dataclass(slots=True)
class ShardQMetadata:
    """This step's ShardQ: which TP rank attends which of the tokens after
    `num_decode_tokens` head-sharded decode tokens (ids relative to the first
    of them), and the forward_mqa metadata of this rank's tokens.
    """

    num_decode_tokens: int
    num_tokens_per_rank: list[int]
    # Every rank's tokens, grouped by rank, and where each group starts.
    token_ids: torch.Tensor
    rank_offsets: torch.Tensor
    # CPU view for backends that plan using host sequence-length bounds.
    local_token_ids_cpu: np.ndarray | None = None
    sequence_parallel: bool = False
    # forward_mqa metadata of this rank's tokens, which run with all heads.
    attn_metadata: "SparseMLACommonMetadata" = field(init=False)
    # Under DCP, the gathered context this rank's tokens attend instead of the
    # DCP-local caches (vllm.v1.attention.ops.dcp_shardq).
    gathered_context: "DcpShardQContext | None" = None
    # The row exchanges' (source offsets, destination addresses), built once
    # per step and shape (shard_rows / unshard_rows).
    push_rows: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict, repr=False
    )

    @property
    def local_token_ids(self) -> torch.Tensor:
        """This rank's tokens, ascending."""
        rank = get_tp_group().rank_in_group
        start = sum(self.num_tokens_per_rank[:rank])
        return self.token_ids[start : start + self.num_tokens_per_rank[rank]]


def zigzag_split(query_lens: np.ndarray, world: int) -> tuple[np.ndarray, np.ndarray]:
    """Token ids grouped by owning rank (ascending within a rank), and each
    rank's token count.

    world=4 splits each request into eight chunks, chunk `i` spanning
    `[floor(i * len / 8), floor((i + 1) * len / 8))`, and each rank gets an
    early and a late chunk:

        full:  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
        rank 0:  0                           7
        rank 1:      1                   6
        rank 2:          2           5
        rank 3:              3   4
    """
    num_chunks = 2 * world
    starts = np.cumsum(query_lens) - query_lens
    pos = np.arange(query_lens.sum()) - np.repeat(starts, query_lens)
    # The last chunk i with floor(i * len / num_chunks) <= pos.
    chunk = ((pos + 1) * num_chunks - 1) // np.repeat(query_lens, query_lens)
    owner = np.minimum(chunk, num_chunks - 1 - chunk).astype(np.uint8)
    # A stable sort of uint8 is a linear-time radix sort.
    return np.argsort(owner, kind="stable"), np.bincount(owner, minlength=world)


class ShardQSplit(NamedTuple):
    """Which TP rank attends which of the tokens after `num_decode_tokens`
    head-sharded decode tokens (ids relative to the first of them)."""

    num_decode_tokens: int
    # Token ids grouped by rank.
    token_ids: np.ndarray
    num_tokens_per_rank: np.ndarray
    sequence_parallel: bool = False

    @property
    def local_token_ids(self) -> np.ndarray:
        """This TP rank's tokens, ascending."""
        rank = get_tp_group().rank_in_group
        start = self.num_tokens_per_rank[:rank].sum()
        return self.token_ids[start : start + self.num_tokens_per_rank[rank]]


def sequence_parallel_split(num_tokens: int, world: int) -> ShardQSplit:
    """Match the contiguous, equally padded shards produced by `sp_shard`."""
    chunk = -(-num_tokens // world)
    counts = np.clip(num_tokens - np.arange(world) * chunk, 0, chunk)
    return ShardQSplit(0, np.arange(num_tokens), counts, True)


def can_use_sequence_parallel_shardq(
    sequence_parallel: bool,
    common_attn_metadata: "CommonAttentionMetadata",
    compilation_config: "CompilationConfig",
    tp_size: int,
) -> bool:
    """Whether local SP projections match this step's attention layout."""
    if not sequence_parallel:
        return False
    num_tokens = common_attn_metadata.num_actual_tokens
    capture_limit = (
        compilation_config.max_prefill_cudagraph_capture_tokens
        or compilation_config.max_cudagraph_capture_size
        or 0
    )
    if (
        compilation_config.cudagraph_mode
        and compilation_config.cudagraph_mode.mixed_mode()
        and num_tokens <= capture_limit
    ):
        # Captured projections use the full-token layout selected during warmup.
        return False
    # Slot mappings retain model-input padding, including eager DBO's DP
    # padding. sp_shard and attention must agree on the per-rank chunk size.
    input_tokens = common_attn_metadata.slot_mapping.numel()
    return -(-input_tokens // tp_size) == -(-num_tokens // tp_size)


def build_shardq_split(
    common_attn_metadata: "CommonAttentionMetadata",
    vllm_config: "VllmConfig",
    sequence_parallel: bool = False,
) -> ShardQSplit | None:
    """This step's `zigzag_split` over the TP group of the tokens after the
    decodes (requests of at most `max_decode_query_len` tokens). None when
    too few tokens follow the decodes, none of their requests is longer than
    the top-k, a rank would own no tokens, or the decode boundary does not
    match the sparse-MLA metadata's.
    """
    decode_threshold = max_decode_query_len(vllm_config)
    num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
        split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=decode_threshold
        )
    )
    if vllm_config.attention_config.hisparse_config is not None:
        hs_num_decodes, _, hs_num_decode_tokens, _ = split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=decode_threshold,
            require_uniform=True,
        )
        if (hs_num_decodes, hs_num_decode_tokens) != (
            num_decodes,
            num_decode_tokens,
        ):
            return None
    min_tokens = vllm_config.attention_config.sparse_mla_shard_q_min_tokens
    if num_prefills == 0 or num_prefill_tokens < min_tokens:
        return None
    num_reqs = common_attn_metadata.num_reqs
    seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound
    assert seq_lens is not None
    topk_tokens = vllm_config.model_config.hf_text_config.index_topk
    if int(seq_lens[num_decodes:num_reqs].max()) <= topk_tokens:
        return None
    query_lens = common_attn_metadata.query_start_loc_cpu.diff()
    prefill_lens = query_lens[num_decodes:num_reqs].numpy()
    if prefill_lens.sum() != num_prefill_tokens:
        return None
    sequence_parallel = can_use_sequence_parallel_shardq(
        sequence_parallel,
        common_attn_metadata,
        vllm_config.compilation_config,
        get_tp_group().world_size,
    )
    if sequence_parallel:
        # Match sp_shard's contiguous, equally padded input shards. Include
        # decode rows so the local projections never need remote hidden states.
        num_tokens = int(query_lens.sum())
        if num_tokens != common_attn_metadata.num_actual_tokens:
            return None
        split = sequence_parallel_split(num_tokens, get_tp_group().world_size)
        if split.num_tokens_per_rank.min() == 0:
            return None
        return split
    token_ids, num_tokens_per_rank = zigzag_split(
        prefill_lens, get_tp_group().world_size
    )
    # A rank without tokens would run FlashMLA's kernel on an empty batch,
    # which it rejects. That takes every request here being shorter than
    # 2 * world tokens; steps large enough for sparse_mla_shard_q_min_tokens
    # virtually never look like that.
    if num_tokens_per_rank.min() == 0:
        return None
    return ShardQSplit(num_decode_tokens, token_ids, num_tokens_per_rank)


@triton.jit
def _shard_q_kernel(
    q,
    q_stride,
    token_ids,
    rank_offsets,
    peer_ptrs,
    dst_stride,
    dst_col,
    width,
    BLOCK: tl.constexpr,
):
    """Push the q of token `token_ids[rank_offsets[peer] + i]` to token
    `i` of rank `peer`, at column `dst_col`."""
    i = tl.program_id(0).to(tl.int64)
    peer = tl.program_id(1)
    start = tl.load(rank_offsets + peer)
    valid = start + i < tl.load(rank_offsets + peer + 1)
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = valid & (col < width)
    src_token = tl.load(token_ids + start + i, mask=valid, other=0)
    dst = tl.load(peer_ptrs + peer).to(tl.pointer_type(q.dtype.element_ty))
    vals = tl.load(q + src_token * q_stride + col, mask=mask)
    tl.store(dst + i * dst_stride + dst_col + col, vals, mask=mask)


@triton.jit(do_not_specialize=["num_decode_tokens"])
def _unshard_out_kernel(
    out,
    out_stride,
    local_token_ids,
    peer_ptrs,
    num_decode_tokens,
    world,
    width,
    BLOCK: tl.constexpr,
):
    """Push head block `j` of local token `p` to rank `j`, at the
    token's index after the `num_decode_tokens` decode tokens."""
    pid = tl.program_id(0)
    p = (pid // world).to(tl.int64)
    j = pid % world
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < width
    dst_token = tl.load(local_token_ids + p) + num_decode_tokens
    dst = tl.load(peer_ptrs + j).to(tl.pointer_type(out.dtype.element_ty))
    vals = tl.load(out + p * out_stride + j * width + col, mask=mask)
    tl.store(dst + dst_token * width + col, vals, mask=mask)


_PUSH_BLOCK = 1024


class ShardQWorkspace(DirectCPWorkspace):
    """The exchange buffers in symmetric memory, with one slot per ubatch."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        num_ubatches: int,
        q: tuple[tuple[int, ...], torch.dtype],
        out: tuple[tuple[int, ...], torch.dtype],
    ) -> None:
        super().__init__(group, device, num_ubatches)
        # Each is its storage and every rank's address of each ubatch slot.
        self.q = self._allocate((num_ubatches, *q[0]), q[1])
        self.out = self._allocate((num_ubatches, *out[0]), out[1])
        # Any allocation's handle synchronizes the whole group.
        self.handle = self._allocations[0][1]


# Shared by every ShardQ layer; without it the exchanges use NCCL.
_workspace: ShardQWorkspace | None = None


def shardq_rank_tokens(vllm_config: "VllmConfig", num_tokens: int) -> int:
    """Most of `num_tokens` a TP rank owns under ShardQ: at most two chunks of
    ceil(n / (2 * tp)) per request."""
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    max_reqs = vllm_config.scheduler_config.max_num_seqs
    return min(num_tokens, -(-num_tokens // tp_size) + 2 * max_reqs)


def allocate_shardq_buffers(
    vllm_config: "VllmConfig",
    num_heads: int,
    query_head_dim: int,
    output_head_dim: int,
    query_dtype: torch.dtype,
    output_dtype: torch.dtype,
) -> None:
    """Allocate the worst-case exchange buffers, if the TP group has symmetric
    memory. `num_heads` are a TP rank's."""
    logger.info_once(
        "Sharding sparse MLA prefill steps of >= %d tokens across TP ranks by "
        "token (sparse_mla_shard_q).",
        vllm_config.attention_config.sparse_mla_shard_q_min_tokens,
    )
    global _workspace
    group = get_tp_group()
    if _workspace is not None or not direct_cp_enabled(group, torch.bfloat16, None):
        return
    max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    max_local_tokens = shardq_rank_tokens(vllm_config, max_num_tokens)
    num_ubatches = max(vllm_config.parallel_config.num_ubatches, 1)
    device = torch.device(
        current_platform.device_type, torch.accelerator.current_device_index()
    )
    _workspace = ShardQWorkspace(
        group.device_group,
        device,
        num_ubatches,
        q=(
            (max_local_tokens, group.world_size * num_heads, query_head_dim),
            query_dtype,
        ),
        out=((max_num_tokens, num_heads, output_head_dim), output_dtype),
    )


def _all_to_all(
    send: torch.Tensor,
    recv: torch.Tensor,
    send_counts: list[int] | None,
    recv_counts: list[int] | None,
) -> None:
    # Exchange bytes: NCCL may lack the dtype (e.g. fp8).
    dist.all_to_all_single(
        recv.view(torch.uint8),
        send.view(torch.uint8),
        output_split_sizes=recv_counts,
        input_split_sizes=send_counts,
        group=get_tp_group().device_group,
    )


def shard_q(
    q: torch.Tensor | tuple[torch.Tensor, torch.Tensor], metadata: ShardQMetadata
) -> tuple[torch.Tensor, torch.Tensor]:
    """[T, H, D] head shards -> the decode tokens, still head-sharded, and
    this rank's token shard with every rank's heads, [T_rank, world * H, D]."""
    if isinstance(q, tuple):
        q = torch.cat(q, dim=-1)
    decode_q, q = q[: metadata.num_decode_tokens], q[metadata.num_decode_tokens :]
    _, heads, dim = q.shape
    assert q[0].is_contiguous()
    group = get_tp_group()
    world = group.world_size
    num_local = metadata.num_tokens_per_rank[group.rank_in_group]
    if _workspace is None:
        # Every rank sends this rank its num_local tokens, in rank order.
        recv = q.new_empty((world, num_local, heads, dim))
        _all_to_all(
            q.index_select(0, metadata.token_ids),
            recv,
            metadata.num_tokens_per_rank,
            None,
        )
        return decode_q, torch.cat(list(recv), dim=1)
    storage, peer_ptrs = _workspace.q
    assert storage.shape[2:] == (world * heads, dim)
    ubatch = dbo_current_ubatch_id()
    width = heads * dim
    # Peers may still read the previous exchange from their buffers.
    _workspace.handle.barrier(channel=ubatch)
    grid = (max(metadata.num_tokens_per_rank), world, triton.cdiv(width, _PUSH_BLOCK))
    _shard_q_kernel[grid](
        q,
        q.stride(0),
        metadata.token_ids,
        metadata.rank_offsets,
        peer_ptrs[ubatch],
        world * width,
        group.rank_in_group * width,
        width,
        BLOCK=_PUSH_BLOCK,
    )
    _workspace.handle.barrier(channel=ubatch)
    # Views the buffer, which the next exchange reuses.
    return decode_q, storage[ubatch, :num_local]


def unshard_out(
    out: torch.Tensor, metadata: ShardQMetadata, decode_out: torch.Tensor | None
) -> torch.Tensor:
    """This rank's token shard of the attention output [T_rank, world * H, D]
    -> [T, H, D] head shards, after the head-sharded `decode_out`."""
    assert out[0].is_contiguous()
    world = get_tp_group().world_size
    num_local, heads, dim = out.shape[0], out.shape[1] // world, out.shape[2]
    num_split_tokens = sum(metadata.num_tokens_per_rank)
    num_tokens = metadata.num_decode_tokens + num_split_tokens
    if _workspace is None:
        # One block of heads per destination rank.
        send = torch.stack(out.chunk(world, dim=1))
        recv = out.new_empty((num_split_tokens, heads, dim))
        _all_to_all(send, recv, None, metadata.num_tokens_per_rank)
        restored = out.new_empty((num_tokens, heads, dim))
        restored[metadata.num_decode_tokens :].index_copy_(0, metadata.token_ids, recv)
    else:
        storage, peer_ptrs = _workspace.out
        assert storage.shape[2:] == (heads, dim)
        ubatch = dbo_current_ubatch_id()
        width = heads * dim
        _workspace.handle.barrier(channel=ubatch)
        _unshard_out_kernel[(num_local * world, triton.cdiv(width, _PUSH_BLOCK))](
            out,
            out.stride(0),
            metadata.local_token_ids,
            peer_ptrs[ubatch],
            metadata.num_decode_tokens,
            world,
            width,
            BLOCK=_PUSH_BLOCK,
        )
        _workspace.handle.barrier(channel=ubatch)
        # Views the buffer, which the next exchange reuses.
        restored = storage[ubatch, :num_tokens]
    if decode_out is not None:
        restored[: metadata.num_decode_tokens] = decode_out
    return restored


# Row exchanges over symmetric memory -----------------------------------------
#
# Generic pieces shared with other token-sharded paths: geometrically grown
# symmetric-memory buffers keyed by (group, role, dtype) (`_symm_buffer`) and a
# one-kernel push of rows to absolute peer addresses between two barriers
# (`_push_rows`). DCP ShardQ v2 (`dcp_prefill_layout="shardq_v2"`) uses them to
# exchange the 16-bit query before W_UK and the value output after W_UV
# (`shard_rows` / `unshard_rows`), and for the rank-major context's flag words.


@dataclass
class _SymmBuffer:
    storage: torch.Tensor
    handle: Any
    # Every rank's buffer address, [world].
    peer_ptrs: torch.Tensor


# Grown geometrically; outgrown buffers stay alive for queued kernels.
_buffers: dict[tuple, _SymmBuffer] = {}
_retired: list[_SymmBuffer] = []


def _symm_buffer(
    group: dist.ProcessGroup, role: str, numel: int, dtype: torch.dtype, device
) -> _SymmBuffer:
    """The symmetric-memory buffer `role` of `group` with at least `numel`
    elements of `dtype`. Sizes must depend only on values every rank shares
    (the configuration, the step's split), so every rank grows (and
    rendezvouses) in lockstep. Roles starting with "q_pad" are zeroed once:
    no exchange writes their padding heads."""
    key = (group.group_name, role, dtype)
    buf = _buffers.get(key)
    if buf is not None and buf.storage.numel() >= numel:
        return buf
    if buf is not None:
        _retired.append(buf)
    capacity = max(numel, 2 * buf.storage.numel() if buf is not None else 0)
    storage = symm_mem.empty(capacity, dtype=dtype, device=device)
    if role.startswith("q_pad"):
        storage.view(torch.uint8).zero_()
    # Peer stores and barriers only: no multicast object (the rack's pool is
    # shared, and outgrown buffers keep theirs alive).
    handle = peer_rendezvous(storage, group.group_name)
    peer_ptrs = torch.tensor(
        [
            handle.get_buffer(peer, [capacity], dtype, 0).data_ptr()
            for peer in range(group.size())
        ],
        dtype=torch.int64,
        device=device,
    )
    buf = _buffers[key] = _SymmBuffer(storage, handle, peer_ptrs)
    return buf


class PushRowsKernel(VllmTritonJitKernel["PushRowsKernel.CompileKey"]):
    """Copy `width` elements of `src` from `src_offsets[row]` to the absolute
    address `dst_addresses[row]` (a peer's symmetric memory)."""

    BLOCK = 1024

    @dataclass(frozen=True)
    class CompileKey:
        dtype: torch.dtype
        # Triton specializes the row width (1, multiples of 16, others) and
        # the source address (16-byte aligned or not).
        width: int
        src_aligned: bool

    @staticmethod
    @triton.jit
    def shardq_push_rows_kernel(
        src, src_offsets, dst_addresses, width, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = col < width
        source = tl.load(src_offsets + row)
        dst = tl.load(dst_addresses + row).to(tl.pointer_type(src.dtype.element_ty))
        tl.store(dst + col, tl.load(src + source + col, mask=mask), mask=mask)

    # A descriptive CUDA symbol for traces.
    kernel = shardq_push_rows_kernel

    def dispatch(  # type: ignore[override]
        self, *, dtype: torch.dtype, width: int, src_aligned: bool
    ) -> CompileKey:
        return self.CompileKey(
            dtype=dtype,
            width=triton_scalar_specialization_rep(width),
            src_aligned=src_aligned,
        )

    def get_warmup_keys(  # type: ignore[override]
        self, *, rows: tuple[tuple[torch.dtype, int], ...]
    ) -> list[CompileKey]:
        """Keys of exchanges of rows of `width` elements of `dtype`, for each
        `(dtype, width)` of `rows`. A source of whole 16-byte rows starts
        aligned, at any row."""
        keys = []
        for dtype, width in rows:
            aligned = width * dtype.itemsize % 16 == 0
            for src_aligned in dict.fromkeys((True, aligned)):
                keys.append(
                    self.dispatch(dtype=dtype, width=width, src_aligned=src_aligned)
                )
        return keys

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        return dict(
            src=TritonWarmupTensor(compile_key.dtype, aligned=compile_key.src_aligned),
            src_offsets=TritonWarmupTensor(torch.int64),
            dst_addresses=TritonWarmupTensor(torch.int64),
            width=compile_key.width,
        )

    @kernel_launcher
    def __call__(
        self,
        src: torch.Tensor,
        src_offsets: torch.Tensor,
        dst_addresses: torch.Tensor,
        width: int,
    ) -> LaunchSpec:
        return (src_offsets.shape[0], triton.cdiv(width, self.BLOCK)), dict(
            BLOCK=self.BLOCK
        )


PUSH_ROWS_KERNEL = PushRowsKernel()


def _push_rows(
    src: torch.Tensor,
    src_offsets: torch.Tensor,
    dst_addresses: torch.Tensor,
    width: int,
    handle: Any,
) -> None:
    """Push rows of `src` (element offsets `src_offsets`) to peer addresses
    `dst_addresses`, between two barriers of `handle`'s group: the first lets
    peers finish reading the previous exchange, the second publishes this
    one."""
    handle.barrier()
    if src_offsets.numel():
        PUSH_ROWS_KERNEL(src, src_offsets, dst_addresses, width)
    handle.barrier()


@functools.cache
def _tp_has_symm_mem() -> bool:
    # A collective probe; every TP rank reaches the first exchange together.
    return direct_cp_enabled(get_tp_group(), torch.bfloat16, None)


def _rows_use_symm_mem() -> bool:
    return symm_mem is not None and _tp_has_symm_mem()


def max_rank_tokens(max_tokens: int, max_reqs: int, world: int) -> int:
    """The most tokens a rank owns in a step of `max_tokens` tokens over
    `max_reqs` requests: two pieces of ceil(n / (2 * world)) per request."""
    return min(max_tokens, -(-max_tokens // world) + 2 * max_reqs)


def reserve_shard_rows_buffers(
    max_tokens: int,
    max_reqs: int,
    num_local_heads: int,
    q_dim: int,
    out_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Allocate `shard_rows` / `unshard_rows` buffers of a worst-case step in
    the memory profile (symmetric memory lives outside the torch caching
    allocator for good, so it counts as non-torch memory; NCCL transients are
    reserved inside the profiled peak instead)."""
    group = get_tp_group()
    world = group.world_size
    q_numel = (
        max_rank_tokens(max_tokens, max_reqs, world) * world * num_local_heads * q_dim
    )
    out_numel = max_tokens * num_local_heads * out_dim
    if _rows_use_symm_mem():
        _symm_buffer(group.device_group, "rows_q", q_numel, dtype, device)
        _symm_buffer(group.device_group, "rows_out", out_numel, dtype, device)
    else:
        _ = torch.empty(
            2 * (q_numel + out_numel) * dtype.itemsize, dtype=torch.uint8, device=device
        )


def _rank_rows(metadata: ShardQMetadata, device: torch.device):
    """(destination rank, position there) of each `token_ids` row."""
    key = ("rank_rows",)
    rows = metadata.push_rows.get(key)
    if rows is None:
        counts = metadata.num_tokens_per_rank
        host = torch.from_numpy(
            np.stack(
                (
                    np.repeat(np.arange(len(counts)), counts),
                    np.concatenate([np.arange(n) for n in counts] or [[]]),
                )
            ).astype(np.int64)
        )
        if device.type == "cuda":
            host = host.pin_memory()
        rows = metadata.push_rows[key] = tuple(host.to(device, non_blocking=True))
    return rows


def shard_rows(q: torch.Tensor, metadata: ShardQMetadata) -> torch.Tensor:
    """[T, H_local, D] head shards of the step's prefill tokens (those after
    its `num_decode_tokens` decode tokens) -> this rank's token slice with
    every rank's heads, [T_rank, world * H_local, D], in any dtype and width
    (e.g. the 16-bit query before W_UK). The symmetric-memory result views a
    buffer that the next call reuses."""
    _, heads, dim = q.shape
    assert q.stride(2) == 1 and q.stride(1) == dim
    group = get_tp_group()
    world, rank = group.world_size, group.rank_in_group
    num_local = metadata.num_tokens_per_rank[rank]
    all_heads = world * heads
    if not _rows_use_symm_mem():
        recv = q.new_empty((world, num_local, heads, dim))
        dist.all_to_all_single(
            recv.view(torch.uint8),
            q.index_select(0, metadata.token_ids).view(torch.uint8),
            output_split_sizes=None,
            input_split_sizes=metadata.num_tokens_per_rank,
            group=group.device_group,
        )
        return recv.transpose(0, 1).reshape(num_local, all_heads, dim)
    buf = _symm_buffer(
        group.device_group,
        "rows_q",
        max(metadata.num_tokens_per_rank) * all_heads * dim,
        q.dtype,
        q.device,
    )
    key = ("q", q.stride(0), heads, dim, buf.storage.data_ptr())
    rows = metadata.push_rows.get(key)
    if rows is None:
        row_peer, row_pos = _rank_rows(metadata, q.device)
        # Row t goes to its owner, at its position there and this rank's heads.
        dst = (row_pos * all_heads + rank * heads) * dim
        rows = metadata.push_rows[key] = (
            metadata.token_ids * q.stride(0),
            buf.peer_ptrs[row_peer] + dst * q.element_size(),
        )
    _push_rows(q, *rows, heads * dim, buf.handle)
    return buf.storage[: num_local * all_heads * dim].view(num_local, all_heads, dim)


def unshard_rows(out: torch.Tensor, metadata: ShardQMetadata) -> torch.Tensor:
    """This rank's token slice [T_rank, world * H_local, D] -> the step's
    prefill tokens' head shards [T, H_local, D] (e.g. the value output after
    W_UV). The symmetric-memory result views a buffer that the next call
    reuses."""
    _, all_heads, dim = out.shape
    group = get_tp_group()
    world, rank = group.world_size, group.rank_in_group
    heads = all_heads // world
    num_local = metadata.num_tokens_per_rank[rank]
    num_tokens = sum(metadata.num_tokens_per_rank)
    assert out.shape[0] == num_local
    assert out.stride(2) == 1 and out.stride(1) == dim
    if not _rows_use_symm_mem():
        send = out.view(num_local, world, heads, dim).transpose(0, 1).contiguous()
        recv = out.new_empty((num_tokens, heads, dim))
        dist.all_to_all_single(
            recv,
            send.view(world * num_local, heads, dim),
            output_split_sizes=metadata.num_tokens_per_rank,
            input_split_sizes=None,
            group=group.device_group,
        )
        restored = recv.new_empty((num_tokens, heads, dim))
        restored.index_copy_(0, metadata.token_ids, recv)
        return restored
    buf = _symm_buffer(
        group.device_group, "rows_out", num_tokens * heads * dim, out.dtype, out.device
    )
    key = ("out", out.stride(0), heads, dim, buf.storage.data_ptr())
    rows = metadata.push_rows.get(key)
    if rows is None:
        # Local token p's head block j goes to rank j, at the token's row.
        local = metadata.local_token_ids
        peers = torch.arange(world, device=out.device)
        src = (
            torch.arange(num_local, device=out.device)[:, None] * out.stride(0)
            + peers[None, :] * heads * dim
        )
        dst = buf.peer_ptrs[None, :] + (
            local[:, None] * heads * dim * out.element_size()
        )
        rows = metadata.push_rows[key] = (src.reshape(-1), dst.reshape(-1))
    _push_rows(out, *rows, heads * dim, buf.handle)
    return buf.storage[: num_tokens * heads * dim].view(num_tokens, heads, dim)
