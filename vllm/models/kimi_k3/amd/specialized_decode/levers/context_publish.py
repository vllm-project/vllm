# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP8 DSpark context publication on the rejoined C1 preparation stream."""

import os
from functools import partial

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.ops import ll_allreduce as ll
from vllm.models.kimi_k3.amd.ops.ll_allreduce import _opaque0
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

logger = init_logger(__name__)


# K31_GATHER_NOWAIT=1: the eight peer stores of each published word without
# the volatile wait. Read once; part of the kernel key.
GATHER_NOWAIT = tl.constexpr(os.getenv("K31_GATHER_NOWAIT", "0") == "1")


@triton.jit
def _wt_store(addr, word):
    """tl.store(addr, word, cache_modifier=".wt") without the wait for the
    write's acknowledgement: Triton lowers ".wt" to a volatile store, which
    LLVM follows with s_waitcnt vmcnt(0), so eight peer stores took eight
    serial xGMI round trips. Same instruction from inline asm (LLVM does not
    count it; its later waits only become more conservative). One element
    per thread: every lane stores its own word. The dummy result is
    early-clobber and s_nop 2 holds the payload registers while the store
    reads them."""
    tl.inline_asm_elementwise(
        "global_store_dwordx2 $1, $2, off sc0 sc1\n\ts_nop 2\n\tv_mov_b32 $0, 0",
        "=&v,v,v",
        [addr.to(tl.int64), word.to(tl.int64, bitcast=True)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _gather_ctx(
    X,
    Out,
    Mbox,
    Peers,
    Epoch,
    Pos,
    Table,
    CtxPos,
    CtxSlot,
    ME: tl.constexpr,
    REGION: tl.constexpr,
    CH: tl.constexpr,
    SPIN: tl.constexpr,
    STRIDE: tl.constexpr,
    BS: tl.constexpr,
    PAD: tl.constexpr,
):
    # Each program owns an independent, stable mailbox range. Program P is
    # disjoint from the gather programs and owns only the side context rows.
    p = tl.program_id(0)
    if p == (3584 + CH - 1) // CH:
        if Pos is not None:
            j = tl.arange(0, 8)
            pos = tl.load(Pos + j)
            page = tl.minimum(pos // BS, STRIDE - 1)
            physical = tl.load(Table + page).to(tl.int64)
            slot = tl.where(physical != 0, physical * BS + pos % BS, PAD)
            tl.store(CtxPos + j, pos)
            tl.store(CtxSlot + j, slot)
    else:
        epoch = tl.load(Epoch + p)
        flag = (epoch & 0xFFFFFFFF).to(tl.uint64)
        par = epoch & 1
        k = p * CH + tl.arange(0, CH)
        km = k < 3584
        x = tl.load(
            X.to(tl.pointer_type(tl.uint32), bitcast=True) + k, mask=km, other=0
        )
        word = x.to(tl.uint64) | (flag << 32)
        if GATHER_NOWAIT:
            # Full tiles only (km is all true): one element per thread at
            # one warp, so no lane stores another lane's word.
            tl.static_assert(3584 % CH == 0 and CH == 64)
            for peer in tl.static_range(8):
                dst = tl.load(Peers + peer).to(tl.pointer_type(tl.uint64))
                _wt_store(dst + (par * 8 + ME) * REGION + k, word)
        else:
            for peer in tl.static_range(8):
                dst = tl.load(Peers + peer).to(tl.pointer_type(tl.uint64))
                tl.store(
                    dst + (par * 8 + ME) * REGION + k,
                    word,
                    mask=km,
                    cache_modifier=".wt",
                )
        src = tl.arange(0, 8)[:, None]
        off = Mbox + (par * 8 + src) * REGION + k[None, :]
        valid = (src >= 0) & km[None, :]
        packet = tl.load(off, mask=valid, other=0, cache_modifier=".cv")
        ok = tl.min(
            tl.min(tl.where(valid, ((packet >> 32) == flag).to(tl.int32), 1), 1), 0
        )
        spin = 0
        while (ok == 0) & (spin < SPIN):
            packet = tl.load(
                off + _opaque0(), mask=valid, other=0, cache_modifier=".cv"
            )
            ok = tl.min(
                tl.min(tl.where(valid, ((packet >> 32) == flag).to(tl.int32), 1), 1), 0
            )
            spin += 1
        if ok == 0:
            # Never publish hidden states from stale generation tags.
            tl.inline_asm_elementwise(
                "s_trap 2", "=v", [], dtype=tl.int32, is_pure=False, pack=1
            )
        else:
            out = Out.to(tl.pointer_type(tl.uint32), bitcast=True)
            where = (k // 448)[None, :] * 3584 + src * 448 + (k % 448)[None, :]
            tl.store(out + where, (packet & 0xFFFFFFFF).to(tl.uint32), mask=valid)
        tl.store(Epoch + p, epoch + 1)


def _call(wire, x, hidden, metadata=None, *, warm=False):
    # Always exchange the same 56 full tiles. An extra local CTA computes
    # context slots, consuming no mailbox words or epochs.
    if metadata is None:
        positions = table = ctxpos = slots = None
        block = stride = 1
        grid = (56,)
    else:
        positions, table, ctxpos, slots, block = metadata
        stride = table.stride(0)
        grid = (57,)
    fn = _gather_ctx.warmup if warm else _gather_ctx[grid]
    fn(
        x,
        hidden,
        wire.mbox,
        wire.peers.addresses,
        wire.ep,
        positions,
        table,
        ctxpos,
        slots,
        ME=wire.rank,
        REGION=wire.region,
        CH=64,
        SPIN=ll.SPIN_MAX,
        STRIDE=stride,
        BS=block,
        PAD=PAD_SLOT_ID,
        num_warps=1,
        **({"grid": grid} if warm else {}),
    )


def stage(wire, x):
    """Local fallback for the exact wire shape. Use ordinary slot preparation."""
    x = x.contiguous()
    if x.data_ptr() % 4:
        x = x.clone()
    hidden = x.new_empty((8, 7168))
    _call(wire, x, hidden)
    return hidden


def configure(ag, device, group):
    """Choose the immutable tile protocol collectively at side mailbox setup."""
    enabled = (
        os.getenv("K31_CONTEXT_PUBLISH") == "1"
        and bool(torch.version.hip)
        and os.getenv("VLLM_K31_SIDECTX_VERIFY") != "1"
        and ag.tp == 8
        and ag.region >= 3584
        and ag.ep.numel() >= 56
        and all(
            os.getenv(flag) == "1"
            for flag in (
                "K31_SHARED_PREP_STREAM",
                "K31_CONTEXT_FC",
                "K31_DFLASH_PAD",
                "K31_VERIFY_QUERY",
                "K31_DRAFT_REJOIN",
                "K31_TARGET_HEAD_INLINE",
                "K31_TARGET_OUTPUTS",
            )
        )
    )
    if enabled:
        # JIT only. The existing mailbox has the same strides and alignment.
        try:
            x = torch.empty((8, 896), dtype=torch.bfloat16, device=device)
            _call(ag, x, x.new_empty((8, 7168)), warm=True)
        except Exception:
            enabled = False
            logger.warning("K31_CONTEXT_PUBLISH tile warmup failed", exc_info=True)

    # Every side AG participates, including ranks with the option disabled.
    # A mixed launch or a failed local warmup keeps the original protocol.
    vote = torch.tensor([int(enabled)], dtype=torch.int32, device="cpu")
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    if vote.item():
        ag.context_tiles = ll.LLAllGather(device, group, ag.rank, 8)
    elif os.getenv("K31_CONTEXT_PUBLISH") == "1":
        logger.warning("K31_CONTEXT_PUBLISH off after TP8 startup vote")


def _eligible(spec, batch):
    return bool(
        spec.max_num_reqs == spec.dp_size == spec.dcp_size == 1
        and spec.pcp_manager is None
        and spec.num_query_per_req == spec.num_speculative_steps == 7
        and spec.sample_from_anchor
        and len(spec.draft_kv_cache_group_ids) == 1
        and spec.block_tables.cp_rank == 0
        and spec.block_tables.cp_size == 1
        and batch.num_reqs == batch.num_reqs_after_padding == 1
        and batch.num_tokens == batch.num_tokens_after_padding == 8
        and batch.num_draft_tokens == 7
        and not batch.has_prefill
        and not batch.has_structured_output_reqs
        and batch.idx_mapping_np.shape == (1,)
        and batch.idx_mapping_np[0] == 0
    )


def _buffers(spec, side, local, positions):
    (gid,) = spec.draft_kv_cache_group_ids
    bt = spec.block_tables
    if not 0 <= gid < len(bt.input_block_tables):
        return None
    table = bt.input_block_tables[gid]
    block = bt.block_sizes[gid]
    if (
        type(block) is not int
        or not 1 <= block <= 16384
        or table.ndim != 2
        or table.shape[0] != 1
        or not 1 <= table.shape[1] <= 65536
        or table.stride() != (table.shape[1], 1)
        or side.ctx_slots.ndim != 2
        or side.ctx_slots.shape[0] != 1
    ):
        return None
    hidden = spec.hidden_states[:8]
    ctxpos = side.ctx_pos[:8]
    slots = side.ctx_slots[0, :8]
    tensors = (
        (local, (8, 896), torch.bfloat16),
        (hidden, (8, 7168), torch.bfloat16),
        (positions, (8,), torch.int64),
        (table, tuple(table.shape), torch.int32),
        (ctxpos, (8,), torch.int64),
        (slots, (8,), torch.int64),
    )
    if not local.is_cuda or any(
        t.device != local.device
        or tuple(t.shape) != shape
        or t.dtype != dtype
        or not t.is_contiguous()
        or t.data_ptr() % 16
        for t, shape, dtype in tensors
    ):
        return None
    if len({t.untyped_storage().data_ptr() for t, _, _ in tensors}) != len(tensors):
        return None
    return hidden, positions, table, ctxpos, slots, block


def prepare(spec, side):
    """Compile without exchanging data. Retain only the launch constants."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers.context_fc import projection

    if (
        projection(spec) is None
        or len(spec.draft_kv_cache_group_ids) != 1
        or side.ag.context_tiles is None
        or torch.cuda.is_current_stream_capturing()
        or not torch.version.hip
        or side.ag.tp != 8
        or not 8 <= spec.max_model_len <= 1048576
        or os.getenv("K31_DFLASH_PAD") != "1"
        or os.getenv("K31_VERIFY_QUERY") != "1"
    ):
        return None
    x = spec.hidden_states.new_empty((8, 896))
    buffers = _buffers(spec, side, x, side.ctx_pos.new_empty(8))
    if buffers is None:
        return None
    try:
        _call(side.ag.context_tiles, x, buffers[0], buffers[1:], warm=True)
    except Exception:
        # No launch occurred. The ordinary gather uses the agreed wire even
        # if only this rank falls back to a separately prepared slot table.
        logger.warning("K31_CONTEXT_PUBLISH warmup failed", exc_info=True)
        return None
    return partial(_publish, key=(buffers[2].stride(0), buffers[-1]))


def _publish(runner, state, side, local, *, key):
    spec = runner.speculator
    ib = state.input_batch
    if (
        torch.cuda.is_current_stream_capturing()
        or not _eligible(spec, ib)
        or spec._sd_side is not side
        or spec.block_tables is not runner.block_tables
        or state.num_spec_tokens_to_schedule != 7
        or ib.query_start_loc.shape != (2,)
        or ib.query_start_loc.dtype != torch.int32
        or ib.query_start_loc.device != local.device
        or ib.query_start_loc.data_ptr() % 4
        or not ib.query_start_loc.is_contiguous()
    ):
        return False
    buffers = _buffers(spec, side, local, ib.positions)
    if (
        buffers is None
        or key != (buffers[2].stride(0), buffers[-1])
        or ib.query_start_loc.untyped_storage().data_ptr()
        in {b.untyped_storage().data_ptr() for b in buffers[:-1]}
    ):
        return False
    # Caller has matched the actual target graph, local FC, weight and five
    # auxiliary buffers. No launch failure may fall through to a second gather.
    _call(side.ag.context_tiles, local, buffers[0], buffers[1:])
    logger.info_once("K31_CONTEXT_PUBLISH gathered DSpark hidden rows and slots")
    logger.info_once("K31_CONTEXT_FC consumed the target graph's local DSpark FC")
    return True
