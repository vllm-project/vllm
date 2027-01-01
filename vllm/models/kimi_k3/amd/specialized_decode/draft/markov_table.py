# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One immutable TP8 shard of the DSpark Markov biases on gfx950.

Only the first BF16 rounding is precomputed. Gumbel noise, position, the
base logits, all seven selected tokens and their probability-cache rows
depend on the current replay. Forty 512-column producers cover the entire
local vocabulary. Each of the original 80 readers consumes four producer
tiles and acknowledges the same final vote as in the direct FAN protocol.
Every rank captures only one protocol and replays it in the same order.
"""

import os
from dataclasses import dataclass

import torch

from vllm.models.kimi_k3.amd.ops.markov_sample import _pack_key
from vllm.models.kimi_k3.amd.specialized_decode.draft import cache_read
from vllm.models.kimi_k3.amd.specialized_decode.draft.cache_read import (
    _consume,
    _step_inputs,
)
from vllm.models.kimi_k3.amd.specialized_decode.draft.markov import (
    _block_key,
    _rank_keys,
    _w_chunk,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row


@triton.jit
def _bias(
    wa,
    wb,
    wc,
    wd,
    prev,
    w1_ptr,
    RANK: tl.constexpr,
    K_CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Identical prefix of markov._block_key through the first BF16 rounding.
    k = tl.arange(0, K_CHUNK)
    e_ptr = w1_ptr + prev * RANK + k
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    acc += tl.sum(wa.to(tl.float32) * tl.load(e_ptr).to(tl.float32)[None, :], axis=1)
    acc += tl.sum(
        wb.to(tl.float32) * tl.load(e_ptr + K_CHUNK).to(tl.float32)[None, :], axis=1
    )
    acc += tl.sum(
        wc.to(tl.float32) * tl.load(e_ptr + 2 * K_CHUNK).to(tl.float32)[None, :], axis=1
    )
    acc += tl.sum(
        wd.to(tl.float32) * tl.load(e_ptr + 3 * K_CHUNK).to(tl.float32)[None, :], axis=1
    )
    return acc.to(tl.bfloat16)


@triton.jit
def _populate(w1, w2, table, me, ROWS: tl.constexpr):
    # Each workgroup keeps four W2 chunks live, like the serving kernel.
    # Each destination slab is under 2^31 bytes.
    p = tl.program_id(0)
    row = tl.program_id(1) * ROWS
    vl = p * 128 + tl.arange(0, 128)
    v = vl + me * 20480
    mask = vl < 20480
    wa = _w_chunk(w2, v, mask, 0, 512, 128)
    wb = _w_chunk(w2, v, mask, 1, 512, 128)
    wc = _w_chunk(w2, v, mask, 2, 512, 128)
    wd = _w_chunk(w2, v, mask, 3, 512, 128)
    for i in tl.range(ROWS, num_stages=1, loop_unroll_factor=1):
        prev = (row + i).to(tl.int64)
        bias = _bias(wa, wb, wc, wd, prev, w1, 512, 128, 128)
        tl.store(table + prev * 20480 + vl, bias)


@triton.jit
def _audit_rows(w1, w2, table, negative_zero, rows, bad, me):
    # Independent production helper, one (previous token,128 outputs) tile.
    # Adding BF16 -0 keeps both signed zeros, unlike adding +0.
    p = tl.program_id(0)
    i = tl.program_id(1)
    prev = tl.load(rows + i).to(tl.int64)
    vl = p * 128 + tl.arange(0, 128)
    v = vl + me * 20480
    mask = vl < 20480
    wa = _w_chunk(w2, v, mask, 0, 512, 128)
    wb = _w_chunk(w2, v, mask, 1, 512, 128)
    wc = _w_chunk(w2, v, mask, 2, 512, 128)
    wd = _w_chunk(w2, v, mask, 3, 512, 128)
    _, want = _block_key(
        wa,
        wb,
        wc,
        wd,
        prev,
        w1,
        negative_zero,
        vl,
        mask,
        v,
        me * 20480 + p * 128,
        0,
        0,
        0.0,
        True,
        512,
        128,
        128,
    )
    actual = tl.load(table + prev * 20480 + vl)
    bits = actual.to(tl.uint16, bitcast=True)
    wrong = (bits != want.to(tl.uint16, bitcast=True)) | ((bits & 0x7F80) == 0x7F80)
    tl.store(bad + i * 160 + p, tl.sum(wrong.to(tl.int32), axis=0))


@triton.jit
def _vote(words, tag, N: tl.constexpr, SPACES: tl.constexpr):
    lane = tl.arange(0, SPACES)
    expected = tag << 50
    addr = (
        words
        + lane
        + tl.inline_asm_elementwise(
            "v_mov_b32 $0, 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
    )
    value = tl.load(addr, mask=lane < N, other=expected, cache_modifier=".cv")
    best = tl.max(value ^ expected, 0)
    spin = 0
    while ((best >> 50) != 0) & (spin < 1048576):
        zero = tl.inline_asm_elementwise(
            "v_mov_b32 $0, 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
        value = tl.load(
            words + lane + zero, mask=lane < N, other=expected, cache_modifier=".cv"
        )
        best = tl.max(value ^ expected, 0)
        spin += 1
    if (best >> 50) != 0:
        tl.inline_asm_elementwise(
            "s_trap 2", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
    return best | expected


@triton.jit
def _copy(
    local, peers, k, me, tag, idx_map, cache, stride0, stride1, mapping, B: tl.constexpr
):
    P: tl.constexpr = 20480 // B
    C: tl.constexpr = 2048 // B
    rank = k // 10
    data = tl.load(peers + rank).to(tl.pointer_type(tl.uint64)) + 2048 + (k % 10) * 1024
    for step in tl.range(7, num_stages=1, loop_unroll_factor=1):
        if step < 6:
            _rank_keys(local + 73728 + step * (8 * P) + k * C, tag, C)
        else:
            _rank_keys(local + rank * (P + 80) + (k % 10) * C, tag, C)
        req = tl.load(idx_map + step).to(tl.int64)
        row = draft_logits_row(req, mapping)
        _consume(data + step * 10240, cache, row, step, k, tag, stride0, stride1)
    tl.debug_barrier()
    dest = tl.load(peers + tl.arange(0, 8)).to(tl.pointer_type(tl.uint64))
    tl.store(dest + me * (P + 80) + P + k, tag << 50, cache_modifier=".wt")


@triton.jit
def _publish(local, vals, step, first, tag, B: tl.constexpr):
    u = vals.to(tl.uint16, bitcast=True).to(tl.uint64)
    a, b = tl.split(tl.reshape(u, [B // 2, 2]))
    words = a | (b << 16) | (tag << 32)
    j = tl.arange(0, B // 2)
    start = 2048 + step * 10240 + first // 2
    tl.store(local + start + j, words, cache_modifier=".wt")


@triton.jit
def _k31_markov_cache_read_table512(
    local,
    peers,
    ep,
    ids,
    anchor,
    tokens,
    table,
    base,
    stride,
    idx_map,
    pos_ptr,
    temp_ptr,
    seeds_ptr,
    me,
    cache,
    stride0,
    stride1,
    mapping,
    B: tl.constexpr,
):
    tl.static_assert(B == 512)
    P: tl.constexpr = 20480 // B
    EARLY: tl.constexpr = 512
    LAST: tl.constexpr = 1024
    pid = tl.program_id(0)
    tag = tl.load(ep).to(tl.uint64)
    if pid >= P:
        _copy(
            local, peers, pid - P, me, tag, idx_map, cache, stride0, stride1, mapping, B
        )
    else:
        off = me * 20480
        prev = tl.load(ids + tl.load(anchor)).to(tl.int64)
        first = pid * B
        vl = first + tl.arange(0, B)
        v = vl + off
        mask = vl < 20480
        r0 = tl.load(idx_map).to(tl.int64)
        p0 = tl.load(pos_ptr)
        simple = r0 >= 0
        for i in tl.static_range(1, 7):
            simple = simple & (tl.load(idx_map + i).to(tl.int64) == r0)
            simple = simple & (tl.load(pos_ptr + i) == p0 + i)
        t0 = tl.load(temp_ptr + r0, mask=r0 >= 0, other=0.0).to(tl.float32)
        s0 = tl.load(seeds_ptr + r0, mask=r0 >= 0, other=0)
        for step in tl.range(7, num_stages=1, loop_unroll_factor=1):
            # The last row starts beyond 2^32 bytes. Use int64 offsets.
            valid = (prev >= 0) & (prev < 163840)
            safe = tl.where(valid, prev, 0).to(tl.int64)
            bias = tl.load(table + safe * 20480 + vl, mask=mask, other=0.0).to(
                tl.float32
            )
            if valid == 0:
                tl.inline_asm_elementwise(
                    "s_trap 2", "=v", [], dtype=tl.int32, is_pure=False, pack=1
                )
            if simple:
                temp = t0
                seed = spec_step_seed(s0, step)
                pos = p0 + step - 1
            else:
                temp, seed, pos = _step_inputs(
                    idx_map, pos_ptr, temp_ptr, seeds_ptr, step
                )
            raw = tl.load(base + step * stride + vl, mask=mask, other=0.0)
            logits = (raw.to(tl.float32) + bias).to(tl.bfloat16)
            lf = tl.where(mask, logits.to(tl.float32), float("-inf"))
            value, idx = gumbel_noised_argmax(
                lf,
                v,
                mask,
                seed,
                pos,
                temp,
                IS_DRAFTING=True,
                USE_FP64=False,
                APPLY_TEMPERATURE=True,
            )
            best = _pack_key(value.to(tl.float32), off + first + idx)
            payload = (tag << 50) | ((best >> 32) << 18) | (best & 0x3FFFF)
            dest = tl.load(peers + tl.arange(0, 8)).to(tl.pointer_type(tl.uint64))
            offset = tl.where(step < 6, 73728 + step * (8 * P) + P * me, (P + 80) * me)
            tl.store(dest + offset + pid, payload, cache_modifier=".wt")
            _publish(local, logits, step, first, tag, B)
            if step < 6:
                win = _vote(local + 73728 + step * (8 * P), tag, 8 * P, EARLY)
                prev = (0x3FFFF - (win & 0x3FFFF)).to(tl.int64)
                if pid == 0:
                    tl.store(tokens + step, prev)
            else:
                if pid == 0:
                    win = _vote(local, tag, 8 * (P + 80), LAST)
                    token = (0x3FFFF - (win & 0x3FFFF)).to(tl.int64)
                    tl.store(tokens + step, token)
                    tl.store(ep, tl.where(tag >= 16382, 0, tag + 1).to(tl.int32))


VOCAB = 163840
LOCAL = 20480
SLAB = 40960
AUDIT_ROWS = 1024
TABLE_BYTES = VOCAB * LOCAL * 2
# 2,048 control words, 7 rows of paired BF16 and 6 rounds of 8 x 40 keys.
# A distinct inbox size selects this protocol for every captured graph.
WORDS = cache_read.TABLE_WORDS


def fits(free, total, allocated, reserved, utilization):
    """Conservative pre-profile gate for the 288 GiB C1 recipe.

    Reserve 48 GiB for remaining setup, activations and the 1M KV cache.
    The BF16 draft adds up to 1.25 GiB of raw data over five dense 1M
    buffers at 1280 extra bytes per token; 2 GiB are allowed for it.
    The allocator can reuse idle cached blocks. Separately require enough
    physical free bytes to cover a fresh contiguous allocation and scratch.
    """
    return (
        0 <= allocated <= reserved <= total
        and 0.9 <= utilization <= 1
        and TABLE_BYTES + (1 << 30) <= free <= total
        and min(total, free + reserved - allocated) - (1 - utilization) * total
        >= TABLE_BYTES + (_reserve_gib() << 30)
    )


def _reserve_gib() -> int:
    """GiB kept for setup, activations and the 1M KV cache (default 48);
    ``K31_MARKOV_TABLE_RESERVE_GIB`` overrides it."""
    value = os.getenv("K31_MARKOV_TABLE_RESERVE_GIB", "")
    if value:
        return int(value)
    return 48


def _native_stack(mono) -> bool:
    """The table caches only rounded Markov biases, independent of KV."""
    stack = mono.stack
    return (
        os.getenv("K31_DRAFT_BF16_STACK") == "1"
        and stack is not None
        and stack.key.tokens == 7
        and stack.key.inter == 1792
        and not stack.tables
        and not stack.captured_hosts
        and len(mono.weights) == len(mono.m.layers) == 5
        and all(
            layer.self_attn.attn.kv_cache_torch_dtype == torch.bfloat16
            for layer in mono.m.layers
        )
    )


def _decline_reason(spec, mono, group) -> str | None:
    from vllm import envs
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
    from vllm.models.kimi_k3.amd.ops import markov_sample
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    cfg = spec.vllm_config
    cache = cfg.cache_config
    device = mono.runner.epoch.device
    rank = mono.runner.rank
    if type(spec) is not DSparkSpeculator:
        return "speculator type"
    if type(spec.model) is not Qwen3DSparkForCausalLM:
        return "draft model type"
    if group is None:
        return "group"
    if group.size() != 8:
        return "group.size()"
    if group.rank() != rank:
        return "group.rank()"
    if not 0 <= rank < 8:
        return "rank"
    if spec.max_num_reqs != 1:
        return "spec.max_num_reqs"
    if spec.num_query_per_req != 7:
        return "spec.num_query_per_req"
    if spec.num_speculative_steps != 7:
        return "spec.num_speculative_steps"
    if not spec.sample_from_anchor:
        return "spec.sample_from_anchor"
    if spec.use_confidence_head:
        return "spec.use_confidence_head"
    if spec.dp_size != 1:
        return "spec.dp_size"
    if spec.dcp_size != 1:
        return "spec.dcp_size"
    if spec.pcp_manager is not None:
        return "spec.pcp_manager"
    if cfg.model_config.enable_sleep_mode:
        return "cfg.model_config.enable_sleep_mode"
    if cfg.lora_config is not None:
        return "cfg.lora_config"
    if getattr(cfg, "weight_transfer_config", None) is not None:
        return "weight transfer"
    if cfg.model_config.max_model_len > 1048576:
        return "cfg.model_config.max_model_len"
    if cfg.scheduler_config.max_num_batched_tokens > 16384:
        return "cfg.scheduler_config.max_num_batched_tokens"
    if cache.kv_cache_memory_bytes is not None:
        return "cache.kv_cache_memory_bytes"
    if cache.num_gpu_blocks_override is not None:
        return "cache.num_gpu_blocks_override"
    if envs.VLLM_BATCH_INVARIANT:
        return "envs.VLLM_BATCH_INVARIANT"
    if mono.stack is None:
        return "mono.stack"
    if not _native_stack(mono):
        return "draft KV format"
    if mono.markov_table is not None:
        return "mono.markov_table"
    if mono.key_exchange[0].numel() != cache_read.FAN_WORDS:
        return "exchange size"
    reason = markov_sample.why_not(spec, 1)
    if reason is not None:
        return reason
    if device.type != "cuda":
        return "device.type"
    if not torch.version.hip:
        return "ROCm"
    if torch.cuda.is_current_stream_capturing():
        return "active graph capture"
    if torch.cuda.current_stream().device != device:
        return "current stream device"
    if os.environ.get("COMPILE_ONLY") == "1":
        return "compile-only mode"
    props = torch.cuda.get_device_properties(device)
    if (
        props.gcnArchName.split(":")[0] != "gfx950"
        or props.multi_processor_count != 256
        or getattr(props, "max_threads_per_block", 1024) < 512
    ):
        return "GPU architecture or topology"
    return _memory_decline_reason(device, cache.gpu_memory_utilization)


def _memory_decline_reason(device, utilization: float) -> str | None:
    free, total = torch.accelerator.get_memory_info(device)
    allocated = torch.accelerator.memory_allocated(device)
    reserved = torch.accelerator.memory_reserved(device)
    # A cache of idle blocks may cover much of the device during loading.
    # Only retry when reclaiming it could satisfy both original checks.
    if free < TABLE_BYTES + (1 << 30) and fits(
        min(total, free + reserved - allocated),
        total,
        allocated,
        allocated,
        utilization,
    ):
        torch.accelerator.empty_cache()
        free, total = torch.accelerator.get_memory_info(device)
        allocated = torch.accelerator.memory_allocated(device)
        reserved = torch.accelerator.memory_reserved(device)
    if fits(free, total, allocated, reserved, utilization):
        return None
    return (
        f"memory budget in bytes, free={free}, total={total}, allocated={allocated}, "
        f"reserved={reserved}, utilization={utilization}"
    )


@dataclass(frozen=True, eq=False)
class Table:
    values: torch.Tensor
    exchange: tuple[torch.Tensor, ...]
    rank: int
    w1: torch.Tensor
    w2: torch.Tensor
    addresses: tuple[int, int, int]

    def checked(self, w1, w2, exchange, rank):
        # No rank-local protocol change after admission. Only checked during
        # graph construction. Dynamic weight replacement is unsupported.
        if (
            self.exchange is not exchange
            or self.rank != rank
            or w1 is not self.w1
            or w2 is not self.w2
            or self.addresses != (w1.data_ptr(), w2.data_ptr(), self.values.data_ptr())
            or self.values.shape != (VOCAB, LOCAL)
            or self.values.dtype != torch.bfloat16
            or not self.values.is_contiguous()
        ):
            raise RuntimeError("The captured Markov table requires immutable weights")
        return self.values


def build(w1, w2, rank, exchange):
    """Complete and audit all rows before any rank can access peer memory."""
    device = w1.device
    if (
        not cache_read.supports_weight(w1, device)
        or not cache_read.supports_weight(w2, device)
        or w1.data_ptr() == w2.data_ptr()
        or not 0 <= rank < 8
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_stream().device != device
    ):
        raise ValueError("Invalid Markov weights or build stream")
    inbox, peers, owner, epoch = exchange
    if (
        inbox.numel() != cache_read.FAN_WORDS
        or inbox.device != device
        or inbox.dtype != torch.uint64
        or not inbox.is_contiguous()
    ):
        raise ValueError("Expected an unused TP8 FAN inbox")
    values = torch.empty((VOCAB, LOCAL), device=device, dtype=torch.bfloat16)
    # Slabs stay below signed-32-bit byte offsets. The consumer and the
    # auditor both use absolute int64 row offsets into the full table.
    for j in range(0, VOCAB, SLAB):
        tile = values[j : j + SLAB]
        tile.view(torch.int16).fill_(-1)
        _populate[(160, SLAB // 32)](
            w1[j : j + SLAB], w2, tile, rank, ROWS=32, num_warps=8
        )

    # Use the original scoring kernel's first BF16 rounding as the oracle.
    # An additive negative zero preserves both signs of a zero bias. Reject
    # non-finite entries, poison and incomplete writes as well as bit errors.
    zero = torch.full((LOCAL,), -32768, device=device, dtype=torch.int16)
    zero = zero.view(torch.bfloat16)
    ids = torch.arange(VOCAB, device=device, dtype=torch.int64)
    miss = torch.empty((AUDIT_ROWS, 160), device=device, dtype=torch.int32)
    ok = torch.ones((), device=device, dtype=torch.bool)
    for rows in ids.split(AUDIT_ROWS):
        miss.fill_(-1)
        _audit_rows[(160, AUDIT_ROWS)](
            w1, w2, values, zero, rows, miss, rank, num_warps=8
        )
        ok &= ~miss.any()
    if not ok.item():
        raise ValueError("Non-finite or mismatched Markov transition bias")
    return Table(
        values,
        (inbox[:WORDS], peers, owner, epoch),
        rank,
        w1,
        w2,
        (w1.data_ptr(), w2.data_ptr(), values.data_ptr()),
    )


def install(spec, mono, group, agree, logger):
    """Called once on all eight ranks after voting for the FAN protocol."""
    try:
        reason = _decline_reason(spec, mono, group)
    except Exception as exc:
        reason = f"eligibility check failed ({exc})"
    if not agree(reason is None, group):
        logger.warning(
            "K31_MARKOV_TABLE disabled on TP8, rank %d reports %s",
            mono.runner.rank,
            reason or "a peer declined",
        )
        return
    candidate = None
    try:
        head = spec.model.model.markov_head
        candidate = build(
            head.markov_w1.weight,
            head.markov_w2.weight,
            mono.runner.rank,
            mono.key_exchange,
        )
    except Exception as exc:
        logger.warning("K31_MARKOV_TABLE local precompute declined (%s)", exc)
    if not agree(candidate is not None, group):
        logger.warning("K31_MARKOV_TABLE disabled on TP8 after precompute")
        return
    assert candidate is not None
    mono.markov_table = candidate
    mono.key_exchange = candidate.exchange
    logger.info("K31_MARKOV_TABLE ready, 163840 rows verified, 6400 MiB per rank")
