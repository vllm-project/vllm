# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Ergo DSpark drafter's TP collectives: K3's (`kimi_k3...drafter.comm`)
with the hidden size from the config, the head's logits dtype (FP32 for an FP32
`head_dtype`) on the logits mailbox, and `MarkovSelect`, one sharded Markov
step's token in one launch.

- `ArNorm`: K3's all-reduce + residual + RMSNorm for rows [M, H], one 8-CTA
  cluster per row (thread t < H / 64: one 16 B fragment).
- `MarkovSelect`: the per-rank first largest Markov maximum multicast to every
  rank's 4-word slot and the first largest over the ranks taken there.
"""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream

from vllm.logger import init_logger
from vllm.models.ergo.nvidia.ops.small_m_tcgen05 import SMALL_M_TCGEN05_JIT
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import fake
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (  # noqa: E501
    add_rn,
    alloc,
    asm,
    at,
    bf16x2,
    bits_float,
    float_bits,
    launch,
    load_volatile,
    load_words,
    mul_rn,
    multicast_words,
    published,
    store_relaxed,
    store_words,
    unpack_bf16,
    warp_sum,
    zeros,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (  # noqa: E501
    fma as fma_rn,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.comm import (
    AR_CTAS,
    PAIR_SENT,
    ROWS_CAP,
    LamportRows,
    _compile_options,
    clean,
    compile_gather,
    gather_ctas,
    store_peer_float,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.mailbox import (
    LamportMailbox,
    poll,
    rearm,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    ACTIVE_STAGE,
    LAMPORT_GENERATIONS,
    NEXT_STAGE,
    load_volatile_u32,
    store_global_u32,
)

logger = init_logger(__name__)

# 48 requests (the draft sampler's limit) of 8 draft tokens + 1. The gather's CTAs,
# one per row, must all fit on the GPU at once.
CONTEXT_ROWS_CAP = 48 * 9
# Above this, a GEMM and `fused_allreduce_rms_norm` are faster than `project_ar_norm`.
PROJECT_ROWS_CAP = 27


@asm(Float32, pure=True)
def rsqrt(value: Float32):
    return "rsqrt.approx.f32 $0,$1;", "=f,f", (value,)


class ArNorm:
    """Reduce BF16 rows and apply RMSNorm, one 8-CTA cluster per row.

    Embeddings multicast their own partials. For projections, the GEMM
    has already sent its partials and we add the residual after reduction.
    """

    def __init__(self, tp, hidden, from_gemm=False):
        assert hidden % (8 * AR_CTAS) == 0 and hidden // 8 // AR_CTAS <= 128, hidden
        self.tp, self.hidden = tp, hidden
        self.frags, self.from_gemm = hidden // 8 // AR_CTAS, from_gemm

    @cute.jit
    def __call__(self, *args):
        rows = args[0].shape[0]
        launch(self.kernel, args, (AR_CTAS, rows, 1), 128, cluster=(AR_CTAS, 1, 1))

    @cute.kernel
    def kernel(self, args):
        if cutlass.const_expr(self.from_gemm):
            res, gamma, out, res_out, box, stage_state, eps = args
        else:
            x, gamma, out, res_out, box, mc, rank, eps = args
        tp: cutlass.Constexpr = self.tp
        tid, _, _ = cute.arch.thread_idx()
        cta, row, _ = cute.arch.block_idx()
        warp, lane = tid // 32, tid % 32
        active = tid < self.frags
        col = (cta * self.frags + tid) * 8
        smem = cutlass.utils.SmemAllocator()
        sums = alloc(smem, Float32, 4)
        parts = alloc(smem, Float32, AR_CTAS)
        square = Float32(0)
        weight = (Uint32(0),) * 4
        if active:
            weight = load_words(at(gamma, col), count=4)
        # The next kernel (a draft GEMM) launches now: its pre-wait weight loads
        # overlap this all-reduce's NVLink round trip (its reads of our outputs wait
        # for our completion; every CTA here is resident once it triggers).
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.griddepcontrol_wait()
        values = cute.make_rmem_tensor(8, Float32)
        if active:
            if cutlass.const_expr(self.from_gemm):
                stage = load_volatile_u32(stage_state.iterator + ACTIVE_STAGE)
                old = load_words(at(res, row, col), count=4, mutable=True)
                slots = at(box, Int32(stage), 0, row, col)
                stride = Int64(box.shape[2] * self.hidden)
                raw = poll(slots, stride, tp)
                if row == 0 and cta == 0 and tid == 0:
                    store_global_u32(
                        stage_state.iterator + NEXT_STAGE,
                        (stage + Uint32(1)) % Uint32(LAMPORT_GENERATIONS),
                    )
                for slot in cutlass.range_constexpr(tp):
                    rearm(slots + Int64(slot) * stride)
            else:
                mine = load_words(at(x, row, col), count=4, mutable=True)
                offset = cute.crd2idx((rank, row, col), box.layout)
                multicast_words(mc + Int64(offset) * 2, tuple(clean(w) for w in mine))
                raw = zeros((tp, 4), Uint32)
                pending = Int32((1 << tp) - 1)
                while pending != 0:
                    for slot in cutlass.range_constexpr(tp):
                        if (pending & (1 << slot)) != 0:
                            words = load_volatile(at(box, slot, row, col), count=4)
                            for j in cutlass.range_constexpr(4):
                                raw[slot, j] = words[j]
                            if published(words):
                                pending &= ~(1 << slot)
                for slot in cutlass.range_constexpr(tp):
                    store_relaxed(at(box, slot, row, col), (Uint32(PAIR_SENT),) * 4)
            new = []
            for j in cutlass.range_constexpr(4):
                lo, hi = unpack_bf16(raw[0, j])
                for slot in cutlass.range_constexpr(1, tp):
                    a, b = unpack_bf16(raw[slot, j])
                    lo, hi = add_rn(lo, a), add_rn(hi, b)
                word = bf16x2(lo, hi)  # the all-reduced BF16 pair
                if cutlass.const_expr(self.from_gemm):
                    a, b = unpack_bf16(word)
                    c, d = unpack_bf16(old[j])
                    word = bf16x2(add_rn(a, c), add_rn(b, d))
                new.append(word)
                values[2 * j], values[2 * j + 1] = unpack_bf16(word)
            store_words(at(res_out, row, col), tuple(new))
            for i in cutlass.range_constexpr(8):
                square = fma_rn(values[i], values[i], square)
        square = warp_sum(square)
        if lane == 0:
            sums[warp] = square
        cute.arch.sync_threads()
        # All CTAs must have started before we write their shared memory.
        cute.arch.cluster_wait()
        if tid == 0:
            block = add_rn(add_rn(sums[0], sums[1]), add_rn(sums[2], sums[3]))
            for peer in cutlass.range_constexpr(AR_CTAS):
                store_peer_float(parts.iterator + cta, block, peer)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        total = Float32(0)
        for c in cutlass.range_constexpr(AR_CTAS):
            total = add_rn(total, parts[c])
        rstd = rsqrt(fma_rn(total, Float32(1 / self.hidden), eps))
        if active:
            normed = []
            for j in cutlass.range_constexpr(4):
                g0, g1 = unpack_bf16(weight[j])
                normed.append(
                    bf16x2(
                        mul_rn(mul_rn(values[2 * j], rstd), g0),
                        mul_rn(mul_rn(values[2 * j + 1], rstd), g1),
                    )
                )
            store_words(at(out, row, col), tuple(normed))


SELECT_THREADS = 128


class MarkovSelect:
    """One sharded Markov step's token, one CTA per request row (arguments:
    the step kernel's per-program maxima [rows, NB] FP32 and token ids [rows,
    NB] int64, the exchange mailbox [cap, 4 TP] and its multicast address,
    rank, prev [rows] int64, draft tokens [rows, k] int64, step, stream):
    `_markov_local_select_kernel`, the 4-word exchange (`Gather`, copy and
    re-arm) and `_markov_global_select_kernel` in one launch. The row's first
    largest maximum over the programs (key, token) is multicast into slot
    [rank], the TP slots are polled, and the first largest key over the ranks
    (rank order is token order) is the step's token."""

    def __init__(self, tp, nb):
        self.tp, self.nb = tp, nb

    @cute.jit
    def __call__(self, *args):
        rows = args[5].shape[0]
        launch(self.kernel, args, rows, SELECT_THREADS)

    @cute.kernel
    def kernel(self, args):
        maxima, tokens_of, box, mc, rank, prev, draft, step = args
        tp: cutlass.Constexpr = self.tp
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp, lane = tid // 32, tid % 32
        smem = cutlass.utils.SmemAllocator()
        warp_value = alloc(smem, Float32, SELECT_THREADS // 32)
        warp_index = alloc(smem, Int32, SELECT_THREADS // 32)
        slots = alloc(smem, Uint32, (tp, 2))
        cute.arch.griddepcontrol_wait()
        # The first largest maximum (value, then the lowest program).
        value = Float32(0.0)
        index = Int32(0)
        for i in cutlass.range_constexpr(cute.ceil_div(self.nb, SELECT_THREADS)):
            # Past the end: program NB - 1 again, which never wins over itself.
            j = cutlass.min(tid + i * SELECT_THREADS, self.nb - 1)
            (x,) = load_words(
                at(maxima, row, j), count=1, mutable=True, result_type=Float32
            )
            if cutlass.const_expr(i == 0):
                value, index = x, Int32(j)
            else:
                take = x > value
                value = cutlass.select_(take, x, value)
                index = cutlass.select_(take, Int32(j), index)
        for offset in (16, 8, 4, 2, 1):
            other = cute.arch.shuffle_sync_bfly(value, offset=offset)
            other_index = cute.arch.shuffle_sync_bfly(index, offset=offset)
            take = (other > value) | ((other == value) & (other_index < index))
            value = cutlass.select_(take, other, value)
            index = cutlass.select_(take, other_index, index)
        if lane == 0:
            warp_value[warp] = value
            warp_index[warp] = index
        cute.arch.sync_threads()
        if tid == 0:
            value, index = warp_value[0], warp_index[0]
            for w in cutlass.range_constexpr(1, SELECT_THREADS // 32):
                other, other_index = warp_value[w], warp_index[w]
                take = (other > value) | ((other == value) & (other_index < index))
                value = cutlass.select_(take, other, value)
                index = cutlass.select_(take, other_index, index)
            token = load_words(at(tokens_of, row, index), count=2, mutable=True)[0]
            words = (clean(Uint32(float_bits(value))), token, Uint32(0), Uint32(0))
            offset = cute.crd2idx((row, rank * 4), box.layout)
            multicast_words(mc + Int64(offset) * 4, words)
        if tid < tp:
            source = at(box, row, tid * 4)
            words = load_volatile(source, count=4)
            while not published(words):
                words = load_volatile(source, count=4)
            store_relaxed(source, (Uint32(PAIR_SENT),) * 4)
            slots[tid, 0] = words[0]
            slots[tid, 1] = words[1]
        cute.arch.sync_threads()
        if tid == 0:
            key = bits_float(slots[0, 0])
            token = slots[0, 1]
            for r in cutlass.range_constexpr(1, tp):
                other = bits_float(slots[r, 0])
                take = other > key
                key = cutlass.select_(take, other, key)
                token = cutlass.select_(take, slots[r, 1], token)
            prev[row] = Int64(token)
            draft[row, step] = Int64(token)
        cute.arch.griddepcontrol_launch_dependents()


@cache
def compile_markov_select(tp, nb, cap, k, device):
    rows = cute.sym_int32()
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    args = (
        fake((cap, nb), None, torch.float32),
        fake((cap, nb), None, torch.int64),
        fake((ROWS_CAP, 4 * tp), None, torch.int32),
        Int64(0),
        Int32(0),
        fake((rows,), None, torch.int64, align=8),
        fake((rows, k), (cute.sym_int64(), 1), torch.int64, align=8),
        Int32(0),
        stream,
    )
    with torch.accelerator.device_index(device.index):
        return cute.compile(
            MarkovSelect(tp, nb), *args, options=_compile_options(device)
        )


@cache
def compile_ar_norm(tp, hidden, device):
    rows = cute.sym_int32()
    row = fake((rows, hidden))
    args: tuple = (row, fake((hidden,)), row, row, fake((tp, ROWS_CAP, hidden)))
    args += (Int64(0), Int32(0), Float32(1e-5))
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.accelerator.device_index(device.index):
        return cute.compile(
            ArNorm(tp, hidden),
            *args,
            stream,
            options=_compile_options(device),
        )


@cache
def compile_gemm_ar_norm(tp, hidden, device):
    rows = cute.sym_int32()
    row = fake((rows, hidden))
    args: tuple = (row, fake((hidden,)), row, row)
    args += (fake((LAMPORT_GENERATIONS, tp, PROJECT_ROWS_CAP, hidden)),)
    args += (fake((2,), None, torch.int32, align=4), Float32(1e-5))
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.accelerator.device_index(device.index):
        return cute.compile(
            ArNorm(tp, hidden, from_gemm=True),
            *args,
            stream,
            options=_compile_options(device),
        )


class DrafterComm:
    """The drafter's TP all-reduces and gathers over `group` (the TP device group):
    two parities of the [TP, ROWS_CAP, H] all-reduce mailbox, the context-
    projection's two gather rows [CONTEXT_ROWS_CAP, H], the lm_head logits row
    [ROWS_CAP, vocab_padded] (`logits_dtype`: the head's output dtype) and the
    mailbox `project_ar_norm`'s GEMM writes to. Built at model load, before the
    KV-cache memory profile and every capture. The gathers return None for a shape
    they do not serve (the caller runs the stock collective)."""

    def __init__(
        self,
        group,
        device,
        tp,
        rank,
        hidden,
        vocab_shard=None,
        logits_dtype=torch.bfloat16,
    ):
        self.group, self.device, self.tp, self.rank = group, device, tp, rank
        self.hidden, self.logits_dtype = hidden, logits_dtype
        bf16_words = hidden // 2
        self.ar = LamportRows(group, device, (tp, ROWS_CAP, bf16_words), PAIR_SENT)
        # Separate mailboxes: at the end of a prompt, an eager gather runs right
        # before the graph's, which could overwrite rows a slow rank hasn't read.
        self.eager_context, self.graph_context = (
            LamportRows(group, device, (CONTEXT_ROWS_CAP, bf16_words), PAIR_SENT)
            for _ in range(2)
        )
        self.logits = None
        if vocab_shard and vocab_shard % 8 == 0:
            words = vocab_shard * tp * logits_dtype.itemsize // 4
            self.logits = LamportRows(group, device, (ROWS_CAP, words), PAIR_SENT)
        self.vocab_shard = vocab_shard
        self.projected = LamportMailbox(
            group,
            tp=tp,
            rank=rank,
            capacity=PROJECT_ROWS_CAP,
            width=hidden,
            device=device,
        )
        self.mailbox_key = (tp, rank, PROJECT_ROWS_CAP)
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=group)

    def warmup(self, rows, projection_shapes):
        # These kernels take a dynamic row count. The largest capture can
        # bypass all three, so prepare them independently of the capture grid.
        self.embed_norm = compile_ar_norm(self.tp, self.hidden, self.device)
        self.context_kernel = self._prepare_gather(
            self.hidden // self.tp, torch.bfloat16, CONTEXT_ROWS_CAP
        )
        if self.logits is not None:
            self.logits_kernel = self._prepare_gather(
                self.vocab_shard, self.logits_dtype, ROWS_CAP
            )

        if projection_shapes:
            self.project_norm = compile_gemm_ar_norm(self.tp, self.hidden, self.device)
            small_rows = [m for m in rows if m <= PROJECT_ROWS_CAP]
            for shape in sorted(projection_shapes):
                SMALL_M_TCGEN05_JIT.warmup(
                    small_rows, *shape, self.sms, self.mailbox_key
                )

    def _prepare_gather(self, width, dtype, cap):
        words = width * dtype.itemsize // 4
        return compile_gather(self.tp, words, cap, PAIR_SENT, True, True, self.device)

    def embedding_ar_norm(self, x, norm):
        """Return RMSNorm of the reduced embeddings and the residual."""
        box, mc = self.ar.view()
        x = x.contiguous()
        out, res_out = torch.empty_like(x), torch.empty_like(x)
        self.embed_norm(
            x,
            norm.weight,
            out,
            res_out,
            box.view(torch.bfloat16),
            mc,
            self.rank,
            float(norm.variance_epsilon),
        )
        return out, res_out

    # -- row-parallel projection + all-reduce + residual + RMSNorm ----------------

    def project_ar_norm(self, x, weight, residual, norm):
        """`fused_allreduce_rms_norm(x @ weight^T, residual, norm)`, the GEMM
        sending its output straight to every rank."""
        mailbox = self.projected
        SMALL_M_TCGEN05_JIT(
            x,
            weight,
            None,
            (mailbox.stage_state, Int64(mailbox.multicast)),
            self.mailbox_key,
            self.sms,
        )
        out, res_out = torch.empty_like(residual), torch.empty_like(residual)
        self.project_norm(
            residual,
            norm.weight,
            out,
            res_out,
            mailbox.tensor,
            mailbox.stage_state,
            float(norm.variance_epsilon),
        )
        return out, res_out

    # -- gathers ------------------------------------------------------------------

    def _gather(self, kernel, lamport, shard, cap, out_shape):
        rows, width = shard.shape
        words = width * shard.element_size() // 4
        if not 1 <= rows <= cap or not shard.is_contiguous():
            return None
        box, mc = lamport.view()
        out = shard.new_empty(out_shape)
        frags = words * self.tp // 4
        kernel(
            shard.view(torch.int32),
            out.view(torch.int32),
            box,
            mc,
            self.rank,
            gather_ctas(rows, frags),
        )
        return out

    def gather_context(self, shard):
        """The column-parallel context projection's [M, H / TP] -> [M, H]."""
        if shard.dtype != torch.bfloat16 or shard.shape[1] * self.tp != self.hidden:
            return None
        in_graph = torch.cuda.is_current_stream_capturing()
        return self._gather(
            self.context_kernel,
            self.graph_context if in_graph else self.eager_context,
            shard,
            CONTEXT_ROWS_CAP,
            (shard.shape[0], self.hidden),
        )

    def gather_logits(self, shard):
        """The vocab-parallel lm_head's [M, V / TP] -> [M, V]."""
        if (
            self.logits is None
            or shard.dtype != self.logits_dtype
            or shard.shape[1] != self.vocab_shard
        ):
            return None
        rows = shard.shape[0]
        return self._gather(
            self.logits_kernel,
            self.logits,
            shard,
            ROWS_CAP,
            (rows, shard.shape[1] * self.tp),
        )


def build(model, tp_group) -> DrafterComm | None:
    """The drafter's collectives over the TP group (capability fallback: None when
    the platform has no multicast symmetric memory, or at TP 1)."""
    if tp_group.world_size <= 1:
        return None
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        DEFAULT_VOCAB_PADDING_SIZE,
        pad_vocab_size,
    )

    device = next(model.parameters()).device
    # The lm_head (the target's, aliased after this load) is vocab-parallel over the
    # padded draft vocabulary; a different shard at run time takes NCCL's gather.
    config = model.config
    vocab = getattr(config, "draft_vocab_size", None) or config.vocab_size
    padded = pad_vocab_size(vocab, DEFAULT_VOCAB_PADDING_SIZE)
    vocab_shard = padded // tp_group.world_size
    # An FP32 head (`head_dtype`) accumulates the BF16 GEMM into FP32 logits.
    head_dtype = model.logits_processor.head_dtype
    logits_dtype = torch.float32 if head_dtype == torch.float32 else torch.bfloat16
    try:
        return DrafterComm(
            tp_group.device_group,
            device,
            tp_group.world_size,
            tp_group.rank_in_group,
            config.hidden_size,
            vocab_shard,
            logits_dtype,
        )
    except Exception as exc:  # capability fallback: the stock collectives
        logger.warning_once("DSpark drafter collectives stay stock: %s", exc)
        return None
