# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SP decode's KDA core (C512: TP4, 24 heads per rank, FP32 state, q = 4).

`SpKdaCore` runs one KDA layer's verify on the TP group's R = 4 n rows (n requests
of q tokens, n = 1..128 per DP group, 0.25..32 per GPU) from the packed in-projection
rows `[q | k | v | g | f_a | beta | pad]` to the gated, RMS-normed output that the
stock o_proj consumes (stock: the RecoverSSM verify, `KimiK3DeltaAttention.
_recoverssm_verify`, then `o_norm`).

RecoverSSM (`--use-replayssm`, `recoverssm.prepare_recoverssm`'s mode): the verify
leaves each request's FP32 checkpoint as it is, rolls the conv window and writes the
records the commit after sampling folds the accepted tokens in with: the correction
[slot, H, q, V] (FP32) and the key and raw gate [slot, H, q, 2K] (BF16).

==========  ======================================================================
mode        cores (ported from the upstream specialized decode)
==========  ======================================================================
"triton"    record cores, records at the step row (the stock layout), the stock
            Triton commit after sampling (unchanged)
"deferred"  record cores at the request's record slot (`record_rows`); KdaWide
            folds the pending commit into its own pass with the stock Triton
            commit's math bit for bit (`wide` docstring), a replaying core
            (`REPLAY`) in its own form; before the other cores the step's first
            KDA core folds every layer's pending commit
            (`KDARecoverSSMDeferred.flush`)
"none"      no records: the plain verify with q state slots (`prepared.
            PreparedKda`, the TP8 / TP16 kernels at 24 heads)
==========  ======================================================================

Precision: every record core has the stock Triton verify's math (`recover.KdaSplit`
docstring): BF16 conv / SiLU outputs, raw gates and recurrence outputs, FP32 state and
recurrence, the Triton formulas and instructions; only FP32 reduction order differs.
The replaying cores (`fused`: chunked WY form) also round the recurrence in FP32 in
another form, so `REPLAY` is empty until that is signed off.

Record cores by requests n at 24 heads (`items = 24 n`), measured on VR200 (SM107):
q4, FP32 state, "triton" records, one CUDA graph of 69 layers over 8 disjoint slot
sets (state working set above L2), every core at n = 1..16, 24, 32, 36, 40, 48, 52,
56, 60, 64, 68..72, 76, 80, 88, 96 (us per layer, the winner first):
n1 / n2 KdaSplit 3.8 / 4.7 (KdaWide 5.6); n3..n7 KdaWide 5.7..6.2 (KdaSplit
6.0..11.3); n8..n15 KdaWide 6.2..9.1 (KdaWS 10.2..11.2); n16..n70 KdaWide (n32 18.1
against KdaStream 19.8, n52 27.4 against KdaWS 29.6, n70 36.2 against 36.5); from n71
(1704 items, past eight per SM) KdaWS (n71 39.1 against 39.3, n80 42.3 against 43.2,
n96 45.7 against 49.5). KdaStream wins nowhere. The cores differ from each other only
in FP32 reduction order (not bit for bit; each one's error against the stock verify is
the same, the chain test's bound). REPLAY (KdaFused / KdaFusedWS) in "deferred" mode
once its precision is accepted.

"deferred" (the serving mode: every request has 1..q pending tokens to fold), the same
graph with the pending commits, us per layer (KdaWS without its flush, which adds a
full state pass): n8 KdaWide 8.6 (KdaFlow 10.5); n16 KdaWide 13.3 (KdaFlow 14.0);
from n24 KdaFlow, which folds in its own single state pass: n24 20.2 (KdaWide 24.5),
n32 21.8 (26.1), n48 29.8 (39.2), n64 38.9 (51.7), n71 44.2 (56.7; KdaWS 41.3 + flush),
n96 53.6 (74.3; KdaWS 48.7 + flush), n128 71.0 (95.2; KdaWS 62.6 + flush).
"""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from ...shapes import Choice, Path, Shape, Unsupported
from ..common.host import fake, layout, stream, to_cute
from ..common.policy import batch_table
from . import flow, fused_ws, specialized
from .fused import KdaFused
from .fused_ws import KdaFusedWS
from .recover import KdaSplit
from .specialized import KdaWS
from .stream import KdaStream
from .wide import KdaWide
from .window import check_conv_cache

K = 128
# Record core per request count n, by heads per rank (items = heads x n, see above),
# then by verify length q (exact q first, then "*"). KdaFlow serves q2..q8 (DSpark
# k1..k7; ``flow.FLOW_TOKENS``): q <= 4 the C512 build (q3 with padded scan vectors:
# before, its last two output vectors were dropped), q5..q8 with block-sum rounds, a
# two-half scan and a two-slot page ring (flow.py). Every record core runs the same
# deferred fold (FOLDS: the stock Triton commit's math) and verify math (FP32 state
# and recurrence, BF16 roundings); they differ only in the FP32 reduction order of
# the recurrence's dot products. KdaFlow's largest item build (flow.ITEM_BUILDS 24)
# serves up to 212 requests at 24 heads on VR200's 212 SMs; above (213+
# requests per DP group: rows up to 1020) KdaWide. A build whose shared memory does
# not fit raises at make_core (no fallback). q5..q8 run KdaFlow from n18, where KdaWide
# (2 x 212 CTAs) needs a second CTA wave (24 x 18 items > 424). Chosen by the DC
# in-step ABBA (VR NVL72, KdaWide vs KdaFlow from n12):
# k7 B - A +0.33 / +0.43 ms at n16 / n17, -0.54 / -0.88 / -0.72 / -1.66 at n18 / 20 /
# 32 / 48; k5 +0.11 at n16, -0.69 / -0.76 / -1.29 at n20 / 32 / 48. In the isolated
# per-layer bench KdaFlow wins from n12; in the step it costs ~10-15 us per layer more
# than there (under attribution), which only the second-wave KdaWide outweighs.
# q4 (k3) from n18 as well: the KdaWide second wave (24 x 18 items > 424) does not
# depend on q.
# q8 (k7) from n3 since KdaFlow's phase split (flow.SPLIT_TOKENS, prep in its own
# kernel): same-node in-step ABBA x2 (VR NVL72,
# 24-layer k7 slice, KdaWide vs split KdaFlow at n3..n17) B - A -195 / -207 / -207 /
# -192 / -179 / -186 us at n4 / 6 / 8 / 11 / 14 / 17 (-4.7..-5.4 %, ~-0.75 ms per
# 93-layer step): KdaWide's token-serial recurrence (~21 us at idle DRAM per layer)
# and its late successor handoff cost more than the split pair. q5..q7 keep the
# measured crossover (no split there).
_WIDE_Q = "1-2:split,3-17:wide,18-212:flow,213-:wide"
_SPLIT_Q = "1-2:split,3-212:flow,213-:wide"
RECORD_KINDS = {
    24: {
        "*": "1-2:split,3-20:wide,21-212:flow,213-:wide",
        4: _WIDE_Q,
        5: _WIDE_Q,
        6: _WIDE_Q,
        7: _WIDE_Q,
        8: _SPLIT_Q,
    }
}
# Record KdaSplit geometry ("early.lanes.occupancy.cluster", as prepared.SPEC_SCHEDULE)
# by n; empty: the batch defaults (eight-CTA clusters at n1, then four; 16 lanes).
SP_SPEC_SCHEDULE = {24: ""}
# "deferred": requests whose core replays the pending commit in its own pass
# ("fused_ws" where its shared memory fits, else "fused"); empty: every step folds the
# pending commit first (flush) and runs the record core (stock precision).
REPLAY = {24: ""}
# Cores that write the online-MXFP8 o_proj's input themselves (``mx_out``), so no
# standalone quantization kernel runs before the o_proj GEMM: KdaFlow
# (``quantize_outputs``) and KdaWide (its epilogue, ``KdaWide.quantize_outputs``;
# config A, B3-17 per DP rank, ran act_quant + the GEMM after KdaWide).
MX_KINDS = ("flow", "wide")
# KdaFused CTAs per (request, head) by items (upstream FUSED_SPLIT).
FUSED_SPLIT = ((48, 8), (96, 4), (192, 2), (1 << 30, 1))
KINDS = ("split", "ws", "wide", "stream", "fused", "fused_ws", "flow")
# "deferred": cores that fold the pending commit themselves (no flush): the replaying
# cores, and KdaWide, whose prologue runs the stock Triton commit's math bit for bit.
FOLDS = ("fused", "fused_ws", "wide", "flow")
MODES = ("deferred", "triton", "none")


_SPLIT_SCRATCH: dict = {}


def record_kind(heads, requests, q):
    """The record core at `requests` of q tokens (RECORD_KINDS), or None."""
    entry = RECORD_KINDS.get(heads, "")
    if isinstance(entry, dict):  # by q: the exact q, then "*"
        entry = entry.get(q, entry.get("*", ""))
    return batch_table(entry).get(requests)


def replays(heads, requests):
    return bool(batch_table(REPLAY.get(heads, "")).get(requests, 0))


def stream_layout(specs, tokens):
    """(conv dim-first, window) when KdaWS / KdaStream / KdaFusedWS can cp.async this
    step's operands (16-byte aligned rows and slots), else None (upstream
    `prepared.stream_layout`)."""
    (_, x_stride, _), conv = specs[0], specs[3]
    shape, stride, dtype = conv
    size = torch.empty((), dtype=dtype).element_size()
    window = shape[-1]
    if stride[-1] == 1 and stride[-2] == window:
        dim_first = True
    elif stride[-2] == 1:
        dim_first = False
    else:
        return None
    aligned = (stride[0] * size) % 16 == 0 and (x_stride[0] * 2) % 16 == 0
    if not dim_first:
        aligned = aligned and (stride[-1] * size) % 16 == 0
    return (dim_first, window) if aligned and window >= tokens + 2 else None


def smem_limit(device):
    """Dynamic shared memory one CTA may opt into on `device`."""
    return torch.cuda.get_device_properties(device).shared_memory_per_block_optin


def persistent_ctas(items, sms, floor=2):
    """Persistent CTAs (one per SM) with an equal item count, at least `floor`."""
    per = max(floor, -(-items // sms))
    return -(-items // per)


def fits_fused_ws(specs, tokens, device):
    """Whether KdaFusedWS can stage this step (cp.async layout, shared memory)."""
    streamed = stream_layout(specs, tokens)
    if streamed is None:
        return False
    conv_size = torch.empty((), dtype=specs[3][2]).element_size()
    size = fused_ws.shared_bytes(tokens, specs[15][0][2], *streamed, conv_size)
    return size <= min(fused_ws.SMEM_LIMIT, smem_limit(device))


def _log_build(shape, build, per_cta):
    from vllm.logger import init_logger

    init_logger(__name__).info_once(
        "Kimi K3 SP KDA: KdaFlow %d-item build at %s (%d items per CTA; the %d-item "
        "build serves the smaller captured shapes)", build, shape, per_cta,
        flow.MAX_ITEMS, scope="local",
    )  # fmt: skip


def _log_warm2(shape):
    from vllm.logger import init_logger

    init_logger(__name__).info_once(
        "Kimi K3 SP KDA: KdaFlow WARM2 dry fetch on at %s (flow.WARM2_MAX=%d)",
        shape, flow.WARM2_MAX, scope="local",
    )  # fmt: skip


def make_core(kind, specs, heads, tokens, record, has_bias, device, mx=False):
    """The kernel object of `kind` for a step's operand layouts `specs` (no GPU
    work); raises `Unsupported` where the kind cannot run them."""
    requests = specs[0][0][0] // tokens
    items, mode = heads * requests, 0  # gate mode 0: one chain of eight F_B MMAs
    props = torch.cuda.get_device_properties(device)
    sms, limit = props.multi_processor_count, smem_limit(device)
    shape = Shape(requests * tokens, tokens)
    if mx and kind not in MX_KINDS:
        raise Unsupported("kda", shape, f"{kind}: no MXFP8 output ({MX_KINDS})")
    if kind == "split":
        table = batch_table(SP_SPEC_SCHEDULE.get(heads, ""))
        schedule = table.get(requests, (0, 0, 0))
        return KdaSplit(heads, requests, mode, has_bias, schedule, tokens, record)
    if kind == "wide":
        return KdaWide(heads, tokens, record, mode, has_bias, 2 * sms, mx=mx)
    if kind == "fused":
        split = next(s for bound, s in FUSED_SPLIT if items < bound)
        return KdaFused(heads, tokens, mode, has_bias, split)
    streamed = stream_layout(specs, tokens)
    if streamed is None:
        cause = "conv cache / projection rows not 16-byte cp.async aligned"
        raise Unsupported("kda", shape, f"{kind}: {cause}")
    conv_size = torch.empty((), dtype=specs[3][2]).element_size()
    if kind == "fused_ws":
        if not fits_fused_ws(specs, tokens, device):
            raise Unsupported("kda", shape, "KdaFusedWS's shared memory does not fit")
        ctas = persistent_ctas(items, sms)
        return KdaFusedWS(heads, tokens, mode, has_bias, *streamed, ctas)
    if kind == "flow":
        if not record or tokens not in flow.FLOW_TOKENS:
            cause = f"KdaFlow runs RecoverSSM record steps of {flow.FLOW_TOKENS} tokens only"  # noqa: E501
            raise Unsupported("kda", shape, cause)
        budget = flow.smem_budget(device)
        # The smallest item-capacity build that serves this shape (flow.ITEM_BUILDS:
        # 16 up to 141 requests at 24 heads on 212 SMs, unchanged; 20 up to 176; 24
        # up to 212).
        ctas, per_cta, build = flow.item_build(items, requests, sms)
        if build is None:
            raise Unsupported(
                "kda", shape,
                f"KdaFlow: {per_cta} items per CTA exceed the largest build "
                f"({flow.ITEM_BUILDS[-1]}) or span three heads",
            )  # fmt: skip
        stages = flow.max_stages(tokens, *streamed, conv_size, budget, items=build)
        if not stages:
            cause = f"KdaFlow ({build}-item build) needs a dim-first window and its shared memory"  # noqa: E501
            raise Unsupported("kda", shape, cause)
        if build != flow.MAX_ITEMS:
            _log_build(shape, build, per_cta)
        bufs = flow.conv_buffers(tokens, streamed[1], conv_size, budget, items=build)
        core = flow.KdaFlow(
            heads, tokens, mode, has_bias, *streamed, ctas, stages, mx=mx, items=build,
            conv_bufs=bufs, split=flow.split_for(tokens, items, sms), requests=requests,
            sms=sms, conv_size=conv_size,
        )
        if core.warm2:
            _log_warm2(shape)
        return core
    if kind == "ws":
        size = specialized.shared_bytes(tokens, *streamed, conv_size)
        if size > min(specialized.SMEM_LIMIT, limit):
            raise Unsupported("kda", shape, f"KdaWS needs {size} B shared memory")
        ctas = persistent_ctas(items, sms)
        return KdaWS(heads, tokens, record, mode, has_bias, *streamed, ctas)
    if kind == "stream":  # two CTAs per SM, an equal item count each
        ctas = persistent_ctas(items, 2 * sms, 1)
        return KdaStream(heads, tokens, record, mode, has_bias, *streamed, ctas)
    raise Unsupported("kda", shape, f"unknown KDA core {kind!r}")


@cache
def executable(specs, kind, heads, tokens, record, has_bias, device, mx=False):
    args = tuple(fake(shape, stride, dtype) for shape, stride, dtype in specs)
    kernel = make_core(kind, specs, heads, tokens, record, has_bias, device, mx)
    scalars = (cutlass.Float32(v) for v in (-5, 128**-0.5, 1e-6))
    with torch.accelerator.device_index(device):
        return cute.compile(
            kernel, *args[:13], *scalars, *args[13:], make_fake_stream()
        )


def decode_conv_weight(weight):
    """The [3, width, D] (Q, K, V) decode layout of the [3 * D, 1, width] conv
    weight (its dtype: the stock FP32 conv weight stays FP32)."""
    width = weight.shape[-1]
    return weight.detach().view(3, -1, width).transpose(1, 2).contiguous()


class SpKdaCore:
    """One KDA layer's verify core at every captured R (`rows`) of the SP decode.

    `records`: `recoverssm.prepare_recoverssm`'s mode (module docstring). Every R
    is served by a specialized core; a shape or layout the cores cannot run raises
    `shapes.Unsupported` at build (`__init__` / `prepare_caches`), never a stock
    fallback."""

    def __init__(self, attention, rows, *, records, ctx, mx_out=False):
        if records not in MODES:
            raise Unsupported("kda", None, f"RecoverSSM records mode {records!r}")
        if not ctx.sequence_parallel:
            raise Unsupported("kda", None, "SpKdaCore serves the SP decode only")
        self.mode, self.q = records, ctx.q
        self.heads = heads = attention.A_log.numel()
        self.dim, self.has_bias = heads * K, attention.conv1d.bias is not None
        if attention.head_dim != K or attention.conv_size != 4:
            raise Unsupported("kda", None, "head dim 128 and a width-4 conv only")
        if ctx.heads_per_rank and ctx.heads_per_rank != heads:
            cause = f"{heads} KDA heads per rank, the context says {ctx.heads_per_rank}"
            raise Unsupported("kda", None, cause)
        if attention.spec_query_len != self.q or not 2 <= self.q <= 8:
            cause = f"verify length q{self.q} (layer: q{attention.spec_query_len})"
            raise Unsupported("kda", None, cause)
        if ctx.bf16_state or attention.get_state_dtype()[1] != torch.float32:
            raise Unsupported("kda", None, "the SP KDA core runs an FP32 SSM state")
        if attention.gate_lower_bound is None:
            raise Unsupported("kda", None, "a bounded KDA gate (gate_lower_bound)")
        # packed in-projection columns (12448 at C512): N of the BF16 [N, K] weight
        # or of the online-MXFP8 one (``gemm.mxfp8``: its own [N, K] FP8 rows)
        from ..gemm.mxfp8 import projection_rows

        self.pitch = projection_rows(attention.in_proj_qkvgfab)
        if self.pitch < 4 * self.dim + K + heads or self.pitch % 8:
            cause = f"in-projection pitch {self.pitch} (16-byte rows, >= 4 D + 128 + H)"
            raise Unsupported("kda", None, cause)
        self.rows = tuple(sorted(rows))
        for r in self.rows:
            if r <= 0 or r % self.q:
                shape = Shape(r, self.q)
                raise Unsupported("kda", shape, "rows are not whole requests")
        self.layer = attention
        self.device = dt = attention.dt_bias.device
        conv_w = decode_conv_weight(attention.conv1d.weight)
        bias, fb = attention.conv1d.bias, attention.f_b_proj.weight
        bias = attention.dt_bias if bias is None else bias  # (unread placeholder)
        norm = attention.o_norm.weight.detach().float()  # exact; BF16 slows the cores
        self.weights = (conv_w, bias, fb, attention.A_log, attention.dt_bias, norm)
        scalars = (attention.gate_lower_bound, 128**-0.5, attention.o_norm.eps)
        self.scalars = tuple(map(cutlass.Float32, scalars))
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        self.conv_dim_first = is_conv_state_dim_first()
        self.kinds, self.kernels, self.specs = {}, {}, {}
        # Rows whose core also writes the online-MXFP8 o_proj's input (``mx_out``:
        # E4M3 bytes + F8_128x4 scales, ``ops.mxfp8_act.quantize`` of its BF16
        # output, KdaFlow.quantize_outputs) instead of a standalone quantization
        # kernel: KdaFlow's rows. Their BF16 output goes to ``self.staged``.
        self.mx_rows: frozenset = frozenset()
        self.staged = None
        self.plain = None
        if records == "none":
            if getattr(attention, "recoverssm_records", None) is not None:
                raise Unsupported("kda", None, "mode 'none' on a RecoverSSM layer")
            from .prepared import PreparedKda, verify_kernel

            capability = torch.cuda.get_device_capability(dt)
            keys = {(r // self.q, self.q): (self.pitch, 0) for r in self.rows}
            self.plain = PreparedKda(attention, keys, self.conv_dim_first)
            for r in self.rows:
                n = r // self.q
                self.kinds[r] = verify_kernel(n, self.q, capability, False, 0, heads)
            return
        found = getattr(attention, "recoverssm_records", None)
        if found is None:
            cause = f"mode {records!r} on a layer without records"
            raise Unsupported("kda", None, cause)
        installed = getattr(attention, "deferred_recoverssm", False)
        if records == "deferred" and not installed:
            raise Unsupported("kda", None, "deferred mode before install_layers")
        self.records = (found.correction, found.key_gate)
        slots = self.records[0].shape[0]  # request rows ("triton") / record slots
        if self.records[0].shape[1:] != (heads, self.q, K):
            raise Unsupported("kda", None, f"records {tuple(self.records[0].shape)}")
        for r in self.rows:
            n, shape = r // self.q, Shape(r, self.q)
            if records == "triton" and n > slots:
                raise Unsupported("kda", shape, f"{n} requests > {slots} record rows")
            replay = records == "deferred" and replays(heads, n)
            kind = "fused_ws" if replay else record_kind(heads, n, self.q)
            if kind is None:
                raise Unsupported("kda", shape, f"no record core at {heads} heads")
            self.kinds[r] = kind
        if mx_out:
            self.mx_rows = frozenset(r for r in self.rows if self.kinds[r] in MX_KINDS)
        if self.mx_rows:
            self.staged = torch.empty(
                (max(self.mx_rows), self.dim), dtype=torch.bfloat16, device=dt
            )

    def writes_mxfp8(self, rows) -> bool:
        """Whether `run` at `rows` takes an MXFP8 `out` (`mx_out`)."""
        return rows in self.mx_rows

    @torch.no_grad()
    def process_weights_after_loading(self):
        """Refill the derived conv weight and FP32 norm after a weight reload."""
        if self.plain is not None:
            conv_w, *_, norm = self.plain.weights
        else:
            conv_w, *_, norm = self.weights
        conv_w.copy_(decode_conv_weight(self.layer.conv1d.weight))
        norm.copy_(self.layer.o_norm.weight)

    def _operands(self, caches, projected, slots, out, accepted, deferred=(),
                  mx=(), scratch=()):  # fmt: skip
        """Kernel tensors in launch order (upstream `PreparedKda._operands`): 13
        before the scalars, then F_B, the accepted counts, the records, (deferred)
        the record rows and pending counts and (`mx`) the MXFP8 output's bytes
        and scales."""
        conv, state = caches[:2]
        conv = conv if self.conv_dim_first else conv.transpose(-1, -2)
        w, bias, fb, a_log, dt, norm = self.weights
        d, h = self.dim, self.heads
        p = lambda start, width: projected[:, start : start + width]
        ops = (p(0, 3 * d), w, bias, conv, p(4 * d, K), p(4 * d + K, h), a_log, dt)
        tail = (fb, accepted, *self.records, *deferred)
        tail += tuple(mx) + tuple(scratch)
        return ops + (slots, state, out, p(3 * d, d), norm) + tail

    def _scratch(self, rows, kind, device):
        """The phase-split KdaFlow's operand scratch (`flow.split_for`), one per
        device and q: layers run one after another, so they share it."""
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        if kind != "flow" or not flow.split_for(self.q, self.heads * (rows // self.q), sms):  # noqa: E501
            return ()
        shape = (flow.split_items_max(sms), flow.split_words(self.q))  # split_for's bound  # noqa: E501
        if str(device) == "meta":
            return (torch.empty(shape, dtype=torch.float32, device="meta"),)
        key = (str(device), self.q, shape[0])  # the bound is a module global (benches)
        if key not in _SPLIT_SCRATCH:
            _SPLIT_SCRATCH[key] = torch.empty(shape, dtype=torch.float32, device=device)
        return (_SPLIT_SCRATCH[key],)

    def prepare_caches(self, caches):
        """Compile every R's core for the bound KV cache (before graph capture)."""
        if self.plain is not None:
            self.plain.prepare_caches(caches)
            return self
        # BF16 or FP32 conv window, DS taps contiguous (window.py), before any compile
        check_conv_cache(caches[0], self.dim, self.conv_dim_first, "SpKdaCore")
        state = caches[1]
        if self.mode == "deferred":
            from .commit import supported

            if not supported(state, self.layer.gate_lower_bound):
                cause = "the deferred FP32 commit cannot fold this state cache"
                raise Unsupported("kda", None, cause)
        meta = dict(device="meta")
        for r in self.rows:
            n, kind = r // self.q, self.kinds[r]
            projected = torch.empty((r, self.pitch), dtype=torch.bfloat16, **meta)
            out = torch.empty((r, self.dim), dtype=torch.bfloat16, **meta)
            mx: tuple = ()
            if r in self.mx_rows:
                mx = (
                    torch.empty((r, self.dim), dtype=torch.uint8, **meta),
                    torch.empty(
                        -(-r // 128) * 128 * (self.dim // 32), dtype=torch.uint8,
                        **meta,
                    ),
                )  # fmt: skip
            accepted = torch.empty(n, dtype=torch.int32, **meta)
            slots = torch.empty((n, 1), dtype=torch.int32, **meta)  # the checkpoints
            deferred: tuple = ()
            if self.mode == "deferred":
                count = self.records[0].shape[0]  # one pending count per record slot
                pending = torch.empty(count, dtype=torch.int32, **meta)
                deferred = (torch.empty(n, dtype=torch.int32, **meta), pending)
            operands = self._operands(
                caches, projected, slots, out, accepted, deferred, mx,
                self._scratch(r, kind, "meta"),
            )
            specs = tuple(map(layout, operands))
            if kind == "fused_ws" and not fits_fused_ws(specs, self.q, self.device):
                self.kinds[r] = kind = "fused"  # KdaFused: no persistent page staging
            options = (self.heads, self.q, True, self.has_bias, self.device.index)
            self.kernels[r] = executable(specs, kind, *options, bool(mx))
            self.specs[r] = specs
        return self

    def run(self, projected, out, *, caches, metadata):
        """`projected` [R, pitch] BF16 (stride (pitch, 1)); `out` [R, 3072] BF16
        (o_norm-gated, the o_proj input), or at `mx_rows` the o_proj's MXFP8
        input (an `ops.mxfp8_act.Mxfp8Buffer` view of R rows); reads
        `metadata.spec_state_indices_tensor` [>= R / q, 1] (q without records),
        `num_accepted_tokens` and, deferred, `recoverssm_deferred`."""
        rows = projected.shape[0]
        n = rows // self.q
        slots = metadata.spec_state_indices_tensor
        accepted = metadata.num_accepted_tokens
        if self.plain is not None:
            return self.plain.run(
                projected, out, caches=caches, slots=slots, accepted=accepted
            )
        kernel = self.kernels.get(rows)
        if kernel is None:
            raise Unsupported("kda", Shape(rows, self.q), "not a prepared row count")
        extra: tuple = ()
        if self.mode == "deferred":
            deferred = getattr(metadata, "recoverssm_deferred", None)
            if deferred is None:
                cause = (
                    "no deferred RecoverSSM metadata: the runner state is not bound "
                    "(recoverssm.bind_model_state)"
                )
                raise Unsupported("kda", Shape(rows, self.q), cause)
            if self.kinds[rows] not in FOLDS:
                deferred.flush()  # this core verifies from committed checkpoints
            extra = (deferred.record_rows[:n], deferred.pending)
        slots = slots[:n]
        if slots.stride() != (slots.shape[1], 1):  # e.g. an eager block-table slice
            slots = slots.contiguous()
        mx: tuple = ()
        target = out
        if rows in self.mx_rows:
            if getattr(out, "rows", None) != rows or out.k != self.dim:
                cause = f"an MXFP8 [{rows}, {self.dim}] output, got {type(out)}"
                raise Unsupported("kda", Shape(rows, self.q), cause)
            target, mx = self.staged[:rows], (out.data.view(torch.uint8), out.scale)
        tensors = self._operands(
            caches, projected, slots, target, accepted[:n], extra, mx,
            self._scratch(rows, self.kinds[rows], projected.device),
        )
        specs = tuple(map(layout, tensors))
        if specs != self.specs[rows]:  # CuTe takes a mismatched layout silently
            pairs = enumerate(zip(specs, self.specs[rows]))
            changed = [i for i, (a, b) in pairs if a != b]
            cause = f"operand layouts {changed} differ from the compiled ones"
            raise Unsupported("kda", Shape(rows, self.q), cause)
        views = tuple(to_cute(t, 16) for t in tensors)
        kernel(*views[:13], *self.scalars, *views[13:], stream(self.device))
        return out

    def choice(self, rows):
        """The coverage entry at `rows`: GENERIC (no 24-head table is measured)."""
        kind = self.kinds.get(rows)
        if kind is None:
            raise Unsupported("kda", Shape(rows, self.q), "not a served row count")
        state = f"fp32 {self.mode}" if self.plain is None else "fp32 plain"
        note = f"{kind} {rows // self.q}x{self.q} {self.heads}h {state}"
        return Choice(Path.GENERIC, tactic=kind, note=note)
