# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""LMT (opt-in K31_LMHEAD_TP4=1, needs K31_PK7_LMHEAD=1): the lm_head [V = 163840, 7168] vocab-parallel over the
P DP ranks of one GB300 node on a DEP decode instance (in-step DEP32
-0.388 ms/step at b8, -0.245 at b14; logits bitwise vs the replicated PK7 head on real hidden states and weights).

Per call (every node member at the same row count S):
  1. all-gather  x [S, 7168] -> X [P * S, 7168]           (node_x.NodeRowExchange: PublishRows + GatherRows, BF16)
  2. shard GEMM  X @ W'[m * V/P : (m + 1) * V/P]^T      (PK7 on a VIEW of the in-place tile-contiguous W': the shard is
                                                          the contiguous block range [m * V / 256 / P ...) of W', no copy)
                 P * S <= 256 rows: one PK7 call; 256 < P * S <= 512: PK7-TT2 (two token tiles per weight tile, the
                 shard streams once; K31_LMHEAD_TP4_TT2=0: balanced PK7 chunks of <= 256 rows instead)
  3. scatter     Y [P * S, V / P] -> owner rows [S, V] (ScatterCols + GatherBox, BF16 logits as the stock head writes)
Arithmetic: every logit is one PK7 output tile (one pair's full K in order, FP32, one BF16 rounding) exactly as the
replicated PK7 head computes it (same tactic family, split 1) -> bitwise equal logits, except that the node_x
exchanges store -0.0 as +0.0 (the Lamport sentinel): the sign of an exact-zero hidden element or logit can flip, which
changes no comparison, exponent or sum (sampling-equivalent).

Served wiring (every engagement decision is identical on every member of a node, so no member can enter a node
exchange its peers skip):
  * Verify head (target logits, eager, `KimiK3ModelState.compute_sample_logits` inside `GPUModelRunner.sample`),
    parity 0: engaged iff the step's DP all-reduce (`dp_utils.sync_cudagraph_and_dp_padding`, one extra row when
    K31_LMHEAD_TP4=1) shows that EVERY DP rank runs a real step (a DP dummy batch never samples) and the largest real
    token count over the ranks, S, is <= the cap (K31_LMHEAD_TP4_CAP, default 96 rows: DEP b16 at k5). Each rank pads
    its logit rows (<= its token count <= S) to S with zero rows. Any step kind qualifies (decode, verify, a small
    prefill chunk): only the agreed S matters.
  * Draft head (the DSpark / DFlash drafter shares the target lm_head), parity 1: inside the drafter's FULL CUDA
    graphs only (captured with the node path at rows <= cap; eager drafter steps keep the replicated head). Every DP
    rank replays the same drafter graph descriptor (`dispatch_cg_and_sync_dp` agrees it, DP dummy batches included),
    or all run eager. At most one draft head call per graph (checked at capture).
  * Two calls of one parity are always separated by the next step's target forward, whose MoE all-to-all every
    member passes, so a mailbox slot is never re-published before its readers re-armed it.
Scope: the DEP decode build (attention TP 1, data parallel > 1) of a P/D decode instance (kv_consumer or
VLLM_PD_ROLE=decode) with the PK7 head installed, P in {2, 4, 8}, no dynamic
speculative depth (per-rank draft counts), no micro-batching, no elastic EP / fault tolerance; anything else (or a failed build on any rank) keeps the
replicated head on every rank (decided by a world all-reduce at build).
"""

import os
from contextlib import contextmanager

import torch

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "K31_LMHEAD_TP4"
ON = envs.K31_LMHEAD_TP4
PK7_MAX_ROWS = 256
TT2_MAX_ROWS = 512  # two token tiles of mma_n <= 256

# The process's LmHeadTp4 (None: replicated head) and the per-call state.
_STATE = {"obj": None, "verify_rows": 0, "verify_calls": 0, "draft_calls": 0, "eager": 0, "pad": 0, "on_input": None}
# K31_LMHEAD_TP4_CHECK=<n> (debug, default 0): the first n node-path verify heads also run the replicated head on the
# same rows and log the bit / value mismatch counts (in-server exactness on real hidden states and weights).
_CHECK = int(os.environ.get("K31_LMHEAD_TP4_CHECK", "0") or 0)
_CHK = {"n": 0, "bit_ne": 0, "float_ne": 0, "elems": 0}


def _chunks(rows, cap=PK7_MAX_ROWS):
    n = -(-rows // cap)
    c = -(-rows // n)
    return [(s, min(rows, s + c)) for s in range(0, rows, c)]


class LmHeadTp4:
    """Vocab-parallel lm_head over one node group. `weight` is the served PK7 head's parameter (W' in place)."""

    def __init__(self, weight, group, member, members, cap_rows, *, ncta=None, promo=None, tt2=None):
        from ..cutedsl.common import node_x
        from ..cutedsl.gemm import pk7

        n, k = weight.shape
        assert n % (256 * members) == 0 and k % 64 == 0, (n, k, members)
        assert 1 <= cap_rows and members * cap_rows <= TT2_MAX_ROWS, (members, cap_rows)
        self.n, self.k, self.p, self.member, self.cap = n, k, members, member, cap_rows
        self.group = group
        self.ns = ns = n // members
        self.device = weight.device
        wtc = weight.data.view(-1, 64)  # W' [N/128, K/64, 128, 64] as [N * K / 64, 64]
        per = ns * k // 64
        shard_tc = wtc[member * per : (member + 1) * per]
        carrier = weight.data[member * ns : (member + 1) * ns]  # [ns, k] shape carrier only (never read row-major)
        ncta = ncta or int(os.environ.get("K31_LMT_NCTA", "108") or 0) or None
        promo = int(os.environ.get("K31_PK7_L2PROMO", "128")) if promo is None else promo
        rows = sorted({min(PK7_MAX_ROWS, r) for r in range(1, members * cap_rows + 1)})
        tactics = {m: pk7.pk7_tactic(m) for m in rows}
        self.eng = pk7.PK7Projection(carrier, tactics, ncta=ncta, hint=1, l2promo=promo, tc_weight=shard_tc).prepare()
        self.ex = node_x.NodeRowExchange(group, self.device, members, member, widths=[k], out_width=n, cap=cap_rows)
        bf = torch.bfloat16
        self.xpad = torch.zeros(cap_rows, k, dtype=bf, device=self.device)
        self.xg = torch.empty(members * cap_rows, k, dtype=bf, device=self.device)
        # + 64 rows: PK7-TT2 writes 2 x mma_n (<= P * S + 63) output rows
        self.y = torch.empty(members * cap_rows + 64, ns, dtype=bf, device=self.device)
        self.ncta = self.eng.ncta
        # P * S > 256 rows: PK7-TT2 (the shard streams once instead of once per <= 256-row chunk; bitwise vs PK7).
        # Its tactic depends only on mma_n, so the row counts share a few kernels (one per 32-row step of mma_n).
        if tt2 is None:
            tt2 = os.environ.get("K31_LMHEAD_TP4_TT2", "1") == "1"
        self.tt2 = None
        big = [members * s for s in range(1, cap_rows + 1) if members * s > PK7_MAX_ROWS]
        if tt2 and big:
            from ..cutedsl.gemm import pk7_tt2

            self.tt2 = pk7_tt2.Tt2Runner(self.eng, big)

    def run(self, parity, x, rows=None, on_input=None, scatter=True):
        """x [m, k] BF16 (m <= rows <= cap; every member the same `rows`) -> logits [m, n] BF16. `on_input()` runs
        between the gather of the node's rows and the GEMM. `scatter=False`: this member's shard of the logits of
        every member's rows [P * rows, V / P] instead, valid until the next call."""
        m = x.shape[0]
        s = m if rows is None else rows
        assert m <= s <= self.cap, (m, s, self.cap)
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        if s != m or not x.is_contiguous():
            xp = self.xpad[:s]
            xp[:m].copy_(x)
            if s != m:
                xp[m:].zero_()
            x = xp
        p = self.p
        xg = self.ex.all_gather(parity, x, self.xg[: p * s])
        if on_input is not None:
            on_input()
        y = self.y[: p * s]
        if self.tt2 is not None and p * s in self.tt2.kernels:
            t = self.tt2.kernels[p * s][2]
            self.tt2.run(xg, self.y[: max(p * s, 2 * t.mma_n)])
        else:
            for a, b in _chunks(p * s):
                self.eng.run(xg[a:b], y[a:b])
        if not scatter:
            return y
        out = torch.empty(s, self.n, dtype=torch.bfloat16, device=x.device)
        self.ex.scatter_cols(parity, y, s, out)
        return out[:m]


def active():
    """This process's LmHeadTp4, or None (replicated head)."""
    return _STATE["obj"]


def on_verify_input(launch):
    """The next verify head calls `launch` once it has gathered its input."""
    _STATE["on_input"] = launch


def cap():
    obj = _STATE["obj"]
    return 0 if obj is None else obj.cap


def verify_rows(dp_sync_state) -> int:
    """The agreed row count S of this step's verify head on the node path, or 0 (replicated). Identical on every DP
    rank: a function of the DP-agreed state only."""
    obj = _STATE["obj"]
    if obj is None or dp_sync_state is None:
        return 0
    s = int(getattr(dp_sync_state, "real_tokens_max", 0) or 0)
    return s if 0 < s <= obj.cap else 0


@contextmanager
def verify(rows):
    """The target logits of this step run the node path at `rows` (from `verify_rows`; 0: no-op)."""
    if not rows:
        yield
        return
    _STATE["verify_rows"], _STATE["verify_calls"] = rows, 0
    try:
        yield
    finally:
        _STATE["verify_rows"] = 0


def _draft_capture() -> bool:
    from vllm.v1.worker.gpu.spec_decode.dflash import cudagraph as dflash_cg

    return dflash_cg.draft_full_capture_active() and torch.cuda.is_current_stream_capturing()


def _check(out, ref_fn):
    try:
        ref = ref_fn()
        _CHK["n"] += 1
        _CHK["bit_ne"] += int((out.view(torch.int16) != ref.view(torch.int16)).sum().item())
        _CHK["float_ne"] += int((out.float() != ref.float()).sum().item())
        _CHK["elems"] += out.numel()
        if _CHK["n"] == _CHECK or _CHK["bit_ne"]:
            logger.info(
                "K31_LMHEAD_TP4_CHECK %d: bit_ne %d float_ne %d of %d logits",
                _CHK["n"],
                _CHK["bit_ne"],
                _CHK["float_ne"],
                _CHK["elems"],
            )
    except Exception as e:  # noqa: BLE001
        logger.warning("K31_LMHEAD_TP4_CHECK failed: %r", e)


def maybe_run(x, ref_fn=None):
    """The head projection on the node path for `x` [m, 7168], or None (the caller runs the replicated head).
    `ref_fn()`: the replicated head on the same rows (K31_LMHEAD_TP4_CHECK only)."""
    obj = _STATE["obj"]
    if obj is None:
        return None
    s = _STATE["verify_rows"]
    if s:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("K31_LMHEAD_TP4: the verify head is captured into a CUDA graph")
        if _STATE["verify_calls"]:
            raise RuntimeError("K31_LMHEAD_TP4: a second target lm_head call in one verify step")
        if x.shape[0] > s:
            # Unreachable by construction (logit rows <= this rank's tokens <= S); a fallback here would leave the
            # node peers waiting in the exchange, so fail loudly instead.
            raise RuntimeError(f"K31_LMHEAD_TP4: {x.shape[0]} verify rows > agreed S {s}")
        _STATE["verify_calls"] += 1
        _STATE["eager"] += 1
        _STATE["pad"] += int(x.shape[0] != s)
        n = _STATE["eager"]
        if n in (1, 10, 100, 1000, 10000, 100000):
            logger.info("K31_LMHEAD_TP4: %d verify heads on the node path (%d padded)", n, _STATE["pad"])
        launch, _STATE["on_input"] = _STATE["on_input"], None
        out = obj.run(0, x, rows=s, on_input=launch)
        if _CHK["n"] < _CHECK and ref_fn is not None:
            _check(out, ref_fn)
        return out
    return draft(x)


def draft(x, scatter=True):
    """The drafter's head on the node path (`LmHeadTp4.run`) while a drafter graph is captured, or None."""
    obj = _STATE["obj"]
    if obj is None or x.shape[0] > obj.cap or not _draft_capture():
        return None
    from vllm.v1.worker.gpu.spec_decode.dflash import cudagraph as dflash_cg

    if not dflash_cg.draft_full_capture_claim():
        raise RuntimeError("K31_LMHEAD_TP4: a second lm_head call in one drafter graph")
    _STATE["draft_calls"] += 1
    n = _STATE["draft_calls"]
    if n in (1, 10, 100):
        logger.info("K31_LMHEAD_TP4: %d drafter graph heads captured on the node path (%d rows)", n, x.shape[0])
    return obj.run(1, x, scatter=scatter)


def _node_group(runtime):
    from . import node_tp

    nd = node_tp.node_tp()
    if nd is not None:
        return nd.group, nd.member, nd.p
    return node_tp._node_group()  # collective over the world


def build(runtime, lm_head) -> None:
    """Build the process's LmHeadTp4 for the DEP decode `runtime` (SpecializedDecode) when K31_LMHEAD_TP4=1. Collective
    over the world (call on every rank, at the same point: after SpecializedDecode is built); the outcome (node path
    or replicated head) is the same on every rank."""
    if not ON or _STATE["obj"] is not None:
        return
    import torch.distributed as dist

    from vllm.config import get_current_vllm_config
    from vllm.distributed.parallel_state import get_world_group
    from vllm.k31_served_defaults import pd_role

    config = get_current_vllm_config()
    pc = config.parallel_config
    spec = config.speculative_config
    why = None
    # World-uniform scope (same config and env on every rank): decided before any collective.
    if not getattr(runtime, "dep", False) or pc.data_parallel_size <= 1:
        why = "not a DEP decode build (attention TP 1, DP > 1)"
    elif pc.pipeline_parallel_size != 1:
        why = "pipeline parallel"
    elif pd_role(config) != "decode":
        why = "not a P/D decode instance"
    elif pc.use_ubatching:
        why = "micro-batches"
    elif pc.enable_elastic_ep or pc.enable_fault_tolerance:
        why = "elastic EP / fault tolerance (uncoordinated or shrinking DP steps)"
    elif spec is not None and getattr(spec, "num_speculative_tokens_per_batch_size", None):
        why = "dynamic speculative depth (per-rank draft counts)"
    if why is not None:
        logger.info("K31_LMHEAD_TP4: replicated lm_head: %s", why)
        return
    world = get_world_group()

    def agree(ok):
        t = torch.tensor([int(ok)], dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=world.cpu_group)
        return int(t.item()) == 1

    group, member, p = _node_group(runtime)
    from ..cutedsl.gemm.k7_head import PK7HeadMethod

    qm = getattr(lm_head, "quant_method", None)
    w = getattr(lm_head, "weight", None)
    cap_rows = envs.K31_LMHEAD_TP4_CAP
    local = None
    if not isinstance(qm, PK7HeadMethod) or getattr(qm, "_eng", None) is None:
        local = f"lm_head not on PK7 ({type(qm).__name__}; K31_PK7_LMHEAD=1 needed)"
    elif p not in (2, 4, 8) or w is None or w.shape[0] % (256 * p):
        local = f"{p} DP ranks on this node"
    elif not 1 <= cap_rows or p * cap_rows > TT2_MAX_ROWS:
        local = f"K31_LMHEAD_TP4_CAP {cap_rows} outside [1, {TT2_MAX_ROWS // p}]"
    # Pre-checks agreed before the node rendezvous (a member that skipped it would leave its peers waiting).
    if not agree(local is None):
        logger.warning("K31_LMHEAD_TP4: replicated lm_head on every rank (this rank: %s)", local or "ok")
        return
    obj, err = None, None
    try:
        obj = LmHeadTp4(w, group, member, p, cap_rows)
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    if not agree(obj is not None):
        logger.warning("K31_LMHEAD_TP4: build failed (this rank: %s); replicated lm_head on every rank", err or "ok")
        return
    _STATE["obj"] = obj
    logger.info(
        "K31_LMHEAD_TP4: lm_head vocab-parallel over the node (member %d of %d, shard %d rows, ncta %d, cap %d "
        "rows, PK7-TT2 %s)",
        member,
        p,
        obj.ns,
        obj.ncta,
        obj.cap,
        "off" if obj.tt2 is None else sorted(obj.tt2.kernels),
    )
