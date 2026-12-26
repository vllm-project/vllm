# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark drafter's BF16 linears on the decode GEMM engines.

The draft step multiplies `R * k` rows (`R * (k + 1)` for the context
projections) by 0.7 GB (TP8 rank) to 7 GB (DEP rank) of BF16 weights: a decode
GEMM whose time is the weight stream. cuBLAS runs these skinny shapes through
split-K kernels at 2.4-3.6 TB/s (Phase-1 drafter breakdown); the warp split-K of
`cutedsl/gemm/warp_splitk.py` (many small co-resident CTAs, one cp.async weight
ring each, mma.sync, FP32 split-K partials reduced in shared memory, one BF16
rounding) keeps the stream near HBM speed up to 32 rows.

`DraftGemm` picks the engine per row count (`WARP_ROWS`), compiles it the
first time an eager call sees that count (the CUDA-graph warmup runs every
captured size eagerly before its capture) and runs cuBLAS for anything else.
`install` swaps the drafter linears' unquantized `apply` for it. Precision:
BF16 operands, FP32 accumulation, one BF16 rounding, as cuBLAS; only the
summation order differs.
"""

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Row counts up to which the warp split-K runs (eligible shapes: N % 16 == 0,
# K <= 8192 in 128 tiles or K <= 16384 in 256 tiles); cuBLAS past it.
WARP_ROWS = 32


# ENDPHASE (k31-gb300 12-11): TP32 shard shapes whose default warp split-K tactic is
# CTA-starved at <= 8 rows (qkv 320 x 7168: 10 CTAs; draft LM head 5120 x 7168).
# K31_EP_GEMV=1 (read when an engine is picked, i.e. per capture) serves qkv on the
# 8-CTA cluster split-K (tcgen05, FP32 partials reduced in DSMEM, one rounding) and
# the LM head on 16-row warp split-K tiles. FP32 summation order only (Q2).
# 1 GPU M=8 b2b (E2): qkv 4.90 -> 2.91 us, LM head 15.3 -> 12.7 us.
_EP_TABLE = {
    1: {
        (320, 7168): ("splitk", (64, 8, 8, 8)),
        (5120, 7168): ("warp", (16, 8, 256, 4, 2), 0),
    },
    # 2: warp mma.sync split-K over a cluster (warp_splitk variant 9 = K over 4 CTAs,
    # st.async FP32 partials to the leader, fixed split order, one rounding).
    # 1 GPU M=8, exposed after a PDL predecessor (E4): qkv 5.39 -> 2.06, LM head 14.67 -> 11.24 us.
    2: {
        (320, 7168): ("warp", (16, 8, 256, 7, 2), 9),
        (5120, 7168): ("warp", (16, 8, 256, 6, 2), 0),
    },
}
_EP_MODES = (0, 1, 2)

# hybrid_drafter HDRF-GE (12-12): at 17-32 rows the warp split-K takes 32-row
# token tiles and loses to cuBLAS on the hybrid TP8 / TP4 draft shards of qkv, o and
# down (1-GPU layer chain, 20 rows: TP8 -2.6 / -1.5 / -2.6 us, TP4 -1.4 / -2.4 / -5.4;
# gate_up stays on warp). At <= 16 rows the warp engine is equal or better.
# K31_DRF_GEMM_BESTOF=1 serves these (n, k) on cuBLAS for 17-32 rows (FP32 split-K
# order only, Q2). Default off until an in-step A-B-A. Readable through K31_AB
# (k31_ab.env at each call, i.e. per capture; note "drf_bestof"): the warp engines
# stay compiled unless every variant takes cuBLAS.
_BESTOF_CUBLAS = {
    (1024, 7168), (7168, 768), (7168, 1792),   # TP8 qkv, o, down
    (2048, 7168), (7168, 1536), (7168, 3584),  # TP4 qkv, o, down
}


def _bestof_shape(n, k, m):
    return 17 <= m <= 32 and (n, k) in _BESTOF_CUBLAS


def _bestof_cublas(n, k, m):
    """K31_DRF_GEMM_BESTOF of the active K31_AB variant serves (n, k, m) on cuBLAS."""
    if not _bestof_shape(n, k, m):
        return False
    from vllm.v1.worker.gpu import k31_ab

    return k31_ab.env("K31_DRF_GEMM_BESTOF", "0") == "1"


def _bestof_all_cublas(n, k, m):
    """Every K31_AB variant (and the env) serves (n, k, m) on cuBLAS: no warp engine
    is needed."""
    if not _bestof_shape(n, k, m):
        return False
    from vllm.v1.worker.gpu import k31_ab

    return k31_ab.values("K31_DRF_GEMM_BESTOF", "0") == {"1"}
_EP_SEEN: set = set()


def _ep_gemv():
    import os

    try:
        mode = int(os.environ.get("K31_EP_GEMV", "0") or 0)
    except ValueError:
        mode = 0
    return mode if mode in _EP_MODES else 0


def WarpSplitKTactic_(*args):
    from ..cutedsl.gemm.warp_splitk import WarpSplitKTactic

    return WarpSplitKTactic(*args)


def warp_eligible(n, k):
    """Shapes the warp split-K takes: 16-row output tiles and at most 64 K tiles
    (128 wide, or 256 wide when K is a multiple of 256: the TP1 down projection's
    K = 14336 is 56 tiles of 256)."""
    if n % 16 or k % 128:
        return False
    return k // 128 <= 64 or (k % 256 == 0 and k // 256 <= 64)


class DraftGemm:
    """`out[M, N] = x[M, K] @ weight[N, K]^T` with an engine per prepared M."""

    def __init__(self, weight):
        self.weight = weight
        n, k = weight.shape
        self.n, self.k = n, k
        self.sms = torch.cuda.get_device_properties(weight.device).multi_processor_count
        self.eligible = (
            weight.dtype == torch.bfloat16
            and weight.stride() == (k, 1)
            and weight.data_ptr() % 32 == 0
            and warp_eligible(n, k)
        )
        self.engines = {}

    def kind(self, m):
        return "warp" if (m, _ep_gemv()) in self.engines else "cublas"

    def prepare(self, m):
        """Compile the engines of `m` rows (host only; never under capture). Both
        K31_EP_GEMV states are compiled on the first eager call, so the knob can
        change between captures without an eager call in between."""
        if (
            not self.eligible
            or not 1 <= m <= WARP_ROWS
            or _bestof_all_cublas(self.n, self.k, m)
        ):
            return
        for flag in _EP_MODES:
            if (m, flag) not in self.engines:
                self._prepare(m, flag)

    def _prepare(self, m, flag):
        key = (m, flag)
        from ..cutedsl.gemm.decode import warp_tactic
        from ..cutedsl.gemm.warp_splitk import PreparedWarpSplitK

        special = _EP_TABLE.get(flag, {}).get((self.n, self.k)) if m <= 8 else None
        try:
            if special is not None and special[0] == "splitk":
                from ..cutedsl.gemm.projection import PreparedProjection

                self.engines[key] = PreparedProjection(
                    self.weight, {m: special[1]}
                ).prepare()
            elif special is not None:
                tactic = WarpSplitKTactic_(*special[1])
                self.engines[key] = PreparedWarpSplitK(
                    self.weight, {m: tactic}, variant=special[2]
                )
            elif flag and (m, 0) in self.engines:
                self.engines[key] = self.engines[(m, 0)]
            else:
                tactic = warp_tactic(m, self.n, self.k, self.sms)
                self.engines[key] = PreparedWarpSplitK(self.weight, {m: tactic})
            if special is not None:
                logger.info_once(
                    "ENDPHASE drafter GEMM %dx%d M %d on %s %s",
                    self.n, self.k, m, special[0], special[1],
                )
        except Exception as exc:  # capability fallback: cuBLAS
            logger.warning_once(
                "DSpark drafter GEMM %dx%d (M %d, EP %s) on cuBLAS: %s",
                self.n, self.k, m, flag, exc,
            )
            if not flag:
                self.eligible = False
            elif (m, 0) in self.engines:
                self.engines[key] = self.engines[(m, 0)]

    def run(self, x, out):
        m = x.shape[0]
        if _bestof_cublas(self.n, self.k, m):
            from vllm.v1.worker.gpu import k31_ab

            k31_ab.note("drf_bestof")
            return torch.mm(x, self.weight.t(), out=out)
        key = (m, _ep_gemv())
        engine = self.engines.get(key)
        if engine is None and not torch.cuda.is_current_stream_capturing():
            self.prepare(m)
            engine = self.engines.get(key)
        if key[1] and engine is not None and key not in _EP_SEEN:
            _EP_SEEN.add(key)
            logger.info(
                "ENDPHASE K31_EP_GEMV=%d engaged: drafter GEMM %dx%d M %d on %s",
                key[1], self.n, self.k, m, type(engine).__name__,
            )
        if (
            engine is None
            or x.stride() != (self.k, 1)
            or x.data_ptr() % 32
            or out.stride() != (self.n, 1)
            or out.data_ptr() % 32
        ):
            return torch.mm(x, self.weight.t(), out=out)
        return engine.run(x, out)


def _linear_method_base():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    return UnquantizedLinearMethod


class DraftLinearMethod(_linear_method_base()):  # type: ignore[misc]
    """An unquantized linear's `apply` on `DraftGemm` (2-D BF16 inputs without
    bias; anything else goes to the original method). A subclass of
    `UnquantizedLinearMethod` so type checks on the layer still hold."""

    def __init__(self, layer, inner):  # super().__init__ not needed
        self.inner = inner
        self.gemm = DraftGemm(layer.weight)

    def __getattr__(self, name):
        return getattr(self.__dict__["inner"], name)

    def apply(self, layer, x, bias=None):
        if (
            bias is not None
            or x.dim() != 2
            or x.dtype != torch.bfloat16
            or layer.weight is not self.gemm.weight
        ):
            return self.inner.apply(layer, x, bias)
        out = torch.empty(x.shape[0], self.gemm.n, dtype=x.dtype, device=x.device)
        return self.gemm.run(x.contiguous(), out)


def install(module) -> int:
    """Route every unquantized BF16 linear under `module` through DraftGemm
    (not `kv_b_proj`: the decode runs its absorbed W_UK / W_UV instead)."""
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    count = 0
    for name, sub in module.named_modules():
        if not isinstance(sub, LinearBase) or name.endswith("kv_b_proj"):
            continue
        method = getattr(sub, "quant_method", None)
        if type(method) is not UnquantizedLinearMethod:
            continue
        weight = getattr(sub, "weight", None)
        if weight is None or weight.dtype != torch.bfloat16 or weight.dim() != 2:
            continue
        sub.quant_method = DraftLinearMethod(sub, method)
        count += 1
    return count


def draft_logits(model, hidden_states):
    """`model.compute_draft_logits`: the lm_head shard (the target's lm_head weight,
    shared; on `DraftGemm` for a plain BF16 head, else its own method), then the
    vocab gather on the drafter's mailbox (`comm.DrafterComm.gather_logits`; vLLM's
    all-gather for a shape it does not serve). BF16 logits only (an FP32 head keeps
    `compute_logits`)."""
    lp, head = model.logits_processor, model.lm_head
    cached = getattr(model, "_draft_lm_head_gemm", None)
    if cached is None or cached[0] is not head.weight:
        gemm = None
        if (
            type(head.quant_method).__name__ == "UnquantizedEmbeddingMethod"
            and head.weight.dtype == torch.bfloat16
            and head.weight.dim() == 2
            and lp.head_dtype in (None, torch.bfloat16)
            and not lp.logits_as_input
        ):
            gemm = DraftGemm(head.weight)
        cached = (head.weight, gemm)
        model._draft_lm_head_gemm = cached
    gemm, comm = cached[1], getattr(model, "_drafter_comm", None)
    if hidden_states.dim() != 2 or lp.logits_as_input:
        return model.compute_logits(hidden_states)
    if gemm is None and (
        comm is None
        or head.weight.dtype != torch.bfloat16
        or lp.head_dtype not in (None, torch.bfloat16)
    ):
        return model.compute_logits(hidden_states)
    x = hidden_states.contiguous()
    if gemm is not None:
        logits = torch.empty(x.shape[0], gemm.n, dtype=x.dtype, device=x.device)
        gemm.run(x, logits)
    else:
        logits = lp._apply_head(head, x, None)
    if head.tp_size > 1:
        gathered = None if comm is None else comm.gather_logits(logits)
        logits = lp._gather_logits(logits) if gathered is None else gathered
    logits = logits[..., : lp.org_vocab_size]
    if lp.soft_cap is not None:
        logits = torch.tanh(logits / lp.soft_cap) * lp.soft_cap
    if lp.scale != 1.0:
        logits *= lp.scale
    return logits
