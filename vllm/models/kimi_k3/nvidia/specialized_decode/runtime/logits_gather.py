# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The target logits gather of the TP specialized decode on a Lamport mailbox.

`LogitsProcessor` gathers the vocab-parallel lm_head's [M, V / TP] shards with
`tensor_model_parallel_all_gather`: NCCL's ring all-gather into [TP, M, V / TP],
then a copy to [M, V]. The target's `compute_logits` runs eagerly once per decode
step with a few rows (1 + draft tokens per request), so that gather is latency-bound.

For the HEAD_GATHER rows it runs as the DSpark drafter's logits gather does
(`drafter.comm.Gather`, the same kernel and mailbox class): one kernel multicasts
the rank's shard into row m of every rank's [cap, V] mailbox at columns
rank * V / TP (the layout of NCCL's all-gather), polls the peers' fragments and
copies the row to the [M, V] output, re-arming the mailbox. The bytes are moved
unchanged, but for the BF16 pair (+0, -0) (the sentinel word), which arrives as
(+0, +0): the same values to the sampler (comparisons, sums, exp).
"""

from functools import partial

import torch

from vllm.logger import init_logger

from ..cutedsl.common.policy import batch_table

logger = init_logger(__name__)

# Rows (tokens of one ``compute_logits`` call) whose logits gather runs on the
# Lamport mailbox, per (TP size, DCP size); other pairs and rows: NCCL's all-gather.
# TP16 x DCP16 serves DSpark verify steps of one request up to 7 draft tokens
# (chosen by an end-to-end A/B there); other pairs are not measured yet.
HEAD_GATHER = {(16, 16): "1-8:1"}
# TP8 x DCP8 verify steps of one to eight requests (5-40 rows at k = 4) when
# VLLM_KIMI_K3_LOW_LATENCY_DECODE=1: measured faster than NCCL's ring all-gather in A/B
# (2-node microbench).
HEAD_GATHER_OPT = {(8, 8): "1-40:1"}
# TP32 x DCP32 (TP32-NONLAYER, 12-11): the same 1-8 verify rows; without it TP32
# takes NCCL's ring all-gather (~75 us at 32 ranks vs ~8). K31_TP32_HG=0: stock.
HEAD_GATHER_TP32 = {(32, 32): "1-8:1"}
# Hybrid DP x (TP-G + DCP-G) EP decode (HDO-LG): the group's verify rows
# (1 + k per request, b <= 12 at k5 = 72 rows) at TP4 / TP8; without it the hybrid
# took NCCL's ring all-gather (V1 TP8 b4: 283 us/step). K31_HYB_HG=0: stock.
HEAD_GATHER_HYB = {(8, 8): "1-72:1", (4, 4): "1-72:1"}
# VLLM_KIMI_K3_HYBRID_WIDE_DECODE: the hybrid TP8 x DCP8 verify rows up to 128 (b <= 16
# at k7); without it 73-128 rows take NCCL's ring all-gather. Same bytes.
HEAD_GATHER_HYB_WIDE = {(8, 8): "1-128:1"}


def head_gather_rows(tp, dcp, hybrid=False):
    """The HEAD_GATHER spec of this (TP, DCP) pair (with the optional entries)."""
    import os

    import vllm.envs as envs

    if hybrid:
        if os.environ.get("K31_HYB_HG", "1") != "1":
            return ""
        table = dict(HEAD_GATHER_HYB)
        if envs.VLLM_KIMI_K3_HYBRID_WIDE_DECODE:
            table.update(HEAD_GATHER_HYB_WIDE)
        return table.get((tp, dcp), "")
    table = dict(HEAD_GATHER)
    if envs.VLLM_KIMI_K3_TP16_WIDE_VERIFY:  # two to four requests, 7 draft tokens
        table[(16, 16)] = "1-32:1"
    if os.environ.get("K31_TP32_HG", "1") == "1":
        table.update(HEAD_GATHER_TP32)
    if envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE:
        table.update(HEAD_GATHER_OPT)
    return table.get((tp, dcp), "")


def _tp16_verify_rows(device, shard):
    """Standalone K3.1 GB300 DSpark k5 target, B4 and B6 only."""
    if shard != 10240:
        return ()
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    if cfg is None or cfg.speculative_config is None:
        return ()
    spec = cfg.speculative_config
    pc = getattr(spec, "target_parallel_config", None)
    if (
        pc is None
        or pc.enable_expert_parallel
        or pc.tensor_parallel_size != 16
        or pc.decode_context_parallel_size != 16
        or pc.pipeline_parallel_size != 1
        or pc.data_parallel_size != 1
        or spec.num_speculative_tokens != 5
        or torch.cuda.get_device_capability(device) != (10, 3)
    ):
        return ()
    return tuple(6 * b for b in (4, 6) if b <= cfg.scheduler_config.max_num_seqs)


def install_logits_gather(model, group, tp, rank, device, dcp=1, hybrid=False):
    """Route `model`'s logits gather (`logits_processor._gather_logits`, an
    instance attribute: other LogitsProcessors keep theirs) through a HeadGather for
    the HEAD_GATHER rows of this (TP, DCP) pair. Collective over `group` (the TP
    device group) when a table entry applies: every TP rank runs it at load, before
    any capture, in the same order. Returns the rows served (empty: the stock
    gather); a processor that already has one keeps it."""
    lp = getattr(model, "logits_processor", None)
    installed = getattr(lp, "head_gather", None)
    if installed is not None:  # installed by an earlier call: keep that one
        return tuple(sorted(installed.rows))
    head = getattr(model, "lm_head", None)
    weight = getattr(head, "weight", None)
    if (
        lp is None
        or weight is None
        or weight.dim() != 2
        or weight.dtype != torch.bfloat16
        or lp.logits_as_input
        or getattr(lp, "head_dtype", None) not in (None, torch.bfloat16)
        or getattr(head, "tp_size", 1) != tp
    ):
        return ()
    table = batch_table(head_gather_rows(tp, dcp, hybrid))
    rows = tuple(sorted(r for r, on in table.items() if on))
    if not rows or tp == 1 or not lp.use_all_gather:
        return ()
    if hybrid and tp == dcp == 8:
        from ..logits_shapes import wide_logits_rows

        rows += wide_logits_rows(tp, device, weight.shape[0], draft=False)
    elif tp == dcp == 8:
        from ..logits_shapes import standalone_logits_rows

        rows += standalone_logits_rows(tp, device, weight.shape[0])
    elif not hybrid and tp == dcp == 16:
        rows += _tp16_verify_rows(device, weight.shape[0])
    served = _install_gather(lp, group, device, tp, rank, weight.shape[0], rows)
    if served:
        logger.info_once("Specialized decode logits gather: Lamport rows %s", served)
    return served


class HeadGather:
    """The vocab-parallel lm_head's gather [M, V / TP] -> [M, V] (BF16) for `rows`
    on two parities of a Lamport mailbox ([2, max rows, V] BF16, `drafter.comm`):
    rank r's shard lands at columns r * V / TP, the layout of NCCL's all-gather. Bytes
    move unchanged but for the sentinel pair (+0, -0), sent as (+0, +0).

    The parity alternates per call (every rank calls in the same order): two uses of
    one parity are separated by a use of the other, and a rank pushes into that one
    only after its previous gather kernel finished reading and re-arming. This
    assumes every call on a rank runs on one stream, in call order (the target's
    `compute_logits` on the model runner's stream): calls issued from another
    stream could overlap a gather of the other parity. Other shapes take `stock`.

    Calls under a graph capture take `stock`, except under K31_DRS=1 (default off):
    then they use a third mailbox (index 2) of their own: a
    graph replays the parity it was captured with, so it cannot alternate. Two
    replays of a captured gather on a rank are separated by that rank's next target
    forward (dozens of TP collectives, each of which needs every peer's push, made in
    stream order after its gather kernel finished reading and re-arming), so a peer
    never pushes into mailbox 2 before this rank re-armed it. Eager calls keep
    alternating 0 / 1 and never touch 2. (GRAPH lane, 12-11; was: captures took
    `stock`, NCCL's ring all-gather, 33 us + a 5 us transpose vs ~8 us.)

    Construction allocates the mailbox (a collective over `group`) and arms it;
    the caller orders every rank's construction before the first call
    (`_install_gather`'s all-reduce)."""

    def __init__(self, group, device, tp, rank, shard, rows):
        from ..drafter.comm import PAIR_SENT, LamportRows, compile_gather, gather_ctas

        self.tp, self.rank, self.shard = tp, rank, shard
        self.rows, self.cap = frozenset(rows), max(rows)
        words = shard // 2
        # K31_DRS=1 only: a third mailbox for graph captures (see above).
        import os

        from vllm.v1.worker.gpu.drs import drs_env_on

        # K31_HG_CAPTURE=1 (bench): the capture mailbox without K31_DRS (the
        # in-step bench captures one graph per case and replays it back to back,
        # each replay separated by a full target forward as under DRS).
        self.capturable = drs_env_on() or os.environ.get("K31_HG_CAPTURE") == "1"
        nbox = 3 if self.capturable else 2
        self.box = LamportRows(group, device, (nbox, self.cap, words * tp), PAIR_SENT)
        self.kernel = compile_gather(tp, words, self.cap, PAIR_SENT, True, True, device)
        self.ctas = {m: gather_ctas(m, words * tp // 4) for m in rows}
        self.parity = 0
        torch.accelerator.synchronize(device)

    def __call__(self, logits, stock):
        rows = logits.shape[0] if logits.dim() == 2 else 0
        from vllm.v1.worker.gpu import k31_ab

        if (
            k31_ab.env("K31_HG_RT", "1") == "0"  # runtime: stock (bench / K31_AB A/B)
            or rows not in self.rows
            or logits.dtype != torch.bfloat16
            or logits.shape[1] != self.shard
        ):
            return stock(logits)
        if torch.cuda.is_current_stream_capturing():
            if not self.capturable:
                return stock(logits)
            box, mc = self.box.view(2)
        else:
            box, mc = self.box.view(self.parity)
            self.parity ^= 1
        k31_ab.note("hg")
        out = logits.new_empty((rows, self.shard * self.tp))
        shard = logits.contiguous().view(torch.int32)
        self.kernel(shard, out.view(torch.int32), box, mc, self.rank, self.ctas[rows])
        return out


def _install_gather(lp, group, device, tp, rank, shard, rows):
    """`lp`'s `_gather_logits` on a HeadGather for `rows` (NCCL's otherwise);
    the rows it serves."""
    if shard % 8:
        return ()
    gather: HeadGather | None = None
    error: object = "it failed on another TP rank"
    try:
        gather = HeadGather(group, device, tp, rank, shard, rows)
    except Exception as exc:  # capability fallback: NCCL's all-gather
        error = exc
    # One decision for the TP group, so that every rank takes the same gather: the
    # minimum of the ranks' outcomes. It also orders every rank's armed mailbox
    # before any rank's first push.
    built = torch.tensor([int(gather is not None)], dtype=torch.int32, device=device)
    torch.distributed.all_reduce(built, op=torch.distributed.ReduceOp.MIN, group=group)
    if not built.item():
        logger.warning_once("Specialized decode logits gather stays stock: %s", error)
        return ()
    assert gather is not None
    stock = lp._gather_logits
    lp.head_gather = gather
    lp._gather_logits = partial(gather, stock=stock)
    return tuple(sorted(gather.rows))
