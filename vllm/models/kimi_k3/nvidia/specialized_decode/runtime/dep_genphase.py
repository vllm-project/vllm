# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DEP decode MoE on the GenPhase MegaMoE kernel (NVFP4 routed experts, MXFP8
shared expert), under dynamic EPLB (VLLM_K31_DEP_GENPHASE).

  main  [router | latent down] in one split-K GEMM (FP32 out) -> split -> top-16 (EPLB
        map and load) and NVFP4 quantization into the GenPhase bucket -> GenPhase
        dispatch / FC1 / FC2 / combine with the latent RMSNorm -> up-projection
        accumulated into the shared output (one rounding)
  side  the shared expert: the rank's own MXFP8 GEMMs, or split over the ranks of the
        node (`NodeShared`)

GenPhase occupies the GPU until the tokens of every rank have arrived, so nothing a peer
waits for may be queued behind it: a rank finishes its row publish before it launches
GenPhase, and polls for its peers' partial sums only after its own GenPhase ends.

Every rank must run the same layer at the same row count. It holds because the
providers run only inside CUDA graphs: vLLM agrees on one graph mode across DP ranks
and pads them to one token count (as runtime.node_tp). Any other step runs the stock
MoE on every rank."""

import functools
import os

import torch
import triton

from vllm import envs
from vllm.logger import init_logger

from ..cutedsl.gemm.projection import PreparedProjection
from .dep import _split_front_kernel, pack_router_latent

logger = init_logger(__name__)

HIDDEN, LATENT, EXPERTS = 7168, 3584, 896
# GenPhase buckets (rows). A step takes the smallest one that holds it.
RUNGS = (24, 48, 60, 72, 96)
# Up to these rows the shared expert is split over the node.
NODE_ROWS = 48


def _swizzled(raw, dtype):
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        swizzle_mxfp8_scale,
    )

    n, k = raw.shape[0], raw.shape[1] * 32
    return swizzle_mxfp8_scale(raw, M=n, K=k).view(dtype).contiguous()


def gate_up_shard(linear, p, member):
    """Member's [gate | up] output columns of an MXFP8 gate_up projection: (codes
    [7168, 2d / p] column-major view, swizzled scales)."""
    from .node_tp import _unswizzle

    w = linear.weight.t()
    n, k = w.shape
    assert w.is_contiguous() and n % (2 * p) == 0
    d, seg = n // 2, n // 2 // p
    lo = torch.arange(member * seg, (member + 1) * seg, device=w.device)
    rows = torch.cat([lo, lo + d])
    codes = w.view(torch.uint8)[rows].contiguous()
    raw = _unswizzle(linear.weight_scale, n, k)[rows].contiguous()
    scales = _swizzled(raw, linear.weight_scale.dtype)
    return codes.view(torch.float8_e4m3fn).t(), scales


@functools.cache
def _scale_dtype(device):
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    x = torch.zeros(128, HIDDEN, dtype=torch.bfloat16, device=device)
    return mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)[1].dtype


class NodeShared:
    """The shared expert over the P ranks of a node: every member runs its 1/P of the
    gate / up columns and of the down inputs for all P * S rows; the partial rows are
    summed at their owner (BF16 on the wire, FP32 sum)."""

    # {largest P * S rows: tactic}; (3072, 7168) gate_up and (7168, 1536) down shards
    GATE_UP = (
        (288, ((128, 64), (1, 1), False, False, 1)),
        (1 << 20, ((128, 64), (1, 4), False, False, 1)),
    )
    DOWN = (
        (96, ((128, 64), (2, 1), False, False, 1)),
        (192, ((128, 128), (2, 1), False, False, 1)),
        (288, ((128, 64), (4, 2), False, False, 1)),
        (1 << 20, ((256, 128), (2, 1), False, False, 1)),
    )

    def __init__(self, group, member, p, cap, device):
        from ..cutedsl.common import node_x

        self.member, self.p, self.cap, self.device = member, p, cap, device
        self.x = node_x.NodeRowExchange(
            group, device, p, member, widths=[HIDDEN], out_width=HIDDEN, cap=cap
        )
        self.sum = node_x.NodeReduceScatter(
            group, device, p, member, width=HIDDEN, cap=cap, slots=2
        )
        self.codes = torch.empty(p * cap, HIDDEN, dtype=torch.uint8, device=device)
        self.scales: dict = {}
        self.runners: dict = {"gate_up": {}, "down": {}}

    def shard(self, shared):
        from .r2d import oproj_shard

        down, down_scales, _ = oproj_shard(
            shared.down_proj, self.p, self.member, self.device
        )
        act = shared.act_fn
        return (
            *gate_up_shard(shared.gate_up_proj, self.p, self.member),
            down,
            down_scales,
            float(act.beta),
            float(act.linear_beta),
        )

    def prepare(self, shard, rows):
        """Run the exchange once per row count: compiles every kernel (collective)."""
        for b in rows:
            # The kernel never writes the padding rows' scales.
            self.scales[b] = torch.zeros(
                (self.p * b + 127) // 128 * 128 * (HIDDEN // 32),
                dtype=torch.uint8,
                device=self.device,
            )
            x = torch.zeros(b, HIDDEN, dtype=torch.bfloat16, device=self.device)
            self.publish(0, x)
            self.push(0, self.partial(0, shard, b), b)
            self.gather(0, x)
        torch.accelerator.synchronize()

    def publish(self, parity, x):
        from cutlass import Int32

        from ..cutedsl.common.node_x import _view

        entry = self.x.x[HIDDEN]
        peers = entry["views"][parity][1]
        entry["pub"](_view(x), peers, Int32(self.member * self.cap), self.x._s(x))

    def partial(self, parity, shard, rows):
        """The member's partial down output [P * rows, 7168] of the node's rows."""
        from cutlass import Int32

        from vllm.model_executor.layers.fused_moe.k31_situ_mxfp8 import situ_mxfp8
        from vllm.models.common.ops.moe_tail_fusion.primitives import to_cute_dynamic

        from ..cutedsl.common.node_x import _view
        from .r2d import tactic_mm

        gate_up, gate_up_scales, down, down_scales, beta, linear_beta = shard
        n = self.p * rows
        scales = self.scales[rows]
        entry = self.x.x[HIDDEN]
        codes = self.codes[:n]
        entry["gq"](
            entry["views"][parity][0],
            _view(codes),
            to_cute_dynamic(scales, 16, divisibility=1),
            Int32(rows),
            self.x._s(codes),
        )
        dtype = _scale_dtype(self.device)
        mm = functools.partial(tactic_mm, self.device)
        y = mm(
            codes.view(torch.float8_e4m3fn),
            scales,
            gate_up,
            gate_up_scales,
            gate_up.shape[1],
            self.GATE_UP,
            self.runners["gate_up"],
            dtype,
            "shared gate_up shard",
        )
        q, sf = situ_mxfp8(y, beta, linear_beta)
        return mm(
            q,
            sf,
            down,
            down_scales,
            HIDDEN,
            self.DOWN,
            self.runners["down"],
            dtype,
            "shared down shard",
        )

    def push(self, parity, partial, rows):
        from cutlass import Int32

        from ..cutedsl.common.node_x import _view

        peers = self.sum.views[parity][1]
        self.sum.c_sc(
            _view(partial),
            peers,
            Int32(rows),
            Int32(self.member),
            self.x._s(partial),
        )

    def gather(self, parity, out):
        from ..cutedsl.common.node_x import _view

        self.sum.c_gs(self.sum.views[parity][0], _view(out), self.x._s(out))
        return out


class DepGenPhase:
    """The process's GenPhase workspace: one bucket per row count of RUNGS."""

    def __init__(self, device):
        from vllm import k31_genphase
        from vllm.distributed import get_ep_group

        ep = get_ep_group()
        assert k31_genphase.configure(32, ep.world_size // 8)
        k31_genphase._environment["TLLM_K31_T3B_TAIL_FUSE"] = "0"
        from vllm.k31_genphase import dep_nvfp4_megamoe as api

        self.api = api
        self.workspace = api.build_nvfp4_megamoe_workspace(
            ep.device_group,
            ep.rank_in_group,
            ep.world_size,
            EXPERTS // ep.world_size,
            LATENT,
            3072,
            16,
            RUNGS[-1],
            device,
            rungs=RUNGS,
        )
        assert all(api._is_genphase_kernel(b.kernel) for b in self.workspace.buckets)
        self.real, self.padded = torch.empty(1, dtype=torch.int32, device=device), False

    def compile(self, weights):
        self.api.precompile_workspace(self.workspace, **weights)
        self._stage()

    @staticmethod
    def _stage():
        from vllm.k31_genphase import dep_nvfp4_stage as s

        return s._compiled_stage(LATENT, s._QUANT_ROWS, True, s.Int64, eplb=True)

    def count_rows(self, padding):
        """The step's real rows for `stage`; `padding` marks the rows after them."""
        self.padded = padding is not None
        if self.padded:
            torch.sum(~padding, 0, keepdim=True, dtype=torch.int32, out=self.real)

    def stage(self, logits, bias, latent, eplb_state):
        """Top-16 of sigmoid(logits) + bias as physical expert ids, and the NVFP4
        latent, into the bucket. Padding rows are routed nowhere."""
        from cuda.bindings import driver as cuda

        from vllm.k31_genphase import dep_nvfp4_stage as s

        rows = latent.shape[0]
        b = self.api.select_bucket(self.workspace, rows)
        ids = s.make_ptr(
            s.Int64,
            b.topk_idx.data_ptr(),
            s.cute.AddressSpace.gmem,
            assumed_align=16,
        )
        i32, i64 = s.Int32, s.Int64
        self._stage()(
            i32(rows),
            i32(b.max_tokens),
            i32(b.activation_sf.stride(0)),
            i64(logits.data_ptr()),
            i64(bias.data_ptr()),
            ids,
            i64(b.topk_weights.data_ptr()),
            i64(0x3FF0000000000000),
            i64(latent.data_ptr()),
            i64(b.activation.data_ptr()),
            i64(b.activation_sf.data_ptr()),
            i64(self.real.data_ptr() if self.padded else 0),
            *s.eplb_pointers(eplb_state),
            i32(0),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        return b


class DepGenPhaseMoe:
    """One MoE layer of a DEP step: GenPhase at the prepared row counts, else `base`."""

    def __init__(self, base, genphase, node, ordinal, rows):
        from vllm.k31_genphase.genphase_weights import convert, refill

        from ..cutedsl.gemm.k7 import bf_tactic

        module, experts = base.module, base.module.experts
        self.base, self.module, self.gp, self.node = base, module, genphase, node
        self.ordinal, self.parity = ordinal, ordinal % 2
        if not hasattr(experts, "_k31_fold_e4_w13"):
            experts._k31_refresh_fold_e4()  # before EPLB registers the weights
        self.weights, self.cache = convert(experts, kw=512), {}
        # Weights and expert ids of a rebalance switch together.
        experts.eplb_state.on_commit = functools.partial(
            refill, experts, self.weights, 512
        )
        self.shard = node.shard(module.shared_experts) if node is not None else None
        self.events = [torch.cuda.Event() for _ in range(3)]
        self.front = PreparedProjection(
            pack_router_latent(module),
            {},
            output_dtype=torch.float32,
            k7_tactics={b: bf_tactic(b, 4) for b in rows},
        ).prepare()
        self.rows = frozenset(rows)

    def serves(self, rows):
        return self.base.serves(rows)

    def run(self, x):
        rows = x.shape[0]
        if rows not in self.rows:
            return self.base.run(x)
        base, m, node = self.base, self.module, self.node
        main, side = torch.cuda.current_stream(), base.side
        split = node is not None and rows <= node.cap
        fork, published, done = self.events
        fork.record(main)
        with torch.cuda.stream(side):
            side.wait_event(fork)
            if split:
                node.publish(self.parity, x)
                published.record(side)
                partial = node.partial(self.parity, self.shard, rows)
                node.push(self.parity, partial, rows)
            else:
                shared = base._shared(x)
                shared.record_stream(main)
            done.record(side)
        if self.ordinal == 0:
            self.gp.count_rows(m.experts._padding_mask(rows))
        both = torch.empty(rows, EXPERTS + LATENT, device=x.device)
        logits = torch.empty(rows, EXPERTS, device=x.device)
        latent = x.new_empty(rows, LATENT)
        self.front.run(x, both)
        if split:
            main.wait_event(published)
        _split_front_kernel[(rows, triton.cdiv(EXPERTS + LATENT, 1024))](
            both, logits, latent, EXPERTS, LATENT, 1024, num_warps=4
        )
        bucket = self.gp.stage(
            logits, m.gate.e_score_correction_bias, latent, m.experts.eplb_state
        )
        routed = self.gp.api.run_bucket(
            self.gp.workspace,
            bucket,
            **self.weights,
            weight_cache=self.cache,
            num_tokens=rows,
            rms_weight=base.norm_weight,
            rms_eps=base.eps,
        )
        main.wait_event(done)
        if split:
            shared = node.gather(self.parity, torch.empty_like(x))
        return shared.addmm_(routed, base.up.t())


def supported(runtime) -> bool:
    """Whether every rank of the EP group can run the chain (collective)."""
    if not envs.VLLM_K31_DEP_GENPHASE:
        return False
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_ep_group

    from .dep import _mx_shared, dep_moe_supported
    from .hybrid import _gp_agree, _gp_scales_ready
    from .node_tp import _PER_RANK_STEPS

    pc = get_current_vllm_config().parallel_config
    eplb, world = pc.eplb_config, get_ep_group().world_size
    moes = [d.mlp for d in runtime.layers if d.is_moe_layer]
    ok = (
        world == 32
        and torch.cuda.get_device_capability(runtime.device) == (10, 3)
        and pc.enable_eplb
        and eplb.use_async
        and eplb.num_redundant_experts == 0
        and pc.expert_placement_strategy == "linear"
        and not pc.enable_elastic_ep
        and not pc.enable_fault_tolerance
        and not pc.use_ubatching
        and not any(os.environ.get(k, "0") not in ("", "0") for k in _PER_RANK_STEPS)
        and len(moes) % 2 == 0  # the node mailboxes alternate between two slots
        and all(
            dep_moe_supported(m)
            and _mx_shared(m)
            and m.experts.weight_format.name == "nvfp4"
            and m.moe_renormalize
            and m.routed_scaling_factor == 1.0
            and _gp_scales_ready(m.experts, EXPERTS // world)
            for m in moes
        )
    )
    agreed = _gp_agree(runtime, ok)
    if not agreed:
        logger.warning("VLLM_K31_DEP_GENPHASE: unsupported deployment, MegaMoE kept")
    return agreed


def install(runtime):
    """Wrap every DEP MoE provider in a DepGenPhaseMoe (collective). All allocations
    and compiles happen here, before EPLB registers the weights, KV sizing and CUDA
    graph capture."""
    from .hybrid import _gp_agree
    from .node_tp import _node_group

    rows = [b for b in runtime.wide if b <= RUNGS[-1]]
    genphase = DepGenPhase(runtime.device)
    group, member, p = _node_group()
    node = None
    if _gp_agree(runtime, p == 4):
        node = NodeShared(group, member, p, NODE_ROWS, runtime.device)
    moes = runtime.wide_moe
    for i, (idx, base) in enumerate(sorted(moes.items())):
        moes[idx] = DepGenPhaseMoe(base, genphase, node, i, rows)
    first = moes[min(moes)]
    genphase.compile(first.weights)
    if node is not None:
        node.prepare(first.shard, [b for b in rows if b <= NODE_ROWS])
    logger.info(
        "DEP decode GenPhase MoE: %d layers, rows %s, buckets %s, shared expert over "
        "the node up to %d rows",
        len(moes),
        rows,
        RUNGS,
        NODE_ROWS if node is not None else 0,
    )
