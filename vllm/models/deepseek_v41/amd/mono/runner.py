# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash mono decode layer: host side.

One `DSV41MonoLayer` a TP rank runs every mono layer of a decode step (M <= 48
rows): two persistent launches a layer (`layer`) from the layer's
inputs at the attention seam to its outputs at the next one -- the MoE's
reduced output, the residual after the FFN seam and that seam's mixes -- with
both TP all-reduces inside the kernels (symmetric peer memory). A layer whose
attention vLLM runs (`ffn`) takes one launch from its unreduced attention
output on. Every argument is a device pointer: the launches can be captured in a
HIP graph. The kernels move their mailbox epoch on themselves; every rank runs
the same launches, so the ranks' epochs agree.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from vllm.logger import init_logger
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .attention.front import FRONT_POINTS
from .attention.plan import HEAD_DIM, HIDDEN, KEYS, PLAIN_ROW, Q_RANK, WINDOW, Dims
from .common.arch import GFX942, k2_ctas
from .common.numa import numa_k
from .common.plan import BLOCKS, PAIR_BYTES
from .layer import (
    DUAL,
    DUAL_EXTRA,
    DUAL_TPS,
    EPOCH_WORDS,
    K2_POINTS,
    MAX_TOKENS,
    ZONE_ALIGN,
    MonoBuild,
    _dual_offs,
    _layout,
    build_mono_ffn,
    build_mono_k1,
    build_mono_k2,
    build_mono_k2k1,
    dense_err_offset,
    has_err_word,
    layout_end,
    peer_alloc_bytes,
    scratch_bytes,
    scratch_layout,
)
from .stages.dims import Dims as MoeDims
from .stages.moe_shape import EXPERTS, TOPK, max_shared_rows
from .weights942 import check_fold_bases, folded

__all__ = ["BLOCKS", "MAX_TOKENS", "AttnWeights", "DSV41MonoLayer", "MonoLayerWeights"]

logger = init_logger(__name__)

_LOG2E = 1.4426950408889634
HC = 4
MAX_ARG_BLOCKS = 1024

# FP4 groups (32 intermediate columns) an ug task takes, by TP size and step
# rows, for the target's runner (bit-exact either way). TP2's tuned builds need 2.
UG_GROUPS_DEFAULT = 2
UG_GROUPS_AT: dict[int, dict[int, int]] = {
    8: {12: 1},
}


def ug_groups_at(tp: int, rows: int) -> int:
    """The target runner's FP4 groups an ug task at step width `rows`."""
    if GFX942:
        return UG_GROUPS_DEFAULT
    return UG_GROUPS_AT.get(tp, {}).get(rows, UG_GROUPS_DEFAULT)


def _ensure_writable_flydsl_cache() -> None:
    """Aiter points FlyDSL at its bundled, read-only cache; new kernels need a
    writable one."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


def _check_tensors(owner, tag: str, want: dict) -> None:
    """Each named tensor of `owner` has the (shape, dtype) the kernels read,
    contiguous: their buffer loads are unbounded, so a mismatch would read
    garbage rather than fault."""
    for name, (shape, dtype) in want.items():
        t = getattr(owner, name)
        assert tuple(t.shape) == shape and t.dtype == dtype and t.is_contiguous(), (
            f"{tag} {name}: {tuple(t.shape)} {t.dtype}, want {shape} {dtype}"
        )


def _calibrate_numa(buf: torch.Tensor, n: int) -> None:
    """Writes into the word past the scratch layout (byte `n`) which copy parity
    of the dual zone (the 2 MiB page past it) is homed on I/O die 0: 0 = even
    8 KiB runs, 1 = odd (`layer.DUAL`, `common.ext_1`). Speed only: a wrong or
    failed probe (-> 0) leaves every value unchanged."""
    try:
        zone = (buf.data_ptr() + n + 64 + ZONE_ALIGN - 1) & ~(ZONE_ALIGN - 1)
        k = numa_k(buf, zone - buf.data_ptr())
    except Exception:  # noqa: BLE001
        k = 0
    buf[n : n + 4].view(torch.int32).fill_(k)


@dataclass(slots=True)
class AttnWeights:
    """One layer's attention tensors on this rank, in vLLM's loaded layout."""

    layer_id: int
    wqkv: torch.Tensor  # [1792, 5120] e4m3: [wq_a; wkv]
    wqkv_scale: torch.Tensor  # [56, 160] uint8 E8M0 (32 x 32 blocks)
    q_norm: torch.Tensor  # [1280] bf16
    kv_norm: torch.Tensor  # [512] bf16
    wq_b: torch.Tensor  # [H * 512, 1280] e4m3
    wq_b_scale: torch.Tensor  # [H * 16, 40] uint8
    wo_a: torch.Tensor  # [G * 1024, 4096] e4m3
    wo_a_scale: torch.Tensor  # [G * 32, 128] uint8
    wo_b: torch.Tensor  # [5120, G * 1024] e4m3
    wo_b_scale: torch.Tensor  # [160, G * 32] uint8
    attn_sink: torch.Tensor  # [>= H] f32
    cos_sin: torch.Tensor  # [positions, 64] f32 (the layer's rope table)
    ratio: int  # 0 / 1 / 2: the layer's compress ratio
    # a plain fp8 cache's per-tensor scales, [1] f32 each (vLLM's
    # `_flashinfer_fp8_*` buffers): the KV scale of both caches, q's scale and
    # its inverse (q's quant multiplier); None over fp8_ds_mla records
    kv_scale: torch.Tensor | None = None
    q_scale: torch.Tensor | None = None
    q_scale_inv: torch.Tensor | None = None

    def check(self, d: Dims) -> None:
        h, g = d.heads, d.groups
        # gfx942 reads its own copies (weights942.linear_copy): FNUZ bytes in
        # the same shapes, as every attention K is a multiple of 128.
        fp8 = torch.uint8 if GFX942 else torch.float8_e4m3fn
        want = {
            "wqkv": ((1792, HIDDEN), fp8),
            "wqkv_scale": ((56, HIDDEN // 32), torch.uint8),
            "wq_b": ((h * HEAD_DIM, 1280), fp8),
            "wq_b_scale": ((h * HEAD_DIM // 32, 40), torch.uint8),
            "wo_a": ((g * 1024, d.group_k), fp8),
            "wo_a_scale": ((g * 32, d.group_k // 32), torch.uint8),
            "wo_b": ((HIDDEN, g * 1024), fp8),
            "wo_b_scale": ((HIDDEN // 32, g * 32), torch.uint8),
        }
        _check_tensors(self, f"layer {self.layer_id}", want)
        assert self.cos_sin.dtype == torch.float32 and self.cos_sin.shape[-1] == 64
        scales = (self.kv_scale, self.q_scale, self.q_scale_inv)
        if any(t is not None for t in scales):
            _check_tensors(
                self,
                f"layer {self.layer_id}",
                {
                    n: ((1,), torch.float32)
                    for n in ("kv_scale", "q_scale", "q_scale_inv")
                },
            )


@dataclass(slots=True)
class MonoLayerWeights:
    """One layer's tensors on this rank, in vLLM's loaded layout (`attn`:
    None for a layer whose attention vLLM runs)."""

    attn: AttnWeights | None
    hc_attn_fn: torch.Tensor  # [24, 4 * 5120] f32
    hc_attn_scale: torch.Tensor  # [3] f32
    hc_attn_base: torch.Tensor  # [24] f32
    attn_norm: torch.Tensor  # [5120] bf16
    hc_ffn_fn: torch.Tensor
    hc_ffn_scale: torch.Tensor
    hc_ffn_base: torch.Tensor
    ffn_norm: torch.Tensor
    gate_w: torch.Tensor  # [384, 5120] bf16
    bias: torch.Tensor  # [384] f32 (e_score_correction_bias)
    w13: torch.Tensor  # [384, 2 inter, 2560] fp4x2, aiter (16, 16) shuffle
    w13_s: torch.Tensor  # its scales, aiter shuffle_scale order
    w2: torch.Tensor  # [384, 5120, inter / 2] fp4x2
    w2_s: torch.Tensor
    sgu: torch.Tensor  # shared gate_up [2 inter, 5120] e4m3, row-major
    sgu_s: torch.Tensor  # [2 inter / 32, 160] E8M0
    sw2: torch.Tensor  # shared down [5120, inter] e4m3
    sw2_s: torch.Tensor
    # gfx942: the fold bases of a folded w13 (`weights942.fold_copy`)
    w13_bases: torch.Tensor | None = None

    def check(self, tp: int, experts: int = EXPERTS) -> None:
        """The MoE's tensors: `experts` routed experts (384; the DSpark draft's
        128), TP-sharded intermediates (the routed one padded as the loader pads
        it), AITER's A8W4 layout, 32 x 32 E8M0 blocks for the shared expert."""
        d, fp4, e4m3, u8 = (
            MoeDims(tp),
            torch.float4_e2m1fn_x2,
            torch.float8_e4m3fn,
            torch.uint8,
        )
        want = {
            "gate_w": ((experts, HIDDEN), torch.bfloat16),
            "bias": ((experts,), torch.float32),
            "w13": ((experts, 2 * d.inter, HIDDEN // 2), fp4),
            "w13_s": ((experts * 2 * d.inter, HIDDEN // 32), u8),
            "w2": ((experts, HIDDEN, d.inter // 2), fp4),
            "w2_s": ((experts * HIDDEN, d.down_scale_cols), u8),
            "sgu": ((2 * d.sh_inter, HIDDEN), e4m3),
            "sgu_s": ((2 * d.sh_inter // 32, HIDDEN // 32), u8),
            "sw2": ((HIDDEN, d.sh_inter), e4m3),
            "sw2_s": ((HIDDEN // 32, d.sh_inter // 32), u8),
        }
        _check_tensors(self, "MoE", want)

    def check_942(self, tp: int, experts: int) -> None:
        """The MoE's tensors on gfx942, at TP4 or TP8, which are the copies that
        `weights942` makes. The routed experts have their real intermediate
        width without the loader's padding, as FP4 bytes in `fp4_tile_major`
        order and E8M0 codes a row each. A whole layer's folded w13
        (`weights942.folded`) has its fold bases right past its codes, where
        K2 reads them; no other layer has any. The shared expert is FNUZ
        bytes from `linear_copy`, with K padded to a multiple of 128.
        `experts` is 384 for the target layers and 128 for the DSpark draft
        layers."""
        d, u8 = MoeDims(tp), torch.uint8
        inter, kp = d.inter_real, -(-d.sh_inter // 128) * 128
        want = {
            "gate_w": ((experts, HIDDEN), torch.bfloat16),
            "bias": ((experts,), torch.float32),
            "w13": ((experts, 2 * inter, HIDDEN // 2), u8),
            "w13_s": ((experts, 2 * inter, HIDDEN // 32), u8),
            "w2": ((experts, HIDDEN, inter // 2), u8),
            "w2_s": ((experts, HIDDEN, inter // 32), u8),
            "sgu": ((2 * d.sh_inter, HIDDEN), u8),
            "sgu_s": ((2 * d.sh_inter // 32, HIDDEN // 32), u8),
            "sw2": ((HIDDEN, kp), u8),
            "sw2_s": ((HIDDEN // 32, kp // 32), u8),
        }
        # K2 reads the fold encoding; an FFN launch's layer keeps the plain copy
        if self.attn is not None and folded(inter):
            assert self.w13_bases is not None, "MoE w13: K2 reads the folded copy"
        else:
            assert self.w13_bases is None, "MoE w13: a folded copy, want the plain one"
        _check_tensors(self, "MoE", want)
        if self.w13_bases is not None:
            check_fold_bases(self.w13_s, self.w13_bases)


class DSV41MonoLayer:
    """The mono decode runner of one TP rank (`group`: its TP group, for the
    peer-memory handle exchange; a gloo / CPU group)."""

    def __init__(
        self,
        tp: int,
        rank: int,
        group,
        device: torch.device | str = "cuda",
        timeline: bool = False,
        experts: int = EXPERTS,
        topk: int = TOPK,
        ug_groups: int | None = None,
        swa_width: int = WINDOW,
        generic: bool = False,
        plain_fp8_kv: bool = False,
        merge_widths: tuple[int, ...] = (),
    ):
        _ensure_writable_flydsl_cache()
        from .common.peer_memory import MonoUnsupported, PeerBuffer, tp_agree

        self.tp, self.rank = tp, rank
        # A timeline runner builds K1 and K2 with clock stamps. Each CTA
        # writes its stamps into its own record of these buffers (100 MHz
        # ticks, except the two shader clock points of moe.TL_UG_POINTS), and
        # a profiling script reads them after a step.
        self.timeline = timeline
        self.tl1 = torch.zeros(BLOCKS, FRONT_POINTS, dtype=torch.int64, device=device)
        # a record a CTA of K2 (`arch.k2_ctas`)
        ctas = k2_ctas(tp)
        # K2's grid follows this rank's GPUs (`plan.one_cta_a_cu`: every one
        # it is given an MI300X), and the fast build's attention all-reduce
        # is its own: every rank has it or none. Ranks given the same GPUs
        # agree; this refuses a group whose ranks are given different ones.
        fast = ctas != BLOCKS
        if (
            GFX942
            and tp == 8
            and not (tp_agree(fast, group) or tp_agree(not fast, group))
        ):
            raise MonoUnsupported(
                "the TP ranks' GPUs differ: K2's one-CTA-a-CU build needs "
                "an MI300X on every rank or on none"
            )
        if ctas != BLOCKS:
            logger.info_once(
                "DSv4.1 mono decode: K2 on %d CTAs, one a CU (the gfx942 TP8 "
                "fast build)",
                ctas,
            )
        self.tl2 = torch.zeros(ctas, K2_POINTS, dtype=torch.int64, device=device)
        # The FFN launch uses K2's record layout from the seam point on, plus
        # its own start at point 0.
        self.tl3 = torch.zeros(BLOCKS, K2_POINTS, dtype=torch.int64, device=device)
        # the layers it runs: the target's (384 experts, top-6, 128-wide causal SWA
        # rows) or the DSpark draft's, which has a runner of its own
        # ``ug_groups``: fixed for every width (the draft's runner, tests), or
        # None for the table by width (``ug_groups_at``)
        self.experts, self.topk, self.ug_groups = experts, topk, ug_groups
        self.swa_width = swa_width
        self.generic = generic  # every build generic (``MonoBuild.generic``)
        # plain fp8 KV rows and fp8 q (``MonoBuild.plain_fp8_kv``): every layer of
        # a model has the same cache dtype
        assert not (plain_fp8_kv and GFX942), "plain fp8 KV needs gfx950"
        self.plain_fp8_kv = plain_fp8_kv
        self.d = Dims(tp)
        dev = self.device = torch.device(device)
        self._scratch: dict[tuple[int, bool, bool, int, int], torch.Tensor] = {}
        # [epoch, -, -, -, a mark per CTA, the MoE's counters]
        self.epoch = torch.zeros(EPOCH_WORDS, dtype=torch.int32, device=dev)
        # K1's rotated q, K2's input: bf16 rows, or with plain_fp8_kv e4m3 rows of
        # H x 512 bytes a token at the start of the same buffer
        self.q = torch.zeros(
            MAX_TOKENS, self.d.heads, HEAD_DIM, dtype=torch.bfloat16, device=dev
        )
        self.kt = torch.zeros(MAX_TOKENS * KEYS, dtype=torch.int32, device=dev)
        self.klen = torch.zeros(2 * MAX_TOKENS, dtype=torch.int32, device=dev)
        self._dummy = torch.zeros(4, dtype=torch.int32, device=dev)
        self._zero_rec = torch.zeros(1024, dtype=torch.uint8, device=dev)
        # the scales an fp8_ds_mla build is passed and does not read
        self._unit = torch.ones(1, dtype=torch.float32, device=dev)
        # the first layer's incoming pre-mix: stream 0 of the broadcast embedding
        self._first_pre = torch.zeros(MAX_TOKENS, HC, dtype=torch.float32, device=dev)
        self._first_pre[:, 0] = 1.0
        # an index source's K1 outputs, vLLM's indexer's inputs
        self.normed = torch.zeros(MAX_TOKENS, HIDDEN, dtype=torch.bfloat16, device=dev)
        self.qr = torch.zeros(MAX_TOKENS, Q_RANK, dtype=torch.bfloat16, device=dev)
        # the attention seam's outputs, K1 -> K2
        self.res_mid = torch.zeros(
            MAX_TOKENS, HC, HIDDEN, dtype=torch.bfloat16, device=dev
        )
        self.post_a = torch.zeros(MAX_TOKENS, HC, dtype=torch.float32, device=dev)
        self.comb_a = torch.zeros(MAX_TOKENS, HC, HC, dtype=torch.float32, device=dev)
        self.pre_a = torch.zeros(MAX_TOKENS, HC, dtype=torch.float32, device=dev)
        # an index source's in-K1 indexer projections (`stages.ixp`): flat
        # outputs, viewed [rows, kv rows] f32 / [rows, w rows] bf16 a layer
        self.ixp_kv_out = torch.zeros(
            MAX_TOKENS * 1024, dtype=torch.float32, device=dev
        )
        self.ixp_w_out = torch.zeros(MAX_TOKENS * 64, dtype=torch.bfloat16, device=dev)
        self._ixp_blocks: dict[tuple, torch.Tensor] = {}
        from .stages.ixp import mailbox_pairs

        self.ixp_mbox = torch.zeros(2 * mailbox_pairs(), dtype=torch.int32, device=dev)
        # the layer this runner launches first (`_check_waits`): the target's
        # layer 0, the DSpark draft's first layer
        self._first_layer: MonoLayerWeights | None = None
        self.merge_widths = frozenset(merge_widths)
        self._pending: dict | None = None
        self._arg_blocks: dict[tuple, torch.Tensor] = {}
        self._captured_blocks: set[tuple] = set()
        self._k1_sets = [self._k1_set()]
        self._out_sets: list[tuple[torch.Tensor, ...]] = []
        if self.merge_widths:
            self._k1_sets.append(self._k1_set(dev))
            self._out_sets = [self._new_outs(MAX_TOKENS, dev) for _ in range(2)]
        self.peer = PeerBuffer(peer_alloc_bytes(tp), group, rank, tp, dev)
        self.peer.bytes.zero_()
        self._qk_scale = (
            torch.tensor([HEAD_DIM**-0.5 * _LOG2E], dtype=torch.float32)
            .view(torch.int32)
            .item()
        )
        self._kernels: dict = {}
        self._qx_views: dict = {}
        self._builds: dict[tuple[int, int], MonoBuild] = {}

    def _k1_set(self, dev=None) -> dict:
        names: tuple[str, ...] = ("q", "kt", "klen", "res_mid", "post_a")
        names += ("comb_a", "pre_a", "normed", "qr")
        if dev is None:
            return {n: getattr(self, n) for n in names}
        return {n: torch.zeros_like(getattr(self, n)) for n in names}

    def ug_of(self, tokens: int) -> int:
        """The FP4 groups an ug task of step width `tokens`."""
        if self.ug_groups is not None:
            return self.ug_groups
        return ug_groups_at(self.tp, tokens)

    def merged_kernel(self, key: MonoBuild, nkey: MonoBuild):
        k = ("k2k1", key, nkey)
        if k not in self._kernels:
            self._kernels[k] = build_mono_k2k1(key, nkey)
        return self._kernels[k]

    def merges(self, tokens: int) -> bool:
        if GFX942 or tokens not in self.merge_widths:
            return False
        return self.build(tokens, 0).tuned_front

    @property
    def pending(self) -> bool:
        return self._pending is not None

    def _arg_block(self, values: tuple) -> torch.Tensor | None:
        blk = self._arg_blocks.get(values)
        capturing = torch.cuda.is_current_stream_capturing()
        if blk is None:
            if capturing:
                logger.warning_once(
                    "DSv4.1 mono decode: a merged launch's arguments were first "
                    "seen inside a CUDA graph capture; that boundary runs as "
                    "two launches in the graph."
                )
                return None
            if len(self._arg_blocks) >= MAX_ARG_BLOCKS:
                self._arg_blocks = {
                    k: v
                    for k, v in self._arg_blocks.items()
                    if k in self._captured_blocks
                }
            words = torch.tensor(values, dtype=torch.int64).pin_memory()
            blk = words.to(self.device, non_blocking=True)
            self._arg_blocks[values] = blk
        if capturing:
            self._captured_blocks.add(values)
        return blk

    def flush(self) -> None:
        pend, self._pending = self._pending, None
        if pend is not None:
            _run_compiled(pend["k2"], *pend["args"], torch.cuda.current_stream())

    def scratch(
        self,
        tokens: int,
        tuned: bool = False,
        front: bool = False,
        ug_groups: int | None = None,
        ctas: int = 0,
    ) -> torch.Tensor:
        """Step width `tokens`'s scratch: a width's layout has memory of its own
        (`layer.scratch_layout`), and so has a tuned build's. Allocated at the
        width's first step, which is eager: vLLM runs every graph's batch
        eagerly before capturing it. `ug_groups`: the build's FP4 groups an ug
        task (its layout's; default the width's). `ctas`: the build's
        (`MonoBuild.ctas`; default K2's)."""
        ug = self.ug_of(tokens) if ug_groups is None else ug_groups
        ctas = ctas or k2_ctas(self.tp)
        key = (tokens, tuned, front, ug, ctas)
        buf = self._scratch.get(key)
        if buf is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"DSv4.1 mono decode: step width {tokens} first reached inside "
                    "a CUDA graph capture"
                )
            n = scratch_bytes(
                tokens, self.tp, self.experts, self.topk, ug, tuned, front, ctas
            )
            buf = torch.zeros(n + DUAL_EXTRA, dtype=torch.uint8, device=self.device)
            _calibrate_numa(buf, n)
            self._scratch[key] = buf
        return buf

    def index_qx(
        self, tokens: int, b: MonoBuild, scratch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """An index source's MXFP8 qr as K1 wrote it: scratch views of the e4m3
        data [tokens, Q_RANK] and E8M0 scales [tokens, Q_RANK / 32] (QX8B)."""
        key = (tokens, b.tuned, b.tuned_front)
        views = self._qx_views.get(key)
        if views is None:
            lay = _layout(b)
            (o8, n8), (ob, nb) = lay["qx8"], lay["qx8b"]
            views = (
                scratch[o8 : o8 + n8].view(torch.float8_e4m3fn).view(tokens, Q_RANK),
                scratch[ob : ob + nb].view(tokens, Q_RANK // 32),
            )
            self._qx_views[key] = views
        return views

    def route_view(
        self, tokens: int, experts: int, topk: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The picks the MoE of the last `ffn` call made, read back out of
        scratch: `[tokens, topk]` int32 expert ids and `[tokens, topk]` f32
        weights, the weights already scaled by `SCALE / sum`.

        Which experts ran is a discrete choice, so no bound on the output can
        speak to it: one flipped expert of a top-6-of-384 moves a token far
        past any roundoff, and a test that only compared outputs would call
        that a numerical failure somewhere else. The decision has to be read.

        `stage_route` publishes it to the `route` region as mailbox pairs,
        `topk` ids then `topk` weights a token (`stages/moe.load_route` is the
        device-side reader). All `ROUTE_COPIES` copies carry the same values,
        one per CTA group to keep them off each other's lines, so copy 0 is
        the whole answer. Returned as copies rather than views: on the dual
        path the words are interleaved across the zone, so there is no
        contiguous view to hand back, and a snapshot means both paths behave
        the same way when the next launch overwrites the region."""
        # The FFN launch always reads the *target's* layout, with the default
        # routing and FP4 groups, even for a draft layer whose own build says
        # otherwise (`layer.run_ffn`). Mirrored here rather than derived from
        # the build, or the offsets would disagree for a draft layer.
        # `ctas=BLOCKS` on both, matching the FFN launch's own
        # `scratch(M, ug_groups=2, ctas=BLOCKS)`. Scratch is keyed on `ctas`
        # and the default is `k2_ctas(tp)`, which is `FAST_CTAS` on a gfx942
        # TP8 group: leaving it off there would hand back a second, freshly
        # zeroed buffer instead of the one the launch wrote.
        layout = scratch_layout(tokens, self.tp, ctas=BLOCKS)
        off, region_bytes = layout["route"]
        # The addressing uses the layer's real topk (`stage_route`), while the
        # region above was sized with the default one, so a draft layer reads
        # a prefix of a region sized for the target.
        pairs = tokens * 2 * topk
        assert pairs * PAIR_BYTES <= region_bytes, (tokens, topk, region_bytes)
        scratch = self.scratch(tokens, ug_groups=2, ctas=BLOCKS)
        words = scratch.view(torch.int32)

        # `run_ffn` calls `_enable_dual` under this test, and `_enable_dual`
        # then returns without doing anything when the regions do not fit one
        # page's copies. Both halves are live at TP4 on CDNA4: the dual regions
        # together grow about 128 KiB a token, so they fit the 1 MiB budget
        # through an 8-token step and not past it.
        build = self.ffn_build(tokens, experts, topk)
        if DUAL and build.tuned_seam and self.tp in DUAL_TPS:
            offs = _dual_offs(layout)
        else:
            offs = None
        if offs is None:
            # Plain: pair i is words [2i, 2i + 1], value then tag.
            value = words[off // 4 : off // 4 + 2 * pairs : 2]
        else:
            # Dual: logical byte x of the zone lives at
            # `(x >> 13) * 16 KiB + copy * 8 KiB + x % 8 KiB` (`sync._didx`),
            # so the region's words are broken across the 8 KiB runs and have
            # to be gathered. Copy 0 either way: a put writes both copies the
            # same, and which one is near is a property of the reading CTA,
            # not of the data.
            base = scratch.data_ptr()
            zone = (base + layout_end(layout) + 64 + ZONE_ALIGN - 1) & -ZONE_ALIGN
            x = offs["route"] + PAIR_BYTES * torch.arange(
                pairs, dtype=torch.int64, device=scratch.device
            )
            index = ((x >> 13) << 12) + ((x & 8191) >> 2)
            value = words[(zone - base) // 4 + index]
        value = value.reshape(tokens, 2 * topk)
        return value[:, :topk].clone(), value[:, topk:].clone().view(torch.float32)

    def _ixp_block(self, w_kv, w_w) -> torch.Tensor:
        """The device block of `stages.ixp`'s four pointers (allocated at the
        layer's first, eager step: vLLM runs every graph's batch eagerly first)."""
        key = (0 if w_kv is None else w_kv.data_ptr(), w_w.data_ptr())
        blk = self._ixp_blocks.get(key)
        if blk is None:
            assert not torch.cuda.is_current_stream_capturing()
            for w in (w_kv, w_w):
                assert w is None or (
                    w.dtype == torch.bfloat16
                    and w.is_contiguous()
                    and w.shape[1] == HIDDEN
                )
            assert w_w.shape[0] <= 64 and (w_kv is None or w_kv.shape[0] <= 1024)
            words = torch.tensor(
                [
                    key[0],
                    key[1],
                    self.ixp_kv_out.data_ptr(),
                    self.ixp_w_out.data_ptr(),
                    self.ixp_mbox.data_ptr(),
                    self.err_word().data_ptr(),
                ],
                dtype=torch.int64,
            )
            blk = words.to(self.device)
            self._ixp_blocks[key] = blk
        return blk

    def err_word(self) -> torch.Tensor:
        """This rank's sticky error word ([1] int32 in its peer buffer, TP4 /
        TP8 on gfx950, `layer.has_err_word`): set by a tag-free wait
        (`common.sync.dense_poll`) or K1's index projections' part wait
        (`stages.ixp`) that gave up."""
        assert has_err_word(self.tp) and self.peer.bytes is not None, self.tp
        off = dense_err_offset(self.tp)
        return self.peer.bytes[off : off + 4].view(torch.int32)

    def _check_waits(self, w: MonoLayerWeights) -> None:
        """Once a step, at this runner's first layer (the DSpark draft's runner
        has its own peer buffer and layer ids): a bounded wait that gave up
        fails the step instead of passing stale words on."""
        if not has_err_word(self.tp):
            return
        if self._first_layer is None:
            self._first_layer = w
        if w is self._first_layer:
            torch._assert_async(self.err_word()[0] == 0)

    def ixp_outs(self, M: int, kv_rows: int, w_rows: int):
        """K1's indexer projections of an index source: kv_score [M, kv_rows]
        f32 (None without a compressor) and the weights [M, w_rows] bf16."""
        kv = self.ixp_kv_out[: M * kv_rows].view(M, kv_rows) if kv_rows else None
        return kv, self.ixp_w_out[: M * w_rows].view(M, w_rows)

    def first_pre_mix(self, tokens: int) -> torch.Tensor:
        return self._first_pre[:tokens]

    def supports(self, tokens: int) -> bool:
        """Whether a launch of this width builds on this rank.

        Not `MAX_TOKENS` alone: the shared stage places one unit a CTA, which
        on gfx942 at TP4 runs out at 42 rows (`max_shared_rows`). The
        dispatcher above already caps there (`mono_decode.MAX_ROWS_GFX942`),
        so this narrows nothing it asks for; it is here so the predicate
        answers for the kernel rather than for the buffer sizes."""
        return 1 <= tokens <= self.max_tokens

    @property
    def max_tokens(self) -> int:
        """The widest launch this rank builds."""
        return min(MAX_TOKENS, max_shared_rows(self.tp))

    def build(self, tokens: int, ratio: int) -> MonoBuild:
        key = (tokens, ratio)
        if key not in self._builds:
            self._builds[key] = MonoBuild(
                tokens,
                self.tp,
                ratio,
                experts=self.experts,
                topk=self.topk,
                ug_groups=self.ug_of(tokens),
                swa_width=self.swa_width,
                generic=self.generic,
                plain_fp8_kv=self.plain_fp8_kv,
            )
        return self._builds[key]

    def kernels(
        self,
        tokens: int,
        ratio: int,
        fold: bool = True,
        index: bool = False,
        ixp: tuple[int, int] = (0, 0),
    ):
        key = (tokens, ratio, fold, index, ixp)
        if key not in self._kernels:
            b = MonoBuild(
                tokens,
                self.tp,
                ratio,
                timeline=self.timeline,
                fold=fold,
                index=index,
                experts=self.experts,
                topk=self.topk,
                ug_groups=self.ug_of(tokens),
                swa_width=self.swa_width,
                generic=self.generic,
                plain_fp8_kv=self.plain_fp8_kv,
                ixp_kv=ixp[0],
                ixp_w=ixp[1],
            )
            # On gfx942, keylist.launch writes an index source's keys between
            # vLLM's indexer and K2 (forward), so its K2 is the one without
            # the key-table build.
            k2 = replace(b, index=False) if GFX942 else b
            self._kernels[key] = (build_mono_k1(b), build_mono_k2(k2), b)
        return self._kernels[key]

    def ffn_build(self, tokens: int, experts: int, topk: int) -> MonoBuild:
        """The FFN launch's build key. Shared with `route_view`, which has to
        agree with the kernel about where the route region landed."""
        return MonoBuild(
            tokens,
            self.tp,
            0,
            timeline=self.timeline,
            experts=experts,
            topk=topk,
            generic=self.generic,
            ffn=True,
        )

    def ffn_kernel(self, tokens: int, experts: int, topk: int):
        key = (tokens, "ffn", experts, topk)
        if key not in self._kernels:
            self._kernels[key] = build_mono_ffn(self.ffn_build(tokens, experts, topk))
        return self._kernels[key]

    @staticmethod
    def _outs(M: int, residual: torch.Tensor) -> tuple:
        dev = residual.device
        return (
            torch.empty(M, HIDDEN, dtype=torch.bfloat16, device=dev),
            torch.empty_like(residual),
            torch.empty(M, HC, 1, dtype=torch.float32, device=dev),
            torch.empty(M, HC, HC, dtype=torch.float32, device=dev),
            torch.empty(M, HC, dtype=torch.float32, device=dev),
        )

    @staticmethod
    def _new_outs(M: int, dev: torch.device) -> tuple[torch.Tensor, ...]:
        return (
            torch.zeros(M, HIDDEN, dtype=torch.bfloat16, device=dev),
            torch.zeros(M, HC, HIDDEN, dtype=torch.bfloat16, device=dev),
            torch.zeros(M, HC, 1, dtype=torch.float32, device=dev),
            torch.zeros(M, HC, HC, dtype=torch.float32, device=dev),
            torch.zeros(M, HC, dtype=torch.float32, device=dev),
        )

    def _layer_outs(self, M: int, par: int) -> tuple[torch.Tensor, ...]:
        return tuple(t[:M] for t in self._out_sets[par])

    def forward(
        self,
        w: MonoLayerWeights,
        x: torch.Tensor,  # [M, 5120] bf16: the previous FFN output (reduced)
        residual: torch.Tensor,  # [M, 4, 5120] bf16
        post_mix: torch.Tensor,  # [M, 4, 1] f32
        res_mix: torch.Tensor,  # [M, 4, 4] f32
        pre_mix: torch.Tensor,  # [M, 4] f32
        positions: torch.Tensor,  # [M] int64
        slot_mapping: torch.Tensor,  # [M] int64
        swa_cache: torch.Tensor,  # [blocks, block, 584] uint8 (plain: 512)
        swa_indices: torch.Tensor,  # [>= M, 1, 128] int32
        swa_lens: torch.Tensor,  # [>= M] int32
        token_to_req: torch.Tensor,  # [>= M] int32
        topk_indices: torch.Tensor | None = None,
        comp_cache: torch.Tensor | None = None,
        comp_block_table: torch.Tensor | None = None,
        outs: tuple | None = None,
        fold: bool = True,
        select: Callable[..., None] | None = None,
        defer: bool = False,
        ixp: tuple | None = None,
    ):
        """-> (out, residual, post_mix, res_mix, pre_mix): the layer's outputs
        (`outs`: buffers to write them into). `select(normed, qr, qx)`: an index
        source's top-k selection into `topk_indices`, run between the
        kernels on K1's normed input and qr (`qx`: its MXFP8 form, `index_qx`)."""
        M = x.shape[0]
        assert self.supports(M), M
        a = w.attn
        assert a is not None
        self._check_waits(w)
        merges = self.merges(M)
        assert not defer or merges
        par = a.layer_id & 1 if merges else 0
        kb = self._k1_sets[par]
        ratio = a.ratio
        index = select is not None
        assert not index or ratio
        # ixp: (kv_score weight or None, weights_proj weight): the index
        # source's indexer projections in K1 -> `ixp_outs(M, b)`
        ixk = (0, 0)
        ixblk = 0
        if ixp is not None:
            assert index and self.plain_fp8_kv and not GFX942
            w_kv, w_w = ixp
            kv_rows = 0 if w_kv is None else w_kv.shape[0]
            ixk = (kv_rows, w_w.shape[0])
            ixblk = self._ixp_block(w_kv, w_w).data_ptr()
        k1, k2, b = self.kernels(M, ratio, fold, index, ixk)
        scratch = self.scratch(M, b.tuned, b.tuned_front)
        st = torch.cuda.current_stream()
        if outs is None:
            outs = self._layer_outs(M, par) if merges else self._outs(M, residual)
        out, res_out, post_out, comb_out, pre_out = outs
        for t_ in (x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping):
            assert t_.is_contiguous()
        assert positions.dtype == slot_mapping.dtype == torch.int64
        assert swa_indices.dtype == swa_lens.dtype == token_to_req.dtype == torch.int32
        assert (
            swa_indices.stride(0) == self.swa_width and swa_cache.dtype == torch.uint8
        )
        rec = PLAIN_ROW if self.plain_fp8_kv else 584
        assert swa_cache.shape[-1] == rec and swa_cache.stride(1) == rec
        swa_block = swa_cache.shape[1]
        if self.plain_fp8_kv:
            assert a.kv_scale is not None and a.q_scale is not None
            assert a.q_scale_inv is not None
            kv_scale, q_scale, q_scale_inv = a.kv_scale, a.q_scale, a.q_scale_inv
        else:
            kv_scale = q_scale = q_scale_inv = self._unit
        if ratio:
            assert topk_indices is not None and comp_cache is not None
            assert comp_block_table is not None
            assert topk_indices.dtype == torch.int32 and topk_indices.stride(0) == 512
            assert comp_cache.dtype == torch.uint8 and comp_cache.stride(1) == rec
            assert comp_block_table.dtype == torch.int32
            comp, comp_stride, comp_block = (
                comp_cache,
                comp_cache.stride(0),
                comp_cache.shape[1],
            )
            bt, bt_stride, topk = (
                comp_block_table,
                comp_block_table.stride(0),
                topk_indices,
            )
        else:
            comp, comp_stride, comp_block = self._dummy, 0, 1
            bt, bt_stride, topk = self._dummy, 0, self._dummy
        k1_own = (
            w.hc_attn_fn.data_ptr(),
            w.hc_attn_scale.data_ptr(),
            w.hc_attn_base.data_ptr(),
            w.attn_norm.data_ptr(),
            kb["res_mid"].data_ptr(),
            kb["post_a"].data_ptr(),
            kb["comb_a"].data_ptr(),
            kb["pre_a"].data_ptr(),
            a.wqkv.data_ptr(),
            a.wqkv_scale.data_ptr(),
            a.q_norm.data_ptr(),
            a.kv_norm.data_ptr(),
            a.wq_b.data_ptr(),
            a.wq_b_scale.data_ptr(),
            a.cos_sin.data_ptr(),
            positions.data_ptr(),
            slot_mapping.data_ptr(),
            swa_cache.data_ptr(),
            swa_cache.stride(0),
            swa_block,
            kb["q"].data_ptr(),
            swa_indices.data_ptr(),
            swa_lens.data_ptr(),
            comp_block,
            bt.data_ptr(),
            bt_stride,
            topk.data_ptr(),
            token_to_req.data_ptr(),
            kb["kt"].data_ptr(),
            kb["klen"].data_ptr(),
            kb["normed"].data_ptr(),
            kb["qr"].data_ptr(),
            kv_scale.data_ptr(),
            q_scale_inv.data_ptr(),
            ixblk,
            self.tl1.data_ptr() if self.timeline else 0,
        )
        pend, self._pending = self._pending, None
        ins = [t_.data_ptr() for t_ in (x, residual, post_mix, res_mix, pre_mix)]
        blk = None
        if (
            pend is not None
            and fold
            and merges
            and (pend["M"], pend["ins"]) == (M, ins)
        ):
            blk = self._arg_block(
                k1_own
                + tuple(ins[1:2] + ins[0:1] + ins[2:])
                + (scratch.data_ptr(), self.peer.local)
            )
        if pend is not None and blk is None:
            self._pending = pend
            self.flush()
            pend = None
        if pend is not None:
            assert blk is not None
            _run_compiled(
                self.merged_kernel(pend["key"], b), *pend["args"], blk.data_ptr(), st
            )
        else:
            _run_compiled(
                k1,
                residual.data_ptr(),
                x.data_ptr(),
                post_mix.data_ptr(),
                res_mix.data_ptr(),
                pre_mix.data_ptr(),
                *k1_own[:-1],  # all but the timeline
                scratch.data_ptr(),
                self.epoch.data_ptr(),
                self.tl1.data_ptr() if self.timeline else 0,
                st,
            )
        if select is not None:
            select(
                kb["normed"][:M],
                kb["qr"][:M],
                None if GFX942 else self.index_qx(M, b, scratch),
            )
            if GFX942:
                # K1 of an index source writes no keys. The gfx942 K2 has no
                # key-table build, so the keys of the top-k that select just
                # wrote are listed here, as K1's stage_kt lists them.
                from .keylist import launch as keylist_launch

                keylist_launch(
                    kb["kt"],
                    kb["klen"],
                    slot_mapping,
                    positions,
                    swa_indices,
                    swa_lens,
                    token_to_req,
                    ratio,
                    topk=topk,
                    comp_block_table=bt,
                    comp_block=comp_block,
                )
        k2_args = (
            kb["q"].data_ptr(),
            swa_cache.data_ptr(),
            swa_cache.stride(0),
            swa_block,
            comp.data_ptr(),
            comp_stride,
            comp_block,
            kb["kt"].data_ptr(),
            kb["klen"].data_ptr(),
            slot_mapping.data_ptr(),
            swa_indices.data_ptr(),
            swa_lens.data_ptr(),
            token_to_req.data_ptr(),
            topk.data_ptr(),
            bt.data_ptr(),
            bt_stride,
            positions.data_ptr(),
            a.attn_sink.data_ptr(),
            self._qk_scale,
            kv_scale.data_ptr(),
            q_scale.data_ptr(),
            a.cos_sin.data_ptr(),
            a.wo_a.data_ptr(),
            a.wo_a_scale.data_ptr(),
            a.wo_b.data_ptr(),
            a.wo_b_scale.data_ptr(),
            self._zero_rec.data_ptr(),
            kb["res_mid"].data_ptr(),
            kb["post_a"].data_ptr(),
            kb["comb_a"].data_ptr(),
            kb["pre_a"].data_ptr(),
            w.hc_ffn_fn.data_ptr(),
            w.hc_ffn_scale.data_ptr(),
            w.hc_ffn_base.data_ptr(),
            w.ffn_norm.data_ptr(),
            res_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            pre_out.data_ptr(),
            w.gate_w.data_ptr(),
            w.bias.data_ptr(),
            w.w13.data_ptr(),
            w.w13_s.data_ptr(),
            w.w2.data_ptr(),
            w.w2_s.data_ptr(),
            w.sgu.data_ptr(),
            w.sgu_s.data_ptr(),
            w.sw2.data_ptr(),
            w.sw2_s.data_ptr(),
            out.data_ptr(),
            scratch.data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            self.tl2.data_ptr() if self.timeline else 0,
        )
        if defer:
            outp = [t_.data_ptr() for t_ in (out, res_out, post_out, comb_out, pre_out)]
            self._pending = {"k2": k2, "key": b, "M": M, "args": k2_args, "ins": outp}
        else:
            _run_compiled(k2, *k2_args, st)
        return outs

    def ffn(
        self,
        w: MonoLayerWeights,
        part: torch.Tensor,  # [M, 5120] bf16: this rank's unreduced wo_b output
        residual: torch.Tensor,  # [M, 4, 5120] bf16, after the attention seam
        post_mix: torch.Tensor,  # [M, 4, 1] f32, the attention seam's
        res_mix: torch.Tensor,  # [M, 4, 4] f32
        pre_mix: torch.Tensor,  # [M, 4] f32
        outs: tuple | None = None,
        topk: int = 6,
    ):
        """-> (out, residual, post_mix, res_mix, pre_mix) of a layer whose
        attention vLLM ran: the attention's TP reduce, the FFN seam, the MoE and
        its all-reduce in one launch. The routed expert count is the gate
        weight's row count, and `topk` is the layer's picks a token: 384 / 6
        for the target, 128 / 3 for a DSpark draft layer."""
        M = part.shape[0]
        assert self.supports(M), M
        self.flush()
        self._check_waits(w)
        for t_ in (part, residual, post_mix, res_mix, pre_mix):
            assert t_.is_contiguous()
        assert part.dtype == residual.dtype == torch.bfloat16
        if outs is None:
            outs = self._outs(M, residual)
        out, res_out, post_out, comb_out, pre_out = outs
        _run_compiled(
            self.ffn_kernel(M, w.gate_w.shape[0], topk),
            part.data_ptr(),
            residual.data_ptr(),
            post_mix.data_ptr(),
            res_mix.data_ptr(),
            pre_mix.data_ptr(),
            w.hc_ffn_fn.data_ptr(),
            w.hc_ffn_scale.data_ptr(),
            w.hc_ffn_base.data_ptr(),
            w.ffn_norm.data_ptr(),
            res_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            pre_out.data_ptr(),
            w.gate_w.data_ptr(),
            w.bias.data_ptr(),
            w.w13.data_ptr(),
            w.w13_s.data_ptr(),
            w.w2.data_ptr(),
            w.w2_s.data_ptr(),
            w.sgu.data_ptr(),
            w.sgu_s.data_ptr(),
            w.sw2.data_ptr(),
            w.sw2_s.data_ptr(),
            out.data_ptr(),
            self.scratch(M, ug_groups=2, ctas=BLOCKS).data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            self.tl3.data_ptr() if self.timeline else 0,
            torch.cuda.current_stream(),
        )
        return outs
