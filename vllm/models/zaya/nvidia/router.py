# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA MLP router and its fused top-1 router tail."""

import functools
import importlib.util
import os
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.zaya.configuration_zaya import ZayaConfig

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from .common import _LAUNCH_PDL, _PDL
from .megamoe import (
    MEGAMOE_MIN_TOKENS,
    MEGAMOE_PREFETCH_PROGRAM_BYTES,
    _megamoe_layer,
    _megamoe_prefetch_chunk,
)
from .routing import _new_routing

# The ROCm paths (vllm/models/zaya/amd); checked once, not per layer per step
_IS_ROCM = current_platform.is_rocm()
_HAS_CUTEDSL_ROUTER = (
    not _IS_ROCM
    and current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and importlib.util.find_spec("cutlass") is not None
    and importlib.util.find_spec("cutlass.cute") is not None
)


def _cutedsl_router_enabled() -> bool:
    if not _HAS_CUTEDSL_ROUTER:
        return False
    env = os.environ.get("ZAYA_CUTEDSL_ROUTER")
    if env is not None:
        return env not in ("0", "false", "False", "no")
    return True


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))


@triton.jit
def _router_tail_prefetch(base, line, active):
    """L2 prefetch of the 128-byte lines `line` of `base` where `active`
    (predicated, so idle lanes do not all hit one line)."""
    ptrs = base.to(tl.pointer_type(tl.int8)) + line.to(tl.int64) * 128
    tl.inline_asm_elementwise(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $2, 0;\n\t"
        "@p prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;\n\t}",
        "=r,l,r",
        [ptrs, active.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _bulk_prefetch_chunks(base, num_bytes, chunk, CHUNK: tl.constexpr):
    """`cp.async.bulk.prefetch.L2` of the `CHUNK`-byte chunks `chunk` of the
    `num_bytes` (a multiple of 16) at `base`; chunks outside them issue none.
    The fill completes in the background: nothing returns to the SM."""
    offs = chunk.to(tl.int64) * CHUNK
    size = tl.minimum(tl.maximum(num_bytes - offs, 0), CHUNK)
    size = tl.where(chunk >= 0, size, 0).to(tl.int32)
    offs = tl.maximum(offs, 0)
    ptrs = base.to(tl.pointer_type(tl.int8)) + offs
    tl.inline_asm_elementwise(
        "{\n\t.reg .pred p;\n\tsetp.gt.s32 p, $2, 0;\n\t"
        "@p cp.async.bulk.prefetch.L2.global [$1], $2;\n\tmov.u32 $0, 0;\n\t}",
        "=r,l,r",
        [ptrs, size],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _router_tail_kernel(
    hidden_ptr,
    states_ptr,
    states_scale_ptr,
    norm_ptr,
    fc1_w_ptr,
    fc1_b_ptr,
    fc2_w_ptr,
    fc2_b_ptr,
    out_w_ptr,
    bias_ptr,
    routing_ptr,
    router_hidden_ptr,
    num_tokens,
    eps,
    num_row_programs,
    R: tl.constexpr,
    CLASSES: tl.constexpr,
    CLASSES_PAD: tl.constexpr,
    USE_EDA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_PDL: tl.constexpr,
    TILES: tl.constexpr = 1,
    PREFETCH_LINES: tl.constexpr = 0,
    moe_w_ptr=None,
    moe_w_bytes=0,
    moe_w_part_stride=0,
    MOE_W_PARTS: tl.constexpr = 1,
    moe_s_ptr=None,
    moe_s_bytes=0,
    moe_first_program=0,
    num_moe_programs=1,
    MOE_CHUNK: tl.constexpr = 0,
    MOE_LANES: tl.constexpr = 32,
    MOE_ITERS: tl.constexpr = 0,
    topk_idx_ptr=None,
    topk_weights_ptr=None,
    is_padding_ptr=None,
    STAGE_TOPK: tl.constexpr = False,
    IDX_STRIDE: tl.constexpr = 1,
    W_STRIDE: tl.constexpr = 1,
    PAD_STRIDE: tl.constexpr = 1,
    PAD_EXPERT_ID: tl.constexpr = -1,
):
    """Router MLP after `down_proj` and top-1 selection, `BLOCK_M` tokens at once.

    Row program p runs tiles p, p + num_row_programs, ... (`TILES` of them)
    with fc1 and out_proj loaded once. Programs from `num_row_programs` on
    only L2-prefetch `PREFETCH_LINES` 128-byte lines each of the router
    weights, so that many SMs fetch them while the few row programs of a
    small batch wait on their own loads. Each tile's math is unchanged.

    With `MOE_ITERS`, programs from `moe_first_program` on bulk-prefetch the
    MegaMoE weights at `moe_w_ptr` and scales at `moe_s_ptr` into L2 instead,
    `MOE_CHUNK` bytes per lane: `MOE_W_PARTS` parts of `moe_w_bytes` weights,
    `moe_w_part_stride` elements apart. With `STAGE_TOPK`, the row programs also write
    the expert ids (int64, -1 on `is_padding` rows) and weights (0 there) into
    MegaMoE's input buffer, as `prepare_megamoe_inputs` does from `routing`.
    None of these programs wait on the previous kernel."""
    pid = tl.program_id(0)
    if USE_PDL:
        # Let the next kernel launch now: it loads its static weights, then
        # waits (gdc_wait) for this whole grid before reading our outputs
        tl.extra.cuda.gdc_launch_dependents()
    if MOE_ITERS > 0 and pid >= moe_first_program:
        lane = tl.arange(0, MOE_LANES)
        w_chunks = tl.cdiv(moe_w_bytes, MOE_CHUNK)
        for i in tl.static_range(MOE_ITERS):
            chunk = ((pid - moe_first_program) + i * num_moe_programs) * MOE_LANES
            chunk += lane
            for part in tl.static_range(MOE_W_PARTS):
                _bulk_prefetch_chunks(
                    moe_w_ptr + part * moe_w_part_stride,
                    moe_w_bytes,
                    chunk - part * w_chunks,
                    MOE_CHUNK,
                )
            _bulk_prefetch_chunks(
                moe_s_ptr, moe_s_bytes, chunk - MOE_W_PARTS * w_chunks, MOE_CHUNK
            )
    elif PREFETCH_LINES > 0 and pid >= num_row_programs:
        line = (pid - num_row_programs) * PREFETCH_LINES + tl.arange(0, PREFETCH_LINES)
        # 16-bit weights: the fused top-1 path is not taken for float32
        w_lines = R * R * 2 // 128
        _router_tail_prefetch(fc1_w_ptr, line, line < w_lines)
        _router_tail_prefetch(fc2_w_ptr, line, line < w_lines)
        _router_tail_prefetch(out_w_ptr, line, line < CLASSES * R * 2 // 128)
    else:
        r = tl.arange(0, R)
        c = tl.arange(0, CLASSES_PAD)
        # nn.Linear weights are [out, in]: read them transposed
        w_offs = r[:, None] + r[None, :] * R
        fc1_w = tl.load(fc1_w_ptr + w_offs)
        w_out = tl.load(
            out_w_ptr + r[:, None] + c[None, :] * R,
            mask=(c < CLASSES)[None, :],
            other=0.0,
        )
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        for t in tl.static_range(TILES):
            m = (pid + t * num_row_programs) * BLOCK_M + tl.arange(0, BLOCK_M)
            mask = (m < num_tokens)[:, None]
            offs = m.to(tl.int64)[:, None] * R + r[None, :]
            x = tl.load(hidden_ptr + offs, mask=mask, other=0.0)
            dtype = x.dtype
            x = x.to(tl.float32)
            if USE_EDA:
                states = tl.load(states_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                x += states * tl.load(states_scale_ptr + r).to(tl.float32)[None, :]
            tl.store(router_hidden_ptr + offs, x.to(dtype), mask=mask)

            inv = tl.rsqrt(tl.sum(x * x, 1) / R + eps)
            x = x * inv[:, None] * tl.load(norm_ptr + r).to(tl.float32)[None, :]

            h = tl.dot(x.to(dtype), fc1_w)
            h = _gelu(h + tl.load(fc1_b_ptr + r).to(tl.float32)[None, :])
            h = tl.dot(h.to(dtype), tl.load(fc2_w_ptr + w_offs))
            h = _gelu(h + tl.load(fc2_b_ptr + r).to(tl.float32)[None, :])
            logits = tl.dot(h.to(dtype), w_out)
            logits = tl.where((c < CLASSES)[None, :], logits, float("-inf"))
            e = tl.exp(logits - tl.max(logits, 1)[:, None])
            probs = e / tl.sum(e, 1)[:, None]
            biased = probs + tl.load(bias_ptr + c, mask=c < CLASSES, other=0.0)[None, :]
            biased = tl.where((c < CLASSES)[None, :], biased, float("-inf"))
            # Clamped: padding rows of a captured batch may hold NaNs
            index = tl.minimum(tl.argmax(biased, 1), CLASSES - 1)
            weight = tl.sum(tl.where(c[None, :] == index[:, None], probs, 0.0), 1)
            # The extra last class skips the experts
            skip = index == CLASSES - 1
            weight = tl.where(skip, 0.0, weight)
            index = tl.where(skip, 0, index)
            # Column-major [num_tokens, 2]: weights, then expert ids as int32 bits
            tl.store(routing_ptr + m, weight, mask=m < num_tokens)
            ids = index.to(tl.int32).to(tl.float32, bitcast=True)
            tl.store(routing_ptr + num_tokens + m, ids, mask=m < num_tokens)
            if STAGE_TOPK:
                staged_ids = index.to(tl.int32).to(topk_idx_ptr.dtype.element_ty)  # ty: ignore[missing-union-attribute]
                if PAD_EXPERT_ID >= CLASSES - 1:
                    staged_ids = tl.where(skip, PAD_EXPERT_ID, staged_ids)
                if is_padding_ptr is not None:
                    pad = tl.load(
                        is_padding_ptr + m * PAD_STRIDE,
                        mask=m < num_tokens,
                        other=True,
                    )
                    staged_ids = tl.where(pad, PAD_EXPERT_ID, staged_ids)
                    weight = tl.where(pad, 0.0, weight)
                tl.store(topk_idx_ptr + m * IDX_STRIDE, staged_ids, mask=m < num_tokens)
                tl.store(
                    topk_weights_ptr + m * W_STRIDE,
                    weight.to(topk_weights_ptr.dtype.element_ty),  # ty: ignore[missing-union-attribute]
                    mask=m < num_tokens,
                )


class ZayaRouterMLP(nn.Module):
    def __init__(self, config: ZayaConfig, num_classes: int, prefix: str):
        super().__init__()
        size = config.router_hidden_size
        self.norm = RMSNorm(size, eps=config.rms_norm_eps)
        self.fc1 = ReplicatedLinear(
            size, size, return_bias=False, prefix=f"{prefix}.fc1"
        )
        self.fc2 = ReplicatedLinear(
            size, size, return_bias=False, prefix=f"{prefix}.fc2"
        )
        self.out_proj = ReplicatedLinear(
            size,
            num_classes,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.out_proj",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = F.gelu(self.fc1(self.norm(hidden_states)))
        return self.out_proj(F.gelu(self.fc2(hidden_states)))


class ZayaRouter(nn.Module):
    """Picks an expert per token; an extra "skip" class bypasses the experts."""

    def __init__(self, config: ZayaConfig, layer_idx: int, prefix: str):
        super().__init__()
        # The block's `ZayaHipMoE` (gfx950), which may run this router's head
        # in its experts' first launch (`ZayaHipMoE.defers_router_head`)
        self.head_layer = ""
        self.skip_id = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.down_proj = ReplicatedLinear(
            config.hidden_size,
            config.router_hidden_size,
            return_bias=False,
            prefix=f"{prefix}.down_proj",
        )
        self.use_eda = layer_idx != 0
        if self.use_eda:
            self.router_states_scale = nn.Parameter(
                torch.ones(config.router_hidden_size)
            )
        self.router_mlp = ZayaRouterMLP(
            config, config.num_experts + 1, f"{prefix}.router_mlp"
        )
        self.balancing_biases = nn.Buffer(
            torch.zeros(config.num_experts + 1, dtype=torch.float32)
        )
        # The block's ZayaMegaMoE layer name, if any (`_zaya_router_top1`)
        self.megamoe_layer = ""

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_states: torch.Tensor | None,
        router_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`router_hidden`: `down_proj(hidden_states)` if already computed
        (`ZayaRouterFold`)."""
        if router_hidden is None:
            router_hidden = self.down_proj(hidden_states)
        if self.top_k == 1 and router_hidden.dtype != torch.float32:
            return self._fused_top1(router_hidden, router_states)
        if self.use_eda and router_states is not None:
            router_hidden = router_hidden + router_states * self.router_states_scale
        probs = self.router_mlp(router_hidden).softmax(dim=-1).float()
        _, indices = (probs + self.balancing_biases).topk(self.top_k, dim=-1)
        weights = probs.gather(1, indices)
        skip = indices == self.skip_id
        routing = _new_routing(hidden_states, self.top_k)
        routing[:, : self.top_k] = weights.masked_fill(skip, 0)
        ids = indices.masked_fill(skip, 0).to(torch.int32).view(torch.float32)
        routing[:, self.top_k :] = ids
        return routing, router_hidden

    def _fused_top1(
        self, hidden: torch.Tensor, router_states: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mlp = self.router_mlp
        use_eda = self.use_eda and router_states is not None
        return torch.ops.vllm.zaya_router_top1(
            hidden,
            router_states if use_eda else None,
            self.router_states_scale if use_eda else None,
            mlp.norm.weight,
            mlp.fc1.weight,
            mlp.fc1.bias,
            mlp.fc2.weight,
            mlp.fc2.bias,
            mlp.out_proj.weight,
            self.balancing_biases,
            mlp.norm.variance_epsilon,
            self.megamoe_layer,
            self.head_layer,
        )


def _zaya_router_top1(
    hidden: torch.Tensor,
    router_states: torch.Tensor | None,
    router_states_scale: torch.Tensor | None,
    norm_weight: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc1_bias: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_bias: torch.Tensor,
    out_weight: torch.Tensor,
    balancing_biases: torch.Tensor,
    eps: float,
    megamoe_layer: str = "",
    head_layer: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(routing [T, 2] = (weight, expert), router_hidden)` of the top-1 router.
    `megamoe_layer`: the block's `ZayaMegaMoE`, whose launch this kernel
    L2-prefetches weights for and stages the routing of (see
    `MEGAMOE_PREFETCH_EXPERTS`, `MEGAMOE_STAGED_INPUTS`)."""
    num_tokens = hidden.shape[0]
    megamoe = _megamoe_layer(megamoe_layer)
    # One router kernel per layer at every row count: the CuTeDSL tail rounds
    # differently from the Triton one (a few FP32 ULP in the routing weight),
    # so switching kernels at MegaMoE's prefetch threshold would make a
    # token's routing depend on its batch size. A layer whose MegaMoE
    # prefetches keeps the Triton tail throughout.
    cutedsl = megamoe is None or megamoe.prefetch_weights(MEGAMOE_MIN_TOKENS) is None
    return _router_top1(
        hidden,
        router_states,
        router_states_scale,
        norm_weight,
        fc1_weight,
        fc1_bias,
        fc2_weight,
        fc2_bias,
        out_weight,
        balancing_biases,
        eps,
        None if megamoe is None else megamoe.prefetch_weights(num_tokens),
        None if megamoe is None else megamoe.staged_inputs(num_tokens),
        head_layer,
        cutedsl,
    )


def _router_top1(
    hidden: torch.Tensor,
    router_states: torch.Tensor | None,
    router_states_scale: torch.Tensor | None,
    norm_weight: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc1_bias: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_bias: torch.Tensor,
    out_weight: torch.Tensor,
    balancing_biases: torch.Tensor,
    eps: float,
    prefetch: tuple[torch.Tensor, torch.Tensor] | None = None,
    staged=None,
    head_layer: str = "",
    cutedsl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`_zaya_router_top1` given the MegaMoE weights to L2-prefetch and the
    `MegaMoEStagedInputs` to write the routing into, if any, and on gfx950 the
    `ZayaHipMoE` that may run the head (`head_layer`). `cutedsl`: whether the
    CuTeDSL tail may run (see `_zaya_router_top1`)."""
    num_tokens, size = hidden.shape
    routing = _new_routing(hidden, 1)
    router_hidden = torch.empty_like(hidden)
    if num_tokens == 0:
        return routing, router_hidden
    num_classes = balancing_biases.shape[0]
    if _IS_ROCM or current_platform.is_device_capability_family(120):
        # The full router tiles exceed the shared-memory limit on SM120
        # (99 KiB) and gfx942 (64 KiB). Stream smaller weight tiles, or use
        # the gfx950 HIP kernel on ROCm. Neither path uses MegaMoE staging.
        from vllm.platforms.rocm import on_gfx950

        from ..amd import router_tail
        from ..amd.router_tiled import router_tail_tiled

        if _IS_ROCM and on_gfx950() and router_tail.supports(hidden, out_weight):
            # `head_layer`'s skinny experts may pick the routes themselves;
            # then `routing` is theirs to write
            tail: Callable[..., None] = functools.partial(
                router_tail.router_tail,
                defer_head=bool(head_layer)
                and get_forward_context()
                .no_compile_layers[head_layer]
                .defers_router_head(num_tokens),
            )
        else:
            tail = router_tail_tiled
        tail(
            hidden,
            router_states,
            router_states_scale,
            norm_weight,
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
            out_weight,
            balancing_biases,
            eps,
            routing,
            router_hidden,
        )
        return routing, router_hidden
    if cutedsl and prefetch is None and _cutedsl_router_enabled():
        from .cutedsl_router import cutedsl_router_top1, supports_cutedsl_router

        if (
            supports_cutedsl_router(hidden, out_weight, balancing_biases)
            and fc1_weight.dtype == torch.bfloat16
            and fc2_weight.dtype == torch.bfloat16
            and fc1_weight.is_contiguous()
            and fc2_weight.is_contiguous()
            and fc1_bias.dtype == torch.bfloat16
            and fc2_bias.dtype == torch.bfloat16
        ):
            return cutedsl_router_top1(
                hidden,
                router_states,
                router_states_scale,
                norm_weight,
                fc1_weight,
                fc1_bias,
                fc2_weight,
                fc2_bias,
                out_weight,
                balancing_biases,
                eps,
                staged=staged,
                use_pdl=_PDL,
                routing=routing,
                router_hidden=router_hidden,
            )
    block_m = 16
    # Launch shape (outputs bit-identical): when the 16-row tiles fill more
    # than one wave but at most two, each program runs two tiles at 8 warps
    # (one wave instead of two); otherwise one tile per program. 16 programs
    # that only L2-prefetch the router weights are added when they fit beside
    # the row programs in one wave.
    tiles = triton.cdiv(num_tokens, block_m)
    num_sms = current_platform.num_compute_units(hidden.device.index)
    tiles_per_program = 2 if num_sms < tiles <= 2 * num_sms else 1
    row_programs = triton.cdiv(tiles, tiles_per_program)
    prefetch_programs = 16 if row_programs + 16 <= num_sms else 0
    prefetch_lines = 0
    if prefetch_programs:
        weight_lines = size * size * hidden.element_size() // 128
        prefetch_lines = triton.next_power_of_2(
            triton.cdiv(weight_lines, prefetch_programs)
        )
    num_warps = 8 if tiles_per_program > 1 else 16
    moe_first_program = row_programs + prefetch_programs
    # MegaMoE weights: bulk L2 prefetches from up to 32 of the SMs left idle
    # (3072 rows: 36 idle beside 96 row and 16 router-prefetch programs)
    moe_programs = min(num_sms - moe_first_program, 32) if prefetch else 0
    moe = {}
    lanes = 32 * num_warps
    weight = scale = None
    if moe_programs >= 4:
        assert prefetch is not None
        weight, scale = prefetch
        # The busiest program prefetches `lanes * chunk` bytes, and the tail
        # lasts until it is done. When the row
        # programs leave few SMs, prefetch only the leading experts that fit
        # MEGAMOE_PREFETCH_PROGRAM_BYTES per program, or none.
        while scale.shape[0]:
            chunk = _megamoe_prefetch_chunk(weight, scale, moe_programs * lanes)
            if lanes * chunk <= MEGAMOE_PREFETCH_PROGRAM_BYTES:
                break
            # Localized weights are [domains, experts, ...] (`prefetch_weights`)
            weight, scale = weight[..., :-1, :, :], scale[:-1]
    if weight is not None and scale.shape[0]:  # ty: ignore[missing-union-attribute]
        parts = weight.shape[0] if weight.dim() == 4 else 1
        w_bytes = weight.numel() // parts * weight.element_size()
        s_bytes = scale.numel() * scale.element_size()  # ty: ignore[missing-union-attribute]
        chunks = parts * triton.cdiv(w_bytes, chunk) + triton.cdiv(s_bytes, chunk)
        moe = dict(
            moe_w_ptr=weight,
            moe_w_bytes=w_bytes,
            moe_w_part_stride=weight.stride(0) if parts > 1 else 0,
            MOE_W_PARTS=parts,
            moe_s_ptr=scale,
            moe_s_bytes=s_bytes,
            moe_first_program=moe_first_program,
            num_moe_programs=moe_programs,
            MOE_CHUNK=chunk,
            MOE_LANES=lanes,
            MOE_ITERS=triton.cdiv(chunks, moe_programs * lanes),
        )
    else:
        moe_programs = 0
    if staged is not None:
        moe.update(
            topk_idx_ptr=staged.topk_idx,
            topk_weights_ptr=staged.topk_weights,
            is_padding_ptr=staged.is_padding,
            STAGE_TOPK=True,
            IDX_STRIDE=staged.topk_idx.stride(0),
            W_STRIDE=staged.topk_weights.stride(0),
            PAD_STRIDE=1 if staged.is_padding is None else staged.is_padding.stride(0),
            PAD_EXPERT_ID=getattr(staged, "pad_expert_id", -1),
        )
    _router_tail_kernel[(moe_first_program + moe_programs,)](
        hidden,
        hidden if router_states is None else router_states,
        hidden if router_states_scale is None else router_states_scale,
        norm_weight,
        fc1_weight,
        fc1_bias,
        fc2_weight,
        fc2_bias,
        out_weight,
        balancing_biases,
        routing,
        router_hidden,
        num_tokens,
        eps,
        row_programs,
        R=size,
        CLASSES=num_classes,
        CLASSES_PAD=max(triton.next_power_of_2(num_classes), 16),
        USE_EDA=router_states is not None,
        BLOCK_M=block_m,
        USE_PDL=_PDL,
        TILES=tiles_per_program,
        PREFETCH_LINES=prefetch_lines,
        **moe,
        num_warps=num_warps,
        **_LAUNCH_PDL,
    )
    return routing, router_hidden


def _zaya_router_top1_fake(
    hidden: torch.Tensor, *args
) -> tuple[torch.Tensor, torch.Tensor]:
    return _new_routing(hidden, 1), torch.empty_like(hidden)


direct_register_custom_op(
    op_name="zaya_router_top1",
    op_func=_zaya_router_top1,
    fake_impl=_zaya_router_top1_fake,
)
