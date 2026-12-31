# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 lm_head and DSpark draft projection on amd_kernels.

lm_head: the bf16 head GEMM of `compute_logits` (target and DSpark draft, which
    share the head), at the row counts where it beats vLLM's own dispatch
    (`gemm.prepare_bf16_gemm` on the row-major weight as it is).
draft_lm_head: with `draft_lm_head_mxfp8`, the DSpark draft's head norm and
    logits on an MXFP8 copy of the shared head (`norm.rmsnorm_mxfp8` +
    `gemm.mxfp8_gemm`); the target keeps the bf16 head unless
    `target_lm_head_mxfp8` puts its logits on the same copy (`gemm.mxfp8_linear`,
    route `lm_head`).
main_proj: the draft's MXFP8 input projection of the concatenated target
    hidden states (`gemm.prepare_mxfp8_linear`).
"""

import torch

from vllm.config import get_current_vllm_config
from vllm.model_executor.amd_kernels_routes import covered
from vllm.model_executor.utils import refill_derived
from vllm.models.deepseek_v41.amd.akr_routes import (
    MAX_ROWS,
    ROUTES,
    decode_rows,
    linear_call,
    mxfp8_linear,
    prepared,
)


def lm_head_logits(processor, lm_head, hidden: torch.Tensor) -> torch.Tensor | None:
    """`processor(lm_head, hidden)` on amd_kernels, or None for the stock path.
    Only for a processor that adds nothing to the GEMM on one rank."""
    head = getattr(lm_head, "akr_lm_head", None)
    if (
        head is None
        or lm_head.tp_size != 1
        or processor.logits_as_input
        or processor.soft_cap is not None
        or processor.scale != 1.0
        or processor.head_dtype not in (None, torch.bfloat16)
        or hidden.dim() != 2
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or not decode_rows(hidden.shape[0])
        or not covered(head.op, head.blocker(hidden))
    ):
        return None
    return head(hidden)[..., : processor.org_vocab_size]


def draft_lm_head_logits(model, hidden: torch.Tensor) -> torch.Tensor | None:
    """DSpark's `compute_logits(hidden)` on the MXFP8 copy of the shared
    lm_head, or None for the stock path. Only for a processor that adds
    nothing to the GEMM on one rank, and a head norm the forward did not
    apply."""
    head = model.lm_head
    mx = getattr(head, "akr_lm_head_mxfp8", None)
    processor = model.logits_processor
    inner = model.model
    if (
        mx is None
        or not ROUTES.on("draft_lm_head")
        or inner.tail_normed
        or head.tp_size != 1
        or processor.logits_as_input
        or processor.soft_cap is not None
        or processor.scale != 1.0
        or processor.head_dtype not in (None, torch.bfloat16)
        or hidden.dim() != 2
        or hidden.dtype != torch.bfloat16
        or hidden.stride(-1) != 1
        or not decode_rows(hidden.shape[0])
    ):
        return None
    from amd_kernels.gemm import mxfp8_gemm, mxfp8_gemm_blocker
    from amd_kernels.norm import rmsnorm_mxfp8, rmsnorm_mxfp8_blocker

    norm_weight = inner.norm.weight.data
    if not covered("rmsnorm_mxfp8", rmsnorm_mxfp8_blocker(hidden, norm_weight)):
        return None
    weight, weight_scale = mx
    codes, scale = rmsnorm_mxfp8(hidden, norm_weight, inner.norm.variance_epsilon)
    if not covered(
        "mxfp8_gemm",
        mxfp8_gemm_blocker(codes, scale, weight, weight_scale, torch.bfloat16),
    ):
        return None
    logits = mxfp8_gemm(codes, scale, weight, weight_scale, torch.bfloat16)
    return logits[..., : processor.org_vocab_size]


def _lm_head_mxfp8() -> tuple[bool, bool]:
    """(the DSpark draft, the target) compute logits on the MXFP8 copy."""
    cfg = get_current_vllm_config()
    akr = cfg.kernel_config.amd_kernels
    spec = cfg.speculative_config
    if akr is None:
        return False, False
    dspark = spec is not None and spec.method == "dspark"
    return akr.draft_lm_head_mxfp8 and dspark, akr.target_lm_head_mxfp8


def target_lm_head_logits(
    processor, lm_head, hidden: torch.Tensor
) -> torch.Tensor | None:
    """The target's `processor(lm_head, hidden)` on the MXFP8 copy of the head
    (`hidden` is the normed tail, quantized by the GEMM entry), or None for the
    stock path. Only for a processor that adds nothing to the GEMM on one
    rank."""
    mx = getattr(lm_head, "akr_target_lm_head_mxfp8", None)
    if (
        mx is None
        or not ROUTES.on("lm_head")
        or lm_head.tp_size != 1
        or processor.logits_as_input
        or processor.soft_cap is not None
        or processor.scale != 1.0
        or processor.head_dtype not in (None, torch.bfloat16)
        or hidden.dim() != 2
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or not decode_rows(hidden.shape[0])
    ):
        return None
    from amd_kernels.gemm import mxfp8_linear, mxfp8_linear_blocker

    weight, weight_scale = mx
    if not covered(
        "mxfp8_linear",
        mxfp8_linear_blocker(hidden, weight, weight_scale, torch.bfloat16),
    ):
        return None
    logits = mxfp8_linear(hidden, weight, weight_scale, torch.bfloat16)
    return logits[..., : processor.org_vocab_size]


def _post_load_draft_lm_head(head) -> None:
    """The MXFP8 copy of the target's lm_head, which the DSpark draft aliases
    after loading."""
    from amd_kernels.gemm import preshuffle_mxfp8_weight, warmup_mxfp8_gemm_weight
    from amd_kernels.norm import warmup_rmsnorm_mxfp8

    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    w = head.weight
    if not (w.dtype == torch.bfloat16 and w.is_cuda and head.tp_size == 1):
        ROUTES.fail("draft_lm_head", "lm_head is not one rank's bf16 weight")
        return
    codes, scale = mxfp8_e4m3_quantize(w.data.contiguous())
    weight, weight_scale = preshuffle_mxfp8_weight(codes, scale.view(torch.uint8))
    del codes, scale
    warmup_mxfp8_gemm_weight(weight, weight_scale, MAX_ROWS, torch.bfloat16)
    warmup_rmsnorm_mxfp8(w.shape[1], w.device)
    head.akr_lm_head_mxfp8 = (weight, weight_scale)


def main_proj(model, x: torch.Tensor) -> torch.Tensor | None:
    """`model.main_proj(x)` on amd_kernels, or None for the stock linear."""
    gemm = getattr(model, "akr_main_proj", None)
    if gemm is None or not x.is_contiguous():
        return None
    return linear_call(gemm, x)


def post_load(model, draft: bool) -> None:
    from amd_kernels.gemm import prepare_bf16_gemm

    if draft:
        if ROUTES.on("main_proj"):
            inner = model.model
            refill_derived(
                inner,
                "akr_main_proj",
                prepared("main_proj", mxfp8_linear(inner.main_proj)),
            )
            if inner.akr_main_proj is None:
                ROUTES.fail("main_proj", "main_proj is not an MXFP8 linear")
        return
    head = getattr(model, "lm_head", None)
    draft_mx, target_mx = _lm_head_mxfp8()
    draft_mx = draft_mx and ROUTES.on("draft_lm_head")
    target_mx = target_mx and ROUTES.on("lm_head")
    if head is not None and (draft_mx or target_mx):
        _post_load_draft_lm_head(head)
        mx = getattr(head, "akr_lm_head_mxfp8", None)
        if target_mx and mx is not None:
            head.akr_target_lm_head_mxfp8 = mx
        if not draft_mx and mx is not None:
            del head.akr_lm_head_mxfp8
    if not ROUTES.on("lm_head") or head is None:
        return
    w = getattr(head, "base_layer", head).weight
    if w.dtype == torch.bfloat16 and w.is_cuda and head.tp_size == 1:
        refill_derived(
            head,
            "akr_lm_head",
            prepared(
                "lm_head",
                prepare_bf16_gemm(w.data, shuffle=False),
            ),
        )
    if getattr(head, "akr_lm_head", None) is None:
        ROUTES.fail("lm_head", "lm_head is not one rank's bf16 weight")
