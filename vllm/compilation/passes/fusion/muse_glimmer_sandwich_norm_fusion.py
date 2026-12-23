# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fuse Muse's Gemma-style RMSNorm, residual add, and second RMSNorm."""

import torch
import torch._inductor.pattern_matcher as pm

import vllm.ir.ops
from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.platforms.rocm import get_cdna_version
from vllm.utils.torch_utils import direct_register_custom_op

from ..vllm_inductor_pass import (
    VllmFusionPatternMatcherPass,
    VllmPatternReplacement,
)


def _fused_muse_sandwich_norm_fp8_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    quant_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm.kernels.triton.fused_sandwich_norm_fp8 import (
        fused_sandwich_norm_fp8,
    )

    return fused_sandwich_norm_fp8(
        x, residual, post_weight, pre_weight, post_eps, pre_eps, quant_dtype
    )


def _fused_muse_sandwich_norm_fp8_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    quant_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x, dtype=quant_dtype),
        torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32),
        torch.empty_like(x),
    )


direct_register_custom_op(
    op_name="fused_muse_sandwich_norm_fp8",
    op_func=_fused_muse_sandwich_norm_fp8_impl,
    mutates_args=[],
    fake_impl=_fused_muse_sandwich_norm_fp8_fake,
)


class MuseSandwichNormPattern(VllmPatternReplacement):
    def __init__(
        self,
        hidden_size: int,
        post_eps: float,
        pre_eps: float,
        fused_add: bool,
    ) -> None:
        self.hidden_size = hidden_size
        self.post_eps = post_eps
        self.pre_eps = pre_eps
        self.fused_add = fused_add

    @property
    def pattern(self):
        post_eps = self.post_eps
        pre_eps = self.pre_eps
        fused_add = self.fused_add

        def _pattern(x, residual, post_weight, pre_weight):
            post_norm = vllm.ir.ops.rms_norm(x, post_weight.float() + 1.0, post_eps)
            if fused_add:
                return vllm.ir.ops.fused_add_rms_norm(
                    post_norm, residual, pre_weight.float() + 1.0, pre_eps
                )
            residual_out = residual + post_norm
            pre_norm = vllm.ir.ops.rms_norm(
                residual_out, pre_weight.float() + 1.0, pre_eps
            )
            return pre_norm, residual_out

        return _pattern

    @property
    def replacement(self):
        post_eps = self.post_eps
        pre_eps = self.pre_eps

        def _replacement(x, residual, post_weight, pre_weight):
            from aiter.ops.triton.normalization.fused_rmsnorm_add_rmsnorm import (
                fused_rmsnorm_add_rmsnorm,
            )

            residual_out = torch.empty_like(x)
            pre_norm = fused_rmsnorm_add_rmsnorm(
                x,
                residual,
                post_weight,
                pre_weight,
                post_eps,
                pre_eps,
                residual_out,
            )
            return pre_norm, residual_out

        return _replacement

    def get_inputs(self) -> list[torch.Tensor]:
        width = self.hidden_size
        return [
            self.empty_bf16(5, width),
            self.empty_bf16(5, width),
            self.empty_bf16(width),
            self.empty_bf16(width),
        ]


class MuseSandwichNormFusionPass(VllmFusionPatternMatcherPass):
    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config, "muse_sandwich_norm_fusion_pass")

        from vllm.model_executor.models.muse_glimmer import _text_config

        text_config = _text_config(config.model_config.hf_config)
        if get_cdna_version() == 3:
            quant_dtype = current_platform.fp8_dtype()
            device = current_platform.device_type
            for weight_dtype in (torch.bfloat16, torch.float32):
                _register_fp8_patterns(
                    self.pm_pass,
                    text_config.hidden_size,
                    text_config.post_norm_eps,
                    text_config.rms_norm_eps,
                    quant_dtype,
                    weight_dtype,
                    device,
                )
        else:
            for fused_add in (True, False):
                self.register(
                    MuseSandwichNormPattern(
                        text_config.hidden_size,
                        text_config.post_norm_eps,
                        text_config.rms_norm_eps,
                        fused_add,
                    )
                )

        self.dump_patterns(config, self.pm_pass)


def _register_fp8_patterns(
    pm_pass: pm.PatternMatcherPass,
    hidden_size: int,
    post_eps: float,
    pre_eps: float,
    quant_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    device: str,
) -> None:
    inputs = [
        torch.empty(5, hidden_size, dtype=torch.bfloat16, device=device),
        torch.empty(5, hidden_size, dtype=torch.bfloat16, device=device),
        torch.empty(hidden_size, dtype=weight_dtype, device=device),
        torch.empty(hidden_size, dtype=weight_dtype, device=device),
    ]

    def _aiter_double(x, residual, post_w, pre_w):
        pn = vllm.ir.ops.rms_norm(x, post_w.float() + 1.0, post_eps)
        ro = residual + pn
        pr = vllm.ir.ops.rms_norm(ro, pre_w.float() + 1.0, pre_eps)
        q1, s1 = torch.ops.vllm.rocm_aiter_per_token_quant.default(pr, quant_dtype)
        q2, s2 = torch.ops.vllm.rocm_aiter_per_token_quant.default(pr, quant_dtype)
        return q1, s1, q2, s2, ro

    def _rep_double(x, residual, post_w, pre_w):
        q, s, ro = torch.ops.vllm.fused_muse_sandwich_norm_fp8.default(
            x, residual, post_w, pre_w, post_eps, pre_eps, quant_dtype
        )
        return q, s, q, s, ro

    def _aiter_single(x, residual, post_w, pre_w):
        pn = vllm.ir.ops.rms_norm(x, post_w.float() + 1.0, post_eps)
        ro = residual + pn
        pr = vllm.ir.ops.rms_norm(ro, pre_w.float() + 1.0, pre_eps)
        q, s = torch.ops.vllm.rocm_aiter_per_token_quant.default(pr, quant_dtype)
        return q, s, ro

    def _torch_single(x, residual, post_w, pre_w):
        pn = vllm.ir.ops.rms_norm(x, post_w.float() + 1.0, post_eps)
        ro = residual + pn
        pr = vllm.ir.ops.rms_norm(ro, pre_w.float() + 1.0, pre_eps)
        q = torch.empty_like(pr, dtype=quant_dtype)
        s = torch.empty((pr.shape[0], 1), device=pr.device, dtype=torch.float32)
        torch.ops._C.dynamic_per_token_scaled_fp8_quant.default(q, pr, s, None)
        return q, s, ro

    def _rep_single(x, residual, post_w, pre_w):
        return torch.ops.vllm.fused_muse_sandwich_norm_fp8.default(
            x, residual, post_w, pre_w, post_eps, pre_eps, quant_dtype
        )

    pm.register_replacement(_aiter_double, _rep_double, inputs, pm.fwd_only, pm_pass)
    pm.register_replacement(_aiter_single, _rep_single, inputs, pm.fwd_only, pm_pass)
    pm.register_replacement(_torch_single, _rep_single, inputs, pm.fwd_only, pm_pass)
