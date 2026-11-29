# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the MLP of a block-FP8 model on QuACK's MXFP8 kernels
(`torch.ops.vllm.quack_fp8_mlp`).

Matches the DeepGEMM UE8M0 form of a block-FP8 MLP:

    per_token_group_fp8_quant_packed -> fp8_gemm_nt_op (gate_up)
        -> SiLU-and-mul
        -> per_token_group_fp8_quant_packed -> fp8_gemm_nt_op (down_proj)

Both ops only appear in this form when DeepGEMM runs with UE8M0 scales
(`use_deep_gemm_e8m0=True`), which is when the weight scales were rounded to
powers of two at load time and can be expanded to MXFP8 scales exactly. With
UE8M0 off the graph uses other quantization ops and nothing matches.

The pass applies on every compile range; below
`PassConfig.quack_fp8_mlp_min_tokens` the op runs the original DeepGEMM
kernels, bit-identical to the default unfused graph (see quack_fp8_mlp.py).
"""

import torch
from torch._higher_order_ops.auto_functionalize import auto_functionalized

from vllm.config import VllmConfig
from vllm.logger import init_logger

from ..vllm_inductor_pass import VllmFusionPatternMatcherPass, VllmPatternReplacement
from .matcher_utils import MatcherSiluAndMul

logger = init_logger(__name__)

_FP8_MIN, _FP8_MAX = -448.0, 448.0


def _packed_quant(x: torch.Tensor, out_q: torch.Tensor, out_s: torch.Tensor):
    at = auto_functionalized(
        torch.ops._C.per_token_group_fp8_quant_packed.default,
        input=x,
        output_q=out_q,
        output_s_packed=out_s,
        group_size=128,
        eps=1e-10,
        fp8_min=_FP8_MIN,
        fp8_max=_FP8_MAX,
    )
    return at[1], at[2]


def _deepgemm(q: torch.Tensor, s: torch.Tensor, w, ws, out: torch.Tensor):
    at = auto_functionalized(
        torch.ops.vllm.fp8_gemm_nt_op.default,
        q_input=q,
        input_scale=s,
        weight=w,
        weight_scale=ws,
        output=out,
        use_deep_gemm_e8m0=True,
    )
    return at[1]


class Fp8MlpPattern(VllmPatternReplacement):
    def __init__(self, min_tokens: int, silu_and_mul_custom_op: bool) -> None:
        self.min_tokens = min_tokens
        self.silu_and_mul_custom_op = silu_and_mul_custom_op
        self.silu_and_mul_matcher = MatcherSiluAndMul(silu_and_mul_custom_op)

    def get_inputs(self) -> list[torch.Tensor]:
        # M=4, K=128, I=128, H=128: shapes only need to be consistent.
        f8 = torch.float8_e4m3fn
        return [
            self.empty_bf16(4, 128),  # x
            self.empty(4, 128, dtype=f8),  # quantized x
            self.empty_i32(4, 1),  # packed x scales
            self.empty(256, 128, dtype=f8),  # gate_up weight
            self.empty_i32(256, 1),  # gate_up packed scales
            self.empty_bf16(4, 256),  # gate_up output
            self.empty(4, 128, dtype=f8),  # quantized activation
            self.empty_i32(4, 1),  # packed activation scales
            self.empty(128, 128, dtype=f8),  # down_proj weight
            self.empty_i32(128, 1),  # down_proj packed scales
            self.empty_bf16(4, 128),  # down_proj output
        ]

    @property
    def pattern(self):
        def _pattern(x, xq, xs, w_gu, ws_gu, o_gu, aq, as_, w_dn, ws_dn, o_dn):
            q, s = _packed_quant(x, xq, xs)
            act = self.silu_and_mul_matcher(_deepgemm(q, s, w_gu, ws_gu, o_gu))
            q, s = _packed_quant(act, aq, as_)
            return _deepgemm(q, s, w_dn, ws_dn, o_dn)

        return _pattern

    @property
    def replacement(self):
        def _replacement(x, xq, xs, w_gu, ws_gu, o_gu, aq, as_, w_dn, ws_dn, o_dn):
            return torch.ops.vllm.quack_fp8_mlp(
                x,
                w_gu,
                ws_gu,
                w_dn,
                ws_dn,
                self.min_tokens,
                self.silu_and_mul_custom_op,
            )

        return _replacement


class QuackFp8MlpFusionPass(VllmFusionPatternMatcherPass):
    """Replace a block-FP8 (UE8M0) MLP with QuACK's MXFP8 gated GEMM with
    quantized output and MXFP8 down_proj GEMM."""

    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config, "quack_fp8_mlp_fusion_pass")
        # Registers torch.ops.vllm.quack_fp8_mlp and fp8_gemm_nt_op.
        from vllm.model_executor.kernels.linear.scaled_mm import (
            deep_gemm,  # noqa: F401
        )
        from vllm.model_executor.layers import quack_fp8_mlp  # noqa: F401

        min_tokens = config.compilation_config.pass_config.quack_fp8_mlp_min_tokens
        for custom_op in (True, False):
            self.register(Fp8MlpPattern(min_tokens, custom_op))
        self.dump_patterns(config, self.pm_pass)
