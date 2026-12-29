# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Gated DeltaProduct mixer of a verify step in three launches: one GEMM for q, k,
v, the output gate and the decay / beta logits, `gdp_recurrence`, and o_proj.
"""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (
    WarpSplitKTactic,
    run_warp_splitk_dense,
)

from .gdp_recurrence import (
    HEAD_COLUMNS,
    HEAD_LOGITS,
    TOKENS,
    VALUE,
    compile_recurrence,
    gdp_recurrence,
)
from .stages import GdpStage

_SPLIT_K_ROWS = 16  # cuBLAS past it
_OUTPUT_TILE = 32


class FusedGdp(GdpStage):
    @classmethod
    def unsupported(cls, modules):
        dtypes = (torch.bfloat16, torch.float32)
        if all(attn.get_state_dtype() == dtypes for attn in modules):
            return None
        return "a BF16 mamba_cache_dtype and an FP32 mamba_ssm_cache_dtype"

    def supports(self, rows):
        return rows % TOKENS == 0

    def prepare(self, rows: Sequence[int]):
        self.input_weights = {}
        for attn in self.modules:
            # One weight, padded to whole output tiles. The stock forward keeps running
            # on views of it.
            parts = [attn.wqkv_gate.weight, attn.w_decay_beta.weight]
            columns = sum(len(part) for part in parts)
            weight = F.pad(torch.cat(parts), (0, 0, 0, -columns % _OUTPUT_TILE))
            for part, view in zip(
                parts, weight[:columns].split([len(p) for p in parts])
            ):
                part.data = view
            self.input_weights[attn] = weight
        # A first call compiles. The modules' weights have the same shapes.
        for projection in (weight, attn.o_proj.weight):
            for r in rows:
                _project(projection, projection.new_zeros(r, projection.shape[1]))
        compile_recurrence(weight.device)

    def __call__(self, step, attn, read):
        requests = step.rows // TOKENS
        metadata = step.metadata[attn.prefix]
        # Padding requests have null slots: the kernel zeroes their rows.
        slots = metadata.spec_state_indices_tensor[:requests]
        accepted = metadata.num_accepted_tokens[:requests]
        conv_state, conv_weight = attn._conv_state_and_weight()
        heads = attn.local_v_heads
        x = _project(self.input_weights[attn], read.normed)
        out = gdp_recurrence(
            x[:, : heads * HEAD_COLUMNS],
            x[:, heads * HEAD_COLUMNS : heads * (HEAD_COLUMNS + HEAD_LOGITS)],
            conv_weight,
            attn.o_norm.weight,
            attn.A_log,
            attn.dt_bias,
            attn.decay_lower_bound,
            attn.o_norm.eps,
            conv_state,
            attn.kv_cache[1],
            slots,
            accepted,
            x.new_empty(step.rows, heads * VALUE),
        )
        return _project(attn.o_proj.weight, out)


def _project(weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    rows, k = x.shape
    out = x.new_empty(rows, len(weight))
    if rows > _SPLIT_K_ROWS:
        return torch.mm(x, weight.t(), out=out)
    k_tile = 256 if k % 256 == 0 else 128
    tiles = k // k_tile
    # A ring of 4 K tiles, or all of o_proj's 5 or 6.
    tactic = WarpSplitKTactic(
        output_tile=_OUTPUT_TILE,
        token_tile=8 if rows <= 8 else 16,
        k_tile=k_tile,
        stages=tiles if tiles <= 6 else 4,
        b_loader_warps=2,
    )
    return run_warp_splitk_dense(x, weight.t(), out, pdl=True, tactic=tactic)
