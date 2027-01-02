# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram with a TP-sharded gate on NVIDIA CUDA.

At TP > 1 every rank holds every token, so `wkv` is column-parallel: rank r
owns columns `[r * shard, (r + 1) * shard)` of the `(hc_mult + 1)` keys and
value. The gate only needs per-token sums over dim, so the ranks exchange
their value slice plus FP32 (sum key^2, sum hidden*q*k*key) partials and
finish the gate locally instead of all-gathering the whole projection
(`[T, (hc_mult + 1) * dim]`, 419 MB at TP8 / 8192 tokens).
"""

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.models.deepseek_v41.common.engram import Engram
from vllm.triton_utils import tl, triton


def _shards_engram_gate() -> bool:
    """Whether TP ranks keep a `wkv` column shard and exchange gate partials."""
    # SM80 gathers the Engram columns with the Lamport column-gather path
    # (`set_column_gather`), which expects the gathered `wkv` output.
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
        is_ampere,
    )

    return not is_ampere()


@triton.jit
def _engram_shard_stat_kernel(
    hidden_ptr,
    kv_ptr,
    q_ptr,
    k_ptr,
    out_ptr,
    hidden_st,
    hidden_sh,
    hidden_sd,
    kv_st,
    kv_sd,
    q_sh,
    q_sd,
    k_sh,
    k_sd,
    start,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    SHARD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Replace one (token, hc) copy's keys by its gate partial (dot, ksq).

    `kv` holds this rank's `SHARD` columns starting at `start`; a column c is
    a key for `c = hc * DIM + d` with `d < DIM` and part of the value block
    otherwise, so `valid` keeps only the key columns and only this rank's
    slice of them.
    """
    t = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    c = h * DIM + offs
    valid = (offs < DIM) & (c >= start) & (c < start + SHARD)
    hid = tl.load(
        hidden_ptr + t * hidden_st + h * hidden_sh + offs * hidden_sd,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    q = tl.load(q_ptr + h * q_sh + offs * q_sd, mask=valid, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + h * k_sh + offs * k_sd, mask=valid, other=0.0).to(tl.float32)
    key = tl.load(
        kv_ptr + t * kv_st + (c - start) * kv_sd, mask=valid, other=0.0
    ).to(tl.float32)
    base = (t * HC + h) * 2
    tl.store(out_ptr + base, tl.sum(hid * q * k * key, axis=0))
    tl.store(out_ptr + base + 1, tl.sum(key * key, axis=0))


@triton.jit
def _engram_gate_apply_kernel(
    hidden_ptr,
    value_ptr,
    stat_ptr,
    mask_ptr,
    out_ptr,
    hid_st,
    hid_sh,
    hid_sd,
    val_st,
    val_sd,
    out_st,
    out_sh,
    out_sd,
    mask_st,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
    eps,
    clamp_value,
    HAS_MASK: tl.constexpr,
):
    """gate = sigmoid(signed-sqrt(dot * hrms * krms / sqrt(DIM))) from the
    reduced (dot, ksq); out = hidden + gate * value (same math as the
    gathered post kernel)."""
    pid = tl.program_id(0)
    t = pid // HC
    h = pid % HC
    offs = tl.arange(0, BLOCK)
    valid = offs < DIM
    hid = tl.load(
        hidden_ptr + t * hid_st + h * hid_sh + offs * hid_sd, mask=valid, other=0.0
    ).to(tl.float32)
    hrms = tl.rsqrt(tl.sum(hid * hid, axis=0) / DIM + eps)
    base = (t * HC + h) * 2
    dot = tl.load(stat_ptr + base)
    ksq = tl.load(stat_ptr + base + 1)
    krms = tl.rsqrt(ksq / DIM + eps)
    d = dot * hrms * krms * tl.rsqrt(DIM * 1.0)
    gi = tl.sqrt(tl.maximum(tl.abs(d), clamp_value))
    gi = tl.where(d < 0.0, -gi, gi)
    gate = tl.sigmoid(gi)
    if HAS_MASK:
        gate = tl.where(tl.load(mask_ptr + t * mask_st), gate, 0.0)
    val = tl.load(
        value_ptr + t * val_st + offs * val_sd, mask=valid, other=0.0
    ).to(tl.float32)
    tl.store(
        out_ptr + t * out_st + h * out_sh + offs * out_sd,
        (hid + gate * val).to(tl.bfloat16),
        mask=valid,
    )


class NvidiaEngram(Engram):
    """`Engram` whose TP ranks keep a `wkv` column shard (see module doc)."""

    # Ranks the wkv output columns are sharded across (1 = gathered layout).
    kv_shards: int = 1

    def _create_wkv(
        self, input_size: int, quant_config: QuantizationConfig | None, prefix: str
    ) -> ColumnParallelLinear:
        tp_size = get_tensor_model_parallel_world_size()
        if not _shards_engram_gate() or tp_size == 1 or self.use_sequence_parallel:
            return super()._create_wkv(input_size, quant_config, prefix)
        self.kv_shards = tp_size
        return ColumnParallelLinear(
            input_size,
            self.dim * (self.hc_mult + 1),
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=prefix,
        )

    def _post_wkv(
        self,
        hidden_states: torch.Tensor,
        kv: torch.Tensor,
        token_mask: torch.Tensor | None,
        num_kv_tokens: int,
    ) -> torch.Tensor:
        if self.kv_shards == 1:
            return super()._post_wkv(hidden_states, kv, token_mask, num_kv_tokens)

        num_tokens, hc_mult, dim = hidden_states.shape
        assert hc_mult == self.hc_mult and dim == self.dim
        assert num_kv_tokens == num_tokens  # sequence parallel keeps the gathered path
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        shard = kv.shape[1]
        assert kv.shape[0] == num_tokens
        assert shard * tp_size == dim * (hc_mult + 1)
        output = torch.empty_like(hidden_states)
        if num_tokens == 0:
            return output

        kv = kv.contiguous()
        stat = torch.empty(
            (num_tokens, hc_mult, 2),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        block = triton.next_power_of_2(dim)
        _engram_shard_stat_kernel[(num_tokens, hc_mult)](
            hidden_states,
            kv,
            self.q_weight,
            self.k_weight,
            stat,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            kv.stride(0),
            kv.stride(1),
            self.q_weight.stride(0),
            self.q_weight.stride(1),
            self.k_weight.stride(0),
            self.k_weight.stride(1),
            tp_rank * shard,
            DIM=dim,
            HC=hc_mult,
            SHARD=shard,
            BLOCK=block,
            num_warps=8 if block >= 2048 else 4,
        )
        stat = tensor_model_parallel_all_reduce(stat)

        # The value block is the last `dim` columns; gather the slices the
        # ranks holding them own and concatenate them in column order.
        tp_group = get_tp_group()
        value_start = hc_mult * dim
        pieces = []
        for r in range(tp_size):
            lo = max(value_start, r * shard)
            hi = min(value_start + dim, (r + 1) * shard)
            if hi <= lo:
                continue
            chunk = torch.empty(
                (num_tokens, hi - lo),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            if r == tp_rank:
                chunk.copy_(kv[:, lo - r * shard : hi - r * shard])
            tp_group.broadcast(chunk, r)
            pieces.append(chunk)
        value = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)

        _engram_gate_apply_kernel[(num_tokens * hc_mult,)](
            hidden_states,
            value,
            stat,
            token_mask if token_mask is not None else hidden_states,
            output,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            value.stride(0),
            value.stride(1),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            token_mask.stride(0) if token_mask is not None else 0,
            DIM=dim,
            HC=hc_mult,
            BLOCK=block,
            eps=self.eps,
            clamp_value=self.clamp_value,
            HAS_MASK=token_mask is not None,
            num_warps=8 if block >= 2048 else 4,
        )
        return output
