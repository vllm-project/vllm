# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer batch-invariant KDA (`kda.bf16.c16`) runner for Kimi-K3."""

import math
from types import SimpleNamespace

import torch
from einops import rearrange

from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadata
from vllm.models.kimi_k3.nvidia.ops.kda_conv import (
    packed_causal_conv1d_fn,
    packed_causal_conv1d_supported,
)
from vllm.utils.flashinfer import (
    flashinfer_recurrent_kda,
    has_flashinfer_batch_invariant_kda,
)
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    compute_causal_conv1d_metadata,
)

logger = init_logger(__name__)

_BI_KDA_CHUNK = 16


def validate_kda_batch_invariant(
    *,
    enable_prefix_caching: bool,
    num_spec: int,
    use_recoverssm: bool,
    prefill_backend: str,
    decode_backend: str,
    local_num_heads: int,
    head_dim: int,
    input_dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    gate_lower_bound: float | None,
) -> None:
    """Validate configuration invariants required by FlashInfer `kda.bf16.c16`."""
    if enable_prefix_caching:
        raise ValueError(
            "Prefix caching with batch invariance is not supported for "
            "Kimi-K3 KDA; pass --no-enable-prefix-caching."
        )
    if num_spec > 0 or use_recoverssm:
        raise ValueError(
            "Speculative decoding is not supported with VLLM_BATCH_INVARIANT=1 "
            "for Kimi-K3 KDA."
        )
    if prefill_backend not in ("auto", "flashinfer"):
        raise ValueError(
            f"kda_prefill_backend={prefill_backend!r} is incompatible with "
            "VLLM_BATCH_INVARIANT=1; use 'auto' or 'flashinfer'."
        )
    if decode_backend not in ("auto", "flashinfer"):
        raise ValueError(
            f"kda_decode_backend={decode_backend!r} is incompatible with "
            "VLLM_BATCH_INVARIANT=1; use 'auto' or 'flashinfer'."
        )
    if not has_flashinfer_batch_invariant_kda():
        raise RuntimeError(
            "VLLM_BATCH_INVARIANT=1 for Kimi-K3 KDA requires FlashInfer >= 0.7.6 "
            "with flashinfer.batch_invariant.kda and a CUDA SM100, SM103, or "
            "SM107 device."
        )

    from flashinfer.batch_invariant.kda.spec import HEAD_DIM, heads_supported

    if (
        input_dtype != torch.bfloat16
        or conv_state_dtype != torch.bfloat16
        or recurrent_state_dtype != torch.float32
    ):
        raise ValueError(
            "Kimi-K3 KDA batch invariance requires bfloat16 activations and "
            "conv state with a float32 recurrent state "
            f"(got input={input_dtype}, conv={conv_state_dtype}, "
            f"state={recurrent_state_dtype})."
        )
    if head_dim != HEAD_DIM:
        raise ValueError(
            f"Kimi-K3 KDA batch invariance requires head_dim={HEAD_DIM}, "
            f"got {head_dim}."
        )
    if is_conv_state_dim_first():
        raise ValueError(
            "Kimi-K3 KDA batch invariance requires the SD conv-state layout."
        )
    if (
        gate_lower_bound is None
        or not math.isfinite(gate_lower_bound)
        or gate_lower_bound >= 0.0
    ):
        raise ValueError(
            "Kimi-K3 KDA batch invariance requires a finite negative "
            f"gate_lower_bound, got {gate_lower_bound!r}."
        )
    if not heads_supported(local_num_heads):
        raise ValueError(
            f"Kimi-K3 KDA batch invariance does not support "
            f"local_num_heads={local_num_heads}."
        )


def init_kda_batch_invariant_pool(pool: torch.Tensor) -> None:
    """Eagerly register `pool` in FlashInfer's `ExactPool` outside capture."""
    from flashinfer.batch_invariant.kda.api import (
        recurrent_kda_batch_invariant_reset,
    )

    recurrent_kda_batch_invariant_reset(pool)


class KDABatchInvariantRunner:
    """Executes Kimi-K3 KDA under `VLLM_BATCH_INVARIANT=1`."""

    def __init__(
        self,
        *,
        local_num_heads: int,
        head_dim: int,
        local_projection_size: int,
        gate_lower_bound: float,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        conv_bias: torch.Tensor | None,
        max_num_seqs: int = 1024,
    ) -> None:
        self.local_num_heads = local_num_heads
        self.head_dim = head_dim
        self.local_projection_size = local_projection_size
        self.gate_lower_bound = gate_lower_bound
        self.A_log = A_log
        self.dt_bias = dt_bias
        self.conv_bias = conv_bias
        self._decode_cu_seqlens_buf: torch.Tensor | None = None
        if A_log.is_cuda and not A_log.is_meta:
            self._decode_cu_seqlens_buf = torch.arange(
                max(max_num_seqs + 1, 1025),
                dtype=torch.int64,
                device=A_log.device,
            )
        self._warm_pools: set[tuple[int, int, tuple[int, ...]]] = set()

        from flashinfer.batch_invariant.kda.spec import CLASS

        logger.info_once(
            "Using FlashInfer batch-invariant KDA backend (%s).",
            CLASS,
        )

    def mark_pool_warm(self, pool: torch.Tensor) -> None:
        key = (
            pool.untyped_storage()._cdata,
            pool.storage_offset(),
            tuple(pool.shape),
        )
        self._warm_pools.add(key)

    def _ensure_pool_warm(self, pool: torch.Tensor) -> None:
        key = (
            pool.untyped_storage()._cdata,
            pool.storage_offset(),
            tuple(pool.shape),
        )
        if key not in self._warm_pools:
            init_kda_batch_invariant_pool(pool)
            self._warm_pools.add(key)

    def _decode_cu_seqlens(self, num_tokens: int, device: torch.device) -> torch.Tensor:
        needed = num_tokens + 1
        buf = self._decode_cu_seqlens_buf
        if buf is not None and buf.device == device and buf.numel() >= needed:
            return buf[:needed]
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return torch.arange(needed, dtype=torch.int64, device=device)
        new_size = max(needed, 1025)
        buf = torch.arange(new_size, dtype=torch.int64, device=device)
        self._decode_cu_seqlens_buf = buf
        return buf[:needed]

    def _to_heads(self, x: torch.Tensor) -> torch.Tensor:
        return rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim).contiguous()

    def _run_prefill_conv(
        self,
        mixed_qkv: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
        query_start_loc: torch.Tensor,
        cache_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        metadata: object,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if packed_causal_conv1d_supported(
            mixed_qkv, conv_weights, conv_state, self.local_projection_size
        ):
            q_out, k_out, v_out = packed_causal_conv1d_fn(
                mixed_qkv,
                conv_weights,
                self.conv_bias,
                conv_state,
                query_start_loc,
                cache_indices,
                has_initial_state,
                self.local_projection_size,
            ).unbind(0)
            return (
                self._to_heads(q_out),
                self._to_heads(k_out),
                self._to_heads(v_out),
            )

        q_w, k_w, v_w = conv_weights.split(self.local_projection_size, dim=0)
        q_s, k_s, v_s = conv_state.split(self.local_projection_size, dim=-2)
        q_x, k_x, v_x = mixed_qkv.split(self.local_projection_size, dim=-1)
        b_parts: tuple[torch.Tensor | None, ...] = (
            self.conv_bias.split(self.local_projection_size, dim=0)
            if self.conv_bias is not None
            else (None, None, None)
        )
        outs = []
        for x_part, state_part, w_part, b_part in zip(
            (q_x, k_x, v_x),
            (q_s, k_s, v_s),
            (q_w, k_w, v_w),
            b_parts,
            strict=True,
        ):
            conv_part = causal_conv1d_fn(
                x_part.transpose(0, 1),
                w_part,
                b_part,
                activation="silu",
                conv_states=state_part,
                has_initial_state=has_initial_state,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                metadata=metadata,
            ).transpose(0, 1)
            outs.append(self._to_heads(conv_part))
        return outs[0], outs[1], outs[2]

    def _run_kda(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        recurrent_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        out, _ = flashinfer_recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=g.contiguous(),
            beta=beta.contiguous(),
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            scale=None,
            initial_state=recurrent_state,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            lower_bound=self.gate_lower_bound,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=ssm_state_indices,
            output=output,
            beta_is_logit=True,
            backend="auto",
            batch_invariant=True,
        )
        return out

    def _run_prefills(
        self,
        *,
        m: KimiK3KDAMetadata,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
        recurrent_state: torch.Tensor,
        conv_indices: torch.Tensor,
        ssm_indices: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        from flashinfer.batch_invariant.kda.api import (
            recurrent_kda_batch_invariant_reset,
        )

        device = mixed_qkv.device
        num_decodes = m.num_decodes
        num_decode_tokens = m.num_decode_tokens
        num_prefills = m.num_prefills
        num_prefill_tokens = m.num_prefill_tokens
        assert m.bi_prefill_lens_cpu is not None
        assert m.bi_prefill_fresh_mask_cpu is not None
        assert m.bi_prefill_open_counts_cpu is not None

        if num_decodes > 0:
            dec_qkv = mixed_qkv[:num_decode_tokens]
            dec_conv_out = torch.empty_like(dec_qkv)
            dec_conv_out = causal_conv1d_update(
                dec_qkv,
                conv_state,
                conv_weights,
                self.conv_bias,
                activation="silu",
                conv_state_indices=conv_indices[:num_decodes],
                null_block_id=NULL_BLOCK_ID,
                validate_data=False,
                out=dec_conv_out,
            )
            dec_q, dec_k, dec_v = (
                self._to_heads(t)
                for t in dec_conv_out.split(self.local_projection_size, dim=-1)
            )
            self._run_kda(
                dec_q,
                dec_k,
                dec_v,
                g1[:, :num_decode_tokens],
                beta[:, :num_decode_tokens],
                recurrent_state,
                self._decode_cu_seqlens(num_decode_tokens, device),
                ssm_indices[:num_decodes],
                core_attn_out[:, :num_decode_tokens],
            )

        pref_start = num_decode_tokens
        pref_end = num_decode_tokens + num_prefill_tokens
        pref_qkv = mixed_qkv[pref_start:pref_end]
        pref_g1 = g1[:, pref_start:pref_end]
        pref_beta = beta[:, pref_start:pref_end]
        pref_out = core_attn_out[:, pref_start:pref_end]
        pref_conv_idx = conv_indices[num_decodes : num_decodes + num_prefills]
        pref_ssm_idx = ssm_indices[num_decodes : num_decodes + num_prefills]
        pref_lens = m.bi_prefill_lens_cpu
        fresh_mask_cpu = m.bi_prefill_fresh_mask_cpu
        open_counts = m.bi_prefill_open_counts_cpu

        cu_list = [0]
        for length in pref_lens:
            cu_list.append(cu_list[-1] + length)

        with gpu_sync_allowed():
            if num_decodes == 0 and m.non_spec_query_start_loc is not None:
                pref_qsl = m.non_spec_query_start_loc[: num_prefills + 1]
                conv_meta: object = m
            else:
                pref_qsl_cpu = torch.tensor(cu_list, dtype=torch.int32)
                pref_qsl = pref_qsl_cpu.to(device)
                nums_dict, batch_ptr, tco_ptr = compute_causal_conv1d_metadata(
                    pref_qsl_cpu, device=device
                )
                conv_meta = SimpleNamespace(
                    nums_dict=nums_dict,
                    batch_ptr=batch_ptr,
                    token_chunk_offset_ptr=tco_ptr,
                )

            pref_has_init = (~fresh_mask_cpu).to(device=device)
            pref_q, pref_k, pref_v = self._run_prefill_conv(
                pref_qkv,
                conv_state,
                conv_weights,
                pref_qsl,
                pref_conv_idx,
                pref_has_init,
                conv_meta,
            )

            if bool(fresh_mask_cpu.any().item()):
                fresh_slots = pref_ssm_idx[fresh_mask_cpu.to(device=device)]
                recurrent_state[fresh_slots] = 0.0
                recurrent_kda_batch_invariant_reset(recurrent_state, fresh_slots)

            heads = [
                0 if c == 0 else min(length, _BI_KDA_CHUNK - c)
                for length, c in zip(pref_lens, open_counts, strict=True)
            ]
            if not any(heads):
                self._run_kda(
                    pref_q,
                    pref_k,
                    pref_v,
                    pref_g1,
                    pref_beta,
                    recurrent_state,
                    torch.tensor(cu_list, dtype=torch.int64, device=device),
                    pref_ssm_idx,
                    pref_out,
                )
                return

            # Advance unaligned continuation requests token-by-token until they
            # reach the next 16-token chunk boundary (at most 15 steps).
            pref_slots_list = pref_ssm_idx.tolist()
            max_head = max(heads)
            for step_t in range(max_head):
                tok_rows = [
                    cu_list[i] + step_t for i, h in enumerate(heads) if step_t < h
                ]
                step_slots = [
                    pref_slots_list[i] for i, h in enumerate(heads) if step_t < h
                ]
                sel = torch.tensor(tok_rows, dtype=torch.int64, device=device)
                slot_t = torch.tensor(step_slots, dtype=torch.int32, device=device)
                step_out = torch.empty(
                    (1, len(tok_rows), self.local_num_heads, self.head_dim),
                    dtype=pref_v.dtype,
                    device=device,
                )
                self._run_kda(
                    pref_q[:, sel],
                    pref_k[:, sel],
                    pref_v[:, sel],
                    pref_g1[:, sel],
                    pref_beta[:, sel],
                    recurrent_state,
                    self._decode_cu_seqlens(len(tok_rows), device),
                    slot_t,
                    step_out,
                )
                pref_out.index_copy_(1, sel, step_out)

            # Feed all remaining tokens (now starting on 16-token boundaries).
            rem_rows: list[int] = []
            rem_cu = [0]
            rem_slots: list[int] = []
            for i, (length, h) in enumerate(zip(pref_lens, heads, strict=True)):
                rem = length - h
                if rem > 0:
                    start = cu_list[i] + h
                    rem_rows.extend(range(start, cu_list[i] + length))
                    rem_cu.append(rem_cu[-1] + rem)
                    rem_slots.append(pref_slots_list[i])
            if rem_rows:
                rem_idx = torch.tensor(rem_rows, dtype=torch.int64, device=device)
                rem_out = torch.empty(
                    (1, len(rem_rows), self.local_num_heads, self.head_dim),
                    dtype=pref_v.dtype,
                    device=device,
                )
                self._run_kda(
                    pref_q[:, rem_idx],
                    pref_k[:, rem_idx],
                    pref_v[:, rem_idx],
                    pref_g1[:, rem_idx],
                    pref_beta[:, rem_idx],
                    recurrent_state,
                    torch.tensor(rem_cu, dtype=torch.int64, device=device),
                    torch.tensor(rem_slots, dtype=torch.int32, device=device),
                    rem_out,
                )
                pref_out.index_copy_(1, rem_idx, rem_out)

    def forward(
        self,
        *,
        m: KimiK3KDAMetadata,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
        recurrent_state: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        if m.num_spec_decodes > 0:
            raise ValueError(
                "Speculative decoding is not supported with VLLM_BATCH_INVARIANT=1 "
                "for Kimi-K3 KDA."
            )
        if not torch.cuda.is_current_stream_capturing():
            self._ensure_pool_warm(recurrent_state)

        conv_indices = m.non_spec_state_indices_tensor
        ssm_indices = (
            m.bi_ssm_state_indices
            if m.bi_ssm_state_indices is not None
            else conv_indices
        )
        assert conv_indices is not None
        assert ssm_indices is not None

        if m.num_prefills > 0:
            self._run_prefills(
                m=m,
                mixed_qkv=mixed_qkv,
                g1=g1,
                beta=beta,
                conv_state=conv_state,
                conv_weights=conv_weights,
                recurrent_state=recurrent_state,
                conv_indices=conv_indices,
                ssm_indices=ssm_indices,
                core_attn_out=core_attn_out[:, : m.num_actual_tokens],
            )
            return

        if m.num_decodes == 0:
            return

        n_tokens = mixed_qkv.size(0)
        dec_conv_indices = conv_indices[:n_tokens]
        dec_ssm_indices = ssm_indices[:n_tokens]
        packed_conv_out = torch.empty_like(mixed_qkv)
        packed_conv_out = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weights,
            self.conv_bias,
            activation="silu",
            conv_state_indices=dec_conv_indices,
            null_block_id=NULL_BLOCK_ID,
            validate_data=False,
            out=packed_conv_out,
        )
        q, k, v = (
            self._to_heads(t)
            for t in packed_conv_out.split(self.local_projection_size, dim=-1)
        )
        dec_out = core_attn_out[:, :n_tokens]
        self._run_kda(
            q,
            k,
            v,
            g1,
            beta,
            recurrent_state,
            self._decode_cu_seqlens(n_tokens, mixed_qkv.device),
            dec_ssm_indices,
            dec_out,
        )
        # Padded CUDA-graph slots (< 0) receive NaNs from the decode kernel.
        dec_out.masked_fill_((dec_ssm_indices < 0)[None, :, None, None], 0.0)
