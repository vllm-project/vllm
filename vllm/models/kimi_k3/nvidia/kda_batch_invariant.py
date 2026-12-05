# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer batch-invariant KDA (`kda.bf16.c16`) runner for Kimi-K3."""

import math

import torch
from einops import rearrange

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadata
from vllm.utils.flashinfer import (
    flashinfer_recurrent_kda,
    has_flashinfer_batch_invariant_kda,
)
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

logger = init_logger(__name__)

# Auxiliary bytes per (slot, local_head) allocated by FlashInfer 0.7.6 `ExactPool`
# alongside the caller-owned fp32 `[max_num_seqs, local_heads, 128, 128]` pool.
KDA_BI_EXACT_POOL_SIDE_BYTES_PER_HEAD = 54_308


def use_kda_batch_invariant_pool(hf_config: object) -> bool:
    """Return True when Kimi-K3 KDA should allocate a contiguous per-slot pool."""
    kda_cfg = getattr(hf_config, "linear_attn_config", None)
    return (
        bool(envs.VLLM_BATCH_INVARIANT)
        and isinstance(kda_cfg, dict)
        and bool(kda_cfg.get("use_full_rank_gate", False))
    )


def validate_kda_batch_invariant(
    *,
    enable_prefix_caching: bool,
    has_kv_transfer: bool = False,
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
    if has_kv_transfer:
        raise ValueError(
            "Disaggregated KV transfer (--kv-transfer-config) is not supported "
            "with VLLM_BATCH_INVARIANT=1 for Kimi-K3 KDA."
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
    if not has_flashinfer_batch_invariant_kda():
        raise RuntimeError(
            "VLLM_BATCH_INVARIANT=1 for Kimi-K3 KDA requires FlashInfer >= 0.7.6 "
            "with flashinfer.batch_invariant.kda and a CUDA SM100, SM103, or "
            "SM107 device."
        )

    from flashinfer.batch_invariant.kda.spec import HEAD_DIM, heads_supported

    if head_dim != HEAD_DIM:
        raise ValueError(
            f"Kimi-K3 KDA batch invariance requires head_dim={HEAD_DIM}, "
            f"got {head_dim}."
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
        max_num_seqs: int = 1024,
        device: torch.device | None = None,
    ) -> None:
        self.local_num_heads = local_num_heads
        self.head_dim = head_dim
        self.local_projection_size = local_projection_size
        self.gate_lower_bound = gate_lower_bound
        self._pool_ptr = 0
        self._decode_cu_seqlens_buf: torch.Tensor | None = None
        if device is not None and device.type == "cuda":
            self._decode_cu_seqlens_buf = torch.arange(
                max(max_num_seqs + 1, 1025),
                dtype=torch.int64,
                device=device,
            )

        from flashinfer.batch_invariant.kda.spec import CLASS

        logger.info_once(
            "Using FlashInfer batch-invariant KDA backend (%s).",
            CLASS,
        )

    def ensure_pool_initialized(self, pool: torch.Tensor) -> None:
        """Register the layer's persistent pool once before any graph capture."""
        ptr = pool.data_ptr()
        if ptr == self._pool_ptr:
            return
        if pool.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "KDA batch-invariant pool must be initialized before "
                "CUDA graph capture."
            )
        init_kda_batch_invariant_pool(pool)
        self._pool_ptr = ptr

    def _decode_cu_seqlens(self, num_tokens: int, device: torch.device) -> torch.Tensor:
        needed = num_tokens + 1
        buf = self._decode_cu_seqlens_buf
        if buf is not None and buf.device == device and buf.numel() >= needed:
            return buf[:needed]
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return torch.arange(needed, dtype=torch.int64, device=device)
        buf = torch.arange(max(needed, 1025), dtype=torch.int64, device=device)
        self._decode_cu_seqlens_buf = buf
        return buf[:needed]

    def _to_heads(self, x: torch.Tensor) -> torch.Tensor:
        return rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim).contiguous()

    def _run_kda(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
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
            A_log=A_log,
            dt_bias=dt_bias,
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

    def _run_decode_step(
        self,
        *,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
        recurrent_state: torch.Tensor,
        conv_indices: torch.Tensor,
        ssm_indices: torch.Tensor,
        output: torch.Tensor,
        mask_padded_outputs: bool,
    ) -> None:
        n_tokens = mixed_qkv.size(0)
        packed_conv_out = torch.empty_like(mixed_qkv)
        packed_conv_out = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weights,
            None,
            activation="silu",
            conv_state_indices=conv_indices,
            null_block_id=NULL_BLOCK_ID,
            validate_data=False,
            out=packed_conv_out,
        )
        q, k, v = (
            self._to_heads(t)
            for t in packed_conv_out.split(self.local_projection_size, dim=-1)
        )
        self._run_kda(
            q,
            k,
            v,
            g1,
            beta,
            A_log,
            dt_bias,
            recurrent_state,
            self._decode_cu_seqlens(n_tokens, mixed_qkv.device),
            ssm_indices,
            output,
        )
        if mask_padded_outputs:
            # Padded CUDA-graph / dummy decode slots (< 0) receive NaNs from decode.
            output.masked_fill_((ssm_indices < 0)[None, :, None, None], 0.0)

    def _run_prefills(
        self,
        *,
        m: KimiK3KDAMetadata,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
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

        plan = m.bi_prefill_plan
        assert plan is not None
        device = mixed_qkv.device
        num_decodes = m.num_decodes
        num_decode_tokens = m.num_decode_tokens
        num_prefills = m.num_prefills
        num_prefill_tokens = m.num_prefill_tokens

        if num_decodes > 0:
            self._run_decode_step(
                mixed_qkv=mixed_qkv[:num_decode_tokens],
                g1=g1[:, :num_decode_tokens],
                beta=beta[:, :num_decode_tokens],
                A_log=A_log,
                dt_bias=dt_bias,
                conv_state=conv_state,
                conv_weights=conv_weights,
                recurrent_state=recurrent_state,
                conv_indices=conv_indices[:num_decodes],
                ssm_indices=ssm_indices[:num_decodes],
                output=core_attn_out[:, :num_decode_tokens],
                mask_padded_outputs=True,
            )

        pref_start = num_decode_tokens
        pref_end = num_decode_tokens + num_prefill_tokens
        pref_qkv = mixed_qkv[pref_start:pref_end]
        pref_g1 = g1[:, pref_start:pref_end]
        pref_beta = beta[:, pref_start:pref_end]
        pref_out = core_attn_out[:, pref_start:pref_end]
        pref_conv_idx = conv_indices[num_decodes : num_decodes + num_prefills]

        q_w, k_w, v_w = conv_weights.split(self.local_projection_size, dim=0)
        q_s, k_s, v_s = conv_state.split(self.local_projection_size, dim=-2)
        q_x, k_x, v_x = pref_qkv.split(self.local_projection_size, dim=-1)
        pref_q, pref_k, pref_v = (
            self._to_heads(
                causal_conv1d_fn(
                    x_part.transpose(0, 1),
                    w_part,
                    None,
                    activation="silu",
                    conv_states=state_part,
                    has_initial_state=plan.conv_has_initial_state,
                    cache_indices=pref_conv_idx,
                    query_start_loc=plan.conv_query_start_loc,
                    metadata=plan.conv_meta,
                ).transpose(0, 1)
            )
            for x_part, state_part, w_part in zip(
                (q_x, k_x, v_x), (q_s, k_s, v_s), (q_w, k_w, v_w), strict=True
            )
        )

        if not plan.has_valid_rows:
            pref_out.zero_()
            return
        if plan.zero_output_first:
            pref_out.zero_()

        if plan.fresh_slots is not None:
            recurrent_state.index_fill_(0, plan.fresh_slots.to(torch.int64), 0.0)
            with gpu_sync_allowed():
                # FlashInfer 0.7.6 reads `slots` onto the host inside reset().
                recurrent_kda_batch_invariant_reset(recurrent_state, plan.fresh_slots)

        for sel, step_slots in plan.boundary_steps:
            step_out = torch.empty(
                (1, sel.size(0), self.local_num_heads, self.head_dim),
                dtype=pref_v.dtype,
                device=device,
            )
            self._run_kda(
                pref_q[:, sel],
                pref_k[:, sel],
                pref_v[:, sel],
                pref_g1[:, sel],
                pref_beta[:, sel],
                A_log,
                dt_bias,
                recurrent_state,
                self._decode_cu_seqlens(sel.size(0), device),
                step_slots,
                step_out,
            )
            pref_out.index_copy_(1, sel, step_out)

        if plan.rem_cu_seqlens is None:
            return
        assert plan.rem_slots is not None
        if plan.rem_token_indices is None:
            with gpu_sync_allowed():
                # FlashInfer 0.7.6 varlen prefill syncs `cu_seqlens` onto CPU.
                self._run_kda(
                    pref_q,
                    pref_k,
                    pref_v,
                    pref_g1,
                    pref_beta,
                    A_log,
                    dt_bias,
                    recurrent_state,
                    plan.rem_cu_seqlens,
                    plan.rem_slots,
                    pref_out,
                )
            return

        rem = plan.rem_token_indices
        rem_out = torch.empty(
            (1, rem.size(0), self.local_num_heads, self.head_dim),
            dtype=pref_v.dtype,
            device=device,
        )
        with gpu_sync_allowed():
            # FlashInfer 0.7.6 varlen prefill syncs `cu_seqlens` onto CPU.
            self._run_kda(
                pref_q[:, rem],
                pref_k[:, rem],
                pref_v[:, rem],
                pref_g1[:, rem],
                pref_beta[:, rem],
                A_log,
                dt_bias,
                recurrent_state,
                plan.rem_cu_seqlens,
                plan.rem_slots,
                rem_out,
            )
        pref_out.index_copy_(1, rem, rem_out)

    def forward(
        self,
        *,
        m: KimiK3KDAMetadata,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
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
        conv_indices = m.non_spec_state_indices_tensor
        ssm_indices = m.bi_ssm_state_indices
        if conv_indices is None or ssm_indices is None:
            raise ValueError(
                "Kimi-K3 batch-invariant KDA requires both conv state indices and "
                "bi_ssm_state_indices."
            )
        self.ensure_pool_initialized(recurrent_state)

        if m.num_prefills > 0:
            self._run_prefills(
                m=m,
                mixed_qkv=mixed_qkv,
                g1=g1,
                beta=beta,
                A_log=A_log,
                dt_bias=dt_bias,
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
        self._run_decode_step(
            mixed_qkv=mixed_qkv,
            g1=g1,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            conv_state=conv_state,
            conv_weights=conv_weights,
            recurrent_state=recurrent_state,
            conv_indices=conv_indices[:n_tokens],
            ssm_indices=ssm_indices[:n_tokens],
            output=core_attn_out[:, :n_tokens],
            mask_padded_outputs=True,
        )
