# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native vLLM implementation of 1-Stage and 2-Stage H-Net (`HNetForCausalLM`).

Integrates dynamic-chunking H-Net hierarchies into vLLM V1:
  - Stage-0 byte encoder/decoder (Mamba-2 stacks) and optional Stage-1 sub-chunk
    encoder/decoder (hybrid SWA + Mamba-2 stacks) run on persistent slot-indexed
    recurrent pools via fused Triton kernels with full `B > 1` CUDA-graph support.
  - Innermost global Transformer uses vLLM tensor-parallel linear layers,
    partial GPT-NeoX RoPE, FP32 residual accumulation, and `ChunkClockAttention`.
"""

import re
from collections.abc import Iterable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.models.hnet.configs import HNetConfig
from vllm.models.hnet.ops import (
    ema_scan_slice,
    fused_cosine_router_step,
    fused_ema_dechunk_step,
    fused_fp32_res_rmsnorm,
    fused_sample_hnet_byte,
    mamba2_sequence_scan,
    slot_conv1d_silu_step,
    slot_mamba2_ssm_gated_norm_step,
    slot_paged_swa_step,
)
from vllm.models.hnet.swa_pool import PagedSWACachePool
from vllm.v1.attention.backends.fa_utils import (
    flash_attn_varlen_func,
    get_flash_attn_version,
)
from vllm.v1.core.chunk_clock_kv_manager import ChunkClockAttention
from vllm.v1.worker.gpu.dynamic_chunk.ops import fused_qk_neox_rope
from vllm.v1.worker.gpu.dynamic_chunk.protocol import (
    GlobalDecodeRunner,
    GlobalPrefillRunner,
)
from vllm.v1.worker.gpu.model_states.dynamic_chunk import DynamicChunkModelState


def _round_multiple(val: int, multiple: int = 128) -> int:
    return ((val + multiple - 1) // multiple) * multiple


def _stage_scalar(
    cfg_dict: dict[str, Any], key: str, stage_idx: int, default: Any
) -> Any:
    val = cfg_dict.get(key, default)
    if isinstance(val, list):
        return val[min(stage_idx, len(val) - 1)]
    return val


def _build_partial_rope_cache(
    rotary_dim: int,
    max_positions: int,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        base
        ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / float(rotary_dim))
    )
    positions = torch.arange(max_positions, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_partial_neox_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply GPT-NeoX partial rotary embedding on `[N, H, D]` tensors."""
    return fused_qk_neox_rope(q, k, cos, sin, ro_half=int(cos.shape[-1]))


def _sample_byte(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rng_step: torch.Tensor,
) -> torch.Tensor:
    """Sample byte IDs `[W]` (`int32`) via 1 fused Triton kernel."""
    return fused_sample_hnet_byte(logits, temperatures, rng_step)


class _HNetRMSNorm(nn.Module):
    """Pre-norm / final RMSNorm with FP32 residual accumulation."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def prenorm(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return fused_fp32_res_rmsnorm(
            x, residual, self.weight, self.eps, store_residual=True
        )

    def post_final(
        self, x: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        normed, _ = fused_fp32_res_rmsnorm(
            x, residual, self.weight, self.eps, store_residual=False
        )
        return normed


class _HNetLocalSwiGLU(nn.Module):
    """Replicated local SwiGLU FFN preserving `[up, gate]` channel order."""

    def __init__(self, d_model: int, d_intermediate: int) -> None:
        super().__init__()
        d_ff = _round_multiple(d_intermediate, 128)
        self.d_ff = d_ff
        self.fc1 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, gate = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * up)


class _HNetMamba2Mixer(nn.Module):
    """Replicated Mamba-2 mixer backed by slot-indexed strided Triton kernels."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 128,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_inner = int(expand * d_model)
        self.d_ssm = self.d_inner
        self.d_mlp = 0
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.headdim = int(headdim)
        self.ngroups = int(ngroups)
        assert self.d_ssm % self.headdim == 0
        self.nheads = self.d_ssm // self.headdim
        self.d_conv_ch = self.d_ssm + 2 * self.ngroups * self.d_state
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads

        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=False)
        self.conv1d_weight = nn.Parameter(torch.empty(self.d_conv_ch, 1, self.d_conv))
        self.conv1d_bias = nn.Parameter(torch.zeros(self.d_conv_ch))
        self.dt_bias = nn.Parameter(torch.zeros(self.nheads, dtype=torch.float32))
        self.A_log = nn.Parameter(torch.zeros(self.nheads, dtype=torch.float32))
        self.D = nn.Parameter(torch.zeros(self.nheads, dtype=torch.float32))
        self.norm_weight = nn.Parameter(torch.ones(self.d_ssm))
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        self.register_buffer(
            "_a_neg", torch.zeros(self.nheads, dtype=torch.float32), persistent=False
        )

    def refresh_derived_buffers(self) -> None:
        self._a_neg.copy_(-torch.exp(self.A_log.float()))

    def step(
        self,
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        conv_pool: torch.Tensor,
        ssm_pool: torch.Tensor,
    ) -> torch.Tensor:
        zxbcdt = self.in_proj(x)
        xbc = slot_conv1d_silu_step(
            slot_ids=slot_ids,
            in_proj=zxbcdt,
            col_offset=2 * self.d_mlp + self.d_ssm,
            conv_state_pool=conv_pool,
            conv_weight=self.conv1d_weight.squeeze(1),
            conv_bias=self.conv1d_bias,
            apply_silu=True,
        )
        y = slot_mamba2_ssm_gated_norm_step(
            slot_ids=slot_ids,
            xbc=xbc,
            zxbcdt=zxbcdt,
            z_offset=2 * self.d_mlp,
            dt_offset=2 * self.d_mlp + self.d_ssm + self.d_conv_ch,
            ssm_state_pool=ssm_pool,
            dt_bias=self.dt_bias,
            a_neg=self._a_neg,
            d_skip=self.D,
            norm_weight=self.norm_weight,
            norm_eps=1e-5,
            num_heads=self.nheads,
            ngroups=self.ngroups,
            headdim=self.headdim,
            d_state=self.d_state,
        )
        return self.out_proj(y)

    def scan_sequence(
        self,
        x_seq: torch.Tensor,
        slot_id: int,
        conv_pool: torch.Tensor,
        ssm_pool: torch.Tensor,
        reset_first: bool,
    ) -> torch.Tensor:
        zxbcdt = self.in_proj(x_seq)
        y = mamba2_sequence_scan(
            zxbcdt_seq=zxbcdt,
            slot_id=slot_id,
            conv_state_pool=conv_pool,
            conv_weight=self.conv1d_weight.squeeze(1),
            conv_bias=self.conv1d_bias,
            ssm_state_pool=ssm_pool,
            dt_bias=self.dt_bias,
            a_neg=self._a_neg,
            d_skip=self.D,
            norm_weight=self.norm_weight,
            norm_eps=1e-5,
            num_heads=self.nheads,
            ngroups=self.ngroups,
            headdim=self.headdim,
            d_state=self.d_state,
            d_mlp=self.d_mlp,
            reset_first_step=reset_first,
            apply_silu=True,
        )
        return self.out_proj(y)


class _HNetSWAMixer(nn.Module):
    """Replicated local Sliding-Window Attention mixer (`T1` in 2-Stage H-Net)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        window_size: int,
        rotary_emb_dim: int,
        max_positions: int,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.window_size = int(window_size)
        self.ring_cap = (
            (self.window_size + 1) if self.window_size >= 0 else max_positions
        )
        self.rotary_emb_dim = int(rotary_emb_dim)
        self.scaling = float(self.head_dim**-0.5)
        self.fa_version = get_flash_attn_version() or 3

        self.Wqkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        if self.rotary_emb_dim > 0:
            cos, sin = _build_partial_rope_cache(self.rotary_emb_dim, max_positions)
            self.register_buffer("cos_table", cos, persistent=False)
            self.register_buffer("sin_table", sin, persistent=False)
        else:
            self.cos_table = None
            self.sin_table = None

    def step(
        self,
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        sink_slot: int,
        swa_pool: PagedSWACachePool,
    ) -> torch.Tensor:
        b_bkt = int(x.shape[0])
        valid = slot_ids >= 0
        write_slots = torch.where(valid, slot_ids.long(), sink_slot)

        qkv = self.Wqkv(x).view(b_bkt, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        cur_pos = torch.where(
            valid,
            swa_pool.seq_lens[write_slots],
            torch.zeros_like(swa_pool.seq_lens[write_slots]),
        )
        if self.cos_table is not None and self.sin_table is not None:
            pos_clamped = cur_pos.clamp(min=0, max=self.cos_table.shape[0] - 1).long()
            q, k = _apply_partial_neox_rope(
                q, k, self.cos_table[pos_clamped], self.sin_table[pos_clamped]
            )

        ctx = slot_paged_swa_step(
            slot_ids=slot_ids,
            q=q,
            k=k,
            v=v,
            kv_blocks=swa_pool.kv_blocks,
            block_table=swa_pool.block_table,
            seq_lens=swa_pool.seq_lens,
            scale=self.scaling,
            block_size=swa_pool.block_size,
        )
        out = self.out_proj(ctx.reshape(b_bkt, self.d_model))
        return torch.where(valid.unsqueeze(-1), out, torch.zeros_like(out))

    def scan_sequence(
        self,
        x_seq: torch.Tensor,
        slot_id: int,
        swa_pool: PagedSWACachePool,
    ) -> torch.Tensor:
        seq_len = int(x_seq.shape[0])
        if seq_len == 0:
            return x_seq
        qkv = self.Wqkv(x_seq).view(seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        start_pos = int(swa_pool.seq_lens[slot_id].item())
        end_pos = start_pos + seq_len
        swa_pool.ensure_capacity(slot_id, min(swa_pool.ring_cap, end_pos))
        bs = swa_pool.block_size
        ring_cap = swa_pool.ring_cap

        if self.cos_table is not None and self.sin_table is not None:
            pos_ids = torch.arange(
                start_pos, end_pos, device=x_seq.device, dtype=torch.long
            )
            pos_ids = pos_ids.clamp(max=self.cos_table.shape[0] - 1)
            q, k = _apply_partial_neox_rope(
                q, k, self.cos_table[pos_ids], self.sin_table[pos_ids]
            )

        if start_pos > 0:
            prev_n = min(
                start_pos, self.window_size if self.window_size >= 0 else ring_cap
            )
            prev_ring = (
                torch.arange(
                    start_pos - prev_n, start_pos, device=x_seq.device, dtype=torch.long
                )
                % ring_cap
            )
            prev_blks = swa_pool.block_table[slot_id, prev_ring // bs].to(torch.long)
            prev_offs = prev_ring % bs
            k_full = torch.cat([swa_pool.kv_blocks[prev_blks, prev_offs, 0], k], dim=0)
            v_full = torch.cat([swa_pool.kv_blocks[prev_blks, prev_offs, 1], v], dim=0)
        else:
            k_full, v_full = k, v

        keep = min(seq_len, ring_cap)
        write_ring = (
            torch.arange(end_pos - keep, end_pos, device=x_seq.device, dtype=torch.long)
            % ring_cap
        )
        w_blks = swa_pool.block_table[slot_id, write_ring // bs].to(torch.long)
        w_offs = write_ring % bs
        swa_pool.kv_blocks[w_blks, w_offs, 0] = k[seq_len - keep :]
        swa_pool.kv_blocks[w_blks, w_offs, 1] = v[seq_len - keep :]
        swa_pool.seq_lens[slot_id] = end_pos
        swa_pool.slot_upper[slot_id] = min(ring_cap, end_pos)

        total_k = int(k_full.shape[0])
        cu_q = torch.tensor([0, seq_len], device=x_seq.device, dtype=torch.int32)
        cu_k = torch.tensor([0, total_k], device=x_seq.device, dtype=torch.int32)
        out = torch.empty_like(q)
        win = [self.window_size, 0] if self.window_size >= 0 else [-1, -1]
        flash_attn_varlen_func(
            q=q.contiguous(),
            k=k_full.contiguous(),
            v=v_full.contiguous(),
            out=out,
            cu_seqlens_q=cu_q,
            max_seqlen_q=seq_len,
            cu_seqlens_k=cu_k,
            max_seqlen_k=total_k,
            softmax_scale=self.scaling,
            causal=True,
            window_size=win,
            fa_version=self.fa_version,
        )
        return self.out_proj(out.reshape(seq_len, self.d_model))


class _HNetLocalBlock(nn.Module):
    """Single block inside a local encoder/decoder stack."""

    def __init__(
        self,
        arch: str,
        d_model: int,
        d_intermediate: int,
        ssm_cfg: dict[str, Any],
        num_heads: int,
        rotary_emb_dim: int,
        window_size: int,
        max_positions: int,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.is_mamba = arch in ("m", "M")
        self.norm1 = _HNetRMSNorm(d_model, eps=1e-5)
        if self.is_mamba:
            self.mixer: nn.Module = _HNetMamba2Mixer(
                d_model=d_model,
                d_state=int(ssm_cfg.get("d_state", 128)),
                d_conv=int(ssm_cfg.get("d_conv", 4)),
                expand=int(ssm_cfg.get("expand", 2)),
            )
        else:
            self.mixer = _HNetSWAMixer(
                d_model=d_model,
                num_heads=num_heads,
                window_size=window_size,
                rotary_emb_dim=rotary_emb_dim,
                max_positions=max_positions,
            )
        if arch in ("M", "T"):
            self.norm2: _HNetRMSNorm | None = _HNetRMSNorm(d_model, eps=1e-5)
            self.mlp: _HNetLocalSwiGLU | None = _HNetLocalSwiGLU(
                d_model, d_intermediate
            )
        else:
            self.norm2 = None
            self.mlp = None


class _HNetIsotropicStack(nn.Module):
    """Local Isotropic encoder or decoder stack with slot-indexed persistent caches."""

    def __init__(
        self,
        layout_spec: str,
        d_model: int,
        d_intermediate: int,
        ssm_cfg: dict[str, Any],
        num_heads: int,
        rotary_emb_dim: int,
        window_size: int,
        max_positions: int,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        blocks: list[_HNetLocalBlock] = []
        for arch, count_s in re.findall(r"([mMtT])(\d+)", layout_spec):
            for _ in range(int(count_s)):
                blocks.append(
                    _HNetLocalBlock(
                        arch=arch,
                        d_model=d_model,
                        d_intermediate=d_intermediate,
                        ssm_cfg=ssm_cfg,
                        num_heads=num_heads,
                        rotary_emb_dim=rotary_emb_dim,
                        window_size=window_size,
                        max_positions=max_positions,
                    )
                )
        self.layers = nn.ModuleList(blocks)
        self.rmsnorm = _HNetRMSNorm(d_model, eps=1e-5)
        self.conv_pools: dict[int, torch.Tensor] = {}
        self.ssm_pools: dict[int, torch.Tensor] = {}
        self.swa_pools: dict[int, PagedSWACachePool] = {}

    def allocate_pools(
        self,
        n_pool: int,
        device: torch.device,
        dtype: torch.dtype,
        max_model_len: int = 4096,
    ) -> None:
        self.conv_pools.clear()
        self.ssm_pools.clear()
        self.swa_pools.clear()
        for idx, blk in enumerate(self.layers):
            if isinstance(blk.mixer, _HNetMamba2Mixer):
                mx = blk.mixer
                self.conv_pools[idx] = torch.zeros(
                    (n_pool, mx.d_conv_ch, mx.d_conv), device=device, dtype=dtype
                )
                self.ssm_pools[idx] = torch.zeros(
                    (n_pool, mx.nheads, mx.headdim, mx.d_state),
                    device=device,
                    dtype=dtype,
                )
            elif isinstance(blk.mixer, _HNetSWAMixer):
                sw = blk.mixer
                self.swa_pools[idx] = PagedSWACachePool(
                    max_slots=n_pool,
                    ring_cap=sw.ring_cap,
                    num_heads=sw.num_heads,
                    head_dim=sw.head_dim,
                    device=device,
                    dtype=dtype,
                    block_size=16,
                    max_model_len=max_model_len,
                )

    def ensure_swa_capacity(self, slot_ids: Sequence[int], extra_steps: int) -> None:
        if not self.swa_pools:
            return
        for pool in self.swa_pools.values():
            pool.ensure_capacity_batch(slot_ids, extra_steps)

    def reset_slot(self, slot_id: int) -> None:
        for p in self.conv_pools.values():
            p[slot_id].zero_()
        for p in self.ssm_pools.values():
            p[slot_id].zero_()
        for pool in self.swa_pools.values():
            pool.free_slot(slot_id)

    def refresh_derived_buffers(self) -> None:
        for blk in self.layers:
            if isinstance(blk.mixer, _HNetMamba2Mixer):
                blk.mixer.refresh_derived_buffers()

    def step(
        self, x: torch.Tensor, slot_ids: torch.Tensor, sink_slot: int
    ) -> torch.Tensor:
        valid = (slot_ids >= 0).unsqueeze(-1)
        h = torch.where(valid, x, torch.zeros_like(x))
        residual: torch.Tensor | None = None
        for idx, blk in enumerate(self.layers):
            h, residual = blk.norm1.prenorm(h, residual)
            if isinstance(blk.mixer, _HNetMamba2Mixer):
                h = blk.mixer.step(
                    h, slot_ids, self.conv_pools[idx], self.ssm_pools[idx]
                )
            else:
                assert isinstance(blk.mixer, _HNetSWAMixer)
                h = blk.mixer.step(h, slot_ids, sink_slot, self.swa_pools[idx])
            if blk.norm2 is not None and blk.mlp is not None:
                h, residual = blk.norm2.prenorm(h, residual)
                h = blk.mlp(h)
        out = self.rmsnorm.post_final(h, residual)
        return torch.where(valid, out, torch.zeros_like(out))

    def scan_sequence(
        self, x_seq: torch.Tensor, slot_id: int, reset_first: bool
    ) -> torch.Tensor:
        h = x_seq
        residual: torch.Tensor | None = None
        for idx, blk in enumerate(self.layers):
            h, residual = blk.norm1.prenorm(h, residual)
            if isinstance(blk.mixer, _HNetMamba2Mixer):
                h = blk.mixer.scan_sequence(
                    h, slot_id, self.conv_pools[idx], self.ssm_pools[idx], reset_first
                )
            else:
                assert isinstance(blk.mixer, _HNetSWAMixer)
                h = blk.mixer.scan_sequence(h, slot_id, self.swa_pools[idx])
            if blk.norm2 is not None and blk.mlp is not None:
                h, residual = blk.norm2.prenorm(h, residual)
                h = blk.mlp(h)
        return self.rmsnorm.post_final(h, residual)


class _HNetCosineRouter(nn.Module):
    """Cosine dissimilarity boundary router matching `hnet.modules.dc.RoutingModule`."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.q_proj_layer = nn.Linear(d_model, d_model, bias=False)
        self.k_proj_layer = nn.Linear(d_model, d_model, bias=False)

    def step(
        self,
        slot_ids: torch.Tensor,
        sink_slot: int,
        h_cur: torch.Tensor,
        last_h_pool: torch.Tensor,
        seen_pool: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        write_slots = torch.where(slot_ids >= 0, slot_ids.long(), sink_slot)
        q_prev = self.q_proj_layer(last_h_pool[write_slots])
        k_cur = self.k_proj_layer(h_cur)
        return fused_cosine_router_step(
            slot_ids, h_cur, q_prev, k_cur, last_h_pool, seen_pool
        )

    def scan_sequence(
        self,
        slot_id: int,
        h_seq: torch.Tensor,
        last_h_pool: torch.Tensor,
        seen_pool: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = int(h_seq.shape[0])
        if seq_len == 0:
            empty_b = torch.zeros((0,), device=h_seq.device, dtype=torch.bool)
            empty_p = torch.zeros((0,), device=h_seq.device, dtype=torch.float32)
            return empty_b, empty_p

        prev_all = torch.cat([last_h_pool[slot_id : slot_id + 1], h_seq[:-1]], dim=0)
        q_norm = F.normalize(self.q_proj_layer(prev_all).float(), dim=-1, eps=1e-12)
        k_norm = F.normalize(self.k_proj_layer(h_seq).float(), dim=-1, eps=1e-12)
        cos_sim = (q_norm * k_norm).sum(dim=-1)
        probs = torch.clamp((1.0 - cos_sim) * 0.5, min=0.0, max=1.0)
        if not bool(seen_pool[slot_id].item()):
            probs[0] = 1.0
        last_h_pool[slot_id].copy_(h_seq[-1])
        seen_pool[slot_id] = True
        return probs > 0.5, probs


class _HNetGlobalLayer(nn.Module):
    """Tensor-parallel innermost Global Isotropic Transformer block (`T24` / `T27`)."""

    def __init__(
        self,
        d_model: int,
        d_intermediate: int,
        num_heads: int,
        window_size: int,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        assert num_heads % tp_size == 0
        self.d_model = int(d_model)
        self.total_num_heads = int(num_heads)
        self.num_heads = self.total_num_heads // tp_size
        self.head_dim = self.d_model // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_heads * self.head_dim
        self.scaling = float(self.head_dim**-0.5)
        self.d_ff = _round_multiple(d_intermediate, 128)
        self.sliding_window_tuple: tuple[int, int] | None = (
            (int(window_size), 0) if int(window_size) >= 0 else None
        )

        self.norm1 = _HNetRMSNorm(self.d_model, eps=1e-5)
        self.qkv_proj = QKVParallelLinear(
            hidden_size=self.d_model,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.attn = ChunkClockAttention(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            scale=self.scaling,
            num_kv_heads=self.num_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=int(window_size) + 1
            if int(window_size) >= 0
            else None,
            prefix=f"{prefix}.attn",
        )
        self.out_proj = RowParallelLinear(
            input_size=self.d_model,
            output_size=self.d_model,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        self.norm2 = _HNetRMSNorm(self.d_model, eps=1e-5)
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=self.d_model,
            output_sizes=[self.d_ff, self.d_ff],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.act_fn = SiluAndMul()
        self.fc2 = RowParallelLinear(
            input_size=self.d_ff,
            output_size=self.d_model,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2",
        )

    def project_qkv_and_rope(
        self,
        h: torch.Tensor,
        residual: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        normed, residual = self.norm1.prenorm(h, residual)
        qkv, _ = self.qkv_proj(normed)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        n_tok = q.shape[0]
        q = q.view(n_tok, self.num_heads, self.head_dim)
        k = k.view(n_tok, self.num_heads, self.head_dim)
        v = v.view(n_tok, self.num_heads, self.head_dim)
        q, k = _apply_partial_neox_rope(q, k, cos, sin)
        return q, k, v, residual

    def finish_layer(
        self,
        attn_ctx: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, _ = self.out_proj(attn_ctx.reshape(-1, self.q_size))
        h_norm2, residual = self.norm2.prenorm(attn_out, residual)
        gate_up, _ = self.gate_up_proj(h_norm2)
        mlp_out, _ = self.fc2(self.act_fn(gate_up))
        return mlp_out, residual


class HNetForCausalLM(nn.Module):
    """Native vLLM dynamic-chunking model for 1-Stage and 2-Stage H-Net checkpoints."""

    fall_back_to_pt_during_load = True

    @classmethod
    def get_model_state_cls(cls) -> type[DynamicChunkModelState]:
        return DynamicChunkModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        cfg = vllm_config.model_config.hf_config
        assert isinstance(cfg, HNetConfig) or getattr(cfg, "model_type", "") == "hnet"
        self.config = cfg
        self.dtype = vllm_config.model_config.dtype
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()

        arch = cfg.arch_layout
        d_stages = list(getattr(cfg, "d_model_stages", None) or cfg.d_model)
        d_ff_stages = list(
            getattr(cfg, "d_intermediate_stages", None) or cfg.d_intermediate
        )
        ssm_cfg = dict(cfg.ssm_cfg)
        attn_cfg = dict(cfg.attn_cfg)
        max_pos = int(cfg.max_position_embeddings)

        self.is_two_stage = int(getattr(cfg, "num_stages", len(d_stages) - 1)) == 2
        self.eos_byte_id = int(cfg.eos_token_id)
        self.d0 = int(d_stages[0])
        self.embeddings = nn.Embedding(int(cfg.vocab_size), self.d0)
        self.lm_head = nn.Linear(self.d0, int(cfg.vocab_size), bias=False)

        # Stage-0 byte encoder / router / residual / decoder
        self.s0_encoder = _HNetIsotropicStack(
            layout_spec=str(arch[0]),
            d_model=self.d0,
            d_intermediate=int(d_ff_stages[0]),
            ssm_cfg=ssm_cfg,
            num_heads=int(_stage_scalar(attn_cfg, "num_heads", 0, 16)),
            rotary_emb_dim=int(_stage_scalar(attn_cfg, "rotary_emb_dim", 0, 32)),
            window_size=int(_stage_scalar(attn_cfg, "window_size", 0, 1023)),
            max_positions=max_pos,
        )
        self.s0_router = _HNetCosineRouter(self.d0)
        self.s0_residual_proj = nn.Linear(
            self.d0, self.d0, bias=True, dtype=torch.float32
        )
        self.s0_decoder = _HNetIsotropicStack(
            layout_spec=str(arch[2]),
            d_model=self.d0,
            d_intermediate=int(d_ff_stages[0]),
            ssm_cfg=ssm_cfg,
            num_heads=int(_stage_scalar(attn_cfg, "num_heads", 0, 16)),
            rotary_emb_dim=int(_stage_scalar(attn_cfg, "rotary_emb_dim", 0, 32)),
            window_size=int(_stage_scalar(attn_cfg, "window_size", 0, 1023)),
            max_positions=max_pos,
        )

        if not self.is_two_stage:
            self.s1_encoder: _HNetIsotropicStack | None = None
            self.s1_router: _HNetCosineRouter | None = None
            self.s1_residual_proj: nn.Linear | None = None
            self.s1_decoder: _HNetIsotropicStack | None = None
            self.s1_pad_dimension: nn.Parameter | None = None
            self.d1 = int(d_stages[1])
            self.d_glob = self.d1
            inner_spec = str(arch[1][0])
            glob_stage_idx = 1
            pad_glob = self.d_glob - self.d0
            self.expected_boundary_prob = 0.21
        else:
            s1_arch = arch[1]
            self.d1 = int(d_stages[1])
            self.d_glob = int(d_stages[2])
            pad_s1 = self.d1 - self.d0
            self.s1_pad_dimension = (
                nn.Parameter(torch.zeros(pad_s1)) if pad_s1 > 0 else None
            )
            self.s1_encoder = _HNetIsotropicStack(
                layout_spec=str(s1_arch[0]),
                d_model=self.d1,
                d_intermediate=int(d_ff_stages[1]),
                ssm_cfg=ssm_cfg,
                num_heads=int(_stage_scalar(attn_cfg, "num_heads", 1, 16)),
                rotary_emb_dim=int(_stage_scalar(attn_cfg, "rotary_emb_dim", 1, 48)),
                window_size=int(_stage_scalar(attn_cfg, "window_size", 1, 1023)),
                max_positions=max_pos,
            )
            self.s1_router = _HNetCosineRouter(self.d1)
            self.s1_residual_proj = nn.Linear(
                self.d1, self.d1, bias=True, dtype=torch.float32
            )
            self.s1_decoder = _HNetIsotropicStack(
                layout_spec=str(s1_arch[2]),
                d_model=self.d1,
                d_intermediate=int(d_ff_stages[1]),
                ssm_cfg=ssm_cfg,
                num_heads=int(_stage_scalar(attn_cfg, "num_heads", 1, 16)),
                rotary_emb_dim=int(_stage_scalar(attn_cfg, "rotary_emb_dim", 1, 48)),
                window_size=int(_stage_scalar(attn_cfg, "window_size", 1, 1023)),
                max_positions=max_pos,
            )
            inner_spec = str(s1_arch[1][0])
            glob_stage_idx = 2
            pad_glob = self.d_glob - self.d1
            self.expected_boundary_prob = 0.11

        self.glob_pad_dimension = (
            nn.Parameter(torch.zeros(pad_glob)) if pad_glob > 0 else None
        )
        n_glob = sum(int(n) for n in re.findall(r"[tT](\d+)", inner_spec))
        self.num_global_layers = n_glob
        glob_heads = int(_stage_scalar(attn_cfg, "num_heads", glob_stage_idx, 16))
        glob_ro_dim = int(_stage_scalar(attn_cfg, "rotary_emb_dim", glob_stage_idx, 64))
        glob_win = int(_stage_scalar(attn_cfg, "window_size", glob_stage_idx, -1))
        glob_ff = int(d_ff_stages[glob_stage_idx])

        self.global_layers = nn.ModuleList(
            [
                _HNetGlobalLayer(
                    d_model=self.d_glob,
                    d_intermediate=glob_ff,
                    num_heads=glob_heads,
                    window_size=glob_win,
                    cache_config=vllm_config.cache_config,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.global_layers.{i}"
                    if prefix
                    else f"global_layers.{i}",
                )
                for i in range(n_glob)
            ]
        )
        self.global_rmsnorm = _HNetRMSNorm(self.d_glob, eps=1e-5)

        cos_g, sin_g = _build_partial_rope_cache(glob_ro_dim, max_pos)
        self.register_buffer("glob_cos", cos_g, persistent=False)
        self.register_buffer("glob_sin", sin_g, persistent=False)

        self.max_slots = 0
        self.sink_slot = 0
        self.slot_cur_byte = torch.empty(0)
        self.s0_router_last_h = torch.empty(0)
        self.s0_router_seen = torch.empty(0)
        self.s0_ema_last = torch.empty(0)
        self.s0_staged_h = torch.empty(0)
        self.s0_staged_res = torch.empty(0)
        self.s0_staged_prob = torch.empty(0)
        self.s1_router_last_h = torch.empty(0)
        self.s1_router_seen = torch.empty(0)
        self.s1_ema_last = torch.empty(0)
        self.s1_staged_h = torch.empty(0)
        self.s1_staged_res = torch.empty(0)
        self.s1_staged_prob = torch.empty(0)
        self.s1_has_prefilled = torch.empty(0)

    def _pad_up(self, x: torch.Tensor, pad_param: nn.Parameter | None) -> torch.Tensor:
        if pad_param is None:
            return x
        pad = pad_param.to(dtype=x.dtype).expand(x.shape[:-1] + (-1,))
        return torch.cat([x, pad], dim=-1)

    def allocate_slot_pools(self, max_slots: int, device: torch.device) -> None:
        self.max_slots = int(max_slots)
        self.sink_slot = int(max_slots)
        n_pool = self.max_slots + 1

        self.s0_encoder.allocate_pools(n_pool, device, self.dtype)
        self.s0_decoder.allocate_pools(n_pool, device, self.dtype)
        self.slot_cur_byte = torch.zeros((n_pool,), device=device, dtype=torch.long)
        self.s0_router_last_h = torch.zeros(
            (n_pool, self.d0), device=device, dtype=self.dtype
        )
        self.s0_router_seen = torch.zeros((n_pool,), device=device, dtype=torch.bool)
        self.s0_ema_last = torch.zeros(
            (n_pool, self.d0), device=device, dtype=self.dtype
        )
        self.s0_staged_h = torch.zeros(
            (n_pool, self.d0), device=device, dtype=self.dtype
        )
        self.s0_staged_res = torch.zeros(
            (n_pool, self.d0), device=device, dtype=torch.float32
        )
        self.s0_staged_prob = torch.zeros((n_pool,), device=device, dtype=torch.float32)
        self.rng_step = torch.zeros((1,), device=device, dtype=torch.int64)

        max_len = int(self.vllm_config.model_config.max_model_len)
        if self.is_two_stage:
            assert self.s1_encoder is not None and self.s1_decoder is not None
            self.s1_encoder.allocate_pools(
                n_pool, device, self.dtype, max_model_len=max_len
            )
            self.s1_decoder.allocate_pools(
                n_pool, device, self.dtype, max_model_len=max_len
            )
            self.s1_router_last_h = torch.zeros(
                (n_pool, self.d1), device=device, dtype=self.dtype
            )
            self.s1_router_seen = torch.zeros(
                (n_pool,), device=device, dtype=torch.bool
            )
            self.s1_ema_last = torch.zeros(
                (n_pool, self.d1), device=device, dtype=self.dtype
            )
            self.s1_staged_h = torch.zeros(
                (n_pool, self.d1), device=device, dtype=self.dtype
            )
            self.s1_staged_res = torch.zeros(
                (n_pool, self.d1), device=device, dtype=torch.float32
            )
            self.s1_staged_prob = torch.zeros(
                (n_pool,), device=device, dtype=torch.float32
            )
            self.s1_has_prefilled = torch.zeros(
                (n_pool,), device=device, dtype=torch.bool
            )

    def reset_slot(self, slot_id: int) -> None:
        if self.max_slots == 0 or slot_id >= self.max_slots:
            return
        self.s0_encoder.reset_slot(slot_id)
        self.s0_decoder.reset_slot(slot_id)
        self.slot_cur_byte[slot_id].zero_()
        self.s0_router_last_h[slot_id].zero_()
        self.s0_router_seen[slot_id].fill_(False)
        self.s0_ema_last[slot_id].zero_()
        self.s0_staged_h[slot_id].zero_()
        self.s0_staged_res[slot_id].zero_()
        self.s0_staged_prob[slot_id].zero_()
        if self.is_two_stage:
            assert self.s1_encoder is not None and self.s1_decoder is not None
            self.s1_encoder.reset_slot(slot_id)
            self.s1_decoder.reset_slot(slot_id)
            self.s1_router_last_h[slot_id].zero_()
            self.s1_router_seen[slot_id].fill_(False)
            self.s1_ema_last[slot_id].zero_()
            self.s1_staged_h[slot_id].zero_()
            self.s1_staged_res[slot_id].zero_()
            self.s1_staged_prob[slot_id].zero_()
            self.s1_has_prefilled[slot_id].fill_(False)

    def prepare_decode_slots(self, slot_ids: Sequence[int], extra_steps: int) -> None:
        if not self.is_two_stage:
            return
        assert self.s1_encoder is not None and self.s1_decoder is not None
        self.s1_encoder.ensure_swa_capacity(slot_ids, extra_steps)
        self.s1_decoder.ensure_swa_capacity(slot_ids, extra_steps)

    def prefill_batch(
        self,
        slot_ids: Sequence[int],
        byte_slices: Sequence[torch.Tensor],
        is_first_slices: Sequence[bool],
        is_last_slices: Sequence[bool],
        temperatures: Sequence[float],
        chunk_lens_pool: torch.Tensor,
        prefill_attn: GlobalPrefillRunner,
    ) -> tuple[list[int], list[int]]:
        device = chunk_lens_pool.device
        per_req: list[dict[str, Any]] = []
        inner_embs: list[torch.Tensor] = []
        pos_list: list[torch.Tensor] = []
        tok_sid_list: list[torch.Tensor] = []
        seqused_k_list: list[int] = []
        active_sids: list[int] = []
        cu_list: list[int] = [0]
        max_inner = 0
        max_seqlen_k = 0

        for sid_raw, raw_slice, is_first, is_last, temp in zip(
            slot_ids, byte_slices, is_first_slices, is_last_slices, temperatures
        ):
            sid = int(sid_raw)
            if is_first:
                self.reset_slot(sid)
                chunk_lens_pool[sid] = 0
            seq = raw_slice.to(device=device, dtype=torch.long)
            s_len = int(seq.numel())
            if s_len == 0:
                per_req.append(
                    {
                        "sid": sid,
                        "empty": True,
                        "is_last": is_last,
                        "n_inner": 0,
                        "temp": float(temp),
                    }
                )
                continue

            emb = self.embeddings(seq)
            h0_enc = self.s0_encoder.scan_sequence(emb, sid, reset_first=is_first)
            res0 = F.linear(
                h0_enc.float(),
                self.s0_residual_proj.weight.float(),
                self.s0_residual_proj.bias.float(),
            )
            b0_mask, p0_vec = self.s0_router.scan_sequence(
                sid, h0_enc, self.s0_router_last_h, self.s0_router_seen
            )
            idx0 = torch.nonzero(b0_mask, as_tuple=False).squeeze(-1)
            n_sub = int(idx0.numel())
            start_chunk = int(chunk_lens_pool[sid].item())

            if not self.is_two_stage:
                n_inner = n_sub
                if n_inner > 0:
                    inner_embs.append(
                        self._pad_up(h0_enc[idx0], self.glob_pad_dimension)
                    )
                req_rec: dict[str, Any] = {
                    "sid": sid,
                    "empty": False,
                    "is_first": is_first,
                    "is_last": is_last,
                    "temp": float(temp),
                    "res0": res0,
                    "b0_mask": b0_mask,
                    "p0_vec": p0_vec,
                    "n_inner": n_inner,
                }
            else:
                assert (
                    self.s1_encoder is not None
                    and self.s1_router is not None
                    and self.s1_residual_proj is not None
                )
                s1_first = not bool(self.s1_has_prefilled[sid].item())
                if n_sub > 0:
                    x1 = self._pad_up(h0_enc[idx0], self.s1_pad_dimension)
                    h1_enc = self.s1_encoder.scan_sequence(
                        x1, sid, reset_first=s1_first
                    )
                    res1 = F.linear(
                        h1_enc.float(),
                        self.s1_residual_proj.weight.float(),
                        self.s1_residual_proj.bias.float(),
                    )
                    b1_mask, p1_vec = self.s1_router.scan_sequence(
                        sid, h1_enc, self.s1_router_last_h, self.s1_router_seen
                    )
                    idx1 = torch.nonzero(b1_mask, as_tuple=False).squeeze(-1)
                    n_inner = int(idx1.numel())
                    if n_inner > 0:
                        inner_embs.append(
                            self._pad_up(h1_enc[idx1], self.glob_pad_dimension)
                        )
                else:
                    res1, b1_mask, p1_vec, n_inner = None, None, None, 0
                req_rec = {
                    "sid": sid,
                    "empty": False,
                    "is_first": is_first,
                    "is_last": is_last,
                    "temp": float(temp),
                    "res0": res0,
                    "b0_mask": b0_mask,
                    "p0_vec": p0_vec,
                    "n_sub": n_sub,
                    "s1_first": s1_first,
                    "res1": res1,
                    "b1_mask": b1_mask,
                    "p1_vec": p1_vec,
                    "n_inner": n_inner,
                }

            if n_inner > 0:
                end_chunk = start_chunk + n_inner
                c_pos = torch.arange(
                    start_chunk, end_chunk, device=device, dtype=torch.long
                )
                pos_list.append(c_pos)
                tok_sid_list.append(
                    torch.full((n_inner,), sid, device=device, dtype=torch.long)
                )
                seqused_k_list.append(end_chunk)
                active_sids.append(sid)
                cu_list.append(cu_list[-1] + n_inner)
                if n_inner > max_inner:
                    max_inner = n_inner
                if end_chunk > max_seqlen_k:
                    max_seqlen_k = end_chunk
                chunk_lens_pool[sid] = end_chunk

            per_req.append(req_rec)

        total_inner = cu_list[-1]
        if total_inner > 0:
            h_g = torch.cat(inner_embs, dim=0)
            pos_ids = torch.cat(pos_list, dim=0).clamp(max=self.glob_cos.shape[0] - 1)
            tok_sids = torch.cat(tok_sid_list, dim=0)
            cu_seqlens = torch.tensor(cu_list, device=device, dtype=torch.int32)
            seqused_k = torch.tensor(seqused_k_list, device=device, dtype=torch.int32)
            active_sids_t = torch.tensor(active_sids, device=device, dtype=torch.long)
            cos = self.glob_cos[pos_ids]
            sin = self.glob_sin[pos_ids]

            residual: torch.Tensor | None = None
            for l_idx, layer in enumerate(self.global_layers):
                q, k, v, residual = layer.project_qkv_and_rope(h_g, residual, cos, sin)
                attn_ctx = prefill_attn(
                    l_idx,
                    q,
                    k,
                    v,
                    cu_seqlens,
                    max_inner,
                    seqused_k,
                    max_seqlen_k,
                    active_sids_t,
                    tok_sids,
                    pos_ids,
                    layer.sliding_window_tuple,
                )
                h_g, residual = layer.finish_layer(attn_ctx, residual)
            g_all = self.global_rmsnorm.post_final(h_g, residual)
        else:
            g_all = None

        new_chunks_out: list[int] = []
        first_tokens_out: list[int] = []
        ne_cursor = 0

        for item in per_req:
            if item["empty"]:
                new_chunks_out.append(0)
                first_tokens_out.append(-1)
                continue

            sid = item["sid"]
            n_inner = item["n_inner"]
            if n_inner > 0 and g_all is not None:
                a, b = cu_list[ne_cursor], cu_list[ne_cursor + 1]
                ne_cursor += 1
                g_slice: torch.Tensor | None = g_all[a:b]
            else:
                g_slice = None

            if not self.is_two_stage:
                g_d0 = g_slice[:, : self.d0] if g_slice is not None else None
                dechunk0 = ema_scan_slice(
                    g_d0, item["b0_mask"], item["p0_vec"], self.s0_ema_last, sid
                )
            else:
                assert self.s1_decoder is not None
                if item["n_sub"] > 0:
                    g_d1 = g_slice[:, : self.d1] if g_slice is not None else None
                    dechunk1 = ema_scan_slice(
                        g_d1, item["b1_mask"], item["p1_vec"], self.s1_ema_last, sid
                    )
                    comb1 = (dechunk1.float() + item["res1"]).to(self.dtype)
                    s1_dec = self.s1_decoder.scan_sequence(
                        comb1, sid, reset_first=item["s1_first"]
                    )
                    self.s1_has_prefilled[sid] = True
                    s1_d0: torch.Tensor | None = s1_dec[:, : self.d0]
                else:
                    s1_d0 = None
                dechunk0 = ema_scan_slice(
                    s1_d0, item["b0_mask"], item["p0_vec"], self.s0_ema_last, sid
                )

            comb0 = (dechunk0.float() + item["res0"]).to(self.dtype)
            h0_dec = self.s0_decoder.scan_sequence(
                comb0, sid, reset_first=item["is_first"]
            )
            new_chunks_out.append(n_inner)

            if not item["is_last"]:
                first_tokens_out.append(-1)
                continue

            logits = self.lm_head(h0_dec[-1:])
            temp_t = torch.tensor([item["temp"]], device=device, dtype=torch.float32)
            tok_1 = _sample_byte(logits, temp_t, self.rng_step)
            tok_int = int(tok_1[0].item())
            self.slot_cur_byte[sid] = tok_int
            first_tokens_out.append(tok_int)

        return new_chunks_out, first_tokens_out

    def local_pre_step(self, slot_ids: torch.Tensor) -> torch.Tensor:
        valid = slot_ids >= 0
        write_slots = torch.where(valid, slot_ids.long(), self.sink_slot)
        cur_bytes = torch.where(
            valid, self.slot_cur_byte[write_slots], torch.zeros_like(write_slots)
        )

        emb = self.embeddings(cur_bytes)
        h0 = self.s0_encoder.step(emb, slot_ids, self.sink_slot)
        res0 = F.linear(
            h0.float(),
            self.s0_residual_proj.weight.float(),
            self.s0_residual_proj.bias.float(),
        )
        b0_mask, p0_prob = self.s0_router.step(
            slot_ids, self.sink_slot, h0, self.s0_router_last_h, self.s0_router_seen
        )

        self.s0_staged_h[write_slots] = torch.where(
            valid.unsqueeze(-1), h0, self.s0_staged_h[write_slots]
        )
        self.s0_staged_res[write_slots] = torch.where(
            valid.unsqueeze(-1), res0, self.s0_staged_res[write_slots]
        )
        self.s0_staged_prob[write_slots] = torch.where(
            valid, p0_prob, self.s0_staged_prob[write_slots]
        )
        return valid & b0_mask

    def stage1_pre_step(self, slot_ids: torch.Tensor) -> torch.Tensor:
        if not self.is_two_stage:
            return torch.zeros_like(slot_ids, dtype=torch.bool)
        assert (
            self.s1_encoder is not None
            and self.s1_router is not None
            and self.s1_residual_proj is not None
        )
        valid = slot_ids >= 0
        write_slots = torch.where(valid, slot_ids.long(), self.sink_slot)

        x1 = self._pad_up(self.s0_staged_h[write_slots], self.s1_pad_dimension)
        h1 = self.s1_encoder.step(x1, slot_ids, self.sink_slot)
        res1 = F.linear(
            h1.float(),
            self.s1_residual_proj.weight.float(),
            self.s1_residual_proj.bias.float(),
        )
        b1_mask, p1_prob = self.s1_router.step(
            slot_ids, self.sink_slot, h1, self.s1_router_last_h, self.s1_router_seen
        )

        self.s1_staged_h[write_slots] = torch.where(
            valid.unsqueeze(-1), h1, self.s1_staged_h[write_slots]
        )
        self.s1_staged_res[write_slots] = torch.where(
            valid.unsqueeze(-1), res1, self.s1_staged_res[write_slots]
        )
        self.s1_staged_prob[write_slots] = torch.where(
            valid, p1_prob, self.s1_staged_prob[write_slots]
        )
        return valid & b1_mask

    def global_step(
        self,
        slot_ids: torch.Tensor,
        positions: torch.Tensor,
        decode_attn: GlobalDecodeRunner,
    ) -> None:
        valid = slot_ids >= 0
        write_slots = torch.where(valid, slot_ids.long(), self.sink_slot)
        src_h = (
            self.s1_staged_h[write_slots]
            if self.is_two_stage
            else self.s0_staged_h[write_slots]
        )
        x_g = self._pad_up(src_h, self.glob_pad_dimension)
        x_g = torch.where(valid.unsqueeze(-1), x_g, 0.0)

        pos_clamped = positions.clamp(min=0, max=self.glob_cos.shape[0] - 1).long()
        cos = self.glob_cos[pos_clamped]
        sin = self.glob_sin[pos_clamped]

        h = x_g
        residual: torch.Tensor | None = None
        for l_idx, layer in enumerate(self.global_layers):
            q, k, v, residual = layer.project_qkv_and_rope(h, residual, cos, sin)
            attn_ctx = decode_attn(l_idx, q, k, v)
            h, residual = layer.finish_layer(attn_ctx, residual)
        g_out = self.global_rmsnorm.post_final(h, residual)

        if not self.is_two_stage:
            fused_ema_dechunk_step(
                slot_ids, g_out[:, : self.d0], self.s0_staged_prob, self.s0_ema_last
            )
        else:
            fused_ema_dechunk_step(
                slot_ids, g_out[:, : self.d1], self.s1_staged_prob, self.s1_ema_last
            )

    def stage1_post_step(self, slot_ids: torch.Tensor) -> None:
        if not self.is_two_stage:
            return
        assert self.s1_decoder is not None
        valid = slot_ids >= 0
        write_slots = torch.where(valid, slot_ids.long(), self.sink_slot)
        comb1 = (
            self.s1_ema_last[write_slots].float() + self.s1_staged_res[write_slots]
        ).to(self.dtype)
        s1_dec = self.s1_decoder.step(comb1, slot_ids, self.sink_slot)
        fused_ema_dechunk_step(
            slot_ids, s1_dec[:, : self.d0], self.s0_staged_prob, self.s0_ema_last
        )

    def local_post_step(
        self,
        slot_ids: torch.Tensor,
        temperatures: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = slot_ids >= 0
        write_slots = torch.where(valid, slot_ids.long(), self.sink_slot)
        comb0 = (
            self.s0_ema_last[write_slots].float() + self.s0_staged_res[write_slots]
        ).to(self.dtype)
        h_dec = self.s0_decoder.step(comb0, slot_ids, self.sink_slot)
        logits = self.lm_head(h_dec)
        next_byte = _sample_byte(logits, temperatures, self.rng_step)
        is_eos = valid & (next_byte == self.eos_byte_id)
        self.slot_cur_byte[write_slots] = torch.where(
            valid, next_byte.long(), self.slot_cur_byte[write_slots]
        )
        return next_byte, is_eos

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            return inputs_embeds
        assert input_ids is not None
        return torch.zeros(
            (input_ids.shape[0], self.d0), device=input_ids.device, dtype=self.dtype
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-1] >= self.d0:
            return self.lm_head(hidden_states[:, : self.d0])
        return torch.zeros(
            (
                hidden_states.shape[0],
                int(self.vllm_config.model_config.hf_config.vocab_size),
            ),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    def _load_local_stack_weight(
        self,
        stack: _HNetIsotropicStack,
        stack_name: str,
        sub_key: str,
        weight: torch.Tensor,
        loaded: set[str],
    ) -> None:
        if sub_key == "rmsnorm.weight":
            default_weight_loader(stack.rmsnorm.weight, weight)
            loaded.add(f"{stack_name}.rmsnorm.weight")
            return
        if not sub_key.startswith("layers."):
            return
        parts = sub_key.split(".", 2)
        if len(parts) < 3:
            return
        l_idx = int(parts[1])
        rest = parts[2]
        blk = stack.layers[l_idx]
        local_map: dict[str, str] = {
            "norm1.weight": "norm1.weight",
            "norm2.weight": "norm2.weight",
            "mlp.fc1.weight": "mlp.fc1.weight",
            "mlp.fc2.weight": "mlp.fc2.weight",
            "mixer.in_proj.weight": "mixer.in_proj.weight",
            "mixer.conv1d.weight": "mixer.conv1d_weight",
            "mixer.conv1d.bias": "mixer.conv1d_bias",
            "mixer.dt_bias": "mixer.dt_bias",
            "mixer.A_log": "mixer.A_log",
            "mixer.D": "mixer.D",
            "mixer.norm.weight": "mixer.norm_weight",
            "mixer.out_proj.weight": "mixer.out_proj.weight",
            "mixer.Wqkv.weight": "mixer.Wqkv.weight",
        }
        target_attr = local_map.get(rest)
        if target_attr is None:
            return
        params = dict(blk.named_parameters())
        default_weight_loader(params[target_attr], weight)
        loaded.add(f"{stack_name}.layers.{l_idx}.{target_attr}")

    def _load_global_weight(
        self, sub_key: str, weight: torch.Tensor, loaded: set[str]
    ) -> None:
        if sub_key == "rmsnorm.weight":
            default_weight_loader(self.global_rmsnorm.weight, weight)
            loaded.add("global_rmsnorm.weight")
            return
        if not sub_key.startswith("layers."):
            return
        parts = sub_key.split(".", 2)
        l_idx = int(parts[1])
        rest = parts[2]
        layer = self.global_layers[l_idx]
        p_prefix = f"global_layers.{l_idx}"

        if rest == "norm1.weight":
            default_weight_loader(layer.norm1.weight, weight)
            loaded.add(f"{p_prefix}.norm1.weight")
        elif rest == "norm2.weight":
            default_weight_loader(layer.norm2.weight, weight)
            loaded.add(f"{p_prefix}.norm2.weight")
        elif rest == "mixer.Wqkv.weight":
            q_w, k_w, v_w = weight.chunk(3, dim=0)
            param = layer.qkv_proj.weight
            for shard_id, shard_w in (("q", q_w), ("k", k_w), ("v", v_w)):
                param.weight_loader(param, shard_w, shard_id)
            loaded.add(f"{p_prefix}.qkv_proj.weight")
        elif rest == "mixer.out_proj.weight":
            param = layer.out_proj.weight
            param.weight_loader(param, weight)
            loaded.add(f"{p_prefix}.out_proj.weight")
        elif rest == "mlp.fc1.weight":
            # H-Net SwiGLU packs `[up, gate]`; vLLM SiluAndMul expects `[gate, up]`.
            up_w, gate_w = weight.chunk(2, dim=0)
            param = layer.gate_up_proj.weight
            param.weight_loader(param, gate_w, 0)
            param.weight_loader(param, up_w, 1)
            loaded.add(f"{p_prefix}.gate_up_proj.weight")
        elif rest == "mlp.fc2.weight":
            param = layer.fc2.weight
            param.weight_loader(param, weight)
            loaded.add(f"{p_prefix}.fc2.weight")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        glob_prefix = (
            "backbone.main_network.main_network.main_network."
            if self.is_two_stage
            else "backbone.main_network.main_network."
        )
        glob_pad_key = (
            "backbone.main_network.main_network.pad_dimension"
            if self.is_two_stage
            else "backbone.main_network.pad_dimension"
        )

        for name, w in weights:
            if name in ("embeddings.weight", "lm_head.weight"):
                default_weight_loader(params[name], w)
                loaded.add(name)
            elif name == glob_pad_key and self.glob_pad_dimension is not None:
                default_weight_loader(self.glob_pad_dimension, w)
                loaded.add("glob_pad_dimension")
            elif name.startswith(glob_prefix):
                self._load_global_weight(name[len(glob_prefix) :], w, loaded)
            elif name.startswith("backbone.encoder."):
                sub = name[len("backbone.encoder.") :]
                self._load_local_stack_weight(
                    self.s0_encoder, "s0_encoder", sub, w, loaded
                )
            elif name.startswith("backbone.decoder."):
                sub = name[len("backbone.decoder.") :]
                self._load_local_stack_weight(
                    self.s0_decoder, "s0_decoder", sub, w, loaded
                )
            elif name.startswith("backbone.routing_module."):
                sub = "s0_router." + name[len("backbone.routing_module.") :]
                default_weight_loader(params[sub], w)
                loaded.add(sub)
            elif name.startswith("backbone.residual_proj."):
                sub = "s0_residual_proj." + name[len("backbone.residual_proj.") :]
                default_weight_loader(params[sub], w)
                loaded.add(sub)
            elif self.is_two_stage:
                assert self.s1_encoder is not None and self.s1_decoder is not None
                if (
                    name == "backbone.main_network.pad_dimension"
                    and self.s1_pad_dimension is not None
                ):
                    default_weight_loader(self.s1_pad_dimension, w)
                    loaded.add("s1_pad_dimension")
                elif name.startswith("backbone.main_network.encoder."):
                    sub = name[len("backbone.main_network.encoder.") :]
                    self._load_local_stack_weight(
                        self.s1_encoder, "s1_encoder", sub, w, loaded
                    )
                elif name.startswith("backbone.main_network.decoder."):
                    sub = name[len("backbone.main_network.decoder.") :]
                    self._load_local_stack_weight(
                        self.s1_decoder, "s1_decoder", sub, w, loaded
                    )
                elif name.startswith("backbone.main_network.routing_module."):
                    sub = (
                        "s1_router."
                        + name[len("backbone.main_network.routing_module.") :]
                    )
                    default_weight_loader(params[sub], w)
                    loaded.add(sub)
                elif name.startswith("backbone.main_network.residual_proj."):
                    sub = (
                        "s1_residual_proj."
                        + name[len("backbone.main_network.residual_proj.") :]
                    )
                    default_weight_loader(params[sub], w)
                    loaded.add(sub)

        self.s0_encoder.refresh_derived_buffers()
        self.s0_decoder.refresh_derived_buffers()
        if (
            self.is_two_stage
            and self.s1_encoder is not None
            and self.s1_decoder is not None
        ):
            self.s1_encoder.refresh_derived_buffers()
            self.s1_decoder.refresh_derived_buffers()

        return loaded
