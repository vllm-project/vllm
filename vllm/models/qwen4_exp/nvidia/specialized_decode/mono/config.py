# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4-35B-A3B geometry and compile-key configuration for the SM90 monokernel."""

from dataclasses import dataclass

# Qwen4-35B-A3B architectural constants
HIDDEN = 2048
HC = 4
HC_DIM = HIDDEN * HC  # 8192
HC_LOWRANK = 256
EPS = 1e-6

# Gated DeltaNet (GDN)
GDN_HK = 16
GDN_HV = 32
GDN_DK = 128
GDN_DV = 128
GDN_KEY_DIM = GDN_HK * GDN_DK  # 2048
GDN_VAL_DIM = GDN_HV * GDN_DV  # 4096
GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_VAL_DIM  # 8192
GDN_QKVZ = 2 * GDN_KEY_DIM + 2 * GDN_VAL_DIM  # 12288
GDN_CONV_K = 4

# MoE (256 routed experts, top-8 + 1 sigmoid-gated shared expert)
N_EXPERTS = 256
TOPK = 8
MOE_INTER = 512

# Persistent launch geometry on SM90
# 512 threads (16 warps/SM) gives high memory-level parallelism on H20 (78 SMs)
# while keeping 128 registers/thread (zero spilling).
THREADS = 512

# Pointer table row layout (33 x int64 = 264 bytes per layer row)
PTRS_PER_LAYER = 33

# Supported low-latency decode / MTP verify batch bounds
MAX_R = 16
MAX_L = 4
MAX_T = 16  # Pure decode up to 16 seqs or MTP3 up to 4 seqs

# Hardware deadline guard (nanoseconds) so a bug can never hang the GPU
DEFAULT_DEADLINE_NS = 5_000_000_000  # 5 seconds


@dataclass(frozen=True)
class MonoBuild:
    """Compile-time specialization key for one SM90 persistent monokernel launch.

    `plan` is a comma-separated sequence of layer kinds:
      - optional leading `"moe"` (starts from a QSA layer's `o_proj` output ->
        MLP HC combine/mix -> Router + MoE)
      - one or more `"gdn"` layers (attn HC -> GDN -> mlp HC -> Router + MoE)
      - optional trailing `"mix"` (next QSA layer's attn HC combine/mix)
    """

    plan: str
    num_tokens: int  # S = nreq * ntok
    nreq: int
    ntok: int
    num_blocks: int  # 1 CTA per SM (78 on H20, 132 on H100/H200)
    ssm_bf16: bool = True
    conv_slot_stride: int = GDN_CONV_DIM * (GDN_CONV_K - 1)
    conv_ch_stride: int = GDN_CONV_K - 1
    conv_win_stride: int = 1
    ssm_slot_stride: int = GDN_HV * GDN_DV * GDN_DK
    sidx_row_stride: int = 1
    final_mix: bool = False

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(self.plan.split(","))

    def __post_init__(self) -> None:
        if self.num_tokens != self.nreq * self.ntok:
            raise ValueError(
                f"num_tokens={self.num_tokens} != nreq*ntok ({self.nreq}*{self.ntok})"
            )
        if not (1 <= self.num_tokens <= MAX_T):
            raise ValueError(f"num_tokens={self.num_tokens} out of 1..{MAX_T}")
        if not (1 <= self.nreq <= MAX_R and 1 <= self.ntok <= MAX_L):
            raise ValueError(f"invalid nreq={self.nreq}, ntok={self.ntok}")
        if self.num_blocks < 1:
            raise ValueError(f"invalid num_blocks={self.num_blocks}")
        kinds = self.layers
        body = kinds[1:-1] if kinds[-1:] == ("mix",) else kinds[1:]
        if (
            not kinds
            or kinds[0] not in ("gdn", "moe", "hc_only", "moe_only")
            or any(k != "gdn" for k in body)
            or (kinds[-1] == "mix" and kinds[-2:-1] != ("gdn",))
        ):
            raise ValueError(f"unsupported plan {self.plan!r}")
