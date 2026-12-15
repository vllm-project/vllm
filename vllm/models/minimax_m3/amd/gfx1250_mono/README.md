# gfx1250 MiniMax-M3.1 decode launches

Fused decode launches for MiniMax-M3.1 on gfx1250 (MI455X), TP4, one request
with 7 draft tokens (8 rows a step). `--monokernel` selects them on gfx1250;
each falls back to the stock path when the deployment, a layer or a call does
not fit, or when the AITER symbols it needs are missing (logged once).

| Launch | Host side | Device code |
|---|---|---|
| MoE front: o_proj + k5 all-reduce + residual + Gemma RMSNorm + router top-4 + shared expert | `front.py`, `mf.py` | `kernels/mf.py`, `kernels/rsh_tail.py` |
| MoE tail: routed GEMM2 + gather + routed scale + shared add + k5 all-reduce + next input norm + MXFP8 | `moe_tail.py`, `routed.py`, `moe_tail_ar.py`, `moe_tail_ar_layout.py` | `kernels/moe_tail_ar.py` |
| Fused QKV chain: MXFP8 QKV GEMM + QK norms + RoPE + NVFP4 K/V/index-K inserts | `qkv.py` | AITER (ROCm/aiter#8432) |
| Streamed LM head (bf16, M <= 8) | `lm_head_stream.py` | `kernels/dspark_tail_gfx1250.hip` |

## Origin

The device code, `mf.py`, `moe_tail_ar*.py` and `lm_head_stream.py` come from
ROCm/ATOM, branch `xiaobingsuper/m31-c4-gfx1250-opt`
(`atom/models/minimax_m3/mono/gfx1250`, `atom/model_ops/lm_head_stream.py`),
tracked by https://github.com/ROCm/ATOM/pull/3935, MIT licensed; they keep
their copyright headers. Changes: imports, ATOM's own wiring and diagnostics
removed, and two constants AITER's branch defines made local.

## AITER modules not on AITER main

- `aiter.ops.flydsl.kernels.oproj_ar_gfx1250` (ROCm/aiter#8690) and
  `aiter.ops.flydsl.kernels.mxfp8_decode_gemm_gfx1250` (ROCm/aiter#8273, #8690):
  the MoE front.
- `CustomAllreduce._k5_ctx` and `custom_all_reduce._K5_AR_MAXIT`
  (ROCm/aiter#8456): the k5 one-shot all-reduce the front and the tail use.
- `aiter.ops.flydsl.grouped_gemm_mxfp4_c4` and
  `aiter.ops.flydsl.kernels.mxfp4_preshuffle_gfx1250_tdm_c4`: the MoE tail;
  `grouped_gemm_mxfp4.py` and `kernels/mxfp4_preshuffle_gfx1250_tdm.py` of
  ROCm/aiter branch `xiaobingsuper/m31-c4-gfx1250-opt`, installed under these
  names beside AITER main's modules.
- `aiter.ops.flydsl.mxfp8_qkv_rope_nvfp4_gfx1250` (ROCm/aiter#8432): the
  QKV chain.
