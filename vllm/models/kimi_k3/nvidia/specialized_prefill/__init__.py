# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 `sm107_specialized` prefill backend.

Selected with `--additional-config '{"prefill_backend": "sm107_specialized"}'`
(vllm/v1/specialized_backend/selection.py). Inside it every kernel optimization is
on and chosen per call by shape; nothing here is imported, and every Kimi K3 path
runs its stock kernels, when the backend is not selected (except `kda.py`, which
an explicit `MambaConfig.prefill_backend` of `cudnn_frost` or `kda_persistent`
also loads).

- `plugin.py`: the core hooks the backend installs (`PLUGIN`, imported by
  `selection.load_plugins` only when selected) into the generic registration
  slots: FlashInferMLASparseBackend's prefill KV insert and sparse MLA,
  MLAAttention's fused W_UK query and SparseAttnIndexer's prefill step.
- `kv_insert.py`: the HBM-rate FP8 MLA KV insert (bitwise `concat_and_cache_mla`).
- `mla.py`: the per-layer binding of the prefill sparse MLA and the fused W_UK
  query hook (which layers and calls they take).
- `sparse_mla.py` (with `sparse_mla_ptx.py`): the sm_107 96-head sparse MLA
  (latent Q in TMEM, fused request-relative top-k remap).
- `uk_query.py`: W_UK absorption + RoPE concat + static FP8 query in one BF16
  sm_107 GEMM pass (bitwise the stock bmm / copy / quant).
- `indexer.py`, `indexer_step.py`: the fused MXFP4 selective prefill indexer
  with exact top-k (bitwise the stock BF16-logits top-k), no logits in HBM.
- `kda.py` (with `kda_persistent/`): the KDA prefill cores cuDNN FROST and the
  persistent CuTe DSL kernel (vendored from FlashInfer, MIT); with
  `..ops.kda_segscan` (segment-parallel FlashKDA) they are the
  `MambaConfig.prefill_backend` KDA cores the KDA layer picks among by shape.
- `sm107_gemm/` (with `shared_situ.py`, `kda_conv_in_proj.py`): the sm_107
  block-scaled MXFP8 GEMM with prefill epilogues (vendored from FlashInfer, see
  VENDOR.md): the shared expert's gate_up writing the down_proj's MXFP8 SiTU
  input, the KDA q|k|v in_proj with the short conv + SiLU in its epilogue, and
  the reduce-store GEMM of the AttnRes prefix producers. Installed on prefill
  workers (`ops.prefill_glue.prefill_worker`) after weight loading.
- `gemm_tactics.py`: power-aware pinned cuBLASLt tactics of the prefill BF16
  GEMMs (cuBLASLt 13.8; other releases keep the heuristic).
- `attn_res_lp.py` / `attn_res_mxfp8.py` (CUDA sources beside them),
  `attn_res_resid.py`, `attn_res_dielocal.py`: the prefill AttnRes kernels
  (precomputed block logits, MXFP8 output for the KDA in_proj, the KDA o_proj
  adding into the prefix, the VR200 die-local block buffer), chosen per forward
  by row count.
- `draft_attention.py`: the DSpark GQA drafter's split-KV sliding-window
  attention (FlashAttention 2 math, keys split over the window), taken by the
  specialized GQA drafter (`..specialized_decode.drafter.gqa`) with the
  `ops.prefill_glue` norm replays and context K/V insert.
- `warmup.py`: builds and compiles the prefill-only kernels at start-up.

The model-side kernels live in `..ops` (`prefill_glue`, `situ_and_mul`,
`kda_norm`, `kda_conv`, `kda_segscan`, `mxfp8_act`); the Kimi K3 layers dispatch
to them when `ops.prefill_glue.selected(vllm_config)` holds. The online-MXFP8
projections (`..mxfp8`: per-call kernel dispatch, row packing and the fused MXFP8
activation producers of `..ops.mxfp8_act`) engage when `sm107_specialized` is
selected for prefill or decode (`..mxfp8.selected`).
"""
