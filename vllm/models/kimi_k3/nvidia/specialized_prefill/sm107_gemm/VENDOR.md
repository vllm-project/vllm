# Vendoring record: specialized_prefill/sm107_gemm

## Upstream

- **Source**: FlashInfer main `855eece` (Rubin checkout), `flashinfer/gemm/kernels/`
  `dense_blockscaled_gemm_sm107.py`: the CuTe DSL persistent dense block-scaled GEMM
  for sm_107, the same kernel as TensorRT-LLM
  `tensorrt_llm/_torch/kernels/rubin/dense_blockscaled_gemm_persistent.py` (PR 21996).
  BSD-3-Clause as in its header.
- **Parents** (not copied here): `dense_blockscaled_gemm_sm100.py`,
  `dense_blockscaled_gemm_sm100_common.py` and `epilogue_utils.py` are imported from
  the one shared vendored copy, `specialized_decode/cutedsl/gemm/sm107/` (see its
  VENDOR.md). The prefill epilogues `epilogue_tma_store_staged`,
  `epilogue_drain_store`, `epilogue_skel_release` and the optional early TMEM release
  of `epilogue_tma_store_with_alpha` (`epi_early_release`, off unless a prefill
  kernel sets it) were merged into that shared `epilogue_utils.py`.
- **Entry points** (vLLM): `shared_situ_gemm.SharedSituGemm` (prefill shared expert
  gate_up with the SiTU + MXFP8 epilogue), `kda_conv_gemm` (`KdaConvGemm`: KDA in_proj
  q|k|v with the width-4 causal conv + SiLU in the epilogue; `PlainGemm`: the plain
  and reduce-store MXFP8 GEMM of `attn_res_resid`).

## Why the sm_107 kernel itself is a second file

The decode copy (`specialized_decode/cutedsl/gemm/sm107/dense_blockscaled_gemm_sm107.py`)
and this one were forked from the same FlashInfer file and both rewrote the TMA
producer and epilogue warps: decode added the PDL pre-wait weight prologue, k-split
producers and the push epilogue; prefill added the die-split tile claim, the
K-interleaved second producer, the register split and the epilogues below. A
three-way merge against FlashInfer `855eece` leaves ten conflicting regions in the
producer and epilogue warps. Merging them into one kernel needs a GPU bitwise check
of both sides, so the two `Sm107BlockScaledPersistentDenseGemmKernel` classes stay
in separate files for now; everything else is shared.

## Local differences (vs FlashInfer 855eece)

- **Import rewrite**: the parents and `epilogue_utils` come from the shared decode
  copy; `conv_epilogue`, `situ_epilogue` and `die_sched` from this package.
- **S1, packed SiTU epilogue**: `__call__` takes `situ_q_ptr`, `situ_sf_ptr`,
  `situ_q_ld`, `situ_sf_pitch` and `situ_k`; the GEMM's N tiles
  `[0, situ_n_lat_tiles)` store BF16 through the TMA epilogue into C (row pitch
  `c_ld`), the remaining tiles (interleaved shared gate/up rows) run
  `situ_epilogue.epilogue_situ_mxfp8` (or its drain form). Without the new arguments
  the kernel is unchanged.
- **KDA conv epilogue**: `conv_*` arguments; the q|k|v tiles run
  `conv_epilogue.epilogue_kda_conv*` (BF16 round, width-4 causal conv + SiLU, conv
  state rows), with a producer/consumer register split (`reg_split`).
- **Die-split tile claim** (`die_sched`, VR200 two dies): per-die dynamic tile
  claims through a shared-memory ring.
- **Staged / drain epilogues**, a K-interleaved second TMA producer warp, an A/B
  stage cap, a padded-N store guard (no stores from N tiles past column N) and a
  reduce-store (`cp.reduce.async.bulk.tensor .add`) epilogue for `attn_res_resid`.
- **Bench-only switches** (`skel_hot`, skeleton epilogues, store / ring probes) are
  compile-time flags that the served tactics leave off; to be pruned with a GPU
  bitwise check before an upstream PR.

Re-diff against `855eece` before an upstream PR (this record was rebuilt from the
commit history, not from a diff).
