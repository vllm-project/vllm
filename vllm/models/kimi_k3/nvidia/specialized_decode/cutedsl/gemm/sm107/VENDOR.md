# Vendoring record: specialized_decode/cutedsl/gemm/sm107

## Upstream

- **Source**: FlashInfer main `855eece` (Rubin checkout), `flashinfer/gemm/kernels/`:
  `dense_blockscaled_gemm_sm107.py` (the CuTe DSL persistent dense block-scaled GEMM
  for sm_107, the same kernel as TensorRT-LLM
  `tensorrt_llm/_torch/kernels/rubin/dense_blockscaled_gemm_persistent.py`, PR 21996),
  its parents `dense_blockscaled_gemm_sm100.py` and
  `dense_blockscaled_gemm_sm100_common.py`, and `epilogue_utils.py`. Licenses as in
  each file header (BSD-3-Clause for the GEMMs, Apache-2.0 for `epilogue_utils.py`).
- **Entry points** (vLLM): `prewait.Mxfp8PreGemm` (decode MXFP8 GEMM with a pre-wait
  weight prologue) and `push_epilogue` (reduce-scatter push of the output rows).

## Local differences

- **Import rewrite**: `dense_blockscaled_gemm_sm107.py` imports `.epilogue_utils`,
  `.dense_blockscaled_gemm_sm100` and `.push_epilogue` from this package and `asm`
  from `specialized_decode.cutedsl.common.primitives` instead of the FlashInfer
  package paths.
- **PDL and pre-wait prologue**: with `use_pdl` the kernel launches as a PDL dependent
  and the TMA warp issues the weight operand (and its scales) for the first
  `prewait_stages` k-blocks of its first tile before `griddepcontrol.wait`.
- **Die claim** (VR200, two dies): optional per-die tile claim (SM id -> die table and
  per-die counters in an auxiliary buffer), so each die's SMs take the tiles of the
  weight half homed on it.
- **Push epilogue**: `push=True` (one tile per CTA) pushes the BF16 tile rows into the
  sequence-parallel reduce-scatter owners' receive slots (`push_epilogue.py`)
  instead of storing C.
- **swap_ab store, stage cap**: the swap_ab output store is wired for the pre GEMM;
  a tactic may cap the shared-memory stages.
- **Edge tiles**: no stores from N tiles past column N.
- **`dbg_skip_mma`**: a compile-time loads-only timing probe (default off, compiled
  out); kept for the microbenchmarks, to be removed before an upstream PR.

Everything else is intended to be upstream's code; re-diff against `855eece` before
an upstream PR (this record was rebuilt from the commit history, not from a diff).

## Shared with the specialized prefill

The parents (`dense_blockscaled_gemm_sm100*.py`) and `epilogue_utils.py` here are
the one vendored copy; the specialized prefill (
`specialized_prefill/sm107_gemm/`) imports them. Its epilogues
`epilogue_tma_store_staged`, `epilogue_drain_store`, `epilogue_skel_release` and the
optional early TMEM release of `epilogue_tma_store_with_alpha`
(`epi_early_release`, default off, so the decode kernels compile as before) are in
`epilogue_utils.py`. The sm_107 persistent kernel class itself is still a second file
under `specialized_prefill/sm107_gemm/` (both forks rewrote the producer and epilogue
warps; see that VENDOR.md). Once vLLM requires a FlashInfer release with this kernel,
the base files are imported from FlashInfer and only the local extensions stay.

## BF16 persistent GEMM (`dense_gemm_bf16_sm107.py`)

- **Source**: CUTLASS CuTe DSL example
  `examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py` (nvidia-cutlass-dsl
  4.8.0, as shipped in `flashinfer/data/cutlass`), BSD-3-Clause as in its header.
- **Entry point** (vLLM): `specialized_prefill.uk_query` (the Kimi K3.1 prefill's
  fused W_UK + RoPE + static FP8 query: `_UkQueryKernel` subclasses
  `PersistentDenseGemmKernel` and overrides `epi_convert_regs`).
- **Local differences**: arch sm_107; the TMA-store epilogue is a method
  (`epilogue_tma_store`, from `cutlass.utils.gemm.sm100`) with two hooks for
  subclasses, `epi_convert` (accumulator -> C) and `epi_tile_extra` (after a tile's
  stores); three optional epilogue tensors `ep_t0..ep_t2` reach the hooks; a
  direct-store epilogue width (`direct_epi_n`) and an A/B stage cap
  (`max_ab_stage`) a caller may set; the example's host-side runner and CLI are
  dropped.
