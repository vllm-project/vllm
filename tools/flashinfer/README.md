# FlashInfer with the Kimi K3 SM107 MegaMoE device patches

The Kimi K3 extensions of `--moe-backend flashinfer_moe_ep_cutedsl` (alias
`kimi_k3_mega_moe`) run FlashInfer's SM107 (Rubin) MoE-EP CuTe DSL MegaMoE kernels
with device changes that FlashInfer has not released yet. vLLM does not vendor
those kernels. It carries the changes as a patch series against pinned FlashInfer
sources, and `build_kimi_k3_megamoe_flashinfer.py` turns them into a wheel:

```bash
python tools/flashinfer/build_kimi_k3_megamoe_flashinfer.py \
    --workdir build/flashinfer-kimi-k3-megamoe --wheel-dir dist
pip install --no-deps dist/flashinfer_python-*.whl
```

`--prepare-only` stops after patching and verifying the tree.

## What is pinned

`patches/kimi_k3_megamoe_sm107/pins.json` names two sources:

- **Base:** FlashInfer `v0.7.6` (`ebf047a43b`), the release vLLM main pins in
  `requirements/cuda.txt`; it includes #9426, the refreshed SM107 MegaMoE sources. The `genphase` patches apply to its
  `flashinfer/moe_ep/kernel_src/sm107/next_cutedsl_megamoe/src`. The served
  GenPhase decode kernel and the prefill dedup kernel come from this tree.
- **Inference kernel generation:** commit `a368c5f66d` (tag
  `wzhao/kimi-k3-megamoe-sm107-ep32-20261118`), the EP4/28/32 SM107 inference kernel
  used for the non-dedup inference buckets. The script copies its
  `next_cutedsl_megamoe/src/sources` into the base tree as
  `next_cutedsl_megamoe/src_a368/sources`, and the `inference` patches apply there.

`manifest.json` holds the sha256 of every source file before the series and of every
patched file after it. The script refuses sources or results that differ.
`--allow-base-drift` turns that into a warning, for porting the series onto a newer
FlashInfer.

## The series

| Patches | Generation | Changes |
|---|---|---|
| 0001, 0007 | both | CC1: `SymmetricBufferHost.__cute_cache_key__` |
| 0002, 0009 | both | S3: one-reciprocal SiTU core (not bitwise; Q3) |
| 0003, 0013 | both | E2a: RMSNorm folded into the top-k reduce (polled, cluster-split on GenPhase) |
| 0004 | inference | E4a: slim decode size exchange |
| 0005, 0015 | both | S6: remote row pulls in flight on token_in (static and dedup dispatch), plus the tight dedup order buffer |
| 0008 | genphase | S-DIE: die from `%smid` and a trusted SM mask |
| 0010 | genphase | S-SH: fused shared expert on the die-aware decode scheduler |
| 0011, 0012 | genphase | W2, W2S: two epilogue warpgroups on the dedup combine |
| 0014 | genphase | Decode: L2 hints, dynamic B gather, comm grid, claim order (bitwise) |
| 0016 | genphase | S-CL: `claim_exhausted_skip`, `shared_fc2_no_park` (bitwise) |
| 0017 | genphase | Token comm PDL launch |
| 0006, 0018 | both | Bounded cross-rank waits and previous-call guards (hang fix) |
| 0019 | genphase | Optional per-expert token-count ring (off unless the host sets its address) |
| 0020 | genphase | SSPRE: token comm sort loads its top-k score words in the count pass (`sort_score_preload`, bitwise) |
| 0021 | genphase | RF1S: one bulk store per SF-refine item (`refine_onestore`, bitwise) |
| 0022 | genphase | WSEEK: warp-parallel phase-cursor seek of the decode scheduler (`warp_seek`, bitwise) |

Every patch states its feature, what it changes, its numerics and the commits it
comes from. The series adds no environment variable. Only the env reads FlashInfer
already has remain (`MEGA_USE_NCU`, `MEGA_F4CVT_USE_MANUAL`,
`MEGA_DIAG_SKIP_TOKEN_BACK`, `MEGA_DEDUP_WAIT_SLEEP_*`), and serving leaves them
unset. The packed FC1 scale-factor store, which was off by default behind an env
var, is not carried.

## How vLLM finds the kernels

The script writes `next_cutedsl_megamoe/vllm_kimi_k3_patches.json` (the series, its
digest, the features per generation and the pinned commits).
`vllm/model_executor/layers/fused_moe/flashinfer_moe_ep_sm107_patches.py` reads it.
Without that file, the stock FlashInfer MoE-EP path is unchanged, and a caller that
needs a patched feature gets an error naming this script.

The host side lives in `vllm/model_executor/layers/fused_moe/flashinfer_moe_ep_sm107/`:
the symmetric-memory sessions that build and launch these kernels, the weight
layouts, the input stager, the shipped VR200 knob records
(`knobs/kimi_k3_vr200.json`) and the shape dispatch of the compiled buckets. Kimi K3
selects it with `--moe-backend flashinfer_moe_ep_cutedsl` (or `kimi_k3_mega_moe`) on
an SM107 GPU. Each session checks the patch features it relies on
(`session.REQUIRED_PATCH_FEATURES`) before it builds a kernel.

## Retiring the series

Each patch goes upstream to FlashInfer's `moe_ep` SM107 sources. When a FlashInfer
release contains a patch, drop it here and move `pins.json` to that release. When the
series is empty, delete this directory, and the requirement in
`requirements/cuda.txt` covers the backend.
