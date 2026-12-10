# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``Sm107MegaMoEExperts``: SiTU routed experts (Kimi K3) on the SM107 (VR200)
MegaMoE kernels of ``--moe-backend flashinfer_moe_ep_cutedsl`` (alias
``kimi_k3_mega_moe``).

A drop-in for :class:`DeepGemmMegaMoEExperts` in a native MegaMoE model block (same
constructor arguments, parameter names / shapes / dtypes, weight loader and
``forward(hidden_states, topk_weights, topk_ids)``), running the patched FlashInfer
SM107 CuTe DSL MegaMoE (``flashinfer_moe_ep_sm107_patches``) through
:class:`RubinMegaMoE`: fused dispatch + FC1 with the routing weights applied before
the FC1->FC2 requantization + SiTU (both betas) + FC2 + BF16 combine, on torch
symmetric memory, with an optional fused MXFP8 shared expert and a fused output
RMSNorm.

Differences from DeepGEMM that the caller sees:

- The checkpoint shards are loaded as stored (canonical MXFP4: E2M1 codes and UE8M0
  scales; or ModelOpt NVFP4: E2M1 codes, E4M3 block-16 scales and per-expert
  ``weight_scale_2`` / ``input_scale``; gate rows then up rows);
  :meth:`process_weights_after_loading` converts them to the kernel layout once and
  frees the checkpoint copy; :func:`prepare_sm107_megamoe` then runs the collective
  warmup.
- The routed-expert precision follows the checkpoint (:func:`rubin_quant_kind`):
  NVFP4 experts run NVFP4, MXFP4 experts run MXFP8 activations x MXFP4 weights.
- The compiled buckets come from the shape dispatch below
  (:func:`select_rubin_buckets`, :data:`PREFILL_WORKER_BUCKET_TABLES`); each forward
  runs the smallest bucket holding its EP-uniform token count
  (:meth:`Sm107MegaMoEExperts.select_bucket`).
- The shared expert is not fused by default: :meth:`enable_fused_shared` fuses an
  MXFP8 shared expert into the small decode buckets for callers that stage its
  operands (``session.FusedSharedArgs``).
- EPLB: :meth:`get_expert_weights` hands EPLB the kernel-layout tensors (rows moved
  in place, so the bound launch arguments keep their pointers), and the stager maps
  the logical ids to physical slots and records the load in its one launch
  (``staging.EplbStage``). A layer whose decode kernel splits its local experts by
  die (:attr:`Sm107MegaMoEExperts.die_streams`) asks EPLB to balance the two die
  halves (the model's ``eplb_packs_per_rank``).
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    MEGA_MOE_NVFP4,
    MegaMoEActivation,
    MegaMoEWeightFormat,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

from . import dwdp, scale_staging
from .config import (
    DEDUP_VARIANTS,
    SHIPPED_KNOBS,
    QuantKind,
    RubinBucket,
    RubinKnobs,
    RubinMoeConfig,
    RubinMoeProblem,
    Variant,
    make_buckets,
    nvfp4_fc1_norm_const,
)
from .session import ep_mean_tokens
from .weights import MX_BLOCK, NV_BLOCK, RubinMoeWeights, nvfp4_checkpoint_alphas

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from .runtime import RubinMegaMoE
    from .staging import EplbStage

logger = init_logger(__name__)

SM107_CAPABILITY = (10, 7)

# Kernel variant: the generation-phase kernel up to its 1024-token limit
# (RubinBucket), the inference kernel above. Shipped VR knob records at the EP16
# 1024-token capacity: genphase NVFP4 346.6 us vs inference 413.2 us, MX 381.8 vs
# 477.7 us.
RUBIN_GENPHASE_MAX_TOKENS_PER_RANK = 1024

# Decode bucket: the kernel's token_comm decode paths (S0 dynamic token_in claim, S1
# decode landing) are traced in only when capacity x top_k <= this many routes
# (token_comm ``decode_landing_max_routes`` / ``token_in_dynamic_claim_max_routes``).
# A decoding server sized above it (C512 decode: MNBT 8192 / TP 4 = 2048 tokens/rank)
# also compiles a bucket at this limit (4096 / top-16 = 256 tokens per rank) with the
# same kernel variant, quant kind and knob record as its main bucket, so decode steps
# (52-128 tokens/rank at C512) run with both paths on and a 256-row stager grid. Same
# math, bitwise-identical outputs. Measured on VR200 (EP16 per-rank shape on EP4: 56
# local experts, top-16, NVFP4, CUDA graph, stage+kernel p50) at 52 tokens/rank: 2048
# bucket 128.3 us, 256 bucket 110.4 us (64: 128.9 / 110.9, 128: 130.0 / 113.6, 256:
# 135.1 / 122.7). P/D prefill workers run prefill chunks, where the bucket was not
# measured, and keep their buckets (no extra compile or arena).
RUBIN_DECODE_BUCKET_MAX_ROUTES = 4096

# Wide EP (RUBIN_INFERENCE_ONLY_EP_SIZES, SP shards of at most 128 tokens per rank up
# to EP32): the decode bucket is 128 tokens per rank with its own record (N128 tile).
# Measured on the EP32 per-GPU shape (1 GPU, 28 experts, NVFP4, hint 64, CUDA graph):
# capacity 128 / N128 at 32 / 96 / 128 live tokens 44.9 / 47.8 / 50.7 us vs capacity
# 256 / N256 51.0 / 52.8 / 55.9 us.
RUBIN_WIDE_EP_DECODE_TOKENS = 128

# EP32 decode: the <=128-token bucket runs the GenPhase kernel on its decode
# scheduler. Measured at real EP32 (8 nodes x 4 VR200, 896 experts, NVFP4, 128-token
# capacity, random routing, CUDA graph of the kernel, p50 of the slowest rank):
# inference kernel 67.8 / 70.5 / 68.7 us vs GenPhase 62.7 / 63.8 / 65.6 us at 32 / 96
# / 128 tokens per rank (rel-L2 vs the bf16 reference 0.166 both). EP28 keeps the
# inference kernel (not measured).
RUBIN_GENPHASE_DECODE_EP_SIZES = (32,)

# EP sizes whose NVFP4 decode servers add the wide-EP decode bucket (GenPhase,
# RUBIN_WIDE_EP_DECODE_TOKENS tokens per rank, fused shared expert when a caller fuses
# it) below their larger decode bucket (select_rubin_buckets / enable_fused_shared).
# EP16 (56 experts/GPU) otherwise runs the inference kernel at every decode step, with
# a separate router, the plain top-k reduce and the side-stream shared expert.
# Measured (24 layers, NVFP4, CUDA graph, solo A/B): B16 / 32 / 48 per DP rank
# 5143 / 5005 / 5473 us -> 4489 / 4355 / 4816 us. Same math (the shared expert's MXFP8
# operands; the routed kernels' fp32 accumulation per tile).
RUBIN_FUSED_DECODE_EP_SIZES = (16,)

RUBIN_FUSED_DECODE_NOTE = "fused-shared decode bucket eligible (EP16)"

# Prefill-sized NVFP4 inference buckets (at least RUBIN_DEDUP_MIN_TOKENS tokens per
# rank) run the refreshed inference kernel with the deduplicated combine and two
# epilogue warpgroups (variant inference_dedup_wg2, token back from standalone warps):
# one BF16 row per (owner rank, token) crosses NVLink instead of one per route (EP16
# top-16: ~10.3 instead of 16 rows per token), and the FC1/FC2 epilogue (the
# compute-side bound) runs on 8 warps. Measured on VR200 (NVFP4, 56 experts/GPU,
# 2 x 8192 tokens/rank, random routing): EP4 2110 (record) -> 1893 (dedup) -> 1736 us.
RUBIN_DEDUP_VARIANT = "inference_dedup_wg2"
RUBIN_DEDUP_TOKEN_BACK_MODE = "standalone_warps"
RUBIN_DEDUP_MIN_TOKENS = 4096

# GenPhase decode scheduler knobs. Cluster (2, 1): 106 CTA pairs cover all 212 SMs
# (cluster (4, 1) packs 46 clusters = 184 CTAs); dynamic B gather on the pair. EP1 (28
# experts, NVFP4, fused MXFP8 shared, same session ABBA, bitwise-equal outputs): 55.4 /
# 56.4 / 59.6 vs 56.7 / 58.2 / 60.9 us at 32 / 96 / 128 tokens per rank.
# decode_impl (config.DECODE_IMPL_KEYS, bitwise claim-policy options):
# claim_exhausted_skip = one cluster-uniform exhausted-mask probe ends the claim stream
# instead of a contended past-the-end claim per remaining source; shared_fc2_no_park =
# early shared FC2 only once shared FC1 is done, routed work otherwise. EP4 bench (896
# experts / 28 active, fused MXFP8 shared, graph p50, outputs bitwise): off 55.89 /
# 56.09 / 56.80 / 57.13 us at B8 / 16 / 32 / 48; both on -0.74 / -0.67 / -0.52 / -0.29.
# sort_score_preload / refine_onestore / warp_seek: the served high-throughput decode
# (DP4 x DCP4 EP16) values (formerly VLLM_K31_MOE_SORT_SCORE_PRELOAD /
# VLLM_K31_MOE_REFINE_ONESTORE / VLLM_K31_MOE_WARP_SEEK = 1), on every GenPhase decode
# bucket.
RUBIN_GENPHASE_DECODE_KNOBS = RubinKnobs(
    mma_tiler_mnk=(256, 128, 256),
    cluster_shape_mn=(2, 1),
    fallback_cluster_shape_mn=None,
    schedule_policy=("decode", None),
    work_id_mode="atomic_counter",
    fc2_use_bulk=True,
    fc2_tma_stages=2,
    epi_flag_batches=(1, 4),
    token_in_flag_batch=1,
    token_back_mode="epi_warps",
    reduce_topk_in_kernel=False,
    decode_impl=(
        ("claim_exhausted_skip", True),
        ("shared_fc2_no_park", True),
        ("sort_score_preload", True),
        ("refine_onestore", True),
        ("warp_seek", True),
    ),
)

# The decode bucket with the fused MXFP8 shared expert (enable_fused_shared): the
# decode scheduler with the shared tile stream ahead of the routed sources (S-SH):
# shared FC1 streams under the dispatch.
RUBIN_GENPHASE_FUSED_SHARED_KNOBS = RUBIN_GENPHASE_DECODE_KNOBS

# The fused shared expert also runs on GenPhase decode buckets of up to
# RUBIN_FUSED_SHARED_MAX_TOKENS tokens per rank (192 = the EP16 SP decode shard above
# B64 at 8 tokens per request). Above 128 tokens the shared expert spans two token
# blocks, which shared_fc2_no_park does not admit (fc12_scheduler), so those buckets
# use the fused knobs without it. On the unfused 192 bucket the side-stream MXFP8
# shared GEMMs hold SMs when the MegaMoE kernel (whole-SM CTAs) wants to launch
# (+9.8 us/layer) and its FC2 tail adds +14.1 us; fused it costs +11..+12.4 us
# in-kernel (144 tokens per rank): -0.9..-1.2 ms per step at B65-90.
# GenPhase buckets on the narrow-EP decode knobs (RUBIN_GENPHASE_DECODE_KNOBS, as the
# 180 / 192 buckets) fuse up to RUBIN_FUSED_SHARED_GENPHASE_MAX_TOKENS (256) tokens per
# rank: the max-num-seqs 120 decode (MNBT 960, a 240-token bucket) and the 242 shard
# are still two 128-token shared blocks on the same 2BLK knobs. Every other bucket
# keeps the 192 rule (the inference 256 and wide-EP GenPhase 256 buckets are
# unchanged); larger buckets keep the side-stream shared expert.
RUBIN_FUSED_SHARED_MAX_TOKENS = 192
RUBIN_FUSED_SHARED_GENPHASE_MAX_TOKENS = 256

# EP32 decode servers (RUBIN_GENPHASE_DECODE_EP_SIZES) take their main bucket above
# 192 tokens per rank (max-num-seqs 100 / 120 = MNBT 800 / 960: 200 / 240 tokens)
# from the EP32 inference record, so neither rule above fuses it: those steps ran the
# inference kernel plus the side-stream MXFP8 shared expert. Such an inference bucket
# of at most RUBIN_FUSED_SHARED_GENPHASE_MAX_TOKENS takes the same fused two-block
# form as the EP32 180 bucket (mns 90) and the EP16 240 bucket: GenPhase,
# RUBIN_GENPHASE_FUSED_SHARED_KNOBS_2BLK, shared expert fused. Measured (4 nodes, EP32
# bucket choice emulated, mns 100, B84 / 90 / 96 / 100): 30.21 / 31.85 / 32.73 /
# 33.63 -> 28.37 / 29.69 / 30.53 / 31.78 ms/step. Routed rows are bitwise equal to the
# unfused GenPhase bucket; vs the inference kernel rel-L2 <= 2.2e-3 (same-dtype
# reorder).
# select_rubin_buckets adds this note when it picked an NVFP4 decode server's buckets
# as at EP32 (its world_size or the bench knob_world_size); the layer records it
# (ep32_wide_main), so the rule keys on how the buckets were selected, not on the
# runtime EP size (an EP16 world emulating EP32 bucket choice fires it too).
RUBIN_EP32_WIDE_MAIN_NOTE = "EP32 wide-EP main bucket eligible for the fused shared expert"
RUBIN_GENPHASE_FUSED_SHARED_KNOBS_2BLK = dataclasses.replace(
    RUBIN_GENPHASE_FUSED_SHARED_KNOBS,
    decode_impl=tuple(
        (k, v)
        for k, v in RUBIN_GENPHASE_FUSED_SHARED_KNOBS.decode_impl
        if k != "shared_fc2_no_park"
    ),
)


def fused_shared_rows(buckets) -> int:
    """Rows the fused shared expert's MXFP8 input buffer must hold: the largest
    capacity of the fused-shared buckets, rounded up to 4 (>= the config's
    ``padded_tokens_per_rank``). A server whose SP shard is smaller than a fused
    GenPhase bucket (max-num-seqs x q below MNBT, e.g. mns 112 with MNBT 960: shard
    224, bucket 240) sizes the buffer from the bucket, which the fused shared
    expert's warmup checks. The buffer is a capacity scratch whose first R rows are
    the R-row layout, so shapes whose shard already covers the bucket are unchanged."""
    return max(
        (-(-b.max_tokens // 4) * 4 for b in buckets if b.shared is not None),
        default=0,
    )

# Persistent-grid cap (SMs) when the caller runs the BF16 shared expert concurrently
# on a side stream (a sequence-parallel MoE block): the remaining SMs serve the shared
# expert's GEMMs. Measured on VR200 (EP16 decode shape emulated on EP4: 56
# experts/rank, top-16; CUDA graph, stage + kernel, per layer): the EP16 NVFP4
# inference 2048 record (cluster 4 + fallback 2) at 32 / 52 / 64 tokens/rank runs
# 125.2 / 126.6 / 126.9 us on the full grid and 123.9 / 124.3 / 124.6 us capped at 148
# SMs without fallback clusters; MegaMoE + shared expert + latent up-projection drops
# from 186.4 / 198.3 / 199.4 us serial to 168.3 / 183.3 / 179.2 us overlapped
# (bitwise-equal outputs).
RUBIN_SHARED_OVERLAP_MAX_SMS = 148

# EP sizes whose shipped records are the inference kernel only (default knobs measured
# at EP28 / EP32): the generation-phase kernel has no record there, so these servers
# run the inference kernel at every capacity.
RUBIN_INFERENCE_ONLY_EP_SIZES = (28, 32)

# --------------------------------------------------------------------------------------
# P/D prefill-worker bucket table (shape dispatch)
# --------------------------------------------------------------------------------------

# Phase-interleaved inference-kernel knobs of the prefill-worker tables: 256 x 256 x
# 256 tiles, the decode-sized buckets on cluster (4, 1), the main bucket on (2, 1).
_PREFILL_TABLE_KNOBS = {
    "work_id_mode": "atomic_counter",
    "fc2_use_bulk": True,
    "fc2_tma_stages": 2,
    "epi_flag_batches": (2, 4),
    "token_in_flag_batch": 1,
    "token_back_mode": "epi_warps",
    "reduce_topk_in_kernel": False,
}
_PREFILL_MAIN_KNOBS = RubinKnobs(
    mma_tiler_mnk=(256, 256, 256),
    cluster_shape_mn=(2, 1),
    fallback_cluster_shape_mn=None,
    schedule_policy=("phase_interleave", None),
    **_PREFILL_TABLE_KNOBS,
)
_PREFILL_SMALL_KNOBS = dataclasses.replace(_PREFILL_MAIN_KNOBS, cluster_shape_mn=(4, 1))


@dataclasses.dataclass(frozen=True)
class PrefillBucketTable:
    """The compiled buckets of a P/D prefill worker at one (EP size, quant kind).

    ``main``: ``(variant, knobs)`` replacing those of the main bucket (capacity
    ``max_num_tokens``); ``extra``: ``(capacity, variant, knobs)`` buckets added below
    it. Same quant kind and kernel math on every bucket; :meth:`Sm107MegaMoEExperts.
    select_bucket` takes the smallest that holds a forward's EP-uniform token count.
    The table applies only when every extra capacity is below the main one.
    """

    main: tuple[Variant, RubinKnobs]
    extra: tuple[tuple[int, Variant, RubinKnobs], ...] = ()


# P/D prefill workers, keyed by (EP size, quant kind); applied only when the server
# opts in with additional_config["megamoe_prefill_buckets"] = "served_1pnd" (see
# MEGAMOE_PREFILL_BUCKETS_KEY below; the default "single" keeps the one main bucket,
# which at EP8 NVFP4 is the dedup-combine kernel). EP8 NVFP4 (the TP8 / DCP8
# 1PnD prefill instance: MNBT 32768 under sequence parallelism = 4096 tokens per
# rank): the main bucket runs the non-dedup inference kernel on cluster (2, 1) and
# short chunks (cached-prefix suffixes, the tail of a long prompt) run 256 / 512
# buckets on cluster (4, 1) instead of the whole 4096-row grid. Per-rank outputs are
# bitwise equal to the plain inference-kernel record at the same capacity (same
# tiles, per-tile accumulation and top-k reduction order); against the default
# dedup-combine bucket they are a Q2 reorder (below). This is the bucket list
# every served 1PnD prefill instance ran (mid-curve c144-c208, c56/c64 1P2D, c96 1P4D; previously the
# K31_P2_PF_BUCKETS environment variable). Measured in the official 60-minute AgentX
# hour of 1P2D c160 (TP8 DCP8 prefill, 2 x TP16 DCP16 decode, MXFP4 checkpoint):
# 27,830 tok/s/GPU at P90 interactivity 347.3, TTFT p90 2.75 s.
# Not the default: the served 2xDEP8 C768 prefill did not set K31_P2_PF_BUCKETS
# and ran the single inference_dedup_wg2 bucket (dedup combine: per-rank BF16
# partial rows folded in rank order), whereas this table's non-dedup kernel sums the
# top-k BF16 expert rows in FP32 in top-k order (same combine datatype, a Q2 reorder).
PREFILL_WORKER_BUCKET_TABLES: dict[tuple[int, QuantKind], PrefillBucketTable] = {
    (8, "nvfp4"): PrefillBucketTable(
        main=("inference", _PREFILL_MAIN_KNOBS),
        extra=(
            (256, "inference", _PREFILL_SMALL_KNOBS),
            (512, "inference", _PREFILL_SMALL_KNOBS),
        ),
    ),
}


def pd_prefill_worker(vllm_config: VllmConfig) -> bool:
    """Whether this instance is the prefill side of a P/D deployment: a KV producer
    (kv_producer, or kv_both) that is not a decode instance. A kv_both instance on a
    specialized decode backend is the decode side (some kv_both decode recipes
    exist): it keeps the decode MegaMoE buckets."""
    from vllm.v1.specialized_backend.selection import specialized_decode_backend

    kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer is None or not kv_transfer.is_kv_producer:
        return False
    return not (
        specialized_decode_backend(vllm_config) is not None
        and kv_transfer.is_kv_consumer
    )


# P/D prefill-worker bucket table (``additional_config["megamoe_prefill_buckets"]``):
#
# - "single" (default): the server's buckets as selected (at EP8 NVFP4 the main
#   bucket runs the dedup-combine kernel); the served reference's behaviour with
#   K31_P2_PF_BUCKETS unset, e.g. the 2xDEP8 C768 prefill.
# - "served_1pnd": :data:`PREFILL_WORKER_BUCKET_TABLES` for the worker's (EP size,
#   quant kind); the list the served 1PnD prefill instances set as K31_P2_PF_BUCKETS.
#
# Only P/D prefill workers read it; decode servers are unchanged.
MEGAMOE_PREFILL_BUCKETS_KEY = "megamoe_prefill_buckets"
MEGAMOE_PREFILL_BUCKETS_VALUES = ("single", "served_1pnd")


def megamoe_prefill_buckets(vllm_config: Any) -> str:
    """The ``additional_config["megamoe_prefill_buckets"]`` request (default
    "single")."""
    extra = getattr(vllm_config, "additional_config", None)
    if not isinstance(extra, dict):
        extra = {}
    value = extra.get(MEGAMOE_PREFILL_BUCKETS_KEY, "single")
    if value not in MEGAMOE_PREFILL_BUCKETS_VALUES:
        raise ValueError(
            f"additional_config[{MEGAMOE_PREFILL_BUCKETS_KEY!r}] must be one of "
            f"{MEGAMOE_PREFILL_BUCKETS_VALUES}, got {value!r}."
        )
    return value


# Routed-expert precision (``additional_config["megamoe_quant"]``):
#
# - "checkpoint" (default): the checkpoint's. NVFP4 experts run NVFP4; MXFP4 experts
#   run MXFP8 activations x MXFP4 weights (the engine's activation precision for an
#   MXFP4 checkpoint) at every size.
# - "w4a4_prefill" (opt-in, Q16: lowers the activations below the engine default
#   for an MXFP4 checkpoint): MXFP4 experts of servers sized above
#   RUBIN_MX_MAX_TOKENS_PER_RANK tokens per rank run W4A4 NVFP4 on an exact MXFP4 ->
#   NVFP4 conversion at load (NonRepresentableError when a weight is not exactly
#   representable; nothing is re-quantized); smaller servers keep MXFP8 x MXFP4.
#   Measured crossover on VR200 (EP16, Kimi K3.1 shapes, CUDA graph): MX is as fast
#   or faster up to 256 tokens/rank (NVFP4 132.3 us vs MX 131.9 us) and NVFP4 wins
#   from 1024 on (223.9 us vs 251.7 us); 512 keeps the checkpoint precision. W4A4
#   prefill: +8.3 % on the 1PnD MXFP4 prefill.
# - "nvfp4" / "mxfp4_mxfp8" / "mxfp4_mxfp4": that kind at every size (the exact
#   NVFP4 conversion, or the MXFP4 weights with MXFP8 or MXFP4 activations; MXFP4
#   activations are lossy like W4A4). An NVFP4 checkpoint runs NVFP4 only.
MEGAMOE_QUANT_KEY = "megamoe_quant"
RUBIN_MX_MAX_TOKENS_PER_RANK = 512
_MEGAMOE_QUANT: dict[str, QuantKind] = {
    "nvfp4": "nvfp4",
    "mxfp4_mxfp8": "mxfp4_mxfp8",
    "mxfp4_mxfp4": "mxfp4",
}
MEGAMOE_QUANT_VALUES = ("checkpoint", "w4a4_prefill", *_MEGAMOE_QUANT)


def megamoe_quant(vllm_config: Any) -> str:
    """The ``additional_config["megamoe_quant"]`` request (default "checkpoint")."""
    extra = getattr(vllm_config, "additional_config", None)
    if not isinstance(extra, dict):
        extra = {}
    value = extra.get(MEGAMOE_QUANT_KEY, "checkpoint")
    if value not in MEGAMOE_QUANT_VALUES:
        raise ValueError(
            f"additional_config[{MEGAMOE_QUANT_KEY!r}] must be one of "
            f"{MEGAMOE_QUANT_VALUES}, got {value!r}."
        )
    return value


def rubin_quant_kind(
    max_tokens_per_rank: int,
    weight_format: MegaMoEWeightFormat = MEGA_MOE_MXFP4,
    requested: str = "checkpoint",
) -> QuantKind:
    """Routed-expert precision of a server whose layer sees at most
    ``max_tokens_per_rank`` tokens per forward (``requested``: the
    ``megamoe_quant`` value, see :data:`MEGAMOE_QUANT_KEY`)."""
    if max_tokens_per_rank <= 0:
        raise ValueError(f"max_tokens_per_rank must be positive: {max_tokens_per_rank}")
    if requested not in MEGAMOE_QUANT_VALUES:
        raise ValueError(
            f"megamoe_quant must be one of {MEGAMOE_QUANT_VALUES}, got {requested!r}."
        )
    if weight_format is MEGA_MOE_NVFP4:
        if requested not in ("checkpoint", "w4a4_prefill", "nvfp4"):
            raise ValueError(f"megamoe_quant {requested!r} needs MXFP4 weights.")
        return "nvfp4"
    if weight_format is not MEGA_MOE_MXFP4:
        raise ValueError(f"no Rubin MegaMoE kernel for {weight_format.name!r} weights.")
    if requested in _MEGAMOE_QUANT:
        return _MEGAMOE_QUANT[requested]
    w4a4 = max_tokens_per_rank > RUBIN_MX_MAX_TOKENS_PER_RANK
    if requested == "w4a4_prefill" and w4a4:
        return "nvfp4"
    return "mxfp4_mxfp8"


def rubin_kernel_variant(max_tokens_per_rank: int, world_size: int = 16) -> Variant:
    if max_tokens_per_rank <= 0:
        raise ValueError(f"max_tokens_per_rank must be positive: {max_tokens_per_rank}")
    if world_size in RUBIN_INFERENCE_ONLY_EP_SIZES:
        return "inference"
    if max_tokens_per_rank <= RUBIN_GENPHASE_MAX_TOKENS_PER_RANK:
        return "genphase"
    return "inference"


def rubin_bucket_capacities(
    max_tokens_per_rank: int, top_k: int, *, prefill_worker: bool, world_size: int = 16
) -> tuple[int, ...]:
    """Ascending token capacities per rank of a server's compiled buckets
    (automatic): ``max_tokens_per_rank``, preceded by the decode bucket
    (``RUBIN_DECODE_BUCKET_MAX_ROUTES // top_k``) on decoding (not P/D prefill,
    ``prefill_worker``) inference-kernel servers sized above it."""
    if top_k <= 0:
        raise ValueError(f"top_k must be positive: {top_k}")
    decode = RUBIN_DECODE_BUCKET_MAX_ROUTES // top_k
    if world_size in RUBIN_INFERENCE_ONLY_EP_SIZES:
        decode = min(decode, RUBIN_WIDE_EP_DECODE_TOKENS)
    if (
        not prefill_worker
        and rubin_kernel_variant(max_tokens_per_rank, world_size) == "inference"
        and 0 < decode < max_tokens_per_rank
    ):
        return (decode, max_tokens_per_rank)
    return (max_tokens_per_rank,)


@functools.cache
def select_rubin_bucket(
    problem: RubinMoeProblem, world_size: int, max_tokens: int
) -> tuple[RubinBucket, tuple[str, ...]]:
    """The main compiled bucket of a server: capacity ``max_tokens`` per rank, the
    :func:`rubin_kernel_variant` and the shipped VR knob record for it (FlashInfer
    lookup order; :class:`KnobLookupError` when the EP size / variant / precision has
    no record)."""
    buckets, notes = make_buckets(
        SHIPPED_KNOBS,
        problem=problem,
        world_size=world_size,
        points=[(rubin_kernel_variant(max_tokens, world_size), max_tokens, None)],
    )
    return buckets[0], tuple(notes)


def select_rubin_buckets(
    problem: RubinMoeProblem,
    world_size: int,
    max_tokens: int,
    *,
    prefill_worker: bool,
    prefill_buckets: str = "single",
    knob_world_size: int | None = None,
) -> tuple[tuple[RubinBucket, ...], tuple[str, ...]]:
    """Every compiled bucket of a server, ascending (the shape dispatch):

    - the main bucket of :func:`select_rubin_bucket` and, below it, the decode bucket
      of :func:`rubin_bucket_capacities`, which keeps the main bucket's variant and
      knob record (wide EP: its own record);
    - NVFP4 wide-EP decode buckets (``RUBIN_GENPHASE_DECODE_EP_SIZES``, at most
      ``RUBIN_WIDE_EP_DECODE_TOKENS``) on the GenPhase decode scheduler;
    - NVFP4 GenPhase decode buckets of narrower EP decode servers with an even local
      expert count (at most ``RUBIN_DECODE_BUCKET_MAX_ROUTES`` routes) on the same
      decode scheduler knobs instead of the tuner's phase-interleaved record: same
      tile and per-tile accumulation, bitwise-identical outputs;
    - NVFP4 prefill-sized inference buckets (``RUBIN_DEDUP_MIN_TOKENS``) on the dedup
      combine kernel;
    - P/D prefill workers with ``prefill_buckets`` "served_1pnd" (the
      ``megamoe_prefill_buckets`` config key; default "single" keeps the buckets
      above): :data:`PREFILL_WORKER_BUCKET_TABLES` for their (EP size, quant kind).

    Raises (``ValueError``) when the kernel's admission rules refuse a bucket.

    ``knob_world_size`` (benches only; servers leave it None): pick capacities and
    records as at that EP size while the kernel runs at ``world_size`` (a 1-node
    slice that emulates the per-GPU work of a wider EP)."""
    if prefill_buckets not in MEGAMOE_PREFILL_BUCKETS_VALUES:
        raise ValueError(
            f"prefill_buckets must be one of {MEGAMOE_PREFILL_BUCKETS_VALUES}, got "
            f"{prefill_buckets!r}."
        )
    if knob_world_size is not None:
        world_size = knob_world_size
    main, notes = select_rubin_bucket(problem, world_size, max_tokens)
    caps = rubin_bucket_capacities(
        max_tokens, problem.top_k, prefill_worker=prefill_worker, world_size=world_size
    )
    if world_size in RUBIN_INFERENCE_ONLY_EP_SIZES:
        # wide EP: the decode bucket takes its own record (per-shape tile)
        buckets = [
            select_rubin_bucket(problem, world_size, cap)[0] for cap in caps[:-1]
        ]
        own = "its own record"
    else:
        buckets = [RubinBucket(main.variant, cap, main.knobs) for cap in caps[:-1]]
        own = f"knobs of the {main.max_tokens} bucket"
    if world_size in RUBIN_GENPHASE_DECODE_EP_SIZES and problem.quant_kind == "nvfp4":
        buckets = [_genphase_decode(b) for b in buckets]
        main = _genphase_decode(main)
    elif (
        problem.quant_kind == "nvfp4"
        and not prefill_worker
        and world_size not in RUBIN_INFERENCE_ONLY_EP_SIZES
        # the die-aware decode schedule homes one half of the local experts per die:
        # an odd local count (EP12 on 900 slots: 75) keeps the record
        and (problem.num_experts // world_size) % 2 == 0
    ):
        buckets = [_genphase_die_decode(b, problem.top_k) for b in buckets]
        main = _genphase_die_decode(main, problem.top_k)
    if problem.quant_kind == "nvfp4":
        buckets = [_prefill_dedup(b) for b in buckets]
        main = _prefill_dedup(main)
    extra_notes: tuple[str, ...] = ()
    if (
        problem.quant_kind == "nvfp4"
        and not prefill_worker
        and world_size in RUBIN_FUSED_DECODE_EP_SIZES
        and (buckets[0] if buckets else main).max_tokens > RUBIN_WIDE_EP_DECODE_TOKENS
        and (buckets[0] if buckets else main).variant == "inference"
    ):
        # EP16 inference-kernel decode: eligible for the wide-EP decode bucket with
        # the shared expert fused in (enable_fused_shared adds it).
        extra_notes = (RUBIN_FUSED_DECODE_NOTE,)
    if (
        problem.quant_kind == "nvfp4"
        and not prefill_worker
        and world_size in RUBIN_GENPHASE_DECODE_EP_SIZES
    ):
        extra_notes = (*extra_notes, RUBIN_EP32_WIDE_MAIN_NOTE)
    for bucket in (*buckets, main):
        RubinMoeConfig.make(problem, bucket, rank=0, world_size=world_size)
    extra = tuple(f"[{b.variant} {b.max_tokens}] decode bucket, {own}" for b in buckets)
    out, notes = (*buckets, main), notes + extra + extra_notes
    if prefill_worker and prefill_buckets == "served_1pnd":
        out, notes = prefill_bucket_table(problem, world_size, out, notes)
    return out, notes


def prefill_bucket_table(
    problem: RubinMoeProblem,
    world_size: int,
    buckets: tuple[RubinBucket, ...],
    notes: tuple[str, ...],
) -> tuple[tuple[RubinBucket, ...], tuple[str, ...]]:
    """A P/D prefill worker's buckets with :data:`PREFILL_WORKER_BUCKET_TABLES` applied
    for its (EP size, quant kind); unchanged without an entry, or when the main
    bucket is not above every extra capacity of the entry."""
    table = PREFILL_WORKER_BUCKET_TABLES.get((world_size, problem.quant_kind))
    main = buckets[-1]
    if table is None or any(cap >= main.max_tokens for cap, _, _ in table.extra):
        return buckets, notes
    variant, knobs = table.main
    main = dataclasses.replace(main, variant=variant, knobs=knobs)
    extra = [b for b in buckets[:-1]]
    extra += [RubinBucket(v, cap, k) for cap, v, k in table.extra]
    caps = [b.max_tokens for b in extra]
    if len(set(caps)) != len(caps):
        raise ValueError(f"prefill bucket table: duplicate capacities {caps}.")
    out = (*sorted(extra, key=lambda b: b.max_tokens), main)
    for bucket in out:
        RubinMoeConfig.make(problem, bucket, rank=0, world_size=world_size)
    note = "prefill bucket table " + ", ".join(
        f"[{b.variant} {b.max_tokens}]" for b in out
    )
    return out, (*notes, note)


def _prefill_dedup(bucket: RubinBucket) -> RubinBucket:
    """A prefill-sized inference bucket on the refreshed dedup-combine kernel (same
    tile/schedule knobs, token back from standalone warps); others unchanged."""
    if (
        bucket.variant != "inference"
        or bucket.die_sm_mask32 is not None
        or bucket.max_tokens < RUBIN_DEDUP_MIN_TOKENS
    ):
        return bucket
    return dataclasses.replace(
        bucket,
        variant=RUBIN_DEDUP_VARIANT,
        knobs=dataclasses.replace(
            bucket.knobs, token_back_mode=RUBIN_DEDUP_TOKEN_BACK_MODE
        ),
    )


def _genphase_decode(bucket: RubinBucket) -> RubinBucket:
    """A wide-EP bucket of at most :data:`RUBIN_WIDE_EP_DECODE_TOKENS` tokens per rank
    on the GenPhase kernel's decode scheduler; larger buckets unchanged."""
    if (
        bucket.variant != "inference"
        or bucket.max_tokens > RUBIN_WIDE_EP_DECODE_TOKENS
    ):
        return bucket
    return dataclasses.replace(
        bucket, variant="genphase", knobs=RUBIN_GENPHASE_DECODE_KNOBS
    )


def _genphase_die_decode(bucket: RubinBucket, top_k: int) -> RubinBucket:
    """A narrow-EP GenPhase decode bucket of at most
    :data:`RUBIN_DECODE_BUCKET_MAX_ROUTES` routes on the decode scheduler knobs
    (:data:`RUBIN_GENPHASE_DECODE_KNOBS`); others unchanged."""
    if (
        bucket.variant != "genphase"
        or bucket.max_tokens * top_k > RUBIN_DECODE_BUCKET_MAX_ROUTES
    ):
        return bucket
    return dataclasses.replace(bucket, knobs=RUBIN_GENPHASE_DECODE_KNOBS)


# The forward's DPMetadata (held, so its id is never reused) and whether its DP batch
# sizes are equal: computed once per forward, not once per MoE layer.
_dp_uniform_memo: tuple[object, bool] | None = None


def _dp_batches_uniform(dp_metadata) -> bool:
    """Whether every DP rank runs the same token count this forward. A forward
    context builds a new DPMetadata per forward (its counts are never written in
    place), so the answer is cached by object identity; host-only, so a CUDA graph
    capture bakes in the bucket of its own padded size."""
    global _dp_uniform_memo
    memo = _dp_uniform_memo
    if memo is not None and memo[0] is dp_metadata:
        return memo[1]
    counts = dp_metadata.num_tokens_across_dp_cpu
    uniform = int(counts.min()) == int(counts.max())
    _dp_uniform_memo = (dp_metadata, uniform)
    return uniform


# The forward's DPMetadata (held), the sequence-parallel size and the EP-mean live
# tokens per rank: computed once per forward, not once per MoE layer.
_ep_mean_memo: tuple[object, int, int] | None = None


def _ep_mean_tokens(dp_metadata, sp_size: int) -> int:
    """:func:`ep_mean_tokens` of the forward's DP batch sizes (host-only, identical on
    every rank), cached per DPMetadata object."""
    global _ep_mean_memo
    memo = _ep_mean_memo
    if memo is not None and memo[0] is dp_metadata and memo[1] == sp_size:
        return memo[2]
    mean = ep_mean_tokens(dp_metadata.num_tokens_across_dp_cpu, sp_size)
    _ep_mean_memo = (dp_metadata, sp_size, mean)
    return mean


def is_sm107_device() -> bool:
    return current_platform.is_cuda() and current_platform.is_device_capability(
        SM107_CAPABILITY
    )


def check_sm107_megamoe_supported() -> None:
    """Raise unless this process runs on an SM107 (VR200) GPU."""
    if not is_sm107_device():
        raise NotImplementedError(
            "Sm107MegaMoEExperts runs the SM107 MegaMoE kernels and requires an "
            "SM107 (VR200) GPU; use deep_gemm_mega_moe on SM100."
        )


class Sm107MegaMoEExperts(nn.Module):
    """Routed experts of one MoE layer on the SM107 MegaMoE kernels.

    Args (as :class:`DeepGemmMegaMoEExperts`):
        num_experts: Physical experts across EP ranks (the kernel places expert ``g``
            on rank ``g // num_local_experts``).
        weight_format: Checkpoint precision, ``MEGA_MOE_MXFP4`` or
            ``MEGA_MOE_NVFP4`` (ModelOpt export).
        shared_experts: Must be ``None``; the shared expert runs outside the launch
            (or fused, :meth:`enable_fused_shared`).
        max_num_tokens: Most tokens one rank passes to ``forward``; sizes the
            buckets. Defaults to ``max_num_batched_tokens``.
        prefill_worker: Whether this is a P/D prefill instance (its bucket table);
            defaults to :func:`pd_prefill_worker`.
        routed_scaling_factor: The factor folded into ``topk_weights`` by the
            router (sizes the NVFP4 FC1->FC2 wire scale).
    """

    _runtimes: ClassVar[dict[tuple, RubinMegaMoE]] = {}

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        num_experts: int,
        num_local_experts: int,
        experts_start_idx: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        activation: MegaMoEActivation,
        weight_format: MegaMoEWeightFormat = MEGA_MOE_MXFP4,
        shared_experts: nn.Module | None = None,
        num_logical_experts: int | None = None,
        max_num_tokens: int | None = None,
        prefill_worker: bool | None = None,
        routed_scaling_factor: float | None = None,
        prefix: str = "",
    ):
        super().__init__()
        check_sm107_megamoe_supported()
        if weight_format not in (MEGA_MOE_MXFP4, MEGA_MOE_NVFP4):
            raise NotImplementedError(
                "Rubin MegaMoE loads MXFP4 or NVFP4 expert checkpoints, not "
                f"{weight_format.name!r}."
            )
        if activation.name != "situ" or activation.beta <= 0:
            raise NotImplementedError(
                "Rubin MegaMoE runs SiTU with a positive linear beta, got "
                f"{activation}."
            )
        if shared_experts is not None:
            raise NotImplementedError(
                "Rubin MegaMoE does not take an unfused shared expert at "
                "construction; pass it to forward() or use enable_fused_shared()."
            )
        # Redundant slots: ``num_experts`` physical slots hold ``num_logical_experts``
        # logical experts; physical slot ``p`` holds logical ``p % num_logical`` (the
        # default EPLB placement), still linear over the EP ranks. Routed ids are
        # logical; without an EPLB map they address the primary slots ``[0, L)``, so
        # the extra slots only pad the expert count to a multiple of the EP size.
        if num_logical_experts is None:
            num_logical_experts = num_experts
        if not 0 < num_logical_experts <= num_experts:
            raise ValueError(
                f"Rubin MegaMoE: num_logical_experts {num_logical_experts} must be in "
                f"(0, {num_experts}]."
            )
        ep_group = get_ep_group()
        ep_size, ep_rank = ep_group.world_size, ep_group.rank_in_group
        if (
            num_local_experts * ep_size != num_experts
            or experts_start_idx != ep_rank * num_local_experts
        ):
            raise ValueError(
                f"Rubin MegaMoE needs linear expert placement: rank {ep_rank} of EP"
                f"{ep_size} must own experts [{ep_rank * num_local_experts}, "
                f"{(ep_rank + 1) * num_local_experts}) of {num_experts}, got start "
                f"{experts_start_idx} x {num_local_experts}."
            )

        self.prefix = prefix
        self.capture_fn: Callable[[torch.Tensor], None] | None = None
        # EPLB's per-layer views (set_eplb_state); the stager maps and records.
        self.eplb_state = EplbLayerState()
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.experts_start_idx = experts_start_idx
        self.experts_end_idx = experts_start_idx + num_local_experts
        self.num_logical_experts = num_logical_experts
        self.num_redundant_experts = num_experts - num_logical_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_num_tokens = (
            max_num_tokens
            if max_num_tokens is not None
            else vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.weight_format = weight_format
        self.activation = activation
        self.num_shared_experts = 0
        self.shared_spec = None
        self.ep_size = ep_size
        self.quant_kind = rubin_quant_kind(
            self.max_num_tokens, weight_format, megamoe_quant(vllm_config)
        )
        self.die_local_placed = False
        self.situ_betas = (float(activation.alpha), float(activation.beta))
        if routed_scaling_factor is None:
            model_config = getattr(vllm_config, "model_config", None)
            text_config = getattr(model_config, "hf_text_config", None)
            routed_scaling_factor = getattr(text_config, "routed_scaling_factor", None)
        # topk_weights reach the kernel scaled by routed_scaling_factor (<= rsf each).
        self.routed_scaling_factor = float(routed_scaling_factor or 1.0)
        self.problem = RubinMoeProblem(
            num_experts=num_experts,
            top_k=top_k,
            hidden=hidden_size,
            intermediate=intermediate_size,
            situ_beta=float(activation.alpha),
            situ_linear_beta=float(activation.beta),
            quant_kind=self.quant_kind,
            # FC1 input: stock's a1_gscale = 1 / w13_input_scale = 1 (the K3.1 NVFP4
            # export stores 1.0; the MXFP4 checkpoint has no activation scale).
            # FC1->FC2 wire: stock's scale for the routing-weighted wire (never
            # FlashInfer's 1.0, which flushes it); NVFP4 checkpoints are checked
            # against their stored input scales in _nvfp4_scales.
            fc1_norm_const=(
                self.wire_norm_const(1.0) if self.quant_kind == "nvfp4" else 1.0
            ),
        )
        self.prefill_worker = (
            pd_prefill_worker(vllm_config) if prefill_worker is None else prefill_worker
        )
        # NVFP4 scale planes kept compact and expanded one layer ahead (set by
        # prepare_sm107_megamoe when every pair is equal: scale_staging).
        self.compact_scales = scale_staging.wanted(vllm_config, self.prefill_worker)
        self.scale_staging: scale_staging.ScaleStaging | None = None
        self.moe_ordinal = -1
        # MoE layers of the model: an upper bound for the die-local budget check
        # (1 without a model config, e.g. a standalone experts module).
        text_config = getattr(
            getattr(vllm_config, "model_config", None), "hf_text_config", None
        )
        self.num_moe_layers = getattr(text_config, "num_hidden_layers", 1)
        self.prefill_buckets = megamoe_prefill_buckets(vllm_config)
        self.buckets, notes = select_rubin_buckets(
            self.problem,
            ep_size,
            self.max_num_tokens,
            prefill_worker=self.prefill_worker,
            prefill_buckets=self.prefill_buckets,
        )
        if self.prefill_worker and ep_rank == 0:
            # discriminator: which prefill-worker table this server compiled
            logger.info_once(
                "Rubin MegaMoE prefill worker: %s=%s, buckets %s.",
                MEGAMOE_PREFILL_BUCKETS_KEY,
                self.prefill_buckets,
                ", ".join(f"[{b.variant} {b.max_tokens}]" for b in self.buckets),
            )
        self.bucket = self.buckets[-1]
        self.fused_decode_eligible = RUBIN_FUSED_DECODE_NOTE in notes
        self.ep32_wide_main = RUBIN_EP32_WIDE_MAIN_NOTE in notes
        self.dp_size = vllm_config.parallel_config.data_parallel_size
        # Whether forward gets a 1/TP sequence-parallel shard (see ep_tokens).
        self.sequence_parallel = False
        if ep_rank == 0:
            logger.info_once(
                "Rubin MegaMoE: %s checkpoint, %s %s buckets of %s tokens/rank at "
                "EP%d (%s).",
                weight_format.name,
                self.quant_kind,
                self.bucket.variant,
                tuple(b.max_tokens for b in self.buckets),  # info_once hashes args
                ep_size,
                "; ".join(notes),
            )
        # Kernel-layout weights, set by process_weights_after_loading.
        self.kernel_weights: RubinMoeWeights | None = None
        # Local experts [lo, hi) this rank holds: all of them, except under expert
        # DWDP, where each layer after the first keeps only the half its engine
        # owns (dwdp.ExpertDwdp.claim). NVFP4 checkpoints then allocate and load only
        # that half of the codes and block scales (the per-expert global scales stay
        # whole: they are the kernel's alphas for both halves).
        dwdp.configure(vllm_config.parallel_config)
        self.resident_experts = (0, num_local_experts)
        expert_dwdp = dwdp.get()
        if expert_dwdp is not None:
            self._dwdp_layer, lo, hi = expert_dwdp.claim(num_local_experts)
            self.resident_experts = (lo, hi)
            # Converted late, by prepare_sm107_megamoe after the model's non-expert
            # DWDP (no die holds the full non-expert copy and every expert half at
            # once): the generic post-load hooks skip this module.
            self.defer_weight_processing = True
        self.sharded_experts = weight_format is MEGA_MOE_NVFP4 and (
            self.resident_experts != (0, num_local_experts)
        )

        if weight_format is MEGA_MOE_NVFP4:
            self._create_nvfp4_weights()
        else:
            self._create_weights()
        for name, param in self.named_parameters(recurse=False):
            set_weight_attrs(param, {"weight_loader": self.weight_loader})
            if name.endswith("weight_scale"):
                param.quant_method = "block"

        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    @property
    def has_fused_shared_experts(self) -> bool:
        return False

    @property
    def layer_id(self) -> int:
        return extract_layer_index(self.prefix)

    # -- checkpoint-layout parameters -------------------------------------------------

    def _create_weights(self) -> None:
        """Canonical MXFP4 parameters, local expert on dim 0 (DeepGEMM's names,
        shapes and dtypes): ``w13`` rows ``[0, I)`` gate (w1), ``[I, 2I)`` up (w3);
        packed E2M1 codes as int8 ``(rows, K/2)``; UE8M0 scales row-major as int32
        ``(rows, K/128)``, i.e. bytes ``(rows, K/32)``."""
        e, h, i = self.num_local_experts, self.hidden_size, self.intermediate_size
        group = 4 * MX_BLOCK
        if h % group or i % group:
            raise ValueError(
                f"Rubin MegaMoE needs hidden and intermediate sizes that are multiples "
                f"of {group}, got {h} and {i}."
            )
        shapes = {
            "w13_weight": ((e, 2 * i, h // 2), torch.int8),
            "w13_weight_scale": ((e, 2 * i, h // group), torch.int32),
            "w2_weight": ((e, h, i // 2), torch.int8),
            "w2_weight_scale": ((e, h, i // group), torch.int32),
        }
        for name, (shape, dtype) in shapes.items():
            data = torch.zeros(shape, dtype=dtype)
            self.register_parameter(name, nn.Parameter(data, requires_grad=False))

    # Dummy values of the NVFP4 scale parameters (``--load-format dummy``): finite,
    # positive power-of-two scales like the ModelOpt export's (random E4M3 bytes
    # include NaN; zero scales would zero the experts).
    _NVFP4_DUMMY_SCALES: ClassVar[dict[str, float]] = {
        "weight_scale": 1.0,
        "weight_scale_2": 2.0**-13,
        "input_scale": 1.0,
    }

    def _create_nvfp4_weights(self) -> None:
        """ModelOpt NVFP4 parameters as stored, local expert on dim 0: ``w13`` rows
        ``[0, I)`` gate (w1), ``[I, 2I)`` up (w3); packed E2M1 codes uint8 ``(rows,
        K/2)``; E4M3 block-16 scales ``(rows, K/16)``; per-expert fp32
        ``weight_scale_2`` and ``input_scale`` (``w13_*`` columns: w1, w3)."""
        e, h, i = self.num_local_experts, self.hidden_size, self.intermediate_size
        group = 4 * MX_BLOCK
        if h % group or i % group:
            raise ValueError(
                f"Rubin MegaMoE needs hidden and intermediate sizes that are multiples "
                f"of {group}, got {h} and {i}."
            )
        lo, hi = self.resident_experts
        r = hi - lo  # resident experts (codes and block scales)
        e4m3 = torch.float8_e4m3fn
        shapes = {
            "w13_weight": ((r, 2 * i, h // 2), torch.uint8),
            "w13_weight_scale": ((r, 2 * i, h // NV_BLOCK), e4m3),
            "w13_weight_scale_2": ((e, 2), torch.float32),
            "w13_input_scale": ((e, 2), torch.float32),
            "w2_weight": ((r, h, i // 2), torch.uint8),
            "w2_weight_scale": ((r, h, i // NV_BLOCK), e4m3),
            "w2_weight_scale_2": ((e,), torch.float32),
            "w2_input_scale": ((e,), torch.float32),
        }
        for name, (shape, dtype) in shapes.items():
            param = nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
            self.register_parameter(name, param)
            suffix = name.split("_", 1)[1]
            if suffix in self._NVFP4_DUMMY_SCALES:
                param.dummy_weight_value = self._NVFP4_DUMMY_SCALES[suffix]

    def _map_global_expert_id(self, expert_id: int) -> list[int]:
        """Local slots that logical expert ``expert_id`` occupies on this rank."""
        physical_ids: list[int] = []
        for p in range(self.experts_start_idx, self.experts_end_idx):
            if p % self.num_logical_experts == expert_id:
                physical_ids.append(p - self.experts_start_idx)
        return physical_ids

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        if self.kernel_weights is not None:
            raise RuntimeError(
                f"{self.prefix}: Rubin MegaMoE converted its experts to the kernel "
                "layout at load; reloading weights is not supported."
            )
        nvfp4 = self.weight_format is MEGA_MOE_NVFP4
        is_global = weight_name.endswith(("weight_scale_2", "input_scale"))
        if is_global and not nvfp4:
            raise ValueError(
                f"{weight_name}: this Rubin MegaMoE layer loads MXFP4 experts (codes + "
                "UE8M0 scales) only."
            )
        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"Unsupported expert shard id: {shard_id}")
        local_expert_ids = self._map_global_expert_id(expert_id)
        param_prefix = "w2_" if shard_id == "w2" else "w13_"
        if not local_expert_ids or param_prefix not in weight_name:
            return False if return_success else None
        if is_global:
            if loaded_weight.numel() != 1:
                raise ValueError(
                    f"{weight_name}: expected one value per expert, got shape "
                    f"{tuple(loaded_weight.shape)}."
                )
            value = loaded_weight.reshape(()).to(torch.float32)
            for local_expert_id in local_expert_ids:
                slot = param.data[local_expert_id]
                if shard_id != "w2":
                    slot = slot[0 if shard_id == "w1" else 1]
                slot.copy_(value)
            return True if return_success else None
        is_scale = weight_name.endswith("weight_scale")
        scale_dtype = torch.float8_e4m3fn if nvfp4 else torch.int32
        if is_scale != (param.dtype == scale_dtype):
            raise ValueError(f"{weight_name} does not match its {param.dtype} param.")
        if (
            nvfp4
            and is_scale
            and loaded_weight.dtype not in (torch.float8_e4m3fn, torch.uint8)
        ):
            raise ValueError(
                f"{weight_name}: NVFP4 block scales must be E4M3, got "
                f"{loaded_weight.dtype}."
            )
        if self.sharded_experts:  # only the resident experts' rows exist
            lo, hi = self.resident_experts
            local_expert_ids = [x - lo for x in local_expert_ids if lo <= x < hi]
            if not local_expert_ids:
                return False if return_success else None
        for local_expert_id in local_expert_ids:
            self._load_weight(param.data[local_expert_id], loaded_weight, shard_id)
        return True if return_success else None

    @staticmethod
    def _load_weight(dst: torch.Tensor, src: torch.Tensor, shard_id: str) -> None:
        """Copy checkpoint shard ``src`` (one expert's w1 / w3 / w2 codes or scales,
        one byte per element) into its rows of one expert's ``dst`` as stored."""
        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"Unsupported expert shard id: {shard_id}")
        if src.element_size() != 1:
            raise ValueError(
                f"Rubin MegaMoE expects 1-byte FP4 codes / block scales, got "
                f"{src.dtype}."
            )
        dst = dst.view(torch.uint8)
        rows = dst.shape[0] // (1 if shard_id == "w2" else 2)
        if tuple(src.shape) != (rows, dst.shape[1]):
            raise ValueError(
                f"Rubin MegaMoE {shard_id} shard shape {tuple(src.shape)} does not "
                f"match the expert slice ({rows}, {dst.shape[1]})."
            )
        row0 = rows if shard_id == "w3" else 0
        dst[row0 : row0 + rows].copy_(src.view(torch.uint8))

    def canonical_weights(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(w13, w13_scale, w2, w2_scale)`` uint8 views in the ``weights``
        canonical layout."""
        return (
            self.w13_weight.data.view(torch.uint8),
            self.w13_weight_scale.data.view(torch.uint8),
            self.w2_weight.data.view(torch.uint8),
            self.w2_weight_scale.data.view(torch.uint8),
        )

    def wire_norm_const(self, fc2_input_gscale: float) -> float:
        """NVFP4 ``fc1_norm_const`` for a stock FC2-input global scale
        (:func:`~.config.nvfp4_fc1_norm_const`)."""
        return nvfp4_fc1_norm_const(
            top_k=self.top_k,
            situ_beta=self.situ_betas[0],
            situ_linear_beta=self.situ_betas[1],
            fc2_input_gscale=fc2_input_gscale,
            routed_scaling_factor=self.routed_scaling_factor,
        )

    def _nvfp4_scales(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-expert ``(w13 weight_scale_2, w2 weight_scale_2, fc1_norm_const)`` of
        the loaded NVFP4 experts (``fc1_alpha = w13 weight_scale_2 /
        input_norm_const``, ``fc2_alpha = w2 weight_scale_2 / fc1_norm_const``), from
        the checkpoint's own scales as stock NVFP4 MoE reads them (``a1_gscale = 1 /
        w13_input_scale``, ``a2_gscale = 1 / w2_input_scale``, alphas ``input_scale *
        weight_scale_2``; ``fused_moe/oracle/nvfp4.py``,
        ``experts/trtllm_nvfp4_moe.py``).

        The kernel takes one FC1 scale per expert, so every ``w1`` / ``w3``
        ``weight_scale_2`` pair must be equal. The FC1 input is staged once per token
        before dispatch with the layer's ``input_norm_const``, so ``1 /
        w13_input_scale`` must equal it for every expert. The FC1->FC2 wire takes
        ``fc1_norm_const = wire_norm_const(1 / w2_input_scale)`` per expert (the
        routing weight is applied before that requantization here, after FC2 in
        stock). The Kimi K3.1 ModelOpt export stores ``input_scale`` 1.0 everywhere
        (no activation calibration): ``input_norm_const`` 1, ``fc1_norm_const`` 16.
        Anything not representable exactly raises instead of changing the math.
        """
        ws13 = self.w13_weight_scale_2.data
        if not torch.equal(ws13[:, 0], ws13[:, 1]):
            bad = (ws13[:, 0] != ws13[:, 1]).nonzero().flatten()[:8].tolist()
            raise ValueError(
                f"{self.prefix}: w1 and w3 weight_scale_2 differ for local experts "
                f"{bad}; the Rubin NVFP4 kernel takes one FC1 scale per expert."
            )
        a13 = self.w13_input_scale.data.to(torch.float64)
        a2 = self.w2_input_scale.data.to(torch.float64)
        for name, scales in (("w13_input_scale", a13), ("w2_input_scale", a2)):
            if not bool(torch.isfinite(scales).all()) or not bool((scales > 0).all()):
                raise ValueError(f"{self.prefix}: {name} must be finite and positive.")
        input_norm = float(self.problem.input_norm_const)
        if not bool((1.0 / a13 == input_norm).all()):
            raise NotImplementedError(
                f"{self.prefix}: w13_input_scale values {a13.unique()[:8].tolist()}; "
                f"the Rubin NVFP4 path stages the FC1 input with one global scale "
                f"(1 / input_scale = {input_norm})."
            )
        norms = {
            float(v): self.wire_norm_const(1.0 / float(v)) for v in a2.unique().tolist()
        }
        fc1_norm = torch.tensor(
            [norms[float(v)] for v in a2.tolist()],
            dtype=torch.float32,
            device=ws13.device,
        )
        return ws13[:, 0].clone(), self.w2_weight_scale_2.data.clone(), fc1_norm

    def _prepare_resident_nvfp4(self, runtime: RubinMegaMoE) -> RubinMoeWeights:
        """Expert DWDP, NVFP4: the kernel layout of the resident half (the layout is
        per expert, so the half converts to the same bytes as the same experts of a
        whole conversion), with every local expert's alphas."""
        lo, hi = self.resident_experts
        ws13, ws2, fc1_norm = self._nvfp4_scales()
        for name, g in (("w13", ws13), ("w2", ws2)):
            if not bool(torch.isfinite(g).all()) or not bool((g > 0).all()):
                raise ValueError(
                    f"{self.prefix}: {name} weight_scale_2 must be finite and positive."
                )
        weights = runtime.prepare_nvfp4_checkpoint_weights(
            *self.canonical_weights(),
            ws13[lo:hi].contiguous(),
            ws2[lo:hi].contiguous(),
            fc1_norm_const=fc1_norm[lo:hi].contiguous(),
            num_experts=hi - lo,
        )
        fc1_alpha, fc2_alpha, fc1_norm = nvfp4_checkpoint_alphas(
            ws13, ws2, self.problem.input_norm_const, fc1_norm
        )
        return weights._replace(
            fc1_alpha=fc1_alpha,
            fc2_alpha=fc2_alpha,
            fc1_norm_const=fc1_norm,
        )

    def reserve_sms_for_shared_expert(
        self,
        max_sm_count: int = RUBIN_SHARED_OVERLAP_MAX_SMS,
        *,
        die_local: bool = True,
    ) -> None:
        """Cap this layer's persistent grid at ``max_sm_count`` (default
        :data:`RUBIN_SHARED_OVERLAP_MAX_SMS`, the decode SP measurement) so a shared
        expert the caller runs on another stream gets the remaining SMs, unless the
        buckets stream die-locally (below). ``die_local=False`` keeps the cap where
        the decode die-local policy would take the full grid (prefill-sized wide-EP
        layers). Every layer of the EP group must make the same call (the bucket
        keys the shared runtime); it must come before the runtime is built."""
        if self.kernel_weights is not None:
            raise RuntimeError(
                f"{self.prefix}: reserve_sms_for_shared_expert after the runtime "
                "was built."
            )

        # A capped grid launches preferred-shape clusters only: the mixed-CGA
        # fallback clusters exist to fill the SMs the cap leaves to the shared
        # expert. Tiles and their accumulation order do not depend on the grid.
        # Every compiled bucket: forward picks one per batch, and each must leave
        # the shared expert its SMs.
        # Decode servers also stream each die's experts from its own HBM
        # (``die_local``; the phase-interleaved schedule on one cluster shape, or the
        # GenPhase decode scheduler), when every EP rank has a trusted die map.
        # Die-local streams then take the full grid (no SM cap): measured on VR200
        # (EP16 decode shape on EP4, 8 layers of MegaMoE + side-stream shared expert
        # + latent up, CUDA graph, p50 us/layer at 32 / 52 / 64 tok/rank): capped
        # die-oblivious 151.8 / 161.7 / 162.4, capped die-local 148.3 / 158.6 /
        # 158.9, full-grid die-local 140.8 / 149.8 / 150.5 (bitwise equal). The
        # prefill-sized dedup buckets have no die-split schedule: they keep the
        # die-oblivious form and leave the decode buckets' die-local choice alone.
        # Expert DWDP homes each half of a layer's experts on its die, so every
        # phase-interleaved inference bucket streams die-locally, prefill included.
        def die_streams(bucket: RubinBucket) -> bool:
            if bucket.variant in DEDUP_VARIANTS:
                return False
            if dwdp.ENABLED:
                return (
                    bucket.variant == "inference"
                    and tuple(bucket.knobs.schedule_policy)[0] == "phase_interleave"
                )
            return True

        die_mask = None
        if (dwdp.ENABLED and any(die_streams(b) for b in self.buckets)) or (
            die_local
            and not self.prefill_worker
            and all(
                tuple(bucket.knobs.schedule_policy)[0]
                == ("decode" if bucket.variant == "genphase" else "phase_interleave")
                for bucket in self.buckets
                if bucket.variant not in DEDUP_VARIANTS
            )
        ):
            from . import die_local as die_local_mod

            # One decision per EP group (the mask's presence picks the kernel
            # layout every rank must share); per-GPU mask values may differ.
            die_mask = die_local_mod.ep_agreed_die_sm_mask32()

        def _placed(bucket: RubinBucket) -> RubinBucket:
            mask = die_mask if die_streams(bucket) else None
            return dataclasses.replace(
                bucket,
                knobs=dataclasses.replace(bucket.knobs, fallback_cluster_shape_mn=None),
                max_sm_count=max_sm_count if mask is None else None,
                die_sm_mask32=mask,
            )

        self.buckets = tuple(_placed(bucket) for bucket in self.buckets)
        self.bucket = self.buckets[-1]
        # The overlap runs under sequence parallelism: each TP rank holds a 1/TP
        # shard of its DP batch (sequence_parallel_chunk).
        self.sequence_parallel = True

    def enable_fused_shared(self, hidden: int, intermediate: int) -> bool:
        """Switch this layer's small decode buckets (at most
        ``RUBIN_FUSED_SHARED_MAX_TOKENS`` tokens per rank; a GenPhase server sized
        above ``RUBIN_WIDE_EP_DECODE_TOKENS`` first adds a bucket of that size) to
        the GenPhase kernel with an MXFP8 E4M3 shared expert of ``(hidden,
        intermediate)`` fused in (its FC1 tiles run under the dispatch; the
        side-stream shared expert then has nothing left to overlap). NVFP4 decode
        servers only; larger buckets keep their kernel. Returns whether a bucket
        switched. Same call on every layer of the EP group (the buckets key the
        runtime); then :meth:`warmup_fused_shared` before CUDA graph capture."""
        if self.prefill_worker:
            return False
        first = self.buckets[0]
        if (
            (first.variant == "genphase" or self.fused_decode_eligible)
            and first.max_tokens > RUBIN_WIDE_EP_DECODE_TOKENS
            and self.problem.quant_kind == "nvfp4"
        ):
            # Steps of at most RUBIN_WIDE_EP_DECODE_TOKENS tokens per rank run the
            # fused shared expert, larger ones keep their bucket and the side-stream
            # shared expert. Same kernel family and math; one more bucket (arena,
            # workspace) in the runtime built for the fused buckets.
            self.buckets = (
                dataclasses.replace(first, max_tokens=RUBIN_WIDE_EP_DECODE_TOKENS),
                *self.buckets,
            )
            logger.info_once(
                "Rubin MegaMoE: EP%d %s decode adds the %d-token fused-shared "
                "bucket below its %d bucket.",
                self.ep_size,
                first.variant,
                RUBIN_WIDE_EP_DECODE_TOKENS,
                first.max_tokens,
            )
        switched = False
        buckets = []
        limit = max(RUBIN_WIDE_EP_DECODE_TOKENS, RUBIN_FUSED_SHARED_MAX_TOKENS)
        for bucket in self.buckets:
            if (
                bucket.max_tokens <= limit
                or (
                    bucket.variant == "genphase"
                    and bucket.knobs == RUBIN_GENPHASE_DECODE_KNOBS
                    and bucket.max_tokens <= RUBIN_FUSED_SHARED_GENPHASE_MAX_TOKENS
                )
                or (
                    # EP32 main bucket from the inference record (RUBIN_EP32_WIDE_MAIN_NOTE)
                    bucket.variant == "inference"
                    and (
                        getattr(self, "ep32_wide_main", False)
                        or self.ep_size in RUBIN_GENPHASE_DECODE_EP_SIZES
                    )
                    and bucket.max_tokens <= RUBIN_FUSED_SHARED_GENPHASE_MAX_TOKENS
                )
            ) and self.problem.quant_kind == "nvfp4":
                if (
                    bucket.variant == "inference"
                    and bucket.max_tokens > RUBIN_FUSED_SHARED_MAX_TOKENS
                ):
                    logger.info_once(
                        "Rubin MegaMoE: EP32 wide-EP main bucket %d (inference "
                        "record) runs GenPhase 2BLK with the fused shared expert.",
                        bucket.max_tokens,
                    )
                bucket = dataclasses.replace(
                    bucket,
                    variant="genphase",
                    knobs=(
                        RUBIN_GENPHASE_FUSED_SHARED_KNOBS
                        if bucket.max_tokens <= RUBIN_WIDE_EP_DECODE_TOKENS
                        else RUBIN_GENPHASE_FUSED_SHARED_KNOBS_2BLK
                    ),
                    max_sm_count=None,
                    shared=(hidden, intermediate),
                )
                switched = True
            buckets.append(bucket)
        self.buckets = tuple(buckets)
        self.bucket = self.buckets[-1]
        for bucket in self.buckets:  # the kernel's admission rules (raises)
            if bucket.shared is not None:
                RubinMoeConfig.make(
                    self.problem, bucket, rank=0, world_size=self.ep_size
                )
        return switched

    def fused_shared(self, num_tokens: int) -> bool:
        """Whether a forward of ``num_tokens`` runs the fused shared expert (it then
        takes ``fused_shared=``)."""
        return self.select_bucket(num_tokens).shared is not None

    def home_fused_shared_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """The fused shared expert's FC1 weight rows ``[N, K]`` (contiguous, 16-row
        gate/up stripes) homed per die (feature halves, as :meth:`warmup_fused_shared`
        homes FC1) on die-local buckets: a die-local copy the caller swaps in for
        ``rows``; ``rows`` itself otherwise."""
        if self.bucket.die_sm_mask32 is None:
            return rows
        from .die_local import place_halves

        return place_halves(rows)

    def warmup_fused_shared(self, shared, placed: bool = False):
        """Collective: build, compile and warm the fused-shared runtime with one
        layer's ``session.FusedSharedArgs``; returns the arguments to launch with
        (FC1 homed per die on die-local buckets, unless ``placed``: FC1 views rows
        already homed by :meth:`home_fused_shared_rows`)."""
        if self.kernel_weights is None:
            raise RuntimeError(f"{self.prefix}: warmup_fused_shared before weights.")
        if self.bucket.die_sm_mask32 is not None and not placed:
            from .die_local import place_halves

            # FC1 [1, K, N] is a K-major view of the striped [1, N, K] copy: home its
            # feature halves per die (the decode scheduler claims them die-local).
            w = shared.fc1[0]
            homed = place_halves(w.permute(0, 2, 1)).permute(0, 2, 1)
            shared = shared._replace(fc1=(homed, shared.fc1[1]))
        self.get_runtime().warmup(self.kernel_weights, shared=shared)
        self._warm_fused_shared = shared
        return shared

    # -- runtime / kernel layout -----------------------------------------------------

    def get_runtime(self) -> RubinMegaMoE:
        """The EP group's shared :class:`RubinMegaMoE` for this layer's problem and
        buckets (collective on first use: symmetric arena, compile objects)."""
        from .runtime import RubinMegaMoE

        group = get_ep_group().device_group
        key = (
            id(group),
            torch.accelerator.current_device_index(),
            self.problem,
            self.buckets,
        )
        runtime = self._runtimes.get(key)
        if runtime is None:
            runtime = RubinMegaMoE(self.problem, group, list(self.buckets))
            self._runtimes[key] = runtime
        return runtime

    def process_weights_after_loading(self) -> None:
        """Checkpoint layout -> kernel layout for :attr:`quant_kind`, then free the
        checkpoint copy. Collective over the EP group (the runtime's arena on first
        use, and a failure on any rank raises on every rank instead of hanging the
        others)."""
        if self.kernel_weights is not None:
            return
        runtime = self.get_runtime()
        error: Exception | None = None
        weights = None
        try:
            if self.weight_format is MEGA_MOE_NVFP4 and self.sharded_experts:
                weights = self._prepare_resident_nvfp4(runtime)
            elif self.weight_format is MEGA_MOE_NVFP4:
                ws13, ws2, fc1_norm = self._nvfp4_scales()
                weights = runtime.prepare_nvfp4_checkpoint_weights(
                    *self.canonical_weights(), ws13, ws2, fc1_norm_const=fc1_norm
                )
            else:
                weights = runtime.prepare_weights(
                    *self.canonical_weights(), layer_id=self.layer_id
                )
        except Exception as exc:  # re-raised below, after the ranks agree
            error = exc
        ok = torch.tensor([0 if error is not None else 1], dtype=torch.int32)
        cpu_group = get_ep_group().cpu_group
        torch.distributed.all_reduce(
            ok, op=torch.distributed.ReduceOp.MIN, group=cpu_group
        )
        if error is not None:
            raise error
        if not int(ok):
            raise RuntimeError(
                f"{self.prefix}: Rubin MegaMoE weight preparation failed on another "
                "EP rank (see its log)."
            )
        assert weights is not None
        expert_dwdp = dwdp.get()
        if expert_dwdp is not None:
            lo, hi = self.resident_experts
            if not self.sharded_experts and (lo, hi) != (0, self.num_local_experts):
                # Converted whole (MXFP4: the alphas come from the conversion):
                # keep the home half.
                weights = weights._replace(
                    fc1=tuple(t[lo:hi] for t in weights.fc1),
                    fc2=tuple(t[lo:hi] for t in weights.fc2),
                )
            weights = expert_dwdp.register(self, weights)
        elif self.bucket.die_sm_mask32 is not None and _die_local_fits(
            weights, self.num_moe_layers
        ):
            from .die_local import place_experts

            weights = place_experts(weights)
            self.die_local_placed = True
        self.kernel_weights = weights
        if weights.report is not None and get_ep_group().rank_in_group == 0:
            logger.debug("%s: %s", self.prefix, weights.report.summary())
        # The kernel copy replaces the checkpoint layout (the MX path may alias w2).
        for _, param in self.named_parameters(recurse=False):
            param.data = torch.empty(0, dtype=param.dtype, device=param.device)
        if self.bucket.die_sm_mask32 is not None or dwdp.ENABLED:
            del weights
            torch.accelerator.empty_cache()  # the default-allocated originals

    # -- EPLB -------------------------------------------------------------------------

    def set_eplb_state(
        self,
        moe_layer_idx: int,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.eplb_state.set_layer_state(
            moe_layer_idx,
            expert_load_view,
            logical_to_physical_map,
            logical_replica_count,
        )

    def get_expert_weights(self) -> list[torch.Tensor]:
        """Every kernel-layout tensor as a contiguous ``(num_local_experts, -1)``
        view (EPLB moves whole local-expert rows in place, so the bound launch
        arguments keep their pointers). With compact NVFP4 scale planes
        (``scale_staging``) the compact planes are moved; their staging slots are
        re-expanded before each use."""
        w = self.kernel_weights
        if w is None:
            raise RuntimeError(
                f"{self.prefix}: EPLB needs the kernel-layout experts; run "
                "process_weights_after_loading first."
            )
        legs = None
        if self.scale_staging is not None:
            legs = self.scale_staging.legs[self.moe_ordinal]
        return eplb_weight_views(w, self.num_local_experts, scale_legs=legs)

    @property
    def die_streams(self) -> bool:
        """Whether this layer's kernel splits its local experts by die (a compiled
        non-dedup bucket carries ``die_sm_mask32``: local slots ``[0, L/2)`` run by
        die 0's SMs, ``[L/2, L)`` by die 1's), whether or not the weights were homed
        die-locally (``die_local_placed``: that only decides where the bytes
        live). EPLB then balances the die halves (the model's
        ``eplb_packs_per_rank``)."""
        return any(
            b.die_sm_mask32 is not None
            for b in self.buckets
            if b.variant not in DEDUP_VARIANTS
        )

    # -- compact scale planes ---------------------------------------------------------

    def wait_scales(self) -> None:
        """Before this layer's kernel launch: its scale planes are expanded."""
        if self.scale_staging is not None:
            self.scale_staging.before_kernel(self.moe_ordinal)

    def prefetch_next_scales(self) -> None:
        """After this layer's kernel launch: expand the next MoE layer's planes."""
        if self.scale_staging is not None:
            self.scale_staging.after_kernel(self.moe_ordinal)

    def update_expert_map(self) -> None:
        pass

    # -- forward ----------------------------------------------------------------------

    def select_bucket(self, num_tokens: int) -> RubinBucket:
        """The bucket for a forward of ``num_tokens`` tokens on this rank.

        The kernel's lock-step contract needs the same bucket on every EP rank. An EP
        rank's token count is its DP rank's (DP-padded) batch, or its 1/TP shard of
        it, the same on every TP rank of the DP group; so equal DP batch sizes make
        ``num_tokens`` EP-uniform and the smallest bucket holding it is taken. With
        unequal DP batch sizes (identical ``num_tokens_across_dp`` on every rank) all
        ranks take the largest bucket. Raises when DP > 1 without DP metadata.
        """
        if num_tokens > self.max_num_tokens:
            raise ValueError(
                f"Rubin MegaMoE got {num_tokens} tokens, but its buckets were sized "
                f"for {self.max_num_tokens}."
            )
        buckets = self.buckets
        if len(buckets) == 1:
            return buckets[0]
        if self.dp_size > 1:
            dp_metadata = (
                get_forward_context().dp_metadata
                if is_forward_context_available()
                else None
            )
            if dp_metadata is None:
                raise RuntimeError(
                    f"{self.prefix}: Rubin MegaMoE at DP{self.dp_size} needs the "
                    "forward context's DP metadata to pick an EP-uniform bucket."
                )
            if not _dp_batches_uniform(dp_metadata):
                return buckets[-1]
        for b in buckets:
            if num_tokens <= b.max_tokens:
                return b
        raise AssertionError("unreachable: the largest bucket holds max_num_tokens")

    def ep_tokens(self, num_tokens: int) -> int | None:
        """EP-uniform live tokens per rank of this forward (the EP mean, which sets
        each rank's expert work). ``num_tokens`` itself at DP1 (every EP rank holds
        the same count); None (the bucket capacity) at DP > 1 without DP metadata,
        which every rank sees alike."""
        if self.dp_size == 1:
            return num_tokens
        dp_metadata = (
            get_forward_context().dp_metadata
            if is_forward_context_available()
            else None
        )
        if dp_metadata is None:
            return None
        sp_size = (
            get_tensor_model_parallel_world_size() if self.sequence_parallel else 1
        )
        return _ep_mean_tokens(dp_metadata, sp_size)

    def _eplb_stage(self, row_offset: int = 0) -> EplbStage | None:
        """The stager's EPLB tensors (it masks the padding, then maps the logical
        ids to physical slots and records the load in its one launch), or None
        without an EPLB map. ``row_offset``: a later sub-call of a split batch, whose
        stager compares launch-local rows with the forward's unpadded count."""
        state = self.eplb_state
        if state.logical_to_physical_map is None:
            return None
        from .staging import EplbStage

        assert state.expert_load_view is not None
        assert state.logical_replica_count is not None
        assert state.should_record_tensor is not None
        unpadded = (
            state.num_unpadded_tokens_tensors[dbo_current_ubatch_id()]
            if state.num_unpadded_tokens_tensors is not None
            else None
        )
        if unpadded is not None and row_offset:
            unpadded = (unpadded - row_offset).clamp_(min=0)
        return EplbStage(
            state.logical_to_physical_map,
            state.logical_replica_count,
            state.expert_load_view,
            state.should_record_tensor,
            unpadded,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: nn.Module | None = None,
        is_padding: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        ep_tokens: int | None = None,
        output_rmsnorm: nn.Module | None = None,
        fused_shared=None,
        eplb_row_offset: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the routed experts (and an unfused ``shared_experts``) on this rank's
        tokens; arguments and result as :meth:`DeepGemmMegaMoEExperts.forward`.

        ``output_rmsnorm``: the routed output's consumer RMSNorm (the latent norm),
        applied inside the kernel's top-k reduce (result = ``output_rmsnorm(routed
        output)``, stock ``rms_norm`` numerics); :func:`prepare_output_rmsnorm` it
        before capture.

        ``fused_shared``: the fused MXFP8 shared expert's ``FusedSharedArgs`` on a
        fused-shared bucket (:meth:`enable_fused_shared`); the result is then
        ``(routed, shared_out)``.

        ``topk_weights`` carry ``routed_scaling_factor``; padding rows (``is_padding``
        or the forward context's under ``VLLM_MOE_SKIP_PADDING``) are masked to -1.
        Every EP rank must call each layer the same number of times (the kernel
        synchronizes the group), as with DeepGEMM MegaMoE.
        ``out``: optional output rows; ``ep_tokens``: EP-uniform live tokens per
        rank of this launch (default: from the forward's DP batch sizes), set by
        callers that split a batch into several launches; ``eplb_row_offset``: the
        first row of this launch in the forward's batch (such callers), so EPLB
        records the load of exactly the forward's unpadded rows.
        """
        weights = self.kernel_weights
        if weights is None:
            raise RuntimeError(
                f"{self.prefix}: Rubin MegaMoE used before "
                "process_weights_after_loading (prepare_sm107_megamoe)."
            )
        expert_dwdp = dwdp.get()
        if expert_dwdp is not None:
            expert_dwdp.before_experts(self)
        self.wait_scales()
        num_tokens = hidden_states.shape[0]
        # Static per captured CUDA graph size (shape-only + host DP metadata).
        bucket = self.select_bucket(num_tokens)
        if (
            is_padding is None
            and envs.VLLM_MOE_SKIP_PADDING
            and is_forward_context_available()
        ):
            is_padding = get_forward_context().is_padding
        if is_padding is not None:
            is_padding = is_padding[:num_tokens]

        if self.capture_fn is not None:
            self.capture_fn(topk_ids)

        eplb = self._eplb_stage(eplb_row_offset)
        extra: dict[str, Any] = {}
        if output_rmsnorm is not None:
            if shared_experts is not None:
                raise ValueError(
                    "output_rmsnorm with an unfused shared expert is not supported."
                )
            extra["rmsnorm"] = rmsnorm_args(output_rmsnorm)
        drop_shared = False
        if fused_shared is not None:
            if shared_experts is not None or bucket.shared is None:
                raise ValueError(
                    f"{self.prefix}: no fused shared expert at {num_tokens} tokens."
                )
            extra["shared"] = fused_shared
        elif bucket.shared is not None:
            # A caller that runs its own shared expert (e.g. a context prefill on a
            # decode server): the fused bucket's shared tiles run on the warmed
            # operands and their output is dropped.
            extra["shared"] = getattr(self, "_warm_fused_shared", None)
            if extra["shared"] is None:
                raise ValueError(
                    f"{self.prefix}: the {bucket.max_tokens} bucket fuses the shared "
                    "expert."
                )
            drop_shared = True
        y = self.get_runtime().forward(
            hidden_states,
            topk_ids,
            topk_weights,
            weights,
            bucket=bucket,
            out=out,
            is_padding=is_padding,
            owner=self.prefix,
            ep_tokens=self.ep_tokens(num_tokens) if ep_tokens is None else ep_tokens,
            eplb=eplb,
            **extra,
        )
        self.prefetch_next_scales()
        if drop_shared:
            y = y[0]
        if shared_experts is not None:
            y += shared_experts(hidden_states)
        if expert_dwdp is not None:
            expert_dwdp.after_experts(self)
        return y


def eplb_weight_views(
    w: Any, num_local_experts: int, scale_legs: tuple | None = None
) -> list[torch.Tensor]:
    """The EPLB row views of one layer's kernel-layout experts (``RubinMoeWeights``):
    FC1 / FC2 codes (logical ``(E, K/2, N)`` of the K-major storage), their block-scale
    planes (``scale_legs``: the compact planes of ``scale_staging`` instead) and the
    per-expert alphas / FC1 norm constants, each a contiguous ``(num_local_experts,
    -1)`` view. Moving row ``i`` of every view moves local expert ``i`` whole;
    die-local placement is kept (rows are copied into the same storage, never
    re-allocated)."""
    fc1_sf, fc2_sf = (w.fc1[1], w.fc2[1]) if scale_legs is None else scale_legs
    tensors = [
        w.fc1[0].permute(0, 2, 1),
        fc1_sf,
        w.fc2[0].permute(0, 2, 1),
        fc2_sf,
        *(t for t in (w.fc1_alpha, w.fc2_alpha, w.fc1_norm_const) if t is not None),
    ]
    views = []
    for t in tensors:
        if t.shape[0] != num_local_experts or not t.is_contiguous():
            raise AssertionError(
                "SM107 MegaMoE EPLB: unexpected expert tensor layout "
                f"shape={tuple(t.shape)} stride={tuple(t.stride())}"
            )
        views.append(t.view(num_local_experts, -1))
    return views


def rmsnorm_args(norm: nn.Module) -> tuple[torch.Tensor, float]:
    """``(weight, eps)`` of a plain weighted vLLM ``RMSNorm`` (no residual, no
    variance override) for the fused reduce; anything else raises (never a silent
    fallback)."""
    weight = getattr(norm, "weight", None)
    if (
        weight is None
        or not getattr(norm, "has_weight", True)
        or getattr(norm, "variance_size_override", None) is not None
        or weight.dtype != torch.bfloat16
        or weight.dim() != 1
    ):
        raise ValueError(f"cannot fuse {type(norm).__name__} into the MegaMoE reduce.")
    return weight.data, float(norm.variance_epsilon)


def prepare_output_rmsnorm(experts: Sm107MegaMoEExperts, norm: nn.Module) -> None:
    """Compile ``experts``' fused-RMSNorm reduce for ``norm`` (before CUDA graph
    capture)."""
    weights = experts.kernel_weights
    if weights is None:
        raise RuntimeError(
            f"{experts.prefix}: prepare_output_rmsnorm before weight preparation."
        )
    experts.get_runtime().prepare_rmsnorm(weights, *rmsnorm_args(norm))


Sm107MegaMoEExperts.weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]  # noqa: E501


def prepare_sm107_megamoe(model: nn.Module) -> int:
    """Convert every ``Sm107MegaMoEExperts`` of ``model`` to the kernel layout (module
    order, identical on every rank), then run the EP group's collective warmup
    (stager + kernel compile, route-id self-test, one empty launch per bucket)
    before any forward or CUDA graph capture. Idempotent: a runtime is warmed once
    (a model whose post-load hook runs again does the same calls on every rank).
    Returns the number of layers."""
    experts = [m for m in model.modules() if isinstance(m, Sm107MegaMoEExperts)]
    for module in experts:
        module.process_weights_after_loading()
    if experts and all(m.scale_staging is None for m in experts):
        scale_staging.install(experts, get_ep_group().cpu_group)
    warmed: set[int] = set()
    for module in experts:
        runtime = module.get_runtime()
        if id(runtime) in warmed or getattr(runtime, "warmed", False):
            continue
        assert module.kernel_weights is not None
        runtime.warmup(module.kernel_weights)
        runtime.warmed = True
        warmed.add(id(runtime))
    expert_dwdp = dwdp.get()
    if (
        experts
        and expert_dwdp is not None
        and not getattr(expert_dwdp, "finalized", False)
    ):
        expert_dwdp.finalize()  # cross-engine, before any forward
        expert_dwdp.finalized = True
    if experts:
        logger.info_once(
            "Rubin MegaMoE: %d layers in the %s kernel layout, %d runtime(s) warmed.",
            len(experts),
            experts[0].quant_kind,
            len(warmed),
        )
    return len(experts)


_DIE_LOCAL_FITS: bool | None = None


def _die_local_fits(weights: Any, num_moe_layers: int) -> bool:
    """Decided once, at the first layer: whether the die-localized copies of every
    MoE layer's experts fit in the device memory left after loading. The checkpoint
    layouts they replace are freed into the allocator's pool, not to the driver the
    copies come from, so placement needs the copies' bytes on top of the loaded
    model (e.g. TP4 x EP12 of the full K3.1 does not fit, EP16 does). Without room
    every layer keeps the default allocation."""
    global _DIE_LOCAL_FITS
    if _DIE_LOCAL_FITS is None:
        layer = sum(
            t.numel() * t.element_size()
            for t in (*weights.fc1, *weights.fc2)
            if isinstance(t, torch.Tensor)
        )
        need = layer * num_moe_layers + (8 << 30)
        free, _ = torch.cuda.mem_get_info()
        _DIE_LOCAL_FITS = free >= need
        if not _DIE_LOCAL_FITS:
            logger.warning(
                "Rubin MegaMoE: die-local experts need %.1f GiB, %.1f GiB free after "
                "loading; keeping the default allocation.",
                need / 2**30,
                free / 2**30,
            )
    return _DIE_LOCAL_FITS


def restrict_local_expert_ids(model: nn.Module, local_expert_ids: Any) -> Any:
    """The loader's EP expert filter (``DefaultModelLoader``'s
    ``restrict_local_expert_ids`` model hook) narrowed to what each SM107 MegaMoE
    layer allocated, when every routed-expert block of ``model`` is one:

    - the default set becomes the logical experts of this rank's physical slots
      (``p % num_logical_experts``: the redundant slots that pad the expert count to
      a multiple of the EP size, e.g. 900 at EP12, hold experts of other ranks'
      default shards);
    - under expert DWDP a layer after the first holds only its home half, so the
      other half's codes and block scales are skipped before they are read (the
      per-expert global scales of every EP-local expert stay: they are the kernel's
      alphas for both halves);
    - the scales of non-local experts are skipped too: this layer's weight loader
      ignores every non-local tensor, so the loaded weights are bit-identical.

    Anything else (no SM107 layer, or other expert blocks too) returns the filter
    unchanged."""
    from vllm.model_executor.model_loader.ep_weight_filter import (
        LayerExpertIds,
        with_expert_scales_skipped,
    )

    if local_expert_ids is None:
        return None
    ours = [m for m in model.modules() if isinstance(m, Sm107MegaMoEExperts)]
    others = [
        m
        for m in model.modules()
        if not isinstance(m, Sm107MegaMoEExperts)
        and callable(getattr(m, "weight_loader", None))
        and getattr(getattr(m, "weight_loader", None), "supports_moe_loading", False)
    ]
    if not ours or others:
        return local_expert_ids

    def held(m: Sm107MegaMoEExperts, lo: int, hi: int) -> set[int]:
        first = m.experts_start_idx
        return {p % m.num_logical_experts for p in range(first + lo, first + hi)}

    default = held(ours[0], 0, ours[0].num_local_experts)
    layers = {
        m.layer_id: held(m, *m.resident_experts) for m in ours if m.sharded_experts
    }
    narrowed: Any = LayerExpertIds(default, layers) if layers else default
    return with_expert_scales_skipped(narrowed)
