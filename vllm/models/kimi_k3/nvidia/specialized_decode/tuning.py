# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's served Rubin tuning, and the environment switches it
replaced.

The dev branch tuned its Rubin (compute capability 10.7) decode steps through
environment switches that appended rows to the kernels' dispatch tables; the served
renders set the same values on every point. Here each served value is the table's
own entry, reached only on Rubin (a `(10, 7)`-keyed table, a check of the device
capability, or a Rubin-only kernel or SM-count table), so 152-SM parts (GB300) keep
their tables. `FOLDS` records where each switch went, its served value and how it
stays off other devices; `VERSION` names the served tuning the tables carry.
`tests/models/kimi_k3/test_k31_no_env_switches.py` checks that none of these names
is read again and that the tables hold the served values.

Nothing here selects a path: the kernels read their own tables. This module only
holds the shared device helpers and the record.

The dev branch's Rubin tuned-batch provider tables were code, not switches: they live
in `runtime/providers.py` (in-projection tactics WIDE_B8 / WIDE_B16_32 / WIDE_B64 /
WIDE_BN, SKINNY / WIDE_SKINNY, PROJECTION_GENERIC, INPROJ_LT; KDA heads HEAD_BATCHES /
HEAD_MULTI / HEAD_MULTI_FP32; the fold KDA_FOLD64 / KDA_FOLD64_FP32 / KDA_FOLD_PAD;
MLA_BEFORE_CARVEOUT / HEAD_BEFORE_CARVEOUT), `runtime/decode.py` (RING_HEAD,
RING_DENSE) and `runtime/prefetch.py` (WIDE, ATTENTION_MOE_MLA_LEAN /
ATTENTION_MOE_SPREAD, BEFORE_HEAD / BEFORE_TMEM_MLA), each reached only on devices with
more SMs than GB300's 152 (or a capability 10.7 check). The dev branch's
ROUTE_RCP_WIDE (`moe/front.py`: lean polled routing's exact sigmoids sharing one
div.rn fallback branch) is kept there as code too, with the dev branch's exact
routing sigmoid.
"""

from dataclasses import dataclass

import torch

# The served decode tuning the Rubin tables carry: the dev branch's head v5.5 render
# environment (the head v5.2 set plus the v5.3-v5.5 additions, identical on the
# low-latency c1 / c2 / c16 and mid points), plus the B1 DSA scorer / DcpValue
# options added after it at the rows they were written for, and the dev
# branch's served decode environments up to an earlier head (the low-latency
# DCP16 table `decode_dcp16.env` and the high-throughput DP x DCP4 EP16
# `decode_ep.env`), and the bitwise landings of a later head,
# each at the rows or topology it serves.
VERSION = "v5.5"

RUBIN = (10, 7)


def capability(device) -> tuple[int, int]:
    """(major, minor) compute capability of `device`."""
    major, minor = torch.cuda.get_device_capability(device)
    return major, minor


def on_rubin(device) -> bool:
    """Whether `device` is a Rubin-class part (compute capability 10.7)."""
    return capability(device) == RUBIN


def device_rows(table: dict, device, default=""):
    """`table[capability(device)]` of a capability-keyed table, else `default`."""
    return table.get(capability(device), default)


@dataclass(frozen=True, slots=True)
class Fold:
    """One dev-branch switch: `served` is its value in the served renders, `table`
    the `module:NAME` (under `specialized_decode/`) that now holds it, `gate` how
    the served rows stay off other devices."""

    env: str
    served: str
    table: str
    gate: str


_RUBIN_KEY = "(10, 7)-keyed table"
_RUBIN_CHECK = "consumer checks compute capability 10.7"
_WIDE = "SM-count table (more SMs than GB300's 152)"
_RUBIN_KERNEL = "Rubin-only kernel"

# The 23 shipped decode switches (head v5.2), the v5.3-v5.5 additions and the later
# B1 options, with the upstream reads of main folded by the same port.
FOLDS: tuple[Fold, ...] = (
    # head v5.2 set
    Fold("K31CH_FRONT_TMEM", "33-63:1", "cutedsl/moe/front.py:FRONT_TMEM_WIDE", _WIDE),
    Fold(
        "K31DSC_CORE_SPREAD",
        "24:1,40:1,48:1",
        "cutedsl/dsa/prepared.py:CORE_SPREAD",
        _WIDE,
    ),
    Fold("K31PL_LOOP4", "9-23:1", "cutedsl/kda/prepared.py:FP32_LOOP", _RUBIN_KEY),
    Fold(
        "K31PL_SHARED_EARLY",
        "97-128:3",
        "cutedsl/moe/front_rows.py:RUBIN_SHARED_EARLY_ROWS",
        _RUBIN_CHECK,
    ),
    Fold(
        "K31CH_QUERY_OVERLAP",
        "dcp_<P>=1-48:front,49-320:fork",
        "cutedsl/dsa/overlap.py:QUERY_OVERLAP['dcp_rubin']",
        "Rubin table key",
    ),
    Fold(
        "K31CH_WAVE_POLL",
        "9-32:1",
        "cutedsl/moe/tail_runtime.py:RUBIN_WAVE_POLL",
        _RUBIN_CHECK,
    ),
    Fold(
        "K31CH_CONSUMER_CARVEOUT",
        "17-40:100",
        "cutedsl/oproj/prepared.py:CONSUMER_CARVEOUT",
        _RUBIN_CHECK,
    ),
    Fold(
        "K31DSC_WIDE_SCORER",
        "65-128:1",
        "cutedsl/dsa/wide.py:WIDE_SCORER",
        "MXFP4 DCP scorer rows of the wide DSA (Rubin)",
    ),
    Fold(
        "K31E2_POLL64",
        "9-63:1",
        "cutedsl/moe/experts_runtime.py:POLLED64",
        _RUBIN_KERNEL + " (RubinGroupedExpertsKernel)",
    ),
    Fold(
        "K31E2_POLL64_REL",
        "9-16:2,17-32:1,33-63:2",
        "cutedsl/moe/prepared.py:POLL64_RELEASE",
        "with POLLED64 only",
    ),
    Fold(
        "K31E2_TAIL_REARM",
        "9-16:2",
        "cutedsl/moe/tail_runtime.py:RUBIN_TAIL_REARM",
        _RUBIN_CHECK,
    ),
    Fold(
        "K31PL_MULTI_TILE",
        "8,15,21",
        "cutedsl/kda/head_multi.py:MULTI_TILE",
        "KdaHeadMulti q8 tile (Rubin fused heads)",
    ),
    Fold(
        "K31PL_MULTI_OWN_CONV",
        "1",
        "cutedsl/kda/head_defer.py:OWN_CONV",
        "KdaHeadMulti record form (Rubin fused heads)",
    ),
    Fold("K31PL_VERIFY_COLS", "8:7", "cutedsl/kda/prepared.py:VERIFY_COLS", _RUBIN_KEY),
    Fold(
        "K31PL_FOLD_FA_PUBLISH",
        "1",
        "cutedsl/kda/inproj64.py:FA_PUBLISH",
        "q8 KDA fold in-projection (Rubin)",
    ),
    Fold(
        "K31PL_FOLD_LIVE_PUSH",
        "1",
        "cutedsl/kda/inproj64.py:LIVE_PUSH",
        "q8 KDA fold in-projection (Rubin)",
    ),
    Fold(
        "VLLM_K31_KDAFLOW_SWZ",
        "1",
        "cutedsl/kda/flow.py (swizzled F_B / F_A)",
        "KdaFlow (SP decode record core)",
    ),
    Fold(
        "VLLM_K31_KDAFLOW_WARM2_MAX",
        "120",
        "cutedsl/kda/flow.py:WARM2_MAX",
        "KdaFlow (SP decode record core)",
    ),
    # head v5.3-v5.5 additions
    Fold(
        "K31E2_EX8_GRAIN",
        "4",
        "cutedsl/moe/experts_runtime.py:EX8_GRAIN",
        _RUBIN_KERNEL + " (RubinExpertsKernel)",
    ),
    Fold(
        "K31E2_EX8_EARLYIDS",
        "1",
        "cutedsl/moe/experts_runtime.py:EX8_EARLY_IDS",
        _RUBIN_KERNEL + " (RubinExpertsKernel)",
    ),
    Fold(
        "K31PL_DFINAL_LATE",
        "7",
        "drafter/cutedsl/allreduce.py:FINAL_LATE",
        "drafter fast path (built on 10.7 only)",
    ),
    Fold(
        "K31CH_OPROJ_WARP_PUSH",
        "8-16:1",
        "cutedsl/oproj/prepared.py:WARP_PUSH",
        _RUBIN_KEY,
    ),
    Fold("K31CH_WS_XPOLL", "8:1", "cutedsl/moe/front.py:WS_XPOLL_WIDE", _RUBIN_CHECK),
    Fold(
        "K31DSC_FRONT_EARLY",
        "8-24:3,32-48:1",
        "cutedsl/dsa/front.py:FRONT_EARLY",
        _RUBIN_KEY,
    ),
    # The Rubin experts kernels (with MegaMoE): dense w2 rows wherever they run
    Fold(
        "K31EX_W2_DENSE",
        "1",
        "cutedsl/moe/experts_runtime.py:DENSE_W2",
        _RUBIN_KERNEL + " (dense_w2_wanted: cc 10.7 with the Rubin experts)",
    ),
    # B1 options after head v5.5, at the rows they were written for
    Fold(
        "K31PL_SCORE_EARLY", "8:3", "cutedsl/dsa/indexer_fp4.py:SCORE_EARLY", _RUBIN_KEY
    ),
    Fold(
        "K31PL_DV_SPREAD",
        "8:1",
        "cutedsl/mla/dcp.py:DV_SPREAD",
        "one-row spread merge (more SMs than GB300's 152)",
    ),
    # The TP16 KDA fold below 8 requests (Attention.fold_pad / fill_fold_pad): with
    # the Rubin tuned-batch provider wiring (KdaHead / KdaHeadMulti, the 8 x q fold).
    Fold(
        "K31PL_FOLD_ROWS",
        "24-56:1",
        "runtime/providers.py:KDA_FOLD_PAD[(10, 7)][16]",
        _RUBIN_KEY,
    ),
    # The dev branch's low-latency DCP16 decode table
    Fold("K31DSC_SSC", "1-16:1", "cutedsl/dsa/prepared.py:SSC_ROWS", _WIDE),
    Fold(
        "K31EXH_FC2",
        "33-64:3",
        "cutedsl/moe/experts_runtime.py:FC2_MODE",
        _RUBIN_KERNEL + " (RubinGroupedExpertsKernel)",
    ),
    Fold("K31CH_FRONT_LIVE", "16-32:1", "cutedsl/moe/front.py:FRONT_LIVE", _WIDE),
    Fold("K31CH_FRONT_N32", "16-32:1", "cutedsl/moe/front.py:FRONT_N32", _WIDE),
    Fold(
        "K31B9_WQB",
        "1",
        "cutedsl/dsa/query_stage.py:WQB_TABLE",
        "Rubin index policies (index_policies(rubin=True))",
    ),
    # The dev branch's high-throughput decode (DP x DCP4 EP16, SP decode) table
    # (its served env); each runs only on the SP decode's kernels or at
    # its rows
    Fold(
        "VLLM_K31_KDAFLOW_ROLL",
        "7",
        "cutedsl/kda/flow.py:ROLL",
        "KdaFlow (SP decode record core)",
    ),
    Fold(
        "VLLM_K31_SV_SCAN_CTAS",
        "1024",
        "runtime/sampled_verify.py:RUBIN_SCAN_CTAS",
        _RUBIN_CHECK + " (TP4 vocabulary shard only)",
    ),
    Fold(
        "VLLM_K31_WSG_T112",
        "1",
        "runtime/sp_mlp.py:PREWAIT_PAD",
        "SP decode MLP front (rows 97-112)",
    ),
    Fold("VLLM_K31_WSG_EPI", "2", "prewait_gemm.py:EPI", "SP decode MLP front"),
    Fold(
        "K31_FRONT_ROWS112",
        "1",
        "runtime/sp_mlp.py:ROUTER_LATENT",
        "SP decode MLP front (shard rows 105-112)",
    ),
    Fold(
        "VLLM_K31_NVJET1_PINS",
        "1",
        "cutedsl/gemm/ltpin.py:NVJET1",
        "cuBLASLt version of the pins (rows 392-416)",
    ),
    Fold(
        "K31_TOPK_LR",
        "1",
        "../dsa_kernels/dcp_exchange/decode.py (TOPK_LR, set_topk_lr)",
        _WIDE + " (static walk rows only)",
    ),
    Fold(
        "K31_ROWPIPE",
        "1",
        "../dsa_kernels/dcp_exchange/decode.py (ROWPIPE)",
        _WIDE + " (rows above the wide top-k grid)",
    ),
    Fold(
        "K31_ROWPIPE_TK",
        "2",
        "../dsa_kernels/dcp_exchange/decode.py (ROWPIPE_TK)",
        _WIDE + " (ticket-walk rows)",
    ),
    # the dev branch's later landings (served on a later head)
    Fold(
        "VLLM_K31_WIDE_EARLY_DEP",
        "1",
        "cutedsl/gemm/wide.py:EARLY_DEP",
        "WideGemm partials form only (the SP decode's MoE latent up; SP is Rubin-only)",
    ),
    Fold(
        "K31EX_WIDE_FC1_UNIFORM",
        "1",
        "cutedsl/moe/experts_wide.py:FC1_WARP",
        _RUBIN_KERNEL + " (RubinWideExpertsKernel, TP16 wide / VW rows)",
    ),
    # upstream main's reads (not declared in vllm/envs.py), at their defaults
    Fold(
        "VLLM_KIMI_K3_DSA_LL64",
        "1",
        "cutedsl/dsa/topk_exchange.py:LL64",
        "every device (upstream default)",
    ),
    Fold(
        "VLLM_K3_SHARDED_MARKOV",
        "1",
        "drafter/markov.py",
        "every device (upstream default: always tried)",
    ),
)

# Switches whose served value became a config field or another feature's setting.
CONFIG: dict[str, str] = {
    # The bounded-spin guard is a debug option, off by default (the served value).
    "K31_SPIN_GUARD": 'additional_config {"kimi_k3_spin_guard": false} (default)',
    # trtllm-gen sparse MLA cubin warmup.
    "K31_DCPPATH_CUBIN_WARMUP": "kernel_config.flashinfer_sparse_mla_cubin_warmup",
    # The DFlash drafter's in-place aux rows (drafter capability and model state).
    "K31CH_AUX_INPLACE": "ModelState graph output sinks (always on when offered)",
    # Synthetic rejection under SP verifies on the vocabulary-sharded path (SP decode;
    # the served value, now the only path).
    "VLLM_K31_SP_SYNTH_VERIFY": "SP decode runtime.verify (always the sharded path)",
    # The TP4 drafter's k7 cuBLASLt pins (served "v2"; "v1" dropped them): always
    # merged into drafter/lt_pin.PINS[4] (SP decode).
    "K31_DRAFT_K7_PINS": "drafter lt_pin.PINS[4] (k7 pins always merged)",
    # The MegaMoE GenPhase decode buckets' bitwise issue options (FlashInfer patches
    # SSPRE / RF1S / WSEEK), served on the high-throughput decode: decode_impl of
    # fused_moe/flashinfer_moe_ep_sm107 experts.RUBIN_GENPHASE_DECODE_KNOBS.
    "VLLM_K31_MOE_SORT_SCORE_PRELOAD": "RUBIN_GENPHASE_DECODE_KNOBS sort_score_preload",
    "VLLM_K31_MOE_REFINE_ONESTORE": "RUBIN_GENPHASE_DECODE_KNOBS refine_onestore",
    "VLLM_K31_MOE_WARP_SEEK": "RUBIN_GENPHASE_DECODE_KNOBS warp_seek",
}

# Served switches whose consumers are not in this tree yet (served value, where it
# goes and who lands it). Empty since the Rubin tuned-batch provider wiring
# (runtime/providers.py) took K31PL_FOLD_ROWS.
DEFERRED: dict[str, tuple[str, str]] = {}

# Switches no served render set: the tables keep the dev branch's code default (the
# switches only overrode it for A/B runs).
DEFAULTS: tuple[str, ...] = (
    "K31CH_ROUTE_LANDED",
    "K31CH_ROUTE_CARVEOUT",
    "K31_DSA_EARLY_FORK",
    "K31_DSA_LOCAL_LATE",
    "K31_SP_LOCAL_QUERY",
    "K31_DRAFT_K7_WINDOW",
    # Dev landing switches defaulting on in code (served unset), kept at that default
    "VLLM_K31_OPROJ_OVPUSH",
    "VLLM_K31_KDAFLOW_GROLL",
    "VLLM_K31_KDAFLOW_UNI",
    "VLLM_K31_SP_PARTS_V8",
    "K31_TARGET_LM_PINS",
    "K31MS_T2_SQG",
)

# Measurement-only switches (dropped) and build locations (now under
# VLLM_CACHE_ROOT through vllm.utils.jit_extension).
DROPPED: tuple[str, ...] = (
    "K31_HANDOFF_STAMPS",
    "K31_MARKOV_STAMPS",
    "K31_DCPX_BUILD_DIR",
    "K31_DSAC_BUILD_DIR",
    "K31_TOPK_STATS",
)


def switch_names() -> frozenset[str]:
    """Every dev-branch decode switch this record covers."""
    return frozenset(
        {f.env for f in FOLDS}
        | set(CONFIG)
        | set(DEFERRED)
        | set(DEFAULTS)
        | set(DROPPED)
    )
