# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Kimi K3 NVIDIA code selects its paths in code, not through environment
switches: no source under vllm/models/kimi_k3/nvidia reads an environment variable
(``envs.X``, ``os.environ`` / ``os.getenv`` / C ``getenv``) other than the
infrastructure ones (extension build directories, CUDA_HOME) and stock (upstream)
vLLM settings it honours with their stock meaning; and the role policies that replaced
the recipes' per-role switches (CPU only)."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3] / "vllm" / "models" / "kimi_k3" / "nvidia"
READ = re.compile(
    r"os\.environ\.get\(\s*['\"]([A-Za-z0-9_]+)|os\.environ\[\s*['\"]([A-Za-z0-9_]+)['\"]\s*\]"
    r"(?!\s*=[^=])|getenv\(\s*['\"]([A-Za-z0-9_]+)|\benvs\.([A-Z][A-Z0-9_]+)"
    r"|getattr\(\s*envs\s*,\s*['\"]([A-Za-z0-9_]+)"
)
ALLOWED = {
    # infrastructure: where extension builds go, where CUDA is
    "K31_DCPX_BUILD_DIR",
    "K31_DSAC_BUILD_DIR",
    "CUDA_HOME",
    # the CuTe DSL's own target-architecture variable (the DSL reads it at start):
    # cute_cache reads it only so the compile-cache key names the arch the DSL
    # compiles for; it selects no K3 path
    "CUTE_DSL_ARCH",
    # stock vLLM settings, honoured with their stock meaning (not K3 feature switches)
    "VLLM_CACHE_ROOT",
    "VLLM_BATCH_INVARIANT",
    "VLLM_MOE_SKIP_PADDING",
    "VLLM_USE_FUSED_MOE_GROUPED_TOPK",
    "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD",
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM",
    # stock vllm/envs.py opt-in (default off) of the stock sparse_attn_indexer's
    # histogram DCP prefill top-k merge, whose kernels live under dsa_kernels/
    # dcp_prefill_topk_merge; the K3 indexer mirrors it (stock behaviour), no recipe
    # sets it
    "VLLM_DSA_DCP_PREFILL_HIST_MERGE",
    # upstream vLLM Kimi K3 options (stock code: #50656, #50487), off by default and
    # set by no serving recipe
    "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT",
    "VLLM_KIMI_K3_AUX_ATTN_RES_STREAM",
    # K31_SPIN_GUARD=0 traces the DSL poll loops without
    # the bounded-spin hang detector (same polls, order and values; part of the
    # cute_cache key). Used for every K3.1 decode
    # measurement. It selects no compute path, only whether a hang
    # traps. Open: replace it with a code policy (e.g. by role) and drop this entry.
    "K31_SPIN_GUARD",
    # Prefill does not use it.
    # K31CH_FRONT_TMEM appends row ranges to the TP16 MoeFrontTmem64 decode front
    # table (specialized_decode/cutedsl/moe/front.py); unset keeps the stock table.
    "K31CH_FRONT_TMEM",
    # Bench A/B, default off; prefill does not use them.
    # K31CH_FRONT_LIVE / K31CH_FRONT_N32 take row ranges at which the TP16
    # MoeFrontTmem64 front pushes only live token quads / runs N32 MMAs (<= 32 rows)
    # (specialized_decode/cutedsl/moe/front.py); unset keeps the stock kernel.
    "K31CH_FRONT_LIVE",
    "K31CH_FRONT_N32",
    # Prefill does not use them.
    # K31CH_OPROJ_WARP_PUSH takes row ranges at which the TP16 o-projection consumer
    # forms its post-exchange totals per warp (specialized_decode/cutedsl/oproj/
    # prepared.py); K31CH_WS_XPOLL takes row ranges (8) at which the B1 MoE front GEMM
    # polls the fused o-projection's Lamport rows instead of its PDL completion
    # (specialized_decode/cutedsl/moe/front.py). Unset keeps the stock paths.
    "K31CH_OPROJ_WARP_PUSH",
    "K31CH_WS_XPOLL",
    # Prefill does not use it.
    # K31EX_W2_DENSE=1 gives the TP16 routed experts kernels dense w2 rows
    # (specialized_decode/cutedsl/moe/experts_runtime.py, dense_w2); unset keeps
    # the padded parameter and the stock path.
    "K31EX_W2_DENSE",
    # Prefill does not use it.
    # K31PL_FOLD_ROWS appends row ranges to the TP16 KDA_FOLD_PAD decode table
    # (specialized_decode/runtime/providers.py): fewer than 8 requests run the
    # 8-request KDA fold with padding requests; unset keeps the in-projection ->
    # KdaSplit pair.
    "K31PL_FOLD_ROWS",
    # Prefill does not use it.
    # K31PL_MULTI_TILE=stages,tmem,early overrides the 2 x 8 KdaHeadMulti tile
    # (specialized_decode/cutedsl/kda/head_multi.py, MULTI_TILE); unset keeps it.
    "K31PL_MULTI_TILE",
    # Prefill does not use it.
    # K31PL_MULTI_OWN_CONV=1 makes KdaHeadMultiDefer convolve only its own token's
    # Q / K windows (specialized_decode/cutedsl/kda/head_defer.py); unset keeps it.
    "K31PL_MULTI_OWN_CONV",
    # Prefill does not use it.
    # K31PL_VERIFY_COLS appends rows (spare warps by request count) to the (10, 7)
    # VERIFY_COLS row (specialized_decode/cutedsl/kda/prepared.py); unset keeps it.
    "K31PL_VERIFY_COLS",
    # Prefill does not use it.
    # K31PL_FOLD_FA_PUBLISH=1: the q8 fold in-projection publishes BF16 rows of the
    # F_A / beta tile only (specialized_decode/cutedsl/kda/inproj64.py); unset keeps
    # every tile's.
    "K31PL_FOLD_FA_PUBLISH",
    # Prefill does not use it.
    # K31PL_FOLD_LIVE_PUSH=1: the q8 fold in-projection's reduce-scatter pushes only
    # live requests' partials (specialized_decode/cutedsl/kda/inproj64.py,
    # gemm/splitk_tmem64.py live_mask); unset pushes every request's.
    "K31PL_FOLD_LIVE_PUSH",
    # Prefill does not use it.
    # K31PL_DFINAL_LATE lists drafter rows whose final-norm all-reduce site releases its
    # PDL dependents (the LM head) after its wait (specialized_decode/cutedsl/draft/
    # allreduce.py, FINAL_LATE); unset keeps the release before it.
    "K31PL_DFINAL_LATE",
    # Prefill does not use it.
    # K31PL_SCORE_EARLY: rows table of bits for the DCP MXFP4 indexer scorer (specialized_
    # decode/cutedsl/dsa/indexer_fp4.py): 1 its first item's step metadata before the PDL
    # wait and the query / key copies before the query-scale loads, 2 an L2 prefetch of
    # the key tiles issued after the wait; same data and MMAs; unset keeps stock.
    "K31PL_SCORE_EARLY",
    # Prefill does not use it.
    # K31PL_DV_SPREAD: rows table for the DcpValue one-row spread merge (specialized_
    # decode/cutedsl/mla/dcp.py): the ordered source sum on 256 threads; the same loads,
    # per-value sums and MMAs; unset keeps stock.
    "K31PL_DV_SPREAD",
    # The EP16 fused
    # MegaMoE + shared-expert decode bucket is on by default;
    # VLLM_K31_EP_FUSED_DECODE=0 restores the unfused path (megamoe_rubin/experts.py).
    "VLLM_K31_EP_FUSED_DECODE",
    # Default off:
    # VLLM_K31_WSG_T112=1 serves MoE front rows 97-112 on prewait_gemm's padded T = 112 tile
    # (runtime/sp_mlp.py) instead of SplitKFront.
    "VLLM_K31_WSG_T112",
    # Default 0: VLLM_K31_WSG_EPI=2 runs
    # prewait_gemm's co-resident owner sum as a lean shared-space sum on all 8 warps (1 = 4 warps).
    "VLLM_K31_WSG_EPI",
    # Default off:
    # VLLM_K31_NVJET1_PINS=1 (or a list of dsa_in,dsa_o,wq_b,q_b_all) pins the DSA projections'
    # cuBLASLt algorithm at rows 392-416 (cutedsl/gemm/ltpin.py NVJET1_PINS; bitwise).
    "VLLM_K31_NVJET1_PINS",
    # Default 0: K31_TOPK_LR=1 launches the
    # top-k long-row candidate pass (dsa_kernels/dcp_exchange/csrc/dcp_exchange.cu getenv; bitwise).
    "K31_TOPK_LR",
    # Default 0:
    # K31_FRONT_ROWS112=1 adds SP MLP front shard rows 105-112 (high-throughput B53-B56) to ROUTER_LATENT (runtime/sp_mlp.py).
    "K31_FRONT_ROWS112",
    # Default "auto": the prefill
    # indexer PUBLISH threshold samples 1024..4096 keys scaled with the plan's longest span;
    # K31_PIDX_SAMPLES=<n> fixes the count (1024 = the previous path) (specialized_prefill/indexer.py).
    "K31_PIDX_SAMPLES",
    # Default 1: CandSelect2 ranks
    # the cutoff ties of rows longer than TIE_LONG_KEYS (319,488 keys) without the position bitmap instead
    # of sending them to the full-path recovery; K31_PIDX_TIESEG=0 restores the previous path, 2 also
    # routes the shorter tile-histogram rows through it (specialized_prefill/indexer.py).
    "K31_PIDX_TIESEG",
    # Narrow-EP (EP4/8/16) NVFP4
    # decode GenPhase buckets run the decode scheduler knobs (die-local) by default;
    # VLLM_K31_EP_DIE_DECODE=0 restores the tuner record (megamoe_rubin/experts.py).
    "VLLM_K31_EP_DIE_DECODE",
    # Synthetic
    # rejection under SP verifies on the vocabulary-sharded path (as real rejection);
    # VLLM_K31_SP_SYNTH_VERIFY=0 restores the declared stock sampler.
    "VLLM_K31_SP_SYNTH_VERIFY",
    # SampledVerify split-row
    # scan: VLLM_K31_SV_SCAN_CTAS=<n> gives the rows that scan the vocabulary shard ~n
    # CTAs (power-of-two segments, cap 8, never fewer than the table); default 0 keeps
    # the SEGMENTS table (FP32 sum reorder only, keys / argmax / Gumbel exact;
    # specialized_decode/runtime/sampled_verify.py).
    "VLLM_K31_SV_SCAN_CTAS",
    # KdaFlow split prep stores
    # F_B / F_A row-%8 XOR-swizzled and loads F_A by cp.async (bitwise);
    # VLLM_K31_KDAFLOW_SWZ=0 restores the old layout (specialized_decode/cutedsl/kda/flow.py).
    "VLLM_K31_KDAFLOW_SWZ",
    # KdaFlow fused q8 path runs
    # a split dry instruction-fetch before item 0 at 0 < requests per rank <=
    # VLLM_K31_KDAFLOW_WARM2_MAX (bitwise; default 0 = off, served value 48;
    # specialized_decode/cutedsl/kda/flow.py).
    "VLLM_K31_KDAFLOW_WARM2_MAX",
    # KdaFlow code-shape bits
    # (bitwise for every value); VLLM_K31_KDAFLOW_ROLL=7 selects the 7-step roll, default 5
    # (specialized_decode/cutedsl/kda/flow.py).
    "VLLM_K31_KDAFLOW_ROLL",
    # KdaFlow's prologue gate
    # projection as a runtime item loop (bitwise); default on, VLLM_K31_KDAFLOW_GROLL=0 reverts
    # (specialized_decode/cutedsl/kda/flow.py).
    "VLLM_K31_KDAFLOW_GROLL",
    # SP KDA o-proj
    # overlapped push (bitwise): VLLM_K31_OPROJ_OVPUSH=<rows policy of "2" | "w">, default
    # "257-512:w"; "" = the one-tile push (specialized_decode/cutedsl/oproj/sp.py).
    "VLLM_K31_OPROJ_OVPUSH",
    # SP AttnRes gather reads
    # each FP32 split-K partial as one 32-byte load per lane (bitwise):
    # default 1; VLLM_K31_SP_PARTS_V8=0 = two 16-byte loads
    # (specialized_decode/cutedsl/attn_res/sp_fused.py).
    "VLLM_K31_SP_PARTS_V8",
    # The latent-up
    # WideGemm (partials form) triggers its dependents at entry (launch order only,
    # bitwise): default 1; VLLM_K31_WIDE_EARLY_DEP=0 = trigger at acc_full
    # (specialized_decode/cutedsl/gemm/wide.py).
    "VLLM_K31_WIDE_EARLY_DEP",
    # The wide/VW experts' FC1
    # producer runs on the whole warp 0 (warp-uniform, bitwise): default 1;
    # K31EX_WIDE_FC1_UNIFORM=0 = the lane-0 stream (specialized_decode/cutedsl/moe/experts_wide.py).
    "K31EX_WIDE_FC1_UNIFORM",
    # One PUBLISH group
    # over all rows when the indexer scratch budget splits a long-context step
    # (bitwise); K31_PIDX_ONE_PUBLISH=0 restores the split (specialized_prefill/indexer_step.py).
    "K31_PIDX_ONE_PUBLISH",
    # Prefill sparse MLA runs 3
    # cp.async gather warps (bitwise); K31_SMLA_FORM=0 restores the earlier 8-warp form
    # (specialized_prefill/sparse_mla_h8.py).
    "K31_SMLA_FORM",
    # RowPipe: topk_v2 -> sparse_mla_ts per-row
    # hand-off above the 1024-thread top-k grid (bitwise); K31_ROWPIPE=1 turns it on, default 0
    # (dsa_kernels/dcp_exchange/decode.py).
    "K31_ROWPIPE",
    # RowPipe on the TKDYN ticket walk (T > resident top-k CTAs, C768 B54-B56):
    # K31_ROWPIPE_TK=2 publishes (with K31_ROWPIPE=1), 1 = one-body ticket kernel only, 0 = the baseline.
    "K31_ROWPIPE_TK",
    # Rollbacks of
    # the DCP4-group k7 drafter tables: K31_DRAFT_K7_WINDOW=v1 / v3 (old window launch bins,
    # cutedsl/draft/gqa_attention.py), K31_DRAFT_K7_PINS=v1 (no k7 cuBLASLt pins, lt_pin.py).
    "K31_DRAFT_K7_WINDOW",
    # Rollback of the target LM-head shard GEMM pins
    # at the high-throughput Bmax rows 392-416 (runtime/verify.py TARGET_LM_PINS): K31_TARGET_LM_PINS=0.
    "K31_TARGET_LM_PINS",
    "K31_DRAFT_K7_PINS",
    # Measurement/ablation knobs of the prefill CP
    # exchange (ops/pf_cp.py, ops/pf_cp_xk.py); recipes set none of them; they act only
    # when CP engages (--prefill-cp-mode gated|ungated), never under "pool".
    "PFCP_ABLATE",
    "PFCP_DSA_ROWS",
    "PFCP_XK",
    "PFXK_SCAN",
    "PFXK_SHIP",
    "PFXK_SHIP_AHEAD",
    "PFXK_TRANS",
    # Decode does not use
    # them. K31_COMPACT_SCALES_AUTO_PREFILL=1 restores the earlier auto (compact NVFP4
    # scales on every P worker; megamoe_rubin/scale_staging.py). K31_KDA_CONV_DEFER=0
    # captures the stock in_proj instead of deferring the fused KDA conv in_proj to
    # the eager break; K31_KDA_CONV_ONE_SHOT_CAPTURE=1 is measurement only (vllm
    # bench forward) (specialized_prefill/kda_conv_in_proj.py).
    "K31_COMPACT_SCALES_AUTO_PREFILL",
    "K31_KDA_CONV_DEFER",
    "K31_KDA_CONV_ONE_SHOT_CAPTURE",
    # Prefill does not use them.
    # The code defaults are the measured winners
    # (SP local query from 17 rows, early fork, local-late 65-160 rows); the switches
    # only override them for A/B. K31_SP_LOCAL_QUERY replaces the SP local-query row
    # table (specialized_decode/cutedsl/dsa/sp.py); K31_DSA_EARLY_FORK=0 restores the
    # late query fork on layers without the DCP top-k merge; K31_DSA_LOCAL_LATE replaces the
    # rows table launching the local query after wq_b + DsaIndex ("0" = none)
    # (specialized_decode/cutedsl/dsa/prepared.py).
    "K31_SP_LOCAL_QUERY",
    "K31_DSA_EARLY_FORK",
    "K31_DSA_LOCAL_LATE",
    # Prefill does not use it.
    # K31PL_LOOP4 appends request rows to the TP16 q8 FP32_LOOP verify table
    # (specialized_decode/cutedsl/kda/prepared.py): those requests run FP32_WIDE
    # (the record protocol's LoopDefer4); unset keeps the table's rows (default 9-23:1);
    # "9-23:0" restores the stock HalfDefer there ("" does not: it appends).
    "K31PL_LOOP4",
    # Prefill does not use it.
    # K31PL_SHARED_EARLY appends rows to SHARED_EARLY_ROWS
    # (specialized_decode/cutedsl/moe/front_rows.py): e.g. "97-128:3" pushes those
    # rows' shared RS right behind the early down rows; unset keeps the table (TP16 q8
    # 97-128:3 by default); "97-128:1" restores stock there (it appends to every entry).
    "K31PL_SHARED_EARLY",
    # Prefill does not use it.
    # K31DSC_CORE_SPREAD appends rows to CORE_SPREAD
    # (specialized_decode/cutedsl/dsa/prepared.py): those DSA sparse core rows push
    # into the spread DcpValue merge (LSE box [CAP, H, DCP]); unset keeps the table.
    "K31DSC_CORE_SPREAD",
    # Prefill does not use it.
    # K31DSC_WIDE_SCORER appends rows to WIDE_SCORER
    # (specialized_decode/cutedsl/dsa/wide.py): those wide DSA rows score the one-round DCP
    # top-k merge's logits with IndexerScoreFp4 (bit for bit DeepGEMM's); unset keeps the
    # table.
    "K31DSC_WIDE_SCORER",
    # Prefill does not use them.
    # K31CH_QUERY_OVERLAP="<key>=<table>" replaces one QUERY_OVERLAP entry
    # (specialized_decode/cutedsl/dsa/overlap.py); K31CH_WAVE_POLL appends rows to
    # the TP16 WaveMoeTail re-poll entry (specialized_decode/cutedsl/moe/
    # tail_runtime.py); K31CH_CONSUMER_CARVEOUT appends rows to the TP16 o_proj
    # consumer carve-out entry (specialized_decode/cutedsl/oproj/prepared.py).
    # Unset keeps every table.
    "K31CH_QUERY_OVERLAP",
    "K31CH_WAVE_POLL",
    "K31CH_CONSUMER_CARVEOUT",
    # EP loader (bit-identical, Rubin MegaMoE only): non-local expert
    # scales are skipped at load by default; K31_EP_SKIP_EXPERT_SCALES=0 restores
    # the full read (model.py). Open: drop the switch once the old path is retired.
    "K31_EP_SKIP_EXPERT_SCALES",
    # TP16 decode
    # MoE front routing release: K31CH_ROUTE_LANDED / K31CH_ROUTE_CARVEOUT take row
    # ranges (e.g. 16-32:1) at which routing releases the grouped experts once every
    # rank's logits have landed / the CTA's latent chunk is copied (bitwise on 1 and
    # 16 GPUs); unset keeps the stock per-CTA release (specialized_decode/cutedsl/moe/front.py).
    "K31CH_ROUTE_LANDED",
    "K31CH_ROUTE_CARVEOUT",
    # Prefill does not use them. TP16
    # verify rows on RubinGroupedExpertsKernel: K31E2_POLL64 (row ranges, e.g. 9-63:1)
    # has routing also write the ids into the grouped ids mailbox and the experts
    # poll it before their dependency wait; K31E2_POLL64_REL (rows:1 after the front
    # GEMM, rows:2 at routing entry) releases those experts early. Bitwise (same ids,
    # plan and arithmetic); unset keeps the stock wait and release
    # (specialized_decode/cutedsl/moe/experts_runtime.py, moe/prepared.py).
    "K31E2_POLL64",
    "K31E2_POLL64_REL",
    # K31E2_TAIL_REARM (rows:1 at entry,
    # rows:2 after the cluster reduce) moves the one-shot WaveMoeTail's previous-layer
    # re-arm (9-16 rows) off the end of the kernel; same outputs; unset keeps the
    # stock re-arm after the output (specialized_decode/cutedsl/moe/tail_runtime.py).
    "K31E2_TAIL_REARM",
    # K31E2_EX8_GRAIN: FC2 tiles per FC2(B) pool claim of
    # the 8-row experts kernel (stock 1); same tiles and outputs; unset keeps stock
    # (specialized_decode/cutedsl/moe/experts_runtime.py).
    "K31E2_EX8_GRAIN",
    # Prefill does not use it.
    # K31DSC_FRONT_EARLY: rows table of bits for IndexFront (specialized_decode/
    # cutedsl/dsa/front.py): 1 stages its RMSNorm weight quarter in shared memory
    # before the PDL wait and reads the owned rows' head weights right after it; 2
    # moves the indexer key insert to an idle warp during the partial-sum exchange
    # (same values and arithmetic). Keyed by (DCP, q): the env replaces the DCP16 q8
    # table (default 8-24:3,32-48:1); "" = stock order; other shapes never
    # take it.
    "K31DSC_FRONT_EARLY",
    # Bench switch, default off.
    # K31DSC_SSC: rows table of the speculative sparse core (specialized_decode/
    # cutedsl/dsa/prepared.py SSC_ROWS): the DSA sparse core over the local top-N under
    # the DCP top-k merge round, bitwise the stock core; unset / "" = stock.
    "K31DSC_SSC",
    # Default off. K31EXH_FC2: rows table of
    # the grouped experts' FC2 mode (specialized_decode/cutedsl/moe/experts_runtime.py
    # FC2_MODE): lean unpublished stores + a second FC2 issuer, bitwise; unset = stock.
    "K31EXH_FC2",
    # Default off. K31B9_WQB=1: DSA wq_b at 65-96
    # fork rows takes one N80 / N96 token tile (one wave of 64 CTAs) instead of the stock
    # (64, 64, 1, 7) two-wave split (specialized_decode/cutedsl/dsa/query_stage.py),
    # bitwise the stock tactic; unset = stock.
    "K31B9_WQB",
    # P/D prefill worker opt-in bucket table (megamoe_rubin/experts.py,
    # K31_P2_PF_BUCKETS, a JSON list; unset keeps the buckets): same quant kind and
    # math on every bucket, only capacities/knobs; read only on a prefill worker.
    "K31_P2_PF_BUCKETS",
    # K31E2_EX8_EARLYIDS=1: the 8-row experts kernel's warp 0
    # loads the route mailbox ids at entry, before the setup, as its poll's first read;
    # same ids and outputs; unset keeps stock
    # (specialized_decode/cutedsl/moe/experts_runtime.py).
    "K31E2_EX8_EARLYIDS",
    # K31MS_T2_SQG: rows at which the TP16 two-shot
    # WaveMoeTail's RMS squares travel with the gathered rows (tail_runtime
    # TWOSHOT_SQ_GATHER; empty restores the separate exchange); same sums: bitwise
    # (specialized_decode/cutedsl/moe/tail_runtime.py).
    "K31MS_T2_SQG",
    # bench-only phase stamps, unset in every render: K31_HANDOFF_STAMPS
    # (routing + experts handoff stamps, common/hstamps.py) and K31_MARKOV_STAMPS (fused
    # Markov drafter CTA-0 stamps, runtime/draft.py). They select no compute path.
    "K31_HANDOFF_STAMPS",
    "K31_MARKOV_STAMPS",
    # Top-k diagnostic, unset in every render: K31_TOPK_STATS=1
    # adds per-layer top-k path counters (dcp_exchange/decode.py); no compute path.
    "K31_TOPK_STATS",
    # Default off. VLLM_K31_MOE_SORT_SCORE_PRELOAD=1: the
    # genphase token_comm sort loads its top-k score words in the count pass, under the prefix
    # wait (megamoe_rubin/src_gp .../token_comm_gen_specialized.py); same words and stores,
    # bitwise; unset = stock.
    "VLLM_K31_MOE_SORT_SCORE_PRELOAD",
    # Default off.
    # VLLM_K31_MOE_REFINE_ONESTORE=1: each genphase token_comm SF-refine item leaves as one bulk
    # store instead of 7 serial runs (token_comm_gen_specialized.py); same bytes, bitwise.
    "VLLM_K31_MOE_REFINE_ONESTORE",
    # Default off. VLLM_K31_MOE_WARP_SEEK=1: the
    # genphase decode scheduler seeks its phase cursors 32 slots per step on the scheduler warp
    # (schedulers/fc12_mapping.py _seek_phase_cursor_warp); same cursor state and tiles, bitwise.
    "VLLM_K31_MOE_WARP_SEEK",
    # Test hook only, unset in every render;
    # VLLM_K31_DIE_PROBE_FAIL_GPUS=<gpu,...> forces a die-probe miss on those GPUs
    # (megamoe_rubin/die_local.py) to prove the EP-agreed die-split decision.
    "VLLM_K31_DIE_PROBE_FAIL_GPUS",
}
# Vendored FlashInfer MegaMoE kernel sources (megamoe_rubin/VENDOR.md): ``src``
# (a368c5f66) and ``src_gp`` (FlashInfer main 855eece4e9). Their env reads are
# upstream's, byte for byte (diagnostics MEGA_USE_NCU, MEGA_F4CVT_USE_MANUAL,
# MEGA_DIAG_SKIP_TOKEN_BACK, MEGA_DEDUP_WAIT_SLEEP[_MAX]_NS and the DSL's
# CUTE_DSL_ARCH) and are never set by vLLM.
VENDORED = (ROOT / "megamoe_rubin" / "src", ROOT / "megamoe_rubin" / "src_gp")


def test_no_env_switches():
    reads = {}
    scanned = 0
    for path in sorted(ROOT.rglob("*")):
        if path.suffix not in (".py", ".cu", ".cuh", ".h", ".cpp"):
            continue
        if any(path.is_relative_to(v) for v in VENDORED):
            continue
        # macOS AppleDouble metadata ("._x.py" next to x.py on copied trees) is not
        # source; any other file is scanned even when not valid UTF-8 (the patterns
        # are ASCII), so one stray byte cannot turn the lint off.
        if path.name.startswith("._") or not path.is_file():
            continue
        scanned += 1
        text = path.read_bytes().decode("utf-8", errors="replace")
        for match in READ.finditer(text):
            name = next(g for g in match.groups() if g)
            reads.setdefault(name, set()).add(str(path.relative_to(ROOT)))
    assert scanned > 100, f"only {scanned} sources under {ROOT}"
    switches = {k: sorted(v) for k, v in reads.items() if k not in ALLOWED}
    assert not switches, switches


def _config(kv_role=None, moe_backend="deep_gemm_mega_moe", tp=8, dp=1, dcp=1):
    kv_transfer = None
    if kv_role is not None:
        kv_transfer = SimpleNamespace(
            is_kv_producer=kv_role in ("kv_producer", "kv_both"),
            is_kv_consumer=kv_role in ("kv_consumer", "kv_both"),
        )
    return SimpleNamespace(
        kv_transfer_config=kv_transfer,
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            pipeline_parallel_size=1,
            data_parallel_size=dp,
            tensor_parallel_size=tp,
            decode_context_parallel_size=dcp,
        ),
    )


@pytest.mark.parametrize(
    "kv_role,expected",
    [
        ("kv_both", True),  # the P/D prefill workers of the recipes
        ("kv_producer", True),
        ("kv_consumer", False),  # decode keeps plain TP / SP (C512's SP topology)
        (None, False),  # unified serving: as before (off)
    ],
)
def test_moe_token_shard_role(kv_role, expected):
    from vllm.models.kimi_k3.nvidia.model import use_moe_token_shard

    assert use_moe_token_shard(_config(kv_role)) is expected
    assert use_moe_token_shard(_config(kv_role, tp=1)) is False
    assert use_moe_token_shard(_config(kv_role, dp=4)) is False
    assert use_moe_token_shard(_config(kv_role, moe_backend="auto")) is False
    # DCP8 P workers (the low-latency prefill) keep full sequence parallelism
    assert use_moe_token_shard(_config(kv_role, dcp=8)) is False
    assert use_moe_token_shard(_config(kv_role, dcp=4)) is expected


@pytest.mark.parametrize(
    "kv_role,expected",
    [
        ("kv_both", True),
        ("kv_producer", True),
        ("kv_consumer", False),  # a decode-only instance prefills only to recompute
        (None, True),
    ],
)
def test_kda_segscan_role(kv_role, expected):
    from vllm.models.kimi_k3.nvidia.ops import kda_segscan

    assert kda_segscan.wanted(_config(kv_role)) is expected
