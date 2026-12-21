# Kimi-K3.1-Pro on VR NVL72: InferenceX AgentX recipes (vLLM + Dynamo)

This directory holds [srt-slurm](https://github.com/NVIDIA/srt-slurm) recipes for the seven Kimi-K3.1-Pro AgentX
points on VR NVL72 (4 GPUs per node, FP4 checkpoints, DSpark k7 speculative decoding) for this branch,
`k31-agentx-rebase-v4`: the cleaned rebase of the InferenceX submission work onto a newer vLLM main, split into
separate features. They are the InferenceX submission recipes (branch `k31-agentx-submission`, same directory)
adapted to this branch; see "v4 recipes" for what changed and which points were measured on this line.

`egm_provider.py` is the readable form of the helper that the disaggregated recipes embed (base64) in their
`egm-*` services (see "Mooncake EGM store").

## Placeholders

| Placeholder | Meaning |
|---|---|
| `<MODEL_ROOT>` | Node-local directory holding the checkpoints: `kimi-k3.1-pro` (= [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), MXFP4), `kimi-k3.1-pro-nvfp4` (= [nvidia/Kimi-K3.1-Pro-NVFP4](https://huggingface.co/nvidia/Kimi-K3.1-Pro-NVFP4)) and `kimi-k3.1-pro-dspark` (= [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark), the k7 drafter). It is mounted read-only at the same path, checked by `host_setup`, and used for the drafter path in `--speculative-config`. It also appears inside the base64 `egm-*` helper (only to drop the page cache of the weight files before the EGM pool is allocated): regenerate the blob from `egm_provider.py` after substituting it (`base64 -w0 egm_provider.py`). |
| `<IMAGE built from branch ...>` | A container image built from that vLLM branch plus the extra components below. The image is named in the InferenceX master config (`image:`), not in the recipe. |

Nothing else in the recipes is site-specific except the hardware-level settings called out under "Site settings".

## The seven points

All points: `moonshotai/Kimi-K3.1-Pro` served name, FP8 KV cache, MXFP4 indexer cache, FP32 Mamba SSM state, DSpark
drafter with 7 speculative tokens (`draft_sample_method probabilistic`, `rejection_sample_method block`), prefix
caching, `max-model-len` 1,048,576, Dynamo frontend, `stream-interval` 10 (C1) or 20 (others).

| Point | File | Nodes / GPUs | Prefill | Decode | Checkpoint | Concurrency |
|---|---|---|---|---|---|---|
| C1 | `agg-tp16dcp16-mxfp4-k7-c1-variants.yaml` | 4 / 16 | aggregated: 1 x TP16 = DCP16 (dense MoE backend `auto`, MXFP8 MoE activations), `max-num-seqs` 16 | (same instance) | MXFP4 | 1 |
| C16 | `disagg-1p2d-tp8dcp8-2xtp16dcp16-mxfp4-k7-c16-variants.yaml` | 10 / 40 | 1 x TP8 = DCP8, EP8, MegaMoE (2 nodes) | 2 x TP16 = DCP16 (8 nodes) | MXFP4 | 16 |
| C48-1P2D | `disagg-1p2d-tp8dcp8-2xtp16dcp16-mxfp4-k7-c48-variants.yaml` | 10 / 40 | 1 x TP8 = DCP8, EP8 (2 nodes) | 2 x TP16 = DCP16 (8 nodes) | MXFP4 | 48 |
| C48-1P1D | `disagg-1p1d-tp8dcp8-tp16dcp16-mxfp4-k7-c48-variants.yaml` | 6 / 24 | 1 x TP8 = DCP8, EP8 (2 nodes) | 1 x TP16 = DCP16 (4 nodes) | MXFP4 | 48 |
| C256 | `disagg-1p1d-dep8dwdp-dcp4dp4-ep16-k7-c256-variants.yaml` | 6 / 24 | 1 x DEP8 (DP8, TP1, EP8) + DWDP, MegaMoE (2 nodes) | 1 x DP4 x (TP4 = DCP4), EP16, MegaMoE (4 nodes) | NVFP4 | 256 |
| C768 | `disagg-2p1d-2xdep8dwdp-dcp4dp4-ep16-k7-c768-variants.yaml` | 8 / 32 | 2 x DEP8 + DWDP (4 nodes) | 1 x DP4 x (TP4 = DCP4), EP16, EPLB (4 nodes) | NVFP4 | 768 |
| C1152 | `disagg-3p1d-3xdep8dwdp-dcp4dp8-ep32-k7-c1152-variants.yaml` | 14 / 56 | 3 x DEP8 + DWDP (6 nodes) | 1 x DP8 x (TP4 = DCP4), EP32 (8 nodes) | NVFP4 | 1152 |

Frontends: C1, C16 and the C48 points run one Dynamo frontend with `router-mode least-loaded` (session affinity
900 s) and `dyn-chat-processor vllm` (chat rendered by vLLM's Kimi K3 renderer). C256, C768 and C1152 run four Dynamo
frontends behind nginx session affinity, `router-mode kv` with replica sync, and a router policy document
(`least-active-decode` for decode, `prefill-step-cost` for prefill).

Each file's header gives the reference hour (VR NVL72, 1 h) that the point reproduces, where one is recorded.

## Building the image

### vLLM

The branch carries vLLM's own `docker/Dockerfile`. Follow the Rubin section of
`docs/getting_started/installation/gpu.cuda.inc.md` at the branch ("Building vLLM's Docker Image from Source for
NVIDIA Rubin GPU Architecture": `INSTALL_RUBIN_PRERELEASE=true`, `torch_cuda_arch_list=10.7`, the CUDA / NCCL /
base-image versions given there, `--platform linux/arm64` for VR NVL72), and add `--build-arg
INSTALL_KV_CONNECTORS=true` so NIXL and the Mooncake transfer engine are installed.

FlashInfer is `0.7.6.post1`. FlashInfer JIT-compiles a few modules at first start
  (several minutes) unless a matching `flashinfer-jit-cache` is installed.

### Extra components (under `/opt/k3` in the image)

The recipes reference these paths. They are not part of the vLLM branch.

| Path | What it is | Used by | Public source |
|---|---|---|---|
| `/opt/k3/dynamo` | Dynamo 1.5.0 runtime and frontend (`dynamo.install: false` in the recipes, so the image must carry it) | all roles (`PYTHONPATH`) | [ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo) at `dab7d493a` |
| `/opt/k3/ov-dyn-inctok-5a93813fe` | Dynamo `_core` build put first on the frontend `PYTHONPATH`: incremental tokenization for `dyn-chat-processor vllm`, `model_type kimi_k31` alias | C1, C16, C48 frontends | commit `5a93813fe` on [wzhao18/dynamo](https://github.com/wzhao18/dynamo/commit/5a93813fe); also contained in [`wzhao/k31-agentx-dynamo-submission`](https://github.com/wzhao18/dynamo/tree/wzhao/k31-agentx-dynamo-submission) |
| `/opt/k3/ov-dyn-dpbal-tokfix` | Dynamo `_core` build: the `least-active-decode` / `prefill-step-cost` worker selection used by the router policy document, the checkpoint-exact Kimi tokenizer split of text segments over 400K characters (as `tokenization_kimi.py` splits them; without it the Rust tokenizer encodes some benchmark conversations with 0-7 tokens different from the official chat template), `model_type kimi_k31` alias | C256, C768, C1152 frontends | [`wzhao/k31-agentx-dynamo-submission`](https://github.com/wzhao18/dynamo/tree/wzhao/k31-agentx-dynamo-submission) on wzhao18/dynamo (one commit on Dynamo release/1.5.0) |
| `/opt/k3/cudnnfe133/site` | cuDNN frontend 1.33 (the branch requires `>= 1.33`) | engine roles | [NVIDIA/cudnn-frontend](https://github.com/NVIDIA/cudnn-frontend) |
| `/opt/k3/pydeps` | `orjson` 3.13.0 | all roles | PyPI |
| `/opt/k3/mooncake-0.3.14`, `/opt/k3/bin/mc_exec_0314.sh` (`MC_OVERLAY_DIR`) | Mooncake 0.3.14 (store with the EGM-backed store pool used by the `egm-*` services) and a small launcher that runs a command with that build first on the path | `mooncake-master`, `egm-*` services, prefill `PYTHONPATH` | Mooncake: [kvcache-ai/Mooncake v0.3.14](https://github.com/kvcache-ai/Mooncake/tree/v0.3.14) (unmodified release); the launcher is not published; it reads the Mooncake build directory from `MC_OVERLAY_DIR` (running the command directly with Mooncake 0.3.14 installed is equivalent) |
| `/opt/k3/pinhook` (`K3_PIN_CPUS`) | A `sitecustomize` CPU-pinning hook on the DCP and C1 worker `PYTHONPATH`. It sets thread affinity only; `K3_PIN_CPUS` is read only by this hook | C1 worker, DCP decode workers | not published (without it `K3_PIN_CPUS` is inert) |

Unlike the submission recipes, these recipes use no `/opt/k3/ov-fe` frontend copy and no separate FlashInfer
build (the image's own FlashInfer and renderer are used). The v4 measurements also used a small Dynamo frontend compatibility overlay on top of
Dynamo `dab7d493a` (import paths for the newer vLLM, and forwarding of `--renderer-kwargs` into vLLM's Kimi K3
renderer): [`wzhao/k31-agentx-dynamo-v4`](https://github.com/wzhao18/dynamo/tree/wzhao/k31-agentx-dynamo-v4) on wzhao18/dynamo. With stock Dynamo the frontend runs the renderer's default options.

## Running

The recipes follow InferenceX's srt-slurm recipe layout
(`benchmarks/multi_node/srt-slurm-recipes/kimik3.1/vllm/vrnvl72-fp4/agentx/` in
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX)); `benchmark.command` runs InferenceX's
`benchmarks/srt_agentic.sh` from the InferenceX checkout mounted at `/infmax-workspace`.

1. Copy the recipe files into that directory and substitute `<MODEL_ROOT>`.
2. Add one master-config entry per point (InferenceX `configs/nvidia-master.yaml`), for example C768:

   ```yaml
   kimik3.1-fp4-vrnvl72-dynamo-vllm-agentic-dspark-mooncake-2xdep8dwdp-dcp4dp4-ep16-2p1d-k7-c768-disagg:
     image: <IMAGE built from branch k31-agentx-rebase-v4>
     model: moonshotai/Kimi-K3.1-Pro
     model-prefix: kimik3.1
     runner: <your VR NVL72 runner>
     precision: fp4
     framework: dynamo-vllm
     router: { name: dynamo-router, version: 1.5.0 }
     kv-p2p-transfer: nixl
     multinode: true
     disagg: true
     srt-recipe-dir: kimik3.1/vllm/vrnvl72-fp4/agentx
     scenarios:
       agentic-coding:
       - search-space:
         - spec-decoding: mtp
           conc-list: [768]
           srt-recipe: disagg-2p1d-2xdep8dwdp-dcp4dp4-ep16-k7-c768-variants.yaml:base
           eval-srt-recipe: disagg-2p1d-2xdep8dwdp-dcp4dp4-ep16-k7-c768-variants.yaml:override_eval
           kv-offloading: dram
           kv-offload-backend: { name: mooncake, version: 0.3.14 }
           prefill: { num-worker: 2, gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: true,
                      additional-settings: [MODEL_PATH=<MODEL_ROOT>/kimi-k3.1-pro-nvfp4] }
           decode: { num-worker: 1, gpus-per-worker: 16, tp: 16, dcp-size: 4, ep: 16, dp-attn: true }
   ```

   `MODEL_PATH` is `<MODEL_ROOT>/kimi-k3.1-pro` for C1, C16 and the C48 points (aggregated C1 puts it under
   `worker`), and `<MODEL_ROOT>/kimi-k3.1-pro-nvfp4` for C256, C768 and C1152. The C1 entry has `disagg: false`
   and no `kv-offloading`. The other shapes follow the table above (C16/C48: prefill `tp 8, dcp-size 8, ep 8`,
   decode `tp 16, dcp-size 16, ep 1`; C1152: prefill `num-worker 3`, decode `gpus-per-worker 32, tp 32, dcp-size 4,
   ep 32`).
3. Run the `agentic-coding` scenario with InferenceX's agentx driver (see `docs/agentx-standalone.md` and
   `CONTRIBUTING.md` there). The driver injects synthetic acceptance at the golden AL of
   `infx/golden_al_distribution/kimi-k3.1-pro__dspark__kimi-k3.1-pro-dspark__probabilistic-block.yaml`
   (k7: 3.957); the recipes themselves set no AL. Use the standard 3,600 s profile and a fresh server per point.
   `override_eval` adds the Kimi K3 reasoning and tool-call parsers for the GSM8K accuracy run, which verifies for
   real.

Allocate each disaggregated server (prefill or decode instance) inside one NVL72 domain; every collective of an
instance runs over NVLink (MNNVL).

### Site settings

These are hardware or fabric settings of the submission system; adjust them to yours.

- `host_setup` checks that every GPU reports a 4,752 MHz memory clock and that the checkpoints are readable.
- C1 carries RDMA transport settings in its common environment (`UCX_NET_DEVICES` with the node's eight `mlx5_*`
  HCAs, `UCX_TLS rc,cuda_copy`, `MC_GID_INDEX 3`, `UCX_IB_ROCE_*`). C1 has no KV connector, so they have no effect
  on the measured path.
- The disaggregated points move P->D KV with NIXL over NVLink (`UCX_TLS cuda_copy,cuda_ipc,tcp`,
  `UCX_CUDA_IPC_ENABLE_MNNVL y`, no HCA list), so prefill and decode instances must share an NVLink domain or the
  NIXL transport must be switched to RDMA (`UCX_TLS rc,cuda_copy` and an HCA list).
- `sbatch_directives` (`mem 0`, `cpus-per-task 352`) and the per-role `srun_options.mem` match a node with 4 GPUs,
  352 CPUs and about 1.35 TB of host memory per job step.

### Mooncake EGM store

The disaggregated recipes run a Mooncake 0.3.14 store as the host KV tier (MultiConnector: NIXL for P->D,
MooncakeStoreConnector for the prefix store on the prefill). Its global segments are provided by four `egm-*`
services (`egm-p-s0/s1` placed on the prefill side, `egm-d-s0/s1` on the decode side): one process per CPU socket,
each registering a 475 GiB EGM-backed pool (protocol `nvlink`, no RDMA), so 950 GiB per node. `egm_provider.py` is the script those services run: it drops the
page cache of the weight files under `<MODEL_ROOT>` first (allocating the EGM pool does not evict clean page cache),
retries the pool setup for up to 10 minutes, and then idles. On a system whose HCAs reach every socket on one
fabric, a regular RDMA store (`protocol rdma`, an HCA list, no `egm-*` services) is the alternative; the reference
hours of the submission were measured that way.

## v4 recipes

The v4 recipes are the submission recipes with the launch-time differences of the v4 branch applied. Engine
behaviour that the submission branch switched on by default (or through environment variables) is an explicit
flag or config key on v4, so most of the diff is the same behaviour spelled differently.

### Measured on the v4 line

| Point | Status |
|---|---|
| C1 | Measured (1 h, interleave 1): 2,058 tok/s/GPU @ 861.5 tok/s/user; at interleave 64: 2,041 @ 694.0. Measured before the interleave-aware top-k cap fix, which is bit-identical at interleave 1. The measured configuration was a C1 aggregated TP16 = DCP16 configuration translated with the same rules as this file; it may differ from this recipe in minor settings. |
| C48-1P1D | Measured at interleave 64 (1 h), before the top-k cap fix: 15,777 tok/s/GPU @ 355.7 tok/s/user (submission branch: 16,033 @ 395.3). |
| C16, C48-1P2D | Not run on v4. |
| C256, C768, C1152 | Not run on v4. The one high-throughput point measured on v4 had a different shape (1 x DEP16 prefill -> DP4 x DCP4 EP16 decode at C1040, interleave 64: 173,435 tok/s/GPU @ 131.8 tok/s/user), so none of these three recipes has been run. |

The v4 branch head includes the interleave-aware top-k cap fix. In batch-1 fixed-context probes at C1 (TP16 =
DCP16), interleave 64 cost 1.25-1.29 ms/token above ~3.7k context tokens without the fix and 1.09-1.10 with it,
against 1.06 at interleave 1. No E2E hour has been run with the fix.

### Differences (all points unless noted)

KV layout and P/D transfer:
- No DCP pair exchange on v4: `dcp_pair_exchange` is gone from the decode `kv-transfer-config`, and the
  `K31_PAIR_*` env (C256, C768, C1152 decode) is dropped. The NIXL pull pairs DCP ranks at block level instead.
- `--cp-kv-cache-interleave-size 64` on every disaggregated DCP role (C16/C48: the DCP8 prefill and the DCP16
  decode; C256/C768/C1152: the DCP4 decode), in place of 1. The v4 NIXL pull moves KV in interleave-sized chunks and
  refuses a pairing that cuts a transfer block into more than 128 pieces, so 64 is the finest legal interleave for
  P/D. The interleave divides every `--block-size` / `--packed-kv-block-size` it meets (1024, 4096). C1 (aggregated,
  no transfer) keeps interleave 1.
- Slot-packed KV is configured by flags: `VLLM_PACKED_KV_STATE_GROUPS` becomes `--enable-kv-slot-packing
  --packed-kv-state-groups N` (5 for C1/C16/C48, 3 for C256/C768/C1152), `VLLM_KIMI_K3_PACKED_BLOCK_SIZE` becomes
  `--packed-kv-block-size 1024` (C1/C16/C48). C256/C768/C1152 pin the packed block the submission branch derived
  at runtime: 16384 on the TP1 prefill, 4096 on the DCP4 decode.
- The C16/C48 Mooncake `cache_prefix` label says `ilv64` instead of `ilv1` (a namespace label only).
- NIXL keys the submission branch applied by default are explicit (`pull_retry_remote_disconnect`,
  `kv_lease_pin_s 600`, `ucx_rndv_pipeline_error_handling false`, `nic_check strict`); `kv_lease_check_timeout_s` is
  dropped (v4 uses upstream lease handling: `kv_lease_duration` heartbeats and `kv_lease_pin_s`).
- Mooncake store policies the submission branch applied by default are explicit on the prefill's
  MooncakeStoreConnector (`load_at_bind`, `lookup_at_arrival`, `store_window_tails_at_states`, `lookup_timeout_s 10`,
  `lookup_store_timeout_s 5`, `early_load`; C16/C48 also `store_tail_rows`), and `lookup_prefetch_ttl_s` is set to
  1e9 s because the submission branch kept a lookup result until admission.
- `--max-async-kv-loads-per-step 2` on every role with a KV connector (the submission branch set it automatically).

Kernels and backends:
- `decode_backend latency_specialized` is spelled `sm107_specialized`; prefill roles (and the C1 instance) get
  `prefill_backend sm107_specialized`; C256/C768/C1152 decode also gets `prefill_backend sm107_specialized` (needed by
  the sequence-parallel decode's all-gather and sharded auxiliary paths).
- `kernel_config.flashinfer_sparse_mla_kernel trtllm` on every DCP role: FlashInfer 0.7.6 would otherwise pick a
  different sparse-MLA kernel under DCP than the submission ran.
- Attention and kernel config keys the submission branch applied by default: `indexer_logits_dtype bfloat16`,
  `dcp_startup_guard`, `dcp_path_row_bound` (DCP decode), `dcp_prefill_layout shardq_v2` (DCP8 prefill and C1),
  `sparse_indexer_dcp_topk_exchange one_round` (DCP decode), `indexer_prefill_schedule cost_balanced` (prefill),
  `serving_shape_warmup`, `enable_cutedsl_linear_tactic_warmup`.
- C1: the `K31DSC_SHARDQ_*` env become `attention_config` keys (`shard_q_own_stream`, `shard_q_prefetch`,
  `shard_q_split request_local`), `K31_P2_PF_BUCKETS` becomes `additional_config megamoe_prefill_buckets
  served_1pnd`, `K31_DCPPATH_CUBIN_WARMUP 0` becomes `kernel_config.flashinfer_sparse_mla_cubin_warmup false`;
  `K31_SHARDQ_UV_LATENT 1` stays.
- C16/C48 prefill: `additional_config megamoe_quant w4a4_prefill`, which the submission branch applied automatically
  to an MXFP4 checkpoint above 512 tokens per rank.
- C256/C768/C1152 prefill: `K31_SMLA_FORM g3sf` becomes `additional_config kimi_k3_prefill_sparse_mla_sink_first`.
- `--sparse-indexer-topk-backend trtllm_gvr2` is spelled `deep_select`.
- The per-kernel tuning env of the submission (`K31CH_*`, `K31PL_*`, `K31E2_*`, `K31EX*`, `K31DSC_*`, `K31_ROWPIPE*`,
  `K31_TOPK_LR`, `K31_FRONT_ROWS112`, `VLLM_K31_KDAFLOW_ROLL`, `VLLM_K31_WSG_*`, `VLLM_K31_NVJET1_PINS`,
  `VLLM_K31_SV_SCAN_CTAS`, `VLLM_K31_MOE_*`, `K31_SPIN_GUARD`) is hard-wired on v4 at the served values and dropped
  from the recipes. One exception: `VLLM_K31_KDAFLOW_WARM2_MAX` was 64 on the C256/C768/C1152 decode, and v4
  hard-wires 120.
- `VLLM_DSA_BPRIME_MAILBOX`, `K31_SKIP_UNAPPLIED_CG_PROFILE`, `VLLM_USE_V2_MODEL_RUNNER` (V2 is the only runner),
  `VLLM_RPC_TIMEOUT`, `VLLM_USE_RUST_FRONTEND` and the build-directory env are dropped; `VLLM_MM_EMBEDS_ON_CONSUMERS 0`
  is the existing `--language-model-only`.

Scheduling and serving:
- `--prefill-hrrn` is spelled `--prefill-admission hrrn`; C16/C48 prefill adds `--prefill-admission-max-wait-s 30`.
- C256/C768/C1152 prefill: `--prefill-cp-threshold 16384` becomes `--prefill-long-prompt-last-tokens 16384` (the
  long-prompts-last ordering), and `--prefill-cp-mode pool` is dropped: v4 does not have the pooled context-parallel
  execution of long prefills.
- `--mamba-internal-snapshot` is dropped (upstream vLLM exports the prefill checkpoints itself).
- Behaviours the submission branch ran by default are explicit flags: `--trim-new-request-token-ids`,
  `--connector-lookup-timeout-s 10`, `--no-progress-preempt-s 2`, `--loaded-kv-admission-reserve 0.5`,
  `--prompt-suffix-shipment`, `--prefill-admission-invariant`, `--kv-holding-liveness`, `--jit-monitor-verbose`
  (log lines only).
- `--no-enable-extensible-kv-cache` on C1 and the C256/C768/C1152 prefill: the submission branch kept the
  extensible (driver-mapped) KV cache off unless requested, while v4 turns it on wherever supported. The other roles
  leave it unset, so v4 turns it on there (as in the measured v4 C48 run); add `--no-enable-extensible-kv-cache` to
  them for strict parity with the submission.
- C16/C48 decode: `additional_config kimi_k3_strict_coverage true` (the submission branch also refused the stock
  fallbacks on this TP16 = DCP16 DSpark decode).
- C768 decode EPLB: `move_budget 0` is dropped (v4 always computes a fresh placement, which is what 0 meant), and
  `communicator symm_mem` is explicit (the submission branch auto-selected it when all EP ranks share an NVLink
  domain).
- C1: `--load-format safetensors` instead of `fastsafetensors` (start-up only; the measured v4 C1 runs used it).

Frontend and diagnostics:
- The Kimi K3 renderer options are `--renderer-kwargs
  '{"fast_split":true,"skip_id_validation":true,"token_cache_bytes":"512M"}'` on the C1/C16/C48 frontends instead of
  the `VLLM_K3_*` env (see the Dynamo note above). `VLLM_K3_BYTE_DETOK` (C1) is dropped: v4 has no byte-level
  detokenizer option.
- The iteration-log diagnostics (`VLLM_ITERLOG_*`) are dropped.
