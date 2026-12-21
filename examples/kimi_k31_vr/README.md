# Kimi-K3.1-Pro on VR NVL72: InferenceX AgentX submission recipes (vLLM + Dynamo)

This directory holds the [srt-slurm](https://github.com/NVIDIA/srt-slurm) recipes of the eight Kimi-K3.1-Pro AgentX
points that vLLM + Dynamo submitted to [InferenceX](https://inferencex.semianalysis.com/infx/inference/kimi-k31-pro)
on VR NVL72 (4 GPUs per node, FP4 checkpoints, DSpark k7 speculative decoding). They run on the vLLM branch
[`k31-vr-agentx-submission`](https://github.com/wzhao18/vllm/tree/k31-vr-agentx-submission) (one squashed commit
on top of its upstream base). Every engine argument, environment variable, topology and benchmark setting is the one
submitted; only site paths and image names are replaced by placeholders.

The same eight points adapted to the cleaned-up branch
[`k31-vr-agentx-cleanup`](https://github.com/wzhao18/vllm/tree/k31-vr-agentx-cleanup) are described in
[that branch's `examples/kimi_k31_vr/README.md`](https://github.com/wzhao18/vllm/tree/k31-vr-agentx-cleanup/examples/kimi_k31_vr).

`egm_provider.py` is the readable form of the helper that the disaggregated recipes embed (base64) in their `egm-*`
services (see "Mooncake store"). The EP32 recipes also embed two more helpers for their HBM store slices (see "HBM
store slices").

## Placeholders

| Placeholder | Meaning |
|---|---|
| `<MODEL_ROOT>` | Node-local directory holding the checkpoints: `kimi-k3.1-pro` (= [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), MXFP4), `kimi-k3.1-pro-nvfp4` (= [nvidia/Kimi-K3.1-Pro-NVFP4](https://huggingface.co/nvidia/Kimi-K3.1-Pro-NVFP4)) and `kimi-k3.1-pro-dspark` (= [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark), the k7 drafter). It is mounted read-only at the same path, checked by `host_setup`, and used for the drafter path in `--speculative-config`. It also appears inside the base64 `egm-*` helper (only to drop the page cache of the weight files before the EGM pool is allocated): regenerate the blob from `egm_provider.py` after substituting it (`base64 -w0 egm_provider.py`). |
| `<IMAGE built from branch ...>` | A container image built from that vLLM branch plus the extra components below. The image is named in the InferenceX master config (`image:`), not in the recipe. |

Nothing else in the recipes is site-specific except the hardware-level settings called out under "Site settings".

## The eight points

All points: `moonshotai/Kimi-K3.1-Pro` served name, FP8 KV cache, MXFP4 indexer cache, FP32 Mamba SSM state
(`mamba-ssm-cache-dtype float32`; `mamba-cache-dtype bfloat16`), DSpark drafter with 7 speculative tokens
(`draft_sample_method probabilistic`, `rejection_sample_method block`), prefix caching, `max-model-len` 1,048,576,
Dynamo frontend, `stream-interval` 10 (C1) or 20 (others).

| Point | File | Nodes / GPUs | Prefill | Decode | Checkpoint | Concurrency |
|---|---|---|---|---|---|---|
| C1 | `agg-tp16dcp16-mxfp4-k7-c1-variants.yaml` | 4 / 16 | aggregated: 1 x TP16 = DCP16 (MoE backend `auto`, MXFP8 MoE activations), `max-num-seqs` 16 | (same instance) | MXFP4 | 1 |
| C16 | `disagg-1p2d-tp8dcp8-2xtp16dcp16-mxfp4-k7-c16-variants.yaml` | 10 / 40 (P 8, D 32) | 1 x TP8 = DCP8, EP8, MegaMoE (2 nodes) | 2 x TP16 = DCP16 (8 nodes) | MXFP4 | 16 |
| C48-1P2D | `disagg-1p2d-tp8dcp8-2xtp16dcp16-mxfp4-k7-c48-variants.yaml` | 10 / 40 (P 8, D 32) | 1 x TP8 = DCP8, EP8, MegaMoE (2 nodes) | 2 x TP16 = DCP16 (8 nodes) | MXFP4 | 48 |
| C48-1P1D | `disagg-1p1d-tp8dcp8-tp16dcp16-mxfp4-k7-c48-variants.yaml` | 6 / 24 (P 8, D 16) | 1 x TP8 = DCP8, EP8, MegaMoE (2 nodes) | 1 x TP16 = DCP16 (4 nodes) | MXFP4 | 48 |
| C512 | `disagg-2p1d-2xdep8dwdp-dcp4dp8-ep32-k7-c512-variants.yaml` | 12 / 48 (P 16, D 32) | 2 x DEP8 (DP8, TP1, EP8) + DWDP, MegaMoE (4 nodes) | 1 x DP8 x (TP4 = DCP4), EP32, MegaMoE, EPLB, `max-num-seqs` 100 (8 nodes) | NVFP4 | 512 |
| C768 | `disagg-2p1d-2xdep8dwdp-dcp4dp8-ep32-k7-c768-variants.yaml` | 12 / 48 (P 16, D 32) | 2 x DEP8 + DWDP, MegaMoE (4 nodes) | 1 x DP8 x (TP4 = DCP4), EP32, MegaMoE, EPLB (8 nodes) | NVFP4 | 768 |
| C1536 | `disagg-2p1d-2xdep16dwdp-dcp4dp8-ep32-k7-c1536-variants.yaml` | 16 / 64 (P 32, D 32) | 2 x DEP16 + DWDP, MegaMoE, EPLB (8 nodes) | 1 x DP8 x (TP4 = DCP4), EP32, MegaMoE, EPLB (8 nodes) | NVFP4 | 1536 |
| C2176 | `disagg-2p1d-2xdep16dwdp-dcp4dp8-ep32-k7-c2176-variants.yaml` | 16 / 64 (P 32, D 32) | 2 x DEP16 + DWDP, MegaMoE, EPLB (8 nodes) | 1 x DP8 x (TP4 = DCP4), EP32, MegaMoE, EPLB (8 nodes) | NVFP4 | 2176 |

C768 and C512 share one recipe apart from the concurrency, as do C1536 and C2176.

### Public results

As published on InferenceX (AgentX, VR NVL72, Dynamo vLLM, 2026-12-07; 1 h runs). Throughput counts input
(including cached) and output tokens over all GPUs of the point, prefill included; interactivity is 1 / P90 of the
full-response inter-token latency.

| Point | GPUs | Throughput (tok/s/GPU) | P90 interactivity (tok/s/user) | P90 TTFT (s) | P90 E2EL (s) |
|---|---|---|---|---|---|
| C1 | 16 | 2,049 | 882.9 | 0.31 | 5.24 |
| C16 | 40 | 3,165 | 726.7 | 0.39 | 3.28 |
| C48-1P2D | 40 | 9,901 | 563.7 | 0.61 | 4.12 |
| C48-1P1D | 24 | 16,110 | 386.2 | 0.63 | 5.46 |
| C512 | 48 | 70,892 | 269.7 | 2.12 | 10.60 |
| C768 | 48 | 103,490 | 238.2 | 2.97 | 12.39 |
| C1536 | 64 | 144,211 | 163.5 | 3.17 | 16.11 |
| C2176 | 64 | 175,779 | 120.7 | 7.90 | 26.19 |

Each recipe's header repeats its point's line.

Frontends: C1, C16 and the C48 points run one Dynamo frontend with `router-mode least-loaded` (session affinity
900 s) and `dyn-chat-processor vllm` (chat rendered by vLLM's Kimi K3 renderer). The EP32 points (C512 to C2176) run
four Dynamo frontends behind nginx session affinity, `router-mode kv` with replica sync, and a router policy document
(`least-active-decode` for decode, `prefill-step-cost` for prefill, store retention 3,600 s).

## Building the image

### vLLM

The branch carries vLLM's own `docker/Dockerfile`. Follow the Rubin section of
`docs/getting_started/installation/gpu.cuda.inc.md` at the branch ("Building vLLM's Docker Image from Source for
NVIDIA Rubin GPU Architecture": `INSTALL_RUBIN_PRERELEASE=true`, `torch_cuda_arch_list=10.7`, the CUDA / NCCL /
base-image versions given there, `--platform linux/arm64` for VR NVL72), and add `--build-arg
INSTALL_KV_CONNECTORS=true` so NIXL and the Mooncake transfer engine are installed.

FlashInfer is the nightly `0.7.3.dev20261031` (`requirements/cuda.txt`; the branch's Dockerfile downloads its
cubins from the nightly index). cuDNN frontend `>= 1.33` comes from `requirements/cuda.txt`.

The EP32 recipes build a small shared library from C source when their `vseg-*` services start (see "HBM store
slices"), so the image needs `gcc` and the CUDA headers and driver stubs under `/usr/local/cuda-13.4`.

### Extra components (under `/opt/k3` in the image)

The recipes reference these paths. They are not part of the vLLM branch.

| Path | What it is | Used by | Public source |
|---|---|---|---|
| `/opt/k3/dynamo` | Dynamo 1.5.0 runtime and frontend (`dynamo.install: false` in the recipes, so the image must carry it) | all roles (`PYTHONPATH`) | [wzhao18/dynamo](https://github.com/wzhao18/dynamo/commit/dab7d493a) at `dab7d493a` (Dynamo release/1.5.0 plus upstream cherry-picks, including ai-dynamo/dynamo#16378; parent of `wzhao/k31-agentx-dynamo-v4`) |
| `/opt/k3/ov-dyn-inctok-5a93813fe` | Dynamo `_core` build put first on the frontend `PYTHONPATH`: incremental tokenization for `dyn-chat-processor vllm`, `model_type kimi_k31` alias | C1, C16, C48 frontends | commit [`5a93813fe`](https://github.com/wzhao18/dynamo/commit/5a93813fe) on wzhao18/dynamo; its changes are also in the squash on [`wzhao/k31-agentx-dynamo-submission`](https://github.com/wzhao18/dynamo/tree/wzhao/k31-agentx-dynamo-submission) |
| `/opt/k3/ov-dyn-dpbal-tokfix` | Dynamo `_core` build: the `least-active-decode` / `prefill-step-cost` worker selection used by the router policy document, the checkpoint-exact Kimi tokenizer split of text segments over 400K characters (as `tokenization_kimi.py` splits them; without it the Rust tokenizer encodes some benchmark conversations with 0-7 tokens different from the official chat template), `model_type kimi_k31` alias | C512, C768, C1536, C2176 frontends | [`wzhao/k31-agentx-dynamo-submission`](https://github.com/wzhao18/dynamo/tree/wzhao/k31-agentx-dynamo-submission) on wzhao18/dynamo (one commit on Dynamo release/1.5.0; the same tree as the build that ran, up to one source comment) |
| `/opt/k3/ov-fe` | A copy of the submission branch's vLLM that the Dynamo frontend imports for chat rendering. All files the frontend imports (renderers, tokenizers, tool and reasoning parsers, `transformers_utils`, `inputs`, `entrypoints/chat_utils.py`, `config/model.py`, `sampling_params.py`) are byte-identical to the image's vLLM; only engine and server files the frontend does not import differ. Equivalent to the image's own vLLM | all frontends | the `k31-vr-agentx-submission` branch |
| `/opt/k3/fi-0.7.3.dev20261031`, `/opt/k3/fi-cubins-0.7.3.dev20261031` (`FLASHINFER_CUBIN_DIR`) | FlashInfer nightly `0.7.3.dev20261031` and its cubins (the same version the branch pins) | all roles | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) nightly index (`https://flashinfer.ai/whl/nightly/`) |
| `/opt/k3/cudnnfe133/site` | cuDNN frontend 1.33 (the branch requires `>= 1.33`) | engine roles | [NVIDIA/cudnn-frontend](https://github.com/NVIDIA/cudnn-frontend) |
| `/opt/k3/pydeps` | `orjson` 3.13.0 | all roles | PyPI |
| `/opt/k3/mooncake-0.3.14`, `/opt/k3/bin/mc_exec_0314.sh` (`MC_OVERLAY_DIR`) | Mooncake 0.3.14 (master, `mooncake_client` and the Python store used by the `egm-*` and `vseg-*` services and the prefill's MooncakeStoreConnector) and a small launcher that runs a command with that build first on the path | `mooncake-master`, `egm-*` and `vseg-*` services, prefill `PYTHONPATH` | Mooncake [v0.3.14](https://github.com/kvcache-ai/Mooncake/tree/v0.3.14) (commit `e1ea5d31bb`), unmodified; see "Mooncake build". The launcher is not published; it reads the Mooncake build directory from `MC_OVERLAY_DIR` (running the command directly with Mooncake 0.3.14 installed is equivalent) |
| `/opt/k3/pinhook` (`K3_PIN_CPUS`) | A `sitecustomize` CPU-pinning hook on the DCP and C1 worker `PYTHONPATH`. It sets thread affinity only; `K3_PIN_CPUS` is read only by this hook | C1 worker, DCP decode workers | not published (without it `K3_PIN_CPUS` is inert) |

### Mooncake build

`/opt/k3/mooncake-0.3.14` is built from Mooncake tag `v0.3.14` (commit `e1ea5d31bb`). The fork branch
[`wzhao/k31-mooncake-dev`](https://github.com/wzhao18/Mooncake/tree/wzhao/k31-mooncake-dev) on wzhao18/Mooncake
points at that same commit, with no further changes. The build is not configured with `-DUSE_VRAM_SEGMENT`: the
HBM store slices of the EP32 points come from an `LD_PRELOAD` shim shipped in the recipes (see "HBM store slices"),
not from a Mooncake source change or build option. The stores use `protocol nvlink`, so the build must include
Mooncake's NVLink (MNNVL) transport.

## Running

The recipes follow InferenceX's srt-slurm recipe layout
(`benchmarks/multi_node/srt-slurm-recipes/kimik3.1/vllm/vrnvl72-fp4/agentx/` in
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX)); `benchmark.command` runs InferenceX's
`benchmarks/srt_agentic.sh` from the InferenceX checkout mounted at `/infmax-workspace`.

1. Copy the recipe files into that directory and substitute `<MODEL_ROOT>`.
2. Add one master-config entry per point (InferenceX `configs/nvidia-master.yaml`), for example C2176:

   ```yaml
   kimik3.1-fp4-vrnvl72-dynamo-vllm-agentic-dspark-mooncake-2xdep16dwdp-dcp4dp8-ep32-2p1d-k7-c2176-disagg:
     image: <IMAGE built from branch k31-vr-agentx-submission>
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
           conc-list: [2176]
           srt-recipe: disagg-2p1d-2xdep16dwdp-dcp4dp8-ep32-k7-c2176-variants.yaml:base
           eval-srt-recipe: disagg-2p1d-2xdep16dwdp-dcp4dp8-ep32-k7-c2176-variants.yaml:override_eval
           kv-offloading: dram
           kv-offload-backend: { name: mooncake, version: 0.3.14 }
           prefill: { num-worker: 2, gpus-per-worker: 16, tp: 16, ep: 16, dp-attn: true,
                      additional-settings: [MODEL_PATH=<MODEL_ROOT>/kimi-k3.1-pro-nvfp4] }
           decode: { num-worker: 1, gpus-per-worker: 32, tp: 32, dcp-size: 4, ep: 32, dp-attn: true }
   ```

   `MODEL_PATH` is `<MODEL_ROOT>/kimi-k3.1-pro` for C1, C16 and the C48 points (aggregated C1 puts it under
   `worker`), and `<MODEL_ROOT>/kimi-k3.1-pro-nvfp4` for the EP32 points. The C1 entry has `disagg: false` and no
   `kv-offloading`. The other shapes follow the table above (C16/C48: prefill `num-worker 1, gpus-per-worker 8, tp 8,
   dcp-size 8, ep 8`, decode `gpus-per-worker 16, tp 16, dcp-size 16, ep 1` with `num-worker` 2 for 1P2D and 1 for
   1P1D; C512/C768: prefill `num-worker 2, gpus-per-worker 8, tp 8, ep 8, dp-attn true`).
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
- The `vseg-*` services check that each GPU has 278.54 GiB of memory (VR200) before they derive the slice from the
  engine's `gpu-memory-utilization`; they refuse to start on another GPU size.

### Mooncake store

The disaggregated recipes run a Mooncake 0.3.14 store as the host KV tier (MultiConnector: NIXL for P->D,
MooncakeStoreConnector for the prefix store on the prefill). Its global segments are provided by four `egm-*`
services (`egm-p-s0/s1` placed on the prefill side, `egm-d-s0/s1` on the decode side): one process per CPU socket,
each registering an EGM-backed pool (protocol `nvlink`, no RDMA). Pool sizes per socket:

| Points | Prefill nodes | Decode nodes |
|---|---|---|
| C16, C48-1P2D, C48-1P1D | 500 GiB | 475 GiB |
| C512, C768, C1536, C2176 | 560 GiB (516 GiB on the node that also hosts the Mooncake master) | 560 GiB (socket 0) + 559 GiB (socket 1) |

`egm_provider.py` is the script those services run: it drops the page cache of the weight files under
`<MODEL_ROOT>` first (allocating the EGM pool does not evict clean page cache), retries the pool setup for up to 10
minutes, and then idles. On a system whose HCAs reach every socket on one fabric, a regular RDMA store (`protocol
rdma`, an HCA list, no `egm-*` services) is the alternative.

### HBM store slices

The EP32 points add a slice of GPU memory to the same store:

- `vseg-d` (all four EP32 points): 44 GiB on every decode GPU. The decode runs at `gpu-memory-utilization 1.0`
  with the extensible KV cache, and the slice is taken from memory that is idle at that setting (`VSEG_IDLE_GIB 45`),
  so the engine's memory fraction is unchanged.
- `vseg-p` (C1536 and C2176 only): 42 GiB on every DEP16 prefill GPU. The prefill's `gpu-memory-utilization` drops
  from 0.92 to 0.7656 to make room (the service checks that the recipe's value matches this derivation). The DEP8
  prefills of C512 and C768 hold twice the per-GPU weight share of a DEP16 prefill and keep that memory.

Each service runs `vseg_nvl.sh` (shipped base64 in the service preamble): one standalone Mooncake 0.3.14
`mooncake_client` per GPU, `protocol nvlink`, registered with the same master, started and readiness-gated before
the engine workers so the slices exist before vLLM profiles memory. The client's global segment is backed by GPU
memory through `vramshim_fab.c`, an `LD_PRELOAD` shim (also shipped base64 and compiled with `gcc` when the service
starts) that serves the client's large aligned allocations with `cuMemCreate` fabric memory on that GPU, which
Mooncake's NVLink transport can register. The service fails the run if a slice does not mount or is not listed by
the master. The shim allocates store memory only; it does not change engine or kernel code.
