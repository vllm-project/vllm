# Peer-to-Peer Weight Loading

In multi-replica deployments of large models, restarting a failed replica or scaling out new replicas from shared disk or object storage often bottlenecks storage bandwidth and repeats expensive post-load weight processing (such as FP8/FP4 quantization packing).

With `--load-format modelexpress`, vLLM uses [ModelExpress](https://github.com/ai-dynamo/modelexpress) (`ModelExpressModelLoader`) to register each healthy worker's post-processed GPU weight tensors with [NIXL](https://github.com/ai-dynamo/nixl) (UCX/RDMA) and publish lightweight address metadata to a `modelexpress-server`. New or restarted replicas with matching parallelism pull their sharded GPU tensors directly from a live serving peer over RDMA or NVLink:

- **Low donor impact during peer reads**: One-sided RDMA reads copy weights directly from the donor's GPU memory while the donor continues serving online traffic (in 5x NVIDIA H200 `TP=2` `Qwen2.5-0.5B-Instruct` and 8x NVIDIA H200 `TP=4`/`EP=4` `DeepSeek-V4.1-Flash` validation runs, donors served continuous requests with zero HTTP errors during peer pulls).
- **Multi-GPU and multi-node support**: Works across tensor, pipeline, and expert parallelism (`TP`, `PP`, `EP`). Each recovering worker pulls only its corresponding partition from a matching peer worker, without the single-GPU or network-socket restrictions of CRIU-based [Initialized Engine Snapshots](initialized_snapshots.md).
- **Atomic readiness**: Weights are transferred during model loading before the HTTP server binds `/health`, so partially initialized replicas are never exposed to a load balancer.

```text
  Replica A (Healthy Donor, TP=2)               Replica B (New or Restarted, TP=2)
  ┌─────────────────────────────┐               ┌─────────────────────────────┐
  │ Continuous online serving   │               │ --load-format modelexpress  │
  │ Worker TP0 ──(NIXL RDMA)────┼──────────────►│ Worker TP0 (shard 0)        │
  │ Worker TP1 ──(NIXL RDMA)────┼──────────────►│ Worker TP1 (shard 1)        │
  └──────────────┬──────────────┘               └──────────────┬──────────────┘
                 │ publish / lookup tensor metadata            │
                 └────────────► [modelexpress-server] ◄────────┘
                                (metadata only; no weight bytes)
```

## Prerequisites

1. **Metadata server**: Run a `modelexpress-server` reachable by all replicas (it stores only worker tensor addresses and source identities, not weight data). For authenticated deployments, configure server and client tokens per ModelExpress's [ServiceAccount Authentication](https://github.com/ai-dynamo/modelexpress/blob/main/docs/DEPLOYMENT.md#serviceaccount-authentication) and [Client Authentication](https://github.com/ai-dynamo/modelexpress/blob/main/docs/CONFIGURATION.md#client-authentication) guides.
2. **Python packages**: Install the ModelExpress client from commit `79fdf11251660bfea4fb4127ca01edbb63a01f53` or newer (which includes `MX_LOAD_STRATEGY_CHAIN=RDMA_ONLY` from `ai-dynamo/modelexpress#1068`; PyPI `modelexpress==0.8.0` predates it) and the NIXL runtime matching your CUDA version (for example, `nixl-cu12` or `nixl-cu13`):

```bash
uv pip install \
    "git+https://github.com/ai-dynamo/modelexpress@79fdf11251660bfea4fb4127ca01edbb63a01f53#subdirectory=modelexpress_client/python" \
    nixl
```

## Online Serving Quickstart (Scale-Out and Crash Recovery)

### 1. Start the initial serving replica(s)

Point `MX_SERVER_ADDRESS` to the ModelExpress metadata server and set a consistent `MX_MODEL_REVISION` across replicas that share identical weights:

```bash
export MX_SERVER_ADDRESS="10.0.0.10:8001"
export MX_MODEL_REVISION="prod-v1"

vllm serve Qwen/Qwen3-32B \
    --tensor-parallel-size 4 \
    --load-format modelexpress \
    --port 8000
```

When no peer exists yet for this identity, the default `INFERENCE` strategy chain loads weights from the underlying model source once, runs post-load processing, registers its GPU tensor shards with NIXL, and publishes its metadata to `modelexpress-server`.

### 2. Scale out or recover a crashed replica from a live peer

Start additional replicas (or respawn a crashed replica on a replacement node) with the same model, parallelism configuration, and `MX_MODEL_REVISION`.

- By default (`MX_LOAD_STRATEGY_CHAIN="INFERENCE"`), ModelExpress follows a **peer-first** chain: it pulls over RDMA from a matching live GPU peer when one is available, and falls back to storage loading if no peer matches.
- To **require** a live peer pull and fail fast instead of falling back to storage (recommended when verifying peer topology, and required in RL deployments where storage holds stale base weights), set `MX_LOAD_STRATEGY_CHAIN="RDMA_ONLY"` (see [RDMA-only loading](https://github.com/ai-dynamo/modelexpress/blob/main/docs/DEPLOYMENT.md#rdma-only-loading)):

```bash
export MX_SERVER_ADDRESS="10.0.0.10:8001"
export MX_MODEL_REVISION="prod-v1"
export MX_LOAD_STRATEGY_CHAIN="RDMA_ONLY"  # or omit to allow storage fallback via INFERENCE

vllm serve Qwen/Qwen3-32B \
    --tensor-parallel-size 4 \
    --load-format modelexpress \
    --port 8000
```

Once `GET /health` returns `200`, all weight shards have been copied directly into GPU memory and CUDA graphs have been captured, so the replica can be immediately attached to your serving load balancer.

## Configuration and Operational Notes

### Source Identity Matching

ModelExpress matches donors and receivers using a content-addressed `SourceIdentity` derived from:

- Model name (`--model`, or `MX_MODEL_NAME_OVERRIDE` when local directory paths differ across hosts)
- Parallelism topology (`--tensor-parallel-size`, `--pipeline-parallel-size`, `--enable-expert-parallel`)
- Data type, quantization format, and vLLM version
- Model revision (`MX_MODEL_REVISION`, or a pinned 40-character Hugging Face commit SHA via `--revision`)

!!! warning
    If any identity field differs between the donor and the restarting replica (for example, `MX_MODEL_REVISION` is unset when loading from a local directory, or `--tensor-parallel-size` changed), the replica will not match the live peer: `RDMA_ONLY` raises an error at startup, while the default `INFERENCE` chain falls back to cold storage loading. Always pin `MX_MODEL_REVISION` (and `MX_MODEL_NAME_OVERRIDE` if host mount paths vary) across a replica pool.

### Colocated Replicas on the Same Host (Port Isolation)

ModelExpress opens per-worker metadata listeners on `MX_METADATA_PORT + local_device_id` (default `5555`), `MX_WORKER_GRPC_PORT + local_device_id` (default `6555`), and `MX_REFIT_METADATA_PORT + local_device_id` (default `7555`).

When running multiple independent vLLM replicas on the same physical machine using `CUDA_VISIBLE_DEVICES` (for example, `CUDA_VISIBLE_DEVICES=0,1` for Replica A and `CUDA_VISIBLE_DEVICES=2,3` for Replica B), each process sees `local_device_id` starting at `0`. Assign non-overlapping port blocks spaced by at least `tp_size * pp_size` per replica:

```bash
# Replica A (GPUs 0,1, TP=2) -> uses ports +0, +1
CUDA_VISIBLE_DEVICES=0,1 \
MX_METADATA_PORT=15710 MX_WORKER_GRPC_PORT=16710 MX_REFIT_METADATA_PORT=17710 \
vllm serve ... --tensor-parallel-size 2 --load-format modelexpress --port 8000

# Replica B (GPUs 2,3, TP=2) -> uses ports +0, +1 in a disjoint block
CUDA_VISIBLE_DEVICES=2,3 \
MX_METADATA_PORT=15730 MX_WORKER_GRPC_PORT=16730 MX_REFIT_METADATA_PORT=17730 \
vllm serve ... --tensor-parallel-size 2 --load-format modelexpress --port 8001
```

## Dynamic Weights in Reinforcement Learning (RL)

For standard online serving where weights are static, peer recovery ends as soon as `/health` returns `200`.

In reinforcement learning (RL) rollouts where a trainer continuously mutates weights in place (`VLLM_RELOAD_MODE=direct`, for example via `--weight-transfer-config '{"backend": "nccl"}'`), `--load-format modelexpress` with `MX_LOAD_STRATEGY_CHAIN=RDMA_ONLY` pulls the donor's **latest in-place updated GPU weights**. Recovering an RL replica adds digest verification via `POST /weight_checker` (`"match": true`), version stamping via `POST /update_weight_version`, and rebuilding the stateful weight-transfer group.

See [Rollout Fault Tolerance and Replica Recovery](../training/fault_tolerance.md) for the complete RL lifecycle, fencing requirements, and failure-recovery code example.
