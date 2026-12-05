# Mooncake Engine

The `mooncake` weight transfer engine transfers model weights with one-sided
RDMA (or TCP) reads through the [Mooncake Transfer Engine](https://github.com/kvcache-ai/Mooncake),
without forming collective communicator groups or deploying an external
metadata service.

Because Mooncake runs across NVIDIA CUDA, AMD ROCm, and Huawei Ascend NPU
fabrics, the same four-phase HTTP or Python control plane works across
heterogeneous clusters.

## Supported Topologies

1. **Live Peer-to-Peer Replica Pull (`format="peer_kernel"`)**:
   A running vLLM replica exposes a lightweight peer lease endpoint
   (`peer_listen_port + worker_rank`). Homogeneous target replicas (for example,
   newly launched `--load-format dummy` instances catching up to an active
   version) pull post-processed runtime tensors directly via one-sided RDMA Read
   without interrupting in-flight inference on the source replica or re-running
   post-load quantization.
   - **Reader-drain leases**: `start_weight_update` on a source replica drains
     any active peer readers before overwriting weights in place.
   - **Poison & version guards**: Uninitialized `--load-format dummy` or
     interrupted updates reject peer pulls with `POISONED`; optional
     `expected_version` rejects mismatched source versions with
     `VERSION_MISMATCH`.
2. **Multi-Version Trainer CPU Offload Store (`MooncakeVersionStore`)**:
   Retains up to `max_versions` immutable checkpoint snapshots in host DRAM so
   asynchronous RL rollout pools or restarted HTTP servers can pull a specific
   `expected_version` on demand and reload in place via [direct reload](../direct_reload.md).
3. **Standard Trainer Push/Pull (`MooncakeTrainerWeightTransferEngine`)**:
   Implements `TrainerWeightTransferEngine` over reusable page-aligned RDMA
   buckets (`send_weights()`).

## Installation

Install `mooncake-transfer-engine` on trainer and worker nodes:

```bash
uv pip install mooncake-transfer-engine
```

## Quickstart

### Standalone HTTP Server + Peer / VersionStore Pull

Start vLLM servers with `VLLM_SERVER_DEV_MODE=1` and `backend="mooncake"`:

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-7B-Instruct \
    --load-format dummy \
    --tensor-parallel-size 2 \
    --weight-transfer-config '{"backend": "mooncake"}'
```

Initialize the worker's Mooncake engine (optionally enabling `peer_listen_port`
so this replica can also serve peers once populated):

```bash
curl -X POST http://target:8000/init_weight_transfer_engine \
  -H "Content-Type: application/json" \
  -d '{"init_info": {"protocol": "rdma", "peer_listen_port": 19500}}'
```

Pull a specific `expected_version` from either a live peer replica or a
`MooncakeVersionStore`:

```bash
curl -X POST http://target:8000/pause
curl -X POST http://target:8000/start_weight_update
curl -X POST http://target:8000/update_weights \
  -H "Content-Type: application/json" \
  -d '{
    "update_info": {
      "source_peer_host": "10.0.0.12",
      "source_peer_port": 19500,
      "expected_version": "v2",
      "target_weight_version": "v2"
    }
  }'
curl -X POST http://target:8000/finish_weight_update \
  -H "Content-Type: application/json" \
  -d '{"weight_version": "v2"}'
curl -X POST http://target:8000/resume
```

### Standard `TrainerWeightTransferEngine`

```python
from vllm.distributed.weight_transfer import (
    HTTPVLLMWeightSyncClient,
    ModuleSource,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.mooncake_engine import MooncakeTrainerInitInfo

engine = WeightTransferTrainerFactory.trainer_init(
    init_info=MooncakeTrainerInitInfo(rank=0, protocol="rdma"),
    client=HTTPVLLMWeightSyncClient("http://localhost:8000"),
    source=ModuleSource(trainer_model),
)

engine.send_weights(weight_version="step-1")
```

## Configuration Reference

### `MooncakeWeightTransferInitInfo`

| Field | Default | Description |
| --- | --- | --- |
| `protocol` | `"rdma"` | Mooncake transport protocol (`"rdma"` or `"tcp"`). |
| `device_name` | `""` | Optional RDMA NIC filter (supports `{rank}`, `{local_rank}`, `{global_rank}` templates, e.g. `"ionic_{rank}"` or `"mlx5_0"`). |
| `local_hostname` | auto-detected IP | Hostname/IP advertised in Mooncake `P2PHANDSHAKE`. |
| `bucket_size_bytes` | `64 MiB` | Page-aligned host RDMA bucket size (auto-steps down under tight `RLIMIT_MEMLOCK`). |
| `registration_mode` | `"bucket"` | `"bucket"` (host RDMA bucket, compatible with Sleep Level 2) or `"direct"` (direct GPU storage MR registration). |
| `peer_listen_port` | `None` | Base TCP port for serving peer pulls (`peer_listen_port + worker_rank`). |
| `initial_weight_version` | `None` | Initial version advertised to peer readers on cold start. |
| `reader_drain_timeout_s` | `120.0` | Timeout waiting for active peer readers to drain before `start_weight_update`. |
