# Rollout Fault Tolerance and Replica Recovery

In large-scale reinforcement learning (RL), running rollout generation across **independent vLLM replicas** isolates failures: if one replica crashes (worker `SIGKILL`, CUDA error, or node preemption), healthy replicas keep serving rollout requests without interruption.

Recovering a failed rollout replica builds directly on [Peer-to-Peer Weight Loading](../features/peer_weight_loading.md) (`--load-format modelexpress`) and adds only **two RL-specific control-plane steps**: aligning `weight_version` metadata and rebuilding stateful weight-transfer groups (such as [NCCL](weight_updates/engines/nccl.md)).

## Why `--load-format modelexpress` Composes with Native `nccl` Updates

When rollout replicas start with `--load-format modelexpress` and `--weight-transfer-config '{"backend": "nccl"}'`:

1. At startup, `ModelExpressModelLoader` registers each worker's GPU parameter tensor addresses with NIXL (RDMA/NVLink) and publishes them to `modelexpress-server`.
2. During RL training, `VLLM_RELOAD_MODE=auto` defaults to [Direct Weight Reload](weight_updates/direct_reload.md), which mutates weights **in place** inside their existing GPU allocations. Both captured CUDA graphs and the NIXL-registered RDMA pointers remain valid and automatically expose the latest committed weights (`v_k`) in GPU memory.
3. When a crashed replica restarts with `--load-format modelexpress` (`MX_LOAD_STRATEGY_CHAIN=INFERENCE`), each `TP`/`PP`/`EP` worker pulls the live `v_k` shards directly from a healthy peer's GPU memory instead of loading stale `v_0` weights from disk or stalling the trainer.

```text
  Steady State (NCCL Group #1):
    Trainer (rank 0) ══(NCCL broadcast v1, v2)══► Replica A (ranks 1..2) + Replica B (ranks 3..4)
                                                       │
  Fault & Peer Catch-Up:                               │ (Replica B crashes -> drained from router;
    Replica B' (--load-format modelexpress) ◄──────────┘  Replica A keeps serving rollouts uninterrupted)
      1. NIXL RDMA pulls live v2 shards directly from Replica A's GPUs
      2. POST /update_weight_version {"new_version": "v2"} -> immediately rejoins rollout router!

  Rebuild Transfer Group (NCCL Group #2):
    3. trainer_engine.shutdown() aborts broken Group #1 on Trainer
    4. trainer_init(..., fresh master_port) aborts Replica A's old comm & forms Group #2:
       Trainer (rank 0) ══(NCCL broadcast v3)══► Replica A (ranks 1..2) + Replica B' (ranks 3..4)
```

## End-to-End Recovery Recipe

### 1. Launch independent rollout replicas

Enable `VLLM_SERVER_DEV_MODE=1` (required for HTTP RL control endpoints), `--load-format modelexpress`, and `--weight-transfer-config '{"backend": "nccl"}'`. Pin `MX_MODEL_REVISION` across all replicas in the fleet (see [Peer-to-Peer Weight Loading](../features/peer_weight_loading.md#configuration-and-operational-notes) for port isolation when colocating multiple replicas on one host):

```bash
# Replica A (host 10.0.0.1, TP=2)
export VLLM_SERVER_DEV_MODE=1
export MX_SERVER_ADDRESS="10.0.0.10:8001"
export MX_MODEL_REVISION="rl-fleet"

vllm serve Qwen/Qwen3-8B \
    --tensor-parallel-size 2 \
    --load-format modelexpress \
    --weight-transfer-config '{"backend": "nccl"}' \
    --port 8000
```

### 2. Respawn a crashed replica from a live peer and align `weight_version`

When Replica B fails health checks, drain it from your rollout router and respawn it (in place or on a standby node) with `MX_LOAD_STRATEGY_CHAIN=INFERENCE`:

```bash
# Recovered Replica B' (host 10.0.0.2, TP=2)
export VLLM_SERVER_DEV_MODE=1
export MX_SERVER_ADDRESS="10.0.0.10:8001"
export MX_MODEL_REVISION="rl-fleet"
export MX_LOAD_STRATEGY_CHAIN="INFERENCE"

vllm serve Qwen/Qwen3-8B \
    --tensor-parallel-size 2 \
    --load-format modelexpress \
    --weight-transfer-config '{"backend": "nccl"}' \
    --port 8000
```

Once `GET /health` returns `200`, Replica B' already holds the donor's live GPU weights (for example, `"v2"`), while `GET /weight_info` initially reports `"default"` (`null`). Stamp the current version and optionally verify shard digests against Replica A via [Weight Checker](weight_updates/weight_checker.md) before re-attaching Replica B' to the rollout router — **no need to wait for the next training step**:

```bash
curl -X POST http://10.0.0.2:8000/update_weight_version \
    -H "Content-Type: application/json" \
    -d '{"new_version": "v2"}'
```

### 3. Abort the broken NCCL group and re-initialize across active replicas

Because each independent replica runs with its own `data_parallel_index = 0`, assign disjoint `rank_offset` slices (`1`, `1 + tp * pp`, ...) to each replica when forming or rebuilding a shared NCCL transfer group.

Calling `shutdown()` on the old `NCCLTrainerWeightTransferEngine` aborts the trainer's broken communicator via `ncclCommAbort` (with a background timeout guard so it will not hang on dead peers). Calling `trainer_init` on a **fresh `master_port`** automatically destroys each surviving replica's stale communicator before forming the new group:

```python
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
import requests

from vllm.distributed.weight_transfer import ModuleSource
from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient
from vllm.distributed.weight_transfer.nccl_engine import (
    NCCLTrainerInitInfo,
    NCCLTrainerWeightTransferEngine,
)


@dataclass
class ReplicaSpec:
    url: str
    world_size: int  # tp_size * pp_size for this replica


class MultiReplicaHTTPClient:
    """Fan out weight-transfer RPCs across independent HTTP replicas with disjoint rank_offset."""

    def __init__(self, replicas: list[ReplicaSpec]) -> None:
        self.replicas = replicas
        self.clients = [HTTPVLLMWeightSyncClient(r.url) for r in replicas]

    def _fanout(self, fn) -> list[Any]:
        with ThreadPoolExecutor(max_workers=len(self.clients)) as pool:
            futures = [pool.submit(fn, i, c) for i, c in enumerate(self.clients)]
            return [f.result() for f in futures]

    def pause_all(self) -> None:
        self._fanout(
            lambda i, c: requests.post(
                f"{c.base_url}/pause",
                params={"mode": "keep", "clear_cache": "false"},
                timeout=60,
            ).raise_for_status()
        )

    def resume_all(self) -> None:
        self._fanout(
            lambda i, c: requests.post(f"{c.base_url}/resume", timeout=60).raise_for_status()
        )

    def set_version_all(self, version: str) -> None:
        self._fanout(
            lambda i, c: requests.post(
                f"{c.base_url}/update_weight_version",
                json={"new_version": version},
                timeout=10,
            ).raise_for_status()
        )

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        offset = int(init_info.get("rank_offset", 1))
        offsets = []
        for r in self.replicas:
            offsets.append(offset)
            offset += r.world_size

        def _init_one(i: int, client: HTTPVLLMWeightSyncClient) -> None:
            payload = {**init_info, "rank_offset": offsets[i]}
            client.init_weight_transfer_engine(payload)

        self._fanout(_init_one)

    def start_weight_update(self) -> None:
        self._fanout(lambda i, c: c.start_weight_update())

    def update_weights(self, update_info: Any) -> None:
        self._fanout(lambda i, c: c.update_weights(update_info))

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        self._fanout(lambda i, c: c.finish_weight_update(weight_version))


# --- Initial group (Trainer rank 0 + Replica A ranks 1,2 + Replica B ranks 3,4) ---
replicas = [
    ReplicaSpec("http://10.0.0.1:8000", world_size=2),
    ReplicaSpec("http://10.0.0.2:8000", world_size=2),
]
client = MultiReplicaHTTPClient(replicas)
trainer_engine = NCCLTrainerWeightTransferEngine.trainer_init(
    init_info=NCCLTrainerInitInfo(
        master_address="10.0.0.1",
        master_port=29500,
        world_size=1 + sum(r.world_size for r in replicas),
        packed=True,
    ),
    client=client,
    source=ModuleSource(trainer_model),
)

# --- After Replica B crashes, restarts via ModelExpress P2P at "v2", and stamps /update_weight_version ---
# 1. Tear down the broken trainer communicator (runs ncclCommAbort).
trainer_engine.shutdown()

# 2. Rebuild the NCCL group on a fresh master_port across surviving Replica A + recovered Replica B'.
#    Replica A automatically aborts its previous communicator inside init_weight_transfer_engine.
rebuilt_replicas = [
    ReplicaSpec("http://10.0.0.1:8000", world_size=2),
    ReplicaSpec("http://10.0.0.2:8000", world_size=2),  # or replacement host URL
]
client = MultiReplicaHTTPClient(rebuilt_replicas)
trainer_engine = NCCLTrainerWeightTransferEngine.trainer_init(
    init_info=NCCLTrainerInitInfo(
        master_address="10.0.0.1",
        master_port=29501,  # use a fresh port to avoid TCPStore TIME_WAIT collisions
        world_size=1 + sum(r.world_size for r in rebuilt_replicas),
        packed=True,
    ),
    client=client,
    source=ModuleSource(trainer_model),
)

# 3. Broadcast "v3" across the rebuilt group.
client.pause_all()
try:
    trainer_engine.send_weights()
    client.set_version_all("v3")
finally:
    client.resume_all()
```

## Important Caveats

1. **Donor read-write fencing**: When using standalone `{"backend": "nccl"}`, `NCCLWeightTransferEngine` mutates weights in place without withdrawing the donor's NIXL metadata from `modelexpress-server`. Do **not** broadcast a new weight update (`send_weights`) to a donor replica while a recovering replica is actively pulling weights from it, or the recovering replica may read a mix of old and new tensors.
    - **Synchronous / step-barrier RL**: Naturally safe as long as the orchestrator waits for the recovering replica's startup pull to finish before rebuilding the NCCL group and broadcasting the next step.
    - **Asynchronous RL**: Gate weight updates on the chosen donor replica until the recovering replica's `/health` becomes ready (or use a weight-transfer backend that drains active ModelExpress readers around updates, such as [ModelExpress](weight_updates/engines/modelexpress.md) or [Connex](weight_updates/engines/connex.md)).
2. **In-place reload is required**: Keep `VLLM_RELOAD_MODE=auto` (default) or `direct`. Forcing `VLLM_RELOAD_MODE=layerwise` reallocates parameter buffers during updates, invalidating the GPU memory addresses registered with NIXL at startup.
3. **Bootstrap donor registration**: At least the initial donor replica must boot with `--load-format modelexpress` so its GPU tensor pointers are registered with NIXL; replicas started with `--load-format dummy` do not register as ModelExpress P2P donors.
