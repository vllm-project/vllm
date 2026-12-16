# Rollout Fault Tolerance and Replica Recovery

In large-scale reinforcement learning (RL), running rollout generation across **independent vLLM replicas** isolates failures: if one replica crashes (worker `SIGKILL`, CUDA error, or node preemption), healthy replicas keep serving rollout requests without interruption.

Recovering a failed rollout replica builds on [Peer-to-Peer Weight Loading](../features/peer_weight_loading.md) (`--load-format modelexpress` with `MX_LOAD_STRATEGY_CHAIN=RDMA_ONLY`, requiring ModelExpress commit `79fdf11251660bfea4fb4127ca01edbb63a01f53` or newer from `ai-dynamo/modelexpress#1068`; not in PyPI `0.8.0`) and adds RL-specific verification, `weight_version` stamping, and stateful transfer-group re-initialization (such as [NCCL](weight_updates/engines/nccl.md)).

## Why `--load-format modelexpress` Composes with Native `nccl` Updates

When rollout replicas start with `VLLM_RELOAD_MODE=direct`, `--load-format modelexpress`, and `--weight-transfer-config '{"backend": "nccl"}'`:

1. At startup, `ModelExpressModelLoader` registers each worker's GPU parameter tensor addresses with NIXL (RDMA/NVLink) and publishes them to `modelexpress-server`.
2. Setting `VLLM_RELOAD_MODE=direct` enforces [Direct Weight Reload](weight_updates/direct_reload.md), mutating weights **in place** inside their existing GPU allocations and failing fast if a configuration cannot reload in place (unlike `VLLM_RELOAD_MODE=auto`, which logs and silently falls back to `layerwise` buffer reallocation, invalidating NIXL-registered addresses). Both captured CUDA graphs and NIXL RDMA pointers remain valid and expose the latest committed weights (`v_k`).
3. When a crashed replica restarts with `--load-format modelexpress` and `MX_LOAD_STRATEGY_CHAIN=RDMA_ONLY`, each `TP`/`PP`/`EP` worker pulls the live `v_k` shards directly from a fenced peer's GPU memory — failing fast if no peer matches instead of silently falling back to stale `v_0` disk weights.

```text
  Steady State (NCCL Group #1):
    Trainer (rank 0) ══(NCCL broadcast v1, v2)══► Replica A (ranks 1..2) + Replica B (ranks 3..4)
                                                       │
  Fault & Fenced Peer Catch-Up (Replica B crashes during rollout, outside send_weights):
    Replica B' (MX_LOAD_STRATEGY_CHAIN=RDMA_ONLY) ◄────┘  (All eligible donors fenced at v2)
      1. NIXL RDMA pulls live v2 shards directly from Replica A's GPUs (no disk fallback)
      2. POST /weight_checker {"action": "compare", ...} -> require "match": true
      3. POST /update_weight_version {"new_version": "v2"}

  Rebuild Transfer Group (NCCL Group #2):
      4. trainer_engine.shutdown() aborts broken Group #1 on Trainer
      5. trainer_init(..., fresh master_port) aborts Replica A's old comm & forms Group #2:
         Trainer (rank 0) ══(NCCL broadcast v3)══► Replica A (ranks 1..2) + Replica B' (ranks 3..4)
```

## End-to-End Recovery Recipe

### 1. Launch independent rollout replicas

Enable `VLLM_SERVER_DEV_MODE=1` (required for HTTP RL control endpoints), `VLLM_RELOAD_MODE=direct` (so unsupported in-place reload configurations fail at startup/update rather than silently reallocating NIXL-registered buffers), `--load-format modelexpress`, and `--weight-transfer-config '{"backend": "nccl"}'`. Pin `MX_MODEL_REVISION` across all replicas in the fleet (see [Peer-to-Peer Weight Loading](../features/peer_weight_loading.md#configuration-and-operational-notes) for port isolation and authentication):

```bash
# Replica A (host 10.0.0.1, TP=2)
export VLLM_SERVER_DEV_MODE=1
export VLLM_RELOAD_MODE=direct
export MX_SERVER_ADDRESS="10.0.0.10:8001"
export MX_MODEL_REVISION="rl-fleet"

vllm serve Qwen/Qwen3-8B \
    --tensor-parallel-size 2 \
    --load-format modelexpress \
    --weight-transfer-config '{"backend": "nccl"}' \
    --port 8000
```

### 2. Fence eligible donors, respawn with `RDMA_ONLY`, and verify digests before stamping

!!! important "Prerequisite: Fleet-wide donor fencing"
    Each recovering `TP`/`PP`/`EP` rank selects its donor independently, and static `MX_MODEL_REVISION="rl-fleet"` matches **any** published donor regardless of which training step it holds. Before spawning Replica B' — and until both its startup pull and `/weight_checker` verification complete — **every eligible donor in the fleet must hold the same committed weight version (for example, `"v2"`) and no weight updates may run on any eligible donor**. Otherwise, two ranks can pull shards from different versions, or read tensors mid-mutation.
    *(If Replica B crashed **mid-`send_weights`**, surviving replicas hold partially written weights and cannot serve as clean donors; skip straight to [Mid-`send_weights` failure recovery](#handling-failures-during-send_weights) below.)*

Drain the crashed Replica B from your rollout router and respawn it with `MX_LOAD_STRATEGY_CHAIN="RDMA_ONLY"` (never rely on the default `INFERENCE` chain here: on a peer miss, `INFERENCE` loads stale `v0` weights from disk, `/health` still returns `200`, stamping `"v2"` mislabels `v0`, and `B'` republishes `v0` under `"rl-fleet"` as a poisoned donor):

```bash
# Replacement Replica B' (host 10.0.0.2, TP=2)
export VLLM_SERVER_DEV_MODE=1
export VLLM_RELOAD_MODE=direct
export MX_SERVER_ADDRESS="10.0.0.10:8001"
export MX_MODEL_REVISION="rl-fleet"
export MX_LOAD_STRATEGY_CHAIN="RDMA_ONLY"

vllm serve Qwen/Qwen3-8B \
    --tensor-parallel-size 2 \
    --load-format modelexpress \
    --weight-transfer-config '{"backend": "nccl"}' \
    --port 8000
```

Once `GET /health` returns `200`, `GET /weight_info` on Replica B' initially reports `"default"` (`null`). **Before** stamping the version or routing traffic, compare per-rank SHA-256 parameter digests against a healthy donor via [Weight Checker](weight_updates/weight_checker.md) and assert `"match": true` (`/weight_checker` returns HTTP `200` even when `"match": false`):

```python
import requests

donor_url = "http://10.0.0.1:8000"
recovered_url = "http://10.0.0.2:8000"

baseline = requests.post(
    f"{donor_url}/weight_checker",
    json={"action": "checksum"},
    timeout=30,
).json()["checksums"]

check = requests.post(
    f"{recovered_url}/weight_checker",
    json={"action": "compare", "baseline": baseline},
    timeout=30,
)
check.raise_for_status()
result = check.json()
if not result["match"]:
    raise RuntimeError(f"Recovered replica weight mismatch: {result['mismatches'][:5]}")

requests.post(
    f"{recovered_url}/update_weight_version",
    json={"new_version": "v2"},
    timeout=10,
).raise_for_status()
```

!!! note "When early routing at `v2` is safe"
    Attaching Replica B' to the rollout router immediately after stamping `"v2"` is safe **only if the next weight update (`"v3"`) waits for Replica B' to join the rebuilt transfer group in Step 3**, so all routed replicas advance to `"v3"` together. If other replicas could advance to `"v3"` first, keep Replica B' out of the router until Step 3 completes.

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

    def pause_all(self, mode: str = "keep") -> None:
        self._fanout(
            lambda i, c: requests.post(
                f"{c.base_url}/pause",
                params={"mode": mode},
                timeout=60,
            ).raise_for_status()
        )

    def resume_all(self) -> None:
        self._fanout(
            lambda i, c: requests.post(f"{c.base_url}/resume", timeout=60).raise_for_status()
        )

    def verify_all(self) -> None:
        baseline = requests.post(
            f"{self.clients[0].base_url}/weight_checker",
            json={"action": "checksum"},
            timeout=30,
        ).json()["checksums"]

        def _check(i: int, client: HTTPVLLMWeightSyncClient) -> None:
            if i == 0:
                return
            resp = requests.post(
                f"{client.base_url}/weight_checker",
                json={"action": "compare", "baseline": baseline},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            if not data["match"]:
                raise RuntimeError(
                    f"{client.base_url} weight mismatch: {data['mismatches'][:5]}"
                )

        self._fanout(_check)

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

# --- After Replica B crashes, restarts via RDMA_ONLY at "v2", verifies match=True, and stamps "v2" ---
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
#    NOTE: Resume ONLY after send_weights() and verification succeed. Never use
#    `finally: client.resume_all()`, which would expose half-written survivors on failure!
client.pause_all(mode="keep")
trainer_engine.send_weights()
client.verify_all()
client.set_version_all("v3")
client.resume_all()
```

!!! note "In-flight requests under `pause(mode=\"keep\")`"
    With `mode="keep"`, rollout requests already in flight when `/pause` runs stay frozen in the scheduler queue and finish generating under the new weights after `/resume` (spanning the version change). Use `mode="wait"` (drain in-flight requests before updating) or `mode="abort"` if every rollout sequence must execute strictly under a single weight version.

### Handling Failures During `send_weights`

If a replica dies **while `send_weights()` is in progress**, surviving replicas may already have partially overwritten `v3` tensors in place while `/weight_info` still reports `"v2"`. Resuming them would serve corrupted weights under `"v2"`, and using them as Step 2 P2P donors would propagate torn tensors. Recover via roll-forward instead:

1. **Stay paused**: Do **not** call `/resume` on the surviving replicas, and drain the dead replica from the router.
2. **Rebuild**: Respawn the replacement replica with `--load-format modelexpress` (keeping it unrouted and paused — `--load-format modelexpress` registers its GPU tensor pointers as a future donor, and any torn bytes pulled before the resend are never served), call `trainer_engine.shutdown()`, and run `trainer_init` on a fresh `master_port` across the paused survivors and the replacement.
3. **Resend**: Re-run `trainer_engine.send_weights()` for `"v3"` so every survivor and the replacement overwrite their GPU tensors cleanly in place with the complete `"v3"` broadcast.
4. **Verify and resume**: Confirm `match: true` across replicas via `/weight_checker`, stamp `"v3"` via `/update_weight_version`, call `resume_all()`, and re-attach the replacement to the router.

## Additional Operational Caveats

1. **Asynchronous RL donor fencing**: In asynchronous RL where updates are not naturally serialized by a global step barrier, fence **every** eligible donor matching `MX_MODEL_REVISION` at a single committed version for the entire duration of a replacement replica's `RDMA_ONLY` pull and `/weight_checker` check (or manage runtime updates through the [ModelExpress](weight_updates/engines/modelexpress.md) weight-transfer backend, which tracks immutable version IDs and drains active ModelExpress readers before mutating donor tensors).
2. **Enforce `VLLM_RELOAD_MODE=direct`**: Always export `VLLM_RELOAD_MODE=direct` on donors rather than leaving `VLLM_RELOAD_MODE=auto`, so any model or quantization layout that cannot reload in place fails immediately instead of silently switching to `layerwise` reload and invalidating NIXL-registered GPU pointers.
3. **Bootstrap donor registration**: At least the initial donor replica must boot with `--load-format modelexpress` so its GPU tensor pointers are registered with NIXL; replicas started with `--load-format dummy` do not register as ModelExpress P2P donors.
