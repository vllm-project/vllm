# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded-RDT weight sync to TWO inference deployments, on four GPUs of one
node: 2 FSDP2 trainer ranks -> 2 vLLM servers of one worker each.

The fleet is what `workers_per_replica` describes: independent deployments
whose worker j all hold the same weights. The trainer drives them as one
fleet (`FleetClient`): each gets the same init info but for its
`replica_rank`, and all of them run `update_weights` side by side.

`RDT_RETRANSMIT=two_waves` turns inference re-transmit on: the first half of
the deployments pull from the trainer and the second half pull from the
first, worker j from worker j. The deployments must then run their updates
at the same time, since a worker of the first wave keeps each bucket for the
worker that pulls it. Unset, every deployment pulls from the trainer.

The model is built, never loaded, as in `rlhf_sharded_rdt_small_ep.py`; see
there for why the trainer publishes checkpoint names.

What it checks (a smoke test, not a numerical equivalence check):
  - generation CHANGES on every deployment after the first sync;
  - generation is UNCHANGED by a second sync;
  - the deployments generate the SAME text after each sync, so the weights a
    deployment pulled from another one arrived intact.

Run:
    python examples/rl/rlhf_sharded_rdt_deployments.py
    RDT_RETRANSMIT=two_waves python examples/rl/rlhf_sharded_rdt_deployments.py

Needs 4 GPUs on one node; set `RDT_MODEL` to a tiny MoE on small GPUs.
"""

import os
import sys
import time

import ray
import torch
import torch.distributed as dist
from ray.util.placement_group import placement_group, placement_group_table
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from rdt_vllm_serve import (
    FleetClient,
    http_generate,
    launch_vllm_serve,
    shutdown_server,
    wait_for_server,
)
from rdt_weight_source import CheckpointNameSource
from torch.distributed.fsdp import fully_shard
from transformers import AutoConfig, AutoModelForCausalLM

from vllm.distributed.weight_transfer import WeightTransferTrainerFactory
from vllm.distributed.weight_transfer.sharded_rdt_trainer import (
    ShardedRDTTrainerInitInfo,
)
from vllm.utils.network_utils import get_open_port

# Weights are built, never loaded, so this costs a config fetch -- but every rank
# materializes the model before sharding, so the default wants a 40 GiB card.
MODEL_NAME = os.environ.get("RDT_MODEL", "Qwen/Qwen1.5-MoE-A2.7B")
RAY_NAMESPACE = "sharded_rdt_deployments_example"
VLLM_PORT = int(os.environ.get("RDT_VLLM_PORT", "8100"))
RETRANSMIT = os.environ.get("RDT_RETRANSMIT", "")
BUFFER_BYTES = int(os.environ.get("RDT_BUFFER_BYTES", str(1 << 30)))
NUM_BUFFERS = int(os.environ.get("RDT_NUM_BUFFERS", "2"))

FSDP_WORLD_SIZE = 2
NUM_DEPLOYMENTS = 2
WORKERS_PER_DEPLOYMENT = 1
VLLM_ENDPOINTS = [f"http://127.0.0.1:{VLLM_PORT + i}" for i in range(NUM_DEPLOYMENTS)]

PROMPTS = ["The capital of France is", "The future of AI is"]


@ray.remote(num_gpus=1)
class FSDPTrainWorker:
    """One FSDP2 rank per GPU. Identical to the 8-GPU example's worker: the
    sharded-RDT engine owns the NIXL serve surface, so this stays a plain Ray
    actor with no producer mixin."""

    def __init__(self, model_name, rank, world_size, master_addr, master_port):
        self.rank = rank
        self.engine = None
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = str(master_port)
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        torch.accelerator.set_device_index(0)

        # Same seed on every rank, so the shards compose into ONE model rather
        # than a blend of independent inits -- the second sync's stability check
        # is only meaningful against coherent weights.
        torch.manual_seed(0)
        config = AutoConfig.from_pretrained(model_name)
        with torch.device("cuda"):
            model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
        for layer in model.model.layers:
            fully_shard(layer)
        fully_shard(model)
        self.model = model

    def get_rank(self):
        return self.rank

    def setup_engine(
        self, endpoints: list[str], buffer_bytes: int, num_buffers: int, retransmit: str
    ):
        self.engine = WeightTransferTrainerFactory.trainer_init(
            ShardedRDTTrainerInitInfo(
                rank=self.rank,
                num_consumers=len(endpoints) * WORKERS_PER_DEPLOYMENT,
                workers_per_replica=WORKERS_PER_DEPLOYMENT,
                trainer_actor_namespace=RAY_NAMESPACE,
                buffer_bytes=buffer_bytes,
                num_buffers=num_buffers,
                retransmit=retransmit,
            ),
            client=FleetClient(endpoints),
            source=CheckpointNameSource(self.model),
        )

    def sync_weights(self):
        self.engine.send_weights()


def main():
    # Ship a minimal working_dir (this example dir) so Ray actors do NOT inherit
    # a workspace snapshot that shadows the editable vLLM install.
    runtime_env: dict[str, object] = {
        "py_executable": sys.executable,
        "working_dir": os.path.dirname(os.path.abspath(__file__)),
    }
    forwarded = {
        k: os.environ[k]
        for k in (
            "NCCL_CUMEM_ENABLE",
            "VLLM_NCCL_SO_PATH",
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
        )
        if k in os.environ
    }
    if forwarded:
        runtime_env["env_vars"] = forwarded
    if not ray.is_initialized():
        try:
            ray.init(address="auto", runtime_env=runtime_env, namespace=RAY_NAMESPACE)
        except (ConnectionError, RuntimeError):
            # No cluster to join (a bare CI runner): start one on this node.
            # `launch_vllm_serve` hands the child this cluster's address, which
            # it needs -- vLLM's ray DP backend would otherwise start its own.
            ray.init(runtime_env=runtime_env, namespace=RAY_NAMESPACE)

    print(
        f"[init] model {MODEL_NAME}, {FSDP_WORLD_SIZE} trainer GPUs + "
        f"{NUM_DEPLOYMENTS} deployments of {WORKERS_PER_DEPLOYMENT} GPU, "
        f"buffer_bytes={BUFFER_BYTES}, num_buffers={NUM_BUFFERS}, "
        f"retransmit={RETRANSMIT or 'off'}"
    )

    # Reserve the trainer's GPUs BEFORE launching the servers, so the servers'
    # workers take the node's remaining two. STRICT_PACK keeps the trainer's
    # all-gathers on one node's NVLink -- here that is the only node anyway.
    trainer_pg = placement_group(
        [{"GPU": 1, "CPU": 1}] * FSDP_WORLD_SIZE, strategy="STRICT_PACK"
    )
    ray.get(trainer_pg.ready())
    pg_node_id = next(
        iter(placement_group_table(trainer_pg)["bundles_to_node_id"].values())
    )
    master_addr = next(
        n["NodeManagerAddress"] for n in ray.nodes() if n["NodeID"] == pg_node_id
    )

    @ray.remote(
        num_cpus=0,
        scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=trainer_pg
        ),
    )
    def _free_port():
        return get_open_port()

    master_port = ray.get(_free_port.remote())

    workers = [
        FSDPTrainWorker.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=trainer_pg, placement_group_bundle_index=rank
            ),
        ).remote(MODEL_NAME, rank, FSDP_WORLD_SIZE, master_addr, master_port)
        for rank in range(FSDP_WORLD_SIZE)
    ]
    ray.get([w.get_rank.remote() for w in workers])
    print(f"[init] {FSDP_WORLD_SIZE} FSDP trainer workers ready (seeded weights).")

    servers = [
        launch_vllm_serve(
            MODEL_NAME,
            port=VLLM_PORT + i,
            extra_args=["--max-model-len", "2048", "--max-num-seqs", "8"],
        )
        for i in range(NUM_DEPLOYMENTS)
    ]

    def generate() -> list[list[str]]:
        return [http_generate(e, MODEL_NAME, PROMPTS) for e in VLLM_ENDPOINTS]

    def sync(label: str) -> None:
        # send_weights pauses and resumes generation around the apply.
        t0 = time.perf_counter()
        ray.get([w.sync_weights.remote() for w in workers])
        print(f"[sync] {label} took {time.perf_counter() - t0:.3f}s")

    try:
        for endpoint, server in zip(VLLM_ENDPOINTS, servers):
            wait_for_server(endpoint, server)

        before = generate()
        print("[generate] BEFORE sync (vLLM's own dummy init), per deployment:")
        for texts in before:
            print(f"  {texts!r}")

        print("[sync] building trainer engines...")
        t0 = time.perf_counter()
        ray.get(
            [
                w.setup_engine.remote(
                    VLLM_ENDPOINTS, BUFFER_BYTES, NUM_BUFFERS, RETRANSMIT
                )
                for w in workers
            ]
        )
        print(f"[sync] engine setup took {time.perf_counter() - t0:.2f}s")

        sync("iter 0")
        after = generate()
        print("[generate] AFTER sync (the trainer's weights), per deployment:")
        for texts in after:
            print(f"  {texts!r}")

        # Sync again; the same weights again, so generation must not move.
        sync("iter 1")
        again = generate()

        # Greedy decoding, so every comparison is exact.
        for i in range(NUM_DEPLOYMENTS):
            assert after[i] != before[i], (
                f"generation of deployment {i} did not change across the weight "
                f"sync, so the sync moved nothing: {before[i]!r}"
            )
            assert again[i] == after[i], (
                f"a second sync changed generation of deployment {i}: "
                f"{after[i]!r} then {again[i]!r}"
            )
        for texts in (after, again):
            assert all(t == texts[0] for t in texts), (
                f"the deployments disagree after a sync: {texts!r}"
            )
        print(
            f"[ok] retransmit={RETRANSMIT or 'off'}: weights moved on sync 0, were "
            f"stable on sync 1, and the {NUM_DEPLOYMENTS} deployments agree"
        )
    finally:
        for server in servers:
            shutdown_server(server)


if __name__ == "__main__":
    main()
