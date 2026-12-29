# Deploying vLLM with Ray on SLURM

Academic and on-premise HPC clusters usually allocate nodes through SLURM and
do not allow compute nodes to reach the public internet. This guide shows one
way to run a multi-node vLLM deployment on such a cluster with Ray: SLURM
allocates the nodes, Ray provides the process mesh, and vLLM uses the Ray
distributed executor.

The example below is a starting point. Adapt partition names, GPU counts,
interfaces, and paths to your site policy.

## Prerequisites

- The same vLLM, PyTorch, CUDA, and Ray installation on every node. A shared
  virtual environment or a shared container image works well.
- Model weights and tokenizer files available on a shared filesystem (for
  example, `/shared/models/...`). Compute nodes do not need Hugging Face Hub
  access.
- A network interface that is routable between the allocated nodes. Know its
  name (`ib0`, `ens1f0`, ...) before starting Ray.
- Ray ports allowed between nodes: the Ray GCS port (6379 by default), the
  dashboard port if enabled (8265), and the object-manager/worker ports Ray
  chooses. On managed clusters, it is usually easier to request that the job's
  nodes can talk to each other on all ports than to enumerate them.

## Offline settings

Set these before starting vLLM so the engine never tries to download weights:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
```

Point `--model` at the shared checkpoint directory. If the tokenizer or
processor is a separate download, stage it next to the checkpoint and pass the
same path.

## Example SLURM batch script

The script starts one Ray head on the first allocated node, joins the remaining
nodes, and then launches `vllm serve` on the head node. Adjust `--gres`,
`--cpus-per-task`, the partition, and the GPU count.

```bash
#!/bin/bash
#SBATCH --job-name=vllm-ray
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --time=04:00:00
#SBATCH --output=vllm-ray-%j.log

set -euo pipefail

GPUS_PER_NODE=4
RAY_PORT=6379
MODEL_PATH=/shared/models/Qwen3-8B
SERVED_NAME=qwen3-8b

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1

HEAD_NODE=$(scontrol show hostname "$SLURM_NODELIST" | head -n 1)
HEAD_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address)
export VLLM_HOST_IP="$HEAD_IP"

# NCCL/Gloo traffic must use the cluster fabric, not a management interface.
# Check the interface name on your nodes and uncomment/adapt:
# export NCCL_SOCKET_IFNAME=ib0
# export GLOO_SOCKET_IFNAME=ib0

# Start the Ray head.
srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" \
  ray start --head \
    --port="$RAY_PORT" \
    --node-ip-address="$HEAD_IP" \
    --num-gpus="$GPUS_PER_NODE" \
    --include-dashboard=false \
    --block &
HEAD_PID=$!

# Give the head time to open its ports.
sleep 20

# Start one Ray worker per remaining node.
for node in $(scontrol show hostname "$SLURM_NODELIST" | tail -n +2); do
  srun --nodes=1 --ntasks=1 -w "$node" \
    ray start --address="$HEAD_IP:$RAY_PORT" \
      --num-gpus="$GPUS_PER_NODE" \
      --block &
done

sleep 20
ray status --address="$HEAD_IP:$RAY_PORT"

# Serve with the Ray executor. Two nodes with four GPUs each give TP=8.
# Without --overlap, Slurm waits for the Ray head step to exit.
srun --overlap --nodes=1 --ntasks=1 -w "$HEAD_NODE" \
  vllm serve "$MODEL_PATH" \
    --served-model-name "$SERVED_NAME" \
    --tensor-parallel-size 8 \
    --distributed-executor-backend ray \
    --host 0.0.0.0 \
    --port 8000

# SLURM terminates the remaining srun/ray processes when the job ends.
wait "$HEAD_PID" || true
```

Submit it with:

```bash
sbatch run_vllm.sbatch
```

For a single node, remove the worker loop, keep `--nodes=1`, and set
`--tensor-parallel-size` to the number of GPUs on that node.

## Choosing the parallelism

- `--tensor-parallel-size` must divide the total number of GPUs visible to the
  Ray cluster (here `2 * 4 = 8`).
- For models that do not fit on one node, multi-node tensor parallelism works,
  but it needs a low-latency fabric (InfiniBand or NVLink across nodes).
- If the model fits on one node, prefer one node per vLLM instance and use
  data parallelism or a fronting router for scale-out; multi-node TP has more
  communication overhead.
- `--distributed-executor-backend ray` selects Ray for this example.
  vLLM also supports multi-node inference with the
  [`mp` backend](../serving/parallelism_scaling.md#running-vllm-with-multiprocessing).

## Networking checklist

1. `srun ... hostname --ip-address` must return the address other nodes can
   reach. If it returns `127.0.1.1` or a management address, pass the correct
   address explicitly with `--node-ip-address` and set `VLLM_HOST_IP`.
2. Set `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` to the fabric interface.
   Without them, NCCL may pick a slow or unreachable management NIC.
3. Keep the Ray head address stable for the lifetime of the job. Do not rely
   on hostnames that only resolve inside a login node.
4. If the cluster blocks inter-node ports, ask for a rule that allows all
   traffic between the nodes in the same SLURM job.

## Verifying and troubleshooting

Inside the job, on the head node:

```bash
ray status --address="$HEAD_IP:6379"
ray list nodes --address="$HEAD_IP:6379"
```

`ray status` should show every allocated node with the expected GPU count. If a
worker is missing, check that `ray start` on that node can reach
`$HEAD_IP:$RAY_PORT`; a firewall or a wrong interface is the usual cause.

Ray writes logs under `/tmp/ray/session_*` by default. For a stuck worker:

```bash
ray logs --address="$HEAD_IP:6379" --node-ip-address=<worker-ip> raylet
```

If vLLM starts but NCCL hangs during the first collective, check the interface
variables and try a small `--tensor-parallel-size` on one node first. If the
engine cannot see the model, verify that the shared filesystem is mounted on
every node and that `HF_HUB_OFFLINE=1` is set on all of them.

## Notes

- Do not start Ray inside the vLLM process; start it first and pass the
  cluster address, as shown above.
- Bind the OpenAI server to `0.0.0.0` only if the cluster network is trusted,
  or put it behind the site's authenticated gateway.
- This guide assumes a homogenous GPU allocation. Mixed GPU types across nodes
  are not supported by tensor parallelism.
