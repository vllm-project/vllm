# Troubleshooting distributed deployments

For general troubleshooting, see [Troubleshooting](../usage/troubleshooting.md).

## Before you debug: a five-minute checklist

Most multi-node failures come from the cluster environment rather than the
model. Before changing vLLM flags, confirm the following on every node:

1. **Same software everywhere.** All nodes run the same vLLM version (or the
   same container image) and compatible GPU drivers. Mixed versions can fail
   in ways that look like networking problems.
2. **Ray sees every node and GPU.** Run `ray status` and check that all nodes
   are alive and that the total GPU count matches your hardware. If a node is
   missing, fix cluster membership before starting vLLM.
3. **One unambiguous IP per node.** On machines with multiple network
   interfaces, set `VLLM_HOST_IP` to the address other nodes should use to
   reach that node (a different value on each node), so vLLM and Ray agree on
   the node's identity.
4. **The network interface is the one you think it is.** If inter-node
   traffic should use a specific interface, set `NCCL_SOCKET_IFNAME` to that
   interface name (for example `eth0`) when creating the cluster, so the
   setting propagates to all nodes.
5. **GPUs are visible where you expect.** Check `nvidia-smi` on each node and
   confirm no other process is holding the GPUs vLLM is about to claim.

If all five hold and startup still fails, the sections below cover the most
common remaining causes.

## Verify inter-node GPU communication

After you start the Ray cluster, verify GPU-to-GPU communication across nodes. Proper configuration can be non-trivial. For more information, see [troubleshooting script](../usage/troubleshooting.md#incorrect-hardwaredriver). If you need additional environment variables for communication configuration, append them to [examples/ray_serving/run_cluster.sh](../../examples/ray_serving/run_cluster.sh), for example `-e NCCL_SOCKET_IFNAME=eth0`. Setting environment variables during cluster creation is recommended because the variables propagate to all nodes. In contrast, setting environment variables in the shell affects only the local node. For more information, see <https://github.com/vllm-project/vllm/issues/6803>.

### When communication hangs or times out

A hang during startup — workers start, then nothing progresses — usually
means the nodes cannot reach each other on the interface collective
communication picked. To narrow it down:

- Re-run with `NCCL_DEBUG=INFO` set at cluster creation. The log shows which
  interface and transport (for example socket vs. RDMA) each rank selected;
  if ranks on different nodes select different interfaces, pin
  `NCCL_SOCKET_IFNAME` as described above.
- Confirm basic reachability between nodes on the chosen interface (for
  example with `ping`) and that no firewall rules block traffic between the
  nodes on that network.
- If you intended to use RDMA/GPUDirect, verify the hardware path is actually
  being used in the `NCCL_DEBUG` output; a silent fallback to sockets works
  but is much slower, and a misconfigured RDMA setup can hang instead of
  falling back. See [Optimizing network communication for tensor
  parallelism](parallelism_scaling.md#optimizing-network-communication-for-tensor-parallelism).

## No available node types can fulfill resource request

The error message `Error: No available node types can fulfill resource request` can appear even when the cluster has enough GPUs. The issue often occurs when nodes have multiple IP addresses and vLLM can't select the correct one. Ensure that vLLM and Ray use the same IP address by setting `VLLM_HOST_IP` in [examples/ray_serving/run_cluster.sh](../../examples/ray_serving/run_cluster.sh) (with a different value on each node). Use `ray status` and `ray list nodes` to verify the chosen IP address. For more information, see <https://github.com/vllm-project/vllm/issues/7815>.

## Ray observability

Debugging a distributed system can be challenging due to the large scale and complexity. Ray provides a suite of tools to help monitor, debug, and optimize Ray applications and clusters. For more information about Ray observability, visit the [official Ray observability docs](https://docs.ray.io/en/latest/ray-observability/index.html). For more information about debugging Ray applications, visit the [Ray Debugging Guide](https://docs.ray.io/en/latest/ray-observability/user-guides/debug-apps/index.html). For information about troubleshooting Kubernetes clusters, see the
[official KubeRay troubleshooting guide](https://docs.ray.io/en/latest/serve/advanced-guides/multi-node-gpu-troubleshooting.html).
