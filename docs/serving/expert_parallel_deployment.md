# Expert Parallel Deployment

vLLM supports Expert Parallelism (EP), which allows experts in Mixture-of-Experts (MoE) models to be deployed on separate GPUs, increasing locality, efficiency, and throughput overall.

EP is typically coupled with Data Parallelism (DP). While DP can be used independently of EP, EP is more efficient when used in conjunction with DP. You can read more about data parallelism [here](data_parallel_deployment.md).

## Prerequisites

Before using EP, you need to install the necessary dependencies. We are actively working on making this easier in the future:

1. **Install DeepEP**: Set up host environment following vLLM's guide for EP kernels [here](../../tools/ep_kernels).
2. **For disaggregated serving**: Install `gdrcopy` by running the [`install_gdrcopy.sh`](../../tools/install_gdrcopy.sh) script (e.g., `install_gdrcopy.sh "${GDRCOPY_OS_VERSION}" "12.8" "x64"`). You can find available OS versions [here](https://developer.download.nvidia.com/compute/redist/gdrcopy/CUDA%2012.8/).

!!! note "NCCL version (CUDA 13+)"
    The `deepep_v2` backend requires NCCL >= 2.30.4. PyTorch ships an older
    NCCL, so you must upgrade it before building or running DeepEP. See the
    [EP kernels guide](../../tools/ep_kernels) for instructions.

Builds using NCCL < 2.31 require the same NCCL version at runtime. Rebuild
DeepEP after changing that version.

### DeepEP GIN barrier patch diagnostics

`tools/ep_kernels/install_python_libraries.sh` automatically applies the GIN
barrier visibility patch to pinned DeepEP 2.1 (`a56d6156`). It reports when the patch
is already applied, warns when another DeepEP revision causes it to skip the
patch, and aborts the build if application fails. A skip warning means this
vendored fix was not applied; check that your chosen DeepEP revision contains
the equivalent ordering fixes. Use a fresh build workspace before retrying a
failed application.

### Backend Selection Guide

vLLM provides multiple communication backends for EP. Use `--all2all-backend` to select one:

| Backend | Use Case | Features | Best For |
| ------- | -------- | -------- | -------- |
| `auto` | Default | Picks `flashinfer_nvlink_one_sided` for EP without elastic EP, on any GB200/GB300/VR200 topology or on a single HGX B200/B300 node launched by vLLM (serving fits on that one node, any parallel layout), for BF16/FP16, ModelOpt NVFP4 or 128x128 block FP8 models without LoRA or a MoE-EP backend; `allgather_reducescatter` otherwise | Most deployments |
| `allgather_reducescatter` | General purpose | Standard all2all using allgather/reducescatter primitives | Works with any EP+DP configuration |
| `deepep_high_throughput` | Multi-node prefill | Grouped GEMM with continuous layout, optimized for prefill | Prefill-dominated workloads, high-throughput scenarios |
| `deepep_low_latency` | Multi-node decode | CUDA graph support, masked layout, optimized for decode | Decode-dominated workloads, low-latency scenarios |
| `mooncake_ep` | CUDA decode | Mooncake EP low-latency kernels, elastic buffers, BF16 and blockwise FP8 dispatch | Decode workloads on NVLink or RDMA |
| `flashinfer_nvlink_one_sided` | MNNVL systems, single-node NVSwitch | FlashInfer's one-sided A2A strategy over NVLink | High-throughput workloads |
| `passthrough` | Any | Internal, not accepted on the CLI: bound automatically for MoE backends that dispatch and combine themselves, so no all-to-all runs in the framework | `--moe-backend flashinfer_moe_ep_*` (FlashInfer MoE-EP megakernels) |
| `flashinfer_nvlink_two_sided` | MNNVL systems | FlashInfer's two-sided A2A strategy for multi-node NVLink | Systems with NVLink across nodes |
| `mori` | ROCm | MoRI EP: EPv2 (dispatch/combine over a CCO symmetric-memory window) where supported, otherwise EPv1 | AMD Instinct; see [MoRI EP](#mori-ep-rocm) |

### Mooncake EP

Install a Mooncake package built with EP support, including the elastic legacy
`Buffer.create_elastic()` API (Mooncake 0.3.14 or later). For CUDA 13:

```bash
uv pip install mooncake-transfer-engine-cuda13
```

Select `--all2all-backend mooncake_ep` with `--enable-expert-parallel` and
`--data-parallel-size`. The backend uses elastic buffers for both fixed-size and
elastic deployments, with native NVLink peer access within a node and IBGDA for
RDMA peers. Dispatch supports BF16 and blockwise FP8 activations. The existing
vLLM elastic EP lifecycle stages connections before activating new ranks and
reserves capacity using `--elastic-ep-max-dp-size`.

For elastic scaling, also set `--enable-elastic-ep`, `--enable-eplb`,
`--data-parallel-backend ray`, and `--elastic-ep-max-dp-size` to the largest
intended DP size. See [Elastic Expert Parallelism](online_serving/README.md#elastic-expert-parallelism-eep)
for the scaling API.

## Single Node Deployment

### Configuration

Enable EP by setting the `--enable-expert-parallel` flag. The EP size is automatically calculated as:

```text
EP_SIZE = TP_SIZE × DP_SIZE
```

Where:

- `TP_SIZE`: Tensor parallel size
- `DP_SIZE`: Data parallel size
- `EP_SIZE`: Expert parallel size (computed automatically)

### Layer Behavior with EP Enabled

When EP is enabled, different layers in MoE models behave differently:

| Layer Type | Behavior | Parallelism Used |
| ---------- | -------- | ---------------- |
| **Expert (MoE) Layers** | Sharded across all EP ranks | Expert Parallel (EP) of size `TP × DP` |
| **Attention Layers** | Behavior depends on TP size | See below |

**Attention layer parallelism:**

- **When `TP = 1`**: Attention weights are **replicated** across all DP ranks (data parallelism)
- **When `TP > 1`**: Attention weights are **sharded** using tensor parallelism across TP ranks within each DP group

For example, with `TP=2, DP=4` (8 GPUs total):

- Expert layers form an EP group of size 8, with experts distributed across all GPUs
- Attention layers use TP=2 within each of the 4 DP groups

!!! note "Key Difference from Data Parallel Deployment"
    Without `--enable-expert-parallel`, MoE layers would use tensor parallelism (forming a TP group of size `TP × DP`), similar to dense models. With EP enabled, expert layers switch to expert parallelism, which can provide better efficiency and locality for MoE models.

### Example Command

The following command serves a `DeepSeek-V3-0324` model with 1-way tensor parallel, 8-way (attention) data parallel, and 8-way expert parallel. The attention weights are replicated across all GPUs, while the expert weights are split across GPUs. It will work on a H200 (or H20) node with 8 GPUs. For H100, you can try to serve a smaller model or refer to the multi-node deployment section.

```bash
# Single node EP deployment
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --tensor-parallel-size 1 \       # Tensor parallelism across 1 GPU
    --data-parallel-size 8 \         # Data parallelism across 8 processes
    --enable-expert-parallel         # Enable expert parallelism
```

### MoRI EP (ROCm)

`--all2all-backend mori` moves MoE tokens with MoRI. It runs MoRI EPv2 (`mori.ops.dispatch_combine_v2`, which reads and writes peer GPU memory directly through a MoRI CCO symmetric-memory window) where EPv2 is supported, and MoRI EPv1 otherwise.

```bash
VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 \
VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0 \
vllm serve deepseek-ai/DeepSeek-V4-Pro \
    --tensor-parallel-size 1 \
    --data-parallel-size 8 \
    --enable-expert-parallel \
    --all2all-backend mori
```

`VLLM_MORI_EP_V2` selects the MoRI version:

| `VLLM_MORI_EP_V2` | Behavior |
| ----------------- | -------- |
| unset | EPv2, falling back to EPv1 with a warning when MoRI is older than 1.2.4, the GPU is not gfx950 or gfx1250, EP spans hosts (except on gfx1250, whose UALink team can span hosts), `MORI_ENABLE_SDMA=1`, `--moe-backend aiter_mega_moe`, the model is not BF16, or MoE activations use per-tensor FP8 |
| `1` | Always EPv2. The checks above only log a warning; startup fails if the EP ranks are not in one CCO-LSA team |
| `0` | EPv1 |

On EPv1, `mori` uses the IntraNode kernel within one node. Across nodes it uses InterNodeV1LL when the per-rank token budget (`--max-num-batched-tokens`) is at most `VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD` (default 256), and InterNodeV1 otherwise. `mori_high_throughput` and `mori_low_latency` always run EPv1 and pin the inter-node kernel to InterNodeV1 and InterNodeV1LL respectively.

Choosing a MoRI backend: use EPv2 wherever it applies, and EPv1 for deployments EPv2 does not support. EPv2 cuts its receive buffers to the rows a step can actually receive and lets AITER fused MoE write its output straight into the combine buffer, so it does less work per step than EPv1.

| Deployment | Backend |
| ---------- | ------- |
| EP within one node (or one gfx1250 UALink fabric), BF16 model, AITER fused MoE | `mori` (runs EPv2) |
| EP within one node, with experts that take activations quantized before dispatch (e.g. FP8 or INT8 Triton experts) | EPv2 rejects these experts at startup. Enable AITER fused MoE (`VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1`) so `mori` runs EPv2 with AITER experts; MoRI EPv1 (`VLLM_MORI_EP_V2=0`) also needs AITER fused MoE. To keep Triton experts without AITER, use a non-MoRI backend such as `allgather_reducescatter` |
| EP across nodes | `mori` (falls back to EPv1; picks InterNodeV1LL when the per-rank token budget is at most `VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD`, else InterNodeV1) |

Within one node, all EPv1 options run the same IntraNode kernel. To pin the inter-node kernel, set the threshold: `0` always picks InterNodeV1, and a value at least the per-rank token budget always picks InterNodeV1LL. `mori_high_throughput` and `mori_low_latency` do the same pinning but are deprecated and will be removed in a future release; use `mori` instead.

EPv2 limitations:

- All EP ranks must be in one MoRI CCO-LSA team, i.e. GPUs that can load and store each other's memory: one node, or one UALink fabric. Startup fails otherwise; there is no multi-node RDMA path yet.
- Activations are dispatched in BF16, so the model dtype must be BF16 and the experts must take unquantized inputs (AITER fused MoE, which quantizes after the all-to-all, or BF16 experts). Experts that expect activations quantized before dispatch, such as FP8 or INT8 Triton experts, are rejected at startup. Block FP8 and MXFP4 weights work; per-tensor FP8 activations (`--quantization fp8` without blocks, ModelOpt FP8) do not, since AITER cannot quantize the received rows per tensor.
- AITER shared-expert fusion is not supported: set `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0`.
- Install a MoRI build that ships `mori.ops.dispatch_combine_v2`. On NICs that limit a registered memory region to 2 GiB, the window registration fails once the dispatch arena outgrows that limit (DeepSeek-V4-Pro at EP8 already does at the default 16k batched tokens).
- Older MoRI builds leave a stale HIP error behind when the fabric-handle probe fails (e.g. on a single MI355X node), and the next PyTorch allocation raises `operation not supported`.

### FlashInfer MegaMoE on SM107

`--moe-backend flashinfer_moe_ep_cutedsl --enable-expert-parallel` runs FlashInfer's CuTeDSL MegaMoE on SM107 (compute capability 10.7, NVIDIA Rubin) GPUs for NVFP4 and MXFP4 expert checkpoints. MXFP4 weights are used as stored and run with MXFP8 activations, whatever activation scheme the checkpoint declares. ModelOpt NVFP4 and the MXFP4 experts of DeepSeek-V4.1 are validated; other checkpoints, for example compressed-tensors, have not yet been tested on SM107. It is never selected automatically.

Requirements:

- The `nvshmem4py-cu13` package (`uv pip install nvshmem4py-cu13`).
- `CUTE_DSL_ARCH=sm_107a` exported before vLLM starts.
- `NVSHMEM_SYMMETRIC_SIZE`: the backend needs about `(2 * top_k + 2) * hidden_size * max_num_batched_tokens` bytes for each distinct MoE layer shape and weight format, summed. With speculative decoding the draft model's MoE layers count separately. Set it only if the sum exceeds NVSHMEM's default heap size.

Behavior:

- For NVFP4 experts, the checkpoint's activation input scales (the layer maximum over the EP group) set the activation and FC1-output quantization. A non-finite scale, or a layer whose scales are all zero, fails at load. MXFP4 experts have no such scales.
- For DeepSeek-V4 routing (DeepSeek-V4 and V4.1 checkpoints), vLLM sets `FLASHINFER_SM107_MEGA_CHECK_ROUTES=0` unless it is already set, because that router can return non-finite scores on valid routes and a failed check stops the worker. This disables all of FlashInfer's SM107 route checks in the process (non-finite scores, expert ids out of range, duplicate ids), so a router bug is not caught on the device. Export `FLASHINFER_SM107_MEGA_CHECK_ROUTES=1` to enable them. Other models keep FlashInfer's default.
- Draft and MTP expert layers use the target's `--moe-backend` unless `--speculative-config` sets `moe_backend` and the speculative method applies it; DSpark does not, so its drafts always use the target's. For example, with DeepSeek-V4.1-Flash-NVFP4 and `--speculative-config '{"method": "dspark", ...}'`, both the target's NVFP4 experts and the draft's MXFP4 experts run on this backend.
- Use `--enable-eplb` with this backend to rebalance experts across ranks. vLLM moves the packed expert weights and passes physical expert IDs to the megakernel.
- Reloading weights (`reload_weights`) remains unsupported on SM107 with this backend. The `flashinfer_moe_ep_mega_deep_gemm` backend does not support SM107.

## Multi-Node Deployment

For multi-node deployment, use the DeepEP communication kernel with one of two modes (see [Backend Selection Guide](#backend-selection-guide) above).

### Deployment Steps

1. **Run one command per node** - Each node requires its own launch command
2. **Configure networking** - Ensure proper IP addresses and port configurations
3. **Set node roles** - First node handles requests, additional nodes run in headless mode

### Example: 2-Node Deployment

The following example deploys `DeepSeek-V3-0324` across 2 nodes using `deepep_low_latency` mode:

```bash
# Node 1 (Primary - handles incoming requests)
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --all2all-backend deepep_low_latency \
    --tensor-parallel-size 1 \               # TP size per node
    --enable-expert-parallel \               # Enable EP
    --data-parallel-size 16 \                # Total DP size across all nodes
    --data-parallel-size-local 8 \           # Local DP size on this node (8 GPUs per node)
    --data-parallel-address 192.168.1.100 \  # Replace with actual IP of Node 1
    --data-parallel-rpc-port 13345 \         # RPC communication port, can be any port as long as reachable by all nodes
    --api-server-count=8                     # Number of API servers for load handling (scaling this out to # local ranks is recommended)

# Node 2 (Secondary - headless mode, no API server)
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --all2all-backend deepep_low_latency \
    --tensor-parallel-size 1 \               # TP size per node
    --enable-expert-parallel \               # Enable EP
    --data-parallel-size 16 \                # Total DP size across all nodes
    --data-parallel-size-local 8 \           # Local DP size on this node
    --data-parallel-start-rank 8 \           # Starting rank offset for this node
    --data-parallel-address 192.168.1.100 \  # IP of primary node (Node 1)
    --data-parallel-rpc-port 13345 \         # Same RPC port as primary
    --headless                               # No API server, worker only
```

### Key Configuration Notes

- **Headless mode**: Secondary nodes run with `--headless` flag, meaning all client requests are handled by the primary node
- **Rank calculation**: `--data-parallel-start-rank` should equal the cumulative local DP size of previous nodes
- **Load scaling**: Adjust `--api-server-count` on the primary node to handle higher request loads

### Network Configuration

!!! important "InfiniBand Clusters"
    On InfiniBand networked clusters, set this environment variable to prevent initialization hangs:
    ```bash
    export GLOO_SOCKET_IFNAME=eth0
    ```
    This ensures torch distributed group discovery uses Ethernet instead of InfiniBand for initial setup.

## Automatic External Elastic EP Bootstrap

With external load balancing, `--elastic-ep-auto-bootstrap` lets initial
participants and later append joiners use the same launch arguments. Only the
native DP rank varies between processes; vLLM does not interpret Kubernetes
labels or create capacity. Automatic bootstrap is disabled by default.

For an initial DP2 world that can grow to DP4, run this command for ranks 0 and 1,
with a separate GPU allocation and API endpoint for each process. On one host,
assign disjoint devices and distinct HTTP ports as described in
[External Load Balancing](data_parallel_deployment.md#external-load-balancing).

```bash
vllm serve Qwen/Qwen3-30B-A3B \
    --enable-expert-parallel \
    --enable-eplb \
    --eplb-config '{"communicator":"pynccl","use_async":false}' \
    --enable-elastic-ep \
    --elastic-ep-auto-bootstrap \
    --elastic-ep-initial-dp-size 2 \
    --elastic-ep-max-dp-size 4 \
    --data-parallel-size-local 1 \
    --data-parallel-rank "${DP_RANK}" \
    --data-parallel-address "${DP_MASTER_ADDRESS}" \
    --data-parallel-rpc-port 29550 \
    --tensor-parallel-size 1
```

To grow to DP4, send `POST /scale_elastic_ep` with
`{"new_data_parallel_size": 4}` concurrently to both existing API servers.
These requests wait for the resize: launch ranks 2 and 3 with the same command
while the requests are pending, rather than waiting for their responses first.
Leave `--elastic-ep-initial-dp-size 2` unchanged. It declares only the initial
world size, not the current topology. Both joiners discover target size 4
through rank zero's existing scale handshake before constructing their engine
configuration.

Automatic bootstrap requires `--elastic-ep-initial-dp-size`. Leave
`--data-parallel-size` at its default of 1; explicitly passing 1 has the same
meaning as omitting it. Other values are rejected, including through `-dp` or
a configuration file. The live DP size comes from native discovery.
The initial-size option requires `--elastic-ep-auto-bootstrap`; it is not used
by manual launches. Do not set `VLLM_ELASTIC_EP_SCALE_UP_LAUNCH`; automatic
bootstrap selects the launch path.

Initial ranks form the complete initial world without synthetic resize requests.
Discovery reserves a rank or local rank range for one client and one handshake;
each subsequent engine handshake checks that reservation before initialization. Discovery is
not membership commit or serving readiness, and does not trigger a resize. The
external load balancer must still follow each endpoint's serving health.

This mode supports external MP DP with one API server/core client per process.
The default local rank count is one and is retained through engine configuration,
including with `--nnodes`; node geometry does not infer a different local range
after bootstrap. See [Local Rank Ranges](#local-rank-ranges)
for multi-rank startup. Local routing is inferred automatically for multi-rank
clients; do not add explicit hybrid-LB or start-rank options. Headless startup
does not use this discovery path. Fault tolerance retains vLLM's one-engine-per-client
restriction and requires an FT-capable all-to-all backend (`nixl_ep` or
`deepep_low_latency`). Packed clients reject FT-enabled startup; multi-engine
recovery coordination is separate from bootstrap. Automatic bootstrap does not
perform failure recovery or fill inactive slots in a committed topology. A rank removed
by a completed shrink may join a later expansion when the engine's handshake
expects it. Existing executor launch and
geometry validation remain unchanged. This option does not configure headless
TP workers or implement a new multi-node executor lifecycle.

Rank zero always starts a new world; replacing it requires external whole-world
lifecycle management. A replacement for an existing member cannot silently join:
without a matching initial or append handshake, startup fails or times out according to
`VLLM_ENGINE_READY_TIMEOUT_S`.

Manual external Elastic EP launch arguments remain supported without this flag.

### Local Rank Ranges

One client can bootstrap several local engines together. Use the same
`--data-parallel-size-local` on every client; it defaults to one. Set
`--data-parallel-rank` to the client's first global rank, or use
`--elastic-ep-allocation-index` to derive it from the shared local count:
`first_rank = allocation_index × local_count`. With four local engines,
indices 0, 1 and 2 start at ranks 0, 4 and 8. The initial ranges must be
disjoint and cover the initial DP world.

The allocation index is unset by default and requires automatic bootstrap.
Use a nonnegative index and `1 < initial DP size <= maximum DP size`. The
initial and maximum DP sizes count native ranks and must be multiples of the
local count when using the index. Do not combine the index with explicit
rank, start-rank or load-balancer flags. Native discovery resolves the live
target before engine configuration.

Do not enable
`--data-parallel-multi-port-external-lb`: that option starts separate clients.

For an initial DP8 world with four local ranks per client and a maximum of DP12,
use the same template for each client, varying only `ALLOCATION_INDEX` (0 or 1
initially, then 2 for an append joiner):

The same template is used for the native resize workflow below; only the first
rank varies between clients.

```bash
vllm serve Qwen/Qwen3-30B-A3B \
    --enable-expert-parallel --enable-eplb \
    --eplb-config '{"communicator":"pynccl","use_async":false}' \
    --enable-elastic-ep --elastic-ep-auto-bootstrap \
    --elastic-ep-initial-dp-size 8 --elastic-ep-max-dp-size 12 \
    --elastic-ep-allocation-index "${ALLOCATION_INDEX}" \
    --data-parallel-size-local 4 \
    --data-parallel-address "${DP_MASTER_ADDRESS}" \
    --data-parallel-rpc-port 29550 --tensor-parallel-size 1
```

The client starting at rank 8 sends one discovery request for ranks 8–11. An
active native DP12 append handshake reserves the complete range atomically;
overlaps, ranges outside its expected participants and invalid counts are
rejected without partially reserving ranks. The client resolves DP12 before
constructing its engine configuration. Its existing process manager starts all
four engines, which share the reservation and receive the same native
rendezvous information. No client guesses the target from its last local rank.
The initial seed remains 8 and `--data-parallel-size` stays omitted.

Each process needs enough visible GPUs for its local engines; colocated clients
need disjoint devices and distinct HTTP endpoints. Multi-rank clients use the
existing local load-balancing client (`DPLBAsyncMPClient`), including its
request-to-engine tracking for cancellation. Runtime load balancing is hybrid
when the client owns only part of the world, or internal when it owns the
whole world; it is not single-rank external LB.

Without a rank hint, the client balances requests among its local engines.
To target one explicitly through the OpenAI HTTP API, set
`X-data-parallel-rank` to a **local** index from 0 through local count minus 1.
For a client whose first global rank is 8, a header value of 2 selects global
rank 10, not global rank 2. The original one-rank path stays direct and does
not acquire a supervisor or a local load balancer.

#### Resize Local Rank Ranges

Send one `POST /scale_elastic_ep` request per existing client, not per engine.
Send the requests concurrently, with the same `new_data_parallel_size`. Each
client coordinates preparation, draining and commit for all its owned engines
and waits for every local completion. Surviving clients keep their first rank,
local count and routing identities; only their global world metadata changes.

For EP8→EP12→EP8 with TP1 and four local ranks per client:

1. Start clients at first ranks 0 and 4 using the template above. Each owns four
   engines, forming the initial DP8 world.
2. Send `{"new_data_parallel_size":12}` concurrently to both clients. While
   these requests are pending, start a third client at first rank 8 using the
   unchanged initial-DP8 template. It discovers DP12 and starts ranks 8–11.
3. Wait for both resize requests to succeed and verify serving from all three
   clients. Local rank hints 0–3 can verify every owned engine independently.
4. Send `{"new_data_parallel_size":8}` concurrently to **all three** clients,
   including the retiring client at rank 8. Clients at 0 and 4 retain their
   original four engines. All engines of the rank-8 client retire; its API
   rejects inference while keeping `/health` and `POST /is_scaling_elastic_ep`
   available until the external lifecycle owner stops the process or Pod.

Wait for all three shrink requests to succeed before stopping the retired
client's process or Pod. Separately verify surviving clients' serving readiness;
a retired client's reachable health/status endpoints do not reopen inference.

World sizes must retain or retire whole existing client ranges. For example,
DP12→DP10 would split the rank-8 client's range and is rejected before existing
engines start reconfiguration. The maximum DP size is still a bound, not the
live target, and bootstrap discovery alone does not commit membership.

Operation correlation is a separate prerequisite proposed in
[#62082](https://github.com/vllm-project/vllm/pull/62082), not part of local-range
resizing. Without that API, a lost HTTP response does not prove whether this
client finished participating. Do not stop a Pod from the target size alone.

To drain requests before the collective pause, set
`VLLM_ELASTIC_EP_DRAIN_REQUESTS=1` on every client. A prepare/drain failure is
propagated to peers; a failed commit leaves inference admission closed because
the topology may be partially changed. Do not treat an HTTP response or a
completed control-plane status as a substitute for current serving health.

## Expert Parallel Load Balancer (EPLB)

While MoE models are typically trained so that each expert receives a similar number of tokens, in practice the distribution of tokens across experts can be highly skewed. vLLM provides an Expert Parallel Load Balancer (EPLB) to redistribute expert mappings across EP ranks, evening the load across experts.

### Configuration

Enable EPLB with the `--enable-eplb` flag.

When enabled, vLLM collects load statistics with every forward pass and periodically rebalances expert distribution.

### Multimodel EPLB with speculative decoding

When speculative decoding uses a draft model that implements `MixtureOfExperts`
(for example Qwen3-Next MTP, EAGLE, or DeepSeek DSpark), vLLM registers the
draft and target in the same `EplbState`. Each model keeps its own expert load
windows, communicators, and rearrangement maps, but shares the same rearrangement
step counter across EP ranks.

Target and draft models may have different expert topologies. This is required
for DeepSeek V4.1 DSpark, where draft layers use `dspark_n_routed_experts`
while the target backbone uses the full routed-expert count. Each model is
load-balanced independently.

For supported MoE drafts, target EPLB also enables draft EPLB by default. Set
`draft_enable_eplb` to `false` in the speculative config to disable EPLB for
the draft while keeping it enabled for the target. In that case,
`eplb_config.draft_num_redundant_experts` cannot be set.

For every registered model, `(num_routed_experts + num_redundant_experts)` must
be divisible by the EP world size.

Set `draft_num_redundant_experts` in `--eplb-config` to select the redundant
expert count for a speculative MoE draft. This setting is ignored unless a
speculative MoE draft is configured. When unset, vLLM inherits the target's
count if the target and draft have the same routed-expert counts and that count
is valid for the draft. Otherwise, vLLM computes the minimum valid count from
the draft's routed expert counts and the shared EP size. An explicit value is
used as given and rejected if it is invalid; validation suggests the minimum
valid count when one value works for all draft layers. This applies to Eagle,
Eagle3, MTP, DFlash, and supported DSpark drafts. A single redundant-expert
count must make every draft layer's total expert count divisible by the EP
size; configuration fails when the draft's layers require different padding
counts.
For DSpark drafts, divisibility is checked against the target EP group. If EPLB
is enabled and `draft_tensor_parallel_size` is `1`, prefill context parallelism
or data parallelism must also be greater than `1`.
Draft EPLB for DSpark is not supported with Elastic EP; set
`speculative_config.draft_enable_eplb=false` to disable EPLB for the draft.
On ROCm, DeepSeek-V4.1 DSpark draft EPLB runs on the AITER MegaMoE experts
(`--moe-backend aiter_mega_moe`); a draft moved to another MoE backend with
`speculative_config.moe_backend` needs `draft_enable_eplb=false`.

### EPLB Parameters

Configure EPLB with the `--eplb-config` argument, which accepts a JSON string. The available keys and their descriptions are:

| Parameter | Description | Default |
| --------- | ----------- | ------- |
| `window_size` | Number of engine steps to track for rebalancing decisions | 1000 |
| `step_interval` | Frequency of rebalancing (every N engine steps) | 3000 |
| `log_balancedness` | Log balancedness metrics (avg tokens per expert ÷ max tokens per expert) | `false` |
| `num_redundant_experts` | Additional experts needed to make the total divisible by EP size; computed when unset | `auto` |
| `draft_num_redundant_experts` | Redundant expert count for a speculative MoE draft; inherits a valid target count for matching routed expert counts, otherwise computed when unset. Invalid explicit values fail validation with a suggested minimum when possible. Ignored without a speculative MoE draft. | `auto` |
| `use_async` | Use non-blocking EPLB with policy computation in a persistent CPU subprocess per worker | `true` |
| `policy` | The policy type for expert parallel load balancing: `"default"` or `"lpt_2d"` (see [Decode and prefill aware incremental policy](#decode-and-prefill-aware-incremental-policy)) | `"default"` |
| `communicator` | Backend for expert weight transfers: `"torch_nccl"`, `"torch_gloo"`, `"pynccl"`, `"nixl"`, `"symm_mem"`, or `null` (auto) | `null` |
| `initial_placement` | Expert placement plan (`.npz`) the MoE layers load their experts in and start from; a bare file name that is not an existing file finds the plans vLLM ships. The plan is checked at startup and sets `num_redundant_experts` when it is unset. Only models that load their weights in a given placement accept it (today: DeepSeek-V4.1 with `--moe-backend aiter_mega_moe` on ROCm). See [Static expert placement](#static-expert-placement) | `null` |
| `rebalance` | Rearrange experts from the recorded load every `step_interval` steps. `false` keeps the initial placement for the whole run: no load recording, no migration, no transfer buffer or EPLB process group | `true` |

Async EPLB (`"use_async": true`, the default) runs policy computation in one persistent CPU subprocess per worker to isolate it from the inference worker's Python GIL. The policy and its CPU inputs must be serializable. Load collection, device-to-host copies, and expert migration retain their existing execution paths. The child limits native CPU thread pools to one thread; CPU core contention still depends on the deployment's CPU allocation. A failed or timed-out child reports an async worker error. Policy state is copied at startup and subsequently owned by the child; synchronous EPLB (`"use_async": false`) and profiling calls continue using the original policy instance in the inference worker. The 60-second IPC timeout covers the handshake or a planning request from sending through the complete response. Engine shutdown explicitly stops and reaps the planner. Custom policies holding locks or other process-local resources need [serialization support](../design/plugin_system.md); existing plugins may require adaptation to this default. There is no separate planner-process switch or automatic thread fallback.

For example:

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --enable-eplb \
  --eplb-config '{"window_size":1000,"step_interval":3000,"num_redundant_experts":2,"log_balancedness":true}'
```

??? tip "Prefer individual arguments instead of JSON?"

    ```bash
    vllm serve Qwen/Qwen3-30B-A3B \
            --enable-eplb \
            --eplb-config.window_size 1000 \
            --eplb-config.step_interval 3000 \
            --eplb-config.num_redundant_experts 2 \
            --eplb-config.log_balancedness true
    ```

For speculative decoding with a MoE draft, configure both speculative decoding
and the draft-specific EPLB count:

```bash
vllm serve <target-moe-model> \
  --enable-eplb \
  --eplb-config '{"num_redundant_experts":2,"draft_num_redundant_experts":2}' \
  --speculative-config '{"method":"draft_model","model":"<draft-moe-model>","num_speculative_tokens":5}'
```

### Decode and prefill aware incremental policy

`"policy": "lpt_2d"` balances, per MoE layer, the expert load of decode steps and that of steps that schedule prefill tokens as two objectives: the two kinds of steps route tokens to different experts, and each step waits for its busiest rank. A layer far from balance (as at startup) is placed from scratch; afterwards each rearrangement moves at most a few replicas per layer, and a new placement is kept only if the imbalance of the decode and the prefill load, counted apart, drops by at least 1%. Use it with redundant experts and a short `step_interval`, since every rearrangement moves little:

```bash
vllm serve <moe-model> \
  --enable-eplb \
  --eplb-config '{"policy":"lpt_2d","num_redundant_experts":8,"window_size":1000,"step_interval":1000}'
```

### Static expert placement

Instead of rebalancing at runtime, the experts can be placed once, from the
expert load of a representative workload: `initial_placement` names a plan that
gives every EP rank `S` slots per MoE layer, replicates the busiest experts into
the extra slots and places the replicas so that each rank gets about the same
load; `rebalance: false` keeps it for the whole run. The routers keep choosing
logical experts; EPLB's mapping sends each route to one of the expert's
replicas. The plan's extra slots, `EP size * S - number of experts`, set
`num_redundant_experts` (an explicit value must match).

DeepSeek-V4.1-Flash on 8 GPUs (DEP8, AITER MegaMoE experts) ships
`expert_plan_S49.npz` (S = 49, so 8 redundant experts), fitted on the
expert load of an agentic coding workload.

```bash
vllm serve deepseek-ai/DeepSeek-V4.1-Flash \
    --data-parallel-size 8 --enable-expert-parallel --moe-backend aiter_mega_moe \
    --enable-eplb \
    --eplb-config '{"initial_placement":"expert_plan_S49.npz","rebalance":false}'
```

A plan fitted on your own traffic usually balances better. To make one:

1. Serve with `VLLM_DSV41_EXPERT_COUNTS=<dir>` and run representative traffic.
   Each DP rank counts the routed (token, expert) pairs per layer, separately for
   decode-only steps and steps that carry prefill, and writes
   `<dir>/expert_counts_dp<rank>.npz` every 60 s and at exit. Traffic before CUDA
   graph capture (profiling, warm-up) is not counted.
2. Run the planner (CPU only), which prints the rank load max/mean of the default
   placement and of the plan:

    ```bash
    python -m vllm.models.deepseek_v41.amd.expert_placement_plan \
        --counts <dir> --slots 49 --out my_plan.npz --sim-steps 100
    ```

3. Serve with `"initial_placement": "/abs/path/my_plan.npz"`.

A plan file is an `.npz` (no pickled objects) with `phys2log [L, EP size * S]`,
the logical expert of every physical slot (slot `p` on EP rank `p // S`),
`layer_ids [L]`, and `world_size`. Other arrays are ignored; the planner also
writes `draft_` arrays for the DSpark draft's layers, but a speculative draft
model keeps its default placement (16 experts per rank for the DeepSeek-V4.1
DSpark draft on EP8). With `rebalance: true` the plan is the starting placement
of dynamic EPLB.

### Expert Distribution Formula

- **Default**: Each EP rank has `NUM_TOTAL_EXPERTS ÷ NUM_EP_RANKS` experts
- **With redundancy**: Each EP rank has `(NUM_TOTAL_EXPERTS + NUM_REDUNDANT_EXPERTS) ÷ NUM_EP_RANKS` experts

### Memory Footprint Overhead

EPLB uses redundant experts that need to fit in GPU memory. This means that EPLB may not be a good fit for memory constrained environments or when KV cache space is at a premium.

This overhead equals `NUM_MOE_LAYERS * BYTES_PER_EXPERT * (NUM_TOTAL_EXPERTS + NUM_REDUNDANT_EXPERTS) ÷ NUM_EP_RANKS`.
For DeepSeekV3, this is approximately `2.4 GB` for one redundant expert per EP rank.

The `symm_mem` communicator requires all EP ranks in one NVLink domain (MNNVL across nodes). It allocates its one-layer receive buffer in symmetric memory instead of regular memory, and senders write into it directly, so it uses no more memory than the other backends.

### Example Command

Single node deployment with EPLB enabled:

```bash
# Single node with EPLB load balancing
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --tensor-parallel-size 1 \       # Tensor parallelism
    --data-parallel-size 8 \         # Data parallelism
    --enable-expert-parallel \       # Enable EP
    --enable-eplb \                  # Enable load balancer
    --eplb-config '{"window_size":1000,"step_interval":3000,"num_redundant_experts":2,"log_balancedness":true}'
```

For multi-node deployment, add these EPLB flags to each node's command. We recommend setting `--eplb-config '{"num_redundant_experts":32}'` to 32 in large scale use cases so the most popular experts are always available.

## Advanced Configuration

### Performance Optimization

- **DeepEP kernels**: The `high_throughput` and `low_latency` kernels are optimized for disaggregated serving and may show poor performance for mixed workloads
- **Dual Batch Overlap**: Use `--enable-dbo` to overlap all-to-all communication with compute. See [Dual Batch Overlap](../design/dbo.md) for more details.
- **Async scheduling (experimental)**: Try `--async-scheduling` to overlap scheduling with model execution.

### Troubleshooting

- **`non-zero status: 7 cannot register cq buf`**: When using Infiniband/RoCE, make sure host VM and pods show `ulimit -l` "unlimited".
- **`init failed for transport: IBGDA`**: The InfiniBand GDA kernel modules are missing. Run `tools/ep_kernels/configure_system_drivers.sh` on each GPU node and reboot. Also fixes error `NVSHMEM API called before NVSHMEM initialization has completed`.
- **NVSHMEM peer disconnect**: Usually a networking misconfiguration. If deploying via Kubernetes, verify that every pod runs with `hostNetwork: true`, `securityContext.privileged: true` to access Infiniband.

### Benchmarking

- Use simulator flags `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random` and `VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1` so token routing is balanced across EP ranks.

## Disaggregated Serving (Prefill/Decode Split)

For production deployments requiring strict SLA guarantees for time-to-first-token and inter-token latency, disaggregated serving allows independent scaling of prefill and decode operations.

### Architecture Overview

- **Prefill Instance**: Uses `deepep_high_throughput` backend for optimal prefill performance
- **Decode Instance**: Uses `deepep_low_latency` backend for minimal decode latency  
- **KV Cache Transfer**: Connects instances via NIXL or other KV connectors

### Setup Steps

1. **Install gdrcopy/ucx/nixl**: For maximum performance, run the [install_gdrcopy.sh](../../tools/install_gdrcopy.sh) script to install `gdrcopy` (e.g., `install_gdrcopy.sh "${GDRCOPY_OS_VERSION}" "12.8" "x64"`). You can find available OS versions [here](https://developer.download.nvidia.com/compute/redist/gdrcopy/CUDA%2012.8/). If `gdrcopy` is not installed, things will still work with a plain `pip install nixl`, just with lower performance. `nixl` and `ucx` are installed as dependencies via pip. For non-cuda platform to install nixl with non-cuda UCX build, run the [install_nixl_from_source_ubuntu.py](../../tools/install_nixl_from_source_ubuntu.py) script.

2. **Configure Both Instances**: Add this flag to both prefill and decode instances `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both"}`. Noted, you may also specify one or multiple NIXL_Backend. Such as: `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both", "kv_connector_extra_config":{"backends":["UCX", "GDS"]}}'`

3. **Client Orchestration**: Use the client-side script below to coordinate prefill/decode operations. We are actively working on routing solutions.

### Client Orchestration Example

```python
from openai import OpenAI
import uuid

try:
    # 1: Set up clients for prefill and decode instances
    openai_api_key = "EMPTY"  # vLLM doesn't require a real API key
    
    # Replace these IP addresses with your actual instance addresses
    prefill_client = OpenAI(
        api_key=openai_api_key,
        base_url="http://192.168.1.100:8000/v1",  # Prefill instance URL
    )
    decode_client = OpenAI(
        api_key=openai_api_key,
        base_url="http://192.168.1.101:8001/v1",  # Decode instance URL  
    )
    
    # Get model name from prefill instance
    models = prefill_client.models.list()
    model = models.data[0].id
    print(f"Using model: {model}")

    # 2: Prefill Phase
    # Generate unique request ID to link prefill and decode operations
    request_id = str(uuid.uuid4())
    print(f"Request ID: {request_id}")
    
    prefill_response = prefill_client.completions.create(
        model=model,
        # Prompt must exceed vLLM's block size (16 tokens) for PD to work
        prompt="Write a detailed explanation of Paged Attention for Transformers works including the management of KV cache for multi-turn conversations",
        max_tokens=1,  # Force prefill-only operation
        extra_body={
            "kv_transfer_params": {
                "do_remote_decode": True,     # Enable remote decode
                "do_remote_prefill": False,   # This is the prefill instance
                "remote_engine_id": None,     # Will be populated by vLLM
                "remote_block_ids": None,     # Will be populated by vLLM
                "remote_host": None,          # Will be populated by vLLM
                "remote_port": None,          # Will be populated by vLLM
            }
        },
        extra_headers={"X-Request-Id": request_id},
    )
    
    print("-" * 50)
    print("✓ Prefill completed successfully")
    print(f"Prefill response: {prefill_response.choices[0].text}")
    
    # 3: Decode Phase
    # Transfer KV cache parameters from prefill to decode instance
    decode_response = decode_client.completions.create(
        model=model,
        prompt="This prompt is ignored during decode",  # Original prompt not needed
        max_tokens=150,  # Generate up to 150 tokens
        extra_body={
            "kv_transfer_params": prefill_response.kv_transfer_params  # Pass KV cache info
        },
        extra_headers={"X-Request-Id": request_id},  # Same request ID
    )
    
    print("-" * 50)
    print("✓ Decode completed successfully")
    print(f"Final response: {decode_response.choices[0].text}")

except Exception as e:
    print(f"❌ Error during disaggregated serving: {e}")
    print("Check that both prefill and decode instances are running and accessible")
```

### Benchmarking

- To simulate the decode deployment of disaggregated serving, pass `--kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_both"}'` to the `vllm serve` invocation. The connector populates KV cache with random values so decode can be profiled in isolation. Add `"kv_connector_extra_config":{"startup_fill":true}` to fill the whole KV cache once at startup instead of in the decode steps that admit new requests (see the connector docstring for its limitations).

- **CUDAGraph capture**: Use `--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'` to enable CUDA graph capture for decode only and save KV cache.

## Fault tolerance and scale-down recovery

Scale-down reloads every surviving physical replica using the recovered EPLB
placement. The fused GPT-OSS MXFP4 checkpoint loader is not supported for this
reload path; recovery rejects it rather than loading weights into the wrong slots.

Fault tolerance lets vLLM recover from certain distributed engine failures without
restarting the entire deployment. An external orchestrator detects failures and
coordinates recovery across the engines.

### Configuring recovery

Both retry and scale-down require `--enable-fault-tolerance`,
`--enable-expert-parallel`, and an FT-capable `--all2all-backend` (`nixl_ep` or
`deepep_low_latency`).
Retry can recover from a fault when all workers remain alive.

For scale-down recovery, also enable `--enable-eplb` and configure enough
redundant expert slots with `--eplb-config.num_redundant_experts` to fit all
logical experts on the surviving ranks. The original checkpoint must remain
accessible to survivors so they can reload expert weights.
The orchestrator selects the recovery mode when it sends the recovery request.

The `FaultToleranceConfig.request_failure_policy` setting controls how faults
affect unfinished requests. The default, `"fail"`, aborts them immediately.
To keep them queued for resumption after successful retry or scale-down recovery,
set `--fault-tolerance-config '{"request_failure_policy": "recompute"}'`.
The engine recomputes their KV cache from the prompt and already generated
tokens, then continues generation. Streams on surviving engines stall during
recovery and continue afterward; requests on a dead engine cannot be resumed
this way.
To discard queued requests for a particular retry, include `"abort": true` in
the retry request's `params`. This parameter must be a JSON boolean and defaults
to `false`; resumption still requires `request_failure_policy="recompute"`.

Two timeouts bound how quickly engines detect a dead rank and recover:

**CPU group collectives** (`--cpu-distributed-timeout-seconds`): An engine
blocked in a CPU collective with a dead rank reports the fault when this
timeout expires. Set it explicitly, as it defaults to PyTorch's Gloo timeout
(1,800 s).

**`nixl_ep` all2all kernels** (`--all2all-timeout-seconds`): An engine waiting
on a dead rank in the all2all kernel reports the fault—and completes `retry` or
`scale_down` recovery—only after this timeout expires, since recovery must
wait for the GPU first. Defaults to 30 s; configure it alongside other
fault tolerance settings:

```text
--all2all-timeout-seconds 5
```

The flag also sets the GPU timeout of `deepep_v2` and
`flashinfer_nvlink_one_sided`, which crash the process when it expires instead
of masking the rank. Other backends, including `deepep_low_latency`, reject it.
A value that is too short can treat a peer that is only slow, for example one
compiling kernels on its first step, as failed.

With fault tolerance enabled, vLLM warns at startup when a timeout that reports
a peer fault (the all2all kernel timeout, `--cpu-distributed-timeout-seconds`,
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`) is not shorter than
`engine_recovery_timeout_sec`, or when a kernel or CPU timeout is not shorter
than `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`. The all2all timeout is
`--all2all-timeout-seconds` when set, otherwise the backend default.
With a non-elastic group, the `torch_nccl` EPLB communicator uses a torch NCCL
process group; the NCCL watchdog aborts the process on a failed collective, so
it cannot be used with fault tolerance. Use `nixl` or, with a non-elastic group,
`torch_gloo` instead. `pynccl` uses a raw NCCL communicator and is not subject
to that watchdog. Elastic EP rejects `torch_gloo` and promotes `torch_nccl` to
`pynccl`.

### Coordinating recovery

Send recovery instructions to `POST /v1/fault_tolerance/apply`, then poll
`GET /v1/fault_tolerance/status` on each participating engine. Use a new,
nonempty `request_id` for each recovery round and send the same ID to every
engine in that round. An HTTP 202 response means the instruction was accepted;
wait until all participating engines report `healthy` before resuming traffic.

Use `retry` when all workers are still alive. To remove a failed DP rank, stop
routing traffic to it and send `scale_down` to every surviving engine once they
report `unhealthy`. Include the original rank IDs in `removed_dp_ranks`. If the
removed rank hosted the DP store, also provide a reachable surviving
`dp_master_ip` and a free `dp_store_port`.

If the orchestrator detects a failure before idle engines do, send `pause` to
every surviving engine first, then wait for all of them to report `unhealthy`
before sending `retry` or `scale_down`. Pause stops request admission and enters
recovery after the current step and outstanding device work finish. It does not
interrupt an in-flight collective; a failed peer may still require the backend's
fault timeout. Pause is accepted only while the engine is healthy; other states
are rejected without changing the last recovery result.
By default, pause aborts running requests. With `request_failure_policy="recompute"`,
they resume after successful recovery.

Scale-down restores service with fewer ranks; it does not restart the removed
engines or restore their capacity. The previous `/fault_tolerance/apply`
endpoint is no longer registered.

With EPLB enabled, an async EPLB worker error is also a fault. `retry` resumes
rebalancing unless an earlier `scale_down` disabled it. A failed EPLB policy
process is not restarted: the fault returns at each rearrangement until the
deployment restarts.
