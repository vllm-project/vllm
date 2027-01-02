# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import enum
import os
import socket
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from functools import cache
from typing import TYPE_CHECKING, Any, Literal, Self, overload

import regex as re
import torch
from pydantic import Field, PositiveInt, field_validator, model_validator
from torch.distributed import ProcessGroup, ReduceOp, Store

import vllm.envs as envs
from vllm.config.fault_tolerance import FaultToleranceConfig
from vllm.config.utils import CompileFactors, config, get_compile_factors
from vllm.distributed.utils import cpu_all_reduce_
from vllm.logger import init_logger
from vllm.platforms import CpuArchEnum, current_platform
from vllm.utils.network_utils import get_open_ports_list

if TYPE_CHECKING:
    from ray.runtime_env import RuntimeEnv
    from ray.util.placement_group import PlacementGroup

    from vllm.config.model import ModelConfig
    from vllm.v1.executor import Executor
else:
    RuntimeEnv = Any
    PlacementGroup = Any
    Executor = Any

logger = init_logger(__name__)
_NUMACTL_CPUSET_PATTERN = re.compile(r"^\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*$")


def get_min_num_redundant_experts(num_logical_experts: int, ep_size: int) -> int:
    """Return the minimum R that makes the expert count divisible by EP size."""
    return (-num_logical_experts) % ep_size


class ParallelGroup(enum.StrEnum):
    """Layers whose parallelism can differ from the rest of the model's. A group
    is named by its path, and one without a size of its own uses its parent's."""

    Q_PROJ = "q_proj"
    ATTENTION = "attention"
    INDEXER = "attention.indexer"

    @classmethod
    def _missing_(cls, value: object) -> "ParallelGroup | None":
        # `-tp.<group>` names a group by the last component of its path.
        return next((g for g in cls if g.rpartition(".")[2] == value), None)

    @property
    def parent(self) -> "ParallelGroup | None":
        path = self.rpartition(".")[0]
        return ParallelGroup(path) if path else None


@dataclass(frozen=True)
class GroupParallelConfig:
    """The parallelism sizes of one group's layers."""

    tensor_parallel_size: int
    prefill_context_parallel_size: int
    decode_context_parallel_size: int


ParallelGroupSizes = dict[ParallelGroup, PositiveInt]
ExpertPlacementStrategy = Literal["linear", "round_robin"]
DistributedExecutorBackend = Literal["ray", "mp", "uni", "external_launcher"]
DataParallelBackend = Literal["ray", "mp"]
EPLBPolicyOption = Literal["default", "lpt_2d"]
DCPCommBackend = Literal["ag_rs", "a2a", "flashinfer_a2a_fused"]
DBOSchedule = Literal["dispatch-combine-overlap", "all-reduce-overlap"]
EPLBCommunicatorBackend = Literal[
    "torch_nccl", "torch_gloo", "torch_xccl", "nixl", "pynccl", "symm_mem"
]
All2AllBackend = Literal[
    "naive",
    "pplx",
    "deepep_high_throughput",
    "deepep_low_latency",
    "deepep_v2",
    "mooncake_ep_v2",
    "mori_high_throughput",
    "mori_low_latency",
    "moonep",
    "mori",
    "nixl_ep",
    "mooncake_ep",
    "allgather_reducescatter",
    "alltoall_batched",
    "flashinfer_all2allv",  # temporary alias for flashinfer_nvlink_two_sided
    "flashinfer_nvlink_two_sided",
    "flashinfer_nvlink_one_sided",
    "passthrough",
    "auto",
]
# Backends whose dispatch and combine kernels take `all2all_timeout_seconds`.
ALL2ALL_TIMEOUT_BACKENDS: tuple[All2AllBackend, ...] = (
    "nixl_ep",
    "deepep_v2",
    "flashinfer_nvlink_one_sided",
)


@cache
def _is_gb200_gb300_or_vr200() -> bool:
    """Whether this is an ARM NVL rack: GB200 and GB300 (10.0, 10.3) or VR200
    (10.7). All of them are Blackwell/Rubin 10.x parts on a Grace or Vera host."""
    if not current_platform.is_cuda():
        return False
    if current_platform.get_cpu_architecture() != CpuArchEnum.ARM:
        # Corner case to distinguish x86 HGX B200/B300 from ARM GB200/GB300/VR200
        return False
    try:
        return current_platform.is_device_capability_family(100)
    except Exception:
        return False


@cache
def _is_hgx_b200_or_b300() -> bool:
    """Whether this is an x86 HGX B200 (10.0) or HGX B300 (10.3)."""
    if not current_platform.is_cuda():
        return False
    if current_platform.get_cpu_architecture() != CpuArchEnum.X86:
        return False
    try:
        return current_platform.is_device_capability(
            100
        ) or current_platform.is_device_capability(103)
    except Exception:
        return False


def _prefers_one_sided_all2all(config: "ParallelConfig") -> bool:
    """Whether "auto" picks flashinfer_nvlink_one_sided: only where it was
    measured to beat allgather_reducescatter."""
    # The one-sided manager is not wired for elastic EP's stateless groups.
    if not config.enable_expert_parallel or config.enable_elastic_ep:
        return False
    # GB200/GB300/VR200 carry NVLink between hosts over MNNVL, so the EP group
    # may span nodes and any data-parallel size is served.
    if _is_gb200_gb300_or_vr200():
        return True
    # HGX has no NVLink between hosts, so the whole deployment must sit on one
    # physical node, placed by vLLM's own launcher or by Ray. Parallelism layout
    # (DP, TP, EP size) does not matter. An API-server-only process has no local
    # ranks and must agree with engines that do. With Ray the placement is only
    # known once the workers start, so the one-sided manager checks the node
    # count then and fails with a clear error if the ranks span several hosts.
    return (
        config.nnodes == 1
        and config.data_parallel_size_local in (0, config.data_parallel_size)
        and config.distributed_executor_backend in ("mp", "uni", "ray")
        and _is_hgx_b200_or_b300()
    )


def _resolve_all2all_backend(config: "ParallelConfig") -> All2AllBackend:
    """Pick the all2all backend, resolving "auto" against the deployment.

    Returns:
        A concrete backend; never "auto".

    """
    requested = config.all2all_backend
    if requested in ("pplx", "naive"):
        logger.warning(
            "The '%s' all2all backend has been removed. "
            "Falling back to 'allgather_reducescatter'.",
            requested,
        )
        return "allgather_reducescatter"

    if requested == "auto":
        if not _prefers_one_sided_all2all(config):
            return "allgather_reducescatter"
        requested = "flashinfer_nvlink_one_sided"

    if requested == "flashinfer_nvlink_one_sided":
        if not config.enable_expert_parallel:
            logger.debug(
                "Expert parallel is disabled; using the "
                "'allgather_reducescatter' all2all backend instead of "
                "'flashinfer_nvlink_one_sided'."
            )
            return "allgather_reducescatter"
        # Deferred so the ~3s FlashInfer import stays off non-EP paths.
        from vllm.utils.flashinfer import has_flashinfer_nvlink_one_sided

        if not has_flashinfer_nvlink_one_sided():
            logger.warning_once(
                "FlashInfer NVLink one-sided all2all is unavailable; falling "
                "back to the 'allgather_reducescatter' all2all backend."
            )
            return "allgather_reducescatter"

    return requested


@config
class EPLBConfig:
    """Configuration for Expert Parallel Load Balancing (EP)."""

    window_size: int = Field(default=1000, gt=0)
    """Window size for expert load recording."""
    step_interval: int = Field(default=3000, gt=0)
    """
    Interval for rearranging experts in expert parallelism.

    Note that if this is greater than the EPLB window size, only the metrics
    of the last `lb_window_size` steps will be used for rearranging experts.
    With async EPLB, the interval starts when the previous rearrangement has
    committed all layers.
    """

    num_redundant_experts: int = Field(default=None, ge=0)  # type: ignore[assignment]
    """Number of redundant experts to use for expert parallelism.
    If None (default), the minimum valid value will be computed automatically
    based on the number of logical experts and the expert parallel size.
    The value will be rounded up to the nearest multiple of the expert parallel
    size.
    """

    draft_num_redundant_experts: int | None = Field(default=None, ge=0)
    """Redundant expert count for an EPLB-backed MoE draft. If unset, the
    target count is inherited when target and draft routed expert counts match
    and the target count is valid for the draft; otherwise, the draft's minimum
    valid count is computed. Explicit values are validated and rejected if they
    do not satisfy EP divisibility for every draft routed expert count.
    """

    log_balancedness: bool = False
    """
    Log the balancedness each step of expert parallelism.
    This is turned off by default since it will cause communication overhead.
    """
    log_balancedness_interval: int = Field(default=1, gt=0)
    """
    Interval for logging the balancedness.
    """
    use_async: bool = True
    """Whether to use non-blocking EPLB. Async policy computation runs in a
    persistent CPU subprocess per worker. The policy and its CPU inputs must
    be serializable. Synchronous and profiling calls stay in the worker."""

    policy: EPLBPolicyOption | str | None = None
    """Built-in or platform-defined policy name. None selects the platform default
    ("default" on built-in platforms). Validated by the platform. "lpt_2d"
    balances the expert load of decode steps and of prefill-carrying steps as
    two objectives and, once a layer is close to balanced, moves only a few
    replicas per rearrangement.
    """

    communicator: EPLBCommunicatorBackend | str | None = None
    """
    Backend for EPLB expert weight communication:
    - "torch_nccl": Use torch.distributed on the device process group
    - "torch_gloo": Use torch.distributed gloo with CPU staging
    - "torch_xccl": Use torch.distributed XCCL device P2P on XPU
    - "nixl": Use NIXL with staged send/recv buffers
    - "pynccl": Use PyNccl send/recv
    - "symm_mem": Push expert rows over CUDA symmetric memory; needs all EP
      ranks in one NVLink domain (MNNVL across nodes)
    - None: Auto-select backend ("torch_xccl" on XPU, prefers "nixl" 
      on CUDA, falls back to "torch_gloo")
    """

    initial_placement: str | None = None
    """Expert placement the MoE layers start from: a `.npz` plan holding the
    logical expert of every physical slot per layer (`phys2log`, `layer_ids`,
    `world_size`). Its slot count sets `num_redundant_experts` (an explicit
    value must match). A bare file name that is not an existing file finds the
    plans vLLM ships. Only models that load their weights in a given placement
    accept it. None: the default placement."""

    rebalance: bool = True
    """Rearrange experts from the recorded load every `step_interval` steps.
    False keeps the initial placement for the whole run (a static placement):
    no load is recorded and no expert moves."""

    enable_migration_batching: bool = False
    """Schedule expert migrations in batches where each rank communicates with
    at most one peer. This reduces per-rank network contention at the cost of
    additional sequential communication steps. This option only applies to
    async EPLB and is disabled by default."""

    @property
    def migration_batching_enabled(self) -> bool:
        """Whether contention-aware batching is active for this configuration."""
        return self.use_async and self.enable_migration_batching


@config
class ExpertReplicaConfig:
    """Static copies of experts for small expert-parallel MoE calls.

    With expert parallelism every rank waits for the busiest rank. Each rank
    also holds copies of other ranks' experts per MoE layer, placed once at
    load; the model decides per step which copies compute. Unlike EPLB's
    redundant experts the owners' placement stays linear and no weights move
    after loading. Models opt in with `SupportsExpertReplicas` and check their
    parallel layout; other models, sleep mode and weight transfer are refused
    at startup."""

    placement: Literal["hot", "ring1"] = "hot"
    """Which experts each rank copies:

    - "hot": `num_replicas` hot experts of other ranks per layer, chosen from
      `load_profile`.
    - "ring1": every expert of the next rank (rank r copies rank r + 1's, the
      last rank rank 0's), without a profile. The copies are as large as the
      rank's own experts, so this trades the most KV cache for the widest
      choice of moves."""

    num_replicas: int = Field(default=0, ge=0)
    """Copies of other ranks' experts each expert-parallel rank holds per MoE
    layer with the "hot" placement (per rank, unlike EPLB's global
    `num_redundant_experts`); with "hot", 0 (default) disables replicas. Each
    copy is allocated after the weights, so it comes out of the KV cache."""

    load_profile: str | None = None
    """Path of a `.npy` float array `[num_hidden_layers, num_experts]` of
    non-negative expert selection loads by model layer; required with
    `num_replicas`. Only the order and relative size within a layer matter.
    `tools/expert_load_profile.py` builds one from responses served with
    `--enable-return-routed-experts`."""

    @property
    def enabled(self) -> bool:
        return self.num_replicas > 0 or self.placement == "ring1"


@config
class ParallelConfig:
    """Configuration for the distributed execution."""

    pipeline_parallel_size: int = Field(default=1, ge=1)
    """Number of pipeline stages per model replica. Set to 1 to disable PP."""
    tensor_parallel_size: int = Field(default=1, ge=1)
    """Number of ranks per tensor parallel group. Use `-tp.q_proj` to set
    a smaller TP size for the query projection with DCP."""
    tensor_parallel_group_sizes: ParallelGroupSizes = Field(default_factory=dict)
    """TP size overrides by parallelism group."""
    prefill_context_parallel_size: int = Field(default=1, ge=1)
    """Number of ranks that split prefill sequence computation. PCP expands
    the process world size but does not increase the KV-cache shard count.
    Use `-pcp.attention` or `-pcp.q_proj` to split sparse MLA prefill across
    existing TP ranks."""
    prefill_context_parallel_group_sizes: ParallelGroupSizes = Field(
        default_factory=dict
    )
    """PCP sizes for sparse MLA attention and its query projection."""
    _pcp_attention_auto: bool = Field(default=False, repr=False)
    """Whether `-pcp.attention` was set by default, so it may go unused."""
    data_parallel_size: int = Field(default=1, ge=1)
    """Number of data parallel groups. MoE layers will be sharded according to
    the product of the tensor, prefill-context, and data parallel sizes."""
    data_parallel_size_local: int = Field(default=1, ge=0)
    """Number of local data parallel groups. A value of 0 is a sentinel used by
    the engine-args layer to signal that data parallelism was specified
    externally (see `ParallelConfig.__post_init__`)."""
    data_parallel_rank: int = Field(default=0, ge=0)
    """Rank of the data parallel group. The runtime check at
    `__post_init__` further bounds this by `data_parallel_size`."""
    data_parallel_rank_local: int | None = None
    """Local rank of the data parallel group, set only in SPMD mode."""
    data_parallel_master_ip: str = "127.0.0.1"
    """IP of the data parallel master."""
    data_parallel_rpc_port: int = Field(default=29550, ge=1, le=65535)
    """Fixed port for data parallel messaging, shared by all nodes."""
    data_parallel_coordinator_startup_timeout_seconds: int = Field(
        default=120, gt=0, le=2_147_483
    )
    """Seconds the frontend waits for the DP coordinator to report its ZMQ
    socket addresses at startup. The wait must fit in a signed 32-bit
    millisecond count."""
    dp_sync_interval: int = Field(default=16, ge=1)
    """Steps between DP finish-sync all-reduces; must match across DP ranks."""
    data_parallel_master_port: int = 29500
    """Port of the data parallel master."""
    data_parallel_backend: DataParallelBackend = "mp"
    """Backend to use for data parallel, either "mp" or "ray"."""
    data_parallel_external_lb: bool = False
    """Whether to use "external" DP LB mode. Applies only to online serving
    and when data_parallel_size > 0. This is useful for a "one-pod-per-rank"
    wide-EP setup in Kubernetes. Supported only for MoE deployments; non-MoE
    models should use independent vLLM instances without --data-parallel-*
    arguments. Set implicitly when --data-parallel-rank is provided explicitly
    to vllm serve."""
    data_parallel_hybrid_lb: bool = False
    """Whether to use "hybrid" DP LB mode. Applies only to online serving
    and when data_parallel_size > 0. Enables running an AsyncLLM
    and API server on a "per-node" basis where vLLM load balances
    between local data parallel ranks, but an external LB balances
    between vLLM nodes/replicas. Set explicitly in conjunction with
    --data-parallel-start-rank."""
    is_moe_model: bool | None = None
    """Whether the deployed model is MoE (if known)."""
    enable_hc_sp: bool = False
    """Enable sequence parallelism for HyperConnection (HC) computation.
    Currently supported by Qwen4Exp on CUDA/ROCm with TP>1 and PP=1 (ignored when TP=1).
    Does not change MoE parallelism. MoE SP may enable HC SP independently of this flag.
    """
    enable_expert_parallel: bool = False
    """Use expert parallelism instead of tensor parallelism for MoE layers."""
    enable_batch_sharded_sampling: bool | None = None
    """Use sharded sampling across tensor parallel ranks. Each rank samples
    a slice of the batch instead of every rank sampling all of it. Currently
    defaults to False if not set. Enabling it explicitly raises when the config
    cannot support it (`tensor_parallel_size` must be > 1, `max_num_seqs` at
    least `tensor_parallel_size`, and `max_logprobs` non-negative). Models opt in
    by implementing `compute_logits_local`."""
    enable_ep_weight_filter: bool = False
    """Skip non-local expert weights during model loading when expert
    parallelism is active.  Each rank only reads its own expert shard from
    disk, which can drastically reduce storage I/O for MoE models with
    per-expert weight tensors (e.g. DeepSeek, Mixtral, Kimi-K2.5).  With EPLB,
    each rank also reads the experts its redundant slots replicate in the
    initial placement; elastic EP loads every expert.  Has no effect on 3D
    fused-expert checkpoints (e.g. GPT-OSS) or non-MoE models."""
    enable_eplb: bool = False
    """Enable expert parallelism load balancing for MoE layers."""
    eplb_config: EPLBConfig = Field(default_factory=EPLBConfig)
    """Expert parallelism configuration."""
    expert_replica_config: ExpertReplicaConfig = Field(
        default_factory=ExpertReplicaConfig
    )
    """Expert replica configuration (expert parallelism without EPLB)."""
    expert_placement_strategy: ExpertPlacementStrategy = "linear"
    """The expert placement strategy for MoE layers:

    - "linear": Experts are placed in a contiguous manner. For example, with 4
      experts and 2 ranks, rank 0 will have experts [0, 1] and rank 1 will have
      experts [2, 3].
    - "round_robin": Experts are placed in a round-robin manner. For example,
      with 4 experts and 2 ranks, rank 0 will have experts [0, 2] and rank 1
      will have experts [1, 3]. This strategy can help improve load balancing
      for grouped expert models with no redundant experts."""
    all2all_backend: All2AllBackend = "auto"
    """All2All backend for MoE expert parallel communication. Available options:

    - "auto": "flashinfer_nvlink_one_sided" for expert parallelism without
      elastic EP, with any data-parallel size on GB200/GB300/VR200 or on a
      single HGX B200/B300 node launched by vLLM (any parallel layout), for
      BF16/FP16, ModelOpt NVFP4 or 128x128 block FP8 models without LoRA or a
      MoE-EP backend; "allgather_reducescatter" otherwise

    - "allgather_reducescatter": All2all based on allgather and reducescatter
    - "alltoall_batched": All2all based on all_to_all_single, routing each
      token only to the ranks owning its experts, in batched activation format
    - "deepep_high_throughput": Use deepep high-throughput kernels
    - "deepep_low_latency": Use deepep low-latency kernels
    - "mooncake_ep_v2": Mooncake EP `ElasticBuffer`, which follows the DeepEP v2 API
      on CUDA
    - "mori_high_throughput": MoRI EP with InterNodeV1 for multi-node
      (deprecated; use "mori")
    - "mori_low_latency": MoRI EP with InterNodeV1LL for multi-node
      (deprecated; use "mori")
    - "moonep": MoonEP balanced EP with dynamic redundant experts (NVLink)
    - "mori": MoRI EP; uses EPv2 where supported (see `VLLM_MORI_EP_V2`) and
      EPv1 otherwise, picking the EPv1 inter-node kernel from the token budget
      (see `VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD`)
    - "nixl_ep": Use nixl-ep kernels
    - "mooncake_ep": Use Mooncake EP low-latency kernels with elastic buffers
    - "flashinfer_nvlink_one_sided": Use flashinfer high-throughput a2a kernels
    - "flashinfer_nvlink_two_sided": Use flashinfer two-sided kernels for mnnvl
    - "passthrough": No all2all at all: the MoE backend dispatches and combines
      itself (e.g. the FlashInfer MoE-EP megakernels). Bound automatically for
      such MoE backends; not selectable from the CLI."""
    _all2all_backend_auto_one_sided: bool = Field(default=False, repr=False)
    """Whether "auto" picked "flashinfer_nvlink_one_sided"; VllmConfig falls
    back to "allgather_reducescatter" for models it does not support."""
    all2all_timeout_seconds: int | None = Field(default=None, gt=0, le=24 * 60 * 60)
    """GPU kernel timeout (in seconds) for all2all dispatch and combine.

    If a rank waits longer than this duration for a peer during dispatch or
    combine:

    - `nixl_ep` marks the peer as invalid and masks it out. Its built-in
      timeout is 30 s.
    - `deepep_v2` and `flashinfer_nvlink_one_sided` trap, which crashes the
      process. Their built-in timeouts are 100 s and 300 s, respectively.

    A value that is too short can treat a peer that is only slow, for example one
    compiling kernels on its first step, as failed: the engine reports a fault
    on `nixl_ep` and crashes on `deepep_v2` and `flashinfer_nvlink_one_sided`.

    Defaults to each backend's built-in timeout if `None`. Setting it with any
    other all2all backend is an error.
    """

    mori_ep_v2: bool | None = None
    """Whether the "mori" all2all backend runs MoRI EPv2. Resolved from
    `VLLM_MORI_EP_V2` and the deployment by `resolve_mori_all2all`; not meant
    to be set by users."""

    max_parallel_loading_workers: int | None = Field(default=None, ge=1)
    """Maximum number of parallel loading workers when loading model
    sequentially in multiple batches. To avoid RAM OOM when using tensor
    parallel and large models."""

    disable_custom_all_reduce: bool = False
    """Disable the custom all-reduce kernel and fall back to NCCL."""

    enable_shm_tensor_arena: bool = False
    """Route large CPU tensors (e.g. multimodal `pixel_values`) in the
    engine→worker broadcast through a zero-copy shared-memory arena instead of
    sending a copy to every reader. **Experimental**: may be reconciled with
    vLLM's existing multimodal shm tensor caching in a future release. Opt-in;
    most beneficial for multimodal serving with large images and tensor
    parallelism. Active only when all queue readers are node-local; reserves
    slots in `/dev/shm`."""

    enable_elastic_ep: bool = False
    """Enable elastic expert parallelism with stateless NCCL groups for DP/EP."""
    elastic_ep_max_dp_size: int = Field(default=None, ge=1)  # type: ignore[assignment]
    """Maximum data parallel size supported by elastic expert parallelism."""

    enable_dbo: bool = False
    """Enable dual batch overlap for the model executor."""
    ubatch_size: int = Field(default=0, ge=0)
    """Number of ubatch size."""

    dbo_decode_token_threshold: int = Field(default=32, ge=0)
    """The threshold for dual batch overlap for batches only containing decodes.
    If the number of tokens in the request is greater than this threshold,
    microbatching will be used. Otherwise, the request will be processed in a
    single batch."""
    dbo_prefill_token_threshold: int = Field(default=512, ge=0)  # TODO(lucas): tune
    """The threshold for dual batch overlap for batches that contain one or more
    prefills. If the number of tokens in the request is greater than this
    threshold, microbatching will be used. Otherwise, the request will be
    processed in a single batch."""

    dbo_schedule: DBOSchedule | None = None
    """What one microbatch overlaps with the other's compute:
    `dispatch-combine-overlap` its expert all-to-all, `all-reduce-overlap` its
    TP all-reduces. `all-reduce-overlap` needs tensor parallelism on one DP rank;
    it is the default without expert parallelism and opt-in with expert
    parallelism. Everywhere else the default is `dispatch-combine-overlap`."""

    disable_nccl_for_dp_synchronization: bool | None = None
    """Forces the dp synchronization logic in vllm/v1/worker/dp_utils.py 
    to use Gloo instead of NCCL for its all reduce.

    Defaults to True when async scheduling is enabled, False otherwise.
    """

    ray_workers_use_nsight: bool = False
    """Whether to profile Ray workers with nsight, see https://docs.ray.io/en/latest/ray-observability/user-guides/profiling.html#profiling-nsight-profiler."""

    ray_runtime_env: RuntimeEnv | None = None
    """Ray runtime environment to pass to distributed workers."""

    placement_group: PlacementGroup | None = None
    """ray distributed model workers placement group."""

    distributed_executor_backend: (
        str | DistributedExecutorBackend | type[Executor] | None
    ) = None
    """
    Backend for model workers. A single GPU worker defaults to `uni`. For multiple
    GPU workers, vLLM applies the following rules in order when the backend is unset.

    - On CUDA with `nnodes > 1`, use multiprocessing (`mp`).
    - On CUDA with `nnodes=1`, raise an error if the requested world size exceeds
      the local GPU count. To use a Ray cluster, explicitly select `ray`.
    - Use `ray` inside a Ray placement group or when `data_parallel_backend` is `ray`.
    - Otherwise, use `mp`.

    Note:
        [TPU](https://docs.vllm.ai/projects/tpu/en/latest/) platform only supports Ray
        for distributed inference.
    """

    worker_cls: str = "auto"
    """The full name of the worker class to use. If "auto", the worker class
    will be determined based on the platform."""
    worker_extension_cls: str = ""
    """The full name of the worker extension class to use. The worker extension
    class is dynamically inherited by the worker class. This is used to inject
    new attributes and methods to the worker class for use in collective_rpc
    calls. It may also define `init_worker_extension(self)`, called after
    device and distributed initialization but before model loading, and
    `destroy_worker_extension(self)`, called (best-effort) before the worker
    shuts down."""
    master_addr: str = "127.0.0.1"
    """distributed master address for multi-node distributed 
    inference when distributed_executor_backend is mp."""
    master_port: int = 29501
    """distributed master port for multi-node distributed 
    inference when distributed_executor_backend is mp."""
    node_rank: int = Field(default=0, ge=0)
    """distributed node rank for multi-node distributed
    inference when distributed_executor_backend is mp."""
    nnodes: int = Field(default=1, ge=1)
    """num of nodes for multi-node distributed
    inference when distributed_executor_backend is mp."""
    numa_bind: bool | None = None
    """Enable NUMA binding for GPU worker subprocesses.

    Workers are pinned to their GPU's NUMA-local CPUs; on PCT-capable
    Xeons they also auto-bind to the SKU's PCT priority cores.

    If None (default), vLLM binds only when the environment supports it
    (multiple NUMA nodes, `numactl` installed, unrestricted CPU affinity,
    a default NUMA memory policy, and the `spawn` start method with an
    mp/uni executor and mp DP, including PCP).
    Ray, external launchers and device-ID remapping are excluded
    from automatic binding. Automatic mode prefers GPU-local memory but
    permits allocations on other nodes. Unsupported environments start
    unbound. With `True`, strict memory binding may override an existing
    policy, and a missing `numactl` or undetectable GPU-to-NUMA topology is
    a startup error; `False` disables binding.
    """
    _numa_bind_auto: bool = Field(default=False, repr=False)
    """Internal launch decision: use soft memory preference in spawned children."""
    numa_bind_nodes: list[int] | None = None
    """NUMA node to bind each GPU worker to.

    Setting this list implies explicit `numa_bind=True` and requests strict
    `--membind`, not automatic soft memory preference. It cannot be combined
    with `numa_bind=False`.

    Specify one NUMA node per visible GPU, for example `[0, 0, 1, 1]`
    for a 4-GPU system with GPUs 0-1 on NUMA node 0 and GPUs 2-3 on
    NUMA node 1. If unset and `numa_bind=True`, vLLM auto-detects the
    GPU-to-NUMA topology. The values are passed to `numactl --membind`
    and `--cpunodebind`, so they must be valid `numactl` NUMA node indices.
    """
    numa_bind_cpus: list[str] | None = None
    """Optional CPU lists to bind each GPU worker to.

    Setting this list implies explicit `numa_bind=True` and requests strict
    `--membind`, not CPU-only binding or automatic soft memory preference.
    It cannot be combined with `numa_bind=False`.

    Specify one CPU list per visible GPU, for example
    `["0-3", "4-7", "8-11", "12-15"]`. When set, vLLM uses
    `numactl --physcpubind` instead of `--cpunodebind`. This is useful
    for custom policies such as binding to PCT or other high-frequency cores.
    Each entry must use `numactl --physcpubind` CPU-list syntax, for example
    `"0-3"` or `"0,2,4-7"`.
    """
    assigned_physical_gpu_ids: list[int] | None = None
    """Mapping from vLLM-local logical GPU IDs to physical GPU IDs.

    For example, `[2, 3]` means logical GPU 0 maps to physical GPU 2,
    and logical GPU 1 maps to physical GPU 3. Physical IDs are used only
    at platform/topology boundaries such as NVML, NIC affinity, P2P
    checks, and final CUDA device selection when needed. When None,
    logical IDs map to visible device IDs in order."""
    assigned_visible_device_ids: list[int] | None = None
    """Visible device ordinal of each entry in `assigned_physical_gpu_ids`, or
    None if unknown. MIG devices can share a physical ID, but not an ordinal."""

    distributed_timeout_seconds: int | None = None
    """Timeout in seconds for distributed operations (e.g., init_process_group).
    If set, this value is passed to torch.distributed.init_process_group as the
    timeout parameter. If None, PyTorch's default timeout is used (600s for NCCL).
    Increase this for multi-node setups where model downloads may be slow."""

    cpu_distributed_timeout_seconds: int | None = None
    """Timeout (in seconds) for cpu communication groups. If None, PyTorch's
    default timeout is used (1800s for gloo)."""

    world_size: int = Field(init=False)
    """world_size is TPxPP, it affects the number of workers we create."""

    rank: int = 0
    """Global rank in distributed setup."""

    _data_parallel_master_port_list: list[int] = Field(default_factory=list)
    """List of open port auto-queried for data parallel messaging.
    Set to be private as it's not intended to be configured by users.
    """

    _coord_store_port: int = 0
    """Port of the coordination TCPStore. Can be set by the API server; workers
    connect as clients to exchange self-picked group ports at runtime."""

    decode_context_parallel_size: int = Field(default=1, ge=1)
    """Number of ranks that shard the decode KV cache. DCP does not expand
    the process world size. Without PCP, DCP reuses TP ranks. With PCP, DCP
    either spans the PCP axis or the full TP x PCP block. Use `-dcp.indexer`
    to shard the sparse indexer's cache independently. GQA models whose
    attention kernels and KV cache layout support groups spanning whole KV
    heads can declare `supports_multi_kv_head_dcp = True` on the model class."""
    decode_context_parallel_group_sizes: ParallelGroupSizes = Field(
        default_factory=dict
    )
    """DCP size of a parallelism group's layers (`-dcp.<group>`)."""

    dcp_kv_cache_interleave_size: int = 1
    """
    Interleave size of kv_cache storage while using DCP.
    dcp_kv_cache_interleave_size has been replaced by cp_kv_cache_interleave_size,
    and will be deprecated when PCP is fully supported.

    """
    dcp_comm_backend: DCPCommBackend | None = None
    """Communication backend for Decode Context Parallel (DCP).
    - "ag_rs": AllGather + ReduceScatter (existing behavior)
    - "a2a": All-to-All exchange of partial outputs + LSE, then
      combine with Triton kernel. Reduces NCCL calls from 3 to 2
      per layer for MLA models.
    - "flashinfer_a2a_fused": FlashInfer's fused A2A exchange + LSE reduce in one
      kernel. Requires FlashInfer >= 0.7.6, an MLA model, DCP ranks in one
      NVLink domain, and no PCP. Switches the worker's PyTorch symmetric-memory
      backend to NCCL. Batches larger than the DCP workspace use the "a2a"
      combine.

    `None` selects the model default, which is "ag_rs" unless the model
    overrides it via [`set_dcp_defaults`][vllm.config.ParallelConfig.set_dcp_defaults].
    """

    dcp_q_replicate: bool | None = None
    """Deprecated. Use `-tp.q_proj` set to TP / DCP to replicate queries.
    Will be removed in v0.38.0."""

    cp_kv_cache_interleave_size: int = 1
    """Interleave size of kv_cache storage while using DCP.
    Store interleave_size tokens on dcp_rank i, then store next
    interleave_size tokens on dcp_rank i+1.
    Interleave_size=1: token-level alignment, where token `i` is stored on
        dcp_rank `i % dcp_world_size`.
    Interleave_size=block_size: block-level alignment, where tokens are
        first populated to the preceding ranks. Tokens are then stored
        in (rank i+1, block j) only after (rank i, block j) is fully occupied.
    Block_size should be greater than or equal to cp_kv_cache_interleave_size.
    Block_size should be divisible by cp_kv_cache_interleave_size.

    When --cp-kv-cache-interleave-size is omitted (None), the interleave size
    is resolved automatically based on NIXL or MoRIIO transfer requirements.
    Explicit settings take priority.
    """

    _allow_auto_resolve_cp_interleave_size: bool = True
    """Whether NIXL or MoRIIO may select the interleave size automatically."""

    data_parallel_index: int = Field(init=False)
    """Equal to the data parallel rank but not used for torch process groups
    and not overridden for dense models."""

    _api_process_count: int = Field(default=1, gt=0)
    """
    The number of API processes initialized.

    Note:
        This is an internal config that is only valid for and
        should only be set by API server scale-out.
    """

    _api_process_rank: int = Field(default=0, ge=-1)
    """
    The rank of this API process, or `-1` for engine core processes
    under API server scale-out.

    Note:
        This is an internal config that is only valid for and
        should only be set by API server scale-out.
    """

    enable_fault_tolerance: bool = False
    """Enable fault tolerance for detailed error recovery,
    such as scaling down faulty DPEngineCores.
    """

    fault_tolerance_config: FaultToleranceConfig = Field(
        default_factory=FaultToleranceConfig
    )
    """The configurations for fault tolerance."""

    @field_validator(
        "disable_nccl_for_dp_synchronization", "elastic_ep_max_dp_size", mode="wrap"
    )
    @classmethod
    def _skip_none_validation(cls, value: Any, handler: Callable) -> Any:
        """Skip validation if the value is `None` when initialisation is delayed."""
        return None if value is None else handler(value)

    @field_validator("numa_bind_nodes")
    @classmethod
    def _validate_numa_bind_nodes(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("numa_bind_nodes must not be empty.")
        if any(node < 0 for node in value):
            raise ValueError("numa_bind_nodes must contain non-negative integers.")
        return value

    @field_validator("numa_bind_cpus")
    @classmethod
    def _validate_numa_bind_cpus(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("numa_bind_cpus must not be empty.")

        for cpuset in value:
            if not cpuset:
                raise ValueError("numa_bind_cpus entries must not be empty.")
            if not _NUMACTL_CPUSET_PATTERN.fullmatch(cpuset):
                raise ValueError(
                    "numa_bind_cpus entries must use numactl CPU list syntax, "
                    "for example '0-3' or '0,2,4-7'."
                )
            for part in cpuset.split(","):
                if "-" not in part:
                    continue
                start_str, end_str = part.split("-", 1)
                if int(start_str) > int(end_str):
                    raise ValueError(
                        f"numa_bind_cpus ranges must be ascending, but got '{cpuset}'."
                    )
        return value

    @model_validator(mode="after")
    def _validate_parallel_config(self) -> Self:
        if self._api_process_rank >= self._api_process_count:
            raise ValueError(
                "Invalid value of `_api_process_rank`. "
                f"Expected to be `-1` or `[0, {self._api_process_count})`, "
                f"but found: {self._api_process_rank}"
            )

        if self.enable_fault_tolerance and self._api_process_count > 1:
            raise ValueError(
                "Fault tolerance requires a single API server process "
                f"(--api-server-count=1), but got {self._api_process_count}. "
                "The FT system assumes one AsyncMPClient manages all engines."
            )

        picked_by_auto = self.all2all_backend == "auto"
        self.all2all_backend = _resolve_all2all_backend(self)
        if picked_by_auto:
            self._all2all_backend_auto_one_sided = (
                self.all2all_backend == "flashinfer_nvlink_one_sided"
            )

        if self.data_parallel_size_local > self.data_parallel_size:
            raise ValueError(
                f"data_parallel_size_local ({self.data_parallel_size_local}) "
                f"must be <= data_parallel_size ({self.data_parallel_size})"
            )

        if self.data_parallel_size <= 1 and self.data_parallel_external_lb:
            raise ValueError(
                "data_parallel_external_lb can only be set when data_parallel_size > 1"
            )

        if self.numa_bind_nodes is not None or self.numa_bind_cpus is not None:
            if self.numa_bind is False:
                raise ValueError(
                    "NUMA binding lists cannot be combined with numa_bind=False."
                )
            self.numa_bind = True

        if self.enable_eplb:
            if not current_platform.supports_eplb():
                raise ValueError(
                    "Expert parallelism load balancing is not supported "
                    "on this platform."
                )
            if not self.enable_expert_parallel:
                raise ValueError("enable_expert_parallel must be True to use EPLB.")
            # The EP group spans the TP x PCP x DP ranks. EPLB therefore needs
            # TP, PCP, or DP > 1.
            if (
                self.tensor_parallel_size
                * self.prefill_context_parallel_size
                * self.data_parallel_size
                <= 1
            ):
                raise ValueError(
                    "EPLB requires tensor, prefill-context, or data parallelism, "
                    f"but got TP={self.tensor_parallel_size}, "
                    f"PCP={self.prefill_context_parallel_size}, "
                    f"DP={self.data_parallel_size}."
                )
            if (
                self.eplb_config.initial_placement is not None
                and self.expert_placement_strategy != "linear"
            ):
                raise ValueError(
                    "EPLB initial_placement sets the expert placement; it "
                    "cannot be combined with expert_placement_strategy="
                    f"{self.expert_placement_strategy!r}."
                )

        if not self.enable_eplb:
            if self.eplb_config.num_redundant_experts not in (None, 0):
                raise ValueError(
                    "num_redundant_experts is set to "
                    f"{self.eplb_config.num_redundant_experts} but EPLB is not "
                    "enabled. Either enable EPLB or unset "
                    "num_redundant_experts."
                )
            if self.eplb_config.initial_placement is not None:
                raise ValueError(
                    "EPLB initial_placement is set but EPLB is not enabled; "
                    "enable EPLB (with rebalance=False for a static placement)."
                )
            # Only EPLB needs the model's expert count to pick a default.
            self.eplb_config.num_redundant_experts = 0

        replicas = self.expert_replica_config
        if replicas.placement == "ring1" and (
            replicas.num_replicas or replicas.load_profile is not None
        ):
            raise ValueError(
                "expert_replica_config placement 'ring1' copies every expert of "
                "the next rank: num_replicas and load_profile must be unset."
            )
        if replicas.enabled:
            if not self.enable_expert_parallel:
                raise ValueError("expert_replica_config needs enable_expert_parallel.")
            if self.enable_eplb:
                raise ValueError("expert_replica_config cannot be combined with EPLB.")
            if self.expert_placement_strategy != "linear":
                raise ValueError(
                    "expert_replica_config needs the linear expert placement, got "
                    f"expert_placement_strategy={self.expert_placement_strategy!r}."
                )
            if replicas.placement == "hot" and not replicas.load_profile:
                raise ValueError(
                    "expert_replica_config.num_replicas needs a load_profile."
                )
        elif replicas.load_profile is not None:
            raise ValueError(
                "expert_replica_config.load_profile is set but num_replicas is 0."
            )

        tp_groups = self.tensor_parallel_group_sizes
        pcp_groups = self.prefill_context_parallel_group_sizes
        dcp_groups = self.decode_context_parallel_group_sizes
        q_proj, attention = ParallelGroup.Q_PROJ, ParallelGroup.ATTENTION
        # Resolve -dcp.attention once so a draft can override the model's DCP.
        self.decode_context_parallel_size = dcp_groups.pop(
            attention, self.decode_context_parallel_size
        )
        shards = {self.decode_context_parallel_size, *dcp_groups.values()} - {1}
        if len(shards) > 1:
            raise ValueError(
                "DCP-sharded KV caches must use the same DCP size. "
                f"Got {sorted(shards)}. Use DCP size 1 for replicated caches."
            )

        tp = self.tensor_parallel_size
        pcp = self.prefill_context_parallel_size
        dcp = self.max_dcp_size
        if pcp == 1:
            # DCP reuses the TP ranks when PCP is disabled.
            if tp % dcp != 0:
                raise ValueError(f"tp_size={tp} must be divisible by dcp_size={dcp}.")
        elif dcp not in (1, pcp, tp * pcp):
            raise ValueError(
                "When PCP is enabled, DCP must be disabled, span the PCP "
                "axis, or span the full TP x PCP axis. "
                f"Got TP={tp}, PCP={pcp}, DCP={dcp}; valid DCP sizes are "
                f"{sorted({1, pcp, tp * pcp})}."
            )

        replicated_q_tp = tp // self.decode_context_parallel_size if pcp == 1 else tp
        if (q_tp := tp_groups.get(q_proj, tp)) not in (tp, replicated_q_tp):
            raise ValueError(f"tp.q_proj={q_tp} must be TP or TP / DCP.")

        # Splitting at the query projection also splits attention.
        if (q_pcp := pcp_groups.get(q_proj, 1)) > 1:
            pcp_groups.setdefault(attention, q_pcp)
        # The attention's TP and PCP ranks are the model's TP ranks.
        attn_tp = tp_groups.pop(attention, None)
        if attn_tp and attn_tp * pcp_groups.setdefault(attention, tp // attn_tp) != tp:
            raise ValueError("tp.attention x pcp.attention must equal tp.")
        for axis, groups in (("tp", tp_groups), ("pcp", pcp_groups)):
            for group, size in groups.items():
                if tp % size:
                    raise ValueError(f"{axis}.{group}={size} must divide tp={tp}.")
        if pcp > 1 and max(pcp_groups.values(), default=1) > 1:
            raise ValueError("-pcp.<group> requires pcp=1.")

        if self.dcp_comm_backend == "flashinfer_a2a_fused" and dcp > 1:
            # Deferred so the FlashInfer import stays off other DCP paths.
            from vllm.utils.flashinfer import has_flashinfer_dcp_a2a_lse_reduce

            if not (current_platform.is_cuda() and has_flashinfer_dcp_a2a_lse_reduce()):
                raise ValueError(
                    "dcp_comm_backend='flashinfer_a2a_fused' requires CUDA and "
                    "FlashInfer >= 0.7.6."
                )

        return self

    def apply_deprecated_dcp_q_replicate(self, model: "ModelConfig") -> None:
        """Set `-tp.q_proj` from `dcp_q_replicate` in models that support it."""
        replicate = self.dcp_q_replicate
        if envs.is_set("VLLM_DCP_Q_REPLICATE"):
            replicate = envs.VLLM_DCP_Q_REPLICATE
        if replicate is None:
            return
        logger.warning_once(
            "--dcp-q-replicate and VLLM_DCP_Q_REPLICATE are deprecated and "
            "will be removed in v0.38.0. Use -tp.q_proj instead."
        )
        supported = {
            "deepseek_v2",
            "deepseek_v3",
            "dots3_note",
            "glm4_moe_lite",
            "kimi_k2",
            "longcat_flash",
        }
        if not current_platform.is_rocm():
            supported |= {"deepseek_v32", "glm_moe_dsa"}
        if (
            model.hf_text_config.model_type not in supported
            or not model.use_mla
            or model.using_transformers_backend()
        ):
            return
        q_tp = self.tensor_parallel_size
        if replicate and self.prefill_context_parallel_size == 1:
            q_tp //= self.decode_context_parallel_size
        self.tensor_parallel_group_sizes.setdefault(ParallelGroup.Q_PROJ, q_tp)

    def for_group(self, group: ParallelGroup | None) -> GroupParallelConfig:
        """The sizes of the layers in parallelism group `group`: each its own, or
        else its parent's (PCP: the model's). The attention's TP size is the
        model's over the TP ranks that split its KV cache or its prefill tokens."""
        pcp = self.prefill_context_parallel_size
        if group is None:
            return GroupParallelConfig(
                tensor_parallel_size=self.tensor_parallel_size,
                prefill_context_parallel_size=pcp,
                decode_context_parallel_size=self.decode_context_parallel_size,
            )
        parent = self.for_group(group.parent)
        tp = self.tensor_parallel_group_sizes.get(group, parent.tensor_parallel_size)
        group_pcp = self.prefill_context_parallel_group_sizes.get(group, 1)
        dcp = self.decode_context_parallel_group_sizes.get(
            group, parent.decode_context_parallel_size
        )
        if group is ParallelGroup.ATTENTION:
            # Under model-wide PCP, DCP spans the PCP ranks before the TP ranks.
            tp //= max(dcp // pcp, group_pcp)
        return GroupParallelConfig(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=max(pcp, group_pcp),
            decode_context_parallel_size=dcp,
        )

    @property
    def max_dcp_size(self) -> int:
        """Ranks that shard the KV caches of the layers that use DCP."""
        group_sizes = self.decode_context_parallel_group_sizes.values()
        return max(self.decode_context_parallel_size, max(group_sizes, default=1))

    def compute_eplb_num_redundant_experts(self, num_logical_experts: int) -> None:
        """Compute and set num_redundant_experts if not explicitly specified.

        This method should be called after ParallelConfig is initialized and
        when the number of logical experts is known (from ModelConfig). With an
        `initial_placement` plan, the plan is checked here and its slot count
        sets (or must match) num_redundant_experts.

        Args:
            num_logical_experts: The number of logical experts from the model.

        """
        # The EP group spans the TP x PCP x DP ranks.
        ep_size = (
            self.tensor_parallel_size
            * self.prefill_context_parallel_size
            * self.data_parallel_size
        )
        if self.enable_eplb and self.eplb_config.initial_placement is not None:
            from vllm.distributed.eplb import initial_placement

            plan = initial_placement.load(
                initial_placement.resolve(self.eplb_config.initial_placement)
            )
            redundant = plan.num_redundant_experts(num_logical_experts, ep_size)
            if self.eplb_config.num_redundant_experts is None:
                self.eplb_config.num_redundant_experts = redundant
            elif self.eplb_config.num_redundant_experts != redundant:
                raise ValueError(
                    f"EPLB initial_placement {plan.path} needs "
                    f"num_redundant_experts={redundant}, got "
                    f"{self.eplb_config.num_redundant_experts}; leave it unset or "
                    f"set it to {redundant}."
                )
            return

        if self.eplb_config.num_redundant_experts is not None:
            # Already explicitly set, don't override
            return

        if self.enable_eplb:
            # Ensure (num_logical_experts + num_redundant_experts) is
            # divisible by ep_size, supporting non-standard ep_size values
            min_redundant = get_min_num_redundant_experts(num_logical_experts, ep_size)
            self.eplb_config.num_redundant_experts = min_redundant
            logger.info_once(
                "EPLB num_redundant_experts not specified, "
                "defaulting to minimum valid value: %d "
                "(num_logical_experts=%d, ep_size=%d)",
                min_redundant,
                num_logical_experts,
                ep_size,
            )

    def set_dcp_defaults(
        self,
        comm_backend: DCPCommBackend = "ag_rs",
        q_replicate: bool = False,
    ) -> None:
        """Fill in the DCP options the user left unset.

        Models can set their preferred DCP settings by calling this from their
        `verify_and_update_config` hook.
        """
        if self.dcp_comm_backend is None:
            self.dcp_comm_backend = comm_backend
        dcp = self.decode_context_parallel_size
        if q_replicate and dcp > 1 and self.prefill_context_parallel_size == 1:
            self.tensor_parallel_group_sizes.setdefault(
                ParallelGroup.Q_PROJ, self.tensor_parallel_size // dcp
            )

    @property
    def world_size_across_dp(self) -> int:
        """Process world size across TP, PCP, PP, and DP."""
        return self.world_size * self.data_parallel_size

    @property
    def use_attention_pcp(self) -> bool:
        """Whether attention is configured to split prefill across TP ranks."""
        sizes = self.prefill_context_parallel_group_sizes
        return sizes.get(ParallelGroup.ATTENTION, 1) > 1

    @property
    def pcp_shard_decode_requests(self) -> bool:
        """Whether PCP can shard decode requests across its ranks.

        PCP-only execution replicates the KV cache, so each decode request can
        have a single PCP owner. DCP shards the KV cache and therefore requires
        every decode request to run on every participating DCP rank.
        """
        return self.prefill_context_parallel_size > 1 and self.max_dcp_size == 1

    @property
    def use_ubatching(self) -> bool:
        return self.enable_dbo or self.ubatch_size > 1

    @property
    def num_ubatches(self) -> int:
        return 2 if self.enable_dbo else self.ubatch_size

    @property
    def local_engines_only(self) -> bool:
        """Client manages local+remote EngineCores in pure internal LB case.
        Client manages local EngineCores in hybrid and external LB case.
        """
        return self.data_parallel_external_lb or self.data_parallel_hybrid_lb

    @property
    def cpu_distributed_timeout(self) -> timedelta | None:
        seconds = self.cpu_distributed_timeout_seconds
        return timedelta(seconds=seconds) if seconds is not None else None

    @property
    def effective_cpu_distributed_timeout(self) -> timedelta | None:
        """The timeout cpu groups operate with right now: the configured
        value, except under FT before steady state, where group timeouts
        are deferred because uneven rank startup would trip them."""
        if self.enable_fault_tolerance:
            from vllm.distributed.utils import steady_state_entered

            if not steady_state_entered():
                return None
        return self.cpu_distributed_timeout

    def get_next_dp_init_port(self) -> int:
        """We might need to initialize process groups in multiple
        processes that is related to data parallelism,
        e.g. both in the worker and in the engine, which
        can live in different processes. To avoid port conflicts, we
        pop a new port from the prepared port list each time we need to
        initialize a new process group related to data parallelism.
        """
        if self._data_parallel_master_port_list:
            answer = self._data_parallel_master_port_list.pop()
        else:
            answer = self.data_parallel_master_port
            self.data_parallel_master_port += 1

        return answer

    def _pick_stateless_dp_port(self) -> tuple[int, socket.socket | None]:
        """Return `(port, listen_socket)` for DP group init.

        With a coord store, rank 0 binds a socket and publishes the port;
        others read it.  Without one, pops a pre-allocated port and
        returns `listen_socket=None`.
        """
        if not self._coord_store_port:
            return self.get_next_dp_init_port(), None

        from vllm.distributed.utils import get_cached_tcp_store_client

        store = get_cached_tcp_store_client(
            self.data_parallel_master_ip, self._coord_store_port
        )

        key = "dp_master_port"
        if self.data_parallel_rank == 0:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind((self.data_parallel_master_ip, 0))
            s.listen()
            port = s.getsockname()[1]
            store.set(key, str(port).encode())
            return port, s
        else:
            return int(store.get(key).decode()), None

    @overload
    def stateless_init_dp_group(
        self, return_store: Literal[False] = ...
    ) -> ProcessGroup: ...
    @overload
    def stateless_init_dp_group(
        self, return_store: Literal[True] = ...
    ) -> tuple[ProcessGroup, Store]: ...
    def stateless_init_dp_group(
        self, return_store: bool = False
    ) -> ProcessGroup | tuple[ProcessGroup, Store]:
        from vllm.distributed.utils import (
            stateless_init_torch_distributed_process_group,
        )

        # Under FT, startup-created groups get no configured timeout: uneven
        # rank startup would trip it. The sentinel applies it after startup.
        timeout = self.effective_cpu_distributed_timeout

        # Without a coordination store every rank derives the same initial
        # port. Rebinding on the leader would leave peers waiting on the stale
        # port, so fail fast rather than allowing a leader-only retry.
        port, listen_socket = self._pick_stateless_dp_port()
        # use gloo since the engine process might not have cuda device
        return stateless_init_torch_distributed_process_group(
            self.data_parallel_master_ip,
            port,
            self.data_parallel_rank,
            self.data_parallel_size,
            backend="gloo",
            return_store=return_store,
            listen_socket=listen_socket,
            timeout=timeout,
        )

    # The all_reduce at the end of attention (during o_proj) means that
    # inputs are replicated across each rank of the tensor parallel group.
    # If using expert-parallelism, replicated tokens results in useless
    # duplicate computation and communication.
    #
    # In this case, ensure the input to the experts is sequence parallel
    # to avoid the excess work.
    #
    @property
    def use_sequence_parallel_moe(self) -> bool:
        return (
            self.all2all_backend
            in (
                "allgather_reducescatter",
                "deepep_high_throughput",
                "deepep_low_latency",
                "deepep_v2",
                "mooncake_ep_v2",
                "flashinfer_nvlink_one_sided",
                "passthrough",
                "mori_high_throughput",
                "mori_low_latency",
                "mori",
                "nixl_ep",
                "mooncake_ep",
            )
            and self.enable_expert_parallel
            and self.tensor_parallel_size > 1
            and self.data_parallel_size > 1
        )

    @property
    def use_all2all(self) -> bool:
        return (
            self.data_parallel_size > 1
            or self.use_sequence_parallel_moe
            or (self.enable_expert_parallel and self.prefill_context_parallel_size > 1)
        )

    @property
    def use_batched_dp_moe(self) -> bool:
        # Every backend emitting the batched activation format belongs here.
        return (
            self.all2all_backend
            in (
                "deepep_low_latency",
                "nixl_ep",
                "mooncake_ep",
                "alltoall_batched",
            )
            and self.enable_expert_parallel
            and self.data_parallel_size > 1
        )

    @property
    def node_rank_within_dp(self) -> int:
        return self.node_rank % self.nnodes_within_dp

    @property
    def nnodes_within_dp(self) -> int:
        """Number of nodes one DP replica spans.

        External LB pins `data_parallel_size_local` to 1, so the ratio
        rounds down to 0 once DP replicas outnumber nodes. A replica that
        does not span nodes still occupies exactly one.
        """
        if self.nnodes == 1:
            return 1
        data_parallel_node_size = (
            self.data_parallel_size // self.data_parallel_size_local
        )
        nnodes_within_dp = self.nnodes // data_parallel_node_size
        if self.data_parallel_external_lb:
            return max(nnodes_within_dp, 1)
        if self.nnodes % data_parallel_node_size != 0:
            raise ValueError(
                "Invalid data parallel configuration: "
                f"nnodes ({self.nnodes}) must be divisible by the number of "
                "data parallel node groups "
                f"({data_parallel_node_size} = data_parallel_size "
                f"{self.data_parallel_size} / data_parallel_size_local "
                f"{self.data_parallel_size_local})"
            )
        return nnodes_within_dp

    @property
    def local_world_size(self) -> int:
        return self.world_size // self.nnodes_within_dp

    def get_local_gpu_index(
        self, local_rank: int, dp_local_rank: int | None = None
    ) -> int:
        """Map a worker's local rank to its host-local logical GPU index."""
        if (
            self.distributed_executor_backend not in ("ray", "external_launcher")
            and self.data_parallel_backend != "ray"
            and self.nnodes_within_dp == 1
        ):
            if dp_local_rank is None:
                dp_local_rank = self.data_parallel_rank_local
                if dp_local_rank is None:
                    dp_local_rank = self.data_parallel_index
            return local_rank + dp_local_rank * self.world_size
        return local_rank

    @staticmethod
    def has_unfinished_dp(dp_group: ProcessGroup, has_unfinished: bool) -> bool:
        tensor = torch.tensor([has_unfinished], dtype=torch.int32, device="cpu")
        # dp rank 0: has_unfinished_seqs=True
        # dp rank 1: has_unfinished_seqs=False
        # aggregated: has_unfinished_seqs=True
        # so this is an OR operation, i.e. MAX in integers
        torch.distributed.all_reduce(tensor, op=ReduceOp.MAX, group=dp_group)
        aggregated_has_unfinished = bool(tensor.item())
        return aggregated_has_unfinished

    def sync_dp_state(
        self,
        dp_group: ProcessGroup,
        has_unfinished: bool,
        pending_pause: bool,
        scheduler_state: Sequence[float] | None = None,
    ) -> tuple[bool, bool, list[list[float]] | None]:
        """Combined all-reduce for DP state synchronization.

        Uses a single SUM all-reduce on a 2-element tensor:
          `[0]` = 1 if this rank has unfinished work, else 0.
                SUM > 0 ≡ logical OR across ranks -> any rank has work.
          `[1]` = 1 if this rank has a pending pause request, else 0.
                SUM == dp_size ≡ all ranks reached pause consensus.

        has_unfinished_global is true if any rank has unfinished work,
        or if some ranks are waiting for a pause consensus.

        `scheduler_state`, if given, is all-gathered in the same all-reduce:
        each rank writes it into its own slot of a zeroed
        `[dp_size, len(scheduler_state)]` block appended to the tensor. Every
        rank must pass a sequence of the same length.

        Returns:
            (has_unfinished_global, pause_consensus, scheduler_states), where
            scheduler_states holds every rank's `scheduler_state` in rank
            order, or is None when not given.

        """
        dp_size = dp_group.size()
        if scheduler_state is None:
            tensor = torch.tensor(
                [int(has_unfinished), int(pending_pause)],
                dtype=torch.int32,
                device="cpu",
            )
        else:
            n = len(scheduler_state)
            buf = [0.0] * (2 + dp_size * n)
            buf[0] = float(has_unfinished)
            buf[1] = float(pending_pause)
            start = 2 + dp_group.rank() * n
            buf[start : start + n] = scheduler_state
            tensor = torch.tensor(buf, dtype=torch.float64, device="cpu")
        cpu_all_reduce_(tensor, dp_group, timeout=self.cpu_distributed_timeout)
        scheduler_states = (
            None if scheduler_state is None else tensor[2:].view(dp_size, n).tolist()
        )
        pause_count = int(tensor[1].item())
        has_unfinished_global = tensor[0].item() > 0 or pause_count % dp_size != 0
        return has_unfinished_global, pause_count == dp_size, scheduler_states

    @staticmethod
    def sync_kv_cache_memory_size(dp_group: ProcessGroup, kv_cache_memory: int) -> int:
        if kv_cache_memory == -1:
            kv_cache_memory = torch.iinfo(torch.int64).max
        tensor = torch.tensor([kv_cache_memory], dtype=torch.int64, device="cpu")
        # we cannot use broadcast for stateless dp group since it depends
        # on global rank
        torch.distributed.all_reduce(tensor, op=ReduceOp.MIN, group=dp_group)
        return tensor.item()

    def compile_factors(self) -> CompileFactors:
        """Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.

        This hash is also used for DP worker configuration validation
        to prevent hangs from mismatched collective communication patterns.

        WARNING: Whenever a new field is added to this config, add it to
        `ignored_factors` if it does not affect the computation graph.
        """
        ignored_factors = {
            # Derived/runtime topology, networking, or launch details
            "data_parallel_rank",
            "data_parallel_rank_local",
            "data_parallel_size_local",
            "data_parallel_index",
            "data_parallel_backend",
            "data_parallel_external_lb",
            "data_parallel_hybrid_lb",
            "data_parallel_master_ip",
            "data_parallel_master_port",
            "_data_parallel_master_port_list",
            "_coord_store_port",
            "data_parallel_rpc_port",
            "data_parallel_coordinator_startup_timeout_seconds",
            "rank",
            "master_addr",
            "master_port",
            "node_rank",
            "nnodes",
            "max_parallel_loading_workers",
            "distributed_timeout_seconds",
            "cpu_distributed_timeout_seconds",
            "all2all_timeout_seconds",
            "disable_custom_all_reduce",
            "enable_shm_tensor_arena",
            "ray_workers_use_nsight",
            "ray_runtime_env",
            "placement_group",
            "distributed_executor_backend",
            "worker_cls",
            "worker_extension_cls",
            "_api_process_count",
            "_api_process_rank",
            # NUMA binding is per-rank host-side memory locality; it does
            # not affect collective-communication semantics. When numa_bind
            # is enabled with auto-detection, each DP rank stores its own
            # NUMA node in numa_bind_nodes (see vllm/utils/numa_utils.py
            # `_get_numa_node`), which would otherwise diverge the DP hash.
            "numa_bind",
            "_numa_bind_auto",
            "_pcp_attention_auto",
            # all2all_backend itself is hashed.
            "_all2all_backend_auto_one_sided",
            "numa_bind_nodes",
            "numa_bind_cpus",
            "assigned_physical_gpu_ids",
            "assigned_visible_device_ids",
        }

        return get_compile_factors(self, ignored_factors)

    def __post_init__(self) -> None:
        # Continue with the rest of the initialization
        self.world_size = (
            self.pipeline_parallel_size
            * self.tensor_parallel_size
            * self.prefill_context_parallel_size
        )

        if self.distributed_executor_backend == "external_launcher":
            logger.info("Using external launcher for distributed inference.")
            self.world_size *= self.data_parallel_size

        if self.enable_elastic_ep:
            if not self.enable_eplb:
                raise ValueError("Elastic EP is only supported with enable_eplb=True.")
            if self.pipeline_parallel_size > 1:
                raise ValueError(
                    "Elastic EP is not supported with pipeline parallelism "
                    f"(pipeline_parallel_size={self.pipeline_parallel_size})."
                )
            if self.data_parallel_hybrid_lb:
                raise NotImplementedError(
                    "Elastic EP is not compatible with data_parallel_hybrid_lb. "
                    "Elastic EP supports a single API server/core client path "
                    "or data_parallel_external_lb, but not hybrid load balancing."
                )
            # NIXL is only required by the CUDA async-EPLB path; other
            # platforms route elastic EP to their own communicators.
            if self.eplb_config.use_async and not current_platform.is_out_of_tree():
                from vllm.distributed.nixl_utils import is_nixl_available

                if not is_nixl_available():
                    raise ValueError(
                        "Elastic EP with async EPLB requires the NIXL "
                        "package. Either install NIXL or set "
                        "--eplb-config.use_async=false."
                    )

        if self.data_parallel_size > 1 or self.data_parallel_size_local == 0:
            # Data parallel was specified in the engine args.
            if self.distributed_executor_backend == "external_launcher":
                # For external launcher,
                # we need to set the data parallel rank automatically
                self.data_parallel_rank = int(os.environ["RANK"]) // (
                    self.world_size // self.data_parallel_size
                )
                logger.info(
                    "Set data_parallel_rank to %d automatically.",
                    self.data_parallel_rank,
                )
            if not self.enable_elastic_ep:
                if not self._data_parallel_master_port_list:
                    self._data_parallel_master_port_list = get_open_ports_list(5)
                self.data_parallel_master_port = (
                    self._data_parallel_master_port_list.pop()
                )

            if not (0 <= self.data_parallel_rank < self.data_parallel_size):
                raise ValueError(
                    f"data_parallel_rank ({self.data_parallel_rank})"
                    f" must be in the range [0, {self.data_parallel_size})"
                )
        else:
            # Otherwise fall back to env vars (e.g. for offline SPMD case).
            self.data_parallel_size = envs.VLLM_DP_SIZE
            self.data_parallel_rank = envs.VLLM_DP_RANK
            self.data_parallel_rank_local = envs.VLLM_DP_RANK_LOCAL
            self.data_parallel_master_ip = envs.VLLM_DP_MASTER_IP
            self.data_parallel_master_port = envs.VLLM_DP_MASTER_PORT

            if self.data_parallel_size > 1 and self.is_moe_model is False:
                raise ValueError(
                    "Offline data parallel mode is not supported/useful"
                    " for dense models."
                )

        max_dp_size = self.elastic_ep_max_dp_size
        self.elastic_ep_max_dp_size = (
            max_dp_size
            if self.enable_elastic_ep and max_dp_size is not None
            else self.data_parallel_size
        )
        if self.elastic_ep_max_dp_size < self.data_parallel_size:
            raise ValueError(
                "--elastic-ep-max-dp-size must be greater than or equal to "
                f"the initial data_parallel_size ({self.data_parallel_size})."
            )

        self.data_parallel_index = self.data_parallel_rank

        if self.distributed_executor_backend == "external_launcher":
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
            logger.info("Disabling V1 multiprocessing for external launcher.")

        if self.distributed_executor_backend is None and self.world_size_across_dp > 1:
            # We use multiprocessing by default if world_size fits on the
            # current node and we aren't in a ray placement group.

            from vllm.v1.executor import ray_utils

            backend: DistributedExecutorBackend = "mp"
            ray_found = ray_utils.ray_is_available()
            if current_platform.is_tpu() and envs.VLLM_XLA_USE_SPMD:
                backend = "uni"
            elif current_platform.is_cuda() and self.nnodes > 1:
                backend = "mp"
            elif (
                current_platform.is_cuda()
                and current_platform.device_count() < self.world_size
            ):
                gpu_count = current_platform.device_count()
                raise ValueError(
                    f"World size ({self.world_size}) is larger than the number of "
                    f"available GPUs ({gpu_count}) in this node. If this is "
                    "intentional and you are using:\n"
                    "- ray, set '--distributed-executor-backend ray'.\n"
                    "- multiprocessing, set '--nnodes' appropriately."
                )
            elif self.data_parallel_backend == "ray":
                logger.info(
                    "Using ray distributed inference because "
                    "data_parallel_backend is ray"
                )
                backend = "ray"
            elif ray_found:
                if self.placement_group:
                    backend = "ray"
                else:
                    from ray import is_initialized as ray_is_initialized

                    if ray_is_initialized():
                        from ray.util import get_current_placement_group

                        if get_current_placement_group():
                            backend = "ray"
            self.distributed_executor_backend = backend
            logger.debug("Defaulting to use %s for distributed inference", backend)

        if self.distributed_executor_backend is None and self.world_size == 1:
            self.distributed_executor_backend = "uni"

        if self.max_parallel_loading_workers is not None:
            logger.warning(
                "max_parallel_loading_workers is currently "
                "not supported and will be ignored."
            )
        allowed_backends = ("mp", "uni", "external_launcher")
        if (
            self.distributed_executor_backend not in allowed_backends
            and self.nnodes > 1
        ):
            raise ValueError(
                "nnodes > 1 can only be set when distributed executor "
                "backend is mp, uni or external_launcher."
            )

        if self.enable_eplb:
            current_platform.check_and_update_eplb_config(self)

    @property
    def use_ray(self) -> bool:
        return self.distributed_executor_backend == "ray" or (
            isinstance(self.distributed_executor_backend, type)
            and getattr(self.distributed_executor_backend, "uses_ray", False)
        )

    @model_validator(mode="after")
    def _verify_args(self) -> Self:
        # Lazy import to avoid circular import
        from vllm.v1.executor import Executor

        if (
            self.distributed_executor_backend is not None
            and not isinstance(self.distributed_executor_backend, str)
            and not (
                isinstance(self.distributed_executor_backend, type)
                and issubclass(self.distributed_executor_backend, Executor)
            )
        ):
            raise ValueError(
                "Unrecognized distributed executor backend "
                f"{self.distributed_executor_backend}. Supported "
                "values are 'ray', 'mp' 'uni', 'external_launcher', "
                " custom Executor subclass or its import path."
            )
        if self.use_ray:
            from vllm.v1.executor import ray_utils

            ray_utils.assert_ray_available()

        if not current_platform.use_custom_allreduce():
            self.disable_custom_all_reduce = True
            logger.debug(
                "Disabled the custom all-reduce kernel because it is not "
                "supported on current platform."
            )
        if self.ray_workers_use_nsight and not self.use_ray:
            raise ValueError(
                "Unable to use nsight profiling unless workers run with Ray."
            )

        # A batch below one token per microbatch cannot be split, so the
        # thresholds have to keep it out rather than the split having to cope.
        if self.use_ubatching and (
            min(self.dbo_decode_token_threshold, self.dbo_prefill_token_threshold)
            < self.num_ubatches
        ):
            raise ValueError(
                "dbo_decode_token_threshold and dbo_prefill_token_threshold must "
                f"be at least the number of microbatches ({self.num_ubatches})."
            )

        # VllmConfig checks for model and MoE backend exceptions once the
        # communication backend has been resolved.
        single_dp_rank_tp = (
            self.tensor_parallel_size > 1 and self.data_parallel_size == 1
        )
        if self.dbo_schedule is None:
            # TODO: Tune dbo_prefill_token_threshold and
            # dbo_decode_token_threshold before enabling all-reduce-overlap by
            # default for TP+EP on one DP rank. Keep the existing default
            # (dispatch-combine-overlap) for TP+EP until threshold tuning avoids
            # decode and short-prompt prefill regressions.
            self.dbo_schedule = (
                "all-reduce-overlap"
                if single_dp_rank_tp and not self.enable_expert_parallel
                else "dispatch-combine-overlap"
            )
        elif self.dbo_schedule == "all-reduce-overlap" and not single_dp_rank_tp:
            raise ValueError(
                "dbo_schedule=all-reduce-overlap needs tensor parallelism on one "
                "DP rank."
            )

        return self

    def reconfigure_for_independent_dp_rank(self) -> None:
        """Reconfigure for a single independent non-MoE DP rank."""
        # Capture these before changing DP fields.
        nnodes = self.nnodes_within_dp
        node_rank = self.node_rank_within_dp
        self.data_parallel_size = 1
        self.data_parallel_size_local = 1
        self.data_parallel_rank = 0
        self.nnodes = nnodes
        self.node_rank = node_rank


def resolve_mori_all2all(
    parallel_config: ParallelConfig,
    model_config: "ModelConfig | None",
    moe_backend: str,
    lsa_spans_hosts: bool = False,
    sdma_picks_epv1: bool = True,
    validated_arch: bool = True,
) -> None:
    """Resolve whether the "mori" all2all backend runs MoRI EPv2 or EPv1.

    An unset `VLLM_MORI_EP_V2` prefers EPv2 and falls back to EPv1 where EPv2
    is unsupported, an explicit true keeps EPv2 regardless, and false selects
    EPv1. `lsa_spans_hosts` says whether a CCO-LSA team can span hosts (e.g.
    gfx1250's UALink vPOD). `sdma_picks_epv1` says whether `MORI_ENABLE_SDMA=1`
    selects EPv1; gfx1250 keeps EPv2 under SDMA. `validated_arch` says whether
    EPv2 is validated on this GPU.
    """
    if parallel_config.all2all_backend != "mori":
        return
    if parallel_config.mori_ep_v2 is None:
        parallel_config.mori_ep_v2 = _resolve_mori_ep_v2(
            parallel_config,
            model_config,
            moe_backend,
            lsa_spans_hosts,
            sdma_picks_epv1,
            validated_arch,
        )
    logger.info_once("MoRI all2all: EP%s", "v2" if parallel_config.mori_ep_v2 else "v1")


def _resolve_mori_ep_v2(
    parallel_config: ParallelConfig,
    model_config: "ModelConfig | None",
    moe_backend: str,
    lsa_spans_hosts: bool,
    sdma_picks_epv1: bool,
    validated_arch: bool,
) -> bool:
    if envs.VLLM_MORI_EP_V2 is False:
        return False
    reason = _mori_epv2_unsupported_reason(
        parallel_config,
        model_config,
        moe_backend,
        lsa_spans_hosts,
        sdma_picks_epv1,
        validated_arch,
    )
    if reason is None:
        return True
    if envs.VLLM_MORI_EP_V2:
        logger.warning(
            "VLLM_MORI_EP_V2=1 is set explicitly, so MORI EPv2 is used even "
            "though it does not support %s.",
            reason,
        )
        return True
    logger.warning(
        "MORI EPv2 does not support %s; falling back to MORI EPv1. "
        "Set VLLM_MORI_EP_V2=1 to force EPv2, or 0 to select EPv1.",
        reason,
    )
    return False


# Used only when the launch layout cannot tell whether EP spans hosts.
_MORI_GPUS_PER_HOST = 8


def _ep_spans_hosts(parallel_config: ParallelConfig, ep_size: int) -> bool:
    if parallel_config.nnodes_within_dp > 1:
        return True
    if (
        parallel_config.data_parallel_external_lb
        or parallel_config.data_parallel_backend == "ray"
    ):
        # Each launch only knows its own DP ranks.
        return ep_size > _MORI_GPUS_PER_HOST
    return parallel_config.data_parallel_size_local < parallel_config.data_parallel_size


def _mori_epv2_unsupported_reason(
    parallel_config: ParallelConfig,
    model_config: "ModelConfig | None",
    moe_backend: str,
    lsa_spans_hosts: bool,
    sdma_picks_epv1: bool,
    validated_arch: bool,
) -> str | None:
    from vllm.utils.import_utils import mori_epv2_unavailable_reason

    reason = mori_epv2_unavailable_reason()
    if reason is not None:
        return f"this MoRI ({reason}; upgrade MoRI)"
    if not validated_arch:
        return "this GPU (EPv2 is validated on gfx950 and gfx1250)"
    ep_size = (
        parallel_config.tensor_parallel_size
        * parallel_config.data_parallel_size
        * parallel_config.prefill_context_parallel_size
    )
    # A guess before startup; MoriEPv2All2AllManager checks the actual
    # CCO-LSA team.
    if not lsa_spans_hosts and _ep_spans_hosts(parallel_config, ep_size):
        return f"ep_size={ep_size} across hosts (EPv2 needs one host)"
    sdma = os.environ.get("MORI_ENABLE_SDMA", "0").lower() in ("1", "true")
    if sdma and sdma_picks_epv1:
        return "MORI_ENABLE_SDMA=1 (SDMA is EPv1-only)"
    if moe_backend == "aiter_mega_moe":
        return "moe_backend=aiter_mega_moe (MegaMoE runs on MoRI EPv1 shmem)"
    if model_config is not None and model_config.dtype != torch.bfloat16:
        return f"dtype={model_config.dtype} (EPv2 requires bfloat16)"
    if model_config is not None and _quantizes_activations_per_tensor(model_config):
        return "per-tensor FP8 activations (AITER cannot quantize them after dispatch)"
    return None


def _quantizes_activations_per_tensor(model_config: "ModelConfig") -> bool:
    # Under EPv2 AITER quantizes the received rows itself, which its per-tensor
    # quant does not support. Other formats are caught at kernel set-up.
    method = getattr(model_config, "quantization", None)
    arch_config = getattr(model_config, "model_arch_config", None)
    quant_cfg = getattr(arch_config, "quantization_config", None)
    if not isinstance(quant_cfg, dict):
        quant_cfg = {}
    if method == "fp8":
        return not quant_cfg.get("weight_block_size")
    if method == "modelopt":
        return quant_cfg.get("quantization", quant_cfg).get("quant_algo") == "FP8"
    if method == "compressed-tensors":
        groups = (quant_cfg.get("config_groups") or {}).values()
        acts = [group.get("input_activations") or {} for group in groups]
        per_tensor = [
            a.get("strategy") == "tensor" for a in acts if a.get("type") == "float"
        ]
        return any(per_tensor)
    if method == "quark":
        global_cfg = quant_cfg.get("global_quant_config") or {}
        inputs = global_cfg.get("input_tensors") or {}
        dtype = str(inputs.get("dtype", ""))
        return inputs.get("qscheme") == "per_tensor" and dtype.startswith("fp8")
    return False
