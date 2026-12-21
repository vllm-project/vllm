# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert parallelism load balancer (EPLB) metrics and states.

# Glossary

- **Logical Expert**: An expert that is part of the model's logical structure.
  It holds a set of weights and is replicated across multiple physical
  experts.
- **Redundant Expert**: To achieve load balancing, for some popular logical
  experts, we create additional copies of the expert weights. During inference,
  each of these copies can be routed to by the same set of tokens.
- **Physical Expert**: An expert that is instantiated on a specific device.
  It is a replica of a logical expert and can be rearranged across devices.
  I.e., one logical expert may have multiple sets of weights initialized on
  different devices, and each of these sets is a physical expert.
- **Local Physical Expert**: A physical expert that is instantiated on the
  current device.

For example: DeepSeek-R1 has 256 logical experts, so each MoE layer
has 256 sets of linear layer weights in the model parameters. If we add 32
redundant experts, DeepSeek-R1 will have 256 + 32 = 288 physical experts in
total. And when deploying, we'll have 288 sets of linear layer weights for each
MoE layer. If we have 32 EP ranks, then each GPU will hold 288 / 32 = 9 local
physical experts.
"""

import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.distributed import ProcessGroup, all_gather_into_tensor, all_reduce

import vllm.envs as envs
from vllm.config import ModelConfig, ParallelConfig
from vllm.config.utils import hash_config_cached
from vllm.distributed.parallel_state import (
    GroupCoordinator,
    get_ep_group,
    get_eplb_group,
    get_node_count,
    in_the_same_node_as,
)
from vllm.distributed.stateless_coordinator import StatelessGroupCoordinator
from vllm.distributed.utils import StatelessProcessGroup
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import MixtureOfExperts
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import PIN_MEMORY

from .async_worker import start_async_worker
from .eplb_communicator import EplbCommunicator, create_eplb_communicator
from .eplb_utils import CpuGpuEvent
from .policy import EPLB_POLICIES, AbstractEplbPolicy, EplbStats, PhasedEplbStats
from .policy_process import EplbPolicyProcess
from .rebalance_execute import (
    AsyncEplbLayerResult,
    copy_rows,
    move_from_buffer,
    rearrange_expert_weights_inplace,
)

logger = init_logger(__name__)


# A step interval this large means the deployment never intends to re-plan;
# treat it as "placement is pinned" rather than as a very slow cadence.
_REARRANGEMENT_EFFECTIVELY_DISABLED = 1_000_000


def _compute_eplb_load_stats(
    num_tokens_per_rank: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    avg_tokens = num_tokens_per_rank.mean(dim=1).sum()
    max_tokens = num_tokens_per_rank.max(dim=1).values.sum()
    return avg_tokens, max_tokens


def _rank_load_imbalance(
    logical_loads: torch.Tensor,
    physical_to_logical_map: torch.Tensor,
    ep_size: int,
) -> float:
    """Per-layer rank load imbalance of a placement: the sum over layers of the
    busiest rank's load divided by the sum over layers of the mean rank load.

    Each MoE layer waits for its busiest rank, so the sum of per-layer maxima
    tracks MoE time. Summing the load over layers before taking the max would
    let hot spots on different ranks in different layers cancel out.

    Args:
        logical_loads: Load per logical expert, [num_layers, num_logical].
        physical_to_logical_map: [num_layers, num_physical], all entries valid.
        ep_size: Number of EP ranks; the physical slots split evenly over them.

    """
    loads = logical_loads.float()
    mapping = physical_to_logical_map.to(device=loads.device, dtype=torch.long)
    replica_counts = torch.zeros_like(loads)
    replica_counts.scatter_add_(
        dim=1, index=mapping, src=torch.ones_like(mapping, dtype=loads.dtype)
    )
    loads_per_replica = torch.gather(
        loads / replica_counts.clamp_min(1), dim=1, index=mapping
    )
    loads_per_rank = loads_per_replica.reshape(loads.shape[0], ep_size, -1).sum(-1)
    mean_load = loads_per_rank.mean(dim=1).sum()
    if mean_load == 0:
        return 1.0

    return (loads_per_rank.max(dim=1).values.sum() / mean_load).item()


def _planning_stats(
    window: torch.Tensor,
    topology: tuple[int, int, int, int],
    prefill: torch.Tensor | None,
) -> EplbStats:
    """Planning input; `topology` is (replicas, groups, nodes, GPUs)."""
    if prefill is None:
        return EplbStats(window, *topology)
    return PhasedEplbStats(window, *topology, prefill)


def _initial_physical_to_logical_map(model: MixtureOfExperts) -> torch.Tensor | None:
    """The placement the model loaded its weights in, if it is not the default.

    A model that loads its experts in a given placement (`initial_placement`)
    defines `initial_physical_to_logical_map()`, returning a CPU int64 tensor
    `[num_moe_layers, num_physical_experts]` with the logical expert of each
    physical slot (slot `p` on EP rank `p // num_local_physical_experts`), or
    None for the default placement.
    """
    fn = getattr(model, "initial_physical_to_logical_map", None)
    initial = fn() if callable(fn) else None
    if initial is None:
        return None
    initial = initial.to(device="cpu", dtype=torch.int64)
    expected = (model.num_moe_layers, model.num_physical_experts)
    if tuple(initial.shape) != expected:
        raise ValueError(
            f"initial_physical_to_logical_map has shape {tuple(initial.shape)}, "
            f"expected {expected}"
        )
    if bool(((initial < 0) | (initial >= model.num_logical_experts)).any()):
        raise ValueError("initial_physical_to_logical_map holds an invalid expert")
    counts = torch.zeros(
        (expected[0], model.num_logical_experts), dtype=torch.int64
    ).scatter_add_(1, initial, torch.ones_like(initial))
    if bool((counts == 0).any()):
        raise ValueError("initial_physical_to_logical_map leaves a logical expert out")
    return initial


@dataclass(slots=True)
class EplbModelState:
    """EPLB metrics."""

    physical_to_logical_map: torch.Tensor
    """
    Mapping from physical experts to logical experts.

    Shape: (num_moe_layers, num_physical_experts)

    # Example

    For a 2-layer MoE model with 6 physical experts and 4 logical experts on 3
    EP ranks, the mapping could look like this:

    ```
    [[0, 1, 2, 3, 0, 1],
     [0, 2, 0, 1, 0, 3]]
    ```
    """
    physical_to_logical_map_buffer: torch.Tensor
    """Maximum-capacity buffer backing `physical_to_logical_map`."""
    logical_to_physical_map: torch.Tensor
    """
    Mapping from logical experts to physical experts.

    This is a sparse matrix, where -1 indicates no mapping.

    Shape: (num_moe_layers, num_logical_experts, num_redundant_experts + 1)

    # Example

    For a 2-layer MoE model with 6 physical experts and 4 logical experts on 3
    EP ranks, the mapping could look like this:

    ```
    [[[0, 4, -1],
      [1, 5, -1],
      [2, -1, -1],
      [3, -1, -1]],
     [[0, 2, 4],
      [3, -1, -1],
      [1, -1, -1],
      [5, -1, -1]]]
    ```
    """
    logical_replica_count: torch.Tensor
    """
    Number of replicas for each logical expert.
    This is exactly the non-`-1` count in the `logical_to_physical_map`.

    Shape: (num_moe_layers, num_logical_experts)

    # Example
    For a 2-layer MoE model with 6 physical experts and 4 logical experts on 3
    EP ranks, the count could look like this:

    ```
    [[2, 2, 1, 1],
     [3, 1, 1, 1]]
    """

    expert_load_pass: torch.Tensor
    """
    Expert load during this forward pass. 
    We use the token count each expert processes as the load.

    Shape: (num_moe_layers, num_physical_experts)
    """
    expert_load_pass_buffer: torch.Tensor
    """Maximum-capacity buffer backing `expert_load_pass`."""
    expert_load_window: torch.Tensor
    """
    A sliding window of expert load.

    Shape: (window_size, num_moe_layers, num_physical_experts)

    NOTE: The expert_load_view now records load for all physical experts
    rather than just local experts. This ensures consistent load statistics
    across different dispatch methods (naive all-to-all, DeepEP).
    The recorded load will be multiplied by dp_size when using naive all-to-all
    due to each DP rank contributing the same token set to the calculation.
    See:
    https://github.com/vllm-project/vllm/pull/22167#pullrequestreview-3086143856
    """
    last_expert_load: torch.Tensor
    """Global logical-expert totals from the last reshuffle; equal demand initially."""
    model_name: str
    model: MixtureOfExperts
    expert_buffer: list[torch.Tensor]
    """
    The buffer to store the expert weights during transfer.
    """
    rebalanced: bool
    """
    This flag is only used when running Async EPLB. It is set to True by the main thread
    after the new expert maps have been computed. This indicates that the async worker
    should start transferring weights. move_to_workspace sets this flag to False when
    all weights have been transferred and the new map has been successfully committed.

    rebalanced relies on the GIL to synchronize access between the main thread and
    the async worker.
    """
    eplb_stats: EplbStats | None
    """
    EPLB stats for the model.
    """
    device_index: int | None
    """
    Device index for the async EPLB worker thread.
    """
    communicator: EplbCommunicator | None
    """
    The communicator for expert weight transfers; None without rebalancing.
    """
    pending_result: AsyncEplbLayerResult | None = None
    """
    Set by the async worker after all writes to expert_buffer are done. Consumed
    and reset to None by the main thread in move_to_workspace() after the contents of
    expert_buffer have been transferred out. At most one result is pending at a time.

    pending_result relies on the GIL to synchronize access between the main thread and
    the async worker.
    """
    num_committed_layers: int = 0
    """
    Number of layers committed by move_to_workspace in the current async EPLB
    rearrangement.
    """
    worker_progress: int = -1
    """
    Async worker progress in the current rearrangement, written by the worker:
    2 * layer while transferring the layer, plus 1 once it is published. -1
    until the worker starts the first layer.
    """
    num_unpadded_tokens_tensors: list[torch.Tensor] | None = None
    """
    Per-ubatch scalar int32 tensors holding the number of real (non-padding)
    tokens.  Allocated once in `EplbState.add_model` so that device
    pointers remain stable across CUDA-graph replays.  The router kernel
    indexes this list with `dbo_current_ubatch_id()`.
    """

    def _commit_eplb_maps_for_layer(
        self,
        new_physical_to_logical_map: torch.Tensor,
        layer: int,
    ) -> None:
        """Per-layer version of _commit_eplb_maps used by the sync portion of
        async EPLB. Copies all of the new_* maps into this model state. After
        this function completes, the new mappings will become the current
        mappings and will be visible to the model.
        """
        # Commit physical_to_logical_map
        src = new_physical_to_logical_map
        dst = self.physical_to_logical_map[layer]
        assert src.shape == dst.shape, (
            "The number of physical experts must stay the same while running "
            "Async EPLB. "
            f"Current number of physical experts: {dst.shape[0]}. New number of "
            "physical "
            f"experts {src.shape[0]}."
        )
        if PIN_MEMORY and src.is_cpu:
            src = src.new_empty(src.shape, pin_memory=True).copy_(src)
        dst.copy_(src, non_blocking=True)

        num_logical_experts = self.logical_to_physical_map.shape[1]
        new_logical, new_replica_count = compute_logical_maps(src, num_logical_experts)
        # Commit logical_to_physical_map
        _pad_out_tensor(src=new_logical, dst=self.logical_to_physical_map[layer])

        # Commit logical_replica_count
        src = new_replica_count
        dst = self.logical_replica_count[layer]
        assert src.shape == dst.shape
        if PIN_MEMORY:
            src = src.pin_memory()
        dst.copy_(src, non_blocking=True)

    def _commit_eplb_maps(
        self,
        new_physical_to_logical_map: torch.Tensor,
    ) -> None:
        """Copies all of the new_* maps into self. After this function completes,
        the new mappings will become the current mappings and will be visible to the
        model.
        """
        # Commit physical_to_logical_map
        src = new_physical_to_logical_map
        dst = self.physical_to_logical_map

        if PIN_MEMORY and src.is_cpu:
            src = src.new_empty(src.shape, pin_memory=True).copy_(src)
        # When the number of physical experts changes, refresh the active map view to
        # cover the new size before copying it.
        if src.shape[1] != dst.shape[1]:
            dst = self.physical_to_logical_map_buffer[:, : src.shape[1]]
            assert dst.shape == src.shape
            self.physical_to_logical_map = dst
        dst.copy_(src, non_blocking=True)

        num_logical_experts = self.logical_to_physical_map.shape[1]
        new_logical, new_replica_count = compute_logical_maps(src, num_logical_experts)
        # Commit logical_to_physical_map
        _pad_out_tensor(
            src=new_logical,
            dst=self.logical_to_physical_map,
        )

        # Commit logical_replica_count
        src = new_replica_count
        dst = self.logical_replica_count
        if PIN_MEMORY:
            src = src.pin_memory()
        dst.copy_(src, non_blocking=True)

    def _move_to_workspace(
        self,
        ep_rank: int,
    ) -> None:
        result = self.pending_result
        assert result is not None
        move_from_buffer(
            expert_weights=self.model.expert_weights[result.layer_idx],
            expert_weights_buffers=self.expert_buffer,
            transfer_metadata=result.transfer_metadata,
            new_indices=result.new_physical_to_logical_map.numpy(),
            ep_rank=ep_rank,
        )

        self._commit_eplb_maps_for_layer(
            result.new_physical_to_logical_map,
            result.layer_idx,
        )
        self.num_committed_layers = result.layer_idx + 1

        # A policy holding placement-derived state has to be told this layer
        # moved, or it keeps solving against the layout the layer used to have:
        # the decision stays a valid replica of the right expert, because the
        # dispatch kernel clamps to the live count and reads the committed map,
        # but the split it computes is the one that balanced the *previous*
        # placement.
        #
        # The notification is queued rather than delivered here. This runs on
        # the async worker thread, and rebuilding a policy's per-layer state
        # does GPU work; the main thread drains the queue at the top of the
        # next forward.
        _ASYNC_COMMITTED_LAYERS.add(result.layer_idx)

        if result.layer_idx == self.model.num_moe_layers - 1:
            self.rebalanced = False

        # Reset pending_result before unblocking the async worker
        self.pending_result = None
        result.consumed_event.record()


# Layers committed by the async worker whose policy notification is still owed.
# Written from the worker thread, drained on the main thread; set operations are
# atomic under the GIL and a missed drain only defers by one forward.
_ASYNC_COMMITTED_LAYERS: set[int] = set()


class EplbState:
    """EplbState of each expert parallel model. Key is the model config hash."""

    model_state_cls: type[EplbModelState] = EplbModelState

    def __init__(self, parallel_config: ParallelConfig, device: torch.device):
        self.parallel_config = parallel_config
        self.device = device
        self.model_states: dict[str, EplbModelState] = {}
        self.policy: AbstractEplbPolicy = self.create_policy()
        """
        Selected EPLB algorithm
        """
        self.policy_process: EplbPolicyProcess | None = None
        self.expert_load_window_step: int = 0
        """
        Current step in the sliding window.

        Different from `expert_rearrangement_step`, 
        each EP rank may have its own `expert_load_window_step`.
        """
        eplb_config = parallel_config.eplb_config
        # Only rearrangement reads the window; a static placement keeps one step.
        self.expert_load_window_size: int = (
            eplb_config.window_size if eplb_config.rebalance else 1
        )
        """
        Size of the expert load sliding window.
        This is a constant and is taken from the config.
        """
        self.expert_rearrangement_step: int = 0
        """
        Steps after last rearrangement.
        Will trigger a rearrangement if it exceeds the threshold.
        In async mode, it is reset again when the last layer is committed.

        NOTE: Keep in mind that all EP ranks need to have the same
        `expert_rearrangement_step` value to ensure synchronization.
        Otherwise, the rearrangement will hang at collective
        communication calls.
        """
        self.expert_rearrangement_step_interval: int = 0
        """
        Interval for expert rearrangement steps.
        This is a constant and is taken from the config.
        """
        self.should_record_tensor: torch.Tensor | None = None
        """
        Shared scalar bool tensor for all layers.  Every
        `EplbLayerState` holds a reference to the **same** object so
        a single `.fill_()` updates all layers at once.  Allocated on the
        first call to `_propagate_shared_tensors`.
        """
        self._should_record_value: bool | None = None
        """Last value written to `should_record_tensor`."""
        self.step_has_prefill: bool = False
        """Whether the coming step schedules prefill tokens on this rank."""
        self.expert_load_window_has_prefill = torch.zeros(
            self.expert_load_window_size, dtype=torch.bool
        )
        """Per load-window slot, whether its step scheduled prefill tokens on
        this rank (CPU)."""
        self._pending_balancedness: deque[
            tuple[int, torch.Event, list[tuple[str, str, torch.Tensor]]]
        ] = deque()
        """Balancedness stats whose copies to the host are in flight, oldest
        first."""
        self.is_async: bool = False
        """
        The flag indicates whether the EPLB is running in async mode.
        """
        self.rearrange_event: CpuGpuEvent = CpuGpuEvent()
        """
        Event to signal when a new rearrangement is needed for the async thread.
        """
        self.rearrange_epoch = 0
        self.rearrange_cpu_group: ProcessGroup | None = None
        self.ft_reset_epoch: int = 0
        """
        Incremented by FT recovery (reset_eplb_async_state). rearrange()
        snapshots it when it signals the async worker; a change in the value
        means a recovery happened, so the cycle is abandoned.
        """
        self.async_worker: threading.Thread | None = None
        """
        Background thread handling async transfers.
        """
        self.async_worker_stop = threading.Event()
        self.async_worker_fatal_error: Exception | None = None
        """
        Exception that ended the async worker thread. Nothing restarts the
        thread, so the error is never cleared: step() raises on every rank at
        each rearrangement, also after an FT retry.
        """
        self.async_worker_recoverable_error: tuple[Exception, int] | None = None
        """
        Fault tolerance only: the last exception that the async worker thread
        survived, with the `ft_reset_epoch` of its cycle. step() raises on
        every rank until FT recovery clears it. An error with an older epoch
        is stale: its cycle was interrupted by a recovery.
        """
        self.device_index: int | None = None
        """
        Device index for the async EPLB worker thread.
        """
        if self.device.type in ("cuda", "xpu", "npu"):
            self.device_index = self.device.index
            if self.device_index is None and torch.accelerator.is_available():
                self.device_index = torch.accelerator.current_device_index()

    @staticmethod
    def build_initial_global_physical_to_logical_map(
        num_routed_experts: int,
        num_redundant_experts: int,
    ) -> Sequence[int]:
        """Build an initial expert arrangement using the following structure:
        [original routed experts, redundant experts]

        Returns:
            physical_to_logical_map (Sequence[int]): A list of integers,
                where each integer is the index of the logical expert
                that the corresponding physical expert maps to.

        """
        global_physical_to_logical_map = list(range(num_routed_experts))
        global_physical_to_logical_map += [
            i % num_routed_experts for i in range(num_redundant_experts)
        ]
        return global_physical_to_logical_map

    def create_model_communicator(
        self,
        model: MixtureOfExperts,
        expert_buffer: list[torch.Tensor] | None,
        group_coordinator: GroupCoordinator,
        prev_communicator: EplbCommunicator | None = None,
    ) -> EplbCommunicator:
        """Create the communicator used by a model's EPLB transfers.

        `prev_communicator` is the one being replaced on a reconfiguration, so a
        backend can reuse its resources. It is None on the first creation.
        """
        backend = self.parallel_config.eplb_config.communicator
        assert backend is not None
        return create_eplb_communicator(
            group_coordinator,
            backend,
            model.expert_weights,
            expert_buffer,
            prev_communicator=prev_communicator,
        )

    def create_policy(self) -> AbstractEplbPolicy:
        """Create the policy shared by every model in this EPLB state.

        Async planning runs a serialized copy in a persistent CPU subprocess.
        Synchronous planning and profiling use this instance on the main thread.
        """
        policy = self.parallel_config.eplb_config.policy
        return EPLB_POLICIES["default" if policy is None else policy]()

    def add_model(
        self,
        model: MixtureOfExperts,
        model_config: ModelConfig,
        model_name: str | None = None,
    ):
        """Build the initial EPLB state."""
        eplb_config = self.parallel_config.eplb_config
        self.is_async = eplb_config.use_async and eplb_config.rebalance
        initial_map = _initial_physical_to_logical_map(model)
        if initial_map is None and eplb_config.initial_placement is not None:
            raise ValueError(
                f"EPLB initial_placement is set, but {type(model).__name__} does "
                "not load its experts in a given placement"
            )
        if self.parallel_config.enable_elastic_ep and (
            initial_map is not None or not eplb_config.rebalance
        ):
            raise NotImplementedError(
                "Elastic EP does not support an EPLB initial_placement or "
                "rebalance=False."
            )

        physical_to_logical_map_list = (
            EplbState.build_initial_global_physical_to_logical_map(
                model.num_routed_experts,
                model.num_redundant_experts,
            )
        )
        physical_to_logical_map = torch.tensor(
            physical_to_logical_map_list,
            device=self.device,
        )
        physical_expert_capacity = model.num_physical_experts
        if self.parallel_config.enable_elastic_ep:
            physical_expert_capacity = (
                model.num_local_physical_experts
                * self.parallel_config.elastic_ep_max_dp_size
                * get_ep_group().world_size
                // self.parallel_config.data_parallel_size
            )
            physical_to_logical_map = torch.nn.functional.pad(
                physical_to_logical_map,
                (0, physical_expert_capacity - model.num_physical_experts),
                value=-1,
            )
        # Assuming 8 GPUs per node, this supports up to
        # (1023 + 1) / 8 = 128 nodes for now.
        # TODO(rui): make this configurable
        MAX_EXPERT_REDUNDANCY = 1023
        assert model.num_redundant_experts <= MAX_EXPERT_REDUNDANCY, (
            f"num_redundant_experts {model.num_redundant_experts} "
            f"must be less than or equal to {MAX_EXPERT_REDUNDANCY}"
        )
        # Only elastic EP changes the physical expert count at runtime.
        max_slots_per_logical_expert = (
            MAX_EXPERT_REDUNDANCY + 1
            if self.parallel_config.enable_elastic_ep
            else model.num_redundant_experts + 1
        )
        logical_to_physical_map = torch.full(
            (model.num_logical_experts, max_slots_per_logical_expert),
            -1,
            device=self.device,
        )
        logical_replica_count = torch.zeros(
            (model.num_logical_experts,),
            device=self.device,
            dtype=torch.long,
        )

        for i in range(model.num_physical_experts):
            logical_idx = physical_to_logical_map[i]
            logical_to_physical_map[logical_idx, logical_replica_count[logical_idx]] = i
            logical_replica_count[logical_idx] += 1

        if initial_map is not None:
            # The model loaded its weights in its own per-layer placement.
            logical_to_physical_map, logical_replica_count = compute_logical_maps(
                initial_map, model.num_logical_experts
            )
            logical_to_physical_map = torch.nn.functional.pad(
                logical_to_physical_map,
                (0, max_slots_per_logical_expert - logical_to_physical_map.shape[-1]),
                value=-1,
            ).to(self.device)
            logical_replica_count = logical_replica_count.to(self.device)
            physical_to_logical_map = initial_map.to(self.device)
        else:
            # Duplicate initial mapping for all layers
            physical_to_logical_map = (
                physical_to_logical_map.unsqueeze(0)
                .expand(model.num_moe_layers, -1)
                .contiguous()
            )
            logical_to_physical_map = (
                logical_to_physical_map.unsqueeze(0)
                .expand(model.num_moe_layers, -1, -1)
                .contiguous()
            )
            logical_replica_count = (
                logical_replica_count.unsqueeze(0)
                .expand(model.num_moe_layers, -1)
                .contiguous()
            )
        physical_to_logical_map_buffer = physical_to_logical_map
        physical_to_logical_map = physical_to_logical_map_buffer[
            :, : model.num_physical_experts
        ]

        expert_load_pass_buffer = torch.zeros(
            (model.num_moe_layers, physical_expert_capacity),
            dtype=torch.int32,
            device=self.device,
        )
        expert_load_pass = expert_load_pass_buffer[:, : model.num_physical_experts]
        expert_load_window = torch.zeros(
            (
                self.expert_load_window_size,
                model.num_moe_layers,
                model.num_physical_experts,
            ),
            dtype=torch.int32,
            device=self.device,
        )

        # Set the initial progress of rearrangement to 3/4
        eplb_step_interval = self.parallel_config.eplb_config.step_interval
        self.expert_rearrangement_step = max(
            0, eplb_step_interval - eplb_step_interval // 4
        )
        self.expert_rearrangement_step_interval = eplb_step_interval

        policy_type = self.parallel_config.eplb_config.policy
        logger.debug("Selected EPLB policy: %s", policy_type)

        init_path = self.parallel_config.eplb_config.init_placement_path
        # A checkpoint says where the experts should *end up*, not where they
        # are.  The loader has just filled every slot according to the trivial
        # layout, so the live maps must start trivial and the weights have to be
        # physically moved -- see `_install_initial_placement` below.  Installing
        # the checkpoint's map here instead would leave every slot claiming an
        # expert it does not hold: throughput is unaffected and every output is
        # silently wrong, which is exactly the failure a throughput benchmark
        # cannot see.
        pending_init_p2l: torch.Tensor | None = None
        if init_path:
            # Saved as [num_moe_layers, num_physical_experts] -- each layer has
            # its own optimised placement.
            p2l_full = torch.load(
                init_path, map_location="cpu", weights_only=True
            ).long()
            assert p2l_full.shape == (
                model.num_moe_layers,
                model.num_physical_experts,
            ), (
                f"Placement checkpoint shape {tuple(p2l_full.shape)} does not "
                f"match model ({model.num_moe_layers}, {model.num_physical_experts})"
            )
            # Left on CPU: this takes the same path as a periodic
            # rearrangement, where the target comes straight from
            # `policy.rebalance_experts` and `compute_logical_maps` asserts CPU.
            pending_init_p2l = p2l_full
            logger.info(
                "EPLB: loaded per-layer placement from %s (layers=%d, "
                "num_physical=%d); experts will be rearranged to match it",
                init_path,
                model.num_moe_layers,
                model.num_physical_experts,
            )

        # A policy whose placement before any statistics is its own layout
        # supplies it here, and it is installed exactly as a checkpoint is:
        # by moving the loaded weights (see `_install_initial_placement`).
        # A checkpoint or an `EPLBConfig.initial_placement` plan takes
        # precedence -- it is the placement the operator asked for. Optional
        # hook, like `wants_per_rank_weight` below: the built-in policies have
        # no layout of their own and keep the trivial one.
        initial_placement = getattr(self.policy, "initial_placement", None)
        if (
            pending_init_p2l is None
            and initial_map is None
            and initial_placement is not None
        ):
            ep_size = get_ep_group().world_size
            num_nodes = get_node_count()
            if ep_size % num_nodes != 0:
                num_nodes = 1
            pending_init_p2l = initial_placement(
                num_moe_layers=model.num_moe_layers,
                num_logical_experts=model.num_logical_experts,
                num_physical_experts=model.num_physical_experts,
                num_ranks=ep_size,
                num_groups=model.num_expert_groups,
                num_nodes=num_nodes,
            )
            if pending_init_p2l is not None:
                assert pending_init_p2l.shape == (
                    model.num_moe_layers,
                    model.num_physical_experts,
                ), (
                    f"Initial placement shape {tuple(pending_init_p2l.shape)} "
                    f"does not match model ({model.num_moe_layers}, "
                    f"{model.num_physical_experts})"
                )
                logger.info(
                    "EPLB: the %s policy supplies its own initial placement "
                    "(layers=%d, num_physical=%d); experts will be rearranged "
                    "to match it",
                    policy_type,
                    model.num_moe_layers,
                    model.num_physical_experts,
                )

        # num_ubatches is 0 when DBO is disabled.
        num_ubatches = max(1, self.parallel_config.num_ubatches)
        num_unpadded_tokens_tensors = [
            torch.tensor(0, dtype=torch.int32, device=self.device)
            for _ in range(num_ubatches)
        ]

        model.set_eplb_state(
            expert_load_pass_buffer,
            logical_to_physical_map,
            logical_replica_count,
        )
        self._propagate_shared_tensors(model, num_unpadded_tokens_tensors)

        communicator: EplbCommunicator | None = None
        expert_buffer: list[torch.Tensor] | None = []
        if eplb_config.rebalance or pending_init_p2l is not None:
            backend = eplb_config.communicator
            assert backend is not None, (
                "EPLB communicator backend must be set by ParallelConfig"
            )
            expert_buffer = (
                None
                if backend == "symm_mem"
                else [torch.empty_like(w) for w in model.expert_weights[0]]
            )
            communicator = self.create_model_communicator(
                # The EPLB group exists only when rebalancing. Without it, the
                # one move into the initial placement uses the EP group: no
                # forward pass is running yet.
                group_coordinator=(
                    get_eplb_group() if eplb_config.rebalance else get_ep_group()
                ),
                model=model,
                expert_buffer=expert_buffer,
            )
            expert_buffer = communicator.owned_expert_buffer or expert_buffer
            # Compile the copy-back kernels now rather than mid-serving.
            copy_rows(model.expert_weights[0], [0], model.expert_weights[0], [0])
        if not eplb_config.rebalance:
            # A static placement: nothing is recorded and nothing moves.
            self._update_layer_should_record()
        assert expert_buffer is not None

        model_state = self.model_state_cls(
            physical_to_logical_map=physical_to_logical_map,
            physical_to_logical_map_buffer=physical_to_logical_map_buffer,
            logical_to_physical_map=logical_to_physical_map,
            logical_replica_count=logical_replica_count,
            expert_load_pass=expert_load_pass,
            expert_load_pass_buffer=expert_load_pass_buffer,
            expert_load_window=expert_load_window,
            last_expert_load=torch.ones(
                (model.num_moe_layers, model.num_logical_experts),
                dtype=torch.int64,
                device=self.device,
            ),
            model_name=model_name or model_config.model,
            model=model,
            expert_buffer=expert_buffer,
            rebalanced=False,
            eplb_stats=None,
            device_index=self.device_index,
            communicator=communicator,
            num_unpadded_tokens_tensors=num_unpadded_tokens_tensors,
        )
        self.model_states[hash_config_cached(model_config)] = model_state

        # Move the experts to where the checkpoint (or the policy's own initial
        # layout) says they belong.  This has to happen before the routing
        # policy is told about the placement, so that what it is told is what
        # is actually on the device.
        if pending_init_p2l is not None:
            self._install_initial_placement(model_state, pending_init_p2l)
            if not eplb_config.rebalance:
                # Nothing moves after this.
                model_state.communicator = None
                model_state.expert_buffer = []

        # Optional: hand L2 replica choice to EvenMoE.  A no-op
        # unless an L2 algorithm is configured, in which case vLLM's fused
        # mapping kernel is bypassed at the routing boundary.
        #
        # Read from the config rather than the environment: EPLBConfig resolves
        # $VLLM_EVENMOE_L2_ALGORITHM once and clears it for placements the policy
        # cannot act on, so by here the answer already accounts for redundancy.
        from vllm.distributed.eplb.evenmoe_runtime import (
            init_evenmoe_routing,
            l2_pipeline_capabilities,
        )

        l2_algorithm = self.parallel_config.eplb_config.l2_algorithm
        if l2_algorithm:
            if self.parallel_config.num_ubatches > 1:
                caps = l2_pipeline_capabilities(l2_algorithm)
                if caps is not None and not caps.supports_concurrent_microbatches:
                    raise ValueError(
                        f"EvenMoE L2 routing {l2_algorithm!r} is "
                        "incompatible with DBO: it keeps one solver state per "
                        "layer, and concurrent micro-batches would clobber each "
                        "other. Disable DBO, or select a policy that declares "
                        "supports_concurrent_microbatches. Clearing "
                        "eplb_config.l2_algorithm also removes the conflict."
                    )
            ep_group = get_ep_group()
            routing = init_evenmoe_routing(
                algorithm=l2_algorithm,
                ep_size=ep_group.world_size,
                ep_rank=ep_group.rank_in_group,
                num_logical_experts=model.num_logical_experts,
                num_physical_experts=model.num_physical_experts,
                physical_to_logical_map=physical_to_logical_map,
                logical_to_physical_map=logical_to_physical_map,
                logical_replica_count=logical_replica_count,
                expert_weights=model.expert_weights,
                # The same staging buffer and P2P communicator this state uses
                # for its own periodic rearrangement. A policy that re-plans
                # placement mid-run has to move weight to match it, and that is
                # this file's machinery, not something a policy brings its own
                # copy of -- see EvenMoeRoutingRuntime._commit_placement_weights.
                expert_buffer=model_state.expert_buffer,
                communicator=model_state.communicator,
                # A step interval that the run can actually reach means the
                # placement will be re-planned, which is the case a captured
                # graph cannot follow when the policy keeps solver state.
                rearranges=(
                    eplb_config.rebalance
                    and self.expert_rearrangement_step_interval
                    < _REARRANGEMENT_EFFECTIVELY_DISABLED
                ),
            )
            if routing is not None:
                # The contract is "after initial weight loading and after each
                # committed update"; weights are loaded by this point, so this
                # is the first half.
                routing.announce_initial_placement()

    def _install_initial_placement(
        self,
        model_state: EplbModelState,
        target_physical_to_logical_map: torch.Tensor,
    ) -> None:
        """Rearrange the freshly loaded weights into a chosen placement.

        The target is a checkpoint (`init_placement_path`) or the layout the
        placement policy asked for (`initial_placement`). The weights sit in
        the trivial layout after loading, so either can only be honoured by
        physically moving them; writing its map into the live state without the
        move makes every slot claim an expert it does not hold. That is invisible
        to a throughput benchmark -- the run is exactly as fast, only the text is
        wrong -- so it is done here rather than being left to the periodic
        rearrangement, which `step_interval` or `rebalance` may disable.

        Args:
            model_state: The model whose experts should be moved.
            target_physical_to_logical_map: `[num_moe_layers,
                num_physical_experts]` placement the weights must end up in.

        """
        ep_group = get_ep_group().device_group
        assert model_state.communicator is not None
        rearrange_expert_weights_inplace(
            model_state.physical_to_logical_map,
            target_physical_to_logical_map,
            model_state.model.expert_weights,
            model_state.expert_buffer,
            ep_group,
            model_state.communicator,
            False,
            None,
        )
        model_state._commit_eplb_maps(
            new_physical_to_logical_map=target_physical_to_logical_map,
        )
        logger.info(
            "EPLB: rearranged experts into the requested initial placement (%d layers)",
            target_physical_to_logical_map.shape[0],
        )

    def prepare_forward(
        self,
        model_config: ModelConfig,
        num_unpadded_tokens: int,
        ubatch_slices: list | None = None,
        routing_hooks: bool = True,
    ) -> None:
        """Fill the per-[u]batch `num_unpadded_tokens` tensors before a
        forward pass.

        Args:
            model_config: Identifies which `EplbModelState` to update.
            num_unpadded_tokens: Total number of real (non-padding) tokens
                in the batch.
            ubatch_slices: When DBO is active, a list of
                `UBatchSlice` objects describing each micro-batch's
                token range.  When `None`, only `tensors[0]` is filled.
            routing_hooks: Whether to run the EvenMoE routing hooks, which can
                issue EP collectives. False for warmup and capture forwards,
                which are not in step with any peer.

        """
        # Finalise LPLB count cache from the previous forward pass.
        # count_logical_experts fills _lplb_local_count per-layer inside the
        # graph; we all_reduce and move to _lplb_global_count here (outside
        # the graph, one collective for all layers).  This gives LP solve a
        # stable, up-to-date input without any NCCL inside the capture stream.
        #
        # Model Runner V2 routes dummy batches through the same execute_model
        # path as real ones, so a rank with no requests issues this collective
        # together with its peers' real forwards (the V1 runner needed an
        # explicit replay for that). Warmup and capture forwards run under
        # EPLBController.suppress(), which passes routing_hooks=False: those
        # forwards are not in step with any peer, so the collective must not
        # be issued there.
        if routing_hooks:
            from vllm.distributed.eplb.evenmoe_runtime import get_evenmoe_routing

            routing = get_evenmoe_routing()
            if routing is not None:
                # Deliver any placement changes the async worker committed
                # since the last forward, on this thread, before anything
                # routes against them.
                if _ASYNC_COMMITTED_LAYERS:
                    pending = sorted(_ASYNC_COMMITTED_LAYERS)
                    _ASYNC_COMMITTED_LAYERS.clear()
                    routing.on_placement_committed(pending)
                routing.finalize_step_counts()

        model_state = self.model_states.get(hash_config_cached(model_config))
        if model_state is None or model_state.num_unpadded_tokens_tensors is None:
            return
        tensors = model_state.num_unpadded_tokens_tensors
        if ubatch_slices is None:
            tensors[0].fill_(num_unpadded_tokens)
        else:
            for i, ubatch_slice in enumerate(ubatch_slices):
                ts = ubatch_slice.token_slice
                # Real tokens in this ubatch: clamp the global count into
                # the slice range so partially-filled ubatches get the
                # correct count.
                val = max(0, min(num_unpadded_tokens, ts.stop) - ts.start)
                tensors[i].fill_(val)

    def set_step_kind(self, has_prefill: bool) -> None:
        """Record whether the coming step schedules prefill tokens on this rank."""
        self.step_has_prefill = has_prefill

    def step(
        self,
        is_dummy: bool = False,
        is_profile: bool = False,
        log_stats: bool = False,
    ) -> None:
        """Step the EPLB state.

        Args:
            is_dummy (bool): If `True`, this is a dummy step and the load
                metrics recorded in this forward pass will not count.
                Defaults to `False`.
            is_profile (bool): If `True`, perform a dummy rearrangement
                with maximum communication cost. This is used in
                `profile_run` to reserve enough memory
                for the communication buffer.
            log_stats (bool): If `True`, log the expert load metrics.

        # Stats
            The metrics are all summed up across layers.
            - `avg_tokens`: The average load across ranks.
            - `max_tokens`: The maximum load across ranks.
            - `balancedness`: The ratio of average load to maximum load.

        """
        ep_group = get_ep_group().device_group
        if is_dummy:
            # Do not record load metrics for dummy steps
            for eplb_model_state in self.model_states.values():
                eplb_model_state.expert_load_pass.zero_()

        rebalance = self.parallel_config.eplb_config.rebalance
        if is_profile:
            if rebalance:
                self.rearrange(is_profile=True)
            return

        if log_stats:
            self._maybe_log_balancedness()
        if (
            log_stats
            and self.expert_rearrangement_step
            % self.parallel_config.eplb_config.log_balancedness_interval
            == 0
        ):
            # Sync the expert load pass for each model (main and drafter).
            # expert_load_pass: (num_moe_layers, num_physical_experts)
            expert_load_pass_list = self._sync_load_pass()
            ep_group = get_ep_group().device_group
            if ep_group.rank() == 0:
                in_progress = self._async_rearrangement_in_progress()
                steps_left = (
                    self.expert_rearrangement_step_interval
                    - self.expert_rearrangement_step
                )
                stats: list[tuple[str, str, torch.Tensor]] = []
                for expert_load_pass, eplb_model_state in zip(
                    expert_load_pass_list, self.model_states.values()
                ):
                    # num_tokens_per_rank: (num_moe_layers, num_ranks)
                    num_tokens_per_rank = (
                        expert_load_pass.reshape(
                            expert_load_pass.shape[0], ep_group.size(), -1
                        )
                        .sum(dim=-1)
                        .float()
                    )
                    # Compute balancedness ratio:
                    # for each layer:
                    #   (mean load across ranks) / (max load across ranks)
                    avg_tokens_tensor, max_tokens_tensor = _compute_eplb_load_stats(
                        num_tokens_per_rank
                    )
                    # The figure above reduces over dim 0, which is layers, so it
                    # reports how much a rank's load varies between its own layers.
                    # A balancer acts on something else: how far the busiest rank
                    # is from the average *within a layer*, since a layer's MoE
                    # step ends when its slowest rank does. Reported alongside
                    # rather than instead, so a number that has been quoted before
                    # keeps meaning what it did.
                    per_layer_mean = num_tokens_per_rank.mean(dim=1)
                    per_layer_peak = num_tokens_per_rank.max(dim=1).values
                    rank_imbalance_tensor = (
                        per_layer_peak / per_layer_mean.clamp(min=1e-9)
                    ).mean()
                    if in_progress:
                        rearrangement_status = (
                            "async rearrangement in progress: "
                            f"{eplb_model_state.num_committed_layers}/"
                            f"{eplb_model_state.model.num_moe_layers} "
                            "layers committed"
                        )
                    elif not rebalance:
                        rearrangement_status = "static placement"
                    else:
                        rearrangement_status = (
                            f"steps until the next rearrangement: {steps_left}"
                        )
                    # A blocking read here would wait for the queued forward.
                    tokens = torch.stack(
                        [avg_tokens_tensor, max_tokens_tensor, rank_imbalance_tensor]
                    )
                    stats.append(
                        (
                            eplb_model_state.model_name,
                            rearrangement_status,
                            tokens.to("cpu", non_blocking=True),
                        )
                    )
                copied = torch.Event()
                copied.record()
                self._pending_balancedness.append(
                    (self.expert_rearrangement_step, copied, stats)
                )

        # Update the expert load sliding window
        if not is_dummy:
            should_record = self._should_record_current_step(log_stats=log_stats)
            for eplb_model_state in self.model_states.values():
                if should_record:
                    eplb_model_state.expert_load_window[
                        self.expert_load_window_step
                    ].copy_(eplb_model_state.expert_load_pass)
                    eplb_model_state.expert_load_pass.zero_()

            if should_record:
                self.expert_load_window_has_prefill[self.expert_load_window_step] = (
                    self.step_has_prefill
                )
                self.expert_load_window_step += 1
                if self.expert_load_window_step >= self.expert_load_window_size:
                    self.expert_load_window_step = 0

        # Step the expert rearrangement step
        # Note that even if this is a dummy step, we still increment the
        # rearrangement step and perform rearrangement to ensure all ranks are
        # performing collective communication.
        self.expert_rearrangement_step += 1

        if self.is_async:
            # Run _move_to_workspace if all ranks have finished transferring the
            # new weights to the intermediate buffer
            for eplb_model_state in self.model_states.values():
                # rebalanced must remain consistent amongst all ranks otherwise the
                # all_reduce in _all_ranks_result_ready will hang
                if eplb_model_state.rebalanced and self._all_ranks_result_ready(
                    eplb_model_state
                ):
                    eplb_model_state._move_to_workspace(ep_rank=ep_group.rank())
                    if not self._async_rearrangement_in_progress():
                        # Start the next interval after the final commit, allowing
                        # the load window to fill under the new placement.
                        self.expert_rearrangement_step = 0

        if (
            rebalance
            and self.expert_rearrangement_step
            >= self.expert_rearrangement_step_interval
        ):
            if self._async_rearrangement_in_progress():
                if (
                    self.expert_rearrangement_step
                    % self.expert_rearrangement_step_interval
                    == 0
                ):
                    self._warn_async_rearrangement_in_progress()
                # Still performing asynchronous rearrangement; update
                # should_record (step > step_interval, so always True) and
                # bail out before the step counter is reset.
                self._update_layer_should_record(log_stats=log_stats)
                return
            self.expert_rearrangement_step = 0
            self.rearrange()

        self._update_layer_should_record(log_stats=log_stats)

    def _async_rearrangement_in_progress(self) -> bool:
        return self.is_async and any(
            model_state.rebalanced for model_state in self.model_states.values()
        )

    def _warn_async_rearrangement_in_progress(self) -> None:
        """Warn with the EP ranks whose async worker is furthest behind.

        Must run on every EP rank, since it all-reduces over the EP CPU group.
        """
        # The async worker moves models in order, so the first one still
        # rebalancing is the one being transferred.
        model_state = next(ms for ms in self.model_states.values() if ms.rebalanced)
        ep_group = get_ep_group()
        progress = torch.zeros(ep_group.world_size, dtype=torch.int64)
        progress[ep_group.rank_in_group] = model_state.worker_progress
        ep_group.cpu_all_reduce_(progress)
        if ep_group.rank_in_group == 0:
            slowest = int(progress.min())
            if slowest < 0:
                stage = "computing the new placement"
            else:
                layer, published = divmod(slowest, 2)
                stage = f"{'published' if published else 'transferring'} layer {layer}"
            logger.warning(
                "Async EPLB rearrangement still in progress after %d steps: "
                "%d/%d layers of %s committed, slowest EP ranks %s: %s",
                self.expert_rearrangement_step,
                model_state.num_committed_layers,
                model_state.model.num_moe_layers,
                model_state.model_name,
                (progress == slowest).nonzero().flatten().tolist(),
                stage,
            )

    def _maybe_log_balancedness(self) -> None:
        pending = self._pending_balancedness
        while pending:
            step, copied, stats = pending[0]
            if not copied.query():
                break
            pending.popleft()
            for model_name, rearrangement_status, tokens in stats:
                avg_tokens, max_tokens, rank_imbalance = tokens.tolist()
                balancedness = avg_tokens / max_tokens if max_tokens > 0 else 0.0
                logger.info(
                    "EPLB step: %d for model %s: avg_tokens=%.2f, "
                    "max_tokens=%d, balancedness=%.4f, "
                    "rank_imbalance=%.4f, %s",
                    step,
                    model_name,
                    avg_tokens,
                    max_tokens,
                    balancedness,
                    rank_imbalance,
                    rearrangement_status,
                )

    def _should_record_current_step(self, log_stats: bool = False) -> bool:
        """Return whether expert-load recording should be enabled this step.

        Recording is enabled when we are close to either:
        1) The next rearrangement step, so the sliding window is ready.
        2) The next balancedness logging step, when log_stats is enabled.
        """
        steps_remaining = (
            self.expert_rearrangement_step_interval - self.expert_rearrangement_step
        )
        should_record_for_rearrange = (
            self.parallel_config.eplb_config.rebalance
            and steps_remaining <= self.expert_load_window_size
        )

        if not log_stats:
            return should_record_for_rearrange

        log_interval = self.parallel_config.eplb_config.log_balancedness_interval
        steps_until_next_log = (
            log_interval - (self.expert_rearrangement_step % log_interval)
        ) % log_interval
        should_record_for_log = steps_until_next_log <= self.expert_load_window_size
        return should_record_for_rearrange or should_record_for_log

    def _update_layer_should_record(self, log_stats: bool = False) -> None:
        """Update the shared `should_record_tensor` for all layers."""
        if self.should_record_tensor is None:
            return
        should_record = self._should_record_current_step(log_stats=log_stats)
        # The value only flips at window edges; skip the per-step fill kernel.
        if should_record != self._should_record_value:
            self.should_record_tensor.fill_(should_record)
            self._should_record_value = should_record

    def _propagate_shared_tensors(
        self,
        model: "MixtureOfExperts",  # type: ignore[name-defined]
        num_unpadded_tokens_tensors: list[torch.Tensor],
    ) -> None:
        """Propagate shared tensors to every `EplbLayerState`.

        Allocates `should_record_tensor` on the first call and then
        assigns both it and `num_unpadded_tokens_tensors` to every
        MoE layer's `EplbLayerState`.  All layers reference the
        **same** objects so a single update is visible everywhere.

        Must be called after `model.set_eplb_state` so that each
        layer's `eplb_state` is already populated.
        """
        layer_states = [
            layer.eplb_state
            for layer in model.moe_layers
            if hasattr(layer, "eplb_state")
            and isinstance(layer.eplb_state, EplbLayerState)
        ]

        if self.should_record_tensor is None and layer_states:
            self.should_record_tensor = torch.ones(
                (), dtype=torch.bool, device=self.device
            )

        for ls in layer_states:
            if ls is not None:
                ls.should_record_tensor = self.should_record_tensor
                ls.num_unpadded_tokens_tensors = num_unpadded_tokens_tensors

    def rearrange(
        self,
        is_profile: bool = False,
        rank_mapping: dict[int, int] | None = None,
        use_last_expert_load: bool = False,
    ) -> torch.Tensor | None:
        """Rearrange the experts according to the current load.

        Args:
            is_profile (bool): If `True`, perform a dummy rearrangement.
                This is used in `profile_run` to reserve enough memory,
                no memory movement will be performed. Default is False.
            rank_mapping (dict[int, int] | None): The rank mapping
                when scaling is done in EEP.
            use_last_expert_load: Use the last reshuffle's logical-expert totals.

        """
        ep_group = get_ep_group().device_group
        ep_rank = ep_group.rank()

        start_event = None
        end_event = None
        is_main_rank = ep_rank == 0
        if is_main_rank:
            if not self.is_async or is_profile:
                start_event = torch.Event(enable_timing=True)
                end_event = torch.Event(enable_timing=True)
                start_event.record()
            logger.info(
                "Rearranging experts %s %s...",
                "(async mode)" if self.is_async else "sync mode",
                "(profile)" if is_profile else "",
            )

        # Map the physical expert load to global logical experts
        global_expert_load_windows = []
        phased = self.policy.needs_prefill_load and not use_last_expert_load
        prefill_expert_load_windows = []
        for eplb_model_state in self.model_states.values():
            if use_last_expert_load:
                # Distribute rank 0's saved counts through the existing all-reduce.
                saved_load = eplb_model_state.last_expert_load
                global_expert_load_windows.append(
                    saved_load.clone() if is_main_rank else torch.zeros_like(saved_load)
                )
                continue
            expert_load_window = eplb_model_state.expert_load_window
            physical_to_logical = eplb_model_state.physical_to_logical_map
            invalid_idx = eplb_model_state.model.num_logical_experts
            logical_expert_load_window = torch.zeros(
                self.expert_load_window_size,
                eplb_model_state.model.num_moe_layers,
                invalid_idx + 1,
                dtype=eplb_model_state.expert_load_window.dtype,
                device=eplb_model_state.expert_load_window.device,
            )
            logical_expert_load_window.scatter_add_(
                dim=-1,
                index=physical_to_logical.masked_fill(
                    physical_to_logical < 0, invalid_idx
                )
                .unsqueeze(0)
                .expand_as(expert_load_window)
                .long(),
                src=expert_load_window,
            )

            global_expert_load_window = logical_expert_load_window[..., :-1].sum(dim=0)
            global_expert_load_windows.append(global_expert_load_window)
            if phased:
                with gpu_sync_allowed():
                    has_prefill = self.expert_load_window_has_prefill.to(
                        self.device, logical_expert_load_window.dtype
                    ).view(-1, 1, 1)
                prefill_expert_load_windows.append(
                    (logical_expert_load_window[..., :-1] * has_prefill).sum(dim=0)
                )
        # A policy that places redundant replicas by which rank is overloaded,
        # not just which logical expert is hot, needs every rank's own count,
        # which a sum-reducing all-reduce discards. Gather instead and derive
        # the sum locally -- every other policy sees the identical value it
        # always has, just computed one way.
        wants_per_rank = getattr(self.policy, "wants_per_rank_weight", None)
        if wants_per_rank is not None and wants_per_rank():
            per_rank_expert_load_windows = self._allgather_list(
                global_expert_load_windows
            )
            global_expert_load_windows = [
                window.sum(dim=0) for window in per_rank_expert_load_windows
            ]
        else:
            per_rank_expert_load_windows = [None] * len(global_expert_load_windows)
            global_expert_load_windows = self._allreduce_list(
                global_expert_load_windows
            )
        if phased:
            prefill_expert_load_windows = self._allreduce_list(
                prefill_expert_load_windows
            )

        # Env-gated, write-only observation hook (no-op unless the variable is
        # set): dump the global *logical* expert load. rank_imbalance is a pure
        # function of (logical load, placement, replica routing), so one recorded
        # load lets every policy x redundancy combination be scored on CPU
        # afterwards instead of re-serving the model once per arm.
        _dump = envs.VLLM_EPLB_DUMP_LOAD_PATH
        if _dump and not is_profile and ep_group.rank() == 0:
            # Numbered per rearrangement: the step counter has already been
            # reset when this runs, so it cannot tell two dumps apart.
            self._dump_seq = getattr(self, "_dump_seq", 0) + 1
            _st = next(iter(self.model_states.values()))
            torch.save(
                {
                    "logical_expert_load": global_expert_load_windows[0].cpu(),
                    "physical_to_logical_map": _st.physical_to_logical_map.cpu(),
                    "num_logical_experts": _st.model.num_logical_experts,
                    "num_physical_experts": _st.model.num_physical_experts,
                    "num_moe_layers": _st.model.num_moe_layers,
                    "num_expert_groups": _st.model.num_expert_groups,
                    "ep_size": ep_group.size(),
                    "rearrangement": self._dump_seq,
                },
                f"{_dump}.rearr{self._dump_seq:03d}.pt",
            )
            logger.info(
                "EPLB: dumped logical expert load to %s.rearr%03d.pt",
                _dump,
                self._dump_seq,
            )

        # TODO(bowen): Treat differently for prefill and decode nodes
        if rank_mapping is not None and len(rank_mapping) == ep_group.size():
            # NOTE(yongji): scale down, we need to rebalance the experts on
            # remaining GPUs, transfer the experts while we haven't shutdown
            # the GPUs to be released.
            coordinator = get_ep_group()
            assert isinstance(coordinator, StatelessGroupCoordinator)
            tcp_store_group = coordinator.tcp_store_group
            num_nodes = _node_count_with_rank_mapping(tcp_store_group, rank_mapping)
            num_gpus = sum(new_rank != -1 for new_rank in rank_mapping.values())
        else:
            num_nodes = get_node_count()
            num_gpus = ep_group.size()

        if num_gpus % num_nodes != 0:
            num_nodes = 1
            logger.warning_once(
                f"num_gpus % num_nodes != 0, "
                "not using hierarchical rearrangement algorithm.\n"
                f"{num_gpus=}, {num_nodes=}"
            )

        # Get new expert mappings
        for i, (eplb_model_state, global_expert_load_window) in enumerate(
            zip(self.model_states.values(), global_expert_load_windows)
        ):
            model = eplb_model_state.model
            num_replicas = model.num_physical_experts
            num_groups = model.num_expert_groups
            if rank_mapping is not None and len(rank_mapping) == ep_group.size():
                num_replicas = num_replicas // ep_group.size() * num_gpus

            topology = (num_replicas, num_groups, num_nodes, num_gpus)
            if not is_profile:
                eplb_model_state.last_expert_load = global_expert_load_window
            if not self.is_async or is_profile:
                # Get new expert mappings for the model. The policy runs on the
                # host, so the load window and current map have to come back.
                # Unlike those, per_rank_weight stays on-device: it only ever
                # feeds ultraep's CUDA placement kernel, never the CPU numpy
                # solve every other algorithm here uses.
                per_rank_expert_load_window = per_rank_expert_load_windows[i]
                rebalance_kwargs = (
                    {}
                    if per_rank_expert_load_window is None
                    else {
                        "per_rank_weight": per_rank_expert_load_window,
                        "ep_rank": ep_rank,
                    }
                )
                with gpu_sync_allowed():
                    load_window_cpu = global_expert_load_window.cpu()
                    prefill_cpu = (
                        prefill_expert_load_windows[i].cpu() if phased else None
                    )
                    old_physical_to_logical_map = (
                        eplb_model_state.physical_to_logical_map.cpu()
                    )
                new_physical_to_logical_map = self.policy.rebalance_experts(
                    _planning_stats(load_window_cpu, topology, prefill_cpu),
                    old_physical_to_logical_map,
                    **rebalance_kwargs,
                )

                skip_rearrange = not is_profile and torch.equal(
                    new_physical_to_logical_map, old_physical_to_logical_map
                )
                if (
                    not skip_rearrange
                    and not self.policy.gates_itself
                    and current_platform.is_rocm()
                    and not is_profile
                    and rank_mapping is None
                    and bool((old_physical_to_logical_map >= 0).all())
                ):
                    current_imbalance = _rank_load_imbalance(
                        load_window_cpu, old_physical_to_logical_map, ep_group.size()
                    )
                    proposed_imbalance = _rank_load_imbalance(
                        load_window_cpu, new_physical_to_logical_map, ep_group.size()
                    )
                    relative_improvement = (
                        current_imbalance - proposed_imbalance
                    ) / current_imbalance
                    skip_rearrange = relative_improvement < 0.05
                    if skip_rearrange and is_main_rank:
                        logger.info(
                            "[EPLB] Skip rearrange: imbalance %.4f -> "
                            "%.4f (no material gain)",
                            current_imbalance,
                            proposed_imbalance,
                        )

                if not skip_rearrange:
                    # Which layers actually move?  A pluggable routing policy
                    # may have to rebuild per-layer state, which for `lplb`
                    # costs a JIT build plus warmup; refreshing untouched
                    # layers is pure stall.  SGLang gets this list from its own
                    # updater (`update_layer_ids`); vLLM does not track it, so
                    # diff here -- before `_commit_eplb_maps` overwrites the
                    # live map in place, which would make every layer look
                    # unchanged.
                    changed_layer_ids = (
                        (
                            eplb_model_state.physical_to_logical_map
                            != new_physical_to_logical_map.to(
                                eplb_model_state.physical_to_logical_map.device
                            )
                        )
                        .any(dim=-1)
                        .nonzero()
                        .flatten()
                        .tolist()
                    )

                    # Update expert weights
                    assert eplb_model_state.communicator is not None
                    rearrange_expert_weights_inplace(
                        eplb_model_state.physical_to_logical_map,
                        new_physical_to_logical_map,
                        eplb_model_state.model.expert_weights,
                        eplb_model_state.expert_buffer,
                        ep_group,
                        eplb_model_state.communicator,
                        is_profile,
                        rank_mapping,
                    )

                    if not is_profile:
                        eplb_model_state._commit_eplb_maps(
                            new_physical_to_logical_map=new_physical_to_logical_map,
                        )
                        # Weights have moved and the live maps are updated, so
                        # a pluggable routing policy may now rebuild any
                        # placement-derived state.
                        from vllm.distributed.eplb.evenmoe_runtime import (
                            get_evenmoe_routing,
                        )

                        routing = get_evenmoe_routing()
                        if routing is not None:
                            routing.on_placement_committed(changed_layer_ids)

                if is_main_rank:
                    assert start_event is not None
                    assert end_event is not None
                    end_event.record()
                    end_event.synchronize()
                    gpu_elapsed = start_event.elapsed_time(end_event) / 1000.0
                    new_map = new_physical_to_logical_map
                    old_map = old_physical_to_logical_map
                    changed = 0
                    if not (skip_rearrange or is_profile) and (
                        new_map.shape == old_map.shape
                    ):
                        changed = int((new_map != old_map).sum())
                    logger.info(
                        "Rearranged experts %s in %.2f s (%d slots changed).",
                        " (profile) " if is_profile else " ",
                        gpu_elapsed,
                        changed,
                    )
                    save_path = self.parallel_config.eplb_config.save_placement_path
                    if save_path and not is_profile:
                        torch.save(
                            eplb_model_state.physical_to_logical_map.cpu(),
                            save_path,
                        )
                        logger.info(
                            "EPLB: saved placement checkpoint to %s",
                            save_path,
                        )
            else:
                # Snapshot the windows on the main thread so that the async
                # worker can read them safely while the main thread runs.
                eplb_model_state.eplb_stats = _planning_stats(
                    global_expert_load_window.clone(),
                    topology,
                    prefill_expert_load_windows[i].clone() if phased else None,
                )
                eplb_model_state.num_committed_layers = 0
                eplb_model_state.worker_progress = -1
                eplb_model_state.rebalanced = True
        # Signal async thread to start transferring layers
        if self.is_async and (not is_profile) and self.async_worker_fatal_error is None:
            # Preserve the rearrangement epoch and group until the worker has
            # read them. A second record must leave the pending signal intact.
            self.rearrange_event.ensure_unrecorded()
            self.rearrange_epoch = self.ft_reset_epoch
            if self.parallel_config.enable_fault_tolerance:
                self.rearrange_cpu_group = get_eplb_group().cpu_group
            self.rearrange_event.record()
        return None

    def start_async_loop(
        self,
        rank_mapping: dict[int, int] | None = None,
        is_profile: bool = False,
    ):
        if not self.is_async:
            return
        if self.async_worker is None:
            self.async_worker_stop.clear()
            self.async_worker = start_async_worker(
                self,
                is_profile=is_profile,
            )

    def stop_async_loop(self, timeout: float = 5) -> None:
        """Cancel and stop the async worker before releasing model resources."""
        worker = self.async_worker
        self.async_worker_stop.set()
        if self.policy_process is not None:
            self.policy_process.close()
        if worker is not None:
            worker.join(timeout=timeout)
            if worker.is_alive():
                logger.warning(
                    "Async EPLB worker did not stop within %s seconds; "
                    "continuing shutdown while the worker is still running.",
                    timeout,
                )
            else:
                for ms in self.model_states.values():
                    ms.rebalanced = False
                    ms.pending_result = None
            self.async_worker = None
        self.policy_process = None

    def drain_async(self) -> None:
        """Drain in-flight async EPLB by consuming all remaining layer results.

        Each pending result is acknowledged (consumed_event recorded) so the
        async worker can proceed, but the transferred weights are intentionally
        NOT applied — a full rearrange is expected to follow.

        Ranks are kept in lockstep via _all_ranks_result_ready (all_reduce
        on the EP CPU group).  The async worker's coordinated-stop collectives
        use the separate EPLB group, so the two sets of collectives do not
        interfere.

        No-op when no async cycle is in progress (rebalanced=False).
        """
        if not self.is_async:
            return
        for model_key, ms in self.model_states.items():
            needs_drain = ms.rebalanced
            if needs_drain:
                logger.info(
                    "Draining async EPLB worker for model %s",
                    model_key,
                )
            while ms.rebalanced:
                if self._all_ranks_result_ready(ms):
                    result = ms.pending_result
                    assert result is not None
                    if result.layer_idx == ms.model.num_moe_layers - 1:
                        ms.rebalanced = False
                    ms.pending_result = None
                    result.consumed_event.record()
                else:
                    time.sleep(0.001)
            if needs_drain:
                logger.info(
                    "Async EPLB worker drained for model %s",
                    model_key,
                )

    def _all_ranks_result_ready(self, model_state: EplbModelState) -> bool:
        # Both errors are set if the worker thread ends before the FT reset
        # that follows a recoverable error. The fatal one outlasts the reset,
        # so it goes first.
        error = self.async_worker_fatal_error
        if error is None and (recoverable := self.async_worker_recoverable_error):
            recoverable_error, reset_epoch = recoverable
            if reset_epoch == self.ft_reset_epoch:
                error = recoverable_error
        flags = torch.tensor(
            (
                int(error is not None),
                int(model_state.pending_result is None),
            ),
            dtype=torch.int32,
            device="cpu",
        )
        # cpu_all_reduce_ only sums, so count failed and pending ranks.
        get_ep_group().cpu_all_reduce_(flags)
        num_failed, num_pending = flags.tolist()
        if num_failed:
            raise RuntimeError(
                "Async EPLB worker failed on at least one rank; see the worker logs."
            ) from error
        return num_pending == 0

    def _allreduce_list(self, tensor_list: list[torch.Tensor]) -> list[torch.Tensor]:
        """All-reduce a list of tensors."""
        ep_group = get_ep_group().device_group
        if len(tensor_list) == 1:
            all_reduce(tensor_list[0], group=ep_group)
            return tensor_list

        flat = torch.cat([tensor.flatten() for tensor in tensor_list])
        all_reduce(flat, group=ep_group)
        sizes = [tensor.numel() for tensor in tensor_list]
        return [
            chunk.view_as(tensor)
            for chunk, tensor in zip(flat.split(sizes), tensor_list)
        ]

    def _allgather_list(self, tensor_list: list[torch.Tensor]) -> list[torch.Tensor]:
        """All-gather a list of 2D tensors, one extra leading rank dimension each.

        Only a placement policy that reweighs *which rank* is overloaded, not
        just which logical expert is hot, needs this -- everything _allreduce_list
        already serves is a plain sum, recoverable from this by summing dim 0.
        Kept separate from _allreduce_list rather than folded into it: that
        helper is shared with _sync_load_pass, a stats path with no reason to
        pay for a gather it would immediately reduce anyway.
        """
        ep_group = get_ep_group().device_group
        world_size = ep_group.size()
        gathered = []
        for tensor in tensor_list:
            assert tensor.dim() == 2, "All tensors must be 2D."
            out = tensor.new_empty((world_size, *tensor.shape))
            all_gather_into_tensor(out, tensor.contiguous(), group=ep_group)
            gathered.append(out)
        return gathered

    def _sync_load_pass(self) -> list[torch.Tensor]:
        """Sync the expert load pass across all ranks for log stats.
        Doesn't update the expert load pass in eplb_model_state.
        """
        load_pass_list = []
        for eplb_model_state in self.model_states.values():
            load_pass_list.append(eplb_model_state.expert_load_pass.clone())
        return self._allreduce_list(load_pass_list)

    @classmethod
    def from_mapping(
        cls,
        model: MixtureOfExperts,
        model_config: ModelConfig,
        device: torch.device,
        parallel_config: ParallelConfig,
        expanded_physical_to_logical: torch.Tensor,
    ) -> "EplbState":
        eplb_state = cls(
            parallel_config=parallel_config,
            device=device,
        )
        eplb_state.add_model(
            model=model,
            model_config=model_config,
        )
        eplb_state.update_mapping(
            model_config,
            expanded_physical_to_logical,
        )

        return eplb_state

    def update_mapping(
        self,
        model_config: ModelConfig,
        expanded_physical_to_logical: torch.Tensor,
    ) -> None:
        eplb_model_state = self.model_states[hash_config_cached(model_config)]
        eplb_model_state.physical_to_logical_map_buffer.copy_(
            expanded_physical_to_logical
        )
        eplb_model_state.expert_load_pass.zero_()
        physical_to_logical_map = eplb_model_state.physical_to_logical_map

        (logical_to_physical_map_cpu, logical_replica_count_cpu) = compute_logical_maps(
            physical_to_logical_map.cpu(),
            eplb_model_state.model.num_logical_experts,
        )

        max_num_replicas = eplb_model_state.logical_to_physical_map.shape[-1]
        num_replicas = logical_to_physical_map_cpu.shape[-1]
        logical_to_physical_map = torch.nn.functional.pad(
            logical_to_physical_map_cpu,
            (
                0,
                max_num_replicas - num_replicas,
            ),
            value=-1,
        ).to(self.device)
        logical_replica_count = logical_replica_count_cpu.to(self.device)

        eplb_model_state.logical_to_physical_map.copy_(logical_to_physical_map)
        eplb_model_state.logical_replica_count.copy_(logical_replica_count)

    def reconfigure_physical_expert_slots(
        self,
        model_config: ModelConfig,
        num_physical_experts: int,
    ) -> None:
        """Replace physical_to_logical_map and expert_load_pass with views
        covering the new active size.
        """
        model_state = self.model_states[hash_config_cached(model_config)]
        old_num_physical_experts = model_state.model.num_physical_experts
        first_slot, last_slot = sorted((old_num_physical_experts, num_physical_experts))
        physical_to_logical_map_buffer = model_state.physical_to_logical_map_buffer
        expert_load_pass_buffer = model_state.expert_load_pass_buffer
        assert last_slot <= physical_to_logical_map_buffer.shape[1]
        expert_slots = slice(first_slot, last_slot)
        physical_to_logical_map_buffer[:, expert_slots].fill_(-1)
        expert_load_pass_buffer[:, expert_slots].zero_()
        model_state.physical_to_logical_map = physical_to_logical_map_buffer[
            :, :num_physical_experts
        ]
        model_state.expert_load_pass = expert_load_pass_buffer[:, :num_physical_experts]

        pad_size = num_physical_experts - model_state.expert_load_window.shape[-1]
        model_state.expert_load_window = torch.nn.functional.pad(
            model_state.expert_load_window, (0, pad_size)
        )

    def create_communicator(
        self, model_config: ModelConfig, group_coordinator: GroupCoordinator
    ) -> EplbCommunicator:
        model_state = self.model_states[hash_config_cached(model_config)]
        return self.create_model_communicator(
            model_state.model,
            model_state.expert_buffer,
            group_coordinator,
            prev_communicator=model_state.communicator,
        )

    def update_communicator(
        self,
        model_config: ModelConfig,
        communicator: EplbCommunicator,
    ) -> None:
        self.model_states[hash_config_cached(model_config)].communicator = communicator
        communicator.on_activated()


@dataclass(slots=True)
class EplbLayerState:
    """Runtime EPLB data stored in the MoE layer."""

    expert_load_view: torch.Tensor | None = None
    logical_to_physical_map: torch.Tensor | None = None
    logical_replica_count: torch.Tensor | None = None
    should_record_tensor: torch.Tensor | None = None
    """
    Shared scalar bool tensor controlling whether to accumulate expert load
    metrics during this forward pass.  All layers reference the **same**
    tensor object, which is owned and updated by `EplbState`.

    Set to `False` for the first `step_interval - window_size` steps of
    each rearrangement period: those steps would be overwritten in the
    sliding window before the next rearrangement, so recording them wastes
    GPU work.
    """
    num_unpadded_tokens_tensors: list[torch.Tensor] | None = None
    """
    Reference to the parent `EplbModelState`'s tensor list so the
    router can read the correct per-[u]batch unpadded token count.
    """
    moe_layer_idx: int | None = None
    """
    Index of this layer among the model's MoE layers.

    The built-in mapping kernel is stateless and does not need it, but a
    pluggable routing policy (see `evenmoe_runtime`) keys its per-layer state by
    it.  Recording it here is free: `set_layer_state` already receives it.

    Note that the layer state deliberately does *not* carry
    `physical_to_logical_map`: threading it down would change
    `MixtureOfExperts.set_eplb_state`, a public interface implemented by
    every MoE model.  A policy that needs the physical->logical direction takes
    the model-level tensor from `EplbState` and slices it by this index.
    """

    def set_layer_state(
        self,
        moe_layer_idx: int,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.moe_layer_idx = moe_layer_idx
        self.expert_load_view = expert_load_view[moe_layer_idx]
        self.logical_to_physical_map = logical_to_physical_map[moe_layer_idx]
        self.logical_replica_count = logical_replica_count[moe_layer_idx]


def _node_count_with_rank_mapping(
    pg: ProcessGroup | StatelessProcessGroup,
    rank_mapping: dict[int, int],
) -> int:
    if isinstance(pg, ProcessGroup):
        world_size = torch.distributed.get_world_size(group=pg)
    else:
        world_size = pg.world_size

    if world_size == 1:
        return 1

    # Build node assignment map
    node_assignment = [0] * world_size  # rank -> node_id
    next_node_id = 0

    for current_rank in range(world_size):
        if node_assignment[current_rank] != 0:
            continue  # Already assigned to a node

        assert current_rank in rank_mapping
        if rank_mapping[current_rank] == -1:
            continue  # Pending shutdown

        # Assign current rank to a new node
        next_node_id += 1
        node_assignment[current_rank] = next_node_id

        # Find all ranks on the same node as current_rank
        same_node_flags = in_the_same_node_as(pg, current_rank)
        for other_rank, is_same_node in enumerate(same_node_flags):
            if is_same_node and node_assignment[other_rank] == 0:
                node_assignment[other_rank] = next_node_id

    return next_node_id


def compute_logical_maps(
    physical_to_logical_map: torch.Tensor,
    num_logical_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive logical_to_physical_map and logical_replica_count from
    physical_to_logical_map.

    Args:
        physical_to_logical_map: [num_layers, num_physical_experts], logical
            expert index for each physical expert slot
        num_logical_experts: total number of logical experts

    Returns:
        logical_to_physical_map: [num_layers, num_logical_experts, max_replicas],
            physical slots per logical expert; -1 where unused
        logical_replica_count: [num_layers, num_logical_experts], number of
            physical replicas per logical expert

    """
    device = physical_to_logical_map.device
    assert physical_to_logical_map.device.type == "cpu"

    dtype = physical_to_logical_map.dtype

    # If computing maps for a single layer, unsqueeze a single element layer dimension
    per_layer = physical_to_logical_map.dim() == 1
    physical_to_logical_map_view = physical_to_logical_map
    if per_layer:
        physical_to_logical_map_view = physical_to_logical_map.unsqueeze(0)
    assert len(physical_to_logical_map_view.shape) == 2
    num_layers, num_physical = physical_to_logical_map_view.shape

    valid_mask = physical_to_logical_map_view >= 0
    logical_replica_count = torch.zeros(
        num_layers,
        num_logical_experts,
        dtype=dtype,
        device=device,
    )
    logical_replica_count.scatter_add_(
        1,
        physical_to_logical_map_view.clamp(min=0),
        valid_mask.to(dtype),
    )

    max_replicas = int(logical_replica_count.max().item())
    logical_to_physical_map_out = torch.full(
        (num_layers, num_logical_experts, max_replicas),
        -1,
        dtype=dtype,
        device=device,
    )

    # Stable sorting preserves physical-slot order within each logical expert.
    logical_ids, physical_slots = torch.sort(
        physical_to_logical_map_view, dim=1, stable=True
    )
    valid_layers, sorted_positions = (logical_ids >= 0).nonzero(as_tuple=True)
    valid_experts = logical_ids[valid_layers, sorted_positions]
    expert_offsets = logical_replica_count.cumsum(dim=1) - logical_replica_count
    num_inactive = (~valid_mask).sum(dim=1)
    replica_indices = (
        sorted_positions
        - num_inactive[valid_layers]
        - expert_offsets[valid_layers, valid_experts]
    )
    logical_to_physical_map_out[valid_layers, valid_experts, replica_indices] = (
        physical_slots[valid_layers, sorted_positions].to(dtype)
    )

    # If computing maps for a single layer, squeeze out the extra layer dimension
    # before returning
    if per_layer:
        return logical_to_physical_map_out.squeeze(0), logical_replica_count.squeeze(0)
    return logical_to_physical_map_out, logical_replica_count


def _pad_out_tensor(src: torch.Tensor, dst: torch.Tensor) -> None:
    padded = torch.full(dst.shape, -1, dtype=dst.dtype, pin_memory=PIN_MEMORY)
    padded[..., : src.shape[-1]] = src
    dst.copy_(padded, non_blocking=True)
