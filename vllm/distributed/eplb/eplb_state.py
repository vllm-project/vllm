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

import collections
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch.distributed import ProcessGroup, all_reduce

from vllm.config import ModelConfig, ParallelConfig
from vllm.config.utils import compute_hash_cached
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

from . import die_blocks
from .async_worker import start_async_worker
from .eplb_communicator import (
    EplbCommunicator,
    SymmMemEplbCommunicator,
    create_eplb_communicator,
    eplb_group_in_nvlink_domain,
    select_eplb_communicator,
)
from .eplb_utils import CpuGpuEvent
from .policy import EPLB_POLICIES, AbstractEplbPolicy, DefaultEplbPolicy
from .rebalance_execute import (
    AsyncEplbLayerResult,
    copy_rows,
    move_from_buffer,
    rearrange_expert_weights_inplace,
)

logger = init_logger(__name__)


# Assuming 8 GPUs per node, this supports up to (1023 + 1) / 8 = 128 nodes.
MAX_EXPERT_REDUNDANCY = 1023


def _compute_eplb_load_stats(
    num_tokens_per_rank: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    avg_tokens = num_tokens_per_rank.mean(dim=1).sum()
    max_tokens = num_tokens_per_rank.max(dim=1).values.sum()
    return avg_tokens, max_tokens


class BalancednessLog:
    """The EPLB balancedness log lines of EP rank 0, read back without a host sync:
    ``submit`` copies a step's ``[avg_tokens, max_tokens]`` into pinned memory
    (non-blocking) behind an event, ``flush`` logs every submitted line whose copy
    has landed, in order (a later step's, or a forced one at shutdown)."""

    def __init__(self) -> None:
        self._pending: collections.deque = collections.deque()

    def submit(self, stats: torch.Tensor, args: tuple) -> None:
        if stats.is_cuda:
            host = torch.empty(stats.shape, dtype=stats.dtype, pin_memory=True)
            host.copy_(stats, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        else:
            host, event = stats.clone(), None
        self._pending.append((event, host, args))

    def flush(self, force: bool = False) -> None:
        pending = self._pending
        while pending:
            event = pending[0][0]
            if event is not None and not event.query():
                if not force:
                    return
                event.synchronize()
            _, host, (step, model_name, steps_left) = pending.popleft()
            avg_tokens, max_tokens = host.tolist()
            balancedness = avg_tokens / max_tokens if max_tokens > 0 else 0.0
            logger.info(
                "EPLB step: %d for model %s: avg_tokens=%.2f, "
                "max_tokens=%d, balancedness=%.4f, "
                "steps until the next rearrangement: %d",
                step,
                model_name,
                avg_tokens,
                max_tokens,
                balancedness,
                steps_left,
            )


@dataclass
class EplbStats:
    """Model stats used in EPLB rebalancing algorithm."""

    global_expert_load_window: torch.Tensor
    """
    Experts load window.
    Shape: (window_size, num_moe_layers, num_physical_experts)
    """
    num_replicas: int
    """
    Number of physical experts.
    """
    num_groups: int
    """
    Number of expert groups.
    """
    num_nodes: int
    """
    Number of nodes.
    """
    num_gpus: int
    """
    Number of GPUs.
    """
    packs_per_gpu: int = 1
    """
    Balance units per GPU handed to the policy (``model.eplb_packs_per_rank``):
    2 when each GPU streams its local experts as two die halves (die-local
    placement), so the policy balances num_gpus * packs_per_gpu equal slot groups.
    """


@dataclass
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
    """Maximum-capacity buffer backing ``physical_to_logical_map``."""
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
    """Maximum-capacity buffer backing ``expert_load_pass``."""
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
    communicator: EplbCommunicator
    """
    The communicator for expert weight transfers.
    """
    pending_result: AsyncEplbLayerResult | list[AsyncEplbLayerResult] | None = None
    """
    Set by the async worker after all writes to expert_buffer are done. Consumed
    and reset to None by the main thread in move_to_workspace() after the contents of
    expert_buffer have been transferred out. At most one result is pending at a time.

    pending_result relies on the GIL to synchronize access between the main thread and
    the async worker.
    """
    num_unpadded_tokens_tensors: list[torch.Tensor] | None = None
    """
    Per-ubatch scalar int32 tensors holding the number of real (non-padding)
    tokens.  Allocated once in :meth:`EplbState.add_model` so that device
    pointers remain stable across CUDA-graph replays.  The router kernel
    indexes this list with ``dbo_current_ubatch_id()``.
    """
    agreed_packs_per_gpu: int | None = None
    """``model.eplb_packs_per_rank`` agreed across the EP group (MIN, once, at the
    first rearrangement), so every rank hands the policy the same pack count and
    computes the same physical-to-logical map."""
    blocks_steps: torch.Tensor | None = None
    """``load_metric="blocks"``: the EP-summed per-step window of the current
    rearrangement (kept only until the new placement is scored)."""
    blocks_scores: dict | None = None
    blocks_routes: torch.Tensor | None = None
    rankdie_routes: torch.Tensor | None = None
    """``die_split="rank_then_die"``: EP-summed routes per logical expert over the
    window (``[L, E]`` int64), the rank-level stage's weight."""


class EplbState:
    """EplbState of each expert parallel model. Key is the model config hash."""

    def __init__(self, parallel_config: ParallelConfig, device: torch.device):
        self.parallel_config = parallel_config
        self.device = device
        self.model_states: dict[str, EplbModelState] = {}
        self.balancedness_log = BalancednessLog()
        self.policy: type[AbstractEplbPolicy] = DefaultEplbPolicy
        """
        Selected EPLB algorithm class
        """
        self.expert_load_window_step: int = 0
        self.blocks_rearrangements: int = 0
        self.ab_index: int = 0
        self.sync_rearrangements: int = 0
        """
        Current step in the sliding window.

        Different from `expert_rearrangement_step`, 
        each EP rank may have its own `expert_load_window_step`.
        """
        self.expert_load_window_size: int = 0
        """
        Size of the expert load sliding window.
        This is a constant and is taken from the config.
        """
        self.expert_rearrangement_step: int = 0
        """
        Steps after last rearrangement.
        Will trigger a rearrangement if it exceeds the threshold.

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
        :class:`EplbLayerState` holds a reference to the **same** object so
        a single ``.fill_()`` updates all layers at once.  Allocated on the
        first call to :meth:`_propagate_shared_tensors`.
        """
        self.is_async: bool = False
        """
        The flag indicates whether the EPLB is running in async mode.
        """
        self.rearrange_event: CpuGpuEvent = CpuGpuEvent()
        """
        Event to signal when a new rearrangement is needed for the async thread.
        """
        self.async_worker: threading.Thread | None = None
        """
        Background thread handling async transfers.
        """
        self.device_index: int | None = None
        """
        Device index for the async EPLB worker thread.
        """
        if self.device.type in ("cuda", "xpu"):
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

    @staticmethod
    def build_initial_logical_maps(
        physical_to_logical_map: torch.Tensor,
        num_logical_experts: int,
        physical_expert_capacity: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One layer's ``logical_to_physical_map`` (logical, max replicas) and
        ``logical_replica_count`` (logical,) for ``physical_to_logical_map``.

        A logical expert holds at most every physical slot the other logical
        experts leave free, so the width is ``physical_expert_capacity -
        num_logical_experts + 1`` (1 without redundant experts), capped at
        MAX_EXPERT_REDUNDANCY + 1. Sizing it for MAX_EXPERT_REDUNDANCY regardless
        cost layers x logical x 1024 x 8 B (Kimi K3.1: 92 x 896 -> 0.63 GiB/GPU,
        allocated before KV sizing). Every reader pads to or reads the width
        from the map's shape.
        """
        assert physical_expert_capacity >= num_logical_experts, (
            physical_expert_capacity,
            num_logical_experts,
        )
        width = min(
            MAX_EXPERT_REDUNDANCY + 1,
            physical_expert_capacity - num_logical_experts + 1,
        )
        device = physical_to_logical_map.device
        logical_to_physical_map = torch.full(
            (num_logical_experts, width), -1, device=device
        )
        logical_replica_count = torch.zeros(
            (num_logical_experts,), device=device, dtype=torch.long
        )
        for i in range(physical_to_logical_map.shape[0]):
            logical_idx = physical_to_logical_map[i]
            if logical_idx < 0:
                continue
            logical_to_physical_map[logical_idx, logical_replica_count[logical_idx]] = i
            logical_replica_count[logical_idx] += 1
        return logical_to_physical_map, logical_replica_count

    def validate_ep_configuration(self, new_model: MixtureOfExperts):
        """Validate that the expert parallel configuration of
        the new model is the same as the existing models.
        """
        if len(self.model_states) > 0:
            model = next(iter(self.model_states.values())).model
            self.assert_confs_equal(model, new_model)

    @staticmethod
    def assert_confs_equal(
        model: MixtureOfExperts, new_model: MixtureOfExperts
    ) -> None:
        """Raise if the models have different expert parallel configurations."""
        if (
            model.num_routed_experts != new_model.num_routed_experts
            or model.num_redundant_experts != new_model.num_redundant_experts
            or model.num_physical_experts != new_model.num_physical_experts
            or model.num_logical_experts != new_model.num_logical_experts
            or model.num_expert_groups != new_model.num_expert_groups
        ):
            raise RuntimeError(
                "Model: {} "
                "with config {} "
                "{} {} {} {} "
                "mismatch with new model {} "
                "with config {} "
                "{} {} {} {}".format(
                    type(model),
                    model.num_routed_experts,
                    model.num_redundant_experts,
                    model.num_physical_experts,
                    model.num_logical_experts,
                    model.num_expert_groups,
                    type(new_model),
                    new_model.num_routed_experts,
                    new_model.num_redundant_experts,
                    new_model.num_physical_experts,
                    new_model.num_logical_experts,
                    new_model.num_expert_groups,
                )
            )

    def add_model(
        self,
        model: MixtureOfExperts,
        model_config: ModelConfig,
        model_name: str | None = None,
    ):
        """Build the initial EPLB state."""
        self.validate_ep_configuration(model)
        self.is_async = self.parallel_config.eplb_config.use_async
        _cfg = self.parallel_config.eplb_config
        logger.info(
            "EPLB: load_metric %s (block_tokens %d), window %d, step_interval %d, "
            "first_step %s, async %s, move_budget %s, A/B schedule %s",
            _cfg.load_metric,
            _cfg.block_tokens,
            _cfg.window_size,
            _cfg.step_interval,
            _cfg.first_step,
            _cfg.use_async,
            _cfg.move_budget,
            [a.strip() for a in _cfg.ab_schedule.split(",")]
            if _cfg.ab_schedule
            else None,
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
        assert model.num_redundant_experts <= MAX_EXPERT_REDUNDANCY, (
            f"num_redundant_experts {model.num_redundant_experts} "
            f"must be less than or equal to {MAX_EXPERT_REDUNDANCY}"
        )
        logical_to_physical_map, logical_replica_count = (
            EplbState.build_initial_logical_maps(
                physical_to_logical_map[: model.num_physical_experts],
                model.num_logical_experts,
                physical_expert_capacity,
            )
        )

        # Duplicate initial mapping for all layers
        physical_to_logical_map = (
            physical_to_logical_map.unsqueeze(0)
            .expand(
                model.num_moe_layers,
                -1,
            )
            .contiguous()
        )
        physical_to_logical_map_buffer = physical_to_logical_map
        physical_to_logical_map = physical_to_logical_map_buffer[
            :, : model.num_physical_experts
        ]
        logical_to_physical_map = (
            logical_to_physical_map.unsqueeze(0)
            .expand(
                model.num_moe_layers,
                -1,
                -1,
            )
            .contiguous()
        )
        logical_replica_count = (
            logical_replica_count.unsqueeze(0)
            .expand(
                model.num_moe_layers,
                -1,
            )
            .contiguous()
        )

        expert_load_pass_buffer = torch.zeros(
            (model.num_moe_layers, physical_expert_capacity),
            dtype=torch.int32,
            device=self.device,
        )
        expert_load_pass = expert_load_pass_buffer[:, : model.num_physical_experts]
        self.expert_load_window_size = self.parallel_config.eplb_config.window_size
        expert_load_window = torch.zeros(
            (
                self.expert_load_window_size,
                model.num_moe_layers,
                model.num_physical_experts,
            ),
            dtype=torch.int32,
            device=self.device,
        )

        # Set the initial progress of rearrangement to 3/4 (or so that the first
        # rearrangement comes after ``first_step`` steps).
        eplb_step_interval = self.parallel_config.eplb_config.step_interval
        first_step = self.parallel_config.eplb_config.first_step
        if first_step is None:
            first_step = eplb_step_interval // 4
        self.expert_rearrangement_step = max(
            0, eplb_step_interval - min(first_step, eplb_step_interval)
        )
        self.expert_rearrangement_step_interval = eplb_step_interval

        policy_type = self.parallel_config.eplb_config.policy
        self.policy = EPLB_POLICIES[policy_type]
        logger.debug("Selected EPLB policy: %s", policy_type)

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
        backend = self._resolve_communicator(model)
        communicator: EplbCommunicator | None
        if self.parallel_config.eplb_config.transfer_buffer == "on_demand":
            # No receive buffer before KV sizing: rearrange() allocates it from
            # the memory outside the KV budget and frees it afterwards.
            if backend != "symm_mem":
                raise ValueError(
                    "EPLB transfer_buffer on_demand needs the symm_mem "
                    f"communicator, got {backend}"
                )
            communicator = None
            expert_buffer: list[torch.Tensor] = []
            logger.info(
                "EPLB transfer buffer: on_demand (%.2f GiB per rearrangement, "
                "not reserved before KV sizing)",
                _on_demand_buffer_bytes(model) / 2**30,
            )
            if not self.is_async and _sync_path_may_be_gpu_ordered():
                _warm_on_demand_comm(model, get_eplb_group().rank_in_group == 0)
        else:
            expert_buffer = (
                None
                if backend == "symm_mem"
                else [torch.empty_like(w) for w in model.expert_weights[0]]
            )
            communicator = create_eplb_communicator(
                group_coordinator=get_eplb_group(),
                backend=backend,
                expert_weights=model.expert_weights,
                expert_buffer=expert_buffer,
            )
            expert_buffer = communicator.owned_expert_buffer or expert_buffer
            assert expert_buffer is not None
            if (
                isinstance(communicator, SymmMemEplbCommunicator)
                and not self.is_async
                and _sync_path_may_be_gpu_ordered()
            ):
                communicator.warmup_gpu_ordered()
                if get_eplb_group().rank_in_group == 0:
                    logger.info(
                        "EPLB sync path %s (cycle %s): GPU-ordered transfer "
                        "warmed up",
                        *_sync_path_env(),
                    )
        # Compile the copy-back kernels now rather than mid-serving (no-op copy).
        copy_rows(model.expert_weights[0], [0], model.expert_weights[0], [0])

        model_state = EplbModelState(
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
        self.model_states[model_config.compute_hash()] = model_state
        _log_expert_digest(model_state, "startup")

    def prepare_forward(
        self,
        model_config: ModelConfig,
        num_unpadded_tokens: int,
        ubatch_slices: list | None = None,
    ) -> None:
        """Fill the per-[u]batch ``num_unpadded_tokens`` tensors before a
        forward pass.

        Args:
            model_config: Identifies which ``EplbModelState`` to update.
            num_unpadded_tokens: Total number of real (non-padding) tokens
                in the batch.
            ubatch_slices: When DBO is active, a list of
                ``UBatchSlice`` objects describing each micro-batch's
                token range.  When ``None``, only ``tensors[0]`` is filled.

        """
        model_state = self.model_states.get(compute_hash_cached(model_config))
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

        if is_profile:
            self.rearrange(is_profile=True)
            return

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

                # Only rank 0 logs, from a non-blocking copy read back on a
                # later step: no host sync stalls the step loop.
                if ep_group.rank() == 0:
                    self.balancedness_log.submit(
                        torch.stack([avg_tokens_tensor, max_tokens_tensor]),
                        (
                            self.expert_rearrangement_step,
                            eplb_model_state.model_name,
                            self.expert_rearrangement_step_interval
                            - self.expert_rearrangement_step,
                        ),
                    )
        if log_stats:
            self.balancedness_log.flush()

        # Update the expert load sliding window. The ``blocks`` metric needs one
        # window slot per step on every EP rank (it all-reduces per step), so a
        # dummy step records its zeroed pass instead of skipping the slot.
        if not is_dummy or self._blocks_metric():
            should_record = self._should_record_current_step(log_stats=log_stats)
            for eplb_model_state in self.model_states.values():
                if should_record:
                    eplb_model_state.expert_load_window[
                        self.expert_load_window_step
                    ].copy_(eplb_model_state.expert_load_pass)
                    eplb_model_state.expert_load_pass.zero_()

            if should_record:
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
                if not eplb_model_state.rebalanced:
                    continue
                if self._all_ranks_result_ready(eplb_model_state):
                    _move_to_workspace(
                        model_state=eplb_model_state,
                        ep_rank=ep_group.rank(),
                    )

        if self.expert_rearrangement_step >= self.expert_rearrangement_step_interval:
            if self.is_async and any(
                eplb_model_state.rebalanced
                for eplb_model_state in self.model_states.values()
            ):
                # Still performing asynchronous rearrangement; update
                # should_record (step > step_interval, so always True) and
                # bail out before the step counter is reset.
                self._update_layer_should_record(log_stats=log_stats)
                return
            self.expert_rearrangement_step = 0
            self.rearrange()

        self._update_layer_should_record(log_stats=log_stats)

    def _blocks_metric(self) -> bool:
        return self.parallel_config.eplb_config.load_metric == "blocks"

    def _blocks_window(
        self, eplb_model_state: "EplbModelState", is_profile: bool
    ) -> torch.Tensor:
        """``load_metric="blocks"``: all-reduce the per-step logical window over
        EP and return the policy weight ``[L, E]`` (weight passes per logical
        expert, int64). Logs the busiest-die passes of the linear and current
        placements on the window (and keeps the window for the new placement's
        score after the policy)."""
        cfg = self.parallel_config.eplb_config
        ep_group = get_ep_group().device_group
        expert_load_window = eplb_model_state.expert_load_window
        physical_to_logical = eplb_model_state.physical_to_logical_map
        invalid_idx = eplb_model_state.model.num_logical_experts
        logical = torch.zeros(
            self.expert_load_window_size,
            eplb_model_state.model.num_moe_layers,
            invalid_idx + 1,
            dtype=expert_load_window.dtype,
            device=expert_load_window.device,
        )
        logical.scatter_add_(
            dim=-1,
            index=physical_to_logical.masked_fill(physical_to_logical < 0, invalid_idx)
            .unsqueeze(0)
            .expand_as(expert_load_window)
            .long(),
            src=expert_load_window,
        )
        # Per step, the EP-summed route count of each logical expert.
        all_reduce(logical, group=ep_group)
        steps = logical[..., :-1]
        blocks = die_blocks.window_blocks(steps, cfg.block_tokens)
        eplb_model_state.blocks_steps = None if is_profile else steps
        # die_split rank_then_die: the stage-1 (rank-level) weight is routes
        eplb_model_state.rankdie_routes = (
            steps.sum(0).to(torch.int64) if cfg.die_split == "rank_then_die" else None
        )
        if is_profile:
            return blocks
        num_ranks = ep_group.size()
        if eplb_model_state.agreed_packs_per_gpu is None:
            eplb_model_state.agreed_packs_per_gpu = _agree_packs_per_gpu(
                eplb_model_state.model
            )
        packs = max(int(eplb_model_state.agreed_packs_per_gpu or 1), 1)
        with gpu_sync_allowed():
            layers, phys = physical_to_logical.shape
            lin = die_blocks.die_pass_score(
                steps,
                die_blocks.linear_map(layers, phys, steps.device),
                num_ranks,
                packs,
                cfg.block_tokens,
            )
            cur = die_blocks.die_pass_score(
                steps, physical_to_logical, num_ranks, packs, cfg.block_tokens
            )
            routes = steps.sum(0) if cfg.load_dump_dir else None
        eplb_model_state.blocks_scores = {"lin": lin, "cur": cur}
        eplb_model_state.blocks_routes = routes
        return blocks

    def _log_blocks_rearrangement(
        self,
        eplb_model_state: "EplbModelState",
        old_map: torch.Tensor,
        new_map: torch.Tensor | None,
        blocks: torch.Tensor,
        packs: int,
    ) -> None:
        """Rank 0: one line with the busiest-die weight passes per layer-step of
        the linear / current / new placement on this window (new = in-sample),
        and the optional window dump."""
        cfg = self.parallel_config.eplb_config
        ep_group = get_ep_group().device_group
        steps = eplb_model_state.blocks_steps
        scores = dict(getattr(eplb_model_state, "blocks_scores", None) or {})
        if steps is not None and new_map is not None:
            with gpu_sync_allowed():
                scores["new"] = die_blocks.die_pass_score(
                    steps,
                    new_map.to(steps.device),
                    ep_group.size(),
                    packs,
                    cfg.block_tokens,
                )
        eplb_model_state.blocks_steps = None
        self.blocks_rearrangements += 1
        if ep_group.rank() != 0:
            return

        def fmt(key: str) -> str:
            s = scores.get(key)
            if not s:
                return f"{key} n/a"
            return f"{key} die {s['die_max']:.3f} rank {s['rank_max']:.3f}"

        mean = (scores.get("lin") or {}).get("die_mean", float("nan"))
        logger.info(
            "EPLB blocks #%d: window %d steps, %d die bins (%d packs): busiest-die "
            "weight passes per layer-step %s | %s | %s (die mean %.3f)",
            self.blocks_rearrangements,
            self.expert_load_window_size,
            ep_group.size() * packs,
            packs,
            fmt("lin"),
            fmt("cur"),
            fmt("new"),
            mean,
        )
        if cfg.load_dump_dir:
            import json
            import os

            os.makedirs(cfg.load_dump_dir, exist_ok=True)
            path = os.path.join(
                cfg.load_dump_dir, f"eplb_window_{self.blocks_rearrangements:04d}.npz"
            )
            routes = eplb_model_state.blocks_routes
            try:  # diagnostics only: a failed dump must not stop rank 0 mid-rearrangement
                with gpu_sync_allowed():
                    np.savez_compressed(
                        path,
                        blocks=blocks.cpu().numpy().astype(np.int32),
                        routes=(
                            routes.cpu().numpy().astype(np.int64)
                            if routes is not None
                            else np.zeros(0)
                        ),
                        old_map=old_map.cpu().numpy().astype(np.int16),
                        new_map=(
                            new_map.cpu().numpy().astype(np.int16)
                            if new_map is not None
                            else np.zeros(0)
                        ),
                        scores=json.dumps(scores),
                        t=time.time(),
                    )
            except (OSError, ValueError) as e:
                logger.warning("EPLB: load dump %s not written (%s)", path, e)

    def _should_record_current_step(self, log_stats: bool = False) -> bool:
        """Return whether expert-load recording should be enabled this step.

        Recording is enabled when we are close to either:
        1) The next rearrangement step, so the sliding window is ready.
        2) The next balancedness logging step, when log_stats is enabled.
        """
        steps_remaining = (
            self.expert_rearrangement_step_interval - self.expert_rearrangement_step
        )
        should_record_for_rearrange = steps_remaining <= self.expert_load_window_size

        if not log_stats:
            return should_record_for_rearrange

        log_interval = self.parallel_config.eplb_config.log_balancedness_interval
        steps_until_next_log = (
            log_interval - (self.expert_rearrangement_step % log_interval)
        ) % log_interval
        should_record_for_log = steps_until_next_log <= self.expert_load_window_size
        return should_record_for_rearrange or should_record_for_log

    def _update_layer_should_record(self, log_stats: bool = False) -> None:
        """Update the shared ``should_record_tensor`` for all layers."""
        if self.should_record_tensor is not None:
            self.should_record_tensor.fill_(
                self._should_record_current_step(log_stats=log_stats)
            )

    def _propagate_shared_tensors(
        self,
        model: "MixtureOfExperts",  # type: ignore[name-defined]
        num_unpadded_tokens_tensors: list[torch.Tensor],
    ) -> None:
        """Propagate shared tensors to every :class:`EplbLayerState`.

        Allocates ``should_record_tensor`` on the first call and then
        assigns both it and ``num_unpadded_tokens_tensors`` to every
        MoE layer's :class:`EplbLayerState`.  All layers reference the
        **same** objects so a single update is visible everywhere.

        Must be called after :meth:`model.set_eplb_state` so that each
        layer's ``eplb_state`` is already populated.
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

        ab_arm = None
        ab_schedule = self.parallel_config.eplb_config.ab_schedule
        if ab_schedule and not is_profile and rank_mapping is None:
            arms = [a.strip() for a in ab_schedule.split(",")]
            if self.ab_index >= len(arms):
                if ep_rank == 0:
                    logger.info_once(
                        "EPLB A/B: schedule %s used up; no further rearrangement.",
                        ab_schedule,
                    )
                return None
            ab_arm = arms[self.ab_index]
            self.ab_index += 1
            if ep_rank == 0:
                logger.info(
                    "EPLB A/B: rearrangement %d of %d -> arm %s (%s placement) at %.3f",
                    self.ab_index,
                    len(arms),
                    ab_arm,
                    "policy" if ab_arm == "B" else "linear",
                    time.time(),
                )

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

        clock = _PhaseClock() if not (is_profile or self.is_async) else None
        # Map the physical expert load to global logical experts
        global_expert_load_windows = []
        blocks_metric = self._blocks_metric() and not use_last_expert_load
        for eplb_model_state in self.model_states.values():
            if blocks_metric:
                # Already EP-summed (per step, before the ceil).
                global_expert_load_windows.append(
                    self._blocks_window(eplb_model_state, is_profile)
                )
                continue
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
        # Perform all-reduce to get the expert load across all ranks for each model
        if not blocks_metric:
            global_expert_load_windows = self._allreduce_list(
                global_expert_load_windows
            )

        if clock is not None:
            clock.mark("window")
        # TODO(bowen): Treat differently for prefill and decode nodes
        eplb_model_state = next(iter(self.model_states.values()))
        model = eplb_model_state.model
        num_replicas = model.num_physical_experts
        num_groups = model.num_expert_groups

        if rank_mapping is not None and len(rank_mapping) == ep_group.size():
            # NOTE(yongji): scale down, we need to rebalance the experts on
            # remaining GPUs, transfer the experts while we haven't shutdown
            # the GPUs to be released.
            coordinator = get_ep_group()
            assert isinstance(coordinator, StatelessGroupCoordinator)
            tcp_store_group = coordinator.tcp_store_group
            num_nodes = _node_count_with_rank_mapping(tcp_store_group, rank_mapping)
            num_gpus = sum(new_rank != -1 for new_rank in rank_mapping.values())
            num_replicas = (
                num_replicas // ep_group.size() * num_gpus
            )  # handle num replicas change
        else:
            num_nodes = get_node_count()
            num_gpus = ep_group.size()

        if blocks_metric:
            # One global LPT into EP x packs equal (die) bins: the decode MoE
            # exchange is all-to-all inside one NVLink domain, so node and expert
            # group hierarchy only constrain the balance.
            num_groups = 1
            num_nodes = 1
        if num_gpus % num_nodes != 0:
            num_nodes = 1
            logger.warning_once(
                f"num_gpus % num_nodes != 0, "
                "not using hierarchical rearrangement algorithm.\n"
                f"{num_gpus=}, {num_nodes=}"
            )

        # Get new expert mappings
        for eplb_model_state, global_expert_load_window in zip(
            self.model_states.values(), global_expert_load_windows
        ):
            if not is_profile:
                eplb_model_state.last_expert_load = global_expert_load_window
            if eplb_model_state.agreed_packs_per_gpu is None:
                eplb_model_state.agreed_packs_per_gpu = _agree_packs_per_gpu(
                    eplb_model_state.model
                )
            packs = _policy_packs_per_gpu(
                eplb_model_state.agreed_packs_per_gpu,
                num_replicas,
                num_gpus,
                num_nodes,
            )
            if not self.is_async or is_profile:
                # Get new expert mappings for the model. The policy runs on the
                # host, so the load window and current map have to come back.
                rankdie = (
                    blocks_metric
                    and packs > 1
                    and getattr(eplb_model_state, "rankdie_routes", None) is not None
                )
                if (
                    blocks_metric
                    and self.parallel_config.eplb_config.die_split == "rank_then_die"
                    and not rankdie
                ):
                    logger.warning_once(
                        "EPLB die_split=rank_then_die: %d pack(s) per GPU, so the "
                        "placement is the global blocks LPT into EP bins",
                        int(packs),
                    )
                with gpu_sync_allowed():
                    new_physical_to_logical_map = self.policy.rebalance_experts(
                        eplb_model_state.rankdie_routes.cpu()
                        if rankdie
                        else global_expert_load_window.cpu(),
                        num_replicas,
                        num_groups,
                        num_nodes,
                        num_gpus if rankdie else num_gpus * packs,
                        eplb_model_state.physical_to_logical_map.cpu(),
                        move_budget=self.parallel_config.eplb_config.resolved_move_budget(
                            num_gpus
                        ),
                    )
                    if rankdie:
                        # stage 2: each rank's experts into its die halves
                        new_physical_to_logical_map = die_blocks.split_dies(
                            new_physical_to_logical_map,
                            global_expert_load_window.cpu(),
                            num_gpus,
                            packs,
                        )

                if clock is not None:
                    clock.mark("policy")
                if ab_arm == "A":
                    layers_, phys_ = new_physical_to_logical_map.shape
                    new_physical_to_logical_map = (
                        torch.arange(phys_, dtype=new_physical_to_logical_map.dtype)
                        .expand(layers_, phys_)
                        .contiguous()
                    )

                skip_rearrange = False
                if (
                    current_platform.is_rocm()
                    and not is_profile
                    and rank_mapping is None
                    and bool((eplb_model_state.physical_to_logical_map >= 0).all())
                ):
                    logical_loads = global_expert_load_window.float()
                    ep_size = ep_group.size()

                    def rank_load_imbalance(
                        mapping: torch.Tensor,
                        logical_loads: torch.Tensor = logical_loads,
                        ep_size: int = ep_size,
                    ) -> float:
                        mapping = mapping.to(
                            device=logical_loads.device,
                            dtype=torch.long,
                        )
                        replica_counts = torch.zeros_like(logical_loads)
                        replica_counts.scatter_add_(
                            dim=1,
                            index=mapping,
                            src=torch.ones_like(mapping, dtype=logical_loads.dtype),
                        )
                        loads_per_replica = torch.gather(
                            logical_loads / replica_counts.clamp_min(1),
                            dim=1,
                            index=mapping,
                        )
                        loads_per_rank = loads_per_replica.reshape(
                            logical_loads.shape[0], ep_size, -1
                        ).sum(dim=(0, 2))
                        mean_load = loads_per_rank.mean()
                        if mean_load == 0:
                            return 1.0
                        return (loads_per_rank.max() / mean_load).item()

                    current_imbalance = rank_load_imbalance(
                        eplb_model_state.physical_to_logical_map
                    )
                    proposed_imbalance = rank_load_imbalance(
                        new_physical_to_logical_map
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

                if blocks_metric and not is_profile:
                    self._log_blocks_rearrangement(
                        eplb_model_state,
                        eplb_model_state.physical_to_logical_map,
                        new_physical_to_logical_map,
                        global_expert_load_window,
                        packs,
                    )

                on_demand = (
                    self.parallel_config.eplb_config.transfer_buffer == "on_demand"
                )
                if on_demand and is_profile:
                    # Nothing to reserve: the buffer is not part of KV sizing.
                    skip_rearrange = True
                elif on_demand and not skip_rearrange:
                    skip_rearrange = not _acquire_on_demand_buffer(
                        eplb_model_state, is_main_rank
                    )
                if clock is not None:
                    clock.mark("alloc")
                path = "per_layer"
                if not is_profile:
                    path = _sync_path_for(self.sync_rearrangements)
                    self.sync_rearrangements += 1
                gpu_ordered = (
                    path == "gpu_ordered"
                    and not is_profile
                    and rank_mapping is None
                    and isinstance(
                        eplb_model_state.communicator, SymmMemEplbCommunicator
                    )
                )
                if not skip_rearrange:
                    # Update expert weights
                    try:
                        rearrange_expert_weights_inplace(
                            eplb_model_state.physical_to_logical_map,
                            new_physical_to_logical_map,
                            eplb_model_state.model.expert_weights,
                            eplb_model_state.expert_buffer,
                            ep_group,
                            eplb_model_state.communicator,
                            is_profile,
                            rank_mapping,
                            gpu_ordered=gpu_ordered,
                        )
                        if clock is not None:
                            clock.host("issue")
                            clock.mark("transfer")
                    finally:
                        if on_demand:
                            _release_on_demand_buffer(eplb_model_state, is_main_rank)
                    if clock is not None:
                        clock.mark("release")

                    if not is_profile:
                        _commit_eplb_maps(
                            eplb_model_state,
                            new_physical_to_logical_map=new_physical_to_logical_map,
                        )
                        if clock is not None:
                            clock.mark("commit")
                        _log_expert_digest(eplb_model_state, "after-rearrangement")
                if (
                    clock is not None
                    and is_main_rank
                    and (clock.enabled or _sync_path_may_be_gpu_ordered())
                ):
                    logger.info(
                        "EPLB-PHASE #%d path %s%s %s",
                        self.sync_rearrangements,
                        "gpu_ordered" if gpu_ordered else "per_layer",
                        " SKIPPED" if skip_rearrange else "",
                        clock.summary(),
                    )

                if is_main_rank:
                    assert start_event is not None
                    assert end_event is not None
                    end_event.record()
                    end_event.synchronize()
                    gpu_elapsed = start_event.elapsed_time(end_event) / 1000.0
                    logger.info(
                        "Rearranged experts %s in %.2f s.",
                        " (profile) " if is_profile else " ",
                        gpu_elapsed,
                    )
            else:
                eplb_model_state.eplb_stats = EplbStats(
                    # We copy the tensor to snapshot the global_expert_load_window
                    # on the main thread so that async worker can access it safely
                    # while the main thread is running.
                    global_expert_load_window=global_expert_load_window.clone(),
                    num_replicas=num_replicas,
                    num_groups=num_groups,
                    num_nodes=num_nodes,
                    num_gpus=num_gpus,
                    packs_per_gpu=packs,
                )
                eplb_model_state.rebalanced = True
                if blocks_metric:
                    # The new map is computed on the async worker: log the
                    # linear / current scores only.
                    eplb_model_state.blocks_steps = None
                    self._log_blocks_rearrangement(
                        eplb_model_state,
                        eplb_model_state.physical_to_logical_map,
                        None,
                        global_expert_load_window,
                        packs,
                    )
        # Signal async thread to start transferring layers
        if self.is_async and (not is_profile):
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
            self.async_worker = start_async_worker(
                self,
                is_profile=is_profile,
            )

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
                    if isinstance(result, list):
                        result = result[-1]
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
        parallel_state = get_ep_group()
        has_result = int(model_state.pending_result is not None)

        cpu_group = getattr(parallel_state, "cpu_group", None)
        if cpu_group is not None and cpu_group.size() > 1:
            flag = torch.tensor((has_result,), dtype=torch.int32, device="cpu")
            all_reduce(flag, group=cpu_group)
            return int(flag.item()) == cpu_group.size()

        device_group = parallel_state.device_group
        if device_group.size() <= 1:
            return bool(has_result)

        device = getattr(
            parallel_state, "device", model_state.physical_to_logical_map.device
        )
        flag = torch.tensor((has_result,), dtype=torch.int32, device=device)
        all_reduce(flag, group=device_group)
        return int(flag.item()) == device_group.size()

    def _allreduce_list(self, tensor_list: list[torch.Tensor]) -> list[torch.Tensor]:
        """All-reduce a list of tensors."""
        ep_group = get_ep_group().device_group
        if len(tensor_list) == 1:
            all_reduce(tensor_list[0], group=ep_group)
            return tensor_list
        assert all(t.dim() == 2 for t in tensor_list), "All tensors must be 2D."
        assert all(t.shape[1] == tensor_list[0].shape[1] for t in tensor_list), (
            "All tensors must have the same shape[1]."
        )
        # Concatenate, all_reduce, then unpack to original shapes.
        # We assume all tensors are 2D and shape[1] (num_physical_experts)
        # is the same across all models.
        shapes = [t.shape for t in tensor_list]
        concat_tensor = torch.cat(tensor_list, dim=0)

        all_reduce(concat_tensor, group=ep_group)

        all_reduce_list = []
        offset = 0
        for shape in shapes:
            all_reduce_list.append(concat_tensor[offset : offset + shape[0], :])
            offset += shape[0]
        return all_reduce_list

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
        eplb_model_state = self.model_states[model_config.compute_hash()]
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
        model_state = self.model_states[model_config.compute_hash()]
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

    def _resolve_communicator(self, model: MixtureOfExperts) -> str:
        """The EPLB communicator backend; resolves an unset one on CUDA once
        the EP group exists and records it in the config."""
        eplb_config = self.parallel_config.eplb_config
        if eplb_config.communicator is None:
            from vllm.distributed.nixl_utils import is_nixl_available

            eplb_config.communicator = select_eplb_communicator(
                in_nvlink_domain=eplb_group_in_nvlink_domain(
                    get_eplb_group(), model.expert_weights[0][0].device
                ),
                nixl_available=is_nixl_available(),
                use_async=eplb_config.use_async,
                # Rubin (VR): NIXL/UCX EPLB reads segfault.
                nixl_eplb_broken=current_platform.is_device_capability(107),
            )
            logger.info_once("EPLB communicator (auto): %s", eplb_config.communicator)
        return eplb_config.communicator

    def create_communicator(
        self, model_config: ModelConfig, group_coordinator: GroupCoordinator
    ) -> EplbCommunicator:
        model_state = self.model_states[model_config.compute_hash()]
        backend = self.parallel_config.eplb_config.communicator
        assert backend is not None
        return create_eplb_communicator(
            group_coordinator,
            backend,
            model_state.model.expert_weights,
            model_state.expert_buffer,
        )

    def update_communicator(
        self,
        model_config: ModelConfig,
        communicator: EplbCommunicator,
    ) -> None:
        self.model_states[model_config.compute_hash()].communicator = communicator


@dataclass
class EplbLayerState:
    """Runtime EPLB data stored in the MoE layer."""

    expert_load_view: torch.Tensor | None = None
    logical_to_physical_map: torch.Tensor | None = None
    logical_replica_count: torch.Tensor | None = None
    should_record_tensor: torch.Tensor | None = None
    """
    Shared scalar bool tensor controlling whether to accumulate expert load
    metrics during this forward pass.  All layers reference the **same**
    tensor object, which is owned and updated by :class:`EplbState`.

    Set to ``False`` for the first ``step_interval - window_size`` steps of
    each rearrangement period: those steps would be overwritten in the
    sliding window before the next rearrangement, so recording them wastes
    GPU work.
    """
    num_unpadded_tokens_tensors: list[torch.Tensor] | None = None
    """
    Reference to the parent :class:`EplbModelState`'s tensor list so the
    router can read the correct per-[u]batch unpadded token count.
    """

    def set_layer_state(
        self,
        moe_layer_idx: int,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.expert_load_view = expert_load_view[moe_layer_idx]
        self.logical_to_physical_map = logical_to_physical_map[moe_layer_idx]
        self.logical_replica_count = logical_replica_count[moe_layer_idx]


def _agree_packs_per_gpu(model: MixtureOfExperts) -> int:
    """``model.eplb_packs_per_rank`` (1 when absent) reduced with MIN over the EP
    group: a rank whose layers do not split work by die (no trusted die map, other
    buckets) pulls every rank back to whole-GPU balancing, so no rank computes a
    different physical-to-logical map. Collective; called once per model state, at
    the same point of the (collective) first rearrangement on every rank. Every
    worker logs its local and the agreed value (A/B gate evidence)."""
    local = max(int(getattr(model, "eplb_packs_per_rank", 1) or 1), 1)
    agreed = local
    group = get_ep_group()
    cpu_group = getattr(group, "cpu_group", None)
    if cpu_group is not None and cpu_group.size() > 1:
        t = torch.tensor([local], dtype=torch.int64, device="cpu")
        all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=cpu_group)
        agreed = int(t.item())
    elif group.device_group.size() > 1:
        device = getattr(group, "device", None) or torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )
        t = torch.tensor([local], dtype=torch.int64, device=device)
        all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=group.device_group)
        with gpu_sync_allowed():
            agreed = int(t.item())
    layers = getattr(model, "moe_layers", None) or []
    streams = sum(bool(getattr(m, "die_streams", False)) for m in layers)
    buckets = [
        (
            getattr(b, "variant", None),
            getattr(b, "max_tokens", None),
            getattr(b, "die_sm_mask32", None) is not None,
            getattr(b, "max_sm_count", None),
        )
        for b in (getattr(layers[0], "buckets", ()) if layers else ())
    ]
    logger.info_once(
        "EPLB: die packs per GPU local %d (die-streaming MoE layers %d/%d; layer 0 "
        "buckets (variant, max_tokens, die mask, sm cap) %s), EP-agreed %d.",
        local,
        streams,
        len(layers),
        str(buckets),  # info_once args are cache keys: hashable only
        agreed,
        scope="process",
    )
    return agreed


def _policy_packs_per_gpu(
    packs: int, num_replicas: int, num_gpus: int, num_nodes: int
) -> int:
    """Balance units per GPU for the policy: ``packs`` (the EP-agreed
    ``model.eplb_packs_per_rank``, e.g. 2 when every GPU streams its local experts
    as two die halves, physical local slots ``[0, L/2)`` on one die's SMs and
    ``[L/2, L)`` on the other's), else 1. Falls back to 1 when the slot count does
    not split evenly. Deterministic in its (EP-uniform) arguments."""
    packs = max(int(packs or 1), 1)
    if packs > 1 and (
        num_replicas % (num_gpus * packs) or (num_gpus * packs) % max(num_nodes, 1)
    ):
        logger.warning_once(
            "EPLB: %d physical experts do not split into %d packs per GPU; "
            "balancing whole GPUs.",
            num_replicas,
            packs,
            scope="process",
        )
        return 1
    if packs > 1:
        logger.info_once(
            "EPLB: placing experts over %d packs per GPU (die halves).",
            packs,
            scope="process",
        )
    return packs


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


def _logical_maps_np(
    p2l: np.ndarray, num_logical_experts: int
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy `compute_logical_maps` for host maps: replicas of each logical
    expert in ascending physical-slot order, -1 padded."""
    num_layers = p2l.shape[0]
    li, pi = np.nonzero(p2l >= 0)
    ei = p2l[li, pi]
    count = np.zeros((num_layers, num_logical_experts), dtype=np.int64)
    np.add.at(count, (li, ei), 1)
    out = np.full(
        (num_layers, num_logical_experts, int(count.max()) if count.size else 0),
        -1,
        dtype=np.int64,
    )
    order = np.lexsort((pi, ei, li))
    li, pi, ei = li[order], pi[order], ei[order]
    first = np.ones(li.shape[0], dtype=bool)
    first[1:] = (li[1:] != li[:-1]) | (ei[1:] != ei[:-1])
    pos = np.arange(li.shape[0])
    replica = pos - np.maximum.accumulate(np.where(first, pos, 0))
    out[li, ei, replica] = pi
    return out, count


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

    if device.type == "cpu":
        # Vectorized: the per-slot loop below costs ~10-40 ms per layer on the
        # host, which async EPLB pays on the step loop for every layer.
        out_np, count_np = _logical_maps_np(
            physical_to_logical_map_view.numpy(), num_logical_experts
        )
        out_t = torch.from_numpy(out_np).to(dtype)
        count_t = torch.from_numpy(count_np).to(dtype)
        if per_layer:
            return out_t.squeeze(0), count_t.squeeze(0)
        return out_t, count_t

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

    running_count = torch.zeros_like(logical_replica_count)
    layer_indices = torch.arange(num_layers, device=device)
    for phys_idx in range(num_physical):
        # Logical expert at physical slot phys_idx for each layer
        logical_expert_ids = physical_to_logical_map_view[:, phys_idx]  # [num_layers]

        # Scale up will set the logical expert ids to -1 for all new physical experts.
        # Only consider "valid" experts when setting up the logical_to_physical map.
        valid_expert_mask = logical_expert_ids >= 0
        if not valid_expert_mask.any():
            continue
        valid_layers = layer_indices[valid_expert_mask]
        valid_experts = logical_expert_ids[valid_expert_mask]

        # Use the current running count as the replica index, then increment it.
        replica_idx = running_count[valid_layers, valid_experts]
        logical_to_physical_map_out[valid_layers, valid_experts, replica_idx] = phys_idx
        running_count[valid_layers, valid_experts] += 1

    # If computing maps for a single layer, squeeze out the extra layer dimension
    # before returning
    if per_layer:
        return logical_to_physical_map_out.squeeze(0), logical_replica_count.squeeze(0)
    return logical_to_physical_map_out, logical_replica_count


def _pad_out_tensor(src: torch.Tensor, dst: torch.Tensor) -> None:
    src_padding = dst.shape[-1] - src.shape[-1]
    assert src_padding >= 0
    new_src = torch.nn.functional.pad(src, (0, src_padding), value=-1)
    # The map is committed from the host once per layer per rearrangement. A
    # pageable-source copy would block the step loop until the GPU drains.
    if PIN_MEMORY and new_src.is_cpu:
        new_src = new_src.pin_memory()
        dst.copy_(new_src, non_blocking=True)
        return
    with gpu_sync_allowed():
        dst.copy_(new_src)


def _commit_eplb_maps_for_layer(
    model_state: EplbModelState,
    new_physical_to_logical_map: torch.Tensor,
    layer: int,
) -> None:
    """Per-layer version of _commit_eplb_maps that's used by the sync portion of EPLB
    when running async EPLB. Copies all of the new_* maps into model_state. After this
    function completes, the new mappings will become the current mappings and will be
    visible to the model.
    """
    # Commit physical_to_logical_map
    src = new_physical_to_logical_map
    dst = model_state.physical_to_logical_map[layer]
    assert src.shape == dst.shape, (
        "The number of physical experts must stay the same while running Async EPLB. "
        f"Current number of physical experts: {dst.shape[0]}. New number of physical "
        f"experts {src.shape[0]}."
    )
    if PIN_MEMORY and src.is_cpu:
        src = src.new_empty(src.shape, pin_memory=True).copy_(src)
    dst.copy_(src, non_blocking=True)

    num_logical_experts = model_state.logical_to_physical_map.shape[1]
    new_logical, new_replica_count = compute_logical_maps(src, num_logical_experts)
    # Commit logical_to_physical_map
    _pad_out_tensor(src=new_logical, dst=model_state.logical_to_physical_map[layer])

    # Commit logical_replica_count
    src = new_replica_count
    dst = model_state.logical_replica_count[layer]
    assert src.shape == dst.shape
    if PIN_MEMORY:
        src = src.pin_memory()
    dst.copy_(src, non_blocking=True)


def _commit_eplb_maps(
    model_state: EplbModelState,
    new_physical_to_logical_map: torch.Tensor,
) -> None:
    """Copies all of the new_* maps into model_state. After this function completes,
    the new mappings will become the current mappings and will be visible to the
    model.
    """
    # Commit physical_to_logical_map
    src = new_physical_to_logical_map
    dst = model_state.physical_to_logical_map

    if PIN_MEMORY and src.is_cpu:
        src = src.new_empty(src.shape, pin_memory=True).copy_(src)
    # When the number of physical experts changes, refresh the active map view to
    # cover the new size before copying it.
    if src.shape[1] != dst.shape[1]:
        dst = model_state.physical_to_logical_map_buffer[:, : src.shape[1]]
        assert dst.shape == src.shape
        model_state.physical_to_logical_map = dst
    dst.copy_(src, non_blocking=True)

    num_logical_experts = model_state.logical_to_physical_map.shape[1]
    new_logical, new_replica_count = compute_logical_maps(src, num_logical_experts)
    # Commit logical_to_physical_map
    _pad_out_tensor(
        src=new_logical,
        dst=model_state.logical_to_physical_map,
    )

    # Commit logical_replica_count
    src = new_replica_count
    dst = model_state.logical_replica_count
    if PIN_MEMORY:
        src = src.pin_memory()
    dst.copy_(src, non_blocking=True)


def _move_to_workspace(
    model_state: EplbModelState,
    ep_rank: int,
) -> None:
    pending = model_state.pending_result
    assert pending is not None
    # A list is a layer group staged together in the buffer (one shared event).
    results = pending if isinstance(pending, list) else [pending]
    for result in results:
        move_from_buffer(
            expert_weights=model_state.model.expert_weights[result.layer_idx],
            expert_weights_buffers=model_state.expert_buffer,
            transfer_metadata=result.transfer_metadata,
            new_indices=result.new_physical_to_logical_map.numpy(),
            ep_rank=ep_rank,
        )
        _commit_eplb_maps_for_layer(
            model_state,
            new_physical_to_logical_map=result.new_physical_to_logical_map,
            layer=result.layer_idx,
        )

    if results[-1].layer_idx == model_state.model.num_moe_layers - 1:
        model_state.rebalanced = False

    # Reset pending_result before unblocking the async worker
    model_state.pending_result = None
    result.consumed_event.record()


def _log_expert_digest(state: EplbModelState, tag: str) -> None:
    """K31_EPLB_DIGEST=1 (validation only): log a digest of this rank's expert
    weights in logical expert order (see _expert_digest): equal to the startup
    value after every correct rearrangement, in either transfer-buffer mode."""
    import os

    if os.environ.get("K31_EPLB_DIGEST") != "1":
        return
    acc = 0
    try:
        acc = _expert_digest(state)
    except Exception as e:  # validation only: never break serving
        logger.warning("EPLB-DIGEST %s failed: %s", tag, e)
        return
    if get_eplb_group().rank_in_group == 0:
        logger.info("EPLB-DIGEST %s logical-order digest %016x", tag, acc)


def _expert_digest(state: EplbModelState) -> int:
    """Digest of all expert weights in LOGICAL expert order (collective over the
    EPLB group): per-row int64 sums of each local expert row are all-gathered to
    physical slot order and permuted by physical_to_logical_map, so the value is
    placement-invariant and must equal the startup digest after every correct
    rearrangement (R0: one physical slot per logical expert)."""
    group = get_eplb_group()
    acc = 0
    with gpu_sync_allowed():
        p2l = state.physical_to_logical_map.cpu()
        for li, layer in enumerate(state.model.expert_weights):
            for w in layer:
                rows = w.reshape(w.shape[0], -1)
                if rows.shape[1] * rows.element_size() % 4 == 0:
                    rows = rows.view(torch.int32)
                rs = rows.sum(dim=1, dtype=torch.int64)
                g = torch.empty(rs.numel() * group.world_size, dtype=torch.int64,
                                device=rs.device)
                torch.distributed.all_gather_into_tensor(g, rs, group=group.device_group)
                g = g.cpu()
                logical = torch.empty_like(g)
                logical[p2l[li, : g.numel()].long()] = g
                idx = torch.arange(1, g.numel() + 1, dtype=torch.int64)
                acc = (acc * 1000003 + int((logical * idx).sum().item())) % (1 << 61)
    return acc


# Sync rearrangement transfer path.
# VLLM_EPLB_SYNC_PATH: "per_layer" (CPU barrier pair + per-row copy_ per layer)
# or "gpu_ordered" (symm_mem GPU barriers + one SM push launch per tensor,
# batched local stages / copy-back, no host wait inside the layer loop). Both
# move the same rows to the same slots. VLLM_EPLB_SYNC_PATH_CYCLE (comma list)
# picks the path of non-profile rearrangement k as entry k mod n (in-server
# A/B). VLLM_EPLB_PHASE_LOG=1: per-rearrangement phase times (device drained
# at each mark; validation only).
_SYNC_PATHS = ("per_layer", "gpu_ordered")


def _sync_path_env() -> tuple[str, list[str]]:
    import os

    default = os.environ.get("VLLM_EPLB_SYNC_PATH", "per_layer").strip()
    cycle = [
        c.strip()
        for c in os.environ.get("VLLM_EPLB_SYNC_PATH_CYCLE", "").replace(":", ",").split(",")
        if c.strip()
    ]
    for c in [default, *cycle]:
        if c not in _SYNC_PATHS:
            raise ValueError(f"VLLM_EPLB_SYNC_PATH(_CYCLE): unknown path {c!r}")
    return default, cycle


def _sync_path_for(k: int) -> str:
    default, cycle = _sync_path_env()
    return cycle[k % len(cycle)] if cycle else default


def _sync_path_may_be_gpu_ordered() -> bool:
    default, cycle = _sync_path_env()
    return "gpu_ordered" in (default, *cycle)


class _PhaseClock:
    """Wall time per rearrangement phase; the device is drained at each mark
    (validation only, VLLM_EPLB_PHASE_LOG=1)."""

    def __init__(self) -> None:
        import os

        self.enabled = os.environ.get("VLLM_EPLB_PHASE_LOG") == "1"
        self.parts: list[tuple[str, float]] = []
        if self.enabled:
            with gpu_sync_allowed():
                torch.cuda.synchronize()
            self.t0 = self.t = time.perf_counter()

    def host(self, name: str) -> None:
        """Host time since the last mark, without draining the device."""
        if self.enabled:
            now = time.perf_counter()
            self.parts.append((name, now - self.t))
            self.t = now

    def mark(self, name: str) -> None:
        if self.enabled:
            with gpu_sync_allowed():
                torch.cuda.synchronize()
            now = time.perf_counter()
            self.parts.append((name, now - self.t))
            self.t = now

    def summary(self) -> str:
        if not self.enabled:
            return "(phase log off: VLLM_EPLB_PHASE_LOG=1)"
        total = sum(d for _, d in self.parts)
        return f"total_ms={total * 1e3:.1f} " + " ".join(
            f"{n}={d * 1e3:.1f}" for n, d in self.parts
        )


def _warm_on_demand_comm(model: MixtureOfExperts, log: bool) -> None:
    """on_demand + gpu_ordered: before serving, run every first-use cost of a
    rearrangement's communicator once (collective): the EPLB CPU group's
    connections, a symm_mem rendezvous on the EPLB group, the GPU barrier and
    the push kernel, on a 256-byte buffer that is freed again."""
    t0 = time.perf_counter()
    w = model.expert_weights[0][0]
    tiny = [torch.empty((1, 256), dtype=torch.uint8, device=w.device)]
    comm = SymmMemEplbCommunicator(get_eplb_group(), tiny)
    comm.warmup_gpu_ordered()
    with gpu_sync_allowed():
        torch.cuda.synchronize(w.device)
    torch.distributed.barrier(group=get_eplb_group().cpu_group)
    del comm
    if log:
        logger.info(
            "EPLB on-demand comm warmup: symm_mem rendezvous + GPU barrier + push "
            "kernel in %.3f s",
            time.perf_counter() - t0,
        )


# Free device memory every EP rank must keep beyond the on-demand buffer.
_ON_DEMAND_MARGIN_BYTES = 1 << 30


def _keep_torch_cache() -> bool:
    import os

    return os.environ.get("VLLM_EPLB_ONDEMAND_KEEP_CACHE") == "1"


def _on_demand_buffer_bytes(model: MixtureOfExperts) -> int:
    """Bytes of the symm_mem receive buffer: one MoE layer of local experts."""
    return sum(-(-w.nbytes // 256) * 256 for w in model.expert_weights[0])


def _acquire_on_demand_buffer(state: EplbModelState, log: bool) -> bool:
    """Allocate the symm_mem receive buffer for one rearrangement (collective
    over the EPLB group). Returns False, on every rank, when the buffer does not
    fit the free device memory of some rank; the rearrangement is then skipped."""
    group = get_eplb_group()
    device = state.model.expert_weights[0][0].device
    need = _on_demand_buffer_bytes(state.model)
    with gpu_sync_allowed():
        torch.cuda.synchronize(device)
    # Blocks the torch caching allocator holds but does not use (activation
    # peaks) are not free to the symm_mem allocator: return them first. The
    # next steps re-allocate what they need from the device.
    reserved_before = torch.cuda.memory_reserved(device)
    # VLLM_EPLB_ONDEMAND_KEEP_CACHE=1: release the torch cache
    # only when the device does not already have the buffer free; returning
    # 20+ GiB of activation blocks costs the release here and their
    # re-allocation in the next forwards.
    if not (
        _keep_torch_cache()
        and torch.cuda.mem_get_info(device)[0] >= need + _ON_DEMAND_MARGIN_BYTES
    ):
        torch.cuda.empty_cache()
    free_before = torch.cuda.mem_get_info(device)[0]
    free_min = torch.tensor([free_before], dtype=torch.int64)
    all_reduce(free_min, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    if int(free_min.item()) < need + _ON_DEMAND_MARGIN_BYTES:
        if log:
            logger.warning(
                "EPLB on-demand buffer: skip rearrangement (min free %.2f GiB < "
                "need %.2f GiB + margin %.2f GiB; torch cache released %.2f GiB)",
                int(free_min.item()) / 2**30,
                need / 2**30,
                _ON_DEMAND_MARGIN_BYTES / 2**30,
                (reserved_before - torch.cuda.memory_reserved(device)) / 2**30,
            )
        return False
    t0 = time.perf_counter()
    communicator = create_eplb_communicator(
        group_coordinator=group,
        backend="symm_mem",
        expert_weights=state.model.expert_weights,
        expert_buffer=None,
    )
    buffer = communicator.owned_expert_buffer
    assert buffer is not None
    state.communicator = communicator
    state.expert_buffer = list(buffer)
    state.on_demand_t0 = t0
    state.on_demand_free_before = free_before
    if log:
        logger.info(
            "EPLB on-demand buffer: allocated %.2f GiB in %.3f s (min free %.2f GiB, "
            "torch cache released %.2f GiB)",
            need / 2**30,
            time.perf_counter() - t0,
            int(free_min.item()) / 2**30,
            (reserved_before - torch.cuda.memory_reserved(device)) / 2**30,
        )
    return True


def _release_on_demand_buffer(state: EplbModelState, log: bool) -> None:
    """Drop the rearrangement's buffer and communicator after the copies are
    done, so the memory returns to the device (checked against the free memory
    before the allocation)."""
    device = state.model.expert_weights[0][0].device
    with gpu_sync_allowed():
        torch.cuda.synchronize(device)
    torch.distributed.barrier(group=get_eplb_group().cpu_group)
    state.communicator = None
    state.expert_buffer = []
    if not _keep_torch_cache():
        torch.cuda.empty_cache()
    free_after = torch.cuda.mem_get_info(device)[0]
    if log:
        logger.info(
            "EPLB on-demand buffer: freed after %.3f s (free before %.2f GiB, "
            "after %.2f GiB)",
            time.perf_counter() - getattr(state, "on_demand_t0", time.perf_counter()),
            getattr(state, "on_demand_free_before", 0) / 2**30,
            free_after / 2**30,
        )
