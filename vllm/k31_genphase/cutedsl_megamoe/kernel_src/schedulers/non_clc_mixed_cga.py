"""Reusable preferred/fallback cluster scheduling without hardware CLC."""

import dataclasses
from typing import List, Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass._mlir import ir
from cutlass.cutlass_dsl import Boolean, Int32, Int64, extract_mlir_values, new_from_mlir_values

from ...helpers.device_workspace import DeviceWorkspace
from ...helpers.smem_workspace import SmemWorkspace
from .base import WorkIdAcquisitionMode
from .work_id_claim import (
    AtomicCounterWorkIdState,
    FixedGroupMixedCgaAtomicCounterWorkIdState,
    GridStrideWorkIdState,
    broadcast_atomic_counter_ready,
    broadcast_atomic_counter_ready_or_claim,
    claim_work_id,
    early_exit_max_work_id,
    initialize_fixed_group_mixed_cga_work_id_state,
)


@dataclasses.dataclass(frozen=True)
class NonClcMixedCgaConfig:
    """Static launch geometry shared by non-CLC mixed-CGA schedulers."""

    preferred_cluster_shape: Tuple[int, int]
    fallback_cluster_shape: Optional[Tuple[int, int]]
    launch_cluster_count: Optional[int]
    preferred_cluster_count: Optional[int]
    fallback_cluster_count: Optional[int]
    mn_split_factors: Tuple[int, int] = dataclasses.field(init=False)
    split_factor: int = dataclasses.field(init=False)
    launch_cluster_cnt_merge_as_preferred: int = dataclasses.field(init=False)
    total_cta_cnt: int = dataclasses.field(init=False)
    is_mixed: bool = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        self._validate_shape(self.preferred_cluster_shape, "preferred_cluster_shape")
        preferred_cluster_size = self._shape_size(self.preferred_cluster_shape)
        if self.fallback_cluster_shape is not None:
            self._validate_shape(self.fallback_cluster_shape, "fallback_cluster_shape")
            has_no_fallback_clusters = (
                isinstance(self.fallback_cluster_count, int)
                and not isinstance(self.fallback_cluster_count, bool)
                and self.fallback_cluster_count == 0
            )
            if self.fallback_cluster_shape == self.preferred_cluster_shape or has_no_fallback_clusters:
                object.__setattr__(self, "fallback_cluster_shape", None)
                object.__setattr__(self, "preferred_cluster_count", None)
                object.__setattr__(self, "fallback_cluster_count", None)

        if self.fallback_cluster_shape is None:
            if not self._is_positive_int(self.launch_cluster_count):
                raise ValueError("launch_cluster_count must be positive when fallback_cluster_shape is absent.")
            mn_split_factors = (1, 1)
            split_factor = 1
            launch_cluster_cnt_merge_as_preferred = self.launch_cluster_count
            is_mixed = False
        else:
            if len(self.fallback_cluster_shape) != len(self.preferred_cluster_shape):
                raise ValueError("preferred and fallback cluster shapes must have equal rank.")
            if not self._is_positive_int(self.preferred_cluster_count):
                raise ValueError("preferred_cluster_count must be positive when fallback_cluster_shape is present.")
            if (
                isinstance(self.fallback_cluster_count, bool)
                or not isinstance(self.fallback_cluster_count, int)
                or self.fallback_cluster_count < 0
            ):
                raise ValueError(
                    "fallback_cluster_count must be a non-negative Python int when fallback_cluster_shape is present."
                )

            mn_split_factors = (
                self.preferred_cluster_shape[0] // self.fallback_cluster_shape[0],
                self.preferred_cluster_shape[1] // self.fallback_cluster_shape[1],
            )
            if any(
                preferred_dimension % fallback_dimension != 0
                for preferred_dimension, fallback_dimension in zip(
                    self.preferred_cluster_shape, self.fallback_cluster_shape
                )
            ):
                raise ValueError("Every preferred cluster dimension must be divisible by its fallback dimension.")
            split_factor = self._shape_size(mn_split_factors)
            is_mixed = self.fallback_cluster_shape != self.preferred_cluster_shape
            if is_mixed:
                if split_factor > 16 or split_factor & (split_factor - 1):
                    raise ValueError("The preferred/fallback cluster split factor must be a power of two at most 16.")
                if self.fallback_cluster_count % split_factor != 0:
                    raise ValueError(
                        "fallback_cluster_count must be divisible by the preferred/fallback cluster split factor."
                    )
                launch_cluster_cnt_merge_as_preferred = (
                    self.preferred_cluster_count + self.fallback_cluster_count // split_factor
                )
            else:
                launch_cluster_cnt_merge_as_preferred = self.preferred_cluster_count + self.fallback_cluster_count

        if launch_cluster_cnt_merge_as_preferred <= 0:
            raise ValueError("The resolved launch must contain at least one cluster merged as preferred.")
        object.__setattr__(self, "mn_split_factors", mn_split_factors)
        object.__setattr__(self, "split_factor", split_factor)
        object.__setattr__(self, "launch_cluster_cnt_merge_as_preferred", launch_cluster_cnt_merge_as_preferred)
        object.__setattr__(self, "total_cta_cnt", launch_cluster_cnt_merge_as_preferred * preferred_cluster_size)
        object.__setattr__(self, "is_mixed", is_mixed)

    @staticmethod
    def _shape_size(shape: Tuple[int, int]) -> int:
        result = 1
        for dimension in shape:
            result *= dimension
        return result

    @staticmethod
    def _is_positive_int(value) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    @classmethod
    def _validate_shape(cls, shape: Tuple[int, int], field_name: str) -> None:
        if not isinstance(shape, tuple) or len(shape) != 2:
            raise TypeError(f"{field_name} must be a two-dimensional tuple.")
        if not all(cls._is_positive_int(dimension) for dimension in shape):
            raise ValueError(f"{field_name} dimensions must be positive Python ints.")


class NonClcMixedCgaSchedulerWorker:
    """Compose canonical work-ID acquisition with preferred/fallback cluster splitting."""

    cluster_pipeline_mbarriers_region = "non_clc_mixed_cga.cluster_pipeline_mbarriers"
    cluster_broadcast_region = "non_clc_mixed_cga.cluster_broadcast"
    work_id_counter_region = "non_clc_mixed_cga.work_id_counters"
    fallback_registration_counter_region = "non_clc_mixed_cga.fallback_registration_counter"
    fallback_group_token_region = "non_clc_mixed_cga.fallback_group_tokens"  # nosec B105

    def __init__(
        self,
        *,
        config: NonClcMixedCgaConfig,
        work_id_mode: WorkIdAcquisitionMode,
        stream_count: int,
        work_id_stride: Optional[int] = None,
        early_exit_cluster_start: Optional[int] = None,
        early_exit_work_id_limit: Optional[int] = None,
    ) -> None:
        if work_id_mode not in ("grid_stride", "atomic_counter"):
            raise ValueError("Non-CLC mixed-CGA scheduling supports grid_stride or atomic_counter work IDs.")
        if isinstance(stream_count, bool) or not isinstance(stream_count, int) or stream_count <= 0:
            raise ValueError("stream_count must be a positive Python int.")
        if work_id_stride is None:
            work_id_stride = config.launch_cluster_cnt_merge_as_preferred
        if isinstance(work_id_stride, bool) or not isinstance(work_id_stride, int) or work_id_stride <= 0:
            raise ValueError("work_id_stride must be a positive Python int.")
        self.config = config
        self.work_id_mode = work_id_mode
        self.stream_count = stream_count
        # The work stream can have fewer participants than the physical launch
        # when some clusters only communicate. Atomic claims do not use this.
        self.work_id_stride = work_id_stride
        # Atomic claims only: clusters with blockIdx.z >= early_exit_cluster_start stop
        # claiming at early_exit_work_id_limit (same cutoff as ContiguousFc1Scheduler).
        self.early_exit_cluster_start = early_exit_cluster_start
        self.early_exit_work_id_limit = early_exit_work_id_limit

    @property
    def max_fallback_cluster_count(self) -> int:
        """Upper bound on physical fallback clusters: every preferred-cluster slot of the launch split."""
        return self.config.launch_cluster_cnt_merge_as_preferred * self.config.split_factor

    def register_smem_regions(self, smem_workspace: SmemWorkspace) -> None:
        """Register the cluster-local claim broadcast channel."""
        if self.work_id_mode == "atomic_counter":
            smem_workspace.register_mbarrier(self.cluster_pipeline_mbarriers_region, 2)
            smem_workspace.register_tensor(self.cluster_broadcast_region, cutlass.Int32, (1,))

    def register_device_workspace(self, device_workspace: DeviceWorkspace) -> None:
        """Register atomic counters and optional fixed-group fallback handoff state."""
        if self.work_id_mode == "atomic_counter":
            device_workspace.register(
                self.work_id_counter_region,
                cutlass.Int32,
                (self.stream_count,),
                buffer_space="local",
                reset="tail_reset",
            )
            if self.config.is_mixed:
                device_workspace.register(
                    self.fallback_registration_counter_region,
                    cutlass.Int32,
                    (1,),
                    buffer_space="local",
                    reset="tail_reset",
                )
                # Under PDL more slots can split into fallback clusters than the host plan assumed: size the group
                # table for every slot splitting.
                device_workspace.register(
                    self.fallback_group_token_region,
                    cutlass.Int64,
                    (self.max_fallback_cluster_count,),
                    buffer_space="local",
                    reset="tail_reset",
                )

    @cute.jit
    def assign_device_members(
        self,
        *,
        is_fallback_cluster: Optional[Boolean],
        block_idx: Tuple,
        smem_workspace: SmemWorkspace,
        smem_base: cute.Pointer,
        device_workspace: DeviceWorkspace,
    ) -> None:
        """Bind one active cluster to the configured non-CLC claim backend."""
        if cutlass.const_expr(self.config.is_mixed and is_fallback_cluster is None):
            raise ValueError("is_fallback_cluster is required for a true mixed-CGA launch.")

        active_cluster_m = self.config.preferred_cluster_shape[0]
        active_cluster_n = self.config.preferred_cluster_shape[1]
        if cutlass.const_expr(self.config.is_mixed):
            if is_fallback_cluster:
                active_cluster_m = Int32(self.config.fallback_cluster_shape[0])
                active_cluster_n = Int32(self.config.fallback_cluster_shape[1])

        cta_coord_in_active_cluster = (
            Int32(block_idx[0]) % Int32(active_cluster_m),
            Int32(block_idx[1]) % Int32(active_cluster_n),
            Int32(0),
        )
        cta_coord_in_preferred_cluster = cta_coord_in_active_cluster

        if cutlass.const_expr(self.config.is_mixed and self.work_id_mode == "grid_stride"):
            if is_fallback_cluster:
                flattened_index = Int32(0)
                dimension_stride = 1
                for dimension_idx in cutlass.range_constexpr(len(self.config.mn_split_factors)):
                    preferred_dimension = self.config.preferred_cluster_shape[dimension_idx]
                    fallback_dimension = self.config.fallback_cluster_shape[dimension_idx]
                    inner_coordinate = (Int32(block_idx[dimension_idx]) % Int32(preferred_dimension)) // Int32(
                        fallback_dimension
                    )
                    flattened_index = flattened_index + inner_coordinate * Int32(dimension_stride)
                    dimension_stride *= self.config.mn_split_factors[dimension_idx]
                cta_coord_in_preferred_cluster = self._preferred_cluster_cta_coord(
                    cta_coord_in_active_cluster, flattened_index
                )
        self.cta_coord_in_preferred_cluster = cta_coord_in_preferred_cluster

        if cutlass.const_expr(self.work_id_mode == "atomic_counter"):
            active_cluster_size = active_cluster_m * active_cluster_n
            cluster_pipeline = pipeline.PipelineAsync.create(
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * active_cluster_size),
                barrier_storage=smem_workspace.ptr(self.cluster_pipeline_mbarriers_region, smem_base),
                defer_sync=True,
            )
            max_work_id = None
            if cutlass.const_expr(
                self.early_exit_cluster_start is not None
                and self.early_exit_work_id_limit is not None
            ):
                max_work_id = early_exit_max_work_id(
                    Int32(block_idx[2]), self.early_exit_cluster_start, self.early_exit_work_id_limit
                )
            atomic_counter_state = AtomicCounterWorkIdState(
                counter_pointer=device_workspace.ptr(self.work_id_counter_region),
                counter_count=self.stream_count,
                broadcast_pointer=smem_workspace.ptr(self.cluster_broadcast_region, smem_base),
                is_leader_cta=(cta_coord_in_active_cluster[0] + cta_coord_in_active_cluster[1]) == Int32(0),
                cluster_pipeline=cluster_pipeline,
                producer_state=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1),
                consumer_state=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1),
                cluster_size=active_cluster_size,
                max_work_id=max_work_id,
            )
            if cutlass.const_expr(self.config.is_mixed):
                self._cta_coord_in_active_cluster = cta_coord_in_active_cluster
                self._work_id_state = FixedGroupMixedCgaAtomicCounterWorkIdState(
                    atomic_counter_state=atomic_counter_state,
                    registration_counter_pointer=device_workspace.ptr(self.fallback_registration_counter_region),
                    group_token_pointer=device_workspace.ptr(self.fallback_group_token_region),
                    split_factor=self.config.split_factor,
                    fallback_cluster_count=self.max_fallback_cluster_count,
                    is_fallback_cluster=is_fallback_cluster,
                    fallback_group_idx=Int32(0),
                    in_group_idx=Int32(0),
                    previous_token=Int64(0),
                    next_generation=Int32(1),
                    claimed_counter_index=Int32(0),
                )
            else:
                self._work_id_state = atomic_counter_state
        else:
            self._work_id_state = GridStrideWorkIdState(
                next_work_id=Int32(block_idx[2]),
                work_id_stride=Int32(self.work_id_stride),
            )
        self.claimed_stream_index = Int32(0)

    @cute.jit
    def initialize_fallback_group(self) -> None:
        """Register one physical fallback cluster with its fixed logical group."""
        if cutlass.const_expr(self.config.is_mixed and self.work_id_mode == "atomic_counter"):
            self._work_id_state = initialize_fixed_group_mixed_cga_work_id_state(self._work_id_state)
            if self._work_id_state.is_fallback_cluster:
                self.cta_coord_in_preferred_cluster = self._preferred_cluster_cta_coord(
                    self._cta_coord_in_active_cluster, self._work_id_state.in_group_idx
                )

    @cute.jit
    def _preferred_cluster_cta_coord(
        self, cta_coord_in_active_cluster: cute.Coord, inner_cluster_idx: Int32
    ) -> cute.Coord:
        inner_cluster_m = inner_cluster_idx % Int32(self.config.mn_split_factors[0])
        inner_cluster_n = (inner_cluster_idx // Int32(self.config.mn_split_factors[0])) % Int32(
            self.config.mn_split_factors[1]
        )
        return (
            cta_coord_in_active_cluster[0] + inner_cluster_m * Int32(self.config.fallback_cluster_shape[0]),
            cta_coord_in_active_cluster[1] + inner_cluster_n * Int32(self.config.fallback_cluster_shape[1]),
            Int32(0),
        )

    @cute.jit
    def finish_claim_channel(self) -> None:
        """Scheduler warp, once after the last claim: the leader waits until every peer's remote arrive has landed.

        Peers arrive on the leader's empty mbarrier over DSMEM after each broadcast (``sync_object_empty.arrive`` in
        work_id_claim). The gen-phase kernels' last-arriver tail has no grid sync to keep the leader resident, so the
        leader must not exit while an arrive is in flight: the gen-phase kernel calls this in every build, the
        Blackwell one in its decode builds (its grouped / phase_interleave builds exit without this drain).
        ``producer_tail`` waits for the empty phase of the last broadcast (all ``32 * cluster_size`` arrives). It cannot
        deadlock: every scheduler warp consumes every broadcast, including the past-the-end ids. No-op without the
        atomic_counter claim channel.
        """
        if cutlass.const_expr(self.work_id_mode == "atomic_counter"):
            if cutlass.const_expr(self.config.is_mixed):
                raise ValueError(
                    "finish_claim_channel drains the physical-cluster claim channel; fixed fallback groups share one "
                    "work id across split_factor clusters and are not supported by the early-exit tail."
                )
            # The else-branch re-assignment yields the state from the dynamic ``if``, carrying producer_tail's in-place
            # producer_state advance.
            work_id_state = self._work_id_state
            if self._work_id_state.is_leader_cta:
                self._work_id_state.cluster_pipeline.producer_tail(self._work_id_state.producer_state)
            else:
                self._work_id_state = work_id_state

    @cute.jit
    def get_atomic_counter_pointer(self, stream_index: Int32) -> cute.Pointer:
        """Return one global work-ID counter pointer for read-only observation."""
        if cutlass.const_expr(self.work_id_mode != "atomic_counter"):
            raise ValueError("Work-ID counters are only available in atomic_counter mode.")
        work_id_state = self._work_id_state
        if cutlass.const_expr(isinstance(work_id_state, FixedGroupMixedCgaAtomicCounterWorkIdState)):
            work_id_state = work_id_state.atomic_counter_state
        return work_id_state.counter_pointer + stream_index

    @cute.jit
    def claim_next_work(self, stream_index=0) -> Int32:
        """Claim the next canonical work ID and update the preferred CTA coordinate."""
        claimed_work_id, self._work_id_state = claim_work_id(self._work_id_state, atomic_counter_index=stream_index)
        canonical_work_id = claimed_work_id
        if cutlass.const_expr(self.config.is_mixed and self.work_id_mode == "atomic_counter"):
            cta_coord_in_preferred_cluster = self._cta_coord_in_active_cluster
            if self._work_id_state.is_fallback_cluster:
                cta_coord_in_preferred_cluster = self._preferred_cluster_cta_coord(
                    self._cta_coord_in_active_cluster, self._work_id_state.in_group_idx
                )
            self.cta_coord_in_preferred_cluster = cta_coord_in_preferred_cluster
            self.claimed_stream_index = self._work_id_state.claimed_counter_index
        else:
            self.claimed_stream_index = Int32(stream_index)
        return canonical_work_id

    @cute.jit
    def cluster_uniform_counter_ready(
        self,
        counter_pointer: cute.Pointer,
        ready_threshold: Int32,
        ready_is_mask: bool = False,
    ) -> Boolean:
        """Return one leader-loaded readiness predicate to every active CTA.

        V1 deliberately excludes fixed fallback groups.  Their several
        physical clusters must rendezvous for every logical work-ID claim, so
        independently polling readiness could make group members take
        different claim paths.  Homogeneous preferred clusters have one shared
        claim/broadcast channel and therefore one uniform decision.
        """
        if cutlass.const_expr(self.work_id_mode != "atomic_counter"):
            raise ValueError(
                "cluster_uniform_counter_ready requires atomic-counter work IDs."
            )
        if cutlass.const_expr(self.config.is_mixed):
            raise NotImplementedError(
                "cluster-uniform readiness polling does not yet support fixed "
                "preferred/fallback groups."
            )
        ready, self._work_id_state = broadcast_atomic_counter_ready(
            self._work_id_state,
            counter_pointer,
            ready_threshold,
            ready_is_mask,
        )
        return ready

    @cute.jit
    def cluster_uniform_counter_ready_or_claim(
        self,
        ready_counter_pointer: cute.Pointer,
        ready_threshold: Int32,
        claim_stream_index=0,
        ready_is_mask: bool = False,
    ) -> Tuple[Boolean, Int32]:
        """Probe readiness or claim one ID, uniformly across one cluster."""
        if cutlass.const_expr(self.work_id_mode != "atomic_counter"):
            raise ValueError(
                "cluster_uniform_counter_ready_or_claim requires "
                "atomic-counter work IDs."
            )
        if cutlass.const_expr(self.config.is_mixed):
            raise NotImplementedError(
                "fused cluster readiness/claim does not support fixed "
                "preferred/fallback groups."
            )
        ready, claimed_work_id, self._work_id_state = (
            broadcast_atomic_counter_ready_or_claim(
                self._work_id_state,
                ready_counter_pointer,
                ready_threshold,
                atomic_counter_index=claim_stream_index,
                ready_is_mask=ready_is_mask,
            )
        )
        self.claimed_stream_index = Int32(claim_stream_index)
        return ready, claimed_work_id

    @cute.jit
    def produce_tail(self) -> None:
        """Atomic-counter leader waits for the cluster's final release, since peers release on its empty barrier."""
        if cutlass.const_expr(self.work_id_mode == "atomic_counter"):
            atomic_counter_state = self._work_id_state
            if cutlass.const_expr(isinstance(atomic_counter_state, FixedGroupMixedCgaAtomicCounterWorkIdState)):
                atomic_counter_state = atomic_counter_state.atomic_counter_state
            if atomic_counter_state.is_leader_cta:
                atomic_counter_state.cluster_pipeline.producer_tail(atomic_counter_state.producer_state.clone())

    def __extract_mlir_values__(self) -> List[ir.Value]:
        values: List[ir.Value] = []
        values.extend(extract_mlir_values(self._work_id_state))
        values.extend(extract_mlir_values(self.cta_coord_in_preferred_cluster))
        values.extend(extract_mlir_values(self.claimed_stream_index))
        if self.config.is_mixed and self.work_id_mode == "atomic_counter":
            values.extend(extract_mlir_values(self._cta_coord_in_active_cluster))
        return values

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "NonClcMixedCgaSchedulerWorker":
        value_index = 0

        def rebuild(field):
            nonlocal value_index
            field_value_count = len(extract_mlir_values(field))
            result = new_from_mlir_values(field, values[value_index : value_index + field_value_count])
            value_index += field_value_count
            return result

        result = type(self)(
            config=self.config,
            work_id_mode=self.work_id_mode,
            stream_count=self.stream_count,
            work_id_stride=self.work_id_stride,
            early_exit_cluster_start=self.early_exit_cluster_start,
            early_exit_work_id_limit=self.early_exit_work_id_limit,
        )
        result._work_id_state = rebuild(self._work_id_state)
        result.cta_coord_in_preferred_cluster = rebuild(self.cta_coord_in_preferred_cluster)
        result.claimed_stream_index = rebuild(self.claimed_stream_index)
        if self.config.is_mixed and self.work_id_mode == "atomic_counter":
            result._cta_coord_in_active_cluster = rebuild(self._cta_coord_in_active_cluster)
        if value_index != len(values):
            raise ValueError(
                f"NonClcMixedCgaSchedulerWorker MLIR value count mismatch: consumed {value_index}, got {len(values)}."
            )
        return result


__all__ = ["NonClcMixedCgaConfig", "NonClcMixedCgaSchedulerWorker"]
