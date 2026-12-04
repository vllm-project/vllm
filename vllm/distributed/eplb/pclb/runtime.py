# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step protocol of predict-and-correct EPLB (``EPLBConfig.mode="pclb"``).

On a prefill step, the router of each balanced MoE layer splits every
expert's tokens between its home slot and its replicas and adds the layer's
expert histogram to ``cnt``. After the last MoE layer, ``plan_and_pull`` runs on
a copy stream: it folds the histograms into per-layer forecasts, re-places the
replicas for the next step and pulls the new replicas' weights from their
owners over NVLink, overlapping the rest of the step. The first balanced layer
of the next prefill step waits for it, and so does a decode step at its start.

Decode steps route every token home. A layer whose MoE kernel hands every EP
rank every token and keeps each rank's own through ``expert_map`` (see
``logical_decode_blocker``) does so without a PCLB kernel: ``PclbLayer.map_ids``
returns the logical ids unchanged and points the experts' ``expert_map`` at
``logical_expert_map``, which maps each logical id to the local slot of its
home. The other layers run ``route_home``.

With ``PCLBConfig.decode_rebalance_interval`` set (tensor-parallel EP only),
decode steps instead count each balanced layer's experts inside the CUDA
graphs and route them with ``route_tp_decode`` over the current replicas. Every
that many decode steps, ``plan_and_pull_decode`` re-places the replicas from
those counts on the main stream between two graph replays, moving whole
experts only.

With ``VLLM_NVTX_SCOPES_FOR_PROFILING=1``, the host work of ``begin_step``,
of every ``route`` call and of the end-of-step launch is wrapped in the NVTX
ranges ``pclb.begin_step``, ``pclb.route[<layer>]`` and ``pclb.plan_and_pull``.
"""

import time
from typing import TYPE_CHECKING, Any

import torch
import torch.cuda.nvtx as nvtx

import vllm.envs as envs
from vllm.config import CUDAGraphMode
from vllm.distributed.eplb.pclb import ops
from vllm.distributed.eplb.pclb.layout import (
    EPOCH_MASK,
    PCLB_SUPPORTED_SLOTS_PER_RANK,
    PclbTopology,
    board_layout,
    router_workspace_numel,
)
from vllm.distributed.eplb.pclb.peer_memory import (
    SymmetricBoard,
    collect_storage_aliases,
    migrate_expert_weights,
    pad_peer_expert_weights,
    slot_bytes_view,
)
from vllm.distributed.eplb.pclb.settings import resolve_pclb_settings
from vllm.distributed.parallel_state import GroupCoordinator, get_ep_group
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ParallelConfig
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEExperts,
        FusedMoEPrepareAndFinalize,
    )
    from vllm.model_executor.models.interfaces import MixtureOfExperts

logger = init_logger(__name__)

_INT32 = torch.int32
_INT64 = torch.int64


def _layer_name(layer: object) -> str:
    return str(
        getattr(layer, "layer_name", None)
        or getattr(layer, "prefix", None)
        or type(layer).__name__
    )


def _check_layers(layers: list[Any]) -> int:
    """Check that PCLB can drive every MoE layer and return their top-k."""
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        DeepGemmMegaMoEExperts,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    top_ks: set[int] = set()
    for layer in layers:
        if isinstance(layer, DeepGemmMegaMoEExperts):
            top_ks.add(layer.top_k)
            continue
        name = _layer_name(layer)
        if not isinstance(layer, MoERunner):
            raise ValueError(
                f"eplb_config.mode='pclb' does not support the MoE layer {name} "
                f"({type(layer).__name__}); use eplb_config.mode='periodic'."
            )
        if layer.is_monolithic:
            raise ValueError(
                f"eplb_config.mode='pclb' needs a modular MoE kernel, but {name} "
                "uses a monolithic one; select another MoE backend."
            )
        if layer.eplb_state is None:
            raise ValueError(
                f"The MoE layer {name} is not set up for EPLB; the model must "
                "create it with enable_eplb."
            )
        if layer.do_naive_dispatch_combine or layer.moe_config.is_sequence_parallel:
            raise ValueError(
                "eplb_config.mode='pclb' needs every EP rank to route its own "
                f"tokens, but {name} routes gathered or sequence-parallel "
                "tokens; select an all2all backend that the MoE kernel "
                "dispatches itself, without sequence-parallel MoE."
            )
        top_ks.add(layer.moe_config.experts_per_token)
    if len(top_ks) != 1:
        raise ValueError(
            f"PCLB needs one top-k for all MoE layers, got {sorted(top_ks)}."
        )
    return top_ks.pop()


def _check_topology(
    model: "MixtureOfExperts", topology: PclbTopology, top_k: int, tp: bool
) -> None:
    num_experts = topology.num_experts
    if num_experts % 32:
        raise ValueError(
            f"PCLB needs a multiple of 32 routed experts, got {num_experts}; use "
            "eplb_config.mode='periodic'."
        )
    if top_k % 2:
        raise ValueError(
            f"PCLB needs an even top-k, got {top_k}; use eplb_config.mode='periodic'."
        )
    if not ops.pclb_ops_available():
        raise RuntimeError(
            "This build of vLLM has no PCLB kernels; they are built with CUDA "
            "12.9 or newer for SM100-family GPUs. Use a build with them or "
            "eplb_config.mode='periodic'."
        )
    if not ops.pclb_supported(topology.ep_size, num_experts):
        raise ValueError(
            f"The PCLB kernels are not built for {topology.ep_size} EP ranks "
            f"with {num_experts} routed experts; use eplb_config.mode='periodic'."
        )
    if tp and num_experts != 256:
        raise ValueError(
            "The tensor-parallel PCLB router is built for 256 routed experts "
            f"only, got {num_experts}; use data-parallel EP or "
            "eplb_config.mode='periodic'."
        )


def _check_slot_sizes(
    layers: list[Any],
    weights: list[list[torch.Tensor]],
    physical_slots_per_rank: int,
) -> None:
    expected: list[int] | None = None
    for layer, layer_weights in zip(layers, weights):
        sizes = [
            slot_bytes_view(w[:physical_slots_per_rank]).shape[1] for w in layer_weights
        ]
        if expected is None:
            expected = sizes
        elif sizes != expected:
            raise ValueError(
                "PCLB needs the same expert weight layout in every balanced MoE "
                f"layer, but the expert slots of {_layer_name(layer)} take "
                f"{sizes} bytes and those of {_layer_name(layers[0])} "
                f"{expected}; leave MoE layers with other weight formats out of "
                "EPLB."
            )


def logical_decode_blocker(
    prepare_finalize: type["FusedMoEPrepareAndFinalize"],
    experts: type["FusedMoEExperts"],
    parallel_config: "FusedMoEParallelConfig",
) -> str | None:
    """Return why a MoE kernel needs physical expert ids, or None.

    A decode step can hand a layer its logical expert ids, with
    ``logical_expert_map`` as the expert map, only if every EP rank receives
    every token and keeps its own by looking ``expert_map`` up by expert id:
    tensor-parallel EP with ``MoEPrepareAndFinalizeNoDPEPModular``, or
    data-parallel EP with the ``allgather_reducescatter`` backend and
    ``MoEPrepareAndFinalizeNaiveDPEPModular``, and DeepGEMM or Triton experts.
    A dispatching backend sends each token to the rank that owns its physical
    slot, and other experts, such as the FlashInfer and TRT-LLM ones, take a
    contiguous range of physical ids. The classes must match exactly:
    ``PassThroughPrepareAndFinalize`` subclasses
    ``MoEPrepareAndFinalizeNoDPEPModular`` but dispatches, and
    ``TritonWNA16Experts`` subclasses ``TritonExperts``.

    Args:
        prepare_finalize: Class of the kernel's prepare and finalize stage.
        experts: Class of the kernel's fused experts.
        parallel_config: ``FusedMoEParallelConfig`` of the layer.

    Returns:
        A reason that names the class that needs physical ids, or None.

    """
    from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
        DeepGemmExperts,
    )
    from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (
        TritonOrDeepGemmExperts,
    )
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    if prepare_finalize is MoEPrepareAndFinalizeNoDPEPModular:
        broadcast = (
            parallel_config.dp_size == 1
            and not parallel_config.use_all2all_kernels
            and not parallel_config.use_passthrough_all2all
        )
    elif prepare_finalize is MoEPrepareAndFinalizeNaiveDPEPModular:
        broadcast = (
            parallel_config.use_ag_rs_all2all_kernels
            and not parallel_config.is_sequence_parallel
        )
    else:
        broadcast = False
    if not broadcast:
        return (
            f"{prepare_finalize.__name__} with all2all_backend="
            f"{parallel_config.all2all_backend} does not hand every EP rank "
            "every token"
        )
    by_id = (DeepGemmExperts, TritonExperts, TritonOrDeepGemmExperts)
    if not any(experts is cls for cls in by_id) or experts.consumes_expert_mask:
        return f"{experts.__name__} does not look expert_map up by expert id"
    return None


def layer_logical_decode_blocker(layer: Any) -> str | None:
    """Return why a MoE layer needs physical expert ids, or None.

    See ``logical_decode_blocker``. It never raises, so that every EP rank
    reaches the collective that agrees on the layers.

    Args:
        layer: A MoE layer of the model, from ``model.moe_layers``.

    """
    try:
        from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
            DeepGemmMegaMoEExperts,
        )

        if isinstance(layer, DeepGemmMegaMoEExperts):
            return "deep_gemm_mega_moe dispatches by physical id"
        kernel = getattr(layer.routed_experts.quant_method, "moe_kernel", None)
        if kernel is None or kernel.is_monolithic:
            return "no modular MoE kernel"
        return logical_decode_blocker(
            type(kernel.prepare_finalize),
            type(kernel.fused_experts),
            layer.moe_config.moe_parallel_config,
        )
    except Exception as e:
        return f"the MoE kernel could not be inspected ({type(e).__name__}: {e})"


class PclbRuntime:
    """Predict-and-correct expert load balancing of one MoE model.

    ``EplbState.add_model`` builds it before registering the EPLB state,
    because it moves the expert weights into symmetric memory. Afterwards the
    MoE layers call it through their ``EplbLayerState.pclb`` handles, and
    ``EplbState.prepare_forward`` calls ``begin_step`` before every forward
    pass. Nothing on the per-layer path synchronizes with the device or reads
    device memory.
    """

    def __init__(
        self,
        model: "MixtureOfExperts",
        parallel_config: "ParallelConfig",
        device: torch.device,
    ) -> None:
        """Set up PCLB for ``model``; a collective over the EP group.

        Args:
            model: The MoE model, before ``set_eplb_state``.
            parallel_config: Parallel configuration with ``eplb_config``.
            device: This rank's device.

        Raises:
            ValueError: If the model, its layers or the topology are not
                supported.
            RuntimeError: If the PCLB kernels are not built.

        """
        assert isinstance(model, torch.nn.Module)
        start_time = time.perf_counter()
        ep_group = get_ep_group()
        layers = list(model.moe_layers)
        ep_size = ep_group.world_size
        experts_per_rank = model.num_logical_experts // ep_size
        replica_slots_per_rank = model.num_local_physical_experts - experts_per_rank
        if replica_slots_per_rank not in PCLB_SUPPORTED_SLOTS_PER_RANK:
            raise ValueError(
                "PCLB needs 1 or 2 redundant experts per EP rank "
                f"(eplb_config.num_redundant_experts="
                f"{ep_size} or {2 * ep_size}), but the model has "
                f"{model.num_local_physical_experts} expert slots per rank for "
                f"{experts_per_rank} routed experts."
            )
        settings = resolve_pclb_settings(
            parallel_config.eplb_config.pclb,
            ep_size=ep_size,
            ep_rank=ep_group.rank_in_group,
            data_parallel_size=parallel_config.data_parallel_size,
            num_layers=len(layers),
            replica_slots_per_rank=replica_slots_per_rank,
        )
        top_k = _check_layers(layers)
        topology = PclbTopology(
            ep_size=settings.ep_size,
            num_experts=model.num_logical_experts,
            num_layers=len(layers),
            replica_slots_per_rank=replica_slots_per_rank,
        )
        _check_topology(model, topology, top_k, tp=settings.mode == "tp")

        self.settings = settings
        self.topology = topology
        self.board_layout = board_layout(
            topology.num_layers,
            topology.num_experts,
            replica_slots_per_rank=topology.replica_slots_per_rank,
        )
        self.device = device

        weights = [list(layer.get_expert_weights()) for layer in layers]
        _check_slot_sizes(layers, weights, topology.physical_slots_per_rank)
        # Only the layers balanced on prefill or decode steps pull replicas;
        # the others route every token home.
        num_balanced_layers = max(
            settings.active_layers,
            0 if settings.decode is None else settings.decode.active_layers,
        )
        balanced_weights = weights[:num_balanced_layers]
        self.peer_weights = pad_peer_expert_weights(
            migrate_expert_weights(
                balanced_weights,
                collect_storage_aliases(balanced_weights, [model]),
                routed_slots=topology.physical_slots_per_rank,
                experts_per_rank=topology.experts_per_rank,
                group=ep_group,
                device=device,
            ),
            topology.num_layers,
        )
        del weights, balanced_weights
        self.board = SymmetricBoard(self.board_layout.num_words, device, ep_group)
        self._init_state()

        self.copy_stream = torch.cuda.Stream(device=device, priority=0)
        self.main_stream = torch.cuda.current_stream(device)
        self._post_event = torch.cuda.Event()
        self._plan_done = torch.cuda.Event()
        self._plan_done.record(self.copy_stream)

        moe_ops = torch.ops._moe_C
        self._route_home = moe_ops.pclb_route_home.default
        self._route_tp = moe_ops.pclb_route_tp.default
        self._route_tp_decode = moe_ops.pclb_route_tp_decode.default
        self._route_dp = moe_ops.pclb_route_dp.default
        self._plan_and_pull = moe_ops.pclb_plan_and_pull.default
        self._plan_and_pull_decode = moe_ops.pclb_plan_and_pull_decode.default

        num_layers = topology.num_layers
        self._tp = settings.mode == "tp"
        self._rank = settings.ep_rank
        self._num_layers = num_layers
        self._last_layer = num_layers - 1
        self._active_layers = settings.active_layers
        self._prefill_min_tokens = settings.prefill_min_tokens
        self._router_block_m = settings.router_block_m
        self._router_mtile = settings.router_mtile
        self._min_move_tokens = settings.min_move_tokens
        self._dp_timeout_us = settings.dp_timeout_us
        self._board_ptrs = self.board.ptrs_tensor
        self._decode = settings.decode
        self._decode_layers = 0 if self._decode is None else self._decode.active_layers
        self._decode_active_tokens = (
            0 if self._decode is None else round(self._decode.active_weight)
        )
        self.logical_decode_layers = self._agree_on_logical_decode(layers, ep_group)

        self.board_epoch = 0
        self.dir_epoch = 0
        self.n_prefill = 0
        self.n_decode = 0
        self.n_decode_replans = 0
        self._decode_steps = 0
        self._step_active = False
        self._piecewise_warned = False
        self._prev_was_prefill = False
        self._plan_pending = False
        # The first prefill step checks that the layers run in the order of
        # ``model.moe_layers``; afterwards only the last layer's
        # ``after_experts`` does any work.
        self._check_order = True
        self._next_layer = 0
        self._after_experts_from = 0

        self._nvtx = envs.VLLM_NVTX_SCOPES_FOR_PROFILING
        self._nvtx_route_names: list[str] = []
        if self._nvtx:
            self._nvtx_route_names = [f"pclb.route[{i}]" for i in range(num_layers)]

        eplb_config = parallel_config.eplb_config
        self._log_interval = eplb_config.log_balancedness_interval
        self._log_calls = 0
        self._stats_host: torch.Tensor | None = None
        self._stats_event: torch.cuda.Event | None = None
        self._stats_pending = False
        self._stats_steps = (0, 0, 0)
        self._stats_gate = (0, 0)
        if eplb_config.log_balancedness and self._rank == 0:
            self._stats_host = torch.zeros(8, dtype=_INT32, pin_memory=True)
            self._stats_event = torch.cuda.Event()

        torch.accelerator.synchronize(device)
        ep_group.barrier()
        if self._rank == 0:
            logger.info(
                "PCLB enabled: mode=%s R=%d E=%d LP=%d NL=%d active=%d top_k=%d "
                "logical_decode=%d, set up in %.2f s.",
                settings.mode,
                topology.ep_size,
                topology.num_experts,
                topology.physical_slots_per_rank,
                num_layers,
                settings.active_layers,
                top_k,
                sum(self.logical_decode_layers),
                time.perf_counter() - start_time,
            )

    def _init_state(self) -> None:
        """Allocate the device state and the per-layer row views."""
        topology = self.topology
        device = self.device
        num_layers = topology.num_layers
        num_experts = topology.num_experts
        num_physical = topology.num_physical
        rank = self.settings.ep_rank
        k_slots = topology.replica_slots_per_rank
        residents = topology.initial_replica_residents()
        first = k_slots * rank
        own_residents = residents[first : first + k_slots]
        self.cnt = torch.zeros((num_layers, num_physical), dtype=_INT32, device=device)
        self.ema = torch.zeros(
            (num_layers, num_experts), dtype=torch.float32, device=device
        )
        self.cur_all = torch.tensor(
            [residents] * num_layers, dtype=_INT32, device=device
        )
        self.own_cur = torch.tensor(
            [own_residents] * num_layers, dtype=_INT32, device=device
        )
        self.plan = torch.zeros((num_layers, 8), dtype=_INT32, device=device)
        self.stats = torch.zeros(8, dtype=_INT32, device=device)
        self.scratch = torch.zeros(num_layers, dtype=_INT32, device=device)
        self.workspace = torch.zeros(
            router_workspace_numel(num_experts, topology.ep_size),
            dtype=_INT32,
            device=device,
        )
        self.home_map = torch.tensor(
            topology.home_slot_map(), dtype=_INT32, device=device
        )
        # The expert map of the layers that take logical ids on decode steps.
        # Nothing writes it after this, so CUDA graphs may hold its address.
        self.logical_expert_map = torch.tensor(
            topology.logical_expert_map(rank), dtype=_INT32, device=device
        )
        self.cnt_rows = list(self.cnt.unbind(0))
        self.cur_all_rows = list(self.cur_all.unbind(0))

        # pclb_route_dp writes each balanced layer's split row; nothing reads it.
        self.split: torch.Tensor | None = None
        self.split_rows: list[torch.Tensor] = []
        if self.settings.mode == "dp":
            self.split = torch.zeros(
                (num_layers, num_physical), dtype=_INT32, device=device
            )
            self.split_rows = list(self.split.unbind(0))

        if self.settings.decode is not None:
            self.decode_ema = torch.zeros_like(self.ema)
            # The decode planner's split table; the routers never read it.
            self.decode_split = torch.zeros_like(self.cnt)

        dir_offset = self.board_layout.dir_offset
        dir_words = 2 * num_layers * k_slots * 2
        self._dir = (
            self.board.local[dir_offset : dir_offset + dir_words]
            .view(_INT64)
            .view(2, num_layers, k_slots)
        )
        self._dir.copy_(self.own_cur.to(_INT64).expand(2, -1, -1))

    def _expert_map_blocker(self, layer: Any) -> str | None:
        """Return why the experts of ``layer`` cannot use the logical map, or None.

        The routed experts must read their EP expert map, laid out so that
        ``logical_expert_map`` names the same local slot for every expert by
        its logical id as their map does by its home slot. The map must be a
        non-persistent buffer: a weight reload copies into persistent buffers
        in place, which would overwrite the logical map that the layers share.
        It never raises, so that every EP rank reaches the collective that
        agrees on the layers.
        """
        try:
            topology = self.topology
            logical = self.logical_expert_map
            routed = layer.routed_experts
            physical = routed._buffers.get("_expert_map")
            if physical is None or physical is not routed.expert_map:
                return "the routed experts do not read the EP expert map"
            if "_expert_map" not in routed._non_persistent_buffers_set:
                return "the expert map is not a non-persistent buffer"
            if routed.expert_map_manager.num_fused_shared_experts:
                return "fused shared experts"
            if (
                routed.global_num_experts != topology.num_physical
                or physical.shape != logical.shape
                or physical.dtype != _INT32
                or physical.device != logical.device
                or not physical.is_contiguous()
            ):
                return "the expert map does not cover the PCLB expert slots"
            homes = physical[self.home_map.long()]
            if not torch.equal(homes, logical[: topology.num_experts]):
                return "the expert map does not follow the PCLB layout"
            return None
        except Exception as e:
            return f"the expert map could not be inspected ({type(e).__name__}: {e})"

    def _agree_on_logical_decode(
        self, layers: list[Any], ep_group: GroupCoordinator
    ) -> list[bool]:
        """Decide which MoE layers take logical ids on decode steps.

        With data-parallel EP, the experts of every rank read the ids of all
        ranks through their own expert map, so all ranks must decide alike:
        they take the minimum of their decisions over the EP group. Decode
        re-placement layers keep physical ids.

        Args:
            layers: The MoE layers of the model.
            ep_group: The EP group.

        Returns:
            Whether each layer takes logical ids on decode steps.

        """
        blockers = [
            layer_logical_decode_blocker(layer) or self._expert_map_blocker(layer)
            for layer in layers
        ]
        local = [blocker is None for blocker in blockers]
        agreed = torch.tensor(local, dtype=_INT32)
        torch.distributed.all_reduce(
            agreed, op=torch.distributed.ReduceOp.MIN, group=ep_group.cpu_group
        )
        eligible = [bool(ok) for ok in agreed.tolist()]
        if eligible != local:
            logger.warning(
                "PCLB EP rank %d could hand logical expert ids to MoE layers in "
                "which another EP rank needs physical ids; every rank keeps "
                "physical ids there.",
                self._rank,
            )
        logical = [
            ok and index >= self._decode_layers for index, ok in enumerate(eligible)
        ]
        if self._rank == 0:
            reasons: set[str] = set()
            for index, (blocker, ok) in enumerate(zip(blockers, eligible)):
                if blocker is not None:
                    reasons.add(blocker)
                elif not ok:
                    reasons.add("another EP rank needs physical ids")
                elif index < self._decode_layers:
                    reasons.add("decode re-placement")
            logger.info(
                "PCLB: decode steps that are not rebalanced hand logical expert "
                "ids to %d of %d MoE layers, which launch no PCLB kernel on "
                "these steps%s.",
                sum(logical),
                len(layers),
                "; the others keep physical ids: " + "; ".join(sorted(reasons))
                if reasons
                else "",
            )
        return logical

    def attach(self, model: "MixtureOfExperts") -> None:
        """Hand every MoE layer its PCLB handle in ``EplbLayerState.pclb``."""
        layers = model.moe_layers
        if len(layers) != self.topology.num_layers:
            raise ValueError(
                f"PCLB was set up for {self.topology.num_layers} MoE layers, "
                f"got {len(layers)}."
            )
        for index, layer in enumerate(layers):
            eplb_state = layer.eplb_state
            if eplb_state is None:
                raise ValueError(
                    f"The MoE layer {_layer_name(layer)} is not set up for EPLB."
                )
            experts_buffers = (
                layer.routed_experts._buffers
                if self.logical_decode_layers[index]
                else None
            )
            eplb_state.pclb = PclbLayer(self, index, experts_buffers)

    def begin_step(
        self,
        num_tokens: int,
        *,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_mode: CUDAGraphMode,
    ) -> None:
        """Classify the coming forward pass and set up its PCLB state.

        The pass is balanced as a prefill step unless the stream is being
        captured, it replays a CUDA graph, or its largest per-rank token
        count is below ``settings.prefill_min_tokens``. Only host state changes,
        except at transitions between decode and prefill steps and at decode
        re-placements.

        Args:
            num_tokens: Tokens of this rank in the pass.
            num_tokens_across_dp: CPU tensor of the token counts of all
                data-parallel ranks, or None without data parallelism.
            cudagraph_mode: CUDA graph mode the pass runs in: ``NONE`` if it
                runs eagerly, ``FULL`` or ``PIECEWISE`` if it replays a graph.

        Raises:
            RuntimeError: If ``num_tokens_across_dp`` is None with
                data-parallel EP.

        """
        if not self._nvtx:
            self._begin_step(num_tokens, num_tokens_across_dp, cudagraph_mode)
            return
        nvtx.range_push("pclb.begin_step")
        try:
            self._begin_step(num_tokens, num_tokens_across_dp, cudagraph_mode)
        finally:
            nvtx.range_pop()

    def _begin_step(
        self,
        num_tokens: int,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_mode: CUDAGraphMode,
    ) -> None:
        if torch.cuda.is_current_stream_capturing():
            self._step_active = False
            return
        if num_tokens_across_dp is None and not self._tp:
            # Ranks that classified a step differently would mix logical and
            # physical ids in the experts of layers that take logical ids.
            raise RuntimeError(
                "PCLB with data-parallel EP needs the DP-synchronized token "
                "counts of every step"
            )
        if cudagraph_mode != CUDAGraphMode.NONE:
            # A replay, full or piecewise, runs the path the graph was captured
            # with, which is the decode path: capture runs without begin_step
            # and with no prefill step active.
            if cudagraph_mode == CUDAGraphMode.PIECEWISE:
                self._warn_piecewise_replay()
            self._begin_decode()
            return
        max_tokens = (
            num_tokens
            if num_tokens_across_dp is None
            else int(num_tokens_across_dp.max())
        )
        if max_tokens < self._prefill_min_tokens:
            self._begin_decode()
            return

        self.main_stream = torch.cuda.current_stream(self.device)
        was_prefill = self._prev_was_prefill
        self._prev_was_prefill = True
        self._step_active = True
        self.n_prefill += 1
        self.board_epoch = self.board_epoch % EPOCH_MASK + 1
        self.dir_epoch = self.dir_epoch % EPOCH_MASK + 1
        if not was_prefill:
            self.cnt.zero_()
            self._plan_pending = False
            self._dir[self.dir_epoch & 1].copy_(
                self.own_cur.to(_INT64) | (self.dir_epoch << 32)
            )

    def _warn_piecewise_replay(self) -> None:
        if self._piecewise_warned:
            return
        self._piecewise_warned = True
        if self._rank == 0:
            logger.warning(
                "PCLB balances no step that replays a piecewise CUDA graph. "
                "Serve PCLB with cudagraph_mode FULL_DECODE_ONLY, which needs "
                "an attention backend with full CUDA graph support, or NONE."
            )

    def _begin_decode(self) -> None:
        self._step_active = False
        self.n_decode += 1
        decode = self._decode
        if self._prev_was_prefill:
            self._prev_was_prefill = False
            main = torch.cuda.current_stream(self.device)
            self.main_stream = main
            main.wait_stream(self.copy_stream)
            self._plan_pending = False
            if decode is not None:
                self.cnt.zero_()
                self.decode_ema.zero_()
                self._decode_steps = 0
        if decode is None:
            return
        if self._decode_steps >= decode.interval:
            self._launch_decode_plan_and_pull()
            self._decode_steps = 0
        self._decode_steps += 1

    def _launch_decode_plan_and_pull(self) -> None:
        """Re-place the decode replicas between two decode steps.

        Runs on the main stream, so the next step sees the pulled weights.
        """
        decode = self._decode
        assert decode is not None
        self.dir_epoch = self.dir_epoch % EPOCH_MASK + 1
        self.main_stream = torch.cuda.current_stream(self.device)
        peer_weights = self.peer_weights
        self._plan_and_pull_decode(
            self.cnt,
            self.decode_ema,
            self.own_cur,
            self.cur_all,
            self.decode_split,
            self.plan,
            self.stats,
            self.scratch,
            self._dir,
            peer_weights.mirror_ptrs,
            peer_weights.dst_ptrs,
            peer_weights.slot_nbytes,
            self._rank,
            decode.active_layers,
            self.dir_epoch,
            decode.min_move_tokens,
            decode.swap_cost,
            decode.swap_cost_floor,
            decode.forecast_decay,
            decode.active_weight,
            decode.interval,
        )
        self.n_decode_replans += 1

    def route(self, layer: int, topk_ids: torch.Tensor) -> torch.Tensor:
        """Map one MoE layer's logical expert ids to physical expert slots.

        ``PclbLayer.map_ids`` calls it on prefill steps, and on decode steps of
        decode re-placement layers and of layers that cannot take logical ids.

        Args:
            layer: Index of the layer in ``model.moe_layers``.
            topk_ids: ``[num_tokens, top_k]`` logical expert ids.

        Returns:
            The physical expert ids: ``topk_ids`` rewritten in place if it is a
            contiguous int32 or int64 tensor, otherwise a new tensor of its
            dtype.

        """
        dtype = topk_ids.dtype
        if not (dtype is _INT32 or dtype is _INT64) or not topk_ids.is_contiguous():
            ids = topk_ids.to(_INT32).contiguous()
            return self.route(layer, ids).to(dtype)
        if not self._step_active:
            if layer < self._decode_layers:
                self._route_tp_decode(
                    topk_ids,
                    self.cur_all_rows[layer],
                    self.cnt_rows[layer],
                    self._decode_active_tokens,
                )
            else:
                self._route_home(topk_ids, self.home_map)
            return topk_ids
        if layer >= self._active_layers:
            self._route_home(topk_ids, self.home_map)
            return topk_ids
        if self._plan_pending:
            self._plan_pending = False
            self.main_stream.wait_event(self._plan_done)
        if not self._tp:
            self._route_dp(
                topk_ids,
                self._board_ptrs,
                self.split_rows[layer],
                self.cnt_rows[layer],
                self.workspace,
                self._rank,
                layer,
                self._num_layers,
                self.board_epoch,
                self.dir_epoch,
                self._router_block_m,
                self._min_move_tokens,
                self._dp_timeout_us,
            )
        else:
            self._route_tp(
                topk_ids,
                self.cur_all_rows[layer],
                self.cnt_rows[layer],
                self.workspace,
                self._router_block_m,
                self._router_mtile,
            )
        return topk_ids

    def _route_with_nvtx(self, layer: int, topk_ids: torch.Tensor) -> torch.Tensor:
        nvtx.range_push(self._nvtx_route_names[layer])
        try:
            return self.route(layer, topk_ids)
        finally:
            nvtx.range_pop()

    def after_experts(self, layer: int) -> None:
        """Hook run after a MoE layer's routed experts are enqueued.

        After the last MoE layer of a prefill step, it launches the
        end-of-step planner and pull on the copy stream.

        Args:
            layer: Index of the layer in ``model.moe_layers``.

        """
        if layer < self._after_experts_from or not self._step_active:
            return
        if self._check_order:
            self._check_layer_order(layer)
        if layer != self._last_layer:
            return
        if not self._nvtx:
            self._launch_plan_and_pull()
            return
        nvtx.range_push("pclb.plan_and_pull")
        try:
            self._launch_plan_and_pull()
        finally:
            nvtx.range_pop()

    def _check_layer_order(self, layer: int) -> None:
        if layer != self._next_layer:
            raise RuntimeError(
                "PCLB needs the MoE layers to run once per step in the order of "
                f"model.moe_layers, but MoE layer {layer} ran when layer "
                f"{self._next_layer} was expected."
            )
        self._next_layer = layer + 1
        if layer == self._last_layer:
            self._check_order = False
            self._after_experts_from = self._last_layer

    def _launch_plan_and_pull(self) -> None:
        copy = self.copy_stream
        self._post_event.record(self.main_stream)
        copy.wait_event(self._post_event)
        settings = self.settings
        peer_weights = self.peer_weights
        with torch.cuda.stream(copy):
            self._plan_and_pull(
                self.cnt,
                self.ema,
                self.own_cur,
                self.cur_all,
                self.plan,
                self.stats,
                self.scratch,
                self._dir,
                peer_weights.mirror_ptrs,
                peer_weights.dst_ptrs,
                peer_weights.slot_nbytes,
                self._rank,
                self._active_layers,
                self.dir_epoch % EPOCH_MASK + 1,
                settings.planner_block_m,
                settings.planner_mtile,
                settings.planner_whole_expert,
                settings.min_move_tokens,
                settings.swap_cost,
                settings.swap_cost_floor,
                settings.forecast_decay,
            )
        self._plan_done.record(copy)
        self._plan_pending = True
        self._step_active = False

    def quiesce(self) -> None:
        """Order the current stream after all in-flight PCLB work.

        Call before synchronizing the device or freeing cached memory outside
        a forward pass.
        """
        torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
        self._plan_pending = False

    def log_stats(self) -> None:
        """Log the planner counters every ``log_balancedness_interval`` calls.

        Only EP rank 0 logs, and only with ``eplb_config.log_balancedness``,
        and only once a prefill step or a decode re-placement has run since the
        last snapshot. The counters are copied to pinned memory without a host
        sync and logged by a later call, once the copy is complete.
        """
        host = self._stats_host
        event = self._stats_event
        if host is None or event is None:
            return
        if self._stats_pending and event.query():
            self._stats_pending = False
            counters = host.tolist()
            n_prefill, n_decode, n_replans = self._stats_steps
            logger.info(
                "PCLB counters after %d prefill and %d decode steps (%d decode "
                "re-placements): plans=%d kept=%d copies=%d stamps=%d skipped=%d",
                n_prefill,
                n_decode,
                n_replans,
                *counters[:5],
            )
        self._log_calls += 1
        gate = (self.n_prefill, self.n_decode_replans)
        if (
            self._stats_pending
            or self._log_calls % self._log_interval
            or gate == self._stats_gate
        ):
            return
        # The decode planner updates the counters on the current stream.
        copy = self.copy_stream
        copy.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(copy):
            host.copy_(self.stats, non_blocking=True)
        event.record(copy)
        self._stats_pending = True
        self._stats_gate = gate
        self._stats_steps = (self.n_prefill, self.n_decode, self.n_decode_replans)


class PclbLayer:
    """PCLB handle of one MoE layer, stored in ``EplbLayerState.pclb``."""

    __slots__ = (
        "_runtime",
        "_layer",
        "_experts_buffers",
        "_physical_map",
        "_logical_map",
        "_logical",
    )

    def __init__(
        self,
        runtime: PclbRuntime,
        layer: int,
        experts_buffers: dict[str, torch.Tensor | None] | None = None,
    ) -> None:
        """Create the PCLB handle of one MoE layer.

        Args:
            runtime: The model's PCLB runtime.
            layer: Index of the layer in ``model.moe_layers``.
            experts_buffers: The buffers of the layer's routed experts if it
                takes logical ids on decode steps, else None.

        """
        self._runtime = runtime
        self._layer = layer
        self._experts_buffers = experts_buffers
        self._physical_map: torch.Tensor | None = None
        self._logical_map: torch.Tensor | None = None
        if experts_buffers is not None:
            self._physical_map = experts_buffers["_expert_map"]
            self._logical_map = runtime.logical_expert_map
        self._logical = False

    def map_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """Map the layer's logical expert ids for its routed experts.

        On a decode step of a layer that takes logical ids, return
        ``topk_ids`` unchanged and point the experts' ``expert_map`` at the
        runtime's ``logical_expert_map``; otherwise restore the experts' own
        map and route. Choosing both here, from one flag, keeps them together
        in eager steps, in CUDA graph capture (which runs without
        ``begin_step``) and in replays.

        Args:
            topk_ids: ``[num_tokens, top_k]`` logical expert ids.

        Returns:
            ``topk_ids``, or the physical ids; see ``PclbRuntime.route``.

        """
        runtime = self._runtime
        buffers = self._experts_buffers
        if buffers is not None:
            logical = not runtime._step_active
            if logical != self._logical:
                buffers["_expert_map"] = (
                    self._logical_map if logical else self._physical_map
                )
                self._logical = logical
            if logical:
                return topk_ids
        if runtime._nvtx:
            return runtime._route_with_nvtx(self._layer, topk_ids)
        return runtime.route(self._layer, topk_ids)

    def after_experts(self) -> None:
        """Hook run after the layer's routed experts are enqueued."""
        runtime = self._runtime
        layer = self._layer
        if layer >= runtime._after_experts_from:
            runtime.after_experts(layer)
