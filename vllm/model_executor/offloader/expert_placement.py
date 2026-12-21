# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Placement of routed MoE experts selected by routing counts.

Per GPU, the most-routed experts within the budget are served from GPU memory
and the rest from CPU memory in place, inside each expert tensor
(`numa_memory`), so MoE kernels run unchanged. Every expert-major tensor a MoE
layer's kernels read, including those its quantization method creates when
processing weights, is placed with the layer's expert mask.
"""

import weakref
from collections.abc import Generator
from dataclasses import dataclass, field
from functools import partial

import torch
import torch.nn as nn
from torch.multiprocessing.reductions import StorageWeakRef

from vllm.config import get_current_vllm_config
from vllm.config.offload import MoEPlacementOffloadConfig
from vllm.logger import init_logger
from vllm.model_executor.offloader import moe_placement, numa_memory
from vllm.model_executor.offloader.base import BaseOffloader
from vllm.model_executor.utils import kernel_parameters
from vllm.utils.mem_utils import format_gib

logger = init_logger(__name__)


@dataclass(frozen=True)
class _Plan:
    """Placement for the MoE layers of this rank, fixed at the first one."""

    gpu_experts: dict[int, frozenset[int]]
    experts: tuple[int, ...]  # global ids of the routed experts on this rank
    expert_bytes: int


@dataclass
class _PlacedLayer:
    layer: int
    module: weakref.ref
    on_gpu: tuple[bool, ...]
    nodes: numa_memory.NumaNodes
    # storages that placed copies replaced; kernels must not keep them alive
    replaced: list[tuple[str, StorageWeakRef]] = field(default_factory=list)
    gpu_bytes: int = 0  # requested
    cpu_bytes: int = 0
    effective_gpu_bytes: int = 0  # after page rounding
    boundaries: int = 0  # GPU/CPU boundaries not on a page boundary

    def __str__(self) -> str:
        quant_method = getattr(self.module(), "quant_method", None)
        return f"MoE layer {self.layer} ({type(quant_method).__name__})"


def _describe(t: torch.Tensor) -> str:
    return f"{t.dtype} {tuple(t.shape)} strides {t.stride()}"


class ExpertPlacementOffloader(BaseOffloader):
    """Places routed expert weights per expert, from routing counts."""

    def __init__(self, config: MoEPlacementOffloadConfig):
        assert config.counts is not None
        self.counts_path = config.counts
        self.counts = moe_placement.load_expert_counts(self.counts_path)
        self.policy = config.policy
        self.cpu_bytes = int(config.cpu_offload_gb * 1024**3)
        self.gpu_experts = config.gpu_experts
        self.plan: _Plan | None = None
        self.layers: dict[int, _PlacedLayer] = {}
        self._by_module: weakref.WeakKeyDictionary[nn.Module, _PlacedLayer] = (
            weakref.WeakKeyDictionary()
        )

    def wrap_modules(
        self,
        modules_generator: Generator[nn.Module, None, None],
        prefix: str = "",
    ) -> list[nn.Module]:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

        modules = []
        for module in modules_generator:
            for sub in module.modules():
                if isinstance(sub, RoutedExperts):
                    self._place_layer(sub)
            modules.append(module)
        torch.accelerator.empty_cache()  # return the pre-placement blocks
        return modules

    def _make_plan(self, local_experts: list[int], expert_bytes: int) -> _Plan:
        vllm_config = get_current_vllm_config()
        start, end = vllm_config.model_config.get_layers_start_end_indices(
            vllm_config.parallel_config
        )
        layers = sorted(layer for layer in self.counts if start <= layer < end)
        pairs = len(layers) * len(local_experts)
        num_gpu = (
            moe_placement.num_gpu_experts(pairs, expert_bytes, self.cpu_bytes)
            if self.gpu_experts is None
            else min(self.gpu_experts, pairs)
        )
        gpu_experts = moe_placement.select_gpu_experts(
            self.counts, layers, local_experts, num_gpu, self.policy
        )
        return _Plan(gpu_experts, tuple(local_experts), expert_bytes)

    def _place_layer(self, routed) -> None:
        from vllm.model_executor.layers.fused_moe.expert_substitution import (
            SubstitutedRoutedExperts,
        )
        from vllm.model_executor.models.utils import extract_layer_index

        name = routed.layer_name
        if isinstance(routed, SubstitutedRoutedExperts):
            raise NotImplementedError(
                f"{name}: --cpu-offload-moe-counts does not support models with "
                "substituted experts"
            )
        if routed.moe_config.moe_parallel_config.enable_eplb:
            raise NotImplementedError(
                "--cpu-offload-moe-counts cannot be combined with --enable-eplb: "
                "EPLB moves expert weights between slots at runtime"
            )
        layer = extract_layer_index(name)
        num_layers = (
            get_current_vllm_config().model_config.get_total_num_hidden_layers()
        )
        if layer in self.layers or layer >= num_layers:
            logger.warning(
                "%s is not a decoder layer of the target model (e.g. a draft or MTP "
                "layer): its experts stay in GPU memory",
                name,
            )
            return
        num_logical = routed.moe_config.num_logical_experts
        local_to_global = list(range(routed.local_num_experts))
        if routed.expert_map is not None:
            for g, local in enumerate(routed.expert_map.tolist()):
                if local >= 0:
                    local_to_global[local] = g
        params = {
            n: p
            for n, p in routed.named_parameters(recurse=False)
            if p.dim() >= 2
            and p.shape[0] == routed.local_num_experts
            and p[0].numel() * p.element_size() >= numa_memory.PAGE_SIZE
        }
        if not params:
            raise NotImplementedError(f"{name}: no expert tensor of at least a page")
        meta = [n for n, p in params.items() if p.is_meta]
        if meta:
            raise NotImplementedError(
                f"{name}: --cpu-offload-moe-counts does not support online "
                f"quantization (meta weights {meta})"
            )
        expert_bytes = sum(p[0].numel() * p.element_size() for p in params.values())
        routed_ids = [g for g in local_to_global if g < num_logical]
        if self.plan is None:
            moe_placement.check_expert_ids(self.counts, num_logical, self.counts_path)
            self.plan = self._make_plan(routed_ids, expert_bytes)
        if layer not in self.plan.gpu_experts:
            raise ValueError(
                f"{self.counts_path}: MoE layer {layer} ({name}) has no counts; "
                "layer ids must be absolute decoder block indices"
            )
        if (tuple(routed_ids), expert_bytes) != (
            self.plan.experts,
            self.plan.expert_bytes,
        ):
            raise NotImplementedError(
                f"{name}: --cpu-offload-moe-counts needs the same experts and expert "
                "size in every MoE layer"
            )
        gpu = self.plan.gpu_experts[layer]
        # Fused shared experts (ids >= num_logical) serve every token.
        on_gpu = tuple(g >= num_logical or g in gpu for g in local_to_global)
        device = next(iter(params.values())).device.index
        placed = _PlacedLayer(
            layer, weakref.ref(routed), on_gpu, numa_memory.device_numa_nodes(device)
        )
        self.layers[layer] = placed
        self._by_module[routed] = placed
        self._sweep(placed, routed)

    def process_weights_done(self, module: nn.Module) -> None:
        if (placed := self._by_module.get(module)) is not None:
            self._sweep(placed, module)

    def _is_expert_tensor(self, placed: _PlacedLayer, name: str, t) -> bool:
        """Whether `t` must be placed: it holds a page or more per expert, which
        it must store as dense expert slabs along dim 0."""
        num = len(placed.on_gpu)
        if t.numel() * t.element_size() < num * numa_memory.PAGE_SIZE:
            return False  # e.g. scales and biases: kept in GPU memory
        if t.shape[0] == num and numa_memory.expert_slab(t) is not None:
            return True
        raise RuntimeError(
            f"{placed}: {name!r} ({_describe(t)}) holds a page or more per expert "
            f"but not as {num} dense expert slabs along dim 0, so "
            "--cpu-offload-moe-counts cannot place it"
        )

    def _place(self, placed: _PlacedLayer, name: str, t: torch.Tensor):
        if not self._is_expert_tensor(placed, name, t):
            return t
        new = numa_memory.place_experts(t, placed.on_gpu, placed.nodes)
        if new is not t:
            placed.replaced.append((name, StorageWeakRef(t.untyped_storage())))
        return new

    def _sweep(self, placed: _PlacedLayer, module: nn.Module) -> None:
        """Place the expert tensors of the layer's parameters, and fail on any
        other expert tensor its kernels read that is not placed."""
        for name, p in kernel_parameters(module).items():
            if self._is_expert_tensor(placed, name, p):
                if not numa_memory.is_placed(p.data, placed.on_gpu, placed.nodes):
                    # Staged in CPU memory, as UVA offloading does: the GPU copy
                    # is freed before the placed one is filled.
                    src = torch.empty_strided(p.shape, p.stride(), dtype=p.dtype)
                    src.copy_(p.data)
                    stale = StorageWeakRef(p.untyped_storage())
                    placed.replaced.append((name, stale))
                    p.data = src
                    if stale.expired():
                        torch.accelerator.empty_cache()
                    p.data = numa_memory.place_experts(src, placed.on_gpu, placed.nodes)
                # Read by `replace_parameter` and `device_loading_context` (a
                # result in new storage is placed too) and by the Triton MoE
                # kernels (group tokens per expert).
                p._vllm_reoffload = partial(self._place, placed, name)
                p._vllm_is_uva_offloaded = True
        others = dict(module.named_buffers(recurse=False))
        for owner in (module, module.quant_method):
            for name, v in vars(owner).items():
                data = getattr(getattr(v, "storage", None), "data", v)
                if isinstance(data, torch.Tensor) and not isinstance(v, nn.Parameter):
                    others[name] = data
        large = len(placed.on_gpu) * numa_memory.PAGE_SIZE
        for name, t in others.items():
            if t.numel() * t.element_size() >= large and not numa_memory.is_mapped(t):
                raise RuntimeError(
                    f"{placed}: kernels read {name!r} ({_describe(t)}), a page or "
                    "more per expert outside placed memory and not a parameter, "
                    "which --cpu-offload-moe-counts cannot place"
                )
        kept = [name for name, ref in placed.replaced if not ref.expired()]
        placed.replaced.clear()
        if kept:
            raise RuntimeError(
                f"{placed}: the memory of expert tensors {kept} is still referenced "
                "after they were placed (e.g. by kernel tensors built from them), "
                "so kernels may read a GPU copy; --cpu-offload-moe-counts does not "
                "support this quantization method or MoE backend"
            )

    def post_init(self):
        numa_memory.flush_deferred_releases()
        if self.plan is None:
            raise ValueError(
                "--cpu-offload-moe-counts is set but the model has no routed MoE "
                "layers built through the offloader"
            )
        missing = sorted(set(self.plan.gpu_experts) - set(self.layers))
        if missing:
            raise ValueError(
                f"{self.counts_path}: layers {missing} are not MoE layers of this "
                f"model (MoE layers: {sorted(self.layers)})"
            )
        formats: dict[str, str] = {}
        for placed in self.layers.values():
            module = placed.module()
            assert module is not None
            self._sweep(placed, module)  # weights changed by later hooks
            gpu = sum(placed.on_gpu)
            for name, p in kernel_parameters(module).items():
                slab = numa_memory.expert_slab(p.data)
                kept = not numa_memory.is_placed(p.data, placed.on_gpu, placed.nodes)
                formats.setdefault(
                    name, f"{name} {_describe(p.data)}" + (" GPU" if kept else "")
                )
                if kept or slab is None:
                    continue
                placed.gpu_bytes += gpu * slab
                placed.cpu_bytes += (len(placed.on_gpu) - gpu) * slab
                placed.effective_gpu_bytes += numa_memory.effective_gpu_bytes(p.data)
                if slab % numa_memory.PAGE_SIZE:
                    placed.boundaries += sum(
                        a != b for a, b in zip(placed.on_gpu, placed.on_gpu[1:])
                    )
        logger.info(
            "MoE expert placement kernel weights (GPU: kept in GPU memory): %s",
            "; ".join(formats.values()),
        )
        report = numa_memory.residency()
        self._log_placement(report)
        if not report.ok:
            raise RuntimeError(
                f"placed expert memory is not where it was bound: {report}"
            )

    def _log_placement(self, report: numa_memory.ResidencyReport) -> None:
        assert self.plan is not None
        layers = sorted(self.layers.items())
        hits = total = 0.0
        per_layer = []
        for layer, placed in layers:
            counts = self.counts.get(layer, {})
            gpu = self.plan.gpu_experts[layer]
            hits += sum(counts.get(e, 0.0) for e in gpu)
            total += sum(counts.values())
            rate = moe_placement.gpu_hit_rate(counts, gpu)
            per_layer.append(
                f"{layer}:{len(gpu)}/{len(placed.on_gpu)}"
                + ("" if rate is None else f"@{rate:.3f}")
            )
            logger.debug("MoE placement layer %d GPU experts: %s", layer, sorted(gpu))
        requested = sum(p.gpu_bytes for _, p in layers)
        effective = sum(p.effective_gpu_bytes for _, p in layers)
        budget = (
            f"cpu_offload_gb={format_gib(self.cpu_bytes)} GiB"
            if self.gpu_experts is None
            else f"gpu_experts={self.gpu_experts}"
        )
        logger.info(
            "MoE expert placement from %s (%s policy, %s): "
            "%s GiB of experts on GPU, %s GiB on CPU, weighted GPU hit rate %s. "
            "Backend numa (driver NUMA mode, ATS): page %d KiB, boundary pages to "
            "GPU, %d unaligned boundaries, effective GPU bytes %+d vs requested, "
            "%s GiB resident on the GPU node. Per layer GPU/all@hit rate: %s",
            self.counts_path,
            self.policy,
            budget,
            format_gib(requested),
            format_gib(sum(p.cpu_bytes for _, p in layers)),
            "n/a" if not total else f"{hits / total:.4f}",
            numa_memory.PAGE_SIZE // 1024,
            sum(p.boundaries for _, p in layers),
            effective - requested,
            format_gib(report.gpu_bytes),
            " ".join(per_layer),
        )

    def placement(self) -> dict[int, list[int]]:
        """GPU-resident global expert ids per layer."""
        assert self.plan is not None
        return {layer: sorted(e) for layer, e in self.plan.gpu_experts.items()}
