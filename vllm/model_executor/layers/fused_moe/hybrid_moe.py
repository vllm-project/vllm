# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import contextlib
import inspect
import os
import shutil
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.cpu_moe_worker import (
    CpuMoEBackend,
    auto_configure_worker,
    ensure_cpu_moe_loaded,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
)

if TYPE_CHECKING:
    from vllm.config.offload import HybridMoEOffloadConfig

logger = init_logger(__name__)


def _read_cgroup_usable_ram_bytes() -> int | None:
    """Return remaining cgroup memory headroom in bytes, if constrained."""
    candidates = [
        (
            Path("/sys/fs/cgroup/memory.max"),
            Path("/sys/fs/cgroup/memory.current"),
        ),
        (
            Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
            Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
        ),
    ]
    for max_p, cur_p in candidates:
        try:
            raw_max = max_p.read_text().strip()
            if raw_max == "max":
                continue
            limit = int(raw_max)
            if limit <= 0 or limit > (1 << 50):
                continue
            cur = int(cur_p.read_text().strip())
            return max(0, limit - cur)
        except (OSError, ValueError):
            continue
    return None


def _read_host_usable_ram_bytes(mem_utilization: float) -> int:
    mem_avail = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                mem_avail = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError):
        mem_avail = 8 * (1024**3)

    cg_avail = _read_cgroup_usable_ram_bytes()
    avail = min(mem_avail, cg_avail) if cg_avail is not None else mem_avail
    workspace_reserve = 512 * 1024 * 1024
    return max(0, int(avail * mem_utilization) - workspace_reserve)


def _is_tmpfs(path: Path) -> bool:
    """Return True if `path` resides on a RAM-backed tmpfs/ramfs."""
    resolved = path.resolve()
    best_mount = ""
    best_fstype = ""
    try:
        for line in Path("/proc/mounts").read_text().splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            mnt, fstype = parts[1], parts[2]
            if str(resolved).startswith(mnt) and len(mnt) > len(best_mount):
                best_mount = mnt
                best_fstype = fstype
    except OSError:
        return False
    return best_fstype in ("tmpfs", "ramfs")


def _alloc_disk_mmap_tensor(
    file_path: Path,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if _is_tmpfs(file_path.parent):
        logger.warning(
            "HybridMoE disk spillover path %s is on tmpfs (RAM-backed); "
            "set VLLM_CACHE_ROOT to a disk-backed filesystem.",
            file_path.parent,
        )
    numel = 1
    for d in shape:
        numel *= d
    needed_bytes = numel * torch.tensor([], dtype=dtype).element_size()
    free_disk = shutil.disk_usage(file_path.parent).free
    if free_disk < needed_bytes:
        raise RuntimeError(
            f"Insufficient disk space at {file_path.parent} for HybridMoE "
            f"mmap spillover: need {needed_bytes} bytes, free {free_disk} bytes"
        )
    tensor = torch.from_file(str(file_path), shared=True, size=numel, dtype=dtype).view(
        *shape
    )
    # Unlink immediately: Linux keeps the MAP_SHARED page cache backed by NVMe
    # and reclaims 100% of disk blocks automatically on munmap or SIGKILL.
    with contextlib.suppress(OSError):
        file_path.unlink(missing_ok=True)
    return tensor


def _safe_unregister_layer(layer_id: int) -> None:
    with contextlib.suppress(Exception):
        torch.ops._C_cpu_moe.unregister_layer(layer_id)


def _get_free_vram_bytes(target_device: torch.device) -> int:
    try:
        from vllm.platforms import current_platform

        free_bytes, _ = current_platform.mem_get_info(target_device)
        return int(free_bytes)
    except Exception:
        return 0


def _get_tp_info() -> tuple[int, int]:
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        return get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size()
    except Exception:
        return 0, 1


def _get_local_world_info() -> tuple[int, int]:
    env_lws = os.environ.get("LOCAL_WORLD_SIZE")
    env_lrk = os.environ.get("LOCAL_RANK")
    if env_lws is not None:
        lws = max(1, int(env_lws))
        lrk = int(env_lrk) % lws if env_lrk is not None else 0
        return lrk, lws
    try:
        from vllm.distributed import get_world_group
        from vllm.platforms import current_platform

        wg = get_world_group()
        dev_cnt = max(1, current_platform.device_count())
        lws = max(1, min(wg.world_size, dev_cnt))
        return wg.local_rank % lws, lws
    except Exception:
        return 0, 1


def _get_vram_reserve_bytes() -> int:
    # Reserve 1.5 GiB for KV/CUDA graphs + lm_head logits during profile_run
    # (+ 2 GiB if speculative decoding drafter will be loaded after target).
    base_reserve = int(1.5 * 1024**3)
    try:
        from vllm.config import get_current_vllm_config

        vcfg = get_current_vllm_config()
        max_tokens = vcfg.scheduler_config.max_num_batched_tokens or 2048
        vocab_size = getattr(vcfg.model_config, "get_vocab_size", lambda: 152064)()
        spec_reserve = int(2.0 * 1024**3) if vcfg.speculative_config is not None else 0
        return base_reserve + spec_reserve + int(max_tokens) * int(vocab_size) * 2
    except Exception:
        return base_reserve + 640 * 1024 * 1024


def _resolve_cpu_backend(
    params_dtype: torch.dtype,
    block_size: list[int] | None,
    n_part: int,
    hidden_size: int,
    is_fp8: bool = False,
) -> CpuMoEBackend:
    if is_fp8:
        if (
            block_size is None
            or len(block_size) != 2
            or block_size[0] < 32
            or block_size[0] % 32 != 0
            or block_size[1] % 32 != 0
            or n_part % block_size[0] != 0
            or hidden_size % block_size[1] != 0
        ):
            raise NotImplementedError(
                f"SGL_FP8_W8A16 requires 2D block_size aligned to 32 and "
                f"dividing (N_part={n_part}, H={hidden_size}), got {block_size}"
            )
        return CpuMoEBackend.SGL_FP8_W8A16
    return CpuMoEBackend.CPU_FUSED_BF16


def _is_dummy_load_format() -> bool:
    try:
        from vllm.config import get_current_vllm_config

        return get_current_vllm_config().load_config.load_format == "dummy"
    except Exception:
        return False


@dataclass
class _LayerPlan:
    layer_name: str
    num_experts: int
    hidden_size: int
    intermediate_size: int
    params_dtype: torch.dtype
    e_gpu: int = 0
    e_ram: int = 0
    e_disk: int = 0

    @property
    def expert_bytes(self) -> int:
        elem_size = torch.tensor([], dtype=self.params_dtype).element_size()
        return 3 * self.hidden_size * self.intermediate_size * elem_size


class HybridMoEPlanner:
    """Process-local planner that partitions MoE experts across VRAM / RAM / disk."""

    _instance: HybridMoEPlanner | None = None

    def __init__(self) -> None:
        self._layers: dict[str, _LayerPlan] = {}
        self._finalized = False
        self._gpu_experts_override = -1
        self._mem_utilization = 0.85

    @classmethod
    def get(cls) -> HybridMoEPlanner:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        cls._instance = None

    def configure(self, cfg: HybridMoEOffloadConfig) -> None:
        self._gpu_experts_override = cfg.cpu_moe_gpu_experts
        self._mem_utilization = cfg.cpu_moe_mem_utilization

    def register_layer(
        self,
        layer_name: str,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        params_dtype: torch.dtype,
    ) -> _LayerPlan:
        if layer_name in self._layers:
            return self._layers[layer_name]
        plan = _LayerPlan(
            layer_name=layer_name,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            params_dtype=params_dtype,
        )
        self._layers[layer_name] = plan
        return plan

    def finalize_plan(self, target_device: torch.device) -> None:
        if self._finalized:
            return
        self._finalized = True
        if not self._layers:
            self._finalized = False
            return

        free_vram = max(
            0, _get_free_vram_bytes(target_device) - _get_vram_reserve_bytes()
        )
        _, local_world_size = _get_local_world_info()
        usable_ram = _read_host_usable_ram_bytes(self._mem_utilization) // max(
            1, local_world_size
        )

        # Pass 1: assign E_gpu per layer
        num_layers = len(self._layers)
        for plan in self._layers.values():
            if self._gpu_experts_override >= 0:
                plan.e_gpu = min(plan.num_experts, self._gpu_experts_override)
            else:
                exp_bytes = max(1, plan.expert_bytes)
                per_layer_vram = free_vram // num_layers
                plan.e_gpu = min(plan.num_experts, per_layer_vram // exp_bytes)

        # Broadcast E_gpu from TP rank 0 so all TP ranks agree on expert partitioning
        tp_rank, tp_size = _get_tp_info()
        if tp_size > 1:
            try:
                from vllm.distributed import get_tp_group

                e_gpus = [p.e_gpu for p in self._layers.values()]
                e_gpus = get_tp_group().broadcast_object(e_gpus, src=0)
                for plan, eg in zip(self._layers.values(), e_gpus):
                    plan.e_gpu = int(eg)
            except Exception:
                pass

        # Pass 2: assign E_ram and E_disk for remaining cold experts
        ram_remaining = usable_ram
        for plan in self._layers.values():
            e_cold = plan.num_experts - plan.e_gpu
            if e_cold <= 0:
                plan.e_ram = 0
                plan.e_disk = 0
                continue
            exp_bytes = max(1, plan.expert_bytes)
            can_fit_ram = min(e_cold, ram_remaining // exp_bytes)
            plan.e_ram = int(can_fit_ram)
            plan.e_disk = int(e_cold - plan.e_ram)
            ram_remaining = max(0, ram_remaining - plan.e_ram * exp_bytes)

        total_gpu = sum(p.e_gpu for p in self._layers.values())
        total_ram = sum(p.e_ram for p in self._layers.values())
        total_disk = sum(p.e_disk for p in self._layers.values())
        logger.info(
            "HybridMoEPlanner finalized %d layers (tp_rank=%d): "
            "E_gpu=%d, E_ram=%d, E_disk=%d",
            num_layers,
            tp_rank,
            total_gpu,
            total_ram,
            total_disk,
        )
        # Allow subsequent LLM instances in the same process to plan cleanly
        self._layers.clear()
        self._finalized = False


def _act_to_str(activation: MoEActivation) -> str:
    if activation == MoEActivation.SILU:
        return "silu"
    if activation == MoEActivation.GELU:
        return "gelu"
    if activation == MoEActivation.GELU_TANH:
        return "gelu_tanh"
    if activation == MoEActivation.SWIGLUOAI:
        return "swigluoai"
    raise NotImplementedError(f"Unsupported HybridMoE activation: {activation}")


class HybridMoEMethod(FusedMoEMethodBase):
    """Composite FusedMoE method splitting hot experts on GPU and cold on CPU."""

    def __init__(
        self,
        gpu_method: FusedMoEMethodBase,
        offload_cfg: HybridMoEOffloadConfig,
        layer_name: str,
    ):
        super().__init__(gpu_method.moe)
        self.gpu_method = gpu_method
        self.moe_quant_config = gpu_method.moe_quant_config
        self.offload_cfg = offload_cfg
        self.layer_name = layer_name
        self._plan: _LayerPlan | None = None
        self._materialized = False
        self._worker_layer_id: int | None = None
        self._finalizer: weakref.finalize | None = None

        self.cpu_w13: torch.Tensor | None = None
        self.cpu_w2: torch.Tensor | None = None
        self.cpu_expert_map: torch.Tensor | None = None
        self._gpu_expert_map: torch.Tensor | None = None
        self._padded_n: int = 0
        self._meta_param_names: list[str] = []
        self._unpacked_paths: list[Path] = []
        self._cache_dir = (
            Path(
                os.environ.get("VLLM_CACHE_ROOT", str(Path.home() / ".cache" / "vllm"))
            )
            / "hybrid_moe"
        )

    @property
    def mk_can_overlap_shared_experts(self) -> bool:
        return True

    @property
    def supports_eplb(self) -> bool:
        return False

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return self.gpu_method.get_fused_moe_quant_config(layer)

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: Any,
    ) -> tuple[int, int]:
        return self.gpu_method.maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
        )

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        # Probe on a throwaway nn.Module under meta device first so unsupported
        # quant configs unwrap cleanly without touching HybridMoEPlanner.
        self.cpu_w13_scale: torch.nn.Parameter | None = None
        self.cpu_w2_scale: torch.nn.Parameter | None = None
        self._scale_specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        meta_probe = torch.nn.Module()
        with torch.device("meta"):
            self.gpu_method.create_weights(
                layer=meta_probe,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size_per_partition=intermediate_size_per_partition,
                params_dtype=params_dtype,
                **extra_weight_attrs,
            )
        allowed_params = {
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_scale_inv",
            "w2_weight_scale_inv",
            "w13_bias",
            "w2_bias",
        }
        probe_names = list(meta_probe._parameters.keys())
        unsupported = set(probe_names) - allowed_params
        if unsupported:
            logger.warning_once(
                "HybridMoEMethod(%s): unsupported parameters %s; falling back to %s.",
                self.layer_name,
                sorted(unsupported),
                type(self.gpu_method).__name__,
            )
            layer.quant_method = self.gpu_method
            self.gpu_method.create_weights(
                layer=layer,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size_per_partition=intermediate_size_per_partition,
                params_dtype=params_dtype,
                **extra_weight_attrs,
            )
            return

        for k, p in meta_probe._parameters.items():
            if p is not None:
                layer.register_parameter(k, p)
                if "scale" in k:
                    self._scale_specs[k] = (tuple(p.shape[1:]), p.dtype)
        self._meta_param_names = probe_names

        planner = HybridMoEPlanner.get()
        planner.configure(self.offload_cfg)
        self._plan = planner.register_layer(
            self.layer_name,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size_per_partition,
            params_dtype=params_dtype,
        )

    def _file_prefix(self) -> str:
        tp_rank, _ = _get_tp_info()
        safe = self.layer_name.replace(".", "_")
        return f"{safe}_r{tp_rank}_p{os.getpid()}"

    def materialize_if_needed(
        self, layer: RoutedExperts, zero_init: bool = False
    ) -> None:
        if self._materialized:
            return
        self._materialized = True
        assert self._plan is not None

        planner = HybridMoEPlanner.get()
        planner.finalize_plan(self.moe.device)

        e_total = self._plan.num_experts
        e_gpu = self._plan.e_gpu
        e_cpu = e_total - e_gpu
        h = self._plan.hidden_size
        n = self._plan.intermediate_size
        self._padded_n = ((n + 31) // 32) * 32
        if layer.activation == MoEActivation.SWIGLUOAI and self._padded_n != n:
            raise NotImplementedError(
                f"SwigluOAI interleaved weights require N_part % 32 == 0, got {n}"
            )
        dtype = self._plan.params_dtype

        # Strided hot-expert selection avoids starving grouped_topk expert groups
        if e_gpu > 0:
            gpu_indices = {(i * e_total) // e_gpu for i in range(e_gpu)}
        else:
            gpu_indices = set()
        gpu_slots = sorted(gpu_indices)
        gpu_slot_of = {gid: slot for slot, gid in enumerate(gpu_slots)}
        cpu_slots = [gid for gid in range(e_total) if gid not in gpu_indices]
        cpu_slot_of = {gid: slot for slot, gid in enumerate(cpu_slots)}
        self._gpu_slot_of = gpu_slot_of
        self._cpu_slot_of = cpu_slot_of

        gpu_map = torch.tensor(
            [gpu_slot_of.get(i, -1) for i in range(e_total)],
            dtype=torch.int32,
            device=self.moe.device,
        )
        self._gpu_expert_map = gpu_map
        layer._expert_map = gpu_map
        layer.local_num_experts = e_gpu

        target_names = self._meta_param_names or [
            "w13_weight",
            "w2_weight",
            "w13_bias",
            "w2_bias",
        ]
        if e_gpu > 0:
            for pname in target_names:
                if pname in layer._parameters:
                    del layer._parameters[pname]
            with torch.device(self.moe.device):
                self.gpu_method.create_weights(
                    layer=layer,
                    num_experts=e_gpu,
                    hidden_size=h,
                    intermediate_size_per_partition=n,
                    params_dtype=dtype,
                    weight_loader=layer.weight_loader,
                )
            if zero_init:
                for p in layer.parameters():
                    if p is not None and not p.is_meta:
                        p.data.zero_()
        else:
            for pname in target_names:
                if pname in layer._parameters:
                    layer._parameters[pname] = None

        self.cpu_expert_map = torch.tensor(
            [cpu_slot_of.get(i, -1) for i in range(e_total)],
            dtype=torch.int32,
            device="cpu",
        )

        if e_cpu > 0:
            ensure_cpu_moe_loaded()
            n_pad = self._padded_n
            if self._plan.e_disk > 0:
                prefix = self._file_prefix()
                p13 = self._cache_dir / f"{prefix}_w13_unpacked.bin"
                p2 = self._cache_dir / f"{prefix}_w2_unpacked.bin"
                self._unpacked_paths = [p13, p2]
                self.cpu_w13 = _alloc_disk_mmap_tensor(
                    p13, (e_cpu, 2 * n_pad, h), dtype
                )
                self.cpu_w2 = _alloc_disk_mmap_tensor(p2, (e_cpu, h, n_pad), dtype)
            else:
                self.cpu_w13 = torch.empty(
                    (e_cpu, 2 * n_pad, h), dtype=dtype, device="cpu"
                )
                self.cpu_w2 = torch.empty((e_cpu, h, n_pad), dtype=dtype, device="cpu")
                torch.ops._C_cpu_moe.numa_interleave(self.cpu_w13)
                torch.ops._C_cpu_moe.numa_interleave(self.cpu_w2)
            if zero_init or n_pad != n:
                self.cpu_w13.zero_()
                self.cpu_w2.zero_()

    def load_expert_weight(
        self,
        layer: RoutedExperts,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int | None,
        super_weight_loader: Any,
        return_success: bool = False,
    ) -> bool | None:
        self.materialize_if_needed(layer)
        assert self._plan is not None

        # Handle both 3D stacked weights and 2D stacked biases/scales
        is_stacked = expert_id is None or (
            loaded_weight.dim() >= 1
            and param.dim() == loaded_weight.dim()
            and param.shape[0] == self._plan.num_experts
            and loaded_weight.size(0) == self._plan.num_experts
        )
        if is_stacked and expert_id is None:
            for e in range(loaded_weight.size(0)):
                self.load_expert_weight(
                    layer,
                    param,
                    loaded_weight[e],
                    weight_name,
                    shard_id,
                    e,
                    super_weight_loader,
                    return_success=False,
                )
            return True if return_success else None

        assert expert_id is not None
        gpu_slot = self._gpu_slot_of.get(expert_id, -1)
        if gpu_slot >= 0:
            if param.is_meta:
                is_bias = "bias" in weight_name
                if shard_id in ("w1", "w3", "w13"):
                    param = getattr(layer, "w13_bias" if is_bias else "w13_weight")
                elif shard_id == "w2":
                    param = getattr(layer, "w2_bias" if is_bias else "w2_weight")
            if "expert_id" in inspect.signature(super_weight_loader).parameters:
                return super_weight_loader(
                    param,
                    loaded_weight,
                    weight_name,
                    shard_id,
                    gpu_slot,
                    return_success=return_success,
                )
            return super_weight_loader(param, loaded_weight)

        local_cpu_id = self._cpu_slot_of[expert_id]
        assert self.cpu_w13 is not None and self.cpu_w2 is not None
        n = self._plan.intermediate_size
        n_pad = self._padded_n
        is_bias = "bias" in weight_name
        is_scale = "scale" in weight_name
        if is_bias:
            if shard_id == "w1":
                if self.cpu_w13_bias is None:
                    self.cpu_w13_bias = torch.zeros(
                        (self._plan.e_ram + self._plan.e_disk, 2 * n_pad),
                        dtype=loaded_weight.dtype,
                        device="cpu",
                    )
                self.cpu_w13_bias[local_cpu_id, :n].copy_(loaded_weight)
            elif shard_id == "w3":
                if self.cpu_w13_bias is None:
                    self.cpu_w13_bias = torch.zeros(
                        (self._plan.e_ram + self._plan.e_disk, 2 * n_pad),
                        dtype=loaded_weight.dtype,
                        device="cpu",
                    )
                self.cpu_w13_bias[local_cpu_id, n_pad : n_pad + n].copy_(loaded_weight)
            elif shard_id == "w13":
                if self.cpu_w13_bias is None:
                    self.cpu_w13_bias = torch.zeros(
                        (self._plan.e_ram + self._plan.e_disk, 2 * n_pad),
                        dtype=loaded_weight.dtype,
                        device="cpu",
                    )
                if n_pad == n:
                    self.cpu_w13_bias[local_cpu_id].copy_(loaded_weight)
                else:
                    self.cpu_w13_bias[local_cpu_id, :n].copy_(loaded_weight[:n])
                    self.cpu_w13_bias[local_cpu_id, n_pad : n_pad + n].copy_(
                        loaded_weight[n:]
                    )
            elif shard_id == "w2":
                if self.cpu_w2_bias is None:
                    self.cpu_w2_bias = torch.zeros(
                        (self._plan.e_ram + self._plan.e_disk, self._plan.hidden_size),
                        dtype=loaded_weight.dtype,
                        device="cpu",
                    )
                self.cpu_w2_bias[local_cpu_id].copy_(loaded_weight)
            return True if return_success else None

        if is_scale:
            e_cpu = self._plan.e_ram + self._plan.e_disk
            if "w13" in weight_name:
                if self.cpu_w13_scale is None:
                    spec = next(
                        (v for k, v in self._scale_specs.items() if "w13" in k),
                        None,
                    )
                    if spec is not None:
                        self.cpu_w13_scale = torch.nn.Parameter(
                            torch.empty((e_cpu, *spec[0]), dtype=spec[1], device="cpu"),
                            requires_grad=False,
                        )
                target = self.cpu_w13_scale
            else:
                if self.cpu_w2_scale is None:
                    spec = next(
                        (v for k, v in self._scale_specs.items() if "w2" in k),
                        None,
                    )
                    if spec is not None:
                        self.cpu_w2_scale = torch.nn.Parameter(
                            torch.empty((e_cpu, *spec[0]), dtype=spec[1], device="cpu"),
                            requires_grad=False,
                        )
                target = self.cpu_w2_scale
            if target is not None and (
                "expert_id" in inspect.signature(super_weight_loader).parameters
            ):
                saved_emap = getattr(layer, "_expert_map", None)
                layer._expert_map = None
                try:
                    return super_weight_loader(
                        target,
                        loaded_weight,
                        weight_name,
                        shard_id,
                        local_cpu_id,
                        return_success=return_success,
                    )
                finally:
                    layer._expert_map = saved_emap
            return True if return_success else None

        if shard_id == "w1":
            self.cpu_w13[local_cpu_id, :n, :].copy_(loaded_weight)
        elif shard_id == "w3":
            self.cpu_w13[local_cpu_id, n_pad : n_pad + n, :].copy_(loaded_weight)
        elif shard_id == "w13":
            if n_pad == n:
                self.cpu_w13[local_cpu_id].copy_(loaded_weight)
            else:
                self.cpu_w13[local_cpu_id, :n, :].copy_(loaded_weight[:n, :])
                self.cpu_w13[local_cpu_id, n_pad : n_pad + n, :].copy_(
                    loaded_weight[n:, :]
                )
        elif shard_id == "w2":
            self.cpu_w2[local_cpu_id, :, :n].copy_(loaded_weight)
        else:
            if "expert_id" in inspect.signature(super_weight_loader).parameters:
                return super_weight_loader(
                    param,
                    loaded_weight,
                    weight_name,
                    shard_id,
                    expert_id,
                    return_success=return_success,
                )
            return super_weight_loader(param, loaded_weight)
        return True if return_success else None

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        self.materialize_if_needed(layer, zero_init=_is_dummy_load_format())
        assert self._plan is not None

        if self._plan.e_gpu > 0:
            self.gpu_method.process_weights_after_loading(layer)

        e_cpu = self._plan.num_experts - self._plan.e_gpu
        if e_cpu <= 0:
            return

        ensure_cpu_moe_loaded()
        local_rank, local_world_size = _get_local_world_info()
        auto_configure_worker(local_rank=local_rank, local_world_size=local_world_size)

        assert self.cpu_w13 is not None and self.cpu_w2 is not None
        assert self.cpu_expert_map is not None

        if self._plan.e_disk > 0:
            prefix = self._file_prefix()
            p13_pk = self._cache_dir / f"{prefix}_w13_packed.bin"
            p2_pk = self._cache_dir / f"{prefix}_w2_packed.bin"
            packed_w13 = _alloc_disk_mmap_tensor(
                p13_pk, tuple(self.cpu_w13.shape), self.cpu_w13.dtype
            )
            packed_w2 = _alloc_disk_mmap_tensor(
                p2_pk, tuple(self.cpu_w2.shape), self.cpu_w2.dtype
            )
        else:
            packed_w13 = torch.empty_like(self.cpu_w13)
            packed_w2 = torch.empty_like(self.cpu_w2)
            torch.ops._C_cpu_moe.numa_interleave(packed_w13)
            torch.ops._C_cpu_moe.numa_interleave(packed_w2)

        for start in range(0, e_cpu, 16):
            end = min(start + 16, e_cpu)
            torch.ops._C_cpu_moe.cpu_prepack_moe_weight(
                self.cpu_w13[start:end].contiguous(), packed_w13[start:end], "vec"
            )
            torch.ops._C_cpu_moe.cpu_prepack_moe_weight(
                self.cpu_w2[start:end].contiguous(), packed_w2[start:end], "vec"
            )

        self.cpu_w13 = packed_w13
        self.cpu_w2 = packed_w2
        for tmp_p in self._unpacked_paths:
            with contextlib.suppress(OSError):
                tmp_p.unlink(missing_ok=True)
        self._unpacked_paths.clear()

        tp_rank, _ = _get_tp_info()
        cpu_w2_bias = None  # Zero/drop w2_bias on tp_rank > 0 when biases are wired
        self._worker_layer_id = int(
            torch.ops._C_cpu_moe.register_layer(
                int(CpuMoEBackend.CPU_FUSED_BF16),
                self.cpu_w13,
                self.cpu_w2,
                None,
                None,
                None,
                cpu_w2_bias if tp_rank > 0 else None,
                [],
                self.cpu_expert_map,
                _act_to_str(layer.activation),
                "vec",
                self._plan.e_ram,
            )
        )
        self._finalizer = weakref.finalize(
            self, _safe_unregister_layer, self._worker_layer_id
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        assert self._plan is not None
        can_overlap_shared = (
            shared_experts is not None and self.gpu_method.mk_can_overlap_shared_experts
        )
        if self._plan.e_ram == 0 and self._plan.e_disk == 0:
            if shared_experts is not None and not can_overlap_shared:
                assert shared_experts_input is not None
                shared_out = shared_experts(shared_experts_input)
                out = self.gpu_method.apply(
                    layer=layer,
                    x=x,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=None,
                    shared_experts_input=None,
                )
                assert isinstance(out, torch.Tensor)
                out.add_(shared_out)
                return out
            return self.gpu_method.apply(
                layer=layer,
                x=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )

        if layer.apply_router_weight_on_input:
            x = x * topk_weights.to(x.dtype)
            topk_weights = torch.ones_like(topk_weights)

        if self._worker_layer_id is not None:
            ids_i32 = topk_ids.to(torch.int32)
            w_f32 = topk_weights.to(torch.float32)
            tok = torch.ops._C_cpu_moe.submit(x, ids_i32, w_f32, self._worker_layer_id)
        else:
            tok = None

        if self._plan.e_gpu > 0:
            gpu_shared = shared_experts if can_overlap_shared else None
            gpu_shared_in = shared_experts_input if can_overlap_shared else None
            shared_out = None
            if shared_experts is not None and not can_overlap_shared:
                assert shared_experts_input is not None
                shared_out = shared_experts(shared_experts_input)
            gpu_out = self.gpu_method.apply(
                layer=layer,
                x=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=gpu_shared,
                shared_experts_input=gpu_shared_in,
            )
            assert isinstance(gpu_out, torch.Tensor)
        else:
            shared_out = None
            if shared_experts is not None:
                assert shared_experts_input is not None
                shared_out = shared_experts(shared_experts_input)
            gpu_out = torch.zeros_like(x)

        if tok is not None and self._worker_layer_id is not None:
            cpu_staging = torch.empty_like(gpu_out)
            torch.ops._C_cpu_moe.sync_add(
                tok, gpu_out, cpu_staging, self._worker_layer_id
            )
        if shared_out is not None:
            gpu_out.add_(shared_out)
        return gpu_out
