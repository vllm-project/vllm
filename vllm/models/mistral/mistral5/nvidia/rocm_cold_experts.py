# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional cold-expert host placement for Mistral 5 MXFP4 MoE on ROCm.

Off by default: when Mistral5QuantConfig has no cold_experts setting, all
experts stay on the GPU exactly as in the base Mistral 5 ROCm path. The one
configuration field is an integer count or a mapping with a count and an
optional routing counts file, for example:

    "cold_experts": {"count": 224, "hot_counts": "/path/counts.json"}

When count is between 1 and the number of local experts, that many experts
per layer are moved to pinned host memory (UVA) and the remaining experts
stay on the GPU. The hot expert list is chosen from the optional counts file
with per-layer routing hit counts keyed by layer name: the experts with the
most hits are hot, the rest cold. Without a counts file the lowest expert ids
are hot and the highest are cold.

If hot_counts names a file that does not exist, decode steps count routed
expert hits in a small GPU buffer and write the JSON counts file there every
50 layer calls when the server runs with --enforce-eager. Start the
calibration server with that setting and --enforce-eager, run
tools/calibrate_mistral5_cold_counts.py against it, then restart with the same
setting to use the counts. CUDA graph capture cannot copy the count buffers to
CPU, so count dumps are skipped while a stream is capturing.

The GPU MoE math is vllm#75880's fused MXFP4 W4A16 GEMV/GEMM kernels extended
with an optional separate cold weight pointer. For decode (M <= 16), the
routed cold experts are always copied into a persistent GPU scratch buffer
before the GEMV. Prefill reads the cold weights from the pinned host view.
"""

import json
import math
import mmap
import os
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_HUGE_PAGE = 2 * 2**20
_STAGE_CACHE: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
_COUNT_BUFFERS: dict[str, torch.Tensor] = {}
_COUNT_PATH = ""
_COUNT_STEPS = 0


class Mistral5ColdExpertPlan:
    """Per-layer hot/cold partition and cold host/scratch tensors."""

    n_cold: int = 0
    total_experts: int = 0
    combined_map: torch.Tensor
    w1_cold: torch.Tensor
    w1_scale_cold: torch.Tensor
    w2_cold: torch.Tensor
    w2_scale_cold: torch.Tensor
    w1_scale_hot: torch.Tensor
    w2_scale_hot: torch.Tensor
    w1_hot: torch.Tensor
    w2_hot: torch.Tensor
    count_buf: torch.Tensor | None
    _host_tensors: list[torch.Tensor]


def _select_hot_cold(
    experts: int, n_cold: int, counts: list[int] | None = None
) -> tuple[list[int], list[int]] | None:
    """Return (hot_ids, cold_ids). Counts rank by hits descending, id ascending."""
    if n_cold <= 0 or n_cold >= experts:
        return None
    if counts is not None and len(counts) == experts:
        ranked = sorted(range(experts), key=lambda e: (-int(counts[e]), e))
        return ranked[: experts - n_cold], ranked[experts - n_cold :]
    return list(range(experts - n_cold)), list(range(experts - n_cold, experts))


def _build_combined_map(
    experts: int, cold_ids: list[int], hot_ids: list[int]
) -> list[int]:
    """Map global expert id to cold slot [0,n_cold) or hot slot [n_cold,experts)."""
    combined = [-1] * experts
    for slot, eid in enumerate(cold_ids):
        combined[eid] = slot
    for slot, eid in enumerate(hot_ids):
        combined[eid] = len(cold_ids) + slot
    return combined


def _read_layer_counts(
    path: str, layer: torch.nn.Module, experts: int
) -> list[int] | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    prefix = getattr(layer, "prefix", "") or ""
    name = getattr(layer, "layer_name", "") or ""
    for row in payload.get("layers", []):
        row_name = row.get("name", "")
        if not row_name:
            continue
        if (
            row_name in (prefix, name)
            or (prefix and (prefix.endswith(row_name) or row_name.endswith(prefix)))
            or (name and (name.endswith(row_name) or row_name.endswith(name)))
        ):
            hits = list(row.get("hits", []))
            if len(hits) == experts:
                return hits
            return None
    return None


def _dist_rank() -> int:
    try:
        if torch.distributed.is_initialized():
            return int(torch.distributed.get_rank())
    except Exception:
        pass
    return 0


def _is_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _count_payload(steps: int, buffers: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Build the counts JSON payload from the per-layer GPU buffers."""
    return {
        "steps": steps,
        "layers": [
            {
                "name": name,
                "hits": buf.detach().to("cpu", torch.int64).tolist(),
            }
            for name, buf in buffers.items()
        ],
    }


def _maybe_dump_counts(force: bool = False) -> None:
    global _COUNT_STEPS
    if not _COUNT_PATH or not _COUNT_BUFFERS:
        return
    _COUNT_STEPS += 1
    if not force and _COUNT_STEPS % 50 != 0:
        return
    if _dist_rank() != 0:
        return
    payload = _count_payload(_COUNT_STEPS, _COUNT_BUFFERS)
    tmp = f"{_COUNT_PATH}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(tmp, _COUNT_PATH)
    except OSError as exc:
        logger.warning_once(
            "Mistral5 cold expert count write failed for %s: %s",
            _COUNT_PATH,
            exc,
        )


def _start_count_collection(
    path: str, name: str, experts: int, device: torch.device
) -> torch.Tensor | None:
    global _COUNT_PATH
    if _dist_rank() != 0:
        return None
    _COUNT_PATH = path
    buf = torch.zeros(experts, dtype=torch.int32, device=device)
    _COUNT_BUFFERS[name] = buf
    return buf


def _exact_pinned(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    from vllm.utils.host_memory import pin_tensor

    nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    size = max(_HUGE_PAGE, -(-nbytes // _HUGE_PAGE) * _HUGE_PAGE)
    region = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    if hasattr(mmap, "MADV_HUGEPAGE"):
        region.madvise(mmap.MADV_HUGEPAGE)
    tensor = torch.frombuffer(region, dtype=torch.uint8, count=nbytes).view(dtype)
    tensor = tensor.view(shape)
    pin_tensor(tensor)
    tensor._ml5_region = region
    return tensor


def _stage_for(
    plan: Mistral5ColdExpertPlan, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (
        str(device),
        tuple(plan.w1_cold.shape),
        plan.w1_cold.dtype,
        tuple(plan.w1_scale_cold.shape),
        plan.w1_scale_cold.dtype,
        tuple(plan.w2_cold.shape),
        plan.w2_cold.dtype,
        tuple(plan.w2_scale_cold.shape),
        plan.w2_scale_cold.dtype,
    )
    stage = _STAGE_CACHE.get(key)
    if stage is None:
        stage = (
            torch.empty(plan.w1_cold.shape, dtype=plan.w1_cold.dtype, device=device),
            torch.empty(
                plan.w1_scale_cold.shape,
                dtype=plan.w1_scale_cold.dtype,
                device=device,
            ),
            torch.empty(plan.w2_cold.shape, dtype=plan.w2_cold.dtype, device=device),
            torch.empty(
                plan.w2_scale_cold.shape,
                dtype=plan.w2_scale_cold.dtype,
                device=device,
            ),
        )
        _STAGE_CACHE[key] = stage
        total_mb = sum(t.numel() * t.element_size() for t in stage) / 1e6
        logger.info_once(
            "Mistral5 cold stage active: n_cold=%d scratch_MB=%.1f",
            plan.n_cold,
            total_mb,
        )
    return stage


@triton.jit
def _ml5_count_experts_kernel(ids_ptr, buf_ptr, n_ids, n_experts, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    present = offsets < n_ids
    expert = tl.load(ids_ptr + offsets, mask=present, other=0).to(tl.int32)
    valid = present & (expert >= 0) & (expert < n_experts)
    expert = tl.where(valid, expert, 0)
    tl.atomic_add(buf_ptr + expert, 1, mask=valid)


@triton.jit
def _ml5_stage_cold_kernel(
    ids_ptr,
    map_ptr,
    w1_src,
    w1_dst,
    s1_src,
    s1_dst,
    w2_src,
    w2_dst,
    s2_src,
    s2_dst,
    n_routes,
    n_cold,
    n_map,
    w1_bytes,
    s1_bytes,
    w2_bytes,
    s2_bytes,
    c1,
    c2,
    c3,
    BLOCK: tl.constexpr,
):
    chunk = tl.program_id(0)
    r = tl.program_id(1)
    if r >= n_routes:
        return
    e = tl.load(ids_ptr + r).to(tl.int32)
    e_valid = (e >= 0) & (e < n_map)
    mapped = tl.load(map_ptr + e, mask=e_valid, other=-1).to(tl.int32)
    active = e_valid & (mapped >= 0) & (mapped < n_cold)
    if chunk < c1:
        offs = chunk * BLOCK + tl.arange(0, BLOCK)
        m = active & (offs < w1_bytes)
        src = w1_src + mapped.to(tl.int64) * w1_bytes
        dst = w1_dst + mapped.to(tl.int64) * w1_bytes
        tl.store(dst + offs, tl.load(src + offs, mask=m, other=0), mask=m)
    elif chunk < c2:
        offs = (chunk - c1) * BLOCK + tl.arange(0, BLOCK)
        m = active & (offs < s1_bytes)
        src = s1_src + mapped.to(tl.int64) * s1_bytes
        dst = s1_dst + mapped.to(tl.int64) * s1_bytes
        tl.store(dst + offs, tl.load(src + offs, mask=m, other=0), mask=m)
    elif chunk < c3:
        offs = (chunk - c2) * BLOCK + tl.arange(0, BLOCK)
        m = active & (offs < w2_bytes)
        src = w2_src + mapped.to(tl.int64) * w2_bytes
        dst = w2_dst + mapped.to(tl.int64) * w2_bytes
        tl.store(dst + offs, tl.load(src + offs, mask=m, other=0), mask=m)
    else:
        offs = (chunk - c3) * BLOCK + tl.arange(0, BLOCK)
        m = active & (offs < s2_bytes)
        src = s2_src + mapped.to(tl.int64) * s2_bytes
        dst = s2_dst + mapped.to(tl.int64) * s2_bytes
        tl.store(dst + offs, tl.load(src + offs, mask=m, other=0), mask=m)


def _stage_routed_cold(
    plan: Mistral5ColdExpertPlan,
    topk_ids: torch.Tensor,
    w1_stage: torch.Tensor,
    s1_stage: torch.Tensor,
    w2_stage: torch.Tensor,
    s2_stage: torch.Tensor,
) -> None:
    n_routes = topk_ids.numel()
    if n_routes == 0:
        return
    block = 4096
    w1_bytes = (plan.w1_cold.numel() // plan.n_cold) * plan.w1_cold.element_size()
    s1_bytes = (
        plan.w1_scale_cold.numel() // plan.n_cold
    ) * plan.w1_scale_cold.element_size()
    w2_bytes = (plan.w2_cold.numel() // plan.n_cold) * plan.w2_cold.element_size()
    s2_bytes = (
        plan.w2_scale_cold.numel() // plan.n_cold
    ) * plan.w2_scale_cold.element_size()
    c1 = triton.cdiv(w1_bytes, block)
    c2 = c1 + triton.cdiv(s1_bytes, block)
    c3 = c2 + triton.cdiv(w2_bytes, block)
    c4 = c3 + triton.cdiv(s2_bytes, block)
    flat_ids = topk_ids.reshape(-1).contiguous()
    _ml5_stage_cold_kernel[(c4, n_routes)](
        flat_ids,
        plan.combined_map,
        plan.w1_cold,
        w1_stage,
        plan.w1_scale_cold,
        s1_stage,
        plan.w2_cold,
        w2_stage,
        plan.w2_scale_cold,
        s2_stage,
        n_routes,
        plan.n_cold,
        plan.combined_map.numel(),
        w1_bytes,
        s1_bytes,
        w2_bytes,
        s2_bytes,
        c1,
        c2,
        c3,
        BLOCK=block,
    )


def split_layer_experts(
    layer: torch.nn.Module, n_cold: int, hot_counts_path: str = ""
) -> Mistral5ColdExpertPlan | None:
    """Move n_cold experts per layer to pinned host memory and keep the rest on GPU."""
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    src_w1 = layer._parameters.get("w13_weight")
    if src_w1 is None:
        return None
    experts = int(src_w1.shape[0])
    path = hot_counts_path.strip()
    counts = _read_layer_counts(path, layer, experts)
    selected = _select_hot_cold(experts, n_cold, counts)
    if selected is None:
        return None
    hot_ids, cold_ids = selected
    device = src_w1.device
    hot_idx = torch.tensor(hot_ids, dtype=torch.long, device=device)
    cold_idx = torch.tensor(cold_ids, dtype=torch.long, device=device)
    plan = Mistral5ColdExpertPlan()
    plan.n_cold = n_cold
    plan.total_experts = experts
    plan.count_buf = None
    if path and not os.path.exists(path):
        name = (
            getattr(layer, "prefix", "")
            or getattr(layer, "layer_name", "")
            or f"layer_{id(layer)}"
        )
        plan.count_buf = _start_count_collection(path, name, experts, device)
    plan._host_tensors = []
    plan.combined_map = torch.tensor(
        _build_combined_map(experts, cold_ids, hot_ids),
        dtype=torch.int32,
        device=device,
    )
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        src = layer._parameters.get(name)
        if src is None:
            continue
        hot = src.index_select(0, hot_idx).contiguous()
        cold_cpu = _exact_pinned((n_cold,) + tuple(src.shape[1:]), src.dtype)
        cold_cpu.copy_(src.index_select(0, cold_idx))
        cold_view = get_accelerator_view_from_cpu_tensor(cold_cpu)
        cold_view._vllm_is_uva_offloaded = True
        plan._host_tensors.append(cold_cpu)
        if name == "w13_weight":
            plan.w1_cold = cold_view
        elif name == "w2_weight":
            plan.w2_cold = cold_view
        elif name == "w13_weight_scale":
            plan.w1_scale_cold = cold_view
            plan.w1_scale_hot = hot
        else:
            plan.w2_scale_cold = cold_view
            plan.w2_scale_hot = hot
        # Replace the parameter with the compact GPU tensor so the cold bytes
        # are actually released from VRAM (replace_parameter keeps old storage).
        layer.register_parameter(name, torch.nn.Parameter(hot, requires_grad=False))
        del src, hot, cold_cpu, cold_view
    plan.w1_hot = layer.w13_weight
    plan.w2_hot = layer.w2_weight
    for attr in ("w13_weight", "w13_weight_triton"):
        tensor = getattr(layer, attr, None)
        if isinstance(tensor, torch.Tensor):
            tensor._ml5_hot_cold_plan = plan
    try:
        from vllm.model_executor.model_loader.reload.layerwise import (
            get_layerwise_info,
        )

        info = get_layerwise_info(layer)
        if info.kernel_tensors is not None:
            info.kernel_tensors = None
    except Exception:
        pass
    torch.accelerator.empty_cache()
    logger.info(
        "Mistral5 ROCm cold experts: layer %s hot=%d cold=%d counts=%s",
        getattr(layer, "prefix", ""),
        experts - n_cold,
        n_cold,
        counts is not None,
    )
    return plan


def apply_cold_moe(
    experts: Any,
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    plan: Mistral5ColdExpertPlan,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: Any,
    expert_map: torch.Tensor | None,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
    apply_router_weight_on_input: bool,
) -> None:
    """Fused MXFP4 MoE apply with separate hot GPU and cold host/scratch weights."""
    from vllm.model_executor.layers.fused_moe.experts.mxfp4_fused_triton_moe import (
        fused_mxfp4_moe_align,
        invoke_fused_mxfp4_moe_gemm,
        invoke_fused_mxfp4_moe_gemv,
    )
    from vllm.model_executor.layers.fused_moe.utils import _resize_cache

    if expert_map is not None:
        raise NotImplementedError("Mistral5 cold experts do not support EP expert_map")
    num_tokens, top_k = topk_ids.shape
    if num_tokens == 0:
        return
    n1 = plan.w1_hot.shape[1]
    k2 = plan.w2_hot.shape[2] * 2
    n2 = plan.w2_hot.shape[1]
    c1 = _resize_cache(workspace13, (num_tokens, top_k, n1))
    c2 = _resize_cache(workspace2, (num_tokens * top_k, k2))
    c3 = _resize_cache(workspace13, (num_tokens, top_k, n2))
    mul_rw_gemm2 = experts._apply_router_weight_in_gemm2(apply_router_weight_on_input)
    w1_cold, w1_scale_cold = plan.w1_cold, plan.w1_scale_cold
    w2_cold, w2_scale_cold = plan.w2_cold, plan.w2_scale_cold
    if num_tokens <= 16:
        w1_stage, s1_stage, w2_stage, s2_stage = _stage_for(plan, plan.w1_hot.device)
        _stage_routed_cold(plan, topk_ids, w1_stage, s1_stage, w2_stage, s2_stage)
        w1_cold, w1_scale_cold = w1_stage, s1_stage
        w2_cold, w2_scale_cold = w2_stage, s2_stage
    if num_tokens <= 16:
        invoke_fused_mxfp4_moe_gemv(
            hidden_states,
            plan.w1_hot,
            plan.w1_scale_hot,
            c1,
            topk_ids,
            topk_weights,
            a_is_expanded=False,
            mul_routed_weight=apply_router_weight_on_input,
            expert_map=plan.combined_map,
            cold_b=w1_cold,
            cold_b_scale=w1_scale_cold,
            n_cold=plan.n_cold,
        )
        experts.activation(activation, c2, c1.view(-1, n1))
        invoke_fused_mxfp4_moe_gemv(
            c2,
            plan.w2_hot,
            plan.w2_scale_hot,
            c3,
            topk_ids,
            topk_weights,
            a_is_expanded=True,
            mul_routed_weight=mul_rw_gemm2,
            expert_map=plan.combined_map,
            cold_b=w2_cold,
            cold_b_scale=w2_scale_cold,
            n_cold=plan.n_cold,
        )
    else:
        block_m = 16 if num_tokens <= 16 else (32 if num_tokens <= 256 else 64)
        sorted_ids, expert_ids, num_tokens_post_padded = fused_mxfp4_moe_align(
            topk_ids, block_m, plan.total_experts, None
        )
        invoke_fused_mxfp4_moe_gemm(
            hidden_states,
            plan.w1_hot,
            plan.w1_scale_hot,
            c1,
            topk_weights,
            sorted_ids,
            expert_ids,
            num_tokens_post_padded,
            top_k_div=top_k,
            num_valid_tokens=num_tokens * top_k,
            mul_routed_weight=apply_router_weight_on_input,
            block_size_m=block_m,
            expert_map=plan.combined_map,
            cold_b=w1_cold,
            cold_b_scale=w1_scale_cold,
            n_cold=plan.n_cold,
        )
        experts.activation(activation, c2, c1.view(-1, n1))
        invoke_fused_mxfp4_moe_gemm(
            c2,
            plan.w2_hot,
            plan.w2_scale_hot,
            c3,
            topk_weights,
            sorted_ids,
            expert_ids,
            num_tokens_post_padded,
            top_k_div=1,
            num_valid_tokens=num_tokens * top_k,
            mul_routed_weight=mul_rw_gemm2,
            block_size_m=block_m,
            expert_map=plan.combined_map,
            cold_b=w2_cold,
            cold_b_scale=w2_scale_cold,
            n_cold=plan.n_cold,
        )
    experts._finalize_expert_output(c3, output, topk_ids, None)
    if plan.count_buf is not None and num_tokens <= 16:
        flat_ids = topk_ids.reshape(-1).contiguous()
        _ml5_count_experts_kernel[(triton.cdiv(flat_ids.numel(), 1024),)](
            flat_ids,
            plan.count_buf,
            flat_ids.numel(),
            plan.count_buf.numel(),
            BLOCK=1024,
        )
        if not _is_capturing():
            _maybe_dump_counts()
        else:
            logger.warning_once(
                "Mistral5 cold expert counts are only written with --enforce-eager."
            )


def _make_cold_method(cold_experts: Any):
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    class Mistral5ColdMoEMethod(Mxfp4MoEMethod):
        """Mxfp4MoEMethod that splits cold experts after loading when enabled."""

        def __init__(self, moe_config: Any) -> None:
            super().__init__(moe_config)
            self._ml5_cold_experts = cold_experts

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            super().process_weights_after_loading(layer)
            if getattr(layer, "_ml5_cold_split_done", False):
                return
            from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
                Mxfp4MoeBackend,
            )

            if self.mxfp4_backend != Mxfp4MoeBackend.EMULATION:
                return
            n_cold = int(self._ml5_cold_experts.count)
            if n_cold <= 0:
                return
            fused = getattr(getattr(self, "moe_kernel", None), "fused_experts", None)
            if fused is None:
                return
            plan = split_layer_experts(layer, n_cold, self._ml5_cold_experts.hot_counts)
            if plan is None:
                return
            layer._ml5_cold_split_done = True
            if hasattr(fused, "w1_scale_val"):
                fused.w1_scale_val = layer.w13_weight_scale
                fused.w2_scale_val = layer.w2_weight_scale
            _stage_for(plan, layer.w13_weight.device)

    return Mistral5ColdMoEMethod
