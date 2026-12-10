# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 routed experts on AITER MegaMoEV2, EP over the TP group (ROCm).

Opt-in with ``--moe-backend aiter_mega_moe`` (meant for the prefill node of a
P/D deployment; nothing here runs without it). Attention, the router, the
latent projections and the shared experts stay TP. Only the routed-expert step
of the latent MoE changes:

* Weights: TP rank r holds the whole experts [r E/TP, (r+1) E/TP) (no
  intermediate slicing), in the MegaMoE a16w4 shuffled layout.
* Input: rows of latent activations and their top-k. Each rank sends only
  its own rows through MegaMoE (dispatch, GEMMs, SiTUv2, combine), and gets
  back the finished latent rows.
* Output: the routed experts' TP "partial" as the rest of the layer expects
  it, i.e. a [T, latent] tensor whose sum over TP is the routed output. Here
  that is this rank's finished rows with zeros elsewhere, so the existing
  all-reduce (TP path) or column reduce-scatter (sequence-parallel prefill)
  and the latent RMSNorm / up_proj tail run unchanged.

One MegaMoEV2 instance serves every layer: its symmetric-heap buffers are
large, so each call binds the layer's weights (``bind_layer``). Building it is
collective (device sync and a barrier on every rank). It is built in
``process_weights_after_loading`` of the first MoE layer, which every rank
runs in the same order, before KV cache sizing and CUDA graph capture.
"""

import os
from typing import Any

import torch

from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import (
    CompilationConfig,
    CUDAGraphMode,
    VllmConfig,
    get_current_vllm_config,
)
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.math_utils import cdiv, next_power_of_2

logger = init_logger(__name__)

MOE_BACKEND = "aiter_mega_moe"
# Sequence-parallel prefill pads the batch to this many rows (see
# sequence_parallel._ROW_ALIGN); the capacity must hold its per-rank share.
_SP_ROW_ALIGN = 128
# Capacities the aiter large-input path is built at (a subset of aiter's LARGE_M_MTPRS).
# 1280 holds a 10240-token prefill over 8 ranks (needs aiter with 1024 / 1280).
_LARGE_M_MTPRS = (1024, 1280, 2048, 4096, 8192)
_SMALL_M_MTPRS = (256, 512)


def use_k3_mega_moe(vllm_config: VllmConfig | None = None) -> bool:
    vllm_config = vllm_config or get_current_vllm_config()
    return vllm_config.kernel_config.moe_backend == MOE_BACKEND


def validate_k3_mega_moe(vllm_config: VllmConfig) -> None:
    from vllm.platforms.rocm import on_gfx950

    parallel = vllm_config.parallel_config
    if not rocm_aiter_ops.is_fused_moe_enabled():
        raise ValueError(
            "Kimi-K3 --moe-backend aiter_mega_moe requires VLLM_ROCM_USE_AITER=1."
        )
    if not on_gfx950():
        raise NotImplementedError("AITER MegaMoE requires gfx950.")
    if (
        parallel.enable_expert_parallel
        or parallel.data_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.tensor_parallel_size != 8
    ):
        raise NotImplementedError(
            "Kimi-K3 AITER MegaMoE runs EP over the TP group: use TP=8, DP=1, "
            "PP=1 and no --enable-expert-parallel (the routed experts are "
            "placed per rank by the MegaMoE weight loader)."
        )
    if vllm_config.lora_config is not None:
        raise NotImplementedError("AITER MegaMoE does not support LoRA.")


def _required_rows_per_rank(vllm_config: VllmConfig, world: int) -> int:
    mnbt = vllm_config.scheduler_config.max_num_batched_tokens
    return cdiv(cdiv(mnbt, _SP_ROW_ALIGN) * _SP_ROW_ALIGN, world)


def _select_mtpr(vllm_config: VllmConfig, world: int) -> int:
    need = _required_rows_per_rank(vllm_config, world)
    mtpr = envs.VLLM_ROCM_K31_MEGA_MOE_MTPR
    if mtpr <= 0:
        # 1024 / 1280 need an aiter with non-power-of-two MegaMoE capacities, so
        # they are only used when set explicitly.
        mtpr = max(2048, next_power_of_2(need))
    if mtpr not in _LARGE_M_MTPRS and mtpr & (mtpr - 1):
        raise ValueError(
            f"VLLM_ROCM_K31_MEGA_MOE_MTPR={mtpr} must be one of {_LARGE_M_MTPRS} "
            "or a power of two"
        )
    if mtpr < need:
        raise ValueError(
            f"VLLM_ROCM_K31_MEGA_MOE_MTPR={mtpr} is below the {need} rows per rank "
            "of a max_num_batched_tokens batch"
        )
    return mtpr


def _select_main_mtpr(compilation: CompilationConfig, world: int, mtpr: int) -> int:
    main = envs.VLLM_ROCM_K31_MEGA_MOE_MAIN_MTPR
    if main == 0:
        return mtpr
    if main < 0 or main & (main - 1) or main > mtpr:
        raise ValueError(
            "VLLM_ROCM_K31_MEGA_MOE_MAIN_MTPR must be 0 or a positive "
            f"power of two <= {mtpr}; got {main}"
        )
    if main == mtpr:
        return main
    uncaptured_rows = min(
        mtpr, max(0, envs.VLLM_ROCM_K31_MEGA_MOE_LARGE_M_MIN_ROWS - 1)
    )
    captured_rows = 0
    if compilation.cudagraph_mode != CUDAGraphMode.NONE:
        capture_tokens = compilation.max_cudagraph_capture_size
        if capture_tokens is None:
            raise ValueError("MegaMoE main capacity requires resolved graph sizes")
        captured_rows = cdiv(cdiv(capture_tokens, _SP_ROW_ALIGN) * _SP_ROW_ALIGN, world)
    required = max(uncaptured_rows, captured_rows)
    if main < required:
        raise ValueError(
            f"MegaMoE main capacity {main} cannot hold {required} rows/rank "
            "required by the large-input threshold or graph captures"
        )
    return main


_SHMEM_READY = False


def _ensure_mori_shmem() -> None:
    """Initialize the MoRI symmetric heap over the TP group (MegaMoE's EP).

    No MoRI all2all manager exists in this layout (DP=1, no vLLM EP), so the
    heap is set up here. MORI_SHMEM_HEAP_SIZE must be set before this point.
    """
    global _SHMEM_READY
    if _SHMEM_READY:
        return
    import mori.shmem  # type: ignore[import-not-found]

    heap = os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "6G")
    logger.info_once("Kimi-K3 AITER MegaMoE: MORI_SHMEM_HEAP_SIZE=%s", heap)
    name = "k3_mega_moe"
    try:
        torch._C._distributed_c10d._register_process_group(
            name, get_tp_group().cpu_group
        )
    except RuntimeError as exc:
        if "already registered" not in str(exc):
            raise
    mori.shmem.shmem_torch_process_group_init(name)
    _SHMEM_READY = True


class _K3MegaMoERuntime:
    """The one MegaMoEV2 instance shared by every K3 MoE layer of this process."""

    _instance: "_K3MegaMoERuntime | None" = None

    def __init__(self, method: "K3AiterMegaMoEMethod", layer: RoutedExperts):
        from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

        vllm_config = get_current_vllm_config()
        moe = method.moe
        assert moe.activation_situ_beta is not None
        assert moe.activation_situ_linear_beta is not None
        self.rank, self.world = method.ep_rank, method.ep_size
        if torch.accelerator.current_device_index() != self.rank:
            # MegaMoEV2 places its buffers on cuda:<rank>.
            raise RuntimeError(
                "AITER MegaMoE needs the TP rank to equal the local device index "
                f"(rank {self.rank}, device "
                f"{torch.accelerator.current_device_index()})"
            )
        _ensure_mori_shmem()
        self.mtpr = _select_mtpr(vllm_config, self.world)
        self.main_mtpr = _select_main_mtpr(
            vllm_config.compilation_config, self.world, self.mtpr
        )
        capacity_args = (
            {"large_m_max_tok_per_rank": self.mtpr}
            if self.main_mtpr != self.mtpr
            else {}
        )
        small_max = envs.VLLM_ROCM_K31_MEGA_MOE_SMALL_M_MAX_ROWS
        small_mtprs = tuple(m for m in _SMALL_M_MTPRS if m <= max(small_max, 256))
        hf = vllm_config.model_config.hf_text_config
        self.layer_slots = int(hf.num_hidden_layers)
        self.mega = MegaMoEV2(
            rank=self.rank,
            world_size=self.world,
            model_dim=method.hidden_size,
            inter_dim=method.intermediate_size,
            experts=method.num_experts,
            topk=moe.experts_per_token,
            quant="a8w4",
            w1=layer.w13_weight,
            w1_scale=layer.w13_weight_scale,
            w2=layer.w2_weight,
            w2_scale=layer.w2_weight_scale,
            max_tok_per_rank=self.main_mtpr,
            swiglu_limit=0.0,
            act="situv2",
            situ_beta=float(moe.activation_situ_beta),
            situ_linear_beta=float(moe.activation_situ_linear_beta),
            large_m_state_slots=self.layer_slots,
            small_m_mtprs=small_mtprs,
            **capacity_args,
        )
        if self.main_mtpr < self.mtpr and not self.mega.large_m_available:
            raise ValueError("Separate MegaMoE main capacity requires the large-M path")
        # 0 when aiter did not build the small-input path (AITER_MEGA_SMALL_M).
        self.small_rows = min(self.mega.small_m_mtpr, small_max)
        logger.info(
            "Kimi-K3 AITER MegaMoE: EP%d, %d experts/rank, max_tok_per_rank=%d, "
            "main capacity=%d, large-input path %s, "
            "small-input path up to %d rows/rank",
            self.world,
            method.num_local_experts,
            self.mtpr,
            self.main_mtpr,
            "on" if self.mega.large_m_available else "off",
            self.small_rows,
        )

    @classmethod
    def get(
        cls, method: "K3AiterMegaMoEMethod", layer: RoutedExperts
    ) -> "_K3MegaMoERuntime":
        if cls._instance is None:
            cls._instance = cls(method, layer)
        return cls._instance

    def bind(self, layer: RoutedExperts, slot: int) -> None:
        self.mega.bind_layer(
            slot,
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
        )

    def forward(
        self,
        layer: RoutedExperts,
        slot: int,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        has_invalid: bool,
    ) -> torch.Tensor:
        """MegaMoE over this rank's rows; every rank passes the same row count."""
        rows = x.shape[0]
        if rows > self.mtpr:
            raise ValueError(f"{rows} rows/rank exceed MegaMoE capacity {self.mtpr}")
        self.bind(layer, slot)
        if 0 < rows <= self.small_rows:
            # -1 ids are skipped by the small-input kernel.
            out = self.mega.forward_small_m(
                x, topk_weights, topk_ids, max_tokens=rows, slice_output=False
            )
            return out[:rows]
        use_large = (
            self.mega.large_m_available
            and rows >= envs.VLLM_ROCM_K31_MEGA_MOE_LARGE_M_MIN_ROWS
            and not torch.cuda.is_current_stream_capturing()
        )
        if rows > self.main_mtpr and not use_large:
            raise ValueError(
                f"{rows} rows/rank exceed MegaMoE main capacity {self.main_mtpr} "
                "without an eligible large-M path"
            )
        if self.mega.large_m_available:
            # Every rank sees the same rows and capture state, so all take the
            # same path. Captured graphs keep the main path, as SGLang does.
            self.mega.set_large_m_enabled(use_large)
        return self.mega.forward(
            x,
            topk_weights,
            topk_ids,
            slice_output=False,
            mask_invalid_slots=has_invalid,
        )[:rows]


class K3AiterMegaMoEMethod(FusedMoEMethodBase):
    """Routed experts of a Kimi-K3 latent MoE layer as AITER MegaMoEV2 (a8w4)."""

    def __init__(self, moe: FusedMoEConfig):
        super().__init__(moe)
        if moe.activation != MoEActivation.SITU or moe.activation_situ_beta is None:
            raise ValueError("Kimi-K3 AITER MegaMoE needs the SiTU activation.")
        self.ep_size = get_tensor_model_parallel_world_size()
        self.ep_rank = get_tensor_model_parallel_rank()
        if moe.num_experts % self.ep_size:
            raise ValueError(f"{moe.num_experts} experts over EP{self.ep_size}")
        self.num_experts = moe.num_experts
        self.num_local_experts = moe.num_experts // self.ep_size
        self.experts_start_idx = self.ep_rank * self.num_local_experts
        self.hidden_size = moe.hidden_dim
        self.intermediate_size = moe.intermediate_size
        self._slot = -1
        self._runtime: _K3MegaMoERuntime | None = None

    @property
    def supports_eplb(self) -> bool:
        return False

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # The runner passes the TP-sliced sizes; MegaMoE holds whole experts.
        n, h, i = self.num_local_experts, self.hidden_size, self.intermediate_size
        layer.num_experts = n
        layer.params_dtype = params_dtype

        def make(name: str, rows: int, cols: int, loader) -> None:
            param = torch.nn.Parameter(
                torch.zeros(n, rows, cols, dtype=torch.uint8), requires_grad=False
            )
            layer.register_parameter(name, param)
            set_weight_attrs(param, {"weight_loader": loader})

        scale_loader = Mxfp4MoEMethod.get_scale_weight_loader(self.weight_loader)
        make("w13_weight", 2 * i, h // 2, self.weight_loader)
        make("w13_weight_scale", 2 * i, h // 32, scale_loader)
        make("w2_weight", h, i // 2, self.weight_loader)
        make("w2_weight_scale", h, i // 32, scale_loader)

    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        local = expert_id - self.experts_start_idx
        if not 0 <= local < self.num_local_experts:
            return False if return_success else None
        dst = param.data[local]
        if shard_id in ("w1", "w3"):
            # w13 is [gate; up]; the gate_up shuffle expects exactly this.
            offset = 0 if shard_id == "w1" else self.intermediate_size
            dst = dst.narrow(0, offset, self.intermediate_size)
        elif shard_id != "w2":
            raise ValueError(f"Unsupported expert shard id: {shard_id}")
        dst.copy_(loaded_weight.view(torch.uint8))
        return True if return_success else None

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return None

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        if self._runtime is not None:
            return
        from vllm.model_executor.models.utils import extract_layer_index

        n, h, i = self.num_local_experts, self.hidden_size, self.intermediate_size
        # Same layout as DeepseekV4AiterMegaMoEExperts / SGLang's
        # build_mega_moe_experts_weights.
        for name, cols, gate_up in (
            ("w13_weight", None, True),
            ("w13_weight_scale", h // 32, True),
            ("w2_weight", None, False),
            ("w2_weight_scale", i // 32, False),
        ):
            param = getattr(layer, name)
            if cols is None:
                data = rocm_aiter_ops.shuffle_weight_a16w4(param.data, 16, gate_up)
            else:
                data = rocm_aiter_ops.shuffle_scale_a16w4(
                    param.data.view(-1, cols), n, gate_up
                )
            param.data = data.contiguous().view(torch.uint8).view(n, -1)
        self._slot = extract_layer_index(layer.layer_name)
        self._runtime = _K3MegaMoERuntime.get(self, layer)
        # Eager bind: the small-input path builds each layer's dispatch table
        # on first use, which must not happen under graph capture.
        self._runtime.bind(layer, self._slot)

    def run_rows(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_valid: int,
    ) -> torch.Tensor:
        """Finished routed latent rows for this rank's rows ``x`` [R, latent].

        Every rank must call this with the same R. Rows at or past
        ``num_valid`` are padding: they are not dispatched and come back as
        zeros. topk_weights must already hold the routed scaling.
        """
        assert self._runtime is not None, "MegaMoE was not built"
        rows = x.shape[0]
        ids = topk_ids.to(torch.int32)
        if num_valid < rows:
            ids = ids.clone() if ids is topk_ids else ids
            ids[num_valid:] = -1
        return self._runtime.forward(
            layer,
            self._slot,
            x.contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            ids.contiguous(),
            has_invalid=num_valid < rows,
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        """TP path: x [T, latent] is replicated on every rank. Rank r runs rows
        [r R, (r+1) R) (R = ceil(T / TP)) and returns them in a zero [T, latent]
        tensor, which the runner's latent all-reduce completes."""
        assert x.dtype == torch.bfloat16, x.dtype
        T, L = x.shape
        out = x.new_zeros(T, L)
        if T == 0:
            return out
        R = cdiv(T, self.ep_size)
        start = self.ep_rank * R
        valid = max(0, min(R, T - start))
        if valid == R:
            xs, ws, ids = (t[start : start + R] for t in (x, topk_weights, topk_ids))
        else:
            xs = x.new_zeros(R, L)
            ws = topk_weights.new_zeros(R, topk_weights.shape[1])
            ids = topk_ids.new_full((R, topk_ids.shape[1]), -1)
            if valid:
                xs[:valid] = x[start : start + valid]
                ws[:valid] = topk_weights[start : start + valid]
                ids[:valid] = topk_ids[start : start + valid]
        rows = self.run_rows(layer, xs, ws, ids, valid)
        if valid:
            out[start : start + valid] = rows[:valid]
        return out


class K3MegaMoERoutedExperts(RoutedExperts):
    """RoutedExperts whose weights and kernel are K3AiterMegaMoEMethod's."""

    def _get_quant_method(self, prefix, quant_config, moe_config):
        return K3AiterMegaMoEMethod(moe_config)


def mega_moe_method(runner) -> K3AiterMegaMoEMethod | None:
    """The layer's MegaMoE method when its routed experts run on MegaMoE."""
    method = getattr(runner.routed_experts, "quant_method", None)
    return method if isinstance(method, K3AiterMegaMoEMethod) else None
