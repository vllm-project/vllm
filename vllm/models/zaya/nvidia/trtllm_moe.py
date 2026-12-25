# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer TRTLLM-Gen MXFP8 routed MoE experts for ZAYA (Blackwell SM100),
with zero-copy input/routing staging from the post-attention norm and router
tail."""

import importlib.util
import os
from dataclasses import dataclass

import torch
from torch import nn
from transformers.models.zaya.configuration_zaya import ZayaConfig

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.flashinfer import is_flashinfer_autotuning

from . import megamoe as _megamoe  # noqa: F401 - registers torch.ops.vllm.zaya_megamoe
from .common import _PDL
from .routing import _precomputed_routing

logger = init_logger(__name__)

_TRTLLM_MOE_WS_BYTES = 256 << 20
_TRTLLM_MOE_WS: dict[torch.device, torch.Tensor] = {}
_TRTLLM_MOE_STAGING: dict[tuple[torch.device, int], "_StagingBuffers"] = {}
_CUSTOM_ROUTING_POOLS: dict[
    tuple[torch.device, int, int, int], "_CustomRoutingPool | None"
] = {}
# Pending unfinalized top-1 MoE outputs keyed by the placeholder tensor's
# data_ptr, consumed immediately by the following post-MLP ScaledResRMSNorm.
_PENDING_MOE_FINALIZE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


_CUSTOM_ROUTING_MIN_TOKENS = 16
_CUSTOM_ROUTING_MAX_TOKENS = 4096
_HAS_CUTEDSL_MOE_ROUTING = (
    current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and importlib.util.find_spec("cutlass") is not None
    and importlib.util.find_spec("cutlass.cute") is not None
)


class _CustomRoutingPool:
    """Shared per-device CuTeDSL routing metadata + FlashInfer MXFP8 DA pool."""

    def __init__(
        self,
        device: torch.device,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        da_op,
    ):
        from flashinfer.fused_moe import core
        from flashinfer.tllm_enums import (
            ActivationType,
            DtypeTrtllmGen,
            Fp8QuantizationType,
            WeightLayout,
        )

        from .cutedsl_moe_routing import (
            compile_moe_meta_block,
            compile_moe_meta_cluster,
            compile_moe_meta_warp,
            ensure_moe_meta_buffers,
        )

        self.device = device
        self.hidden_size = hidden_size
        self.meta_bufs = ensure_moe_meta_buffers(device)
        common_kwargs = dict(
            top_k=1,
            num_local_experts=num_experts,
            dtype_act=DtypeTrtllmGen.MxE4m3,
            dtype_weights=DtypeTrtllmGen.MxE4m3,
            fp8_quantization_type=Fp8QuantizationType.MxFp8,
            hidden_size=hidden_size,
            hidden_size_output=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=ActivationType.Swiglu.value,
            weight_layout=WeightLayout.MajorK,
            use_shuffled_weight=True,
            num_experts=num_experts,
            num_fused_shared_experts=0,
        )
        self.runner = core.TrtllmMoERunner(da_op, **common_kwargs)
        self.stock_runner = core.TrtllmMoERunner(
            core.get_trtllm_moe_sm100_module().moe_op, **common_kwargs
        )
        self.out_ph: dict[int, torch.Tensor] = {}
        self.tuning_configs: dict[tuple[int, int], object] = {}
        self.body_ws: dict[tuple[int, int, int], list[torch.Tensor]] = {}
        # Pre-compile all three CuTeDSL metadata kernels eagerly outside capture.
        compile_moe_meta_warp(use_pdl=_PDL)
        compile_moe_meta_block(use_pdl=_PDL)
        compile_moe_meta_cluster(use_pdl=_PDL)


def _get_custom_routing_pool(
    device: torch.device,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
) -> _CustomRoutingPool | None:
    if not _HAS_CUTEDSL_MOE_ROUTING or num_experts != 16:
        return None
    key = (device, num_experts, hidden_size, intermediate_size)
    if key in _CUSTOM_ROUTING_POOLS:
        return _CUSTOM_ROUTING_POOLS[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    from .cutedsl_moe_routing import get_mxfp8_da_moe_op

    da_op = get_mxfp8_da_moe_op()
    if da_op is None:
        _CUSTOM_ROUTING_POOLS[key] = None
        return None
    pool = _CustomRoutingPool(
        device, num_experts, hidden_size, intermediate_size, da_op
    )
    _CUSTOM_ROUTING_POOLS[key] = pool
    return pool


DEFAULT_MIN_TOKENS = 1
DEFAULT_MAX_TOKENS = 4096


def pop_pending_moe_finalize(
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return `(gemm2_permuted, perm_idx, topk_weights)` if `hidden_states` is
    a placeholder from a deferred `do_finalize=False` TRTLLM-MXFP8 MoE call."""
    if not _PENDING_MOE_FINALIZE:
        return None
    return _PENDING_MOE_FINALIZE.pop(hidden_states.data_ptr(), None)


@dataclass(frozen=True)
class TrtllmMxFp8StagedInputs:
    """Views into the shared MXFP8 staging buffers for one MoE launch.

    Matches the attribute contract of `MegaMoEStagedInputs` consumed by
    `norm._scaled_residual_rms_norm` and `router._router_tail_kernel`:
    - `x`: `[M, H]` float8_e4m3fn
    - `x_sf`: `[M, H // 128]` int32 (packed 4x uint8 E8M0 scales; `.view(uint8)`
      is `[M, H // 32]` row-major uint8 for FlashInfer `MxFp8`)
    - `topk_idx`: `[M]` int32 (`pad_expert_id=num_experts` on skip and padding rows)
    - `topk_weights`: `[M]` bfloat16 (`0.0` on skip and padding rows)
    """

    x: torch.Tensor
    x_sf: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    is_padding: torch.Tensor | None
    pad_expert_id: int = 0


class _StagingBuffers:
    def __init__(self, max_tokens: int, hidden_size: int, device: torch.device):
        self.max_tokens = max_tokens
        self.x = torch.empty(
            (max_tokens, hidden_size),
            dtype=current_platform.fp8_dtype(),
            device=device,
        )
        self.x_sf = torch.empty(
            (max_tokens, hidden_size // 128), dtype=torch.int32, device=device
        )
        self.topk_idx = torch.empty((max_tokens,), dtype=torch.int32, device=device)
        self.topk_weights = torch.empty(
            (max_tokens,), dtype=torch.bfloat16, device=device
        )


def _ensure_moe_workspace(device: torch.device) -> torch.Tensor:
    ws = _TRTLLM_MOE_WS.get(device)
    if ws is None:
        ws = _TRTLLM_MOE_WS[device] = torch.zeros(
            _TRTLLM_MOE_WS_BYTES, dtype=torch.uint8, device=device
        )
    return ws


def _ensure_staging_buffers(
    device: torch.device, max_tokens: int, hidden_size: int
) -> _StagingBuffers:
    key = (device, hidden_size)
    buf = _TRTLLM_MOE_STAGING.get(key)
    if buf is None or buf.max_tokens < max_tokens:
        buf = _TRTLLM_MOE_STAGING[key] = _StagingBuffers(
            max_tokens, hidden_size, device
        )
    return buf


def _resolve_config(vllm_config: VllmConfig) -> tuple[bool, int, int]:
    extra = vllm_config.additional_config
    extra = extra if isinstance(extra, dict) else {}
    enabled = vllm_config.kernel_config.moe_backend == "flashinfer_trtllm"
    min_tokens = int(
        extra.get(
            "zaya_trtllm_mxfp8_min_tokens",
            os.environ.get("ZAYA_TRTLLM_MXFP8_MIN_TOKENS", str(DEFAULT_MIN_TOKENS)),
        )
    )
    max_tokens = int(
        extra.get(
            "zaya_trtllm_mxfp8_max_tokens",
            os.environ.get("ZAYA_TRTLLM_MXFP8_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)),
        )
    )
    return enabled, max(min_tokens, 1), max(max_tokens, min_tokens)


class ZayaTrtllmMxFp8MoE(nn.Module):
    """Top-1 SiLU experts via FlashInfer `trtllm_fp8_block_scale_routed_moe`
    (`Fp8QuantizationType.MxFp8`, `enable_pdl=_PDL`) on Blackwell SM100.

    Implements the same staging / weight-loading protocol as `ZayaMegaMoE` so
    `norm._scaled_residual_rms_norm` and `router._router_tail_kernel` populate
    its MXFP8 activations and `(topk_idx, topk_weights)` in place with zero
    extra prepare kernels.
    """

    @staticmethod
    def enabled(config: ZayaConfig, vllm_config: VllmConfig) -> bool:
        from vllm import envs
        from vllm.distributed import (
            get_ep_group,
            get_tensor_model_parallel_world_size,
        )

        on, _, _ = _resolve_config(vllm_config)
        if not on:
            return False
        return (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
            and importlib.util.find_spec("flashinfer") is not None
            and vllm_config.model_config.dtype == torch.bfloat16
            and config.num_experts_per_tok == 1
            and config.num_experts % 4 == 0
            and config.hidden_size % 128 == 0
            and config.moe_intermediate_size % 128 == 0
            and not vllm_config.parallel_config.use_sequence_parallel_moe
            and get_tensor_model_parallel_world_size() == 1
            and get_ep_group().world_size == 1
            and not envs.VLLM_BATCH_INVARIANT
        )

    def __init__(
        self,
        config: ZayaConfig,
        vllm_config: VllmConfig,
        fallback: nn.Module,
        prefix: str,
    ):
        super().__init__()
        _, min_tokens, max_tokens = _resolve_config(vllm_config)
        self.num_experts = config.num_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        extra = vllm_config.additional_config
        extra = extra if isinstance(extra, dict) else {}
        if "zaya_trtllm_mxfp8_fuse_finalize" in extra:
            self.fuse_finalize = bool(extra["zaya_trtllm_mxfp8_fuse_finalize"])
        else:
            self.fuse_finalize = (
                os.environ.get("ZAYA_TRTLLM_MXFP8_FUSE_FINALIZE", "1") == "1"
            )
        self._fallback = (fallback,)
        self.stage_inputs = False

        fp8_dtype = current_platform.fp8_dtype()
        # Stored as W31 = [up (w3), gate (w1)] before MXFP8 shuffle.
        self.w31_weight = nn.Parameter(
            torch.empty(
                self.num_experts,
                2 * self.intermediate_size,
                self.hidden_size,
                dtype=fp8_dtype,
            ),
            requires_grad=False,
        )
        self.w31_weight_scale = nn.Parameter(
            torch.empty(
                self.num_experts,
                2 * self.intermediate_size,
                self.hidden_size // 32,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.hidden_size,
                self.intermediate_size,
                dtype=fp8_dtype,
            ),
            requires_grad=False,
        )
        self.w2_weight_scale = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.hidden_size,
                self.intermediate_size // 32,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        self._finalized = False

        if self.w31_weight.is_cuda:
            _ensure_moe_workspace(self.w31_weight.device)
            _ensure_staging_buffers(
                self.w31_weight.device, self.max_tokens, self.hidden_size
            )

        self.layer_name = f"{prefix}.dispatch"
        static = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static[self.layer_name] = self
        logger.info_once(
            "ZAYA: FlashInfer TRTLLM-MXFP8 MoE enabled (rows %d..%d, PDL=%s, "
            "fuse_finalize=%s)",
            self.min_tokens,
            self.max_tokens,
            _PDL,
            self.fuse_finalize,
        )

    def load_bf16_experts(self, weight: torch.Tensor, shard_id: str) -> list[str]:
        """Quantize one stacked checkpoint shard (`[E, rows, cols]`) to MXFP8.
        FlashInfer MXFP8 expects W31 = [up (w3), gate (w1)] prior to shuffle."""
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            _mxfp8_e4m3_quantize_torch,
        )

        if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(
                "ZAYA TRTLLM-MXFP8 MoE quantizes its MXFP8 experts from the BF16 "
                f"checkpoint, not from {weight.dtype}"
            )
        self._finalized = False
        device = self.w31_weight.device
        if shard_id == "w2":
            for e, ew in enumerate(weight):
                q, s = _mxfp8_e4m3_quantize_torch(ew.to(device))
                self.w2_weight.data[e].copy_(q)
                self.w2_weight_scale.data[e].copy_(s.view(torch.uint8))
            return ["w2_weight", "w2_weight_scale"]
        if shard_id not in ("w1", "w3"):
            raise ValueError(f"Unexpected shard_id for ZAYA MoE: {shard_id}")
        # W31 layout: w3 (up) in [0:I], w1 (gate) in [I:2*I]
        row_lo = 0 if shard_id == "w3" else self.intermediate_size
        row_hi = row_lo + self.intermediate_size
        for e, ew in enumerate(weight):
            q, s = _mxfp8_e4m3_quantize_torch(ew.to(device))
            self.w31_weight.data[e, row_lo:row_hi].copy_(q)
            self.w31_weight_scale.data[e, row_lo:row_hi].copy_(s.view(torch.uint8))
        return ["w31_weight", "w31_weight_scale"]

    def finalize_weights(self) -> None:
        """Apply FlashInfer's MXFP8 weight and scale shuffles in place once all
        shards are loaded."""
        if self._finalized:
            return
        import vllm.model_executor.layers.fused_moe  # noqa: F401
        from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
            _shuffle_mxfp8_moe_weights,
        )

        w31_shuf, w2_shuf, w31_s_shuf, w2_s_shuf = _shuffle_mxfp8_moe_weights(
            self.w31_weight.data,
            self.w2_weight.data,
            self.w31_weight_scale.data,
            self.w2_weight_scale.data,
            is_gated=True,
        )
        self.w31_weight.data.copy_(w31_shuf)
        self.w2_weight.data.copy_(w2_shuf)
        self.w31_weight_scale.data.copy_(w31_s_shuf)
        self.w2_weight_scale.data.copy_(w2_s_shuf)
        self._finalized = True

    def prefetch_weights(self, num_tokens: int):
        return None

    def staged_inputs(self, num_tokens: int) -> TrtllmMxFp8StagedInputs | None:
        if not self.stage_inputs or not (
            self.min_tokens <= num_tokens <= self.max_tokens
        ):
            return None
        buf = _ensure_staging_buffers(
            self.w31_weight.device, self.max_tokens, self.hidden_size
        )
        is_padding = get_forward_context().is_padding
        if is_padding is not None:
            is_padding = is_padding[:num_tokens]
        return TrtllmMxFp8StagedInputs(
            x=buf.x[:num_tokens],
            x_sf=buf.x_sf[:num_tokens],
            topk_idx=buf.topk_idx[:num_tokens],
            topk_weights=buf.topk_weights[:num_tokens],
            is_padding=is_padding,
            pad_expert_id=self.num_experts,
        )

    def forward(self, hidden_states: torch.Tensor, routing: torch.Tensor):
        return torch.ops.vllm.zaya_megamoe(hidden_states, routing, self.layer_name)

    def _invoke_trtllm_moe(
        self,
        x_q: torch.Tensor,
        x_sf_u8: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        do_finalize: bool,
        out: torch.Tensor | None = None,
        workspace_buffer: torch.Tensor | None = None,
    ):
        from flashinfer.fused_moe import (
            Fp8QuantizationType,
            WeightLayout,
            trtllm_fp8_block_scale_routed_moe,
        )

        return trtllm_fp8_block_scale_routed_moe(
            topk_ids=(topk_ids, topk_weights),
            routing_bias=None,
            hidden_states=x_q,
            hidden_states_scale=x_sf_u8,
            gemm1_weights=self.w31_weight,
            gemm1_weights_scale=self.w31_weight_scale,
            gemm2_weights=self.w2_weight,
            gemm2_weights_scale=self.w2_weight_scale,
            num_experts=self.num_experts,
            top_k=1,
            n_group=None,
            topk_group=None,
            intermediate_size=self.intermediate_size,
            local_expert_offset=0,
            local_num_experts=self.num_experts,
            routed_scaling_factor=None,
            routing_method_type=1,
            use_shuffled_weight=True,
            weight_layout=WeightLayout.MajorK,
            enable_pdl=_PDL,
            tune_max_num_tokens=self.max_tokens,
            fp8_quantization_type=Fp8QuantizationType.MxFp8,
            do_finalize=do_finalize,
            output=out,
            workspace_buffer=workspace_buffer,
        )

    def _run_autotune_pass(self, hidden_states: torch.Tensor) -> None:
        """Run FlashInfer MoE autotuning with balanced round-robin routing so
        each token bucket reflects real multi-expert load rather than collapsed
        dummy-run router outputs."""
        if not self._finalized:
            self.finalize_weights()
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            _mxfp8_e4m3_quantize_torch,
        )

        tune_n = min(hidden_states.shape[0], self.max_tokens)
        hs_t = hidden_states[:tune_n]
        x_q, x_sf = _mxfp8_e4m3_quantize_torch(hs_t)
        topk_ids = (
            torch.arange(tune_n, dtype=torch.int32, device=hs_t.device)
            % self.num_experts
        ).unsqueeze(1)
        topk_weights = torch.ones((tune_n, 1), dtype=torch.bfloat16, device=hs_t.device)
        if self.fuse_finalize:
            self._invoke_trtllm_moe(
                x_q,
                x_sf.view(torch.uint8),
                topk_ids,
                topk_weights,
                do_finalize=False,
            )
        else:
            ws = _ensure_moe_workspace(hs_t.device)
            self._invoke_trtllm_moe(
                x_q,
                x_sf.view(torch.uint8),
                topk_ids,
                topk_weights,
                do_finalize=True,
                out=torch.empty_like(hs_t),
                workspace_buffer=ws,
            )

    def _try_invoke_custom_routing(
        self,
        x_q: torch.Tensor,
        x_sf_u8: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        from .cutedsl_moe_routing import (
            BLOCK_MAX_TOKENS,
            build_da_routing_metadata,
            cutedsl_build_moe_routing_meta,
        )

        num_tokens = x_q.shape[0]
        if not (
            _CUSTOM_ROUTING_MIN_TOKENS
            <= num_tokens
            <= min(BLOCK_MAX_TOKENS, _CUSTOM_ROUTING_MAX_TOKENS)
        ):
            return None
        pool = _get_custom_routing_pool(
            x_q.device, self.num_experts, self.hidden_size, self.intermediate_size
        )
        if pool is None:
            return None

        from flashinfer.autotuner import AutoTuner
        from flashinfer.fused_moe import core
        from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
        from flashinfer.tllm_enums import RoutingInputMode, WeightLayout

        capturing = torch.cuda.is_current_stream_capturing()
        out_ph = pool.out_ph.get(num_tokens)
        if out_ph is None:
            if capturing:
                return None
            out_ph = core._alloc_trtllm_moe_output(
                num_tokens, self.hidden_size, False, x_q.device
            )
            pool.out_ph[num_tokens] = out_ph

        moe_inputs = MoeRunnerInputs(
            output=out_ph,
            routing_logits=None,
            topk_ids=topk_ids,
            expert_weights=topk_weights,
            hidden_states=x_q,
            hidden_states_scale=x_sf_u8,
            gemm1_lora_delta=None,
            per_token_scale=None,
        )
        flat = moe_inputs.to_list()
        r_kwargs = {
            "workspace_buffer": None,
            "routing_input_mode": int(RoutingInputMode.UnpackedPrecomputed),
            "routing_bias": None,
            "gemm1_weights": self.w31_weight,
            "gemm1_weights_scale": self.w31_weight_scale,
            "gemm1_bias": None,
            "gemm1_alpha": None,
            "gemm1_beta": None,
            "gemm1_clamp_limit": None,
            "gemm2_weights": self.w2_weight,
            "gemm2_weights_scale": self.w2_weight_scale,
            "gemm2_bias": None,
            "num_experts": self.num_experts,
            "n_group": None,
            "topk_group": None,
            "local_expert_offset": 0,
            "local_num_experts": self.num_experts,
            "routed_scaling_factor": None,
            "routing_method_type": 1,
            "use_shuffled_weight": True,
            "weight_layout": WeightLayout.MajorK,
            "do_finalize": False,
            "enable_pdl": _PDL,
            "num_fused_shared_experts": 0,
            "norm_topk_prob": True,
            "routing_replay_out": None,
            "valid_hidden_size": None,
            "valid_intermediate_size": None,
        }

        tc_key = (num_tokens, self.max_tokens)
        tc = pool.tuning_configs.get(tc_key)
        if tc is None:
            tc = pool.stock_runner._make_tuning_config(
                moe_inputs,
                tune_max_num_tokens=self.max_tokens,
                routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
                use_cuda_graph=True,
                use_cold_l2_cache=True,
            )
            pool.tuning_configs[tc_key] = tc

        _, best_tac = AutoTuner.get().choose_one(
            "flashinfer::trtllm_fp8_block_scale_moe",
            [pool.stock_runner],
            tc,
            flat,
            **r_kwargs,
        )
        if best_tac == -1:
            return None
        tactic = list(best_tac)
        tile_n = int(tactic[0])
        da_meta = build_da_routing_metadata(
            pool.meta_bufs, num_tokens, tile_n, topk_weights
        )
        ws_key = (num_tokens, tile_n, int(tactic[1]))
        ws_fields = pool.body_ws.get(ws_key)
        if ws_fields is None:
            if capturing:
                return None
            raw_ws = pool.runner.forward(
                flat,
                tactic=tactic,
                do_preparation=True,
                da_routing_metadata=da_meta,
                **r_kwargs,
            )
            ws_fields = [core._torch_view_of_ffi_tensor(f) for f in raw_ws]
            pool.body_ws[ws_key] = ws_fields

        cutedsl_build_moe_routing_meta(
            topk_ids.reshape(-1),
            pool.meta_bufs.meta,
            num_tokens,
            tile_n,
            use_pdl=_PDL,
        )
        out_ffi = pool.runner.forward(
            flat,
            tactic=tactic,
            da_routing_metadata=da_meta,
            da_body_workspace=ws_fields,
            **r_kwargs,
        )
        gemm2_out, fin_weights, perm_idx = (
            core._torch_view_of_ffi_tensor(t) for t in out_ffi
        )
        return gemm2_out, fin_weights, perm_idx

    def dispatch(
        self, hidden_states: torch.Tensor, routing: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        autotuning = is_flashinfer_autotuning()
        if not (self.min_tokens <= num_tokens <= self.max_tokens):
            if autotuning and num_tokens > self.max_tokens:
                self._run_autotune_pass(hidden_states)
            return self._fallback[0](hidden_states, routing)
        if not self._finalized:
            self.finalize_weights()

        if autotuning:
            self._run_autotune_pass(hidden_states)

        staged = self.staged_inputs(num_tokens)
        if staged is not None:
            x_q = staged.x
            x_sf_u8 = staged.x_sf.view(torch.uint8)
            topk_ids = staged.topk_idx.unsqueeze(1)
            topk_weights = staged.topk_weights.unsqueeze(1)
        else:
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                _mxfp8_e4m3_quantize_torch,
            )

            x_q, x_sf = _mxfp8_e4m3_quantize_torch(hidden_states)
            x_sf_u8 = x_sf.view(torch.uint8)
            weights, ids = _precomputed_routing(hidden_states, routing, 1, False)
            topk_weights = weights.to(torch.bfloat16)
            topk_ids = torch.where(
                topk_weights == 0, self.num_experts, ids.to(torch.int32)
            )

        if self.fuse_finalize and staged is not None:
            res = None
            if not autotuning:
                res = self._try_invoke_custom_routing(
                    x_q, x_sf_u8, topk_ids, topk_weights
                )
            if res is None:
                res = self._invoke_trtllm_moe(
                    x_q,
                    x_sf_u8,
                    topk_ids,
                    topk_weights,
                    do_finalize=False,
                )
            gemm2_out, fin_weights, perm_idx = res
            placeholder = torch.empty_like(hidden_states)
            _PENDING_MOE_FINALIZE.clear()
            _PENDING_MOE_FINALIZE[placeholder.data_ptr()] = (
                gemm2_out,
                perm_idx,
                fin_weights.reshape(-1),
            )
            return placeholder

        ws = _ensure_moe_workspace(hidden_states.device)
        out = torch.empty_like(hidden_states)
        self._invoke_trtllm_moe(
            x_q,
            x_sf_u8,
            topk_ids,
            topk_weights,
            do_finalize=True,
            out=out,
            workspace_buffer=ws,
        )
        return out
