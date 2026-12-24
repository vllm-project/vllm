# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA's small-M NVFP4 MoE engine (CuTe DSL kernels in `sm103/`) for
GLM-5.4's NVFP4 routed experts at TP8 steps of 1-16 rows.

One router GEMM (the layer's gate), the engine's top-8 routing, one engine
launch for the routed experts and the BF16 shared expert (groups of up to 4
rows), and its finalize: the layer's un-reduced output, which the next
boundary all-reduces like the stock MoE output; into a fused Lamport boundary
the finalize is left to the boundary's publish (`MoEPartials`). The engine
reads the routed FC1 weights in place (FlashInfer TRT-LLM NVFP4 layout,
checked byte for byte by its layout self-test against vLLM's processing), and
by default FC2 too (processed w2 and its block scales), so only a BF16
shared-expert pack is derived at load (about 9 MB per layer per rank). With
`additional_config["glm_loop_small_m_moe_fc2_inplace"] = false` it reads FC2
from compact records derived at load instead (+226 MB per layer per rank,
1-3% faster per MoE layer at 8-16 rows).

Decode option `glm_loop_small_m_moe` (on by default, `config.decode_opt`).
"""

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE

logger = init_logger(__name__)

EXPERTS, TOP_K, HIDDEN, INTER = 256, 8, 6144, 256
MAX_ROWS = 16
# Default rows when the persistent NVFP4 MoE GEMMs (`ll_moe_nvfp4`) are on:
# above these rows they are faster than the engine in the TP8 decode step.
LL_HANDOFF_ROWS = 8
# Rows the engine is dispatched at (`config.max_rows("small_m_moe")`).
DISPATCH_ROWS: list[int] = [MAX_ROWS]

# Shared by every MoE layer of the process: compiled units, engine and scratch.
_engine: list[Any] = [None]
_checked: list[bool] = [False]
# Finalized (plain) MoE outputs take the Lamport boundary (set with the engine).
LAMPORT_PLAIN: list[bool] = [False]
# The router gate that loads its weights before its PDL wait and lets its
# dependents (the routing, then the engine, which read the step only after
# their own waits) launch at entry: `router_gate`, the same logits bit for
# bit, up to its `MAX_TOKENS` rows (decode option `glm_loop_pdl_audit`).
EARLY_GATE: list[bool] = [False]
# FC2 read in place from the processed w2 (no records); set by `enabled`.
FC2_INPLACE: list[bool] = [True]


def enabled(vllm_config) -> bool:
    """Whether the engine is on; also records its FC2 form (`FC2_INPLACE`) from
    `additional_config["glm_loop_small_m_moe_fc2_inplace"]` (default on)."""
    extra = vllm_config.additional_config
    extra = extra if isinstance(extra, dict) else {}
    FC2_INPLACE[0] = bool(extra.get("glm_loop_small_m_moe_fc2_inplace", True))
    from .config import decode_opt, max_rows

    caps = extra.get("glm_loop_max_rows") or {}
    default = (
        LL_HANDOFF_ROWS
        if decode_opt(vllm_config, "glm_loop_moe_ll_nvfp4")
        and "small_m_moe" not in caps
        else MAX_ROWS
    )
    DISPATCH_ROWS[0] = max_rows(vllm_config, "small_m_moe", default)
    return bool(decode_opt(vllm_config, "glm_loop_small_m_moe"))


def _split(rows: int) -> tuple[int, ...]:
    return (4,) * (rows // 4) + ((rows % 4,) if rows % 4 else ())


def _process_like_vllm(gate, up, gate_sf, up_sf, w2, w2_sf):
    """The TRT-LLM NVFP4 processing vLLM runs, on a synthetic layer ([w3, w1] order)."""
    from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
        prepare_static_weights_for_trtllm_fp4_moe,
    )

    f8 = torch.float8_e4m3fn
    w13, s13, w2p, s2 = prepare_static_weights_for_trtllm_fp4_moe(
        torch.cat([up, gate], dim=1).contiguous(),
        w2.contiguous(),
        torch.cat([up_sf, gate_sf], dim=1).view(f8).contiguous(),
        w2_sf.view(f8).contiguous(),
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        num_experts=gate.shape[0],
        is_gated_activation=True,
    )
    return w13, s13, w2p, s2


def _dequant_linear(linear: torch.nn.Module, k: int, device) -> torch.Tensor:
    """The linear's weight [n, k] in BF16, exactly: the MXFP8 weights times an
    identity input (each output is one weight times 1.0)."""
    eye = torch.eye(k, dtype=torch.bfloat16, device=device)
    out = linear(eye)
    out = out[0] if isinstance(out, tuple) else out
    return out.t().contiguous()


def _input_scales(qc) -> tuple[float, float] | None:
    """The FC1 and FC2 input global scales, one each for all experts (else
    None); the engine takes them as kernel arguments."""
    a1, a2 = qc.a1_gscale, qc.a2_gscale
    if (
        a1 is None
        or a2 is None
        or not (torch.all(a1 == a1.flatten()[0]) and torch.all(a2 == a2.flatten()[0]))
    ):
        return None
    return float(a1.flatten()[0]), float(a2.flatten()[0])


def _shared_pack(shared, device) -> torch.Tensor:
    """The engine's pack of the shared expert's current weights."""
    from .sm103.moe import weights as W

    gate_up = _dequant_linear(shared.gate_up_proj, HIDDEN, device)
    down = _dequant_linear(shared.down_proj, INTER, device)
    return W.shared_pack(gate_up, down)


def _fc2_views(routed, qc) -> tuple[torch.Tensor, torch.Tensor]:
    """Views (never copies) of the processed w2 and its scales: the in-place
    FC2 reads these very tensors."""
    w2 = routed.w2_weight.data.view(torch.uint8).view(EXPERTS, HIDDEN, INTER // 2)
    return w2, qc.w2_scale.data.view(torch.uint8).view(EXPERTS, -1)


def _addresses(routed, qc) -> tuple[int, ...]:
    """What the engine reads in place (captured graphs keep these addresses)."""
    return tuple(
        t.data_ptr()
        for t in (
            routed.w13_weight,
            qc.w1_scale,
            routed.w2_weight,
            qc.w2_scale,
            routed.e_score_correction_bias,
        )
    )


def _get_engine(device):
    if _engine[0] is None:
        import cutlass.cute as cute

        from .sm103 import cutlass_supported
        from .sm103.moe import api

        ok, why = cutlass_supported()
        if not ok:
            raise RuntimeError(f"GLM Loop small-M MoE: {why}")
        inplace = FC2_INPLACE[0]
        fn = {}
        for name, (kernel, args) in api.compile_specs(
            shared=True, fc2_inplace=inplace
        ).items():
            fn[name] = cute.compile(kernel, *args)
        nclusters = api.default_clusters(device)
        _engine[0] = (
            api,
            fn,
            api.SmallMMoe(fn, nclusters, device, shared=True, fc2_inplace=inplace),
        )
        logger.info(
            "GLM Loop small-M MoE: small-M NVFP4 engine compiled (%d clusters, FC2 %s)",
            nclusters,
            "in place" if inplace else "records",
        )
    return _engine[0]


class SmallMMoePlan:
    def __init__(self, moe: DeepseekV2MoE, layer_tensors, routed, fused):
        self.moe, self.lt, self.routed, self.fused = moe, layer_tensors, routed, fused
        self.api, self.fn, self.engine = _get_engine(layer_tensors.w13.device)
        dev = layer_tensors.w13.device
        self.ids = torch.empty(MAX_ROWS, TOP_K, dtype=torch.int32, device=dev)
        self.weights = torch.empty(MAX_ROWS, TOP_K, dtype=torch.float32, device=dev)
        self.bias = routed.e_score_correction_bias
        self.scale = float(routed.routed_scaling_factor)
        self.addresses = _addresses(routed, fused.quant_config)
        self.early_gate = False
        if EARLY_GATE[0]:
            from ..ops import router_gate

            gate = moe.gate
            probe = torch.empty(
                1, gate.weight.shape[1], dtype=torch.bfloat16, device=dev
            )
            if router_gate.supported(gate, probe):
                router_gate.warmup(gate)  # compiled before any capture
                self.early_gate = True
                logger.info_once("GLM Loop small-M MoE: early-launch router gate")

    @staticmethod
    def covers(tokens: int) -> bool:
        return 1 <= tokens <= DISPATCH_ROWS[0]

    @staticmethod
    def build(moe: DeepseekV2MoE) -> "SmallMMoePlan | None":
        from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
            TrtLlmNvFp4ExpertsMonolithic,
        )

        routed = moe.experts.routed_experts
        impl = getattr(getattr(routed.quant_method, "moe_kernel", None), "impl", None)
        fused = getattr(impl, "fused_experts", None)
        shared = moe.shared_experts

        def no(why: str) -> "SmallMMoePlan | None":
            logger.info_once("GLM Loop small-M MoE: not used: %s", why)
            return None

        if not isinstance(fused, TrtLlmNvFp4ExpertsMonolithic):
            return no(f"routed experts are {type(fused).__name__}")
        if shared is None or moe.is_sequence_parallel or moe.experts.gate is None:
            return no("needs a shared expert, no SP")
        if (
            routed.global_num_experts != EXPERTS
            or fused.local_num_experts != EXPERTS
            or routed.expert_map is not None
            or fused.topk != TOP_K
            or fused.intermediate_size_per_partition != INTER
            or routed.activation != MoEActivation.SILU
            or fused.routing_method_type != RoutingMethodType.DeepSeekV3
            or (routed.num_expert_group or 1) != 1
            or fused.gemm1_alpha is not None
            or fused.gemm1_beta is not None
            or fused.gemm1_clamp_limit is not None
            or fused.expects_unquantized_inputs
            or routed.apply_router_weight_on_input
            or routed.e_score_correction_bias is None
        ):
            return no("needs TP8 shapes (256 experts x inter 256, top-8, SiLU)")
        # The engine routes itself (`route`: sigmoid + FP32 bias, top-8, weights
        # renormalized and scaled by the experts' routed_scaling_factor) and
        # returns the layer's output: the runner must not scale it again.
        if (
            not routed.renormalize
            or moe.experts.routed_scaling_factor != 1.0
            or routed.e_score_correction_bias.dtype != torch.float32
        ):
            return no(
                "needs renormalized top-8 weights scaled in the router and an FP32 "
                "correction bias"
            )
        qc = fused.quant_config
        assert qc is not None
        scales = _input_scales(qc)
        if scales is None:
            return no("needs one FC1 and one FC2 input scale for all experts")
        dev = routed.w13_weight.device
        from .sm103.moe import api
        from .sm103.moe import weights as W

        if not _checked[0]:
            W.layout_self_test(_process_like_vllm, dev)
            _checked[0] = True
            logger.info("GLM Loop small-M MoE: vLLM NVFP4 layout matches the engine's")
        u8 = torch.uint8
        w13 = routed.w13_weight.data.view(u8)
        assert qc.w1_scale is not None
        assert qc.g1_alphas is not None and qc.g2_alphas is not None
        s13 = qc.w1_scale.data.view(u8).reshape(EXPERTS, -1)
        w2, s2 = _fc2_views(routed, qc)
        inplace = FC2_INPLACE[0]
        rec = None if inplace else W.fc2_records(w2, s2).view(EXPERTS, 4, 4, -1)
        lt = api.LayerTensors(
            w13=w13.reshape(EXPERTS, 2 * INTER, HIDDEN // 2),
            w13_scales=s13,
            fc2_records=rec,
            shared_pack=_shared_pack(shared, dev),
            g1_alpha=qc.g1_alphas.float().contiguous(),
            g2_alpha=qc.g2_alphas.float().contiguous(),
            gs1=scales[0],
            gs2=scales[1],
            w2=w2 if inplace else None,
            w2_scales=s2 if inplace else None,
        )
        lt.check()
        return SmallMMoePlan(moe, lt, routed, fused)

    def process_weights_after_loading(self) -> None:
        """After a weight update: what the engine derived from the weights (the
        shared-expert pack, the FC2 records, the FP32 alphas) refilled in place
        from the updated ones, as captured graphs read that storage. Raises
        where that cannot work: the expert tensors or the bias moved, or the
        input scales (kernel arguments in the graphs) changed."""
        from .sm103.moe import weights as W

        routed, qc, lt = self.routed, self.fused.quant_config, self.lt
        if _addresses(routed, qc) != self.addresses:
            raise RuntimeError(
                "GLM Loop small-M MoE: the expert weights, their scales or the "
                "routing bias moved; captured graphs would read the old storage"
            )
        if _input_scales(qc) != (lt.gs1, lt.gs2):
            raise RuntimeError(
                "GLM Loop small-M MoE: the FC1 / FC2 input scales changed; "
                "captured graphs hold the old ones as kernel arguments"
            )
        assert lt.shared_pack is not None
        lt.shared_pack.copy_(_shared_pack(self.moe.shared_experts, lt.w13.device))
        if lt.fc2_records is not None:
            rec = W.fc2_records(*_fc2_views(routed, qc))
            lt.fc2_records.copy_(rec.view(lt.fc2_records.shape))
        for mine, source in ((lt.g1_alpha, qc.g1_alphas), (lt.g2_alpha, qc.g2_alphas)):
            if mine.data_ptr() != source.data_ptr():
                mine.copy_(source.float())

    def route(self, logits: torch.Tensor, rows: int) -> None:
        import cuda.bindings.driver as cuda
        from cutlass import Float32, Int32, Int64

        self.fn["route"](
            Int64(logits.data_ptr()),
            Int64(self.bias.data_ptr()),
            Float32(self.scale),
            Int64(self.ids.data_ptr()),
            Int64(self.weights.data_ptr()),
            Int32(rows),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )

    def __call__(self, x: torch.Tensor, finalize: bool = True):
        """The MoE output of `x`: finalized, or (not `finalize`) the engine's
        partials for a boundary to publish with the finalize's arithmetic, valid
        until the engine's next call."""
        rows = x.shape[0]
        x = x.contiguous()
        if self.early_gate and self._gate_ok(x):
            from ..ops import router_gate

            logits = router_gate.logits(self.moe.gate, x)
        else:
            logits, _ = self.moe.gate(x)
        logits = logits.float().contiguous()
        self.route(logits, rows)
        if not finalize:
            self.engine(
                self.lt, x, self.ids[:rows], self.weights[:rows], _split(rows), what=1
            )
            return self.partials(rows)
        out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=x.device)
        self.engine(
            self.lt, x, self.ids[:rows], self.weights[:rows], _split(rows), out=out
        )
        return out

    def _gate_ok(self, x: torch.Tensor) -> bool:
        from ..ops import router_gate

        return router_gate.supported(self.moe.gate, x)

    def partials(self, rows: int):
        """The engine's last `rows`-row records as `MoEPartials`."""
        from .all_reduce_norm import MoEPartials

        sc = self.engine.scratch
        slots = rows * TOP_K
        return MoEPartials(
            partials=sc.partials[: 4 * slots * HIDDEN].view(4, rows, TOP_K, HIDDEN),
            shared_partials=sc.shared_partials[: 4 * rows * HIDDEN].view(
                4, rows, HIDDEN
            ),
            ids=sc.slot_ids[:slots].view(rows, TOP_K),
            weights=sc.slot_weights[:slots].view(rows, TOP_K),
            scales=sc.slot_scales[:slots].view(rows, TOP_K),
        )

    def finalize(self, x: torch.Tensor) -> torch.Tensor:
        """The finalize of the engine's last call, on `x` (eager parity checks)."""
        rows = x.shape[0]
        out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=x.device)
        self.engine(
            self.lt,
            x.contiguous(),
            self.ids[:rows],
            self.weights[:rows],
            _split(rows),
            out=out,
            what=2,
        )
        return out
