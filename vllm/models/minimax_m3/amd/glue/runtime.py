# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-model runtime of the MiniMax-M3.1 decode glue and SP prefill paths.

Lifecycle (every phase that can fail on one rank ends in a TP agreement, so all
ranks keep or drop the path together):

* `create` (model __init__): config checks only; registers on the MoE layers.
* `after_load_weights` (end of MiniMaxM3Model.load_weights): marks the weights
  loaded. The setup (derived shared-expert weights, with the SP all-gathers, the
  decode peer buffer, per-width buffers and compiled kernels, the SP combine +
  reduce-scatter buffers) runs at the first eager, uncaptured forward, the
  profile run, every rank at the same point. That forward itself takes the
  stock path.
* `begin_forward` / `end_forward` (MiniMaxM3Model.forward): one plan a forward,
  from rank-uniform data only (forward context, attention metadata, row count,
  capture state); kept thread-locally for the decoder layers.
* `moe_half` (MiniMaxM3DecoderLayer.forward, after attention): the layer's MoE
  half on the planned path (decode glue or SP prefill), or None for the stock
  path. When the next layer is a MoE layer taking MXFP8 attention input, the
  all-reduce after the MoE hands that layer its quantized input (an
  Mxfp8Carry): SP through the fused reduce-scatter + MXFP8 gather, decode when
  the installed AITER has the fused all-reduce + RMSNorm + MXFP8 quant.
* `output_step` (MiniMaxM3ModelState.postprocess_state, every sampled step,
  eager or replayed): the periodic collective epoch reset."""

from __future__ import annotations

import threading
from typing import Any, NamedTuple

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Static,
    kNvfp4Static,
)

logger = init_logger(__name__)

DECODE, SP = "decode", "sp"
# SP: eager steps of SP_MIN_ROWS .. SP_MAX_ROWS tokens. Measured on MI355X (TP4,
# the MoE half from the o_proj partial to the gemm1 inputs): 1208 rows ~-2%,
# 2343 -12%, 5857 -24%, 14394 -26%; slower at 500 rows. Larger steps keep the
# stock path (with DBO they are split anyway: DBO micro-batches run the stock
# path).
SP_MIN_ROWS = 1024
SP_MAX_ROWS = 16384
# Epoch reset period in counted launches (the kernel's tag limit is
# EPOCH_LIMIT = 2^17 - 2^12, minus the uncounted startup launches).
RESET_LAUNCHES = (1 << 17) - (1 << 14)


class StepPlan(NamedTuple):
    mode: str
    rows: int


def _nvfp4_routed_experts(layer):
    """The layer's routed experts if the NVFP4 oracle picked the AITER backend
    for them (at model init), else None."""
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend

    routed = layer.block_sparse_moe.experts.routed_experts
    backend = getattr(routed.quant_method, "nvfp4_backend", None)
    return routed if backend == NvFp4MoeBackend.AITER else None


class _Nvfp4Moe(NamedTuple):
    """A layer's routed experts on AiterNvFp4Experts, run on the glue routing.
    SP prefill all-gathers bf16 rows for it (`sp_input`)."""

    experts: Any  # RoutedExperts
    sp_input = "bf16"

    @property
    def topk(self) -> int:
        return self.experts.moe_config.experts_per_token

    def sp_refusal(self, rows: int) -> str | None:
        return None

    def describe(self, rows: int) -> str:
        return f"M={rows} AITER moe_nvfp4 (bf16 rows)"

    def scatter_deferrable(self, rows: int) -> bool:
        return False

    def run(self, x, topk_ids, topk_weights, out=None):
        from aiter.ops.moe_nvfp4 import moe_nvfp4

        from vllm.model_executor.layers.fused_moe.experts.aiter_nvfp4_moe import (
            nvfp4_moe_weights,
        )

        e = self.experts
        q = e.quant_method.moe_quant_config
        weights = nvfp4_moe_weights(q, e.w13_weight, e.w2_weight)
        return moe_nvfp4(weights, x, topk_ids, topk_weights, out=out)


def _tp_agree(ok: bool, group) -> bool:
    from vllm.models.deepseek_v41.amd.mono.common.peer_memory import tp_agree

    return tp_agree(ok, group.cpu_group)


class M3Glue:
    @classmethod
    def create(cls, model, vllm_config) -> M3Glue | None:
        reasons = cls._refusals(model, vllm_config)
        if reasons:
            logger.debug("MiniMax-M3 glue paths off: %s", "; ".join(reasons))
            return None
        return cls(model, vllm_config)

    @staticmethod
    def _refusals(model, vllm_config) -> list[str]:
        from vllm.platforms import current_platform

        pc, cfg = vllm_config.parallel_config, model.config
        reasons = []
        if not current_platform.is_rocm():
            return ["requires ROCm"]
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            reasons.append("requires gfx950")
        if pc.tensor_parallel_size != 4:
            reasons.append("requires TP 4")
        if pc.pipeline_parallel_size != 1 or pc.data_parallel_size != 1:
            reasons.append("requires PP 1 and DP 1")
        if pc.enable_expert_parallel or pc.enable_eplb:
            reasons.append("expert parallelism / EPLB")
        if getattr(vllm_config, "lora_config", None) is not None:
            reasons.append("LoRA")
        aux = getattr(vllm_config, "aux_output_config", None)
        if getattr(aux, "enable_return_routed_experts", False):
            reasons.append("routed-expert capture")
        expect = {
            "hidden_size": 6144,
            "num_local_experts": 128,
            "num_experts_per_tok": 4,
            "routed_scaling_factor": 2.0,
            "rms_norm_eps": 1e-6,
            "scoring_func": "sigmoid",
        }
        for k, v in expect.items():
            if getattr(cfg, k, None) != v:
                reasons.append(f"{k}={getattr(cfg, k, None)} (kernel built for {v})")
        if not getattr(cfg, "use_routing_bias", False):
            reasons.append("no routing bias")
        layers = [
            layer for layer in model.layers if getattr(layer, "is_moe_layer", False)
        ]
        if not layers or any(
            layer.block_sparse_moe.shared_experts is None for layer in layers
        ):
            reasons.append("no MoE layers or fused shared experts")
        if len({_nvfp4_routed_experts(m) is None for m in layers}) > 1:
            reasons.append("NVFP4 routed experts on some MoE layers only")
        return reasons

    def __init__(self, model, vllm_config) -> None:
        from vllm.distributed import get_tp_group

        from .decode import WIDTHS

        self.group = get_tp_group()
        self.model = model
        self.layers = [
            layer for layer in model.layers if getattr(layer, "is_moe_layer", False)
        ]
        for layer in self.layers:
            layer._m3_glue = self
        self.meta_key = getattr(self.layers[0].self_attn, "layer_name", None)
        self.widths = WIDTHS
        self.decode: Any = None  # DecodeGlue, once set up
        self.sp: Any = None  # SpPrefill, once set up
        # padded M -> True, or None when refused
        self._sp_ok: dict[int, bool | None] = {}
        self.shared: dict[int, object] = {}  # layer id -> SharedWeights
        self.shared_fused: str | None = None  # "mxfp8": inside the MoE
        self._tls = threading.local()
        self._moe: dict[int, object] = {}  # layer id -> AiterMoe / _Nvfp4Moe (lazy)
        # width -> (tuned row, activation dtype), or None when refused
        self._decode_ok: dict[int, tuple | None] = {}
        self._since_reset = 0
        self.resets = 0
        self._seen: set = set()
        self._loaded = False  # load_weights finished at least once
        self._ready = False  # the setup ran (first eager forward)
        # NVFP4 routed experts: AITER moe_nvfp4 on the glue routing
        self.nvfp4 = _nvfp4_routed_experts(self.layers[0]) is not None

    # ------------------------------------------------------------ setup
    def after_load_weights(self) -> None:
        """End of a load_weights call. The loader can call load_weights several
        times and post-processes the parameters afterwards, so nothing is
        derived here: the setup runs at the first eager, uncaptured forward."""
        if self._ready:
            logger.warning(
                "MiniMax-M3 decode glue: weights reloaded after setup; derived "
                "weights not rebuilt"
            )
        self._loaded = True

    def _maybe_setup(self) -> None:
        """Collective, every TP rank: the first forward is the same on all of
        them (the profile run)."""
        if self._ready or not self._loaded or torch.cuda.is_current_stream_capturing():
            return
        self._ready = True
        self._setup()

    def _setup(self) -> None:
        from .shared import build_shared_weights, fused_shared_supported

        ok, err = True, None
        try:
            for layer in self.layers:
                moe, lid = layer.block_sparse_moe, layer.layer_id
                mlp = moe.shared_experts
                for lin in (mlp.gate_up_proj, mlp.down_proj):
                    # one byte per input element: packed MXFP4 is uint8 too
                    if (
                        lin.weight.element_size() != 1
                        or lin.weight.shape[-1] != lin.input_size_per_partition
                        or not hasattr(lin, "weight_scale")
                    ):
                        raise ValueError(f"layer {lid}: shared expert is not MXFP8")
                # what the glue kernel reads through raw pointers
                checks = (
                    (layer.post_attention_layernorm.weight, torch.bfloat16, (6144,)),
                    (moe.gate.weight, torch.float32, (128, 6144)),
                    (moe.e_score_correction_bias, torch.float32, (128,)),
                )
                for t, dtype, shape in checks:
                    if (
                        t.dtype != dtype
                        or tuple(t.shape) != shape
                        or not t.is_contiguous()
                    ):
                        raise ValueError(
                            f"layer {lid}: {tuple(t.shape)} {t.dtype}, "
                            f"want {shape} {dtype}"
                        )
        except Exception as e:  # noqa: BLE001
            ok, err = False, e
        if not _tp_agree(ok, self.group):
            logger.warning(
                "MiniMax-M3 glue paths off: %s", err or "refused on another rank"
            )
            return
        # the shared expert inside the a16w4 MoE launches (on its MXFP8 weights)
        # when the installed AITER takes it and the model's SwiGLU is the kernels';
        # else separate MXFP8 GEMMs
        fmts = {
            fused_shared_supported(layer.block_sparse_moe.shared_experts)
            for layer in self.layers
        }
        self.shared_fused = fmts.pop() if len(fmts) == 1 and not self.nvfp4 else None
        for layer in self.layers:  # SP: all-gathers in layer order on every rank
            self.shared[layer.layer_id] = build_shared_weights(
                layer.block_sparse_moe.shared_experts,
                True,
                True,
                self.group,
                fused=self.shared_fused,
            )
        from .sp import SpPrefill

        self.sp = SpPrefill(self.group, SP_MIN_ROWS, SP_MAX_ROWS)
        self._setup_decode()
        torch.accelerator.synchronize()

    def _setup_decode(self) -> None:
        from .decode import DecodeGlue

        device = torch.device("cuda", torch.accelerator.current_device_index())
        inter_tp = self.layers[0].block_sparse_moe.shared_experts.down_proj.weight
        glue = DecodeGlue(
            self.widths,
            self.group,
            device,
            shared_inter=inter_tp.shape[1] if self.shared_fused else 0,
            routed_weight_key=kNvfp4Static if self.nvfp4 else kMxfp4Static,
        )
        ok, err = True, None
        try:
            glue.setup()
        except Exception as e:  # noqa: BLE001
            ok, err = False, e
        if not _tp_agree(ok, self.group):
            logger.warning(
                "MiniMax-M3 decode glue off: setup failed on %s rank: %s",
                "this" if err else "another",
                err,
            )
            glue.close()
            return
        self.decode = glue
        self.widths = glue.widths  # AITER's fused op: every width 1 .. AITER_MAX_ROWS
        glue.setup_post_moe()  # collective; agrees internally
        logger.info(
            "MiniMax-M3 decode glue ready: %s, widths %d-%d, routed experts %s, "
            "shared expert %s",
            "AITER fused op" if glue.fused is not None else "FlyDSL kernel",
            min(glue.widths),
            max(glue.widths),
            "NVFP4 (AITER moe_nvfp4)" if self.nvfp4 else "A16W4",
            f"fused into the a16w4 MoE launches ({self.shared_fused})"
            if self.shared_fused
            else "separate (MXFP8 GEMMs)",
        )

    # ------------------------------------------------------------ per forward
    def begin_forward(
        self, positions: torch.Tensor, intermediate_tensors
    ) -> StepPlan | None:
        setup_now = not self._ready
        self._maybe_setup()
        if setup_now and self._ready:
            # The setup forward is vLLM's profile run (its largest step): leave
            # it to the stock path, so the MoE workspace is sized (and later
            # locked) for the largest step the stock path can still see, e.g.
            # eager steps below SP's minimum. The glue's own buffers were just
            # allocated, so the profile counts them too.
            self._tls.plan = None
            return None
        plan = self._decide(positions.shape[-1], intermediate_tensors)
        self._tls.plan = plan
        return plan

    def end_forward(self, plan: StepPlan | None) -> None:
        self._tls.plan = None
        if plan is not None and plan.mode == DECODE:
            self.decode.assert_healthy()
        elif plan is not None:
            self.sp.assert_healthy()

    def _decide(self, rows: int, intermediate_tensors) -> StepPlan | None:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )
        from vllm.v1.worker.ubatching import dbo_enabled

        if (
            intermediate_tensors is not None
            or not is_forward_context_available()
            or dbo_enabled()
        ):
            return None
        ctx = get_forward_context()
        if ctx.ubatch_slices is not None:
            return None
        mode = ctx.cudagraph_runtime_mode
        # Decode: FULL capture runs the forward with mode NONE; PIECEWISE graphs
        # are keyed by token count alone and replay mixed steps, so they stay
        # stock.
        if (
            self.decode is not None
            and rows in self.decode.bufs
            and mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)
            and self._pure_decode(ctx, rows)
            and (self.nvfp4 or self._decode_row(rows) is not None)
        ):
            return StepPlan(DECODE, rows)
        # SP: eager steps only (its collectives are not captured)
        if (
            self.sp is not None
            and self.sp.min_rows <= rows <= self.sp.max_rows
            and mode == CUDAGraphMode.NONE
            and not torch.cuda.is_current_stream_capturing()
            and self._sp_row(rows) is not None
        ):
            return StepPlan(SP, rows)
        return None

    def _pure_decode(self, ctx, rows: int) -> bool:
        from vllm.models.minimax_m3.common.sparse_attention import (
            MiniMaxM3SparseMetadata,
        )

        attn = ctx.attn_metadata
        md = attn.get(self.meta_key) if isinstance(attn, dict) else None
        if not isinstance(md, MiniMaxM3SparseMetadata):
            return False
        return (
            md.num_prefills == 0
            and md.num_prefill_tokens == 0
            and md.num_decodes > 0
            and 0 < md.num_decode_tokens <= rows
        )

    # ------------------------------------------------------------ tuned rows
    def aiter_moe(self, layer):
        moe = self._moe.get(layer.layer_id)
        if moe is None:
            if self.nvfp4:
                moe = _Nvfp4Moe(_nvfp4_routed_experts(layer))
                self._moe[layer.layer_id] = moe
                return moe
            from .aiter_moe import AiterMoe

            mod = layer.block_sparse_moe
            moe = getattr(mod, "_m3_aiter_moe", None) or AiterMoe.from_moe_module(mod)
            self._moe[layer.layer_id] = moe
        return moe

    def _decode_row(self, rows: int):
        """The tuned A16W4 row at `rows`, if it takes the glue's sort (one
        answer for every layer and rank: same shapes, same table)."""
        if rows not in self._decode_ok:
            try:
                moe = [self.aiter_moe(layer) for layer in self.layers][0]
                why = moe.decode_refusal(rows, exact=True)
                info = why or moe.describe(rows, exact=True)
            except Exception as e:  # noqa: BLE001 - a refusal, not a crash
                why = info = f"{type(e).__name__}: {e}"
            self._decode_ok[rows] = None if why else moe.metadata(rows, exact=True)
            self._note(DECODE, rows, ("refused: " if why else "") + info)
        return self._decode_ok[rows]

    def _sp_row(self, rows: int):
        """Whether the tuned row at `rows` (padded M, as the stock call looks
        it up) takes SP's prequantized input."""
        from aiter.fused_moe import get_padded_M

        key = get_padded_M(rows)
        if key not in self._sp_ok:
            try:
                moe = [self.aiter_moe(layer) for layer in self.layers][0]
                why = moe.sp_refusal(rows)
                info = why or moe.describe(rows)
            except Exception as e:  # noqa: BLE001 - a refusal, not a crash
                why = info = f"{type(e).__name__}: {e}"
            self._sp_ok[key] = None if why else True
            self._note(SP, key, ("refused: " if why else "") + info)
        return self._sp_ok[key]

    def _note(self, mode: str, rows: int, what: str) -> None:
        if self.group.rank_in_group == 0 and (mode, rows) not in self._seen:
            self._seen.add((mode, rows))
            logger.info("MiniMax-M3 glue %s rows %d (tuned row): %s", mode, rows, what)

    # ------------------------------------------------------------ per layer
    def current(self) -> StepPlan | None:
        return getattr(self._tls, "plan", None)

    def moe_half(self, layer, hidden_states: torch.Tensor, residual: torch.Tensor):
        """The layer's MoE half on this forward's path: (hidden, residual), or
        None for the stock path."""
        plan = self.current()
        if plan is None or plan.rows != hidden_states.shape[0]:
            return None
        if plan.mode == SP:
            return self.sp.run(
                layer,
                hidden_states,
                residual,
                self.shared[layer.layer_id],
                self.aiter_moe(layer),
                self._next_norm(layer),
            )
        # same tuned row for every layer; NVFP4: moe_nvfp4 picks its own kernels
        md, q = (None, None) if self.nvfp4 else self._decode_row(plan.rows)
        # a specialized decode kernel can take the next layer's place (it reads
        # all-reduced rows)
        special = getattr(self.model, "specialized_decode", None) is not None
        return self.decode.run(
            layer,
            hidden_states,
            residual,
            self.shared[layer.layer_id],
            self.aiter_moe(layer),
            md,
            q,
            None if special else self._next_norm(layer),
        )

    def _next_norm(self, layer):
        """The next layer's input norm when the all-reduce after this MoE can
        also norm and quantize that layer's attention input (SP: reduce-scatter +
        MXFP8 gather; decode: AITER's fused all-reduce + norm + MXFP8): the next
        layer is a MoE layer taking MXFP8 attention input, and no drafter hidden
        state is taken between them (those need the all-reduced rows); else
        None."""
        nid = layer.layer_id + 1
        layers = self.model.layers
        if nid >= len(layers) or nid in getattr(
            self.model, "aux_hidden_state_layers", ()
        ):
            return None
        nxt = layers[nid]
        if not getattr(nxt, "is_moe_layer", False) or not getattr(
            nxt, "fuse_input_norm_mxfp8", False
        ):
            return None
        return nxt.input_layernorm

    # ------------------------------------------------------------ epoch reset
    def output_step(self) -> None:
        """Every rank, every sampled step: reset the decode epoch before the
        launches since the last reset (counted as if every step ran every MoE
        layer on the glue) could reach the kernel's tag limit."""
        if self.decode is None:
            return
        self._since_reset += 1
        if self._since_reset * len(self.layers) >= RESET_LAUNCHES:
            self.reset_epoch()

    def reset_epoch(self) -> None:
        """Collective, between steps: drain, clear, agree (a phase failing on
        any rank fails the reset on every rank)."""
        for phase, fn in (
            ("drain", torch.accelerator.synchronize),
            ("clear", self.decode.reset),
            ("post-MoE clear", self.decode.reset_post_moe),
        ):
            ok, err = True, None
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                ok, err = False, e
            if not _tp_agree(ok, self.group):
                raise RuntimeError(
                    f"MiniMax-M3 decode glue epoch reset ({phase}) failed on "
                    f"{'this' if err else 'another'} rank"
                ) from err
        self._since_reset = 0
        self.resets += 1
        logger.info("MiniMax-M3 decode glue: epoch reset %d", self.resets)
