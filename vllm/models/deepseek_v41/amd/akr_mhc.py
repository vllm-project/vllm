# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 mHC routes on amd_kernels (hidden 5120, 4 streams).

- `mhc_seam`: post-mix of the previous sublayer + pre-mix, Sinkhorn and
  RMSNorm of the next one, in place of the AITER mega-mHC seam
  (`norm.mhc_post_pre_rmsnorm`). It also emits
  the layer input as MXFP8 wherever a consumer reads those codes (the
  attention's fused wq_a + wkv, the fused EP8 experts, the shared expert's
  gate_up), so no quantize launch sits between the seam and those GEMMs; on
  request also the mean of the new streams (the DSpark auxiliary hidden
  state).
- `mhc_tail`: post-mix, collapse and final RMSNorm after the last layer
  (`norm.mhc_post_collapse_rmsnorm`).
- `mhc_wo_b`: wo_b GEMM with the attention post-mix as its epilogue, then the
  FFN seam's gate finisher (`gemm.prepare_mxfp8_postmix_gemm`,
  `norm.mhc_gate_finish`).
- `mhc_ffn`: shared-expert down GEMM plus the routed output with the FFN
  post-mix as its epilogue, then the next layer's attention seam (the same
  entries).

Each decision is on the static row count, so a captured shape takes one branch
in every layer. The seam, the fused epilogues and the finisher share per-device
scratch: they run serially on one stream (the stock aux-stream gate overlap is
off where the seam serves).
"""

import functools
from typing import Any, NamedTuple

import torch

from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import covered
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.utils import refill_derived
from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input
from vllm.models.deepseek_v41.amd.akr_routes import (
    MAX_ROWS,
    MHC_SEAM_AUX_MAX_ROWS,
    ROUTES,
    decode_rows,
    prepared,
    quant_activation,
    stock_mxfp8,
)

logger = init_logger(__name__)

HC = 4
HIDDEN = 5120
MHC_ROUTES = ("mhc_seam", "mhc_tail", "mhc_wo_b", "mhc_ffn")


class SeamCarry(NamedTuple):
    """What a layer whose FFN epilogue chain already ran the next attention
    seam returns in place of its FFN output: the next layer's normed input,
    its attention pre-mix and, before an auxiliary layer, the stream mean. The
    accompanying residual is already post-mixed."""

    layer_input: torch.Tensor
    attn_pre: torch.Tensor
    aux: torch.Tensor | None
    # the layer input as MXFP8, where the attention's first GEMM reads codes
    codes: QuantizedActivation | None = None


class Step(NamedTuple):
    want_aux: bool
    next_layer: Any
    chain_aux: bool


def attached_codes(x: torch.Tensor) -> QuantizedActivation | None:
    """The MXFP8 copy of `x` that AITER's MXFP8 mHC seam attached (where that
    seam ran), with byte scales as the amd_kernels entries read them."""
    from vllm.models.deepseek_v4.amd.model import mxfp8_input

    qa = mxfp8_input(x)
    if qa is None or qa.scale.element_size() != 1 or qa.data.dim() != 2:
        return None
    return quant_activation(qa.data, qa.scale.view(torch.uint8), qa.orig_dtype)


def attach_codes(x: torch.Tensor, codes: QuantizedActivation | None) -> None:
    """Hand the seam's MXFP8 copy of `x` to the stock linears that read it."""
    if codes is not None:
        from vllm.models.deepseek_v4.amd.model import attach_mxfp8_input

        attach_mxfp8_input(x, codes)


@functools.cache
def _rows(m: int, *shape: int) -> torch.Tensor:
    """A meta tensor of `m` rows: what the entries' blockers decide on."""
    return torch.empty(m, *shape, dtype=torch.bfloat16, device="meta")


def seam_rows_ok(m: int, with_aux: bool = False) -> bool:
    from amd_kernels.norm import mhc_post_pre_rmsnorm_blocker

    if with_aux and m > MHC_SEAM_AUX_MAX_ROWS:
        return False
    reason = mhc_post_pre_rmsnorm_blocker(_rows(m, HC, HIDDEN), aux_mean=with_aux)
    return covered("mhc_post_pre_rmsnorm", reason)


class AkrMhc:
    """`DeepseekV4DecoderLayer.akr_mhc`: packed gate weights, the seam and the
    fused chains of one decoder layer."""

    def __init__(self, layer, vllm_config) -> None:
        cfg = vllm_config.model_config.hf_config
        self.layer = layer
        self.shape_ok = cfg.hc_mult == HC and cfg.hidden_size == HIDDEN
        # the attention's fused wq_a + wkv linear reads MXFP8 codes (set at load)
        self.attn_codes = False
        self.no_ubatching = not vllm_config.parallel_config.use_ubatching
        self.ready = False
        self.attn_pack: torch.Tensor | None = None
        self.ffn_pack: torch.Tensor | None = None
        # fused chains
        self.gate_attn: torch.Tensor | None = None
        self.gate_ffn: torch.Tensor | None = None
        self.wo_b: Any = None
        self.shared_down: Any = None
        # requests for the next seam, and what it returned
        self.want_quant = False
        self.want_aux = False
        self.last_quant: tuple[torch.Tensor, torch.Tensor] | None = None
        self.last_aux: torch.Tensor | None = None
        # per step, set by the model's layer loop
        self._step = Step(False, None, False)
        self.aux_out: torch.Tensor | None = None

    def plan_step(self, *, want_aux: bool, next_layer, chain_aux: bool) -> None:
        self._step = Step(want_aux, next_layer, chain_aux)

    def begin_step(self) -> Step:
        step, self._step = self._step, Step(False, None, False)
        self.aux_out = None
        self.last_quant = None
        return step

    # ---------------------------------------------------------------- load

    def post_load(self) -> None:
        from amd_kernels.norm import mhc_pack_gate_weight

        layer = self.layer
        if not self.shape_ok or not layer.hc_attn_fn.is_cuda:
            return
        if layer.attn_norm.weight.dtype != torch.bfloat16 or not seam_rows_ok(1, True):
            return
        refill_derived(
            self, "attn_pack", mhc_pack_gate_weight(layer.hc_attn_fn.data, HC, HIDDEN)
        )
        refill_derived(
            self, "ffn_pack", mhc_pack_gate_weight(layer.hc_ffn_fn.data, HC, HIDDEN)
        )
        wqa_wkv = getattr(getattr(layer, "attn", None), "fused_wqa_wkv", None)
        self.attn_codes = (
            wqa_wkv is not None
            and not getattr(layer, "use_sequence_parallel", False)
            and takes_rocm_mxfp8_input(wqa_wkv)
        )
        self.ready = True

    def post_load_chains(self) -> None:
        """The fused epilogues read the stock linears' preshuffled weights."""
        from amd_kernels.gemm import mxfp8_postmix_pack_gate_weight

        layer = self.layer
        if ROUTES.on("mhc_wo_b") and hasattr(layer.attn, "forward_codes"):
            refill_derived(
                self, "wo_b", prepared("mhc_wo_b", _postmix(layer.attn.wo_b, False))
            )
        if self.wo_b is not None:
            w = self.wo_b.weight
            refill_derived(
                self,
                "gate_ffn",
                mxfp8_postmix_pack_gate_weight(
                    layer.hc_ffn_fn.data.contiguous(), *w.shape, False
                ),
            )
        shared = layer.ffn.shared_experts
        if ROUTES.on("mhc_ffn") and shared is not None and shared.akr is not None:
            refill_derived(
                self,
                "shared_down",
                prepared("mhc_ffn", _postmix(shared.down_proj, True)),
            )
        if self.shared_down is not None:
            # the previous layer's FFN chain runs this layer's attention seam
            w = self.shared_down.weight
            refill_derived(
                self,
                "gate_attn",
                mxfp8_postmix_pack_gate_weight(
                    layer.hc_attn_fn.data.contiguous(), *w.shape, True
                ),
            )

    # ---------------------------------------------------------------- decisions

    def seam_ok(self, m: int, with_aux: bool = False) -> bool:
        return (
            self.ready
            and self.no_ubatching
            and ROUTES.on("mhc_seam")
            and seam_rows_ok(m, with_aux)
        )

    def attn_wants_codes(self, m: int) -> bool:
        """Whether the attention seam emits the layer input as MXFP8: wherever
        it runs and the stock fused wq_a + wkv linear reads codes (seam with
        the MXFP8 epilogue + the stock GEMM on its codes beat the bf16 seam +
        the dense_gemm entry by 0.5-2.3 us at the seam's row counts)."""
        return self.attn_codes and self.seam_ok(m)

    def _chain_ok(self, gemm, m: int) -> bool:
        layer = self.layer
        return (
            gemm is not None
            and decode_rows(m)
            and self.seam_ok(m)
            and not layer.use_sequence_parallel
            and layer.mono is None
            and covered(gemm.op, gemm.blocker(_rows(m, gemm.weight.shape[1]), None))
        )

    def wo_b_chain_ok(self, m: int) -> bool:
        return self._chain_ok(self.wo_b, m)

    def ffn_chain_ok(self, m: int, nxt) -> bool:
        nxt_mhc = None if nxt is None else nxt.akr_mhc
        return (
            nxt_mhc is not None
            and nxt_mhc.gate_attn is not None
            and nxt.engram is None
            and self._chain_ok(self.shared_down, m)
        )

    # ---------------------------------------------------------------- chains

    def wo_b_chain(
        self,
        z: QuantizedActivation,
        residual,
        post_mix,
        res_mix,
        attn_pre,
        *,
        quant: bool,
        dtype: torch.dtype,
    ):
        """wo_b with the attention post-mix as its epilogue, then the FFN seam:
        (residual, post, comb, layer_input, ffn_pre, MXFP8 input or None)."""
        layer = self.layer
        residual, partial_x, gates, _ = _postmix_gates(
            self.wo_b, z, residual, post_mix, res_mix, attn_pre, self.gate_ffn
        )
        out = _gate_finish(
            gates,
            partial_x,
            layer.hc_ffn_scale,
            layer.hc_ffn_base,
            layer.ffn_norm,
            layer,
            quant=quant,
        )
        quant_out = quant_activation(out[4], out[5], dtype) if quant else None
        return residual, out[0], out[1], out[2], out[3], quant_out

    def ffn_chain(
        self, nxt, shared_act, routed, residual, post_mix, res_mix, ffn_pre, *, aux
    ):
        """Shared down + routed add with the FFN post-mix as the epilogue, then
        the next layer's attention seam: (residual, post, comb, SeamCarry)."""
        codes = nxt.akr_mhc.attn_wants_codes(residual.shape[0])
        residual, partial_x, gates, mean = _postmix_gates(
            self.shared_down,
            shared_act,
            residual,
            post_mix,
            res_mix,
            ffn_pre,
            nxt.akr_mhc.gate_attn,
            routed=routed,
            aux_mean=aux,
        )
        out = _gate_finish(
            gates,
            partial_x,
            nxt.hc_attn_scale,
            nxt.hc_attn_base,
            nxt.attn_norm,
            nxt,
            quant=codes,
        )
        carry = SeamCarry(
            out[2],
            out[3],
            mean,
            quant_activation(out[4], out[5], out[2].dtype) if codes else None,
        )
        return residual, out[0], out[1], carry

    def warm_gate_finish(
        self, gemm, fn_packed, consts, routed: bool, seen: set[tuple[int, bool]]
    ) -> None:
        """Run `norm.mhc_gate_finish` once for each variant the chain of `gemm`
        reaches that `seen` lacks (per gate-partials width and MXFP8 output);
        graph capture reaches only some of them."""
        if gemm is None or fn_packed is None:
            return
        layer = self.layer
        k = gemm.weight.shape[1]
        rows = [
            m for m in range(1, MAX_ROWS + 1) if gemm.blocker(_rows(m, k), None) is None
        ]
        if not rows:
            return
        n, dev = rows[-1], fn_packed.device
        codes = torch.zeros(n, k, dtype=torch.float8_e4m3fn, device=dev)
        scales = torch.full((n, k // 32), 127, dtype=torch.uint8, device=dev)
        residual = torch.zeros(n, HC, HIDDEN, dtype=torch.bfloat16, device=dev)
        post = torch.zeros(n, HC, 1, device=dev)
        comb = torch.zeros(n, HC, HC, device=dev)
        pre = torch.zeros(n, HC, device=dev)
        routed_out = torch.zeros(n, HIDDEN, dtype=torch.bfloat16, device=dev)
        for m in rows:
            _, x1, gates, _ = _postmix_gates(
                gemm,
                quant_activation(codes[:m], scales[:m], torch.bfloat16),
                residual[:m],
                post[:m],
                comb[:m],
                pre[:m],
                fn_packed,
                routed=routed_out[:m] if routed else None,
            )
            for quant in (False, True):
                if (gates.shape[1], quant) not in seen:
                    seen.add((gates.shape[1], quant))
                    _gate_finish(gates, x1, *consts, layer, quant=quant)

    # ---------------------------------------------------------------- the seam

    def pre(
        self,
        stock,
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        pre_mix: torch.Tensor | None = None,
        x: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
        sublayer_out: torch.Tensor | None = None,
        post_layer_mix: torch.Tensor | None = None,
        comb_res_mix: torch.Tensor | None = None,
        fn_packed: torch.Tensor | None = None,
    ):
        """Drop-in for `MHCPreDelayedOp.__call__` that falls back to `stock`.
        `want_quant` / `want_aux` ask for the extra outputs, read back from
        `last_quant` / `last_aux`."""
        want_quant, want_aux = self.want_quant, self.want_aux
        self.want_quant = self.want_aux = False
        self.last_quant = self.last_aux = None
        has_post = sublayer_out is not None
        pack = (
            self.attn_pack
            if fn is self.layer.hc_attn_fn
            else self.ffn_pack
            if fn is self.layer.hc_ffn_fn
            else None
        )
        if (
            pack is None
            or x is not None
            or norm_weight is None
            or residual.dim() != 3
            or not residual.is_contiguous()
            or (sublayer_out is not None and not sublayer_out.is_contiguous())
            or not self.seam_ok(residual.shape[0], with_aux=want_aux and has_post)
        ):
            return stock(
                residual,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                pre_mix=pre_mix,
                x=x,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
                sublayer_out=sublayer_out,
                post_layer_mix=post_layer_mix,
                comb_res_mix=comb_res_mix,
                fn_packed=fn_packed,
            )
        from amd_kernels.norm import mhc_post_pre_rmsnorm

        out = mhc_post_pre_rmsnorm(
            residual,
            pack,
            hc_scale,
            hc_base,
            norm_weight,
            rms_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_sinkhorn_eps=hc_sinkhorn_eps,
            hc_post_mult=hc_post_mult_value,
            norm_eps=norm_eps,
            sinkhorn_repeat=sinkhorn_repeat,
            pre_mix=pre_mix,
            sublayer_out=sublayer_out,
            post_mix=post_layer_mix,
            comb_mix=comb_res_mix,
            quant=want_quant,
            aux_mean=want_aux and has_post,
        )
        i = 5
        if want_quant:
            self.last_quant = (out[i], out[i + 1])
            i += 2
        if want_aux and has_post:
            self.last_aux = out[i]
        return out[:5]

    def quant_output(self, dtype: torch.dtype) -> QuantizedActivation | None:
        """The last seam's MXFP8 output, if it was asked for."""
        if self.last_quant is None:
            return None
        return quant_activation(*self.last_quant, dtype)


def create(layer, vllm_config) -> AkrMhc | None:
    if not any(ROUTES.on(r) for r in MHC_ROUTES):
        return None
    return AkrMhc(layer, vllm_config)


def defer_aux(model, nxt: int, layer_ids: range, m: int) -> bool:
    """Whether the auxiliary hidden state after layer `nxt - 1` comes from the
    seam of layer `nxt` (or, for the last layer, from the model tail) instead
    of a stock post-mix + mean."""
    if not ROUTES.on("mhc_seam") or model.use_sequence_parallel:
        return False
    if nxt == model.end_layer:
        return tail_ok(model, m) and model.decoder_replay_layers is None
    if nxt not in layer_ids or nxt == model.decoder_replay_start:
        return False
    layer = model.layers[nxt]
    mhc = getattr(layer, "akr_mhc", None)
    if mhc is None or not mhc.ready or layer.engram is not None:
        return False
    if layer.mono is not None and layer.mono.takes_step(layer, m):
        # The mono decode layer takes this step and returns before the seam, so
        # no seam would produce the auxiliary state: take the stock post-mix.
        return False
    return seam_rows_ok(m, with_aux=True)


# ---------------------------------------------------------------- model tail


def tail_ok(model, m: int) -> bool:
    return model.akr_tail_ready and decode_rows(m) and not model.use_sequence_parallel


def model_tail(
    model, x, residual, post_mix, res_mix, pre_mix, aux_hidden_states, final_aux
):
    """The end of `DeepseekV4Model.forward` on the last PP rank: post-mix,
    the DSpark hidden-buffer copy, collapse and final norm (and the stream
    mean of the last auxiliary layer if `_run_layers` deferred it)."""
    keep = model._mtp_hidden_buffer is not None
    if model.end_layer in model.aux_hidden_state_layers and final_aux is not None:
        out, res, _ = _tail(final_aux, pre_mix, model.norm, keep_residual=keep)
        if keep:
            res = final_aux
    else:
        out, res, mean = _tail(
            residual,
            pre_mix,
            model.norm,
            sublayer_out=x,
            post_mix=post_mix,
            comb_mix=res_mix,
            keep_residual=keep,
            aux_mean=model.akr_tail_aux,
        )
        if model.akr_tail_aux:
            aux_hidden_states.append(mean)
    if keep:
        model._mtp_hidden_buffer[: out.shape[0]].copy_(res.flatten(1))
    return (out, aux_hidden_states) if aux_hidden_states else out


def _postmix(linear, routed: bool):
    from amd_kernels.gemm import prepare_mxfp8_postmix_gemm

    stock = stock_mxfp8(linear)
    if stock is None:
        return None
    w, scale, shuffled = stock
    return prepare_mxfp8_postmix_gemm(w, scale, routed, weight_preshuffled=shuffled)


def _postmix_gates(
    gemm,
    x: QuantizedActivation,
    residual,
    post_mix,
    comb_mix,
    pre_mix,
    fn_packed,
    *,
    routed=None,
    aux_mean: bool = False,
):
    """(new residual, partial layer input, gate partials, stream mean or None)
    of `gemm`'s post-mix GEMM, with the gate weight of the seam it feeds."""
    from amd_kernels.gemm import mxfp8_postmix_gates_gemm

    return mxfp8_postmix_gates_gemm(
        x.data,
        x.scale,
        gemm.weight,
        gemm.weight_scale,
        residual,
        post_mix.contiguous(),
        comb_mix.contiguous(),
        pre_mix.contiguous(),
        fn_packed,
        None if routed is None else routed.contiguous(),
        aux_mean=aux_mean,
    )


def _gate_finish(partials, x1, hc_scale, hc_base, norm, layer, *, quant: bool):
    """(post, comb, layer input, next pre[, codes, scales]) of the seam the
    gate partials belong to; `layer` supplies the mHC constants."""
    from amd_kernels.norm import mhc_gate_finish

    return mhc_gate_finish(
        partials,
        x1,
        hc_scale,
        hc_base,
        norm.weight,
        rms_eps=layer.rms_norm_eps,
        hc_pre_eps=layer.hc_eps,
        hc_sinkhorn_eps=layer.hc_eps,
        hc_post_mult=layer.hc_post_alpha,
        norm_eps=norm.variance_epsilon,
        sinkhorn_repeat=layer.hc_sinkhorn_iters,
        quant=quant,
    )


def _tail(
    residual,
    pre_mix,
    norm,
    *,
    sublayer_out=None,
    post_mix=None,
    comb_mix=None,
    keep_residual=False,
    aux_mean=False,
):
    from amd_kernels.norm import mhc_post_collapse_rmsnorm

    kwargs: dict[str, Any] = {}
    if sublayer_out is not None:
        kwargs.update(
            sublayer_out=sublayer_out.contiguous(),
            post_mix=post_mix.contiguous(),
            comb_mix=comb_mix.contiguous(),
            keep_residual=keep_residual,
        )
    return mhc_post_collapse_rmsnorm(
        residual.contiguous(),
        pre_mix.contiguous(),
        norm.weight,
        eps=norm.variance_epsilon,
        aux_mean=aux_mean,
        **kwargs,
    )


def post_load(model, draft: bool) -> None:
    from amd_kernels.norm import (
        mhc_post_collapse_rmsnorm_blocker,
        warmup_mhc_post_collapse_rmsnorm,
        warmup_mhc_post_pre_rmsnorm,
    )

    inner: Any = getattr(model, "model", None)
    layers = [
        layer
        for layer in getattr(inner, "layers", ())
        if getattr(layer, "akr_mhc", None) is not None
    ]
    for layer in layers:
        layer.akr_mhc.post_load()
    ready = [layer for layer in layers if layer.akr_mhc.ready]
    if not ready:
        if not draft:
            for r in MHC_ROUTES:
                ROUTES.fail(r, "no 4-stream, 5120-wide decoder layer")
        return
    if not draft and (ROUTES.on("mhc_wo_b") or ROUTES.on("mhc_ffn")):
        for layer in ready:
            layer.akr_mhc.post_load_chains()
        # every layer's chains run the same finisher variants
        seen: set[tuple[int, bool]] = set()
        wo_b = next((x for x in ready if x.akr_mhc.wo_b is not None), None)
        if wo_b is not None:
            wo_b.akr_mhc.warm_gate_finish(
                wo_b.akr_mhc.wo_b,
                wo_b.akr_mhc.gate_ffn,
                (wo_b.hc_ffn_scale, wo_b.hc_ffn_base, wo_b.ffn_norm),
                False,
                seen,
            )
        down = next((x for x in ready if x.akr_mhc.shared_down is not None), None)
        if down is not None:
            down.akr_mhc.warm_gate_finish(
                down.akr_mhc.shared_down,
                down.akr_mhc.gate_attn,
                (down.hc_attn_scale, down.hc_attn_base, down.attn_norm),
                True,
                seen,
            )
    device = ready[0].hc_attn_fn.device
    warmup_mhc_post_pre_rmsnorm(HC, HIDDEN, device)
    if (
        not draft
        and ROUTES.on("mhc_tail")
        and inner.norm.weight.dtype == torch.bfloat16
        and covered(
            "mhc_post_collapse_rmsnorm",
            mhc_post_collapse_rmsnorm_blocker(_rows(1, HC, HIDDEN)),
        )
    ):
        inner.akr_tail_ready = True
        warmup_mhc_post_collapse_rmsnorm(HC, HIDDEN, device)
    logger.info(
        "amd_kernels mHC (%s): %d layers", "draft" if draft else "target", len(ready)
    )
