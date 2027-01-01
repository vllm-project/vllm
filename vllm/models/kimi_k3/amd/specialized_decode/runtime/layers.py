# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The layer kernels: each takes and returns what
``KimiDecoderLayer.forward`` does with AttnRes, ``(prefix_sum, block_residual,
prefix_delta)``.

- ``WholeLayer`` (KDA layers): K1 (AttnRes, in_proj, f_b, spec conv, the KDA
  recurrence, the gated norm) writes o_proj's input; K2 runs o_proj, its
  all-reduce, the MLP AttnRes and the latent MoE.
- ``FfnLayer`` (MLA layers): M1a (AttnRes, the query prologue, the KV write
  and, at DCP8, the query gather), AITER's decode, M1b (at DCP8 the LSE
  combine, W_UV and the gate), then K2.
- ``MlaOpsLayer`` (MLA layers M1 cannot serve, ``m1_reasons``): vLLM's AttnRes
  and MLA attention ops, then K2.
- ``dsa.DsaM1Layer`` (Kimi-K3.1's DSA layers, ``VLLM_KIMI_SD_DSA``): at DCP1
  vLLM's query, KV and indexer ops (or D1a / ``dsa_front``), ``dsa_attn``'s
  split sparse attention, then K2 merging its slices (W_UV and the gate in its
  M1b); at DCP8 vLLM's prologue and sparse attention, then K2 combining the
  ranks' partials.

Weights are views of the loaded parameters, taken at every launch.
"""

from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.kimi_k3.amd import akr_k1k2
from vllm.models.kimi_k3.amd.specialized_decode.levers import KDAK1, lever_on
from vllm.models.kimi_k3.amd.specialized_decode.runtime.runner import MonoRunner

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.models.kimi_k3.amd.specialized_decode.mono.dense_pair import (
        DensePairBuild,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.bf16_pack import PackedInput
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import Step
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dense_lookup import (
        DenseLookup,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import KdaRun


def k2_opt() -> int:
    """``K2Build.opt`` of the served K2s (``VLLM_KIMI_SD_K2_OPT_BITS``): -1 the
    build's default (``layer.K2_OPT``); else that default with only the given
    ``layer.K2_OPT_NEW`` bits (0: none of them); a given value may also carry
    ``layer.K2_OPT_MORE`` bits, which -1 leaves off. Unset: ``levers.switch``
    (the measured conc 1 deployment: every bit of both sets; else -1)."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import switch
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2

    bits = int(switch("VLLM_KIMI_SD_K2_OPT_BITS"), 0)
    if bits < 0:
        return k2.K2_OPT
    sel = k2.K2_OPT_NEW | k2.K2_OPT_MORE | k2.K2_OPT_EXPERIMENTAL
    if bits & ~sel:
        raise ValueError(f"VLLM_KIMI_SD_K2_OPT_BITS={bits}: bits outside {sel}")
    return (k2.K2_OPT & ~k2.K2_OPT_NEW) | bits


def k1_ar() -> dict:
    """K1's AttnRes build options (``VLLM_KIMI_SD_K1_AR``; bit-exact): the
    token roles up to ``kda.K1_TOK_ROWS`` rows (``ar_tok`` 3), the slice loads
    issued first (``ar_pre``) and in_proj's last chunks issued inside row group
    0's pass (``g1_early`` 1). Off: the build without them. Unset:
    ``levers.switch`` (on in the measured conc 1 deployment, else off)."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import switch

    if not int(switch("VLLM_KIMI_SD_K1_AR")):
        return {}
    return dict(ar_tok=3, ar_pre=True, g1_early=1)


def k1_xpad() -> dict:
    """K1's XRDY flags a 64 B line each (``VLLM_KIMI_SD_K1_XPAD``; bit-exact):
    8 CTAs' one-pair flags no longer share the line every CTA polls in the wait
    for x. Off: the build without it."""
    import vllm.envs as envs
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2

    if not envs.VLLM_KIMI_SD_K1_XPAD:
        return {}
    return dict(xrdy_at=k2.k1_xrdy_at())


def _k2_key(
    layer,
    runner: MonoRunner,
    tokens: int,
    reset: bool,
    m1b: bool = False,
    dsa=None,
    experts: bool = True,
    uv_bf16: bool = False,
):
    """``m1b``: an MLA layer's K2 that runs its M1b first (``runner.fuse_m1b``).
    ``dsa``: a DSA layer's ``DsaAttnBuild``, its M1b merging that launch's
    slices, or (not ``standalone``) running it first (``dsa.DsaM1Layer``).
    ``experts``: the routed experts in the launch (else up to the MoE front).
    ``uv_bf16``: M1b's W_UV bf16 (a DSA layer's at DCP8), not AITER's MXFP4."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2

    m = layer.mlp
    fused = (
        dict(
            m1b_qlen=runner.num_spec + 1,
            m1b_ranks=runner.dcp,
            m1b_off=runner.mla_post_off,
            m1b_splits=m1c_splits(runner, tokens),
            m1c=m1c_at(runner, tokens),
            uv_bf16=uv_bf16,
        )
        if m1b
        else {}
    )
    if dsa is not None and runner.dcp > 1:
        # DCP8: a (token, head group) item a CTA over the rank's CSR; M1b
        # pushes and combines its partials as without the stage
        assert m1b and dsa.groups == runner.dcp and dsa.splits == 1
        fused.update(dsa=2, dsa_p=1, dsa_groups=dsa.groups, uv_bf16=True)
    elif dsa is not None:
        assert m1b and runner.dcp == 1
        fused.update(
            # every token's own splits: M1b's combine over the whole step
            m1b_qlen=tokens,
            m1b_splits=dsa.splits,
            m1c=False,
            dsa=1 if dsa.standalone else 2,
            dsa_p=dsa.splits,
            dsa_fold=dsa.fold,
            dsa_qlen=dsa.qlen,
            dsa_ib=0 if dsa.standalone else dsa.ibatch,
            uv_bf16=True,
            part_fp32=dsa.part_fp32,
        )
    return k2.K2Build(
        tokens=tokens,
        nblocks=layer.prev_valid_blocks + (1 if reset else 0),
        reset=reset,
        eps=layer.mlp_res_norm.variance_epsilon,
        out_eps=layer.post_attention_layernorm.variance_epsilon,
        ln_eps=m.routed_expert_norm.variance_epsilon,
        experts=experts,
        timeline=getattr(runner, "k2_tl", None) is not None,
        opt=k2_opt(),
        **fused,
        **runner.fault,
    )


def m1c_at(runner: MonoRunner, width: int) -> bool:
    """``runner.m1c`` at this width: M1c's KV splits must share out evenly over
    the requests (qlen 4 has 80: a 12-row width, 3 requests, can't). DCP1 runs
    M1c only, so startup refuses a max_num_seqs with such a width
    (``runtime.step_reasons``)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import (
        mla_attn_geom,
    )

    q = runner.num_spec + 1
    return runner.m1c and mla_attn_geom.splits(q) % (width // q) == 0


def m1c_splits(runner: MonoRunner, width: int) -> int:
    """M1b's ``splits``: M1c's, when K2 runs it at this width (else 0)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import (
        mla_attn_geom,
    )

    return mla_attn_geom.splits(runner.num_spec + 1) if m1c_at(runner, width) else 0


def _k2(
    layer,
    runner: MonoRunner,
    core,
    prefix,
    blocks,
    reset=False,
    m1b_in=None,
    m1c_in=None,
    dsa=None,
    dsa_in=None,
    front=None,
    defer_final=False,
    join_key=None,
    terminal_out=None,
):
    """K2 from ``core`` (o_proj's input): ``prefix`` updated in place (written,
    when ``reset``), the MoE output returned. ``m1b_in``: ``mla_post``'s inputs,
    when this launch runs M1b and writes ``core`` itself; ``m1c_in``: M1c's
    (``mla_attn.host_args``'s), when it runs M1c before; ``dsa``: a DSA
    layer's ``DsaAttnBuild``, its slices M1b's o / lse (``_k2_key``), and
    ``dsa_in`` its inputs when this launch runs it. ``front``: (latent, top-16
    experts, weights) buffers of a launch up to the MoE front (no routed
    experts): it returns this rank's shared partial instead."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import HIDDEN
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

    m = layer.mlp
    ex = getattr(m.experts, "routed_experts", m.experts)
    w_up = m.routed_expert_up_proj.weight
    if not getattr(m.routed_output_transform, "row_sharded", False):
        w_up = w_up.narrow(0, runner.rank * moe.UP_N, moe.UP_N)
    # A regular join hands FINAL to the next layer. Only the terminal
    # join binds a standalone BF16 delta for the model output.
    if terminal_out is not None:
        assert join_key is not None and join_key.terminal
    out = torch.empty_like(prefix) if join_key is None else terminal_out
    uv_bf16 = m1b_in is not None and m1b_in["w_v_scale"] is None
    key = _k2_key(
        layer,
        runner,
        core.size(0),
        reset,
        m1b_in is not None,
        dsa,
        front is None,
        uv_bf16,
    )
    if dsa_in is not None and "pull_metadata" in dsa_in:
        from dataclasses import replace

        assert runner.pull is not None and dsa_in["pull_metadata"] is runner.pull.words
        key = replace(key, dsa_pull=True)
    if defer_final:
        from dataclasses import replace

        assert key.tokens == 8 and key.dsa == 2 and key.experts
        assert k2.k2_sent(key) and key.opt & k2.OPT_SENT_FINAL
        assert key.opt & k2.OPT_FIN_ONE
        key = replace(key, reduce=False)
    sel = k2.K2_OPT_NEW | k2.K2_OPT_MORE | k2.K2_OPT_EXPERIMENTAL
    logger.info_once(
        "Kimi-K3 specialized decode: K2 opt %d (VLLM_KIMI_SD_K2_OPT_BITS: %d of %d)",
        key.opt,
        key.opt & sel,
        sel,
    )
    if key.dsa_ib:
        logger.info_once(
            "Kimi-K3 specialized decode: DSA stage index loads ibatch %d "
            "(VLLM_KIMI_SD_DSA_IBATCH)",
            key.dsa_ib,
        )
    # amd_kernels K2 (VLLM_KIMI_AKR_K2=1) takes the launches without an MLA / DSA M1b
    tl = getattr(runner, "k2_tl", None)
    if getattr(runner, "akr_k2", None) is None or tl is not None:
        launch = k2.k2_launch
    else:

        def launch(key, **kw):
            if not akr_k1k2.k2_launch(runner, key, **kw):
                k2.k2_launch(key, **kw)

    params = dict(
        core=core,
        w_o=layer.self_attn.o_proj.weight,
        prefix=prefix,
        blocks=blocks,
        ares_nw=layer.mlp_res_norm.weight,
        ares_qk=layer.mlp_res_proj.weight.view(HIDDEN),
        in_nw=layer.post_attention_layernorm.weight,
        w_gate=m.gate.weight,
        bias=m.gate.e_score_correction_bias,
        w_ld=m.routed_expert_down_proj.weight,
        w_sgu=m.shared_experts.gate_up_proj.weight,
        w_sd=m.shared_experts.down_proj.weight,
        w13=ex.w13_weight,
        w13s=ex.w13_weight_scale,
        w2=ex.w2_weight,
        w2s=ex.w2_weight_scale,
        ln_w=m.routed_expert_norm.weight,
        w_up=w_up,
        out=out,
        layer=128 + layer.layer_idx,
        m1b_in=m1b_in,
        dsa_in=dsa_in,
    )
    if join_key is not None:
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import DsaEntry

        assert defer_final and m1c_in is None and front is None and tl is None
        return DsaEntry.prepare(join_key, key, params)
    launch(
        key,
        tl=None if tl is None else tl.record(layer.layer_idx),
        **params,
        m1c_in=m1c_in,
        front=front,
        **runner.launch_args(),
        **runner.peer_args(),
    )
    return out


def compile_build(key) -> None:
    """Compiles one launch's kernel (a ``K2Build``, ``KdaPreBuild``,
    ``MlaPreBuild``, ``MlaPostBuild``, ``DsaAttnBuild``, ``DsaPreBuild`` or
    ``DsaFrontBuild``) without running it:
    FlyDSL's compile-only mode returns before the launch."""
    import os

    from vllm.models.kimi_k3.amd.specialized_decode.mono import dense, dense_pair
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import (
        dsa_attn,
        dsa_front,
        dsa_pre,
        kda,
        mla,
        mla_back,
    )

    mod = {
        dense.DenseBuild: dense,
        dense_pair.DensePairBuild: dense_pair,
        dsa_attn.DsaAttnBuild: dsa_attn,
        dsa_front.DsaFrontBuild: dsa_front,
        dsa_pre.DsaPreBuild: dsa_pre,
        kda.KdaPreBuild: kda,
        k2.K2Build: k2,
        mla.MlaPreBuild: mla,
        mla_back.MlaPostBuild: mla_back,
    }[type(key)]
    launch = mod.build(key)
    # FlyDSL's compile-only switch has no FLYDSL_ prefix
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        launch(*[0] * len(mod.ABI.names), stream=torch.cuda.current_stream())
    finally:
        if old is None:
            del os.environ["COMPILE_ONLY"]
        else:
            os.environ["COMPILE_ONLY"] = old


class _Layer:
    def __init__(self, layer, runner: MonoRunner, width: int):
        self.layer = layer
        self.runner = runner
        self.width = width
        # the step's first launch bumps the epoch (a graph captures it)
        self.first = layer.layer_idx == runner.first_layer

    def builds(self) -> list:
        """The builds this layer launches at its width, compiled before capture."""
        reset = getattr(self.layer, "is_block_write_layer", False)
        return [_k2_key(self.layer, self.runner, self.width, reset)]


class WholeLayer(_Layer):
    dense_tail: tuple[Any, dict[str, torch.Tensor]] | None = None

    paired_dense: tuple["DensePairBuild", torch.Tensor, "PackedInput"] | None = None

    dense_head: "KdaRun | None" = None
    dense_lookup: "DenseLookup | None" = None

    def prepare_dense_pair(self, cpu_group) -> None:
        """Agree before capture. Every rank can still run the two launches."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono import dense_pair
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.bf16_pack import (
            PackedInput,
        )
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

        assert self.first and self.dense_tail is not None
        key = dense_pair.option(self._k1_key(8, 10, False), self.dense_tail[0])
        if not tp_agree(key is not None, cpu_group):
            logger.info("K31_DENSE_PAIR unavailable for this KDA layout")
            return
        assert key is not None
        ready = None
        try:
            packed = PackedInput.prepare(self.input_weight())
            compile_build(key)
            arena = torch.zeros(
                dense_pair.work_bytes(key),
                dtype=torch.uint8,
                device=self.runner.scratch.device,
            )
            ready = key, arena, packed
        except Exception as exc:
            logger.warning("K31_DENSE_PAIR setup failed (%s)", exc)
        if tp_agree(ready is not None, cpu_group):
            assert ready is not None
            self.paired_dense = ready
            logger.info("K31_DENSE_PAIR enabled on layer zero")

    def enable_dense_tail(self) -> None:
        """Keep the ordinary dense parameters for prefill and fallback."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono.dense import DenseBuild
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import pack

        layer = self.layer
        assert layer.layer_idx == 0 and self.width == 8
        key = DenseBuild(
            eps=layer.mlp_res_norm.variance_epsilon,
            out_eps=layer.post_attention_layernorm.variance_epsilon,
        )
        self.dense_tail = (
            key,
            {
                "w_o": layer.self_attn.o_proj.weight,
                "ares_nw": layer.mlp_res_norm.weight,
                "ares_qk": layer.mlp_res_proj.weight.view(-1),
                "in_nw": layer.post_attention_layernorm.weight,
                "w_gu": pack(layer.mlp.gate_up_proj.weight),
                "w_down": pack(layer.mlp.down_proj.weight),
            },
        )

    def input_weight(self):
        return self.layer.self_attn.in_proj_qkvgfab.weight

    def _k1_key(self, qlen: int, state_len: int, delta: bool):
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda

        layer = self.layer
        attn = layer.self_attn
        return kda.KdaPreBuild(
            tokens=self.width,
            qlen=qlen,
            nblocks=layer.prev_valid_blocks,
            delta=delta,
            state_len=state_len,
            eps=layer.self_attention_res_norm.variance_epsilon,
            out_eps=layer.input_layernorm.variance_epsilon,
            onorm_eps=attn.o_norm.eps,
            lower_bound=attn.gate_lower_bound,
            write_idx=layer.block_write_idx if layer.is_block_write_layer else -1,
            stream_states=lever_on(KDAK1),
            ring=attn.use_kda_replayssm and qlen > 1,
            **k1_ar(),
            **k1_xpad(),
        )

    def builds(self) -> list:
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda

        q = self.runner.num_spec + 1
        if self.layer.layer_idx == 0:
            k1 = self._k1_key(q, kda.CONV_W - 1 + self.runner.num_spec, False)
            return [k1] if self.dense_tail is None else [k1, self.dense_tail[0]]
        # the conv state keeps CONV_W - 1 + num_spec entries; a layer after
        # another always has a pending delta
        k1 = self._k1_key(q, kda.CONV_W - 1 + self.runner.num_spec, True)
        return [k1, *super().builds()]

    def caches(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The conv state as [slots, dim, state_len] (a view) and the recurrent
        state."""
        conv_state, rstate = self.layer.self_attn.kv_cache
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        return conv_state, rstate

    def launch(self, step: "Step", positions, prefix_sum, block_residual, prefix_delta):
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda

        layer, runner = self.layer, self.runner
        attn = layer.self_attn
        m: Any = step.attn_metadata[attn.prefix]
        if self.first and not step.epoch_started:
            runner.step_begin()
        conv_state, rstate = self.caches()
        s = prefix_sum.size(0)
        # ReplaySSM keeps one state slot a request for the whole window
        qlen = runner.num_spec + 1
        key = self._k1_key(qlen, conv_state.size(-1), prefix_delta is not None)
        if self.paired_dense is not None and self.dense_tail is not None:
            from vllm.models.kimi_k3.amd.specialized_decode.mono import dense_pair

            pair, arena, packed = self.paired_dense
            tail, weights = self.dense_tail
            if prefix_sum.is_contiguous() and dense_pair.option(key, tail) == pair:
                prefix = torch.empty_like(prefix_sum)
                out = torch.empty_like(prefix)
                params = dict(
                    key=pair,
                    runner=runner,
                    arena=arena,
                    prefix=prefix_sum,
                    blocks=block_residual,
                    weights=weights,
                    tail_prefix=prefix,
                    tail_out=out,
                    in_nw=layer.input_layernorm.weight,
                    w_in=packed.for_weight(self.input_weight()),
                    w_fb=attn.f_b_proj.weight,
                    conv_w=attn.conv1d.weight.view(kda.QKV, 4),
                    conv_state=conv_state,
                    a_log=attn.A_log,
                    dt_bias=attn.dt_bias,
                    on_w=attn.o_norm.weight,
                    rstate=rstate,
                    st_idx=m.spec_state_indices_tensor,
                    num_acc=m.num_accepted_tokens,
                )
                if self.dense_head is not None and self.dense_head.takes_dense(step):
                    from .runs import DenseEntry

                    panel = None
                    if self.dense_lookup is not None and step.dense_panel is not None:
                        hidden, candidate = step.dense_panel
                        if hidden is prefix_sum:
                            panel = candidate
                    entry = DenseEntry(self.dense_head, params, panel)
                    return prefix, block_residual, entry
                dense_pair.launch(**params)
                return prefix, block_residual, out
        core = None
        if (
            layer.layer_idx != 0
            and getattr(runner, "akr_k1", None) is not None
            and not key.ring
        ):
            # amd_kernels K1 (VLLM_KIMI_AKR_K1=1); None: the stock launch below
            # (its qlen is the state indices' width: one slot under the ring)
            core = akr_k1k2.k1_launch(
                self,
                step,
                prefix_sum,
                block_residual,
                prefix_delta,
                attn,
                m,
                conv_state,
                rstate,
            )
        if core is None:
            if key.xrdy_at:
                logger.info_once(
                    "Kimi-K3 specialized decode: K1 XRDY flags a line each at %d "
                    "(VLLM_KIMI_SD_K1_XPAD)",
                    key.xrdy_at,
                )
            if key.ar_tok or key.ar_pre or key.g1_early:
                logger.info_once(
                    "Kimi-K3 specialized decode: K1 AttnRes ar_tok %d (<= %d rows) "
                    "ar_pre %d g1_early %d (VLLM_KIMI_SD_K1_AR)",
                    key.ar_tok,
                    kda.K1_TOK_ROWS,
                    key.ar_pre,
                    key.g1_early,
                )
            core = prefix_sum.new_empty(s, kda.PROJ)
            kda.kda_pre(
                key,
                prefix=prefix_sum,
                delta=prefix_delta,
                blocks=block_residual,
                ares_nw=layer.self_attention_res_norm.weight,
                ares_qk=layer.self_attention_res_proj.weight.view(kda.HIDDEN),
                in_nw=layer.input_layernorm.weight,
                w_in=self.input_weight(),
                w_fb=attn.f_b_proj.weight,
                conv_w=attn.conv1d.weight.view(kda.QKV, 4),
                conv_state=conv_state,
                a_log=attn.A_log,
                dt_bias=attn.dt_bias,
                on_w=attn.o_norm.weight,
                rstate=rstate,
                st_idx=m.spec_state_indices_tensor,
                num_acc=m.num_accepted_tokens,
                core_out=core,
                layer=layer.layer_idx,
                ring=attn.replayssm_ring if key.ring else None,
                **runner.launch_args(),
            )
        if self.dense_tail is not None:
            from vllm.models.kimi_k3.amd.specialized_decode.mono import dense

            build, weights = self.dense_tail
            prefix = torch.empty_like(prefix_sum)
            out = torch.empty_like(prefix)
            dense.launch(build, runner, core, block_residual, weights, prefix, out)
            return prefix, block_residual, out
        if layer.layer_idx == 0:
            from vllm.models.kimi_k3.amd.linear import _apply_attn_res

            # Same dense tail and reduction order as forward_attn_residual.
            # K1 has written the original embedding to block 0. The reduced
            # attention output starts the next prefix, with no pending delta.
            prefix_sum = attn.o_proj(core)[0]
            hidden = _apply_attn_res(
                prefix_sum,
                block_residual,
                layer.mlp_res_proj,
                layer.mlp_res_norm,
                1,
                output_norm=layer.post_attention_layernorm,
                quant_key=layer.mlp.get_input_quant_key(),
            )
            return prefix_sum, block_residual, layer.mlp(hidden)
        if layer.is_block_write_layer:
            # the prefix restarts at the attention's output
            prefix_sum = torch.empty_like(prefix_sum)
            out = _k2(layer, runner, core, prefix_sum, block_residual, reset=True)
        else:
            out = _k2(layer, runner, core, prefix_sum, block_residual)
        return prefix_sum, block_residual, out


class FfnLayer(_Layer):
    def __init__(self, layer, runner: MonoRunner, width: int):
        super().__init__(layer, runner, width)
        self.wrapper = layer.self_attn.mla_attn

    def _m1a_key(self, delta: bool, qheads: int | None = None):
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import mla

        layer, w = self.layer, self.wrapper
        if qheads is None:
            qheads = self._cprr_heads()
        return mla.MlaPreBuild(
            tokens=self.width,
            nblocks=layer.prev_valid_blocks,
            delta=delta,
            eps=layer.self_attention_res_norm.variance_epsilon,
            out_eps=layer.input_layernorm.variance_epsilon,
            q_eps=w.q_a_layernorm.variance_epsilon,
            kv_eps=w.kv_a_layernorm.variance_epsilon,
            ranks=self.runner.dcp,
            peer_off=self.runner.mla_peer_off,
            qheads=qheads,
            qbf16=m1c_at(self.runner, self.width),
        )

    def _cprr_heads(self) -> int:
        """The head count AITER's cprr decode pads the gathered query to, 0 if
        it doesn't pad. The warm-up's guess; ``launch`` reads the step's."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import NH
        from vllm.v1.attention.backends.mla import rocm_aiter_mla as am

        n = self.runner.dcp * NH
        asm = am._asm_dcp_verify_configured(
            self.runner.dcp, self.runner.interleave, True
        )
        if not asm or self.runner.num_spec + 1 < am._MIN_CPRR_QLEN:
            return 0
        heads = am._asm_dcp_verify_heads(n)
        return heads if heads > n else 0

    def _m1b_key(self, qlen: int):
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import mla_back

        return mla_back.MlaPostBuild(
            tokens=self.width,
            qlen=qlen,
            ranks=self.runner.dcp,
            peer_off=self.runner.mla_post_off,
            splits=m1c_splits(self.runner, self.width),
        )

    def builds(self) -> list:
        # a layer after another always has a pending delta
        if self.runner.fuse_m1b:
            k2 = _k2_key(self.layer, self.runner, self.width, False, True)
            return [self._m1a_key(True), k2]
        m1b = self._m1b_key(self.runner.num_spec + 1)
        return [self._m1a_key(True), m1b, *super().builds()]

    def caches(self) -> torch.Tensor:
        """The fp8 MLA cache [blocks, block_size, 576]."""
        return self.wrapper.mla_attn.kv_cache

    def launch(self, step: "Step", positions, prefix_sum, block_residual, prefix_delta):
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import mla as m1
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import mla_back
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import HIDDEN
        from vllm.models.kimi_k3.amd.specialized_decode.runtime import mla
        from vllm.platforms import current_platform

        layer, w, runner = self.layer, self.wrapper, self.runner
        a = w.mla_attn
        if self.first:
            runner.step_begin()
        md, _, kv_cache, slots = mla.context(w)
        w_qkv, w_g = mla.qkv_gate_weights(w)
        s = prefix_sum.size(0)
        m1c = m1c_at(runner, self.width)
        # AITER's cprr pad (e.g. 96 -> 128 heads) M1a writes in place of
        # forward_mqa's copy (mla.attend hands it over)
        qh = md.decode.asm_decode_num_heads if runner.dcp > 1 else 0
        qh = qh if qh > runner.dcp * m1.NH else 0
        q8 = prefix_sum.new_empty(
            s, qh or runner.dcp * m1.NH, m1.ENTRY,
            dtype=torch.bfloat16 if m1c else current_platform.fp8_dtype(),
        )  # fmt: skip
        gate = prefix_sum.new_empty(s, m1.GROWS)
        m1.mla_pre(
            self._m1a_key(prefix_delta is not None, qh),
            prefix=prefix_sum,
            delta=prefix_delta,
            blocks=block_residual,
            ares_nw=layer.self_attention_res_norm.weight,
            ares_qk=layer.self_attention_res_proj.weight.view(HIDDEN),
            in_nw=layer.input_layernorm.weight,
            w_qkv=w_qkv,
            w_g=w_g,
            q_nw=w.q_a_layernorm.weight,
            kv_nw=w.kv_a_layernorm.weight,
            w_qb=w.q_b_proj.weight,
            w_k=a.W_K,
            w_k_scale=a.W_K_scale,
            kv_cache=kv_cache,
            slots=slots[:s],
            gate_out=gate,
            q_out=q8,
            layer=layer.layer_idx,
            **runner.launch_args(),
            **runner.peer_args(),
        )
        # DCP1: K2 runs the attention (M1c), its KV splits' partials split 0's views
        m1c_in = None
        if m1c:
            m1c_in, po, pl = mla.m1c_inputs(w, q8, kv_cache, md)
            o, lse = po[0], pl[0]
        else:
            o, lse = mla.attend(w, q8, kv_cache, md)
        core = torch.empty_like(gate)
        m1b_in = dict(
            o=o,
            lse=lse,
            seq_lens=md.decode.seq_lens,
            qsl=md.query_start_loc,
            w_v=a.W_V,
            w_v_scale=a.W_V_scale,
            gate=gate,
        )
        if runner.fuse_m1b:
            out = _k2(
                layer, runner, core, prefix_sum, block_residual, m1b_in=m1b_in,
                m1c_in=m1c_in,
            )  # fmt: skip
            return prefix_sum, block_residual, out
        mla_back.mla_post(
            self._m1b_key(runner.num_spec + 1),
            core=core,
            layer=layer.layer_idx,
            **m1b_in,
            **runner.launch_args(),
            **runner.peer_args(),
        )
        out = _k2(layer, runner, core, prefix_sum, block_residual)
        return prefix_sum, block_residual, out


class MlaOpsLayer(_Layer):
    """An MLA layer whose attention runs as vLLM's ops (o_proj's input), then
    K2: for deployments M1 cannot serve."""

    def launch(self, step: "Step", positions, prefix_sum, block_residual, prefix_delta):
        from vllm.models.kimi_k3.amd.linear import _apply_attn_res

        layer = self.layer
        if self.first:
            self.runner.step_begin()
        hidden_states = _apply_attn_res(
            prefix_sum,
            block_residual,
            layer.self_attention_res_proj,
            layer.self_attention_res_norm,
            layer.prev_valid_blocks,
            delta=prefix_delta,
            output_norm=layer.input_layernorm,
            quant_key=layer.self_attn.get_input_quant_key(),
        )
        core = layer.self_attn.mla_attn.forward(
            positions, hidden_states, skip_o_proj=True
        )
        out = _k2(layer, self.runner, core, prefix_sum, block_residual)
        return prefix_sum, block_residual, out
