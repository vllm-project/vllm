# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Kimi-K3 specialized decode executor (layer mode): one routing decision per
step, then the layer kernels inside the stock layer loop.

Built by the model state once the weights are loaded (``KimiK3ModelState``): checks
the loaded weights, builds the per-rank launch state (``runner``) and the layer
kernels of every width, and compiles every build, before memory profiling and graph
capture. ``prepare_kv`` binds it to every KV cache vLLM allocates. Each step
``plan`` returns a ``Step`` or None; ``Step.layer(i)`` is the kernel replacing
decoder layer i (None for vLLM's layers). Weight reloads are not supported."""

import os
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, NamedTuple

import torch

from vllm.config import CUDAGraphMode
from vllm.distributed import get_dcp_group, get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.mono.abi import FAILED
from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
    DCP,
    FFN,
    WHOLE,
    DecodeConfig,
    dsa_model,
    layer_kinds,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import (
    AUTO,
    OFF,
    DsaM1Layer,
    WideDsaLayer,
    dsa_reasons,
    wide_dsa_modes,
    width_served,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import (
    mode as dsa_mode,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.guards import (
    FailStop,
    cache_reasons,
    dense_tail_reasons,
    mla_weight_reasons,
    weight_reasons,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import (
    FfnLayer,
    MlaOpsLayer,
    WholeLayer,
    compile_build,
    m1c_at,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree
from vllm.models.kimi_k3.amd.specialized_decode.runtime.runner import MonoRunner
from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import (
    KdaRun,
    RunMember,
    Runs,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import (
    install as install_runs,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.wide import (
    WideLayer,
    WideRuntime,
)

logger = init_logger(__name__)

Kernel = (
    WholeLayer
    | FfnLayer
    | MlaOpsLayer
    | DsaM1Layer
    | WideDsaLayer
    | WideLayer
    | KdaRun
    | RunMember
)


class Step(NamedTuple):
    """A planned step: ``width`` rows of whole uniform spec-verify requests."""

    width: int
    attn_metadata: Mapping[str, Any]  # by layer name
    kernels: Mapping[int, Kernel]  # by decoder layer, at this width

    epoch_started: bool = False
    dense_panel: tuple[torch.Tensor, torch.Tensor] | None = None

    def embed(self, model, ids: torch.Tensor):
        """The local copy returned to this forward owns the epoch increment."""
        first = self.kernels.get(0)
        if (
            self.width == 8
            and not self.epoch_started
            and isinstance(first, WholeLayer)
            and first.first
            and first.dense_tail is not None
            and model.start_layer == 0
            and first.layer is model.layers[0]
            and os.getenv("K31_EMBED_EPOCH") == "1"
        ):
            from vllm.models.kimi_k3.amd.specialized_decode.runtime.embedding import (
                try_embed,
            )

            if first.dense_lookup is not None:
                pair = first.dense_lookup.embed(self, first, model.embed_tokens, ids)
                if pair is not None:
                    logger.info_once("K31_DENSE_LOOKUP fused target embedding")
                    return pair[0], self._replace(epoch_started=True, dense_panel=pair)
            hidden = try_embed(ids, model.embed_tokens, first.runner)
            if hidden is not None:
                logger.info_once(
                    "K31_EMBED_EPOCH fused target embedding and step start"
                )
                return hidden, self._replace(epoch_started=True)
        return model.embed_input_ids(ids), self

    def layer(self, idx: int) -> Callable | None:
        """The kernel replacing decoder layer idx in this step, or None (vLLM's)."""
        kernel = self.kernels.get(idx)
        return None if kernel is None else partial(kernel.launch, self)


def step_reason(
    attn_metadata,
    kda_prefix: str,
    width: int,
    mla_prefix: str = "",
    q: int | None = None,
) -> str | None:
    """None if a step's KDA and MLA metadata (identical on every TP rank) are a
    pure spec-verify step of whole uniform requests of ``q`` rows (the
    speculative tokens + 1; needed with ReplaySSM, whose state indices are
    [R, 1]) filling ``width`` rows, else why not."""
    if not isinstance(attn_metadata, dict):
        return "no metadata"
    m: Any = attn_metadata.get(kda_prefix)
    if m is None or m.spec_sequence_masks is None:
        return "not spec-verify"
    if m.num_prefills or m.num_decodes or m.num_spec_decodes < 1:
        return "not pure decode"
    rows = m.spec_state_indices_tensor.size(-1)
    if getattr(m, "replayssm_commit", None) is not None:
        # ReplaySSM keeps one state slot a request: its rows are the window's
        rows = q
    if (
        rows is None
        or (q is not None and rows != q)
        or m.uniform_spec_sequence_length != rows
        or m.num_spec_decodes * rows != width
    ):
        return "not uniform"
    q = rows
    if mla_prefix:
        a: Any = attn_metadata.get(mla_prefix)
        if a is None or a.decode is None:
            return "no MLA decode metadata"
        if a.num_prefills or a.num_decode_tokens != width:
            return "MLA: not pure decode"
        if a.decode.max_qo_len != q:
            return "MLA: not uniform"
        # Gluon serves bf16 caches only; M1a hands AITER an fp8 query
        if getattr(a.decode, "use_gluon_decode", False) or getattr(
            a.decode, "use_gluon_verify", False
        ):
            return "MLA: Gluon decode"
    return None


def agree(reasons: list[str], group, what: str) -> None:
    """Raises on every TP rank if any rank has ``reasons``: a rank that refused
    alone would leave the others spinning in-kernel."""
    if not tp_agree(not reasons, group):
        why = "; ".join(reasons) if reasons else "another TP rank refused"
        raise ValueError(
            f"Kimi-K3 specialized decode does not support {what}: {why} "
            "(decode_backend=auto runs vLLM's decode)"
        )


class SpecializedDecode:
    """The executor: builds the layer kernels, binds them to each KV cache and
    plans every step."""

    # consecutive KDA layers as one launch (VLLM_KIMI_SD_RUN); None: none
    runs: Runs | None = None

    def __init__(self, backbone, config: DecodeConfig):
        tp, dcp = get_tp_group(), get_dcp_group()
        dense = tp_agree(os.environ.get("K31_DENSE_PREFIX") == "1", tp.cpu_group)
        dense_tail = dense and tp_agree(
            os.environ.get("K31_DENSE_TAIL") == "1", tp.cpu_group
        )
        if dense and (
            tp.world_size != 8
            or backbone.start_layer != 0
            or backbone.config.first_k_dense_replace != 1
            or not backbone.config.is_kda_layer(0)
            or not dsa_model(backbone.config)
            or dcp.world_size != 1
            or config.q != 8
            or config.widths != (8,)
            or config.wide
            or not backbone.layers[0].use_attn_residuals
            or not backbone.layers[0].is_block_write_layer
            or backbone.layers[0].prev_valid_blocks != 0
            or backbone.layers[0].block_write_idx != 0
            or backbone.layers[0].self_attn.get_input_quant_key() is not None
            or backbone.layers[0].self_attn.use_kda_replayssm
            or getattr(backbone.layers[0].self_attn, "use_recoverssm", False)
            or backbone.layers[0]._akr_attn_deferred
            or backbone.layers[0]._akr_mlp_deferred
        ):
            # Fail on every rank via the existing weight agreement below.
            reasons = [
                (
                    "K31_DENSE_PREFIX requires K3.1 C1 K7 TP8 DCP1, BF16 inputs, "
                    "full reductions and the standard KDA state layout"
                )
            ]
        elif dense:
            reasons = weight_reasons(backbone, dense_prefix=True)
            if dense_tail:
                reasons.extend(dense_tail_reasons(backbone.layers[0]))
        else:
            reasons = weight_reasons(backbone)
        if dcp.world_size > 1 and (
            dcp.world_size != DCP or dcp.rank_in_group != tp.rank_in_group
        ):
            reasons.append(
                f"DCP{dcp.world_size} rank {dcp.rank_in_group} on TP rank "
                f"{tp.rank_in_group} (the DCP group must be the TP group)"
            )
        agree(reasons, tp.cpu_group, "the loaded weights")
        self.backbone, self.config = backbone, config
        kinds = {
            i: kind
            for i, kind in layer_kinds(backbone.config).items()
            if backbone.start_layer <= i < backbone.end_layer
        }
        ffn = [i for i, kind in kinds.items() if kind == FFN]
        # DSA layers (Kimi-K3.1) are no M1 layers: vLLM's sparse attention ops,
        # then K2, at DCP1 too
        m1 = config.m1 and bool(ffn) and not dsa_model(backbone.config)
        if m1:
            why = mla_weight_reasons(backbone)
            m1 = tp_agree(not why, tp.cpu_group)
            if not m1 and dcp.world_size == 1:
                # DCP1 runs M1c only (``runtime.step_reasons``)
                agree(why or ["another TP rank's MLA layers"], tp.cpu_group,
                      "DCP1 without M1")  # fmt: skip
            if not m1:
                logger.info(
                    "Kimi-K3 specialized decode: the MLA layers run vLLM's "
                    "attention ops, then K2 (M1 does not support: %s)",
                    "; ".join(why) if why else "another TP rank's MLA layers",
                )
        runner = self.runner = MonoRunner(next(backbone.parameters()).device, m1=m1)
        runner.num_spec = config.q - 1
        runner.interleave = config.interleave
        runner.first_layer = 0 if dense else min(kinds)
        whole = [i for i, kind in kinds.items() if kind == WHOLE]
        runner.kda_prefix = backbone.layers[whole[0]].self_attn.prefix
        if m1:
            # the M1 layers' metadata: their MLAAttention's
            wrapper = backbone.layers[ffn[0]].self_attn.mla_attn
            runner.mla_prefix = wrapper.mla_attn.layer_name
        runner.dsa_layers = tuple(ffn)
        dsa = self._dsa_widths(ffn, config.widths)
        # a wide step's DSA layers where the narrow ones run the DSA path, per
        # width (``dsa.wide_dsa_modes``; default aiter at 32 rows, vLLM's DSA
        # layers at 64; at DCP8 too)
        wide_modes = wide_dsa_modes(config.wide) if dsa else {}
        wide_dsa = [
            w for w in config.wide if w in wide_modes and width_served(runner, w)
        ]
        mla_kernel = FfnLayer if m1 else MlaOpsLayer
        self.kernels: dict[int, dict[int, Kernel]] = {
            w: {
                i: (
                    WholeLayer
                    if kind == WHOLE
                    else DsaM1Layer
                    if w in dsa
                    else mla_kernel
                )(backbone.layers[i], runner, w)
                for i, kind in kinds.items()
            }
            for w in config.widths
        }
        if dense:
            # Keep layer zero outside 'kinds' so runs start on the first MoE.
            first = WholeLayer(backbone.layers[0], runner, 8)
            if dense_tail:
                first.enable_dense_tail()
                logger.info("K31_DENSE_TAIL enabled for the first KDA layer")
            self.kernels[8][0] = first
            logger.info("K31_DENSE_PREFIX enabled for the first KDA layer")
        self.kda: list[WholeLayer] = [
            k for k in self.kernels[config.widths[0]].values()
            if isinstance(k, WholeLayer)
        ]  # fmt: skip
        # Kimi-K3.1 steps past MAX_ROWS: the KDA layers' wide launches, the DSA
        # layers dsa_front + K2 between them at the VLLM_KIMI_SD_WIDE_DSA widths
        # (else vLLM's), the other layers vLLM's
        self.wide: WideRuntime | None = None
        if config.wide:
            # VLLM_KIMI_SD_WIDE_LAYERS (debugging): the KDA layers served wide
            # (the others run vLLM's layer at the wide widths)
            only = os.environ.get("VLLM_KIMI_SD_WIDE_LAYERS")
            wide = [i for i in whole if not only or str(i) in only.split(",")]
            if wide:
                self.wide = WideRuntime(backbone, wide, config.wide, config.q)
            for w in config.wide:
                by: dict[int, Kernel] = {}
                if self.wide is not None:
                    by.update({i: WideLayer(self.wide, i, w) for i in wide})
                if w in wide_dsa:
                    wd = {
                        i: WideDsaLayer(backbone.layers[i], runner, w, wide_modes[w])
                        for i in ffn
                    }
                    # the runner's epoch: once a step, before its first launch
                    for i, k in wd.items():
                        k.first = i == min(ffn)
                    by.update(wd)
                if by:
                    self.kernels[w] = by
        self.mla: list[FfnLayer] = [
            k for k in self.kernels[config.widths[0]].values()
            if isinstance(k, FfnLayer)
        ]  # fmt: skip
        from .tiled import prepare

        prepare(self.kernels, config, runner.dcp, logger)
        builds = {
            b for by in self.kernels.values() for k in by.values() for b in k.builds()
        }
        for build in builds:
            compile_build(build)
        if dense_tail and tp_agree(
            os.environ.get("K31_DENSE_PAIR") == "1", tp.cpu_group
        ):
            pair_layer = self.kernels[8][0]
            assert isinstance(pair_layer, WholeLayer)
            pair_layer.prepare_dense_pair(tp.cpu_group)
        self.runs = install_runs(self, kinds)
        if 8 in dsa and runner.dcp == 1 and runner.world == 8:
            from .pull import configure
            from .runs import configure_joins

            configure(runner, self.kernels[8], tp.cpu_group)
            configure_joins(
                runner,
                self.kernels[8],
                tp.cpu_group,
                getattr(backbone, "aux_hidden_state_layers", ()),
            )
            if tp_agree(
                os.getenv("K31_DENSE_LOOKUP") == "1"
                and os.getenv("K31_EMBED_EPOCH") == "1"
                and dense_tail,
                tp.cpu_group,
            ):
                from .dense_lookup import configure_lookup

                lookup_layer = self.kernels[8][0]
                assert isinstance(lookup_layer, WholeLayer)
                configure_lookup(lookup_layer, backbone.embed_tokens, tp.cpu_group)
                if lookup_layer.dense_lookup is not None:
                    from .dense_nf12 import configure as configure_dense_nf12

                    configure_dense_nf12(lookup_layer, tp.cpu_group)
        self.failstop = FailStop(
            runner.health[FAILED : FAILED + 1], runner.rank, tp.world_size, tp.cpu_group
        )
        # (data_ptr, numel) of the first KDA layer's state prepare_kv bound
        self._kv: tuple[int, int] | None = None
        m1c = [w for w in config.widths if m1c_at(runner, w)]
        mla = f"M1 (M1c in K2 at widths {m1c})" if m1c else "M1"
        if not m1 and dsa:
            dk = self.kernels[dsa[0]][ffn[0]]
            split_key = dk.key  # type: ignore[union-attr]
            if split_key is None:
                mla = (
                    f"DSA at DCP{runner.dcp}: the LSE combine in K2 at widths "
                    f"{dsa + wide_dsa}; else vLLM's ops"
                )
            else:
                how = "its own launch" if split_key.standalone else "in K2"
                how += ", the top-k fold" if split_key.fold else ""
                pre = (
                    "D1a, the indexer's scoring, " if getattr(dk, "pre", False) else ""
                )
                if getattr(dk, "front", None) is not None:
                    pre = "dsa_front (the prologue, indexer scoring and top-k), "
                mla = (
                    f"{pre}DSA split-K attention ({split_key.splits} splits, {how}), "
                    f"then K2, at widths {dsa + wide_dsa}; else vLLM's ops"
                )
        elif not m1:
            mla = "vLLM's ops"
        logger.info(
            "Kimi-K3 specialized decode: %d layers (MLA: %s), widths %s, %d "
            "builds; other steps run vLLM's decode",
            len(kinds),
            mla,
            list(config.widths),
            len(builds),
        )

    def _dsa_widths(self, ffn: list[int], widths) -> list[int]:
        """The widths whose DSA layers run ``DsaM1Layer`` (``VLLM_KIMI_SD_DSA``):
        every TP rank's DSA layers served (``dsa.dsa_reasons``), whole requests a
        step whose slices fit the grid. ``auto`` logs why not and runs vLLM's
        ops, ``split`` raises."""
        runner, cpu = self.runner, get_tp_group().cpu_group
        mode = dsa_mode()
        if mode == OFF or not ffn or not dsa_model(self.backbone.config):
            return []
        why = list(
            dict.fromkeys(
                r for i in ffn for r in dsa_reasons(runner, self.backbone.layers[i])
            )
        )
        if not tp_agree(not why, cpu):
            why = why or ["another TP rank's DSA layers"]
            if mode != AUTO:
                raise ValueError(
                    f"Kimi-K3 specialized decode: VLLM_KIMI_SD_DSA={mode} does not "
                    "support: " + "; ".join(why) + " (VLLM_KIMI_SD_DSA=off runs "
                    "vLLM's attention ops)"
                )
            logger.info(
                "Kimi-K3 specialized decode: the DSA layers run vLLM's attention "
                "ops (VLLM_KIMI_SD_DSA=auto: %s)",
                "; ".join(why),
            )
            return []
        served = [w for w in widths if width_served(runner, w)]
        if not served:
            reason = (
                f"VLLM_KIMI_SD_DSA={mode} serves whole requests of "
                f"{runner.num_spec + 1} rows whose slices fit the grid, none of "
                f"the widths {list(widths)}"
            )
            if mode != AUTO:
                raise ValueError(f"Kimi-K3 specialized decode: {reason}")
            logger.info(
                "Kimi-K3 specialized decode: the DSA layers run vLLM's attention "
                "ops (%s)",
                reason,
            )
        return served

    def _kv_key(self) -> tuple[int, int] | None:
        state = self.kda[0].layer.self_attn.kv_cache
        if not isinstance(state, (list, tuple)) or len(state) != 2:
            return None
        if state[1].numel() == 0:
            return None
        return state[1].data_ptr(), state[1].numel()

    def prepare_kv(self, kv_cache_config=None) -> None:
        """Checks and binds the KDA states and MLA caches vLLM just bound (the
        CUDA-graph memory profiling cache, then the real one). The wide launches
        read each KDA layer's metadata by its KV cache group (`kv_cache_config`)."""
        self._kv = None
        if self._kv_key() is None:
            return
        caches = {k.layer.self_attn.prefix: k.caches() for k in self.kda}
        caches.update({k.wrapper.mla_attn.layer_name: k.caches() for k in self.mla})
        reasons = cache_reasons(caches)
        if self.wide is not None:
            reasons += self.wide.state_reasons()
        agree(reasons, get_tp_group().cpu_group, "the KV caches")
        if self.wide is not None:
            self.wide.prepare_kv(kv_cache_config)
        self._kv = self._kv_key()

    def plan(self, positions: torch.Tensor, intermediate_tensors) -> Step | None:
        """This step's plan, or None to run vLLM's layers.

        Steps that run vLLM's layers:
        - pipeline-parallel stage inputs, and steps before a KV cache is bound
          (profiling, dummy runs);
        - PIECEWISE steps (captured without attention metadata);
        - widths without kernels (more than max_num_seqs requests);
        - steps that are not pure spec-verify steps of whole uniform requests
          (``step_reason``).

        Eager steps run the kernels too. Every predicate is the same on all TP
        ranks: the kernels' mailboxes need every rank on one path. Under FULL
        graphs this runs at capture only and the plan is baked in; a replay with
        fewer requests than its graph pads whole requests (NULL_BLOCK_ID state,
        one accepted token), which the kernels serve like real ones.
        """
        if intermediate_tensors is not None or self._kv is None:
            return None
        if not is_forward_context_available():
            return None
        context = get_forward_context()
        if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None
        width = positions.size(-1)
        kernels = self.kernels.get(width)
        if kernels is None:
            return None
        md = context.attn_metadata
        runner = self.runner
        if (
            step_reason(
                md,
                runner.kda_prefix,
                width,
                # no M1 layers in a wide step (Kimi-K3.1: its DSA layers check
                # their own metadata)
                "" if width in self.config.wide else runner.mla_prefix,
                self.config.q,
            )
            is not None
        ):
            return None
        assert isinstance(md, dict)
        if self._kv_key() != self._kv:
            raise RuntimeError(
                "Kimi-K3 specialized decode: the KV cache was re-bound without "
                "prepare_kv (ModelState.initialize_kv_cache)"
            )
        return Step(width, md, kernels)

    def before_step(self) -> None:
        """Before every forward, from the model state's ``prepare_attn`` (eager,
        outside any capture; also before a graph replay): writes the descriptor
        tables of the run launches captured since (``runs.RunTables``)."""
        if getattr(self, "failstop", None) is not None:
            self.failstop.before_step()
        if self.runs is not None:
            self.runs.tables.flush()

    def after_step(self) -> None:
        """Once per executed step, from compute_logits (eager on every rank, also
        under graph replay). Raises on every rank once a rank gave up an in-kernel
        wait."""
        if self.runs is not None and self.runs.tables.flush():
            # a captured run launch must not replay before its table is written
            logger.error(
                "Kimi-K3 specialized decode: run tables written after a step "
                "(no prepare_attn before it)"
            )
        self.failstop.after_step()
