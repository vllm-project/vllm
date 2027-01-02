# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The decode steps of Qwen4-35B-A3B of 1 to 128 rows, one a request, on the wide
kernels: `build` gives their executor, an `OneDecode`. Up to 8 rows a step runs the
launches of Qwen3.8-Flash-Next (`wide.layer`) at this model's sizes, as
`SpecializedDecode` does. From `L.ONE_MIN_TOKENS` rows it runs

    the embedding, then `squares`                GDN layer   `one`
    layer 1's PLE block, then `squares`          QSA layer   `one`, QSA attention, `one`
    the final mixer

`one` is a single kernel for all of a step's launches (`wide.one`), `squares` a small
one behind vLLM's own writes of the multi-stream state. The embedding, the PLE block,
the QSA attention from its indexer to its output gate, and the final mixer are vLLM's.

The launches read vLLM's weights and update its GDN states in place. The checkpoint's
shared expert is bf16: they run an MXFP4 copy of it, as one more routed expert
(`append_shared_expert`), and vLLM's own steps keep the original."""

import torch

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L
from vllm.models.qwen4_exp.amd.specialized_decode.wide import one, squares
from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import health_words
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
    FOLD_BASE,
    SLOT_WORDS,
    sync_words,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import DecodeConfig
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.decode import (
    SpecializedDecode,
    Step,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.guards import (
    cache_reasons,
    experts_rip,
    gdn_states,
    model_reasons,
    router_gate,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.layers import Launcher
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import qsa

logger = init_logger(__name__)

NAME = f"{L.QWEN4_35B} wide specialized decode (--monokernel)"


def build(model, config: DecodeConfig) -> "OneDecode | None":
    """The executor over the loaded `Qwen4ExpModel`; None, with every reason
    logged, if it cannot serve it."""
    reasons = model_reasons(model, 1, config.model)
    launches = sum(1 if _is_gdn(layer) else 2 for layer in model.layers)
    if launches % 2:
        reasons.append(
            f"{launches} launches a step (the barrier slots need an even count)"
        )
    if reasons:
        _declined("the loaded model", reasons)
        return None
    return OneDecode(model, config)


def _declined(what: str, reasons: list[str]) -> None:
    logger.warning(
        "%s does not support %s and is off: %s", NAME, what, "; ".join(reasons)
    )


def _is_gdn(layer) -> bool:
    return layer.layer_type == "linear_attention"


def shared_expert_mxfp4(expert) -> list[torch.Tensor]:
    """The bf16 shared expert's gate / up codes and scales, then down's, quantized
    and laid out as the routed experts' are."""
    from aiter.utility.fp4_utils import e8m0_shuffle

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import mxfp4_quantize

    out = []
    for linear in (expert.gate_up_proj, expert.down_proj):
        codes, scales = mxfp4_quantize(linear.weight.data)
        out += rocm_aiter_ops.shuffle_weights(codes.view(torch.uint8))
        out.append(e8m0_shuffle(scales.view(torch.uint8)))
    return out


def append_shared_expert(mlp) -> None:
    """Puts an MXFP4 copy of the bf16 shared expert behind the routed experts' tensors,
    of which vLLM's parameters then view the first `EXPERTS`."""
    experts = mlp.experts.routed_experts
    names = "w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"
    for name, own in zip(names, shared_expert_mxfp4(mlp.shared_expert)):
        weight = getattr(experts, name)
        n = len(weight)
        both = torch.empty(
            (n + 1, *weight.shape[1:]), dtype=torch.uint8, device=weight.device
        )
        both[:n].copy_(weight.data.view(torch.uint8))
        both[n].copy_(own.view(both[n].shape))
        weight.data = both[:n].view(weight.dtype)
        # else a smaller tensor of the next ones lands in the freed block and pins it
        torch.accelerator.empty_cache()


def _shared(weight: torch.Tensor) -> int:
    """The address of the expert that `append_shared_expert` put behind `weight`'s."""
    return weight.data_ptr() + weight.nbytes


class OneLauncher:
    """The launch state and the launches of a step (as `layers.Launcher`).
    A launch takes its pointers from a table in memory (`one.TABLE`), one a layer and
    KV cache."""

    def __init__(self, model, config: DecodeConfig, dev):
        """`config.widths` are this launcher's, from `L.ONE_MIN_TOKENS` rows."""
        self.model, self.config = model, config
        sh = self.shard = L.shard(1, config.model)
        rows = max(config.widths)

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=dev)

        # zeroed: the MoE's split-unit marks are compared against step tags
        self.scratch = zeros(one.scratch_bytes(sh, config.widths), dtype=torch.uint8)
        self.state, self.x = zeros(rows, sh.HC_HIDDEN), zeros(rows, sh.HIDDEN)
        self.qkv, self.ixqk = zeros(rows, sh.QKV), zeros(rows, qsa.IX)
        self.attn, self.gate = zeros(rows, sh.QSA_CORE), zeros(rows, sh.QSA_CORE)
        self.sync = zeros(sync_words(), dtype=torch.int32)
        self.health = zeros(health_words(L.BLOCKS), dtype=torch.int32)
        self.epoch = zeros(4, dtype=torch.int32)
        base = self.sync.data_ptr()
        self.slots = (base, base + 4 * SLOT_WORDS)
        self.rip = experts_rip(model.layers[0].mlp)
        self.gdn_eps = next(
            ly.linear_attn.norm.eps for ly in model.layers if _is_gdn(ly)
        )
        self.args = [self._static_args(ly) for ly in model.layers]
        self.tables: dict[tuple[int, int], torch.Tensor] = {}

    def _static_args(self, layer) -> dict:
        a = dict.fromkeys(one.TABLE, 0)
        ahc, mhc, ex = (
            layer.attn_hyper_connection,
            layer.mlp_hyper_connection,
            layer.mlp.experts.routed_experts,
        )
        a |= {
            "state": self.state,
            "x": self.x,
            "scratch": self.scratch,
            "folds": self.sync[FOLD_BASE:],
            "health": self.health,
            "epoch": self.epoch,
            "a_norm": ahc.hc_norm.weight,
            "a_di": ahc.input_mix_weight_down_block_inject.weight,
            "a_up": ahc.input_mix_weight_up.weight,
            "m_norm": mhc.hc_norm.weight,
            "m_di": mhc.input_mix_weight_down_block_inject.weight,
            "m_up": mhc.input_mix_weight_up.weight,
            "w_gate": router_gate(layer.mlp),
            "w13": ex.w13_weight,
            "w13s": ex.w13_weight_scale,
            "w2": ex.w2_weight,
            "w2s": ex.w2_weight_scale,
            "shared_w13": _shared(ex.w13_weight),
            "shared_w13s": _shared(ex.w13_weight_scale),
            "shared_w2": _shared(ex.w2_weight),
            "shared_w2s": _shared(ex.w2_weight_scale),
        }
        if _is_gdn(layer):
            g = layer.linear_attn
            return a | {
                "w_qkvz": g.in_proj_qkvz.weight,
                "w_ba": g.in_proj_ba.weight,
                "w_conv": g.conv1d.weight,
                "a_log": g.A_log,
                "dt_bias": g.dt_bias,
                "gdn_norm": g.norm.weight,
                "w_out": g.out_proj.weight,
            }
        attn = layer.self_attn
        return a | {
            "w_out": attn.o_proj.weight,
            "w_qkv": attn.qkv_proj.weight,
            "w_ix": attn.indexer.index_qk_proj.weight,
            "qkv_out": self.qkv,
            "ix_out": self.ixqk,
            "attn": self.attn,
            "gate": self.gate,
        }

    def bind_caches(self) -> None:
        """The GDN states vLLM just bound, for the tables written from here on: by
        address, since a tensor here would keep the profiling KV cache alive."""
        self.tables.clear()
        for layer, a in zip(self.model.layers, self.args):
            if _is_gdn(layer):
                conv_state, rstate = gdn_states(layer.linear_attn)
                a |= {
                    "conv_state": conv_state.data_ptr(),
                    "conv_stride": conv_state.stride(0),
                    "ssm": rstate.data_ptr(),
                    "ssm_stride": rstate.stride(0),
                }

    def key(self, layer, rows: int) -> one.Build:
        return one.Build(
            self.config.model,
            rows,
            self.rip,
            hc_eps=layer.attn_hyper_connection.config.rms_norm_eps,
            gdn_eps=layer.linear_attn.norm.eps if _is_gdn(layer) else self.gdn_eps,
        )

    def compile(self) -> int:
        """Compiles every build of every width; their number."""
        for rows in self.config.widths:
            squares.ABI.compile_only(squares.build(self._squares(rows)))
        keys = {self.key(ly, n) for ly in self.model.layers for n in self.config.widths}
        for key in keys:
            one.ABI.compile_only(one.build(key))
        return len(keys) + len(self.config.widths)

    def _squares(self, rows: int) -> squares.Build:
        return squares.Build(self.config.model, rows)

    def _table(self, i: int, st_idx: torch.Tensor | None) -> torch.Tensor:
        """Layer `i`'s pointers in memory, with its state indices at `st_idx`. FULL
        graphs keep them at one address, so a graph's warm-up writes its tables: an
        upload in a capture would read host memory at every replay."""
        at = i, 0 if st_idx is None else st_idx.data_ptr()
        if at not in self.tables:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"{NAME}: a graph captured without its warm-up")
            a = self.args[i] | ({} if st_idx is None else {"st_idx": st_idx})
            self.tables[at] = torch.tensor(
                [
                    v.data_ptr() if isinstance(v, torch.Tensor) else int(v)
                    for v in (a[name] for name in one.TABLE)
                ],
                dtype=torch.int64,
            ).to(self.state.device)
        return self.tables[at]

    def squares(self, rows: int, starts: bool) -> None:
        """Behind vLLM's own write of the state; `starts`: the first of a step."""
        rsq, _ = one.scratch_layout(self.shard, rows)["rsq"]
        args = {
            "state": self.state,
            "rsq": self.scratch[rsq:],
            "epoch": self.epoch,
            "starts": starts,
        }
        squares.ABI.run(squares.build(self._squares(rows)), args)

    def launch(self, i: int, which: int, rows: int, seq: int, st_idx=None) -> int:
        """Launch `which` of layer `i` as the step's `one` launch `seq` (which picks
        its barrier slot); returns the next `seq`."""
        args = {
            "table": self._table(i, st_idx),
            "sync": self.slots[seq % 2],
            "sync_next": self.slots[(seq + 1) % 2],
            "layer": i,
            "which": which,
        }
        one.ABI.run(one.build(self.key(self.model.layers[i], rows)), args)
        return seq + 1

    def attend(self, attn, rows: int, positions: torch.Tensor) -> None:
        """The QSA attention of vLLM on the launch's projections, into `attn` and
        `gate`."""
        shape = rows, attn.num_heads, attn.head_dim
        attn._run_qsa(
            self.x[:rows],
            positions,
            None,
            None,
            None,
            self.attn[:rows].view(shape),
            qkv=self.qkv[:rows],
            gate=self.gate[:rows].view(shape),
            index_qk=self.ixqk[:rows],
        )


class OneDecode(SpecializedDecode):
    """`SpecializedDecode` with a launcher for each of the two kernels: `few` up to 8
    rows, `many` from `L.ONE_MIN_TOKENS`. One of them is None in a deployment without
    decode graphs of its widths."""

    name = NAME

    def __init__(self, model, config: DecodeConfig):
        dev, tp = model.embed_tokens.weight.device, get_tp_group()
        # `runtime.MonoDecode`: no step of a deployment served here needs it, and it
        # holds copies of weights and views of the experts' tensors replaced below
        model.mono = None
        torch.accelerator.empty_cache()
        for layer in model.layers:
            append_shared_expert(layer.mlp)
        few = tuple(s for s in config.widths if s < L.ONE_MIN_TOKENS)
        many = config.widths[len(few) :]
        self.few: Launcher | None = None
        self.many: OneLauncher | None = None
        health = epoch = None
        builds = 0
        if many:
            self.many = OneLauncher(model, DecodeConfig(many, config.model), dev)
            health, epoch = self.many.health, self.many.epoch
            builds = self.many.compile()
        if few:
            of_few = DecodeConfig(few, config.model)
            self.few = Launcher(
                model, of_few, 1, 0, tp.cpu_group, dev, health=health, epoch=epoch
            )
        self._start(model, config, self.many or self.few)
        logger.info(
            "%s: %d layers, widths %s, %d builds",
            NAME,
            len(model.layers),
            ",".join(map(str, config.widths)),
            builds + (self._compile(few) if few else 0),
        )

    def layer_launcher(self) -> Launcher:
        assert self.few is not None  # `plan` takes the widths of `config` only
        return self.few

    def bind_caches(self) -> None:
        """As `SpecializedDecode.bind_caches`, but states the launches cannot
        update leave every step to vLLM's decode."""
        self._kv = None
        if self._kv_key() is None:
            return
        if reasons := cache_reasons(self.model, 1, self.config.model):
            _declined("the KV caches", reasons)
            return
        for launch in (self.few, self.many):
            if launch is not None:
                launch.bind_caches()
        self._kv = self._kv_key()

    def run(
        self,
        step: Step,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> torch.Tensor:
        if step.width < L.ONE_MIN_TOKENS:
            return super().run(
                step,
                input_ids,
                positions,
                inputs_embeds,
                query_start_loc,
                ngram_context,
            )
        model, la, rows = self.model, self.many, step.width
        assert la is not None
        if inputs_embeds is None:
            inputs_embeds = model.embed_input_ids(input_ids)
        state = la.state[:rows]
        state.view(rows, L.HC, -1).copy_(inputs_embeds[:, None])
        la.squares(rows, True)
        seq = 0
        for i, layer in enumerate(model.layers):
            if layer.ple is not None:
                state.copy_(layer.ple(state, input_ids, query_start_loc, ngram_context))
                la.squares(rows, False)
            if _is_gdn(layer):
                md = step.attn_metadata[layer.linear_attn.prefix]
                st_idx = md.non_spec_state_indices_tensor
                seq = la.launch(i, one.GDN, rows, seq, st_idx)
                continue
            seq = la.launch(i, one.FRONT, rows, seq)
            la.attend(layer.self_attn, rows, positions)
            seq = la.launch(i, one.BACK, rows, seq)
        _, h, _ = model.hyper_connection_mixer.mix(state)
        return h
