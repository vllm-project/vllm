# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark's DSpark draft layers as one FlyDSL launch a step (`--monokernel`).

A draft step of 1 or 2 requests (7 query rows each) runs the 5 layers and the final
norm of `MuseSparkDSparkModel` as one launch of `kernels/draft.py` (builds
S = 8 / 16); any other step runs the stock layers. In a 1-request graph step the S8
launch also runs the step's context step (fc, norms, context K / V) and the draft
embedding (the prologue build). The contract is the target
monokernel's (README.md): the weights are read in place (fp32 copies of the norm
multipliers only), one IPC peer buffer a rank and build allocated at load time, fixed
launch arguments (FULL CUDA graphs capture the launch), the draft KV cache group's
`block_table` / `seq_lens` / `slot_mapping` and the layers' LBHNC caches (bf16 or
FP8 e4m3, block 16 / 32)
through one descriptor table a step shape (keyed by its contents), and health words
that the target's `compute_logits` checks. Every rank takes the same path: the
decision reads only the static deployment and the step's shape and attention metadata
counts.
"""

from functools import partial
from types import ModuleType
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.models.muse_spark.common.layers import (
    MuseSparkNormPreservingResidualConnection,
    MuseSparkRMSNormWithInputScale,
)

from .decoder import (
    HEALTH_POLL_INTERVAL,
    NUM_CUS,
    SLIDING_WINDOW,
    WORLD_SIZE,
    MonoDims,
    _FusedAttention,
    register_health_check,
)
from .peer import PeerBuffer

logger = init_logger(__name__)

QUERY_ROWS = 7  # query rows a request of a DSpark draft step
DRAFT_BUILDS = {7: 8, 14: 16}  # rows -> build S
DRAFT_LAYERS = 5
CTX_ROWS = 8  # context rows of a 1-request draft step (one verify step)
CTX_FC_COLS = 1024  # fc output columns a rank (8192 / TP8)
CTX_FC_K = 5 * 8192  # fc input: the aux hidden states of 5 target layers
PRO_WORDS = 2 * DRAFT_LAYERS + 7  # the prologue build's step table (slot_tab) words

# The draft shape kernels/draft.py is specialized for.
DRAFT_CONFIG: dict[str, float] = {
    "hidden_size": 8192,
    "intermediate_size_mlp": 16384,
    "head_dim": 64,
    "num_attention_heads": 128,
    "num_key_value_heads": 16,
    "num_hidden_layers": DRAFT_LAYERS,
    "rms_norm_eps": 1e-5,
    "rms_post_norm_eps": 1e-8,
}
DRAFT_FLAGS = {
    "use_rope": True,
    "use_qk_norm": True,
    "use_attn_o_norm": True,
    "use_attn_o_gate": True,
    "use_residual_gate": True,
    "use_ffn_learnable_scales": True,
    "norm_affine": True,
    "norm_zero_centered_gamma": True,
    "post_norm_affine": False,
}


def draft_dims(config: Any, world_size: int) -> MonoDims:
    """Per-rank sizes of the draft layers (the MoE fields unused)."""
    return MonoDims(
        world_size=world_size,
        hidden_size=config.hidden_size,
        pooled_size=0,
        intermediate_size=config.intermediate_size_mlp,
        num_experts=0,
        num_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
    )


def draft_config_refusals(config: Any) -> list[str]:
    reasons = []
    for name, want in DRAFT_CONFIG.items():
        got = getattr(config, name, None)
        if not isinstance(got, (int, float)) or abs(got - want) > 1e-12 * max(
            1.0, abs(want)
        ):
            reasons.append(f"draft config.{name}={got} (kernel: {want})")
    for name, want in DRAFT_FLAGS.items():
        if bool(getattr(config, name, None)) != want:
            reasons.append(f"draft config.{name}={getattr(config, name, None)}")
    if getattr(config, "residual_dtype", None) != torch.float32:
        reasons.append("draft residual dtype not fp32")
    if getattr(config, "every_n_layers_nope", None) is not None:
        reasons.append("draft NoPE layers")
    return reasons


def effective_norm_weight_fp32(norm: nn.Module) -> torch.Tensor:
    """The fp32 multiplier of a norm: `weight (+ gain_center)`, as the stock norms."""
    weight = norm.weight.detach().float()
    if norm.zero_centered_gamma:
        weight = weight + norm.gain_center
    return weight.contiguous()


def kv_refusal(kv: torch.Tensor, kv_heads: int, bs: int, fp8: bool) -> str | None:
    """LBHNC pages `[block][kv head][bs tokens][K | V]`: bf16, or e4m3 with fp8."""
    dtypes = (torch.uint8, torch.float8_e4m3fn) if fp8 else (torch.bfloat16,)
    if (
        kv.numel() == 0
        or kv.dtype not in dtypes
        or bs not in (16, 32)
        or tuple(kv.shape[1:]) != (kv_heads, bs, 128)
        or tuple(kv.stride()[1:]) != (bs * 128, 128, 1)
    ):
        return f"kv:{kv.dtype}{tuple(kv.shape)}{tuple(kv.stride())}"
    return None


def _check(bad: list[str], i: int, name: str, w: torch.Tensor, shape: tuple) -> None:
    if tuple(w.shape) != shape or w.dtype != torch.bfloat16 or not w.is_contiguous():
        bad.append(f"draft layer {i}: {name} {tuple(w.shape)} {w.dtype}")


def draft_layer_refusals(model: nn.Module, dims: MonoDims) -> list[str]:
    """Module and tensor guards of the draft layers (`MuseSparkDSparkModel`)."""
    bad: list[str] = []
    layers = model.layers
    if len(layers) != DRAFT_LAYERS:
        return [f"{len(layers)} draft layers"]
    h, w = dims.hidden_size, dims.world_size
    ff = dims.intermediate_size // w
    for i, layer in enumerate(layers):
        attn = layer.self_attn
        if not (
            attn.use_qk_norm
            and attn.use_o_norm
            and attn.use_o_gate
            and attn.fuse_o_norm_gate
            and attn.fused_qk_norm_rope_kv_insert
            and attn.causal
        ) or getattr(attn, "use_attn_temperature_tuning", False):
            bad.append(f"draft layer {i}: attention options")
        backend = getattr(getattr(attn.attn, "attn_backend", None), "__name__", None)
        if backend != "AiterFlashAttentionBackend":
            bad.append(f"draft layer {i}: attention backend {backend}")
        window = getattr(getattr(attn.attn, "impl", None), "sliding_window", None)
        if window != SLIDING_WINDOW:
            bad.append(f"draft layer {i}: sliding window {window}")
        rope = attn.rotary_emb
        if (
            rope is None
            or rope.cos_sin_cache.dtype != torch.float32
            or rope.cos_sin_cache.shape[-1] != dims.head_dim
            or rope.rotary_dim != dims.head_dim
            or rope.is_neox_style
            or rope.base != layers[0].self_attn.rotary_emb.base
        ):
            bad.append(f"draft layer {i}: RoPE")
        _check(bad, i, "qkv_proj", attn.qkv_proj.weight, (dims.qkvg_rows, h))
        _check(bad, i, "o_proj", attn.o_proj.weight, (h, dims.q_rows))
        mlp = layer.feed_forward
        if getattr(layer, "is_moe_layer", True) or not hasattr(mlp, "gate_up_proj"):
            bad.append(f"draft layer {i}: not a dense MLP")
            continue
        _check(bad, i, "gate_up_proj", mlp.gate_up_proj.weight, (2 * ff, h))
        _check(bad, i, "down_proj", mlp.down_proj.weight, (h, ff))
        for name in ("add_attn", "add_ffn"):
            conn = getattr(layer, name)
            if not isinstance(
                conn, MuseSparkNormPreservingResidualConnection
            ) or not getattr(conn, "_coefficients_ready", False):
                bad.append(f"draft layer {i}: {name} coefficients not materialized")
        if layer.post_attn_norm.has_weight:
            bad.append(f"draft layer {i}: post_attn_norm has a weight")
        if not isinstance(layer.post_ffn_norm, MuseSparkRMSNormWithInputScale) or (
            not layer.post_ffn_norm.has_weight
        ):
            bad.append(f"draft layer {i}: post_ffn_norm type")
        for name in ("pre_ffn_norm",):
            if not getattr(layer, name).has_weight:
                bad.append(f"draft layer {i}: weightless {name}")
        if not attn.pre_qkv_proj_norm.has_weight:
            bad.append(f"draft layer {i}: weightless pre_qkv_proj_norm")
    if not model.norm.has_weight:
        bad.append("draft: weightless final norm")
    return bad


class _DraftBuild:
    """The launcher and persistent buffers of one draft build (S rows)."""

    def __init__(
        self,
        kernel: ModuleType,
        attn_frag: ModuleType,
        S: int,
        table: torch.Tensor,
        scales: dict[int, float],
        dims: MonoDims,
        device: torch.device,
        group: Any,
        kv_fp8: bool,
        pro: bool,
    ) -> None:
        self.S = S
        # by (KV block, prologue); a build compiles at its first launch
        self.launch = {
            (bs, p): kernel.build(
                kernel.build_vllm(S=S, W=dims.world_size, pro=p, bs=bs, kvfp8=kv_fp8)
            )
            for bs in (16, 32)
            for p in ((False, True) if pro else (False,))
        }
        self.pro_ready: set[int] = set()
        self.peers = PeerBuffer(kernel.peer_layout(S, pro=pro)[1] + 256, group)
        self.scratch = torch.zeros(
            kernel.scratch_layout(S, pro=pro)[1] // 4 + 64,
            dtype=torch.int32,
            device=device,
        )
        self.epoch = torch.zeros(4, dtype=torch.int32, device=device)
        self.health = torch.zeros(kernel.HEALTH_WORDS, dtype=torch.int32, device=device)
        bf16 = torch.bfloat16
        self.q = torch.zeros(S, dims.q_rows, dtype=bf16, device=device)
        self.g = torch.zeros(S, dims.q_rows, dtype=bf16, device=device)
        self.fa = _FusedAttention(
            attn_frag, dict.fromkeys(scales, "swa"), scales, S, dims, device
        )
        # the launch table: the layers' rows, then this build's buffers and peers
        host = table.clone()
        g = kernel.T_G
        host[g, kernel.G_Q] = self.q.data_ptr()
        host[g, kernel.G_Q + 1] = self.g.data_ptr()
        host[g, kernel.G_PEER : kernel.G_PEER + dims.world_size] = torch.tensor(
            self.peers.pointers, dtype=torch.int64
        )
        self.table = host.to(device)


class DSparkDrafter:
    """Runs the draft layers of eligible DSpark draft steps as kernels/draft.py."""

    def __init__(
        self,
        model: nn.Module,
        kernels: dict[str, ModuleType],
        rank: int,
        group: Any,
        device: torch.device,
        dims: MonoDims,
        kv_fp8: bool = False,
        max_num_reqs: int = 2,
        pro: bool = False,
    ) -> None:
        self.rank = rank
        self.dims = dims
        self.kv_fp8 = kv_fp8
        self.pro = pro  # the context step and the embedding in the S8 launch
        self.kernel, attn_frag = kernels["draft"], kernels["attn_frag"]
        self.layer_names = [layer.self_attn.attn.layer_name for layer in model.layers]
        scales = {
            i: float(layer.self_attn.attn.impl.scale)
            for i, layer in enumerate(model.layers)
        }
        self.cos_sin = model.layers[0].self_attn.rotary_emb.cos_sin_cache
        table = self._weight_table(model, device)
        self.builds = {
            S: _DraftBuild(
                *(self.kernel, attn_frag, S, table, scales, dims, device, group),
                *(kv_fp8, pro and S == 8),
            )
            for rows, S in sorted(DRAFT_BUILDS.items())
            if rows <= QUERY_ROWS * max_num_reqs
        }
        self._fallbacks: set[str] = set()
        self._engaged: set[tuple[int, bool]] = set()
        self._steps = 0
        self._health_host = {
            S: torch.zeros_like(b.health, device="cpu").pin_memory()
            for S, b in self.builds.items()
        }
        self._health_event: torch.cuda.Event | None = None
        self.device = device
        self._slot_tables: dict[tuple[int, ...], torch.Tensor] = {}
        self._pinned = [
            torch.zeros(PRO_WORDS, dtype=torch.int64, pin_memory=True) for _ in range(8)
        ]
        # the context step of a graph step, deferred to the launch (ctx_combine)
        self._group = group
        self._ctx: dict | None = None
        self._fc_out = (
            torch.zeros(CTX_ROWS, dims.hidden_size, dtype=torch.bfloat16, device=device)
            if pro
            else None
        )

    def _weight_table(self, model: nn.Module, device: torch.device) -> torch.Tensor:
        """The launch table rows of kernels/draft.py (weights as views of the
        parameters; the norm multipliers as fp32 copies, kept alive here)."""
        k = self.kernel
        h = self.dims.hidden_size
        self._keep = [
            torch.ones(h, dtype=torch.float32, device=device),
            torch.zeros(h, dtype=torch.float32, device=device),
        ]
        ones, zeros = self._keep

        def keep(t: torch.Tensor) -> int:
            self._keep.append(t)
            return t.data_ptr()

        rows = k.TAB_ROWS_PRO if self.pro else k.TAB_ROWS
        table = torch.zeros(rows, k.TAB_WORDS, dtype=torch.int64)
        layers = model.layers
        for i in range(DRAFT_LAYERS + 1):
            if i == 0:
                bnd = [ones.data_ptr(), zeros.data_ptr(), ones.data_ptr()]
            else:
                prev = layers[i - 1]
                bnd = [
                    prev.add_ffn.alpha.data_ptr(),
                    prev.add_ffn.beta.data_ptr(),
                    keep(effective_norm_weight_fp32(prev.post_ffn_norm)),
                ]
            nxt = (
                model.norm
                if i == DRAFT_LAYERS
                else layers[i].self_attn.pre_qkv_proj_norm
            )
            bnd.append(keep(effective_norm_weight_fp32(nxt)))
            table[i, k.T_BND : k.T_BND + 4] = torch.tensor(bnd, dtype=torch.int64)
        for i, layer in enumerate(layers):
            attn, mlp = layer.self_attn, layer.feed_forward
            row = [
                attn.qkv_proj.weight.data_ptr(),
                attn.o_proj.weight.data_ptr(),
                layer.add_attn.alpha.data_ptr(),
                layer.add_attn.beta.data_ptr(),
                keep(effective_norm_weight_fp32(layer.pre_ffn_norm)),
                mlp.gate_up_proj.weight.data_ptr(),
                mlp.down_proj.weight.data_ptr(),
            ]
            table[i, k.T_LAYER : k.T_LAYER + len(row)] = torch.tensor(
                row, dtype=torch.int64
            )
        table[k.T_G, k.G_Q + 2] = self.cos_sin.data_ptr()
        if self.pro:  # this rank's fc rows (a column shard or the full weight)
            fc = model.fc.weight
            off = 0 if fc.shape[0] == CTX_FC_COLS else self.rank * CTX_FC_COLS
            norm = keep(effective_norm_weight_fp32(model.hidden_norm))
            table[k.T_P, 0:2] = torch.tensor([fc[off:].data_ptr(), norm])
        return table

    def _kv_block(self) -> int:
        """The KV block of the first draft layer's cache (one for all layers)."""
        kv = get_attention_context(self.layer_names[0])[2]
        return kv.shape[-2] if kv.dim() == 4 else 0

    def _step_refusal(
        self, positions: torch.Tensor, inputs_embeds: torch.Tensor | None
    ) -> str | None:
        """Why this draft step runs stock (rank-invariant data only); None = mono."""
        rows = positions.shape[0] if positions.dim() == 1 else -1
        if DRAFT_BUILDS.get(rows) not in self.builds:
            return f"rows:{rows}"
        if positions.dtype != torch.int64:
            return "positions"
        if inputs_embeds is not None and (
            inputs_embeds.dtype != torch.bfloat16
            or tuple(inputs_embeds.shape) != (rows, self.dims.hidden_size)
            or not inputs_embeds.is_contiguous()
        ):
            return "inputs-embeds"
        if not is_forward_context_available():
            return "no-forward-context"
        context = get_forward_context()
        mode = context.cudagraph_runtime_mode
        if mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
            return f"cudagraph:{mode.name}"
        metadata = context.attn_metadata
        if not isinstance(metadata, dict) or not metadata:
            return "attn-metadata"
        nreq, bs = rows // QUERY_ROWS, self._kv_block()
        for name in self.layer_names:
            # the layers' KV cache groups can differ: each its own metadata and slots
            md: Any = metadata.get(name)
            if md is None:
                return "attn-metadata"
            _, _, kv_cache, slots = get_attention_context(name)
            reason = kv_refusal(kv_cache, self.dims.local_kv_heads, bs, self.kv_fp8)
            if reason is not None:
                return reason
            # uniform causal decodes of QUERY_ROWS rows (host counts of the metadata)
            decode = getattr(md, "decode_metadata", None)
            if (
                getattr(md, "num_prefills", None) != 0
                or getattr(md, "num_extends", None) != 0
                or decode is None
                or decode.max_query_len != QUERY_ROWS
                or md.num_decodes != nreq
                or not getattr(md, "causal", False)
            ):
                return "not-uniform-causal"
            bt, seq_lens = md.block_table, md.seq_lens
            if (
                bt.dtype != torch.int32
                or bt.stride(-1) != 1
                or bt.shape[0] < nreq
                or seq_lens.dtype != torch.int32
                or not seq_lens.is_contiguous()
                or seq_lens.shape[0] < nreq
            ):
                return "block-table"
            if (
                slots is None
                or slots.dtype != torch.int64
                or slots.shape[0] < rows
                or slots.stride(-1) != 1
            ):
                return "slot-mapping"
        return None

    def try_forward(
        self,
        model: nn.Module,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """The draft step's final hidden states (bf16 [rows, hidden]); None = stock."""
        reason = self._step_refusal(positions, inputs_embeds)
        pro = reason is None and self._pro_refusal(model, input_ids, positions) is None
        if not pro:
            self._ctx_flush()  # a deferred context step runs stock, before the layers
        if reason is not None:
            if reason not in self._fallbacks:
                self._fallbacks.add(reason)
                logger.debug("Muse Spark DSpark drafter: stock step (%s)", reason)
            return None
        rows = positions.shape[0]
        b, bs = self.builds[DRAFT_BUILDS[rows]], self._kv_block()
        if (rows, pro) not in self._engaged:
            self._engaged.add((rows, pro))
            logger.info(
                "Muse Spark DSpark drafter engaged: %d rows, S=%d, KV block %d, "
                "%s KV, context step in the launch: %s",
                *(rows, b.S, bs, "FP8 e4m3" if self.kv_fp8 else "bf16", pro),
            )
        sptrs = [get_attention_context(n)[3].data_ptr() for n in self.layer_names]
        launch = b.launch[bs, pro]
        if pro:
            c, self._ctx = self._ctx, None
            assert c is not None and input_ids is not None
            emb = model.embed_tokens
            si = emb.shard_indices
            sptrs += [s.data_ptr() for s in c["slots"]] + [
                c["pos"].data_ptr(),
                c["aux"].data_ptr(),
                c["hs"].data_ptr(),
                input_ids.data_ptr(),
                emb.weight.data_ptr(),
                si.org_vocab_start_index,
                si.org_vocab_end_index,
            ]
            if bs not in b.pro_ready:
                # compile on every rank before any rank launches: a rank that
                # compiles while its peers wait would trip their bounded waits
                launch._compile_only(
                    *(0,) * 9, self.rank, stream=torch.cuda.current_stream()
                )
                dist.barrier(group=self._group)
                b.pro_ready.add(bs)
            out = torch.empty(
                rows,
                self.dims.hidden_size,
                dtype=torch.bfloat16,
                device=positions.device,
            )
            xp = 0
        else:
            if inputs_embeds is None:
                inputs_embeds = model.embed_input_ids(input_ids)
            x = inputs_embeds.to(torch.bfloat16).contiguous()
            out = torch.empty_like(x)
            xp = x.data_ptr()
        layers = model.layers
        table = b.fa.table(layers, lambda i: b.q, rows // QUERY_ROWS)
        slots = self._slot_table(sptrs)
        launch(
            xp,
            out.data_ptr(),
            b.table.data_ptr(),
            table.data_ptr(),
            positions.data_ptr(),
            slots.data_ptr(),
            b.scratch.data_ptr(),
            b.epoch.data_ptr(),
            b.health.data_ptr(),
            self.rank,
            stream=torch.cuda.current_stream(),
        )
        return out

    # The drafter graph calls combine_hidden_states (fc), copies the result into
    # the speculator's hidden_states, calls precompute_and_store_context_kv, then
    # forward. On the graph path the first two defer (a placeholder, no kernel)
    # and the S8 launch does the work; any other call, or a forward that does not
    # take the prologue build, runs the deferred step stock first.
    def ctx_combine(self, orig, hidden_states: torch.Tensor) -> torch.Tensor:
        self._ctx_flush()
        # The graph path passes a view of the speculator's aux staging buffer;
        # the eager prefill and dummy paths pass a new tensor: never deferred.
        if (
            torch.cuda.is_current_stream_capturing() or hidden_states._base is not None
        ) and (
            self.pro
            and tuple(hidden_states.shape) == (CTX_ROWS, CTX_FC_K)
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
        ):
            self._ctx = {"aux": hidden_states, "combine": orig}
            return self._fc_out
        return orig(hidden_states)

    def ctx_precompute(self, orig, states, positions, slots=None) -> None:
        c = self._ctx
        if c is None or "hs" in c:
            self._ctx_flush()
            return orig(states, positions, slots)
        c.update(hs=states, pos=positions, slots=slots, precompute=orig)
        if not (
            isinstance(slots, (list, tuple))
            and len(slots) == DRAFT_LAYERS
            and all(
                isinstance(s, torch.Tensor)
                and s.dtype == torch.int64
                and s.dim() == 1
                and s.shape[0] >= CTX_ROWS
                and s.stride(0) == 1
                for s in slots
            )
            and tuple(states.shape) == (CTX_ROWS, self.dims.hidden_size)
            and states.dtype == torch.bfloat16
            and states.is_contiguous()
            and positions.dtype == torch.int64
            and positions.dim() == 1
            and positions.shape[0] >= CTX_ROWS
            and positions.stride(0) == 1
        ):
            self._ctx_flush()

    def _ctx_flush(self) -> None:
        """Run a deferred context step stock (fc, hidden_states, context K / V)."""
        c, self._ctx = self._ctx, None
        if c is None:
            return
        if "hs" not in c:  # the caller holds the placeholder (not the graph order)
            raise RuntimeError(
                "Muse Spark DSpark drafter: a deferred fc without its context step"
            )
        c["hs"].copy_(c["combine"](c["aux"]))
        c["precompute"](c["hs"], c["pos"], c["slots"])

    def _pro_refusal(self, model: nn.Module, input_ids, positions) -> str | None:
        """Why this step does not run the prologue build (rank-invariant)."""
        c = self._ctx
        if c is None or "hs" not in c:
            return "no-deferred-context"
        if positions.shape[0] != QUERY_ROWS:
            return "rows"
        if (
            input_ids is None
            or input_ids.dtype != torch.int32
            or input_ids.stride(-1) != 1
        ):
            return "input-ids"
        emb = model.embed_tokens
        w, si = emb.weight, emb.shard_indices
        if (
            w.dtype != torch.bfloat16
            or w.shape[1] != self.dims.hidden_size
            or not w.is_contiguous()
            or si.org_vocab_end_index - si.org_vocab_start_index > w.shape[0]
            or si.num_added_elements != 0
        ):
            return "embedding"
        return None

    def _slot_table(self, ptrs: list[int]) -> torch.Tensor:
        """The layers' slot_mapping pointers as a device table (int64 [layers]),
        keyed by its contents and written once (as _FusedAttention.table)."""
        key = tuple(ptrs)
        table = self._slot_tables.get(key)
        if table is None:
            host = torch.tensor(key, dtype=torch.int64)
            table = torch.empty_like(host, device=self.device)
            if torch.cuda.is_current_stream_capturing():
                # no pinned allocation while a stream captures
                pinned = self._pinned.pop()[: host.numel()]
                pinned.copy_(host)
                self._keep.append(pinned)
                table.copy_(pinned, non_blocking=True)
            else:
                table.copy_(host)
            self._slot_tables[key] = table
        return table

    def poll_health(self) -> None:
        """Raise if a draft launch timed out waiting for a peer rank (an asynchronous
        copy every HEALTH_POLL_INTERVAL calls, checked one interval later)."""
        if torch.cuda.is_current_stream_capturing():
            return
        self._steps += 1
        if self._health_event is not None and self._health_event.query():
            self._health_event = None
            for S, host in self._health_host.items():
                if int(host[0]) != 0:
                    records = host[8:].view(-1, 8)
                    stuck = records[records[:, 0] != 0][:8].tolist()
                    raise RuntimeError(
                        f"Muse Spark DSpark drafter: rank {self.rank}, S={S}: a launch "
                        f"timed out waiting for a peer rank {stuck}"
                    )
        if self._health_event is None and self._steps % HEALTH_POLL_INTERVAL == 0:
            for S, b in self.builds.items():
                self._health_host[S].copy_(b.health, non_blocking=True)
            self._health_event = torch.cuda.Event()
            self._health_event.record()

    def close(self) -> None:
        for b in self.builds.values():
            b.peers.close()


def static_refusals(lm: nn.Module, tp_size: int) -> list[str]:
    """Every reason this deployment cannot run the draft kernels; empty = supported."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return ["not ROCm"]
    from vllm.platforms.rocm import on_gfx950

    reasons = [] if on_gfx950() else ["not gfx950"]
    cus = torch.cuda.get_device_properties(
        torch.accelerator.current_device_index()
    ).multi_processor_count
    if cus != NUM_CUS:
        reasons.append(f"{cus} CUs (kernel: {NUM_CUS})")
    if tp_size != WORLD_SIZE:
        reasons.append(f"draft tensor_parallel_size={tp_size} (kernel: {WORLD_SIZE})")
    spec = lm.vllm_config.speculative_config
    if spec is None or spec.num_speculative_tokens != QUERY_ROWS:
        reasons.append(f"needs {QUERY_ROWS} draft tokens")
    if not getattr(lm.config, "sample_from_anchor", True):
        reasons.append("DSpark without sample_from_anchor (1 + N query rows)")
    cache = lm.vllm_config.cache_config
    if cache.cache_dtype not in ("auto", "bfloat16", "fp8_e4m3"):
        reasons.append(f"kv_cache_dtype={cache.cache_dtype} (kernel: bf16, fp8_e4m3)")
    if cache.cache_dtype == "fp8_e4m3" and any(
        (ly.self_attn.attn._k_scale_float, ly.self_attn.attn._v_scale_float) != (1, 1)
        for ly in lm.model.layers
    ):
        reasons.append("draft FP8 KV scales != 1.0")
    reasons += draft_config_refusals(lm.config)
    return reasons or draft_layer_refusals(lm.model, draft_dims(lm.config, tp_size))


def pro_refusals(lm: nn.Module) -> list[str]:
    """Why the context step cannot run in the launch, which reads these in place."""
    m, bad = lm.model, []
    fc = m.fc.weight
    shapes = ((CTX_FC_COLS, CTX_FC_K), (8 * CTX_FC_COLS, CTX_FC_K))
    if fc.dtype != torch.bfloat16 or not fc.is_contiguous() or fc.shape not in shapes:
        bad.append(f"fc {tuple(fc.shape)} {fc.dtype}")
    hn = m.hidden_norm
    if not hn.has_weight or abs(hn.variance_epsilon - 1e-5) > 1e-12:
        bad.append("hidden_norm")
    if any(
        abs(ly.self_attn.qk_norm.variance_epsilon - 1e-5) > 1e-12 for ly in m.layers
    ):
        bad.append("context k-norm eps")
    if not m.use_aux_hidden_state or len(m.target_layer_ids) != 5:
        bad.append("aux hidden states")
    return bad


def maybe_attach_drafter(lm: nn.Module) -> None:
    """Attach the draft kernels to `lm` (MuseSparkDSparkForCausalLM) after loading.

    Collective over the TP group: every rank calls it. A deployment that any rank
    cannot run keeps the stock draft layers on every rank (logged).
    """
    if not lm.vllm_config.kernel_config.monokernel:
        return
    from vllm.distributed import get_tp_group

    from . import _ensure_writable_flydsl_cache

    if lm.mono is not None:
        lm.mono.close()
        lm.mono = None
        for seam in ("combine_hidden_states", "precompute_and_store_context_kv"):
            lm.__dict__.pop(seam, None)
    group = get_tp_group()
    reasons = static_refusals(lm, group.world_size)
    kernels = None
    if not reasons:
        _ensure_writable_flydsl_cache()
        try:
            from .kernels import attn_frag, draft

            kernels = {"draft": draft, "attn_frag": attn_frag}
        except ImportError as e:
            reasons.append(f"needs FlyDSL and AITER's FlyDSL helpers ({e})")
    pro_reasons = reasons or pro_refusals(lm)
    verdict = torch.tensor([not reasons, not pro_reasons], dtype=torch.int32)
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if not reasons and int(verdict[1]) == 0:
        logger.info(
            "Muse Spark DSpark drafter: context step stock: %s",
            "; ".join(pro_reasons) or "a peer rank refused it",
        )
    if int(verdict[0]) == 0:
        logger.info(
            "Muse Spark DSpark drafter off (stock draft layers): %s",
            "; ".join(reasons) or "a peer rank refused the deployment",
        )
        return
    assert kernels is not None
    lm.mono = DSparkDrafter(
        lm.model,
        kernels,
        rank=group.rank_in_group,
        group=group.cpu_group,
        device=torch.device("cuda", torch.accelerator.current_device_index()),
        dims=draft_dims(lm.config, group.world_size),
        kv_fp8=lm.vllm_config.cache_config.cache_dtype == "fp8_e4m3",
        max_num_reqs=lm.vllm_config.scheduler_config.max_num_seqs,
        pro=bool(verdict[1]),
    )
    register_health_check(id(lm), lm.mono.poll_health)
    if lm.mono.pro:  # the context step's seams, as instance attributes
        mono, combine = lm.mono, lm.combine_hidden_states
        precompute = lm.precompute_and_store_context_kv
        lm.combine_hidden_states = partial(mono.ctx_combine, combine)
        lm.precompute_and_store_context_kv = partial(mono.ctx_precompute, precompute)
    logger.info(
        "Muse Spark DSpark drafter attached: draft steps of %s rows run the %d draft "
        "layers and the final norm as one FlyDSL launch (builds S=%s)",
        "/".join(str(QUERY_ROWS * S // 8) for S in lm.mono.builds),
        DRAFT_LAYERS,
        ",".join(map(str, lm.mono.builds)),
    )


__all__ = ["DSparkDrafter", "maybe_attach_drafter"]
