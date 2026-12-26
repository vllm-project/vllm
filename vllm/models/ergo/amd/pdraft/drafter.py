# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft layers as `kernel.py`'s launches: a draft step of `ROWS`
rows runs PRE, 4 x MID and POST around the layers' attention, which reads the
k / v the launches inserted; any other step runs the stock layers."""

import torch
from torch import nn

from vllm.distributed import get_tp_group
from vllm.forward_context import is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.models.ergo.amd.akr_spec import ErgoAmdQwen3DSparkForCausalLM

logger = init_logger(__name__)

# a step's rows (1 or 2 requests of a 6-row draft block) -> the build's S
ROWS = {6: 8, 12: 16}


def refusals(model: nn.Module, tp: int, ql: int) -> list[str]:
    """Why the launches cannot serve this draft model (with `ql` query rows per
    request) at all; empty if they can."""
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

    from . import kernel as K

    bad = []
    if tp != K.W:
        bad.append(f"needs TP {K.W} (got {tp})")
    if not any(n * ql in ROWS for n in (1, 2)):
        bad.append(f"needs a 1- or 2-request step of {tuple(ROWS)} rows (ql {ql})")
    cfg = model.config
    want = dict(
        hidden_size=K.HID,
        num_attention_heads=K.HQ * K.W,
        num_key_value_heads=K.HKV * K.W,
        intermediate_size=K.FF * K.W,
        num_hidden_layers=K.LAYERS,
        hidden_act="silu",
    )
    bad += [
        f"{k}={getattr(cfg, k, None)}"
        for k, v in want.items()
        if getattr(cfg, k, None) != v
    ]
    if model.mask_embedding.dtype != torch.bfloat16:
        bad.append(f"needs bf16 embeddings (got {model.mask_embedding.dtype})")
    if bad:
        return bad
    eps = model.norm.variance_epsilon
    for i, layer in enumerate(model.layers):
        at = layer.self_attn
        rope = at.rotary_emb
        if at.head_dim != K.HD or at.v_scale is not None:
            bad.append(f"layer {i}: needs head_dim {K.HD} without a value scale")
        if at.attn.kv_sharing_target_layer_name is not None:
            bad.append(f"layer {i}: shares another layer's KV cache")
        if at.attn.kv_cache_dtype not in ("auto", "bfloat16"):
            bad.append(f"layer {i}: needs a bf16 KV cache ({at.attn.kv_cache_dtype})")
        if at.attn.attn_backend.get_name() != "TRITON_ATTN":
            # the launches write Triton's cache layout, and its forward reads
            # k / v from the cache only
            bad.append(f"layer {i}: needs the TRITON_ATTN draft attention backend")
        if not (
            isinstance(rope, RotaryEmbedding)
            and type(rope).forward_hip is RotaryEmbedding.forward_hip
            and rope.is_neox_style
            and rope.rotary_dim == K.HD
        ):
            bad.append(f"layer {i}: needs the static neox RoPE over the whole head")
        norms = (
            layer.input_layernorm,
            layer.post_attention_layernorm,
            at.q_norm,
            at.k_norm,
            model.norm,
        )
        if any(type(n) is not RMSNorm or n.variance_epsilon != eps for n in norms):
            bad.append(f"layer {i}: needs RMSNorms of one eps")
        for name, lin, shape in (
            ("qkv_proj", at.qkv_proj, (K.QKV_ROWS, K.HID)),
            ("o_proj", at.o_proj, (K.HID, K.OK_K)),
            ("gate_up_proj", layer.mlp.gate_up_proj, (2 * K.FF, K.HID)),
            ("down_proj", layer.mlp.down_proj, (K.HID, K.FF)),
        ):
            w = getattr(lin, "weight", None)
            if (
                not isinstance(lin.quant_method, UnquantizedLinearMethod)
                or getattr(lin, "bias", None) is not None
                or w is None
                or w.dtype != torch.bfloat16
                or tuple(w.shape) != shape
            ):
                bad.append(f"layer {i} {name}: needs unquantized bf16 {shape}, no bias")
    return bad


def weight_table(norms, layers, cos_sin, peers) -> torch.Tensor:
    """The launches' weight table (host int64, `kernel.py`'s layout): the
    boundary norms' fp32 weights (each layer's input norm, then the final norm),
    each layer's weights in `load_weights` order, the bf16 RoPE cache and every
    rank's peer buffer address."""
    from . import kernel as K

    table = torch.zeros(K.TAB_ROWS, K.TAB_WORDS, dtype=torch.int64)
    table[: K.LAYERS + 1, K.T_BND] = torch.tensor([n.data_ptr() for n in norms])
    for i, row in enumerate(layers):
        table[i, K.T_LAYER : K.T_LAYER + len(row)] = torch.tensor(
            [t.data_ptr() for t in row]
        )
    table[K.T_G, K.G_CS] = cos_sin.data_ptr()
    table[K.T_G, K.G_PEER : K.G_PEER + K.W] = peers.cpu()
    return table


def build_launches(eps: float) -> dict:
    """Every (rows, kind) launch, compiled for this process without running."""
    from vllm.models.ergo.amd.mono.common.precompile import compile_only

    from . import kernel as K

    launches = {
        (r, kind): K.build(K.Build(S=s, R=r, kind=kind, eps=eps))
        for r, s in ROWS.items()
        for kind in (K.PRE, K.MID, K.POST)
    }
    for launch in launches.values():
        compile_only(launch)
    return launches


class ErgoDraftLayers:
    """One rank's launches; `forward` returns None for a step they refuse."""

    def __init__(self, model: nn.Module, rank: int, group, device) -> None:
        from vllm.config import get_current_vllm_config
        from vllm.models.ergo.amd.mono.common import guard
        from vllm.models.ergo.amd.mono.common.peer import PeerBuffer
        from vllm.models.ergo.amd.mono.runtime import deadline_s, guard_block

        from . import kernel as K

        self.K, self.model, self.rank = K, model, rank
        self.peer = PeerBuffer(K.peer_layout()[1], group, rank, K.W, device)
        self.scratch = torch.zeros(
            K.scratch_layout()[1], dtype=torch.uint8, device=device
        )
        self.epoch = guard_block(
            guard.GUARD_WORDS, device, deadline_s(get_current_vllm_config())
        )
        self.q = torch.empty(K.SG, K.QROWS, dtype=torch.bfloat16, device=device)
        self.table = torch.zeros(
            K.TAB_ROWS, K.TAB_WORDS, dtype=torch.int64, device=device
        )
        self.load_weights()
        self.launches = build_launches(model.norm.variance_epsilon)
        torch.distributed.barrier(group=group)

    def load_weights(self) -> None:
        """The weight table from the model's weights: again after a reload. The
        launches read gate_up_proj / down_proj from shuffled copies, refilled in
        place on a reload; the stock layers keep the originals."""
        from vllm._aiter_ops import rocm_aiter_ops

        model = self.model
        old = getattr(self, "weights", None)

        def f32(w):
            return w.detach().float().contiguous()

        def shuffled(i, j, w):
            s = rocm_aiter_ops.shuffle_weight(w.detach())
            return s if old is None else old[1][i][j].copy_(s)

        norms = [f32(ly.input_layernorm.weight) for ly in model.layers]
        norms.append(f32(model.norm.weight))
        layers = []
        for i, ly in enumerate(model.layers):
            at, mlp = ly.self_attn, ly.mlp
            layers.append(
                (
                    at.qkv_proj.weight,
                    at.o_proj.weight,
                    f32(ly.post_attention_layernorm.weight),
                    shuffled(i, 3, mlp.gate_up_proj.weight),
                    shuffled(i, 4, mlp.down_proj.weight),
                    f32(at.q_norm.weight),
                    f32(at.k_norm.weight),
                )
            )
        # the stock RoPE runs on a cache of the query's dtype
        cos_sin = model.layers[0].self_attn.rotary_emb.cos_sin_cache.to(
            self.table.device, torch.bfloat16
        )
        self.weights = (norms, layers, cos_sin)  # alive while the table points at it
        self.table.copy_(weight_table(norms, layers, cos_sin, self.peer.addresses))

    def _caches(self, positions) -> list | None:
        """Each layer's (KV cache, slot mapping) for the launches to write, or
        None when the stock layers run this step."""
        if positions.shape[0] not in ROWS or not is_forward_context_available():
            return None
        if (
            positions.dtype != torch.int64
            or positions.dim() != 1
            or not positions.is_contiguous()
        ):
            logger.warning_once("Ergo DSpark draft layers: stock (positions)")
            return None
        caches = []
        for layer in self.model.layers:
            _, _, cache, slots = get_attention_context(layer.self_attn.attn.layer_name)
            if slots is None or cache.numel() == 0:  # no KV cache yet
                return None
            if (
                cache.dtype != torch.bfloat16
                or cache.dim() != 4
                or cache.shape[1] != 1
                or cache.shape[-1] != 2 * self.K.HD
                or not cache.is_contiguous()
                or slots.dtype != torch.int64
            ):
                logger.warning_once(
                    "Ergo DSpark draft layers: stock (needs a bf16 draft KV cache "
                    "[blocks, 1, block size, 2 x head])"
                )
                return None
            caches.append((cache.data_ptr(), slots.data_ptr()))
        return caches

    def forward(self, input_ids, positions, inputs_embeds=None):
        from vllm.models.ergo.amd.mono.common.precompile import run_compiled

        K = self.K
        caches = self._caches(positions)
        if caches is None:
            return None
        if inputs_embeds is None:
            inputs_embeds = self.model.embed_input_ids(input_ids)
        x = inputs_embeds.contiguous()
        out = torch.empty_like(x)
        rows = positions.shape[0]
        q = self.q[:rows]
        ain = 0
        stream = torch.cuda.current_stream()
        for layer in range(K.LAYERS + 1):
            kind = K.PRE if layer == 0 else K.POST if layer == K.LAYERS else K.MID
            kv, slots = caches[layer] if layer < K.LAYERS else (0, 0)
            run_compiled(
                self.launches[rows, kind],
                x.data_ptr(),
                out.data_ptr(),
                ain,
                self.q.data_ptr(),
                self.table.data_ptr(),
                positions.data_ptr(),
                self.scratch.data_ptr(),
                self.epoch.data_ptr(),
                self.rank,
                layer,
                kv,
                slots,
                stream,
            )
            if layer < K.LAYERS:
                # k / v are in the cache already: no cache update
                a = self.model.layers[layer].self_attn.attn(q, None, None)
                ain = a.data_ptr()
        return out


def attach(model: nn.Module, vllm_config) -> ErgoDraftLayers | None:
    """The launches for `model` (a DSpark backbone), or None when any rank
    refuses; collective over the TP group."""
    from vllm.models.ergo.amd.mono.runtime import tp_agree

    tp = get_tp_group()
    ql = vllm_config.speculative_config.speculator_config.num_query_tokens
    try:
        reasons = refusals(model, tp.world_size, ql)
    except ImportError as err:
        reasons = [f"no FlyDSL ({err})"]
    if not tp_agree(not reasons):
        logger.warning(
            "Ergo DSpark draft layers run stock: %s",
            "; ".join(reasons) or "refused on another rank",
        )
        return None
    device = model.layers[0].self_attn.qkv_proj.weight.device
    layers = ErgoDraftLayers(model, tp.rank_in_group, tp.cpu_group, device)
    logger.info_once(
        "Ergo DSpark draft layers: persistent launches at %s rows", tuple(ROWS)
    )
    return layers


class ErgoAmdMonoQwen3DSparkForCausalLM(ErgoAmdQwen3DSparkForCausalLM):
    """`ErgoAmdQwen3DSparkForCausalLM` (the drafter routes) whose draft layers
    run as the launches."""

    draft_layers: ErgoDraftLayers | None = None

    def process_weights_after_loading(self) -> None:
        from vllm.config import get_current_vllm_config

        super().process_weights_after_loading()
        if self.draft_layers is None:
            self.draft_layers = attach(self.model, get_current_vllm_config())
        else:
            self.draft_layers.load_weights()

    def forward(self, input_ids, positions, inputs_embeds=None):  # type: ignore[override]
        if self.draft_layers is not None:
            out = self.draft_layers.forward(input_ids, positions, inputs_embeds)
            if out is not None:
                return out
        return super().forward(input_ids, positions, inputs_embeds)
