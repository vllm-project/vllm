# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's DSpark drafter (`decode_backend=latency_specialized`).

What changes against the stock `K3DSparkForCausalLM` (all exact):
- `context_proj` (5 x 7168 -> 7168, 514 MB BF16) is replicated on every TP rank
  in the stock model, so each TP8 / DCP8 rank streams all of it every draft step.
  Here it is column-parallel with its output all-gathered: each rank streams 1/TP
  of the weight (same dot products, full K per output column) and one
  [R * (k + 1), 7168 / TP] BF16 all-gather rebuilds the rows.
- every drafter linear and the lm_head shard run on `linears.DraftGemm`.
- the `k` sequential Markov steps run as one launch each (`markov.py`).
- the draft block's attention folds its tokens into heads (`attention.py`).
- at TP > 1 (`comm.py`, Lamport mailboxes on multicast symmetric memory): the
  context projection's and the lm_head's all-gathers, and the embedding's
  all-reduce fused with the first RMSNorm; under DCP (= TP) the draft attention's
  query gather and LSE combine + W_UV on the specialized decode's DCP mailboxes
  (`attention.DraftDcp`). `forward` replaces `K3DSparkModel.forward` for the
  batches these serve (the stock forward otherwise). The draft layers' all-reduce
  + RMSNorm sites stay on flashinfer's fused one-shot (`LAYER_AR_ROWS`).

On Rubin (compute capability 10.7) the drafters build the Rubin fast path instead
(`fast_path.DraftFastPath` / `GqaDraftFastPath`, kernels under `cutedsl/`) once
their weights load: split-K projections, the sharded context step (projection
shard + Lamport row gather + norm, fused context-K/V epilogue), the Lamport
all-reduce + RMSNorm sites with ring / two-shot o_proj and down_proj producers, the
drafter's Lamport DCP attention (MLA, `mla.MultiHeadLatentAttention.draft_dcp`) or
fused sliding-window attention (GQA), the fused vocabulary-sharded Markov sampling
and the LM-head GEMV. Each piece covers the rows its tables list (inside CUDA graph
captures) and leaves the others on the stock path; under `kimi_k3_strict_coverage`
an uncovered captured piece refuses at load or capture. With the fast path the
upstream pieces above (DraftGemm linears, the drafter mailboxes) are not installed;
the gathered context projection, the folded draft attention and the Triton Markov
kernels stay as the fallback of what the fast path does not cover.

Both drafters also combine the eager context step's rows sharded over the TP group
(`combine_aux_rows`), let the speculator trim unread context rows
(`trims_unread_context_rows`) and, with the fast path's probabilistic drafting,
complete the draft-logits rows each rank wrote for its vocabulary columns
(`shards_draft_logits` / `gather_draft_logits`).

All of it lives here: `register` makes vLLM build `SpecializedK3DSparkForCausalLM`
(a subclass of the stock drafter) for the DSpark draft architecture; the stock
`dspark_mla.py` is unchanged and `mla.py` only carries the `draft_dcp` hook (None
outside the fast path). The column-parallel context projection replaces the stock
replicated one at construction, before the weights load (the replicated one is
allocated and freed once, at load).
"""

from functools import cache

import torch

from vllm.config import VllmConfig
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.kimi_k3.nvidia.dspark_mla import K3DSparkForCausalLM, K3DSparkModel

# The DSpark draft checkpoint's architecture (``ModelRegistry``).
DRAFT_ARCH = "K3DSparkModel"


def register() -> None:
    """Serve the DSpark draft with `SpecializedK3DSparkForCausalLM` (MLA drafts)
    or `gqa.SpecializedQwen3DSparkForCausalLM` (GQA drafts) in this process
    (`ModelRegistry.register_model`, vLLM's model-class extension point).

    `specialized_decode_config` calls it when the deployment selects the
    specialized decode: the target model is built (and calls it) before the
    speculator loads the drafter. A draft class resolved earlier in this process
    (cached by `get_model_architecture`) is dropped so the load resolves again."""
    from vllm.model_executor.model_loader import utils as loader_utils
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
    from vllm.model_executor.models.registry import ModelRegistry

    from .gqa import DRAFT_ARCH as GQA_DRAFT_ARCH
    from .gqa import SpecializedQwen3DSparkForCausalLM

    ModelRegistry.register_model(DRAFT_ARCH, SpecializedK3DSparkForCausalLM)
    ModelRegistry.register_model(GQA_DRAFT_ARCH, SpecializedQwen3DSparkForCausalLM)
    cached = loader_utils._MODEL_ARCH_BY_HASH
    for key, (cls, _) in list(cached.items()):
        if cls in (K3DSparkForCausalLM, Qwen3DSparkForCausalLM):
            del cached[key]


class SpecializedK3DSparkModel(K3DSparkModel):
    """`K3DSparkModel` whose forward runs the Rubin fast path's all-reduce + norm
    sites (`_fast_ar`) or `specialized_forward` (the drafter's collectives, set at
    load by `install_collectives`) first; their None (a batch they do not serve)
    or no hook runs the stock forward. The context step takes the fast path's
    sharded context projection and fused context-K/V epilogue (`_fast_context`)
    where it covers the rows."""

    specialized_forward = None
    # The Rubin fast path's pieces (`fast_path.DraftFastPath.build`).
    _fast_ar = None
    _fast_context = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fast = self._fast_ar
        if fast is not None and inputs_embeds is None:
            out = fast.run(self, input_ids, positions)
            if out is not None:
                return out
        if self.specialized_forward is not None:
            out = self.specialized_forward(input_ids, positions, inputs_embeds)
            if out is not None:
                return out
        return super().forward(input_ids, positions, inputs_embeds)

    def combine_hidden_states(
        self, hidden_states: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """context_norm(context_proj(hidden_states)), written to `out` when given:
        the fast path's sharded context step where it covers the rows."""
        fast = self._fast_context
        if fast is not None:
            combined = fast.combine(hidden_states, out=out)
            if combined is not None:
                if out is None or combined is out:
                    return combined
                return out.copy_(combined)
        combined = super().combine_hidden_states(hidden_states)
        return combined if out is None else out.copy_(combined)

    def combine_aux_rows(self, aux_hidden_states, start, end, out) -> None:
        """`out` = context_norm(context_proj(cat(aux rows [start, end)))) (rows
        sharded over the TP group only for a replicated `context_proj`:
        `sharded_combine`)."""
        sharded_combine(
            aux_hidden_states,
            start,
            end,
            out,
            lambda rows: super(SpecializedK3DSparkModel, self).combine_hidden_states(
                rows
            ),
            self.context_proj,
        )

    def _precompute_fused_context_kv(
        self, context_states, context_positions, context_slot_mapping
    ) -> None:
        if self._fused_context_kv(
            context_states, context_positions, context_slot_mapping
        ):
            return
        super()._precompute_fused_context_kv(
            context_states, context_positions, context_slot_mapping
        )

    def _fused_context_kv(self, states, positions, slot_mapping) -> bool:
        """The fast path's fused context-K/V epilogue (per-layer RMSNorm, RoPE, FP8
        insert of the owned slots) after the context K/V GEMM, when it covers this
        call; False (nothing launched) otherwise."""
        fast = self._fast_context
        if (
            fast is None
            or slot_mapping is None
            or not torch.cuda.is_current_stream_capturing()
            or getattr(self, "_context_kv_scales", None) is None
        ):
            return False
        if isinstance(slot_mapping, (list, tuple)):
            if any(s is None for s in slot_mapping):
                return False
            if len({s.data_ptr() for s in slot_mapping}) != 1:
                return False
            slot_mapping = slot_mapping[0]
        cache_layers = [layer.self_attn for layer in self.layers]
        cache_dtype = cache_layers[0].kv_cache_dtype
        if (
            cache_dtype not in ("fp8", "fp8_e4m3")
            or any(cl.kv_cache_dtype != cache_dtype for cl in cache_layers)
            or not self._has_uniform_block_layout(cache_layers)
            or positions.dtype != torch.int64
            or slot_mapping.dtype != torch.int64
        ):
            return False
        if states.shape[0] not in fast.kv:
            from ..shapes import Shape, full_capture, refuse

            if fast.strict and full_capture():
                refuse(
                    "DSpark drafter context KV",
                    "no fused epilogue",
                    Shape(states.shape[0]),
                )
            return False
        all_kv = self.context_kv_proj(states)
        if not all_kv.is_contiguous():
            raise RuntimeError("Kimi K3 DSpark context K/V: a strided GEMM output")
        ref = cache_layers[0].kv_cache
        return fast.store_kv(
            self,
            all_kv,
            positions,
            slot_mapping,
            self._get_context_kv_cache_ptrs(cache_layers),
            self._context_kv_scales,
            ref.size(1),
            ref.stride(0) * ref.element_size(),
        )


class SpecializedK3DSparkForCausalLM(K3DSparkForCausalLM):
    """The stock DSpark drafter with the changes listed above, built in place of
    `K3DSparkForCausalLM` (`register`). Same weights, same checkpoint names."""

    # The speculator keeps only the context rows a sliding-window drafter reads
    # (the readable-row trim; it checks the draft groups are windowed).
    trims_unread_context_rows = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        backbone = self.model
        backbone.__class__ = SpecializedK3DSparkModel
        proj = context_proj(backbone, maybe_prefix(prefix, "model"))
        if proj is not None:
            backbone.context_proj = proj
        for layer in backbone.layers:
            install_draft_fold(layer.self_attn)
        # What the drafter's load-time reservations are sized by (after_loading).
        self.draft_shape = draft_shape(vllm_config)
        self._vllm_config = vllm_config
        # The Rubin fast path (fast_path.DraftFastPath), built after the weights load.
        self._fast_path = None

    def combine_hidden_states(
        self, hidden_states: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.model.combine_hidden_states(hidden_states, out=out)

    def combine_aux_rows(self, aux_hidden_states, start, end, out) -> None:
        self.model.combine_aux_rows(aux_hidden_states, start, end, out)

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._fast_path is not None:
            # The fast path's measured choice: the stock LM head (its own fused
            # LM-head kernels serve the fused Markov drafting).
            return self.compute_logits(hidden_states)
        from .linears import draft_logits

        return draft_logits(self, hidden_states)

    def sample_sequential(self, speculator, num_reqs, head_hidden) -> bool:
        """The speculator asks the model for its own Markov sampling first: the
        fast path's fused kernels, else upstream's Triton ones."""
        if fast_markov(self, speculator, num_reqs, head_hidden):
            return True
        from .markov import sample_sequential as fused

        return fused(speculator, self, num_reqs, head_hidden)

    def context_overlap(self, num_reqs: int) -> bool:
        """The speculator's FULL-graph context step may run on a side stream
        (module-level `context_overlap`)."""
        return context_overlap(self, num_reqs)

    def defer_context_join(self, ready: torch.cuda.Event) -> None:
        defer_context_join(self, ready)

    @property
    def shards_draft_logits(self) -> bool:
        return shards_draft_logits(self)

    def gather_draft_logits(self, draft_logits, slots) -> None:
        gather_draft_logits(self, draft_logits, slots)

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        mxfp8_dispatch(self, self._vllm_config)
        after_loading(self)


def mxfp8_dispatch(model: torch.nn.Module, vllm_config: VllmConfig) -> None:
    """With the `sm107_specialized` backend (prefill or decode) on SM107: the
    drafter's online-MXFP8 linears take the per-call CuTe DSL / cuBLASLt MXFP8
    dispatch kernel (`nvidia.mxfp8`), as the target's do; before the fast path
    wraps any linear. Nothing changes for a drafter without MXFP8 linears."""
    from vllm.logger import init_logger
    from vllm.models.kimi_k3.nvidia import mxfp8

    if not mxfp8.selected(vllm_config):
        return
    if switched := mxfp8.enable_kimi_k3_mxfp8_dispatch(model):
        init_logger(__name__).info_once(
            "Kimi K3 DSpark drafter: %d online MXFP8 linears use the CuTe DSL "
            "(<= 16 rows) / cuBLASLt MXFP8 dispatch.",
            switched,
        )


def context_proj(backbone, prefix: str):
    """The draft's context projection column-parallel with a gathered output when
    TP > 1 divides it, replacing the stock replicated one before the weights load
    (the checkpoint's `context_proj.weight` is sharded by its loader); None keeps
    the stock one."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    config = backbone.config
    input_size = config.target_hidden_size * config.num_target_layers
    output_size = config.hidden_size
    tp = get_tensor_model_parallel_world_size()
    if tp <= 1 or output_size % tp != 0:
        return None
    return _gathered_linear()(
        input_size,
        output_size,
        bias=False,
        gather_output=False,
        return_bias=False,
        quant_config=backbone.quant_config,
        prefix=maybe_prefix(prefix, "context_proj"),
    )


def install_draft_fold(attn) -> None:
    """Fold the draft block's tokens into heads in the layer's MLA decode
    (`attention.draft_forward_mqa`: one decode row per request instead of one per
    token; the stock `forward_mqa` for a batch it does not fold)."""
    from .attention import draft_forward_mqa

    if not attn.non_causal_multi_token_decode:
        # A causal draft block: the TP decode folds its shared context
        # (attention.causal_folded_decode), and DraftDcp serves it under DCP.
        attn.impl.__class__ = _folded_impl(type(attn.impl))  # type: ignore[arg-type]
        attn.draft_fold = draft_forward_mqa  # read by DraftDcp.eligible
        return
    attn.draft_fold = draft_forward_mqa  # read by DraftDcp.eligible
    attn.impl.__class__ = _folded_impl(type(attn.impl))  # type: ignore[arg-type]


@cache
def _folded_impl(base):
    """`base` (the layer's MLA impl class) whose `forward_mqa` runs the folded
    draft decode first. Keeps the class name (logs, backend checks)."""
    from .attention import draft_forward_mqa

    class Folded(base):  # type: ignore[valid-type, misc]
        def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
            out = draft_forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer)
            if out is None:
                out = super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)
            return out

    Folded.__name__ = base.__name__
    Folded.__qualname__ = base.__qualname__
    return Folded


@cache
def _gathered_linear():
    """`ColumnParallelLinear(gather_output=True)` whose all-gather is the drafter's
    (`comm.DrafterComm.gather_context`, attached at load), NCCL's otherwise."""
    from vllm.distributed import tensor_model_parallel_all_gather
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    class GatheredColumnParallelLinear(ColumnParallelLinear):
        comm = None

        def forward(self, input_):
            shard = super().forward(input_)
            out = None if self.comm is None else self.comm.gather_context(shard)
            return tensor_model_parallel_all_gather(shard) if out is None else out

    return GatheredColumnParallelLinear


def draft_shape(vllm_config: VllmConfig) -> dict | None:
    """What the drafter's load-time reservations are sized by: the largest draft
    batch (requests), the block length `k`, the local attention heads and the
    plan length of captured graphs; None when the draft attention cannot run CAKE
    (DCP returns an LSE: the cute-dsl kernel)."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    spec = vllm_config.speculative_config
    if spec is None or vllm_config.parallel_config.decode_context_parallel_size > 1:
        return None
    if not str(spec.kv_cache_dtype or "").startswith("fp8"):
        return None
    heads = spec.draft_model_config.hf_config.num_attention_heads
    return dict(
        max_reqs=vllm_config.scheduler_config.max_num_seqs,
        k=spec.num_speculative_tokens,
        heads=heads // get_tensor_model_parallel_world_size(),
        max_seq_len=vllm_config.model_config.max_model_len,
    )


def after_loading(model) -> None:
    """Build the Rubin fast path, or else route the drafter's linears through
    DraftGemm and build its mailboxes; reserve the folded draft attention's CAKE
    workspace for the largest draft batch (`model` is a specialized
    `K3DSparkForCausalLM`)."""
    from vllm.logger import init_logger

    from . import linears
    from .attention import reserve_cake_workspace
    from .fast_path import DraftFastPath

    shape = getattr(model, "draft_shape", None)
    reserved = 0
    if shape is not None:
        device = next(model.parameters()).device
        reserved = reserve_cake_workspace(device, **shape)
    model._fast_path = DraftFastPath.build(model._vllm_config, model)
    if model._fast_path is not None:
        init_logger(__name__).info_once(
            "Specialized DSpark drafter: Rubin fast path, CAKE workspace %.0f MiB",
            reserved / 2**20,
        )
        return
    n = linears.install(model.model)
    comm, dcp = install_collectives(model)
    init_logger(__name__).info_once(
        "Specialized DSpark drafter: %d linears on DraftGemm, CAKE workspace %.0f MiB, "
        "collectives %s, DCP attention %s",
        n,
        reserved / 2**20,
        "mailbox" if comm is not None else "stock",
        "mailbox" if dcp is not None else "stock",
    )


def install_collectives(model):
    """Build the drafter's mailboxes (collective: every TP rank runs it at load, in
    the same order) and route the forward, the context projection and the lm_head
    gather through them. Returns (DrafterComm or None, DraftDcp or None)."""
    from vllm.distributed import get_tp_group

    from . import comm as comm_module

    tp = get_tp_group()
    comm = comm_module.build(model, tp)
    if comm is None:
        return None, None
    backbone = model.model
    context = backbone.context_proj
    if hasattr(type(context), "comm"):
        context.comm = comm
    model._drafter_comm = comm
    dcp = _build_dcp(backbone)
    model._drafter_dcp = dcp
    embed: list = []  # the target embedding is aliased after this load: lazily

    def specialized_forward(ids, positions, embeds):
        if not embed:
            embed.append(_prepared_embedding(backbone, tp))
        return forward(backbone, comm, dcp, embed[0], ids, positions, embeds)

    backbone.specialized_forward = specialized_forward
    return comm, dcp


def _build_dcp(backbone):
    """The draft attention's DCP path when DCP = TP (rank d owns head block d)."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.parallel_state import get_dcp_group
    from vllm.logger import init_logger

    from .attention import DraftDcp
    from .comm import ROWS_CAP

    attentions = [layer.self_attn for layer in backbone.layers]
    size = attentions[0].dcp_world_size
    tp = get_tp_group()
    if size <= 1:
        return None
    group = get_dcp_group()
    if group.world_size != tp.world_size or group.rank_in_group != tp.rank_in_group:
        return None
    heads = attentions[0].num_local_heads
    if not all(DraftDcp.eligible(a, heads) for a in attentions):
        return None
    device = next(backbone.parameters()).device
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    try:
        dcp = DraftDcp(
            group.device_group,
            device,
            size,
            group.rank_in_group,
            attentions[0].num_local_heads,
            ROWS_CAP,
            # (read at use: a NIXL P/D instance's is final only after this build)
            interleave=1 if config is None else config.parallel_config,
        )
    except Exception as exc:  # capability fallback: the stock DCP collectives
        init_logger(__name__).warning_once("DSpark draft DCP stays stock: %s", exc)
        return None
    dcp.prepare(attentions)
    return dcp


def _prepared_embedding(backbone, tp):
    """The vocab-parallel embedding's local lookup (`cutedsl.common.embedding`,
    zero rows for ids another rank owns) whose all-reduce `forward` fuses with
    the first draft layer's RMSNorm; None keeps the stock embedding."""
    from ..cutedsl.common.embedding import PreparedEmbedding

    embedding = backbone.embed_tokens
    try:
        return PreparedEmbedding(embedding, tp.world_size, tp.rank_in_group)
    except (ValueError, AttributeError) as exc:
        from vllm.logger import init_logger

        init_logger(__name__).info_once("DSpark draft embedding stays stock: %s", exc)
        return None


# Rows up to which the embedding's all-reduce + first RMSNorm run fused (ArNorm,
# ~8.4 us at 16 rows) instead of the stock lookup + all-reduce + RMSNorm (~14 us);
# above it the fused one-shot trails (13.7 us at 48 rows).
EMBED_ROWS = 16
# Rows up to which the draft layers' all-reduce + RMSNorm sites run ArNorm instead
# of flashinfer's fused one-shot. Per call in isolation (8 GB300 ranks, us, ArNorm /
# flashinfer): 6.7 / 6.6 at 4 rows, 8.4 / 7.2 at 16, 13.7 /
# 8.2 at 48.
LAYER_AR_ROWS = 0


def forward(backbone, comm, dcp, embed, input_ids, positions, inputs_embeds):
    """`K3DSparkModel.forward` with the embedding's all-reduce fused into the
    first RMSNorm (ArNorm) and the draft attention on `dcp`, or None (the stock
    forward) for a batch these do not serve. Same layers, same order."""
    from vllm.models.common.ops.fused_allreduce_rms_norm import (
        fused_allreduce_rms_norm,
    )

    from .comm import ROWS_CAP

    rows = input_ids.shape[0] if inputs_embeds is None else inputs_embeds.shape[0]
    if not 1 <= rows <= ROWS_CAP:
        return None
    layers = backbone.layers

    site = [1]  # the embedding's ArNorm takes parity 0

    def reduce(x, residual, norm):
        if rows <= LAYER_AR_ROWS:
            out = comm.ar_norm(x, residual, norm, site[0] % 2)
            site[0] += 1
            if out is not None:
                return out
        return fused_allreduce_rms_norm(x, residual, norm)

    first_norm = layers[0].input_layernorm
    if (
        inputs_embeds is None
        and embed is not None
        and rows <= EMBED_ROWS
        and first_norm.weight.dtype == torch.bfloat16
    ):
        partial = torch.empty(
            (rows, embed.weight.shape[1]),
            dtype=embed.weight.dtype,
            device=input_ids.device,
        )
        embed.kernels[input_ids.dtype](
            input_ids, embed.weight, partial, embed.start, embed.vocab
        )
        out = comm.ar_norm(partial, None, first_norm, 0)
        assert out is not None, (tuple(partial.shape), partial.dtype)  # BF16 checked
        hidden, residual = out
    else:
        if inputs_embeds is None:
            inputs_embeds = backbone.embed_input_ids(input_ids)
        residual = inputs_embeds
        hidden = first_norm(inputs_embeds)
    for index, layer in enumerate(layers):
        if index > 0:
            hidden, residual = reduce(hidden, residual, layer.input_layernorm)
        out = None
        if dcp is not None:
            out = dcp.forward(layer.self_attn, positions, hidden, index % 2)
        if out is None:
            out = layer.self_attn(positions=positions, hidden_states=hidden)
        hidden, residual = reduce(out, residual, layer.post_attention_layernorm)
        hidden = layer.mlp(hidden)
    hidden, _ = reduce(hidden, residual, backbone.final_norm)
    return hidden


# The eager context step shards its rows over the TP group (each rank combines 1/tp
# of the rows, then one all-gather of the [rows, hidden] result) from this many rows
# per rank. At 256 rows per rank the replicated context GEMM (rows x 35840 x 7168)
# costs (tp - 1) x ~36 us more than the shard, while the all-gather of
# 256 x tp x 7168 BF16 rows is ~25-40 us (VR200 NVLink).
CONTEXT_ROW_SHARD_MIN_ROWS = 256


def output_rows(linear) -> int:
    """A projection's full output rows (`output_size` of a column-parallel one)."""
    return getattr(linear, "output_size", None) or linear.weight.shape[0]


def aux_rows(aux: list[torch.Tensor], start: int, end: int) -> torch.Tensor:
    """Rows [start, end) of the target aux hidden states concatenated along the
    hidden dim ([end - start, len(aux) * H]): a strided view when the aux states
    are adjacent column blocks of one row-major buffer (no copy), else the
    concatenation of only these rows."""
    h0 = aux[0]
    width = h0.shape[-1]
    elem = h0.element_size()
    adjacent = (
        h0.dim() == 2
        and h0.stride(1) == 1
        and h0.stride(0) >= len(aux) * width
        and all(
            h.dim() == 2
            and h.dtype == h0.dtype
            and h.shape == h0.shape
            and h.stride() == h0.stride()
            and h.untyped_storage().data_ptr() == h0.untyped_storage().data_ptr()
            and h.data_ptr() == h0.data_ptr() + i * width * elem
            for i, h in enumerate(aux)
        )
    )
    if adjacent:
        return h0.as_strided(
            (end - start, len(aux) * width),
            (h0.stride(0), 1),
            h0.storage_offset() + start * h0.stride(0),
        )
    return torch.cat([h[start:end] for h in aux], dim=-1)


def sharded_combine(aux, start, end, out, combine, projection) -> None:
    """The eager context step's `out` [end - start, H] = `combine(cat(aux rows
    [start, end)))`, reading adjacent aux column blocks in place (`aux_rows`).

    With a column-parallel context `projection` (the specialized drafters'
    gathered one: each rank already streams 1/TP of the weight, and its forward
    all-gathers the columns, a collective every rank runs on the same rows) every
    rank combines every row. With a replicated one (TP not dividing it), every TP
    rank holds the same target rows and the drafter step is TP-replicated, so from
    `CONTEXT_ROW_SHARD_MIN_ROWS` rows per rank each rank combines a contiguous 1/tp
    of the rows (the same per-row math) and the TP group all-gathers the result.
    All TP ranks call this with the same rows."""
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
    )

    num_rows = end - start
    if num_rows <= 0:
        return
    tp = get_tensor_model_parallel_world_size()
    replicated = projection.weight.shape[0] == output_rows(projection)
    if tp == 1 or not replicated or num_rows < tp * CONTEXT_ROW_SHARD_MIN_ROWS:
        out.copy_(combine(aux_rows(aux, start, end)))
        return
    chunk = -(-num_rows // tp)
    lo = start + get_tensor_model_parallel_rank() * chunk
    hi = min(end, lo + chunk)
    local = combine(aux_rows(aux, lo, hi))
    if hi - lo < chunk:  # the last rank's short shard: pad to the gather size
        padded = local.new_zeros((chunk, local.shape[-1]))
        padded[: hi - lo].copy_(local)
        local = padded
    out.copy_(tensor_model_parallel_all_gather(local, dim=0)[:num_rows])


def fast_markov(model, spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
    """The fast path's fused Markov drafting of every position in one call
    (`DraftFastPath.greedy_markov`), from the DSpark speculator's
    `sample_sequential` hook: greedy drafting, or probabilistic drafting with the
    stock loop's draws and this rank's columns of the draft-logits cache. Only plain
    anchor-as-first drafting qualifies; anything else, or a call the fast path does
    not cover, returns False (nothing launched) and keeps the other paths. Under
    strict coverage a bypass refuses instead."""
    fast = getattr(model, "_fast_path", None)
    if fast is None:
        return False
    steps = spec.num_speculative_steps
    bypass = (
        (getattr(spec, "_draft_topk", None) is not None, "top-k drafting"),
        (getattr(spec, "use_confidence_head", False), "a confidence head"),
        (
            getattr(spec, "acceptance_estimator", None) is not None,
            "an acceptance estimator",
        ),
        (getattr(spec, "draft_watermarker", None) is not None, "a draft watermark"),
        (
            not getattr(spec, "sample_from_anchor", False),
            "drafts that do not sample from the anchor",
        ),
        (
            getattr(spec, "num_query_per_req", None) != steps,
            "a query count other than the draft steps",
        ),
    )
    cache = spec.draft_logits
    if cache is not None:
        bypass += (
            (spec.use_fp64_gumbel, "FP64 Gumbel draws"),
            (
                getattr(spec, "_d2t_scatter_index", None) is not None,
                "a draft-to-target vocab map",
            ),
            (cache.row_mapping is not None, "remapped draft-logit rows"),
        )
    reason = next((why for failed, why in bypass if failed), None)
    if reason is not None:
        if fast.strict:
            raise RuntimeError(
                f"DSpark draft model requires fused Markov drafting; {reason} would "
                "draft on the stock loop (kimi_k3_strict_coverage)"
            )
        return False
    num_sample = num_reqs * steps
    # Anchor-as-first: sample row k is query row k, and each request's anchor is its
    # first query token.
    anchors = spec.input_buffers.input_ids[: num_reqs * steps : steps]
    draft = spec.draft_tokens[:num_reqs]
    hidden = head_hidden[:num_sample]
    if cache is None:
        return fast.greedy_markov(model, hidden, anchors, draft)
    sampling = (
        spec.temperature,
        spec.seeds,
        spec.sample_idx_mapping[:num_sample],
        spec.sample_pos[:num_sample],
        cache.values,
    )
    return fast.greedy_markov(model, hidden, anchors, draft, sampling)


def context_overlap(model, num_reqs: int) -> bool:
    """Whether a captured draft of `num_reqs` requests may run its context step
    (combine + context K/V) on a side stream, joined by the first draft layer
    before its attention core (`defer_context_join`): the fast path's
    CONTEXT_OVERLAP / GQA_CONTEXT_OVERLAP rows, with the pieces that take the join
    prepared."""
    fast = getattr(model, "_fast_path", None)
    return fast is not None and fast.context_overlap(model, num_reqs)


def defer_context_join(model, ready: torch.cuda.Event) -> None:
    """The context step's work is recorded in `ready` (on a side stream): the first
    draft layer's attention waits for it before any core."""
    model._fast_path.defer_context_join(model, ready)


def shards_draft_logits(model) -> bool:
    """Whether the fast path's probabilistic drafting may leave only this rank's
    columns of the draft-logits cache rows (`gather_draft_logits` completes them)."""
    fast = getattr(model, "_fast_path", None)
    return fast is not None and fast.sampled and bool(fast.batches)


def gather_draft_logits(model, draft_logits, slots) -> None:
    """Complete the draft-logits rows of `slots` the fast path wrote by vocabulary
    columns, on every rank (eager; every TP rank calls it together)."""
    fast = getattr(model, "_fast_path", None)
    if fast is not None:
        fast.gather_draft_logits(draft_logits, slots)
