# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's GQA DSpark drafter (`Qwen3DSparkModel` drafts of
Kimi K3.1, e.g. Inferact/Kimi-K3.1-Pro-DSpark: GQA sliding-window layers).

What changes against the stock `Qwen3DSparkForCausalLM` (all exact up to the
summation order of a GEMM):
- `fc` (the context projection, replicated in the stock model) is
  column-parallel with its output gathered on the drafter's mailbox.
- every drafter linear, the fused context K/V projection and the lm_head shard
  run on `linears.DraftGemm`.
- the `k` sequential Markov steps run fused (`markov.py`).
- the row-parallel `o_proj` / `down_proj` partials are reduced in the RMSNorm
  that follows (`fused_allreduce_rms_norm`, as the compiled stock model fuses
  them), and at small batches the embedding's all-reduce is fused with the first
  RMSNorm (`comm.DrafterComm.ar_norm`).
- the context K/V of every layer is written to the caches in one launch.

The draft attention stays the stock sliding-window backend.
"""

import os

import torch
import triton
import triton.language as tl

from vllm.compilation.decorators import ignore_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_dspark import (
    Qwen3DSparkForCausalLM,
    Qwen3DSparkModel,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm

from .linears import DraftGemm
from .model import EMBED_ROWS, _gathered_linear, _prepared_embedding, replicated_embed

DRAFT_ARCH = "Qwen3DSparkModel"


@ignore_torch_compile
class SpecializedQwen3DSparkModel(Qwen3DSparkModel):
    """`Qwen3DSparkModel` whose row-parallel outputs are reduced by the RMSNorm
    after them (`forward`)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        for layer in self.layers:
            layer.self_attn.o_proj.reduce_results = False
            layer.mlp.down_proj.reduce_results = False
        self._context_kv_gemm: DraftGemm | None = None
        self._draft_mc = None
        self._draft_mc15 = None
        self._comm = None
        self._tp = None
        self._embed: list = []  # the target embedding, aliased after the load
        # (slot mapping, KV cache) pointers per layer -> _store_context_kv_kernel table
        self._context_kv_tables: dict[tuple, torch.Tensor] = {}

    def _project_context_kv_token_major(
        self,
        context_states: torch.Tensor,
        num_ctx: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> torch.Tensor:
        gemm = self._context_kv_gemm
        if (
            gemm is None
            or gemm.weight is not self._fused_kv_weight
            or self._fused_kv_bias is not None
        ):
            return super()._project_context_kv_token_major(
                context_states, num_ctx, num_layers, num_kv_heads, head_dim
            )
        normed = self._normalize_context_states(context_states).contiguous()
        out = torch.empty(num_ctx, gemm.n, dtype=normed.dtype, device=normed.device)
        gemm.run(normed, out)
        return out.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)

    def _store_context_kv(
        self,
        all_k_final: torch.Tensor,
        all_v: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None],
    ) -> None:
        """`reshape_and_cache_flash` of every layer in one launch."""
        table = self._context_kv_table(all_k_final, all_v, context_slot_mapping)
        if table is None:
            super()._store_context_kv(all_k_final, all_v, context_slot_mapping)
            return
        num_layers, num_ctx, num_kv_heads, head_dim = all_k_final.shape
        cache = self._attn_layers[0].kv_cache
        _store_context_kv_kernel[(num_ctx, num_layers)](
            all_k_final,
            all_v,
            table,
            num_ctx,
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            PAGE=cache.shape[2],
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            BLOCK_H=triton.next_power_of_2(num_kv_heads),
            num_warps=1,
        )

    def _context_kv_table(
        self,
        all_k: torch.Tensor,
        all_v: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None],
    ) -> torch.Tensor | None:
        """The per-layer (slot mapping, KV cache) pointers when every layer's
        cache update is FlashAttention's plain-dtype `reshape_and_cache_flash` on
        same-layout caches; None otherwise."""
        from vllm.v1.attention.backend import AttentionType
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

        layers = self._attn_layers
        slots = (
            list(context_slot_mapping)
            if isinstance(context_slot_mapping, (list, tuple))
            else [context_slot_mapping] * len(layers)
        )
        caches = [layer.kv_cache for layer in layers]
        first = caches[0]
        num_ctx, head_dim = all_k.shape[1], all_k.shape[-1]
        if not (
            all_k.is_contiguous()
            and all_v.is_contiguous()
            and all_v.shape == all_k.shape
            and first.dim() == 4
            and first.stride(-1) == 1
            and first.shape[-1] == 2 * head_dim
            and all(
                type(layer.impl).do_kv_cache_update
                is FlashAttentionImpl.do_kv_cache_update
                and layer.impl.attn_type == AttentionType.DECODER
                and layer.impl.kv_cache_dtype == "auto"
                for layer in layers
            )
            and all(
                c.dtype == all_k.dtype
                and c.shape == first.shape
                and c.stride() == first.stride()
                for c in caches
            )
            and all(
                s is not None
                and s.dtype == torch.int64
                and s.shape == (num_ctx,)
                and s.is_contiguous()
                for s in slots
            )
        ):
            return None
        key = tuple((s.data_ptr(), c.data_ptr()) for s, c in zip(slots, caches))
        table = self._context_kv_tables.get(key)
        if table is None:
            if torch.cuda.is_current_stream_capturing():
                return None  # no host-to-device copy in a capture
            table = torch.tensor(key, dtype=torch.int64, device=all_k.device)
            self._context_kv_tables[key] = table
        return table

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`DFlashQwen3Model.forward` with explicit reductions (see the class)."""
        from .comm import ROWS_CAP

        comm = self._comm
        rows = input_ids.shape[0] if input_embeds is None else input_embeds.shape[0]
        first_norm = self.layers[0].input_layernorm
        embed = None
        if (
            comm is not None
            and input_embeds is None
            and not self.has_separate_mask_embedding
            and 1 <= rows <= min(EMBED_ROWS, ROWS_CAP)
            and first_norm.weight.dtype == torch.bfloat16
        ):
            if not self._embed:
                self._embed.append(_prepared_embedding(self, self._tp))
            embed = self._embed[0]
        if embed is not None:
            partial = torch.empty(
                (rows, embed.weight.shape[1]),
                dtype=embed.weight.dtype,
                device=input_ids.device,
            )
            from .owner_emb import owner_embed

            out = owner_embed(comm, embed, input_ids, first_norm)  # K31_DRF_OWNER_EMB
            if out is None:
                out = replicated_embed(comm, embed, input_ids, first_norm)
            if out is None:
                embed.kernels[input_ids.dtype](
                    input_ids, embed.weight, partial, embed.start, embed.vocab
                )
                out = comm.ar_norm(partial, None, first_norm, 0)
            assert out is not None, (tuple(partial.shape), partial.dtype)
            hidden, residual = out
        else:
            if input_embeds is None:
                input_embeds = self.embed_input_ids(input_ids)
            residual = input_embeds
            hidden = first_norm(input_embeds)
        # DRAFT32 knobs (read per forward, i.e. per capture): K31_DRF_AR2=1 the
        # layer sites on the two-shot ArNorm2; K31_DRF_LAYER_AR_ROWS=N the one-shot
        # ArNorm up to N rows. Default: flashinfer fused all-reduce + RMSNorm.
        # Both read through K31_AB (hybrid_drafter: same-boot arms; note
        # "drf_arrows"). These sites are the drafter's own: the ArNorm path never
        # calls the standalone FlashInfer all-reduce, so HDO-AR1's one-shot row cap
        # (K31_FI_AR_ONESHOT_ROWS) cannot apply to a site this switch takes.
        from vllm.v1.worker.gpu import k31_ab

        two_shot = comm is not None and k31_ab.env("K31_DRF_AR2", "0") == "1"
        ar_rows = int(k31_ab.env("K31_DRF_LAYER_AR_ROWS", "0") or 0)
        if (
            comm is not None
            and k31_ab.ENABLED
            and not torch.cuda.is_current_stream_capturing()
            and any(int(v or 0) > 0 for v in k31_ab.values("K31_DRF_LAYER_AR_ROWS", "0"))
        ):
            # Compile the residual ArNorm eagerly (warmup) so no variant capture
            # compiles it.
            from .comm import compile_ar_norm

            compile_ar_norm(comm.tp, True, ROWS_CAP, comm.device)
        if (
            self._draft_mc is not None
            and rows == 10
            and not two_shot
            and rows > ar_rows
        ):
            from .draft_mc import active

            if active(self, hidden, residual):
                k31_ab.note("draft_mc10")
                return self._draft_mc.run(self, positions, hidden, residual)
        if (
            self._draft_mc15 is not None
            and rows == 15
            and not two_shot
            and rows > ar_rows
        ):
            from .draft_mc import active

            if active(self, hidden, residual, self._draft_mc15):
                k31_ab.note("draft_mc15")
                return self._draft_mc15.run(self, positions, hidden, residual)
        site = [1]  # the embedding's ArNorm takes parity 0

        def reduce(x, res, norm):
            out = None
            if two_shot:
                out = comm.ar_norm2(x, res, norm, site[0] % 2)
            elif comm is not None and rows <= ar_rows:
                out = comm.ar_norm(x, res, norm, site[0] % 2)
                if out is not None:
                    k31_ab.note("drf_arrows")
            site[0] += 1
            if out is not None:
                return out
            return fused_allreduce_rms_norm(x, res, norm)

        for index, layer in enumerate(self.layers):
            if index > 0:
                hidden, residual = reduce(hidden, residual, layer.input_layernorm)
            hidden = layer.self_attn(positions=positions, hidden_states=hidden)
            hidden, residual = reduce(hidden, residual, layer.post_attention_layernorm)
            hidden = layer.mlp(hidden)
        hidden, _ = reduce(hidden, residual, self.norm)
        return hidden


@triton.jit
def _store_context_kv_kernel(
    # [L, num_ctx, NUM_KV_HEADS, HEAD_DIM], contiguous
    k_ptr,
    v_ptr,
    # [L, 2]: slot mapping (int64), KV cache [blocks, heads, PAGE, 2 * HEAD_DIM]
    layer_table_ptr,
    num_ctx,
    cache_stride_block,
    cache_stride_head,
    cache_stride_page,
    PAGE: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # reshape_and_cache_flash of one context row of one layer: K to the first
    # half of the row's cache slot, V to the second; negative slots are skipped.
    row = tl.program_id(0)
    layer = tl.program_id(1)
    entry = layer_table_ptr + layer * 2
    slot_mapping_ptr = tl.load(entry).to(tl.pointer_type(tl.int64))
    slot = tl.load(slot_mapping_ptr + row)
    if slot < 0:
        return
    cache_ptr = tl.load(entry + 1).to(tl.pointer_type(k_ptr.dtype.element_ty))
    head = tl.arange(0, BLOCK_H)[:, None]
    dim = tl.arange(0, HEAD_DIM)[None, :]
    mask = head < NUM_KV_HEADS
    src = (layer * num_ctx + row) * NUM_KV_HEADS * HEAD_DIM + head * HEAD_DIM + dim
    dst = (
        cache_ptr
        + (slot // PAGE) * cache_stride_block
        + head * cache_stride_head
        + (slot % PAGE) * cache_stride_page
        + dim
    )
    tl.store(dst, tl.load(k_ptr + src, mask=mask), mask=mask)
    tl.store(dst + HEAD_DIM, tl.load(v_ptr + src, mask=mask), mask=mask)


class SpecializedQwen3DSparkForCausalLM(Qwen3DSparkForCausalLM):
    """The stock GQA DSpark drafter with the changes listed above, built in place
    of `Qwen3DSparkForCausalLM` (`model.register`). Same weights and names."""

    model_cls = SpecializedQwen3DSparkModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        backbone = self.model
        if getattr(backbone, "use_aux_hidden_state", False):
            proj = _gathered_fc(backbone.fc, maybe_prefix(prefix, "model"))
            if proj is not None:
                backbone.fc = proj

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        from .linears import draft_logits

        return draft_logits(self, hidden_states)

    def prepare_markov_cache(self, spec, target_model) -> None:
        """Standalone k5 uses the same dense multicast cache as hybrid."""
        pc = getattr(
            spec.vllm_config.speculative_config, "target_parallel_config", None
        )
        if (
            spec.num_speculative_steps != 5
            or pc is None
            or pc.data_parallel_size != 1
            or pc.enable_expert_parallel
            or pc.tensor_parallel_size != 8
            or pc.decode_context_parallel_size != 8
            or pc.pipeline_parallel_size != 1
        ):
            return Qwen3DSparkForCausalLM.prepare_markov_cache(self, spec, target_model)

        from vllm import envs
        from vllm.logger import init_logger

        from .markov import _small_dcp8, why_not
        from .publication import Publisher

        spec._standalone_markov_writer = None
        comm = getattr(self, "_drafter_comm", None)
        cache = spec.draft_logits
        if (
            not envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE
            or os.environ.get("VLLM_K3_SHARDED_MARKOV", "1") == "0"
            or spec.max_num_reqs < 5
            or spec.use_fp64_gumbel
            or spec._sharded_sequential_comm is not None
            or spec._draft_topk is not None
            or cache is None
            or cache.row_mapping is not None
            or comm is None
            or comm.tp != 8
            or comm.logits is None
            or comm.logits_cap != 64
            or comm.vocab_shard != 20480
            or why_not(spec, self, 5) is not None
            or not _small_dcp8(spec, self.model.markov_head.markov_w2.weight)
        ):
            return
        old = cache.values
        if (
            old.shape != (spec.max_num_reqs, 5, 163840)
            or old.dtype != torch.bfloat16
            or not old.is_contiguous()
            or torch.cuda.get_device_capability(old.device) != (10, 3)
            or "GB300" not in torch.cuda.get_device_name(old.device)
        ):
            return
        writer = Publisher(comm.group, old.device, 5, len(old))
        if writer.mc:
            writer.values.copy_(old)
            cache.values = writer.values
            spec._standalone_markov_writer = writer
            init_logger(__name__).info(
                "DSpark standalone k5 Markov writer created: rank=%d slots=%d",
                writer.rank,
                len(old),
            )

    def sample_sequential(self, speculator, num_reqs, head_hidden) -> bool:
        """The speculator asks the model for its own Markov sampling first."""
        from .markov import sample_sequential as fused

        return fused(speculator, self, num_reqs, head_hidden)

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        _after_loading(self)


def _gathered_fc(fc, prefix: str):
    """`fc` column-parallel with a gathered output when TP > 1 divides it,
    replacing the replicated one before the weights load; None keeps it."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    tp = get_tensor_model_parallel_world_size()
    if tp <= 1 or fc.output_size % tp != 0:
        return None
    return _gathered_linear()(
        fc.input_size,
        fc.output_size,
        bias=False,
        gather_output=False,
        return_bias=False,
        params_dtype=fc.params_dtype,
        quant_config=fc.quant_config,
        prefix=maybe_prefix(prefix, "fc"),
    )


def _after_loading(model) -> None:
    """Route the drafter's linears and its fused context K/V projection through
    DraftGemm and build its collectives (every TP rank, in the same order)."""
    from vllm.distributed import get_tp_group
    from vllm.logger import init_logger

    from . import comm as comm_module
    from . import linears

    backbone = model.model
    n = linears.install(backbone)
    weight = backbone._fused_kv_weight
    if weight is not None and backbone._fused_kv_bias is None:
        gemm = DraftGemm(weight)
        if gemm.eligible:
            backbone._context_kv_gemm = gemm
            n += 1
    tp = get_tp_group()
    comm = comm_module.build(model, tp)
    if comm is not None:
        if hasattr(type(backbone.fc), "comm"):
            backbone.fc.comm = comm
        model._drafter_comm = comm
        backbone._comm, backbone._tp = comm, tp
    init_logger(__name__).info_once(
        "Specialized GQA DSpark drafter: %d linears on DraftGemm, collectives %s",
        n,
        "mailbox" if comm is not None else "stock",
    )
    # I2b (opt-in K31_DRF_NODE_SHARD=4|8, also through K31_AB): the drafter MLP
    # de-replicated over a DEP group of G ranks. Collective over the world.
    from . import node_shard

    node_shard.build(model)
    if tp.world_size == 8:
        from .draft_mc import prepare

        backbone._draft_mc = prepare(backbone, comm, tp)
        backbone._draft_mc15 = prepare(backbone, comm, tp, rows=15)
