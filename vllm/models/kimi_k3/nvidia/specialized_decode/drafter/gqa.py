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
- on FlashInfer, the query's QK RMSNorm, RoPE and K/V cache write run as one
  `fused_qknorm_rope_cache` (`_attention`), and the context K/V's K RMSNorm,
  RoPE and cache writes of every layer as one `ContextKVWriter` launch.

The draft attention stays the stock sliding-window backend.
"""

import torch

from vllm import _custom_ops as ops
from vllm.compilation.decorators import ignore_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.model_executor.models.qwen3_dspark import (
    Qwen3DSparkForCausalLM,
    Qwen3DSparkModel,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.common.ops.draft_context_kv import (
    ContextKVWriter,
    shared_slot_mapping,
)
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.v1.attention.backends.flashinfer import FlashInferImpl

from .linears import DraftGemm
from .model import EMBED_ROWS, _gathered_linear, _prepared_embedding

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
        self._comm = None
        self._tp = None
        self._embed: list = []  # the target embedding, aliased after the load
        self._fused_qk = all(_fusable(layer.self_attn) for layer in self.layers)
        rope = self.layers[0].self_attn.rotary_emb
        cache_dtypes = {layer.self_attn.attn.kv_cache_dtype for layer in self.layers}
        self._context_kv_writer = (
            ContextKVWriter()
            if self._fused_qk
            and rope.rotary_dim == rope.head_size
            and len(cache_dtypes) == 1
            else None
        )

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

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        writer = self._context_kv_writer
        if (
            writer is None
            or context_states.dtype != torch.bfloat16
            or shared_slot_mapping(context_slot_mapping) is None
        ):
            super().precompute_and_store_context_kv(
                context_states, context_positions, context_slot_mapping
            )
            return
        kv = self._project_context_kv_token_major(
            context_states,
            context_states.shape[0],
            self._num_attn_layers,
            self._num_kv_heads,
            self._head_dim,
        )
        writer(
            self._attn_layers,
            kv,
            self._k_norm_weights,
            context_positions,
            self._rope_cos_sin_cache.to(kv.dtype),  # as the stock context RoPE
            context_slot_mapping,
            self._rms_norm_eps,
        )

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
        for index, layer in enumerate(self.layers):
            if index > 0:
                hidden, residual = fused_allreduce_rms_norm(
                    hidden, residual, layer.input_layernorm
                )
            hidden = _attention(layer.self_attn, positions, hidden, self._fused_qk)
            hidden, residual = fused_allreduce_rms_norm(
                hidden, residual, layer.post_attention_layernorm
            )
            hidden = layer.mlp(hidden)
        hidden, _ = fused_allreduce_rms_norm(hidden, residual, self.norm)
        return hidden


def _fusable(attn) -> bool:
    """Whether `fused_qknorm_rope_cache` matches the layer's own ops and cache."""
    impl, rope = attn.attn.impl, attn.rotary_emb
    return (
        isinstance(impl, FlashInferImpl)
        and not impl.is_kvcache_nvfp4
        and impl.kv_sharing_target_layer_name is None
        and impl.dcp_world_size == 1
        and attn.attn.kv_cache_dtype in ("auto", "bfloat16", "fp8", "fp8_e4m3")
        and attn.v_scale is None
        and type(rope).forward_cuda is RotaryEmbedding.forward_cuda
        and rope.is_neox_style
        and rope.rotary_dim % 8 == 0
        and attn.head_dim in (64, 128, 192, 256)
    )


def _attention(attn, positions, hidden, fused: bool) -> torch.Tensor:
    """`DFlashQwen3Attention.forward`, with the QK norm, RoPE and K/V cache write
    in one kernel when `fused` and the step writes the cache."""
    layer = attn.attn
    _, _, kv_cache, slot_mapping = get_attention_context(layer.layer_name)
    if not fused or slot_mapping is None or kv_cache.numel() == 0:
        return attn(positions=positions, hidden_states=hidden)
    qkv, _ = attn.qkv_proj(hidden)
    # FlashInfer's (blocks, heads, block_size, 2 * head_dim) cache, as in its
    # `do_kv_cache_update`.
    key_cache, value_cache = kv_cache.transpose(1, 2).split(attn.head_dim, dim=-1)
    q, _, _ = ops.fused_qknorm_rope_cache(
        qkv,
        attn.q_norm.weight,
        attn.k_norm.weight,
        attn.rotary_emb.cos_sin_cache,  # as the stock RoPE: any dtype
        positions,
        slot_mapping,
        key_cache,
        value_cache,
        attn.num_heads,
        attn.num_kv_heads,
        attn.head_dim,
        attn.rotary_emb.rotary_dim,
        attn.q_norm.variance_epsilon,
        kv_cache_dtype=layer.kv_cache_dtype,
        k_scale=layer._k_scale,
        v_scale=layer._v_scale,
    )
    output, _ = attn.o_proj(layer(q, None, None))
    return output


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
