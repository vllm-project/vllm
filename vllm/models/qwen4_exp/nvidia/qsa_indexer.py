# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp weight-free QSA indexer."""

from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.tree import (
    active_tree,
    batch_topology,
    parse_tree_spec,
    verify_tree,
)

from ..common.qsa_indexer import (
    QSACompressedKeyCache,
    QSAIndexerMetadata,
    QSARawKeyCache,
    canonical_qsa_rope_positions,
)
from .ops.qsa_prepare import qsa_prepare

if TYPE_CHECKING:
    from .qsa import Qwen4ExpQSAAttention

# Device copies of tree tables, keyed by tree shape and device (created outside
# CUDA-graph capture).
_TREE_TENSORS: dict[tuple, dict[str, torch.Tensor]] = {}


def is_dynamic_tree(tree) -> bool:
    """True for a ``DynamicTreeSpec`` (``speculative_token_tree = "dynamic:N:D[:W]"``):
    the topology of each request is read at run time from ``batch_topology()``; a
    ``SpecTree`` is one static topology.
    """
    return bool(getattr(tree, "is_dynamic", False))


def qsa_tree_topology_tensors(tree, num_requests: int) -> dict[str, torch.Tensor]:
    """Per-request tables of a dynamic tree verify batch (``batch_topology()``, row b =
    the batch's b-th request): ``depth`` int32 [R, V] and ``ancestor_at_depth`` int32
    [R, V, D + 1] (persistent runner buffers, so CUDA graphs keep reading the current
    step's topology). Checks shapes only (no device sync).
    """
    topo = batch_topology()
    if topo is None:
        raise RuntimeError(
            "QSA dynamic tree verify needs the batch topology "
            "(vllm.v1.worker.gpu.spec_decode.tree."
            "set_batch_topology) before the target forward"
        )
    num_nodes, depth1 = tree.num_nodes, tree.max_depth + 1
    depth, anc = topo.depth, topo.anc
    if (
        depth.dim() != 2
        or depth.shape[1] != num_nodes
        or tuple(anc.shape) != (depth.shape[0], num_nodes, depth1)
        or depth.dtype != torch.int32
        or anc.dtype != torch.int32
        or not depth.is_contiguous()
        or not anc.is_contiguous()
    ):
        raise RuntimeError(
            f"QSA dynamic tree: batch topology depth {tuple(depth.shape)} "
            f"{depth.dtype} / anc {tuple(anc.shape)} "
            f"{anc.dtype} do not match V = {num_nodes}, D + 1 = {depth1} (contiguous "
            "int32 [R, V], [R, V, D + 1])"
        )
    if depth.shape[0] < num_requests:
        raise RuntimeError(
            f"QSA dynamic tree: batch topology has {depth.shape[0]} rows for "
            f"{num_requests} verify requests"
        )
    return {"depth": depth, "ancestor_at_depth": anc}


def qsa_tree_tensors(tree, device: torch.device) -> dict[str, torch.Tensor]:
    """``tree.tensors(device)`` shared by every QSA layer (depth, ancestor_at_depth,
    ancestor_mask, ...).
    """
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.accelerator.current_device_index())
    key = (tuple(tree.parent), tuple(tree.rank), str(device))
    tensors = _TREE_TENSORS.get(key)
    if tensors is None:
        # SpecTree caches its device tables per str(device); reuse them when the runner
        # already made them.
        cached = getattr(tree, "_tensors", {}).get(str(device))
        if (
            cached is None
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError(
                "QSA tree tables must be created before CUDA-graph capture: call "
                "QSAIndexer.prepare_tree(tree) (or tree.tensors(device), or run an "
                "eager tree verify step) first"
            )
        tensors = cached if cached is not None else tree.tensors(device)
        assert all(t.is_contiguous() for t in tensors.values())
        _TREE_TENSORS[key] = tensors
    return tensors


def apply_qsa_rope(
    rotary_emb: nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply the main attention's exact 1D/MRoPE composition to QSA heads."""
    num_tokens, _, head_dim = tensor.shape
    rotary_dim = rotary_emb.rotary_dim
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
    cos_sin = cache[positions]
    cos, sin = cos_sin.chunk(2, dim=-1)
    if positions.ndim == 2:
        shape = tensor.shape
        tensor, _ = triton_mrope(
            tensor.reshape(num_tokens, -1),
            tensor.new_empty((num_tokens, head_dim)),
            cos,
            sin,
            rotary_emb.mrope_section,
            head_dim,
            rotary_dim,
            rotary_emb.mrope_interleaved,
            rotary_emb.is_neox_style,
        )
        return tensor.reshape(shape)

    rotated = rotary_emb.apply_rotary_emb.forward_cuda(
        tensor[..., :rotary_dim],
        cos,
        sin,
    )
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


def _supports_fused_pre_indexer(
    rotary_emb: nn.Module,
    head_dim: int,
    num_kv_heads: int,
    compress_ratio: int,
) -> bool:
    rotary_dim = int(rotary_emb.rotary_dim)
    mrope_section = getattr(rotary_emb, "mrope_section", None)
    return (
        bool(getattr(rotary_emb, "is_neox_style", False))
        and (
            not mrope_section
            or (
                len(mrope_section) == 3
                and sum(mrope_section) == rotary_dim // 2
                and bool(getattr(rotary_emb, "mrope_interleaved", False))
            )
        )
        and head_dim == 128
        and rotary_dim == 64
        and num_kv_heads == 1
        and compress_ratio > 1
        and compress_ratio & (compress_ratio - 1) == 0
    )


class QSAIndexer(nn.Module):
    """QSA projection weights, indexer caches, and paged, weight-free selection.

    `prefix` must be the checkpoint's indexer prefix, normally
    `model.layers.N.self_attn.indexer`.  Consequently the trainable names are
    `index_qk_proj`, `q_layernorm` and `k_layernorm` under that prefix.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        rotary_emb: nn.Module,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if vllm_config.cache_config is None:
            raise ValueError("QSA requires a paged KV cache")
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")

        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        from .ops.qsa_indexer import (
            QSA_TOPK_BACKENDS,
            init_gvr2,
            use_gvr2_topk,
        )

        self.topk_backend = vllm_config.kernel_config.sparse_indexer_topk_backend
        if self.topk_backend not in QSA_TOPK_BACKENDS:
            raise ValueError(
                f"sparse_indexer_topk_backend={self.topk_backend!r} is not "
                f"supported by Qwen4Exp QSA; use one of {QSA_TOPK_BACKENDS}"
            )
        # Width 64 is float4-aligned, so this only checks platform and k.
        if use_gvr2_topk(self.topk_backend, self.token_topk // self.compress_ratio, 64):
            init_gvr2(vllm_config.scheduler_config.max_num_batched_tokens)
        self.rotary_emb = rotary_emb
        self.use_fused_pre_indexer = _supports_fused_pre_indexer(
            rotary_emb,
            self.index_head_dim,
            self.index_kv_heads,
            self.compress_ratio,
        )
        self.prefix = prefix
        # MTP step 0 selects the target-aligned rows; later steps reuse them
        # while continuing to update the QSA indexer cache.
        self.skip_topk = False

        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )
        self.k_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )

        cache_config = vllm_config.cache_config
        cache_prefix = f"{prefix}." if prefix else ""
        # Plain e4m3 without scales: Q and the compressed K are RMSNormed
        # before quantization, and the logits kernels dot fp8 x fp8 directly.
        self.indexer_kv_dtype = vllm_config.attention_config.resolve_indexer_kv_dtype(
            "bf16"
        )
        if self.indexer_kv_dtype == "fp8":
            # The indexer's Triton kernels use e4m3 (fp8e4nv), which needs SM89+.
            if not current_platform.supports_fp8():
                raise ValueError(
                    "indexer_kv_dtype='fp8' requires SM89+ for the Qwen4Exp QSA "
                    "indexer; use indexer_kv_dtype='bf16' or 'auto'."
                )
            indexer_dtype = torch.float8_e4m3fn
        elif self.indexer_kv_dtype == "bf16":
            indexer_dtype = torch.bfloat16
        else:
            raise NotImplementedError(
                f"indexer_kv_dtype={self.indexer_kv_dtype!r} is not supported "
                "by the Qwen4Exp QSA indexer (only 'bf16' or 'fp8')."
            )
        self.indexer_dtype = indexer_dtype
        self.raw_key_cache = QSARawKeyCache(
            head_size=self.index_head_dim,
            dtype=torch.bfloat16,
            cache_rope_positions=vllm_config.model_config.uses_mrope,
            prefix=f"{cache_prefix}raw_key_cache",
            cache_config=cache_config,
            compress_ratio=self.compress_ratio,
            vllm_config=vllm_config,
        )
        self.compressed_key_cache = QSACompressedKeyCache(
            head_size=self.index_head_dim,
            dtype=indexer_dtype,
            compress_ratio=self.compress_ratio,
            prefix=f"{cache_prefix}compressed_key_cache",
            cache_config=cache_config,
            vllm_config=vllm_config,
        )

        # q38 round 19 tree verify: per verify row, the pooled key of a group the row's
        # node closes along its root path (read by the tree scoring fix-up and by
        # qsa_tree_compact after acceptance) and the row's visible block count.
        # Allocated here when the engine runs a static tree, else on the first tree
        # verify step.
        self.tree_scratch: torch.Tensor | None = None
        self.tree_visible_blocks: torch.Tensor | None = None
        scheduler_config = vllm_config.scheduler_config
        self._max_batched_tokens = int(scheduler_config.max_num_batched_tokens)
        self._max_num_seqs = int(scheduler_config.max_num_seqs)
        tree = active_tree()
        spec_config = vllm_config.speculative_config
        tree_spec = getattr(spec_config, "speculative_token_tree", None)
        if tree is None and tree_spec:
            tree = parse_tree_spec(tree_spec)
        if tree is not None:
            self.prepare_tree(tree)

    def prepare_tree(self, tree, device: torch.device | None = None) -> None:
        """Allocate the tree buffers for ``max_num_seqs`` verify requests of ``tree``
        and its device tables (call outside CUDA-graph capture; the constructor does it
        when the engine's tree is known). A dynamic tree (``DynamicTreeSpec``) sizes the
        buffers for its bound V; its tables are the runner's batch topology.
        """
        if device is None:
            device = torch.empty(0).device
            if device.type != "cuda" and torch.cuda.is_available():
                device = torch.device("cuda", torch.accelerator.current_device_index())
        self._ensure_tree_buffers(self._tree_capacity(tree), device)
        if not is_dynamic_tree(tree):
            qsa_tree_tensors(tree, device)

    def _tree_capacity(self, tree) -> int:
        return min(self._max_batched_tokens, self._max_num_seqs * tree.num_nodes)

    def _ensure_tree_buffers(self, rows: int, device: torch.device) -> None:
        # The scratch must stay the same tensor once a CUDA graph captured it
        # (qsa_tree_compact reads self.tree_scratch), so it is allocated at full
        # capacity and never shrunk.
        if (
            self.tree_scratch is not None
            and self.tree_scratch.shape[0] >= rows
            and self.tree_scratch.device == torch.device(device)
        ):
            return
        self.tree_scratch = torch.empty(
            rows, self.index_head_dim, dtype=self.indexer_dtype, device=device
        )
        self.tree_visible_blocks = torch.zeros(rows, dtype=torch.int32, device=device)

    def _tree_rows(self, tree, compressed_metadata: QSAIndexerMetadata, attn) -> int:
        """Rows handled as tree rows in this batch (its uniform decode rows), after
        checking the tree contract.
        """
        num_decode_tokens = compressed_metadata.num_decode_tokens
        if tree is None or not compressed_metadata.num_actual_tokens:
            return 0
        if not num_decode_tokens:
            raise ValueError(
                "Tree verification requires a leading uniform decode group."
            )
        num_nodes = tree.num_nodes
        if compressed_metadata.decode_query_len != num_nodes or (
            compressed_metadata.num_decodes * num_nodes != num_decode_tokens
        ):
            raise RuntimeError(
                f"QSA tree verify expects {num_nodes} rows per decode request, got "
                f"{compressed_metadata.num_decodes} requests / {num_decode_tokens} rows"
            )
        if attn.index_group is not None or attn.impl.is_nvfp4:
            raise NotImplementedError(
                "Tree verification requires the resident BF16 or FP8 QSA KV cache."
            )
        if not attn.use_fused_qsa_prepare:
            raise NotImplementedError(
                "QSA tree verify is implemented for the fused prepare path only"
            )
        ring_capacity = self.raw_key_cache.kv_cache.shape[1]
        if ring_capacity < self.compress_ratio - 1 + num_nodes:
            raise RuntimeError(
                f"QSA ring capacity {ring_capacity} < R - 1 + V = "
                f"{self.compress_ratio - 1 + num_nodes}: a tree row would overwrite "
                "a committed key of the open group"
            )
        if num_nodes > 64:
            raise NotImplementedError("QSA tree verify supports at most 64 nodes")
        return num_decode_tokens

    @property
    def block_topk(self) -> int:
        """Compressed blocks selected per row (the top-k buffer width)."""
        return self.token_topk // self.compress_ratio

    @property
    def output_width(self) -> int:
        """Expanded token-selection columns per row (used by HiSparse)."""
        return self.token_topk + self.compress_ratio - 1

    def _metadata(
        self,
    ) -> tuple[QSAIndexerMetadata, QSAIndexerMetadata] | None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return None
        raw = cast(QSAIndexerMetadata, metadata[self.raw_key_cache.prefix])
        compressed = cast(
            QSAIndexerMetadata, metadata[self.compressed_key_cache.prefix]
        )
        return raw, compressed

    def forward(
        self,
        projected_qk: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        attn: "Qwen4ExpQSAAttention",
        qkv: torch.Tensor | None = None,
        slot_mapping: torch.Tensor | None = None,
        main_kv_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Update indexer caches and select compressed blocks from pre-projected Q/K.

        Returns the selection `[num_tokens, block_topk]`: each row's top-k
        compressed block IDs (request-relative, valid entries first, -1
        padded). Attention covers those blocks' tokens plus the open group's
        causal tail, which follows from the row's query position.

        With `attn.use_fused_qsa_prepare`, the same launch also writes
        `attn`'s K/V into `main_kv_cache` at `slot_mapping` and prepares
        its Q and gate from `qkv`, returned as the second element (None
        otherwise). `qkv`, `slot_mapping` and `main_kv_cache` are only
        read in that mode.
        """
        metadata = self._metadata()
        if metadata is None:
            # Preserve step-0 indices when later MTP steps reuse the buffer.
            if self.skip_topk and out is not None:
                return out, None
            result = torch.full(
                (projected_qk.shape[0], self.block_topk),
                -1,
                dtype=torch.int32,
                device=projected_qk.device,
            )
            if out is not None:
                out.copy_(result)
                return out, None
            return result, None

        from .ops.qsa import qsa_compress_groups_with_ratio, qsa_store_cache_rows
        from .ops.qsa_indexer import (
            qsa_select_paged_decode,
            qsa_select_paged_prefill,
        )

        raw_metadata, compressed_metadata = metadata
        num_tokens = raw_metadata.num_actual_tokens
        projected_qk = projected_qk[:num_tokens]
        positions = positions[..., :num_tokens]

        # Tree verify (q38 round 19): the leading uniform decode rows are tree nodes;
        # see ops/qsa_tree.py. A static tree (SpecTree) gives one [V] / [V, D + 1] table
        # set; a dynamic tree (DynamicTreeSpec) the verify batch's per-request tables
        # [R, V] / [R, V, D + 1] (batch_topology()), which select the kernels'
        # TREE_DYNAMIC paths.
        tree = verify_tree()
        tree_rows = self._tree_rows(tree, compressed_metadata, attn)
        tree_tensors: dict[str, torch.Tensor] = {}
        tree_kwargs = {}
        if tree_rows:
            if is_dynamic_tree(tree):
                tree_tensors = qsa_tree_topology_tensors(
                    tree, compressed_metadata.num_decodes
                )
            else:
                tree_tensors = qsa_tree_tensors(tree, projected_qk.device)
            self._ensure_tree_buffers(
                max(tree_rows, self._tree_capacity(tree)), projected_qk.device
            )
            tree_kwargs = dict(
                tree_rows=tree_rows,
                tree_num_nodes=tree.num_nodes,
                tree_depth=tree_tensors["depth"],
                tree_ancestor_at_depth=tree_tensors["ancestor_at_depth"],
                tree_visible_out=self.tree_visible_blocks,
                tree_scratch=self.tree_scratch,
            )

        projected_q, raw_keys = projected_qk.split(
            (
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ),
            dim=-1,
        )
        raw_key_state_cache = self.raw_key_cache
        compressed_key_cache = self.compressed_key_cache.kv_cache

        main_outputs: tuple[torch.Tensor, torch.Tensor] | None = None
        if attn.use_fused_qsa_prepare:
            if qkv is None or slot_mapping is None or main_kv_cache is None:
                raise ValueError(
                    "fused QSA prepare requires qkv, slot_mapping and main_kv_cache"
                )
            q = projected_q.new_empty(
                num_tokens,
                self.index_n_heads,
                self.index_head_dim,
                dtype=self.indexer_dtype,
            )
            main_kv_cache = main_kv_cache.transpose(1, 2)
            if attn.kv_cache_dtype in ("fp8", "fp8_e4m3"):
                main_kv_cache = main_kv_cache.view(torch.float8_e4m3fn)
            main_outputs = qsa_prepare(
                projected_q,
                raw_keys,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.q_layernorm.weight,
                self.k_layernorm.weight,
                self.q_layernorm.variance_epsilon,
                q,
                raw_key_state_cache.kv_cache,
                raw_metadata.slot_mapping,
                raw_metadata.block_table,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_key_cache,
                compressed_metadata.slot_mapping,
                compressed_metadata.k_work_metadata,
                compress_ratio=self.compress_ratio,
                mrope_section=getattr(self.rotary_emb, "mrope_section", None),
                rope_pos_offset=(
                    raw_key_state_cache.rope_position_offset
                    if raw_key_state_cache.rope_position_cache is not None
                    else None
                ),
                main_qkv=qkv[:num_tokens],
                main_q_norm_weight=attn.q_norm.weight,
                main_k_norm_weight=attn.k_norm.weight,
                main_eps=attn.q_norm.variance_epsilon,
                main_kv_cache=main_kv_cache,
                main_slot_mapping=slot_mapping[:num_tokens],
                main_k_scale=attn._k_scale_float,
                main_v_scale=attn._v_scale_float,
                main_nvfp4=attn.kv_cache_dtype == "nvfp4",
                **tree_kwargs,
            )
        else:
            # Unfused reference path
            q = projected_q.reshape(-1, self.index_n_heads, self.index_head_dim)
            q = self.q_layernorm(q.reshape(-1, self.index_head_dim)).reshape_as(q)
            q = apply_qsa_rope(self.rotary_emb, positions, q)
            q = q.to(self.indexer_dtype)

            raw_key_cache = raw_key_state_cache.key_cache
            rope_position_cache = raw_key_state_cache.rope_position_cache
            if rope_position_cache is None:
                position_rows = raw_metadata.logical_positions.view(-1, 1, 1).expand(
                    -1, 1, 3
                )
            else:
                position_rows = canonical_qsa_rope_positions(positions).to(
                    device=raw_key_cache.device
                )
            pooled, first_positions = qsa_compress_groups_with_ratio(
                raw_keys.reshape(-1, 1, self.index_head_dim),
                position_rows,
                raw_key_cache,
                raw_metadata.block_table,
                raw_metadata.token_to_req,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_metadata.slot_mapping,
                self.compress_ratio,
                rope_position_cache,
            )
            compressed_keys = self.k_layernorm(
                pooled.reshape(-1, self.index_head_dim)
            ).reshape(-1, 1, self.index_head_dim)
            if getattr(self.rotary_emb, "mrope_section", None):
                first_positions = first_positions.transpose(0, 1)
            else:
                first_positions = first_positions[:, 0]
            compressed_keys = apply_qsa_rope(
                self.rotary_emb,
                first_positions,
                compressed_keys,
            )
            qsa_store_cache_rows(
                compressed_key_cache,
                compressed_metadata.slot_mapping,
                compressed_keys,
            )
            qsa_store_cache_rows(
                raw_key_cache,
                raw_metadata.slot_mapping,
                raw_keys,
            )
            if rope_position_cache is not None:
                qsa_store_cache_rows(
                    rope_position_cache,
                    raw_metadata.slot_mapping,
                    position_rows,
                )

        if self.skip_topk:
            if out is None:
                raise RuntimeError("QSA top-k reuse requires an output buffer")
            return out, main_outputs

        if out is None:
            out = torch.empty(
                num_tokens, self.block_topk, dtype=torch.int32, device=q.device
            )
        elif out.shape != (num_tokens, self.block_topk):
            raise ValueError("QSA selection output has an invalid shape")

        num_decode_tokens = compressed_metadata.num_decode_tokens
        decode_query_len = compressed_metadata.decode_query_len
        visible_blocks = compressed_metadata.visible_blocks[:num_tokens]
        block_indices = out
        # Decode requests occupy the leading rows and share one query length.
        if num_decode_tokens:
            num_decodes = compressed_metadata.num_decodes
            if num_decodes * decode_query_len != num_decode_tokens:
                raise ValueError("QSA decode rows must form a uniform request batch")
            decode_slice = slice(0, num_decode_tokens)
            if tree_rows:
                from .ops.qsa_tree import qsa_tree_select_paged_decode

                qsa_tree_select_paged_decode(
                    q[decode_slice],
                    compressed_key_cache,
                    compressed_metadata.block_table[:num_decodes],
                    self.tree_visible_blocks[:tree_rows],
                    compressed_metadata.logical_positions,
                    self.tree_scratch,
                    tree_tensors["depth"],
                    tree_tensors.get("ancestor_mask"),
                    self.token_topk,
                    self.compress_ratio,
                    tree.num_nodes,
                    block_indices[decode_slice],
                    topk_backend=self.topk_backend,
                    fix_up=not tree.is_chain,
                    tree_ancestor_at_depth=(
                        tree_tensors["ancestor_at_depth"]
                        if is_dynamic_tree(tree)
                        else None
                    ),
                )
            else:
                qsa_select_paged_decode(
                    q[decode_slice],
                    compressed_key_cache,
                    compressed_metadata.block_table[:num_decodes],
                    visible_blocks[decode_slice],
                    self.token_topk,
                    self.compress_ratio,
                    decode_query_len,
                    block_indices[decode_slice],
                    self.topk_backend,
                )

        # Prefill requests follow the leading decode rows in the reordered batch.
        if num_decode_tokens < num_tokens:
            num_decodes = compressed_metadata.num_decodes
            prefill_slice = slice(num_decode_tokens, num_tokens)
            qsa_select_paged_prefill(
                q[prefill_slice],
                compressed_key_cache,
                compressed_metadata.block_table[num_decodes:],
                compressed_metadata.query_start_loc[num_decodes:],
                visible_blocks[prefill_slice],
                self.token_topk,
                self.compress_ratio,
                compressed_metadata.max_query_len,
                block_indices[prefill_slice],
                compressed_metadata.max_seq_len,
                self.topk_backend,
            )
        return out, main_outputs


__all__ = ["QSAIndexer", "apply_qsa_rope"]
