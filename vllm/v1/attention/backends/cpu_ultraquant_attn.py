# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UltraQuant 4-bit KV-cache attention on CPU, in the slot layout of
`v1/attention/ops/ultraquant/format.py`, byte-identical to the GPU backend's."""

from dataclasses import dataclass, field, fields, replace
from typing import ClassVar, NamedTuple

import torch

from vllm import _cpu_ops as ops
from vllm import envs
from vllm.config.cache import CacheDType
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import (
    AttentionLayer,
    AttentionType,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.cpu_attn import (
    CPUAttentionBackend,
    CPUAttentionBackendImpl,
    CPUAttentionMetadata,
    CPUAttentionMetadataBuilder,
)
from vllm.v1.attention.ops.ultraquant.format import DEFAULT_CONSTANT_C, slot_size
from vllm.v1.attention.ops.ultraquant.reference import hadamard_matrix
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout

# Reading the cache in place re-reads it per query row, so on Turin it beats a
# prefix dequant only while the chunk is under an eighth of the context.
_CONTINUATION_DECODE_RATIO = 8


class _PrefillPlan(NamedTuple):
    """The prefill group's staging layout; layer-independent, so built once a step."""

    lens: torch.Tensor
    qsl: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    num_blocks: int
    scheduler_metadata: torch.Tensor | None = None


def _prefill_layout(lens: list[int], block_size: int) -> _PrefillPlan:
    """Pack `lens` consecutive prompts into the staging page, one after another."""
    lens_t = torch.tensor(lens, dtype=torch.int32)
    blocks = (lens_t + block_size - 1) // block_size
    start_blk = torch.zeros_like(blocks)
    torch.cumsum(blocks[:-1], 0, out=start_blk[1:])
    block_table = start_blk[:, None] + torch.arange(
        int(blocks.max()), dtype=blocks.dtype
    )

    qsl = torch.zeros(len(lens) + 1, dtype=torch.int32)
    torch.cumsum(lens_t, 0, out=qsl[1:])
    offs = torch.arange(int(qsl[-1]), dtype=torch.int64) - qsl[:-1].to(
        torch.int64
    ).repeat_interleave(lens_t)
    slot_mapping = (start_blk.to(torch.int64) * block_size).repeat_interleave(
        lens_t
    ) + offs
    return _PrefillPlan(
        lens=lens_t,
        qsl=qsl,
        block_table=block_table,
        slot_mapping=slot_mapping,
        num_blocks=int(blocks.sum()),
    )


class CPUUltraQuantAttentionBackend(CPUAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["ultraquant_4bit"]
    # The staging page is bf16, so the parent's fp16 and fp32 cannot be served.
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]

    @staticmethod
    def get_name() -> str:
        return "CPU_ULTRAQUANT"

    @classmethod
    def supports_non_causal(cls) -> bool:
        # Every route is causal; the parent's True would answer a
        # bidirectional request causally without an error.
        return False

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """UltraQuant packs K and V into one 4-bit slot per head."""
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_ultraquant:
            return spec
        return replace(spec, state_content_bytes=slot_size(spec.head_size))

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # Head-major, as the kernels index it, and shared with the boundary
        # layers kept at the native dtype.
        return (KVCacheLayout.LBHNC,)

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # Powers of two for the Hadamard, in whole groups of 32.
        return [32, 64, 128, 256]

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "ultraquant_4bit"

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return False

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @staticmethod
    def get_impl_cls() -> type["CPUUltraQuantAttentionImpl"]:
        return CPUUltraQuantAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["CPUUltraQuantAttentionMetadataBuilder"]:
        return CPUUltraQuantAttentionMetadataBuilder


@dataclass
class CPUUltraQuantAttentionMetadata(CPUAttentionMetadata):
    """CPU attention metadata plus each row's route, resolved once a step
    rather than once per layer."""

    # Row indices by route, left empty on a pure-decode step.
    prefill_rows: list[int] = field(default_factory=list)
    cont_decode_rows: list[int] = field(default_factory=list)
    cont_dequant_rows: list[int] = field(default_factory=list)
    decode_rows: list[int] = field(default_factory=list)
    query_start_loc_list: list[int] = field(default_factory=list)
    seq_lens_list: list[int] = field(default_factory=list)
    # Shared by every layer in the group: CPU layers run one at a time, and
    # each stages what it reads before reading it.
    scratch: torch.Tensor | None = None
    # None when the prefill rows are not one contiguous token range.
    prefill_plan: _PrefillPlan | None = None


class CPUUltraQuantAttentionMetadataBuilder(CPUAttentionMetadataBuilder):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._scratch: torch.Tensor | None = None
        # Chunked prefill bounds what stages, so size the page once; without it
        # the bound is max_model_len, better grown into than reserved.
        sched = self.vllm_config.scheduler_config
        if sched.enable_chunked_prefill:
            tokens = min(
                _CONTINUATION_DECODE_RATIO * sched.max_num_batched_tokens,
                self.vllm_config.model_config.max_model_len,
            )
            self._scratch = self._alloc(cdiv(tokens, self.block_size))

    def _alloc(self, blocks: int) -> torch.Tensor:
        # Zeroed: the kernel reads a last block past its end and masks only the
        # scores, so an uninitialized NaN would survive.
        return torch.zeros(
            (blocks, self.num_kv_heads, self.block_size, 2 * self.head_dim),
            dtype=torch.bfloat16,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> CPUUltraQuantAttentionMetadata:
        md = super().build(common_prefix_len, common_attn_metadata, fast_build)
        base = {f.name: getattr(md, f.name) for f in fields(CPUAttentionMetadata)}
        if md.max_query_len == 1:
            return CPUUltraQuantAttentionMetadata(**base)

        qsl = md.query_start_loc.tolist()
        seq_lens = md.seq_lens.tolist()
        prefill_rows: list[int] = []
        cont_decode_rows: list[int] = []
        cont_dequant_rows: list[int] = []
        decode_rows: list[int] = []
        for req, ctx in enumerate(seq_lens):
            start, end = qsl[req], qsl[req + 1]
            if start >= md.num_actual_tokens:
                break
            q_len = end - start
            if q_len == ctx:
                prefill_rows.append(req)
            elif q_len == 1:
                decode_rows.append(req)
            elif q_len * _CONTINUATION_DECODE_RATIO <= ctx:
                cont_decode_rows.append(req)
            else:
                cont_dequant_rows.append(req)

        return CPUUltraQuantAttentionMetadata(
            **base,
            prefill_rows=prefill_rows,
            cont_decode_rows=cont_decode_rows,
            cont_dequant_rows=cont_dequant_rows,
            decode_rows=decode_rows,
            query_start_loc_list=qsl,
            seq_lens_list=seq_lens,
            scratch=self._staging_page(prefill_rows, cont_dequant_rows, qsl, seq_lens),
            prefill_plan=self._prefill_plan(prefill_rows, qsl),
        )

    def _prefill_plan(
        self, prefill_rows: list[int], qsl: list[int]
    ) -> _PrefillPlan | None:
        """The staging layout and scheduler metadata for a contiguous group."""
        if not prefill_rows:
            return None
        lens = [qsl[r + 1] - qsl[r] for r in prefill_rows]
        lo, hi = qsl[prefill_rows[0]], qsl[prefill_rows[-1] + 1]
        if hi - lo != sum(lens):
            return None
        plan = _prefill_layout(lens, self.block_size)
        # Declared as the config's dtype union, resolved long before a builder.
        dtype = self.dtype
        assert isinstance(dtype, torch.dtype)
        # Same ISA and dtype for every layer in the group, so one call a step.
        return plan._replace(
            scheduler_metadata=ops.cpu_attn_get_scheduler_metadata(
                num_reqs=plan.lens.numel(),
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                seq_lens=plan.lens,
                dtype=dtype,
                query_start_loc=plan.qsl,
                causal=True,
                sliding_window_size=self.window_size,
                isa=self.isa,
                enable_kv_split=envs.VLLM_CPU_ATTN_SPLIT_KV,
            )
        )

    def _staging_page(
        self,
        prefill_rows: list[int],
        cont_dequant_rows: list[int],
        qsl: list[int],
        seq_lens: list[int],
    ) -> torch.Tensor | None:
        """One bf16 paged buffer for the group's staged K/V."""
        bs = self.block_size
        blocks = max(
            sum((qsl[r + 1] - qsl[r] + bs - 1) // bs for r in prefill_rows),
            max(((seq_lens[r] + bs - 1) // bs for r in cont_dequant_rows), default=0),
        )
        if not blocks:
            return None
        buf = self._scratch
        if buf is None or buf.size(0) < blocks:
            buf = self._alloc(blocks)
            self._scratch = buf
        return buf[:blocks]


class CPUUltraQuantAttentionImpl(CPUAttentionBackendImpl):
    """FP4 E2M1 codes with UE8M0 group-of-32 scales and Hadamard-rotated K."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # _attend applies both and the decode kernel neither, so a prompt
        # would be scored differently from its own continuation.
        if self.alibi_slopes is not None:
            raise NotImplementedError("CPU_ULTRAQUANT does not support ALiBi.")
        if self.logits_soft_cap:
            raise NotImplementedError(
                "CPU_ULTRAQUANT does not support logits soft-capping."
            )
        cpu = torch.device("cpu")
        self.rotation = hadamard_matrix(self.head_size, cpu, torch.float32)

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        ops.ultraquant_store(
            key, value, kv_cache, slot_mapping, self.rotation, DEFAULT_CONSTANT_C
        )

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: CPUAttentionMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for "
                "CPUUltraQuantAttentionImpl"
            )
        if attn_metadata is None:
            return output
        assert isinstance(attn_metadata, CPUUltraQuantAttentionMetadata)

        num_tokens = attn_metadata.num_actual_tokens
        if attn_metadata.max_query_len == 1:
            # One row per request, so the metadata lines up with the kernel.
            self._decode(
                query[:num_tokens],
                kv_cache,
                attn_metadata.block_table[:num_tokens],
                attn_metadata.seq_lens[:num_tokens],
                output[:num_tokens],
            )
            return output

        qsl = attn_metadata.query_start_loc_list
        ctx_lens = attn_metadata.seq_lens_list
        prefill_rows = attn_metadata.prefill_rows
        cont_dequant_rows = attn_metadata.cont_dequant_rows
        decode_rows = attn_metadata.decode_rows
        if prefill_rows or cont_dequant_rows:
            scratch = attn_metadata.scratch
            assert scratch is not None

            if prefill_rows:
                plan = attn_metadata.prefill_plan
                if plan is not None:
                    lo, hi = qsl[prefill_rows[0]], qsl[prefill_rows[-1] + 1]
                    self._prefill(
                        layer,
                        query[lo:hi],
                        key[lo:hi],
                        value[lo:hi],
                        output[lo:hi],
                        plan,
                        scratch,
                    )
                else:
                    # The page is addressed by a dense token range.
                    for r in prefill_rows:
                        s, e = qsl[r], qsl[r + 1]
                        self._prefill(
                            layer,
                            query[s:e],
                            key[s:e],
                            value[s:e],
                            output[s:e],
                            _prefill_layout([e - s], scratch.size(2)),
                            scratch,
                        )

            for r in cont_dequant_rows:
                s, e = qsl[r], qsl[r + 1]
                self._continuation(
                    layer,
                    query[s:e],
                    key[s:e],
                    value[s:e],
                    output[s:e],
                    kv_cache,
                    attn_metadata.block_table[r],
                    ctx_lens[r],
                    scratch,
                )

        # The store ran first, so a short chunk is its own rows of a decode batch.
        for r in attn_metadata.cont_decode_rows:
            s, e = qsl[r], qsl[r + 1]
            self._decode(
                query[s:e],
                kv_cache,
                attn_metadata.block_table[r].expand(e - s, -1),
                torch.arange(
                    ctx_lens[r] - (e - s) + 1, ctx_lens[r] + 1, dtype=torch.int32
                ),
                output[s:e],
            )

        if decode_rows:
            idx = torch.tensor(decode_rows, dtype=torch.int64)
            tok = torch.tensor([qsl[r] for r in decode_rows], dtype=torch.int64)
            out = torch.empty(
                (len(decode_rows), self.num_heads, self.head_size),
                dtype=output.dtype,
            )
            self._decode(
                query.index_select(0, tok),
                kv_cache,
                attn_metadata.block_table.index_select(0, idx),
                attn_metadata.seq_lens.index_select(0, idx),
                out,
            )
            output.index_copy_(0, tok, out)
        return output

    @staticmethod
    def _split_scratch(scratch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Carve the scratch page into the two caches the CPU kernel wants."""
        nb, hk, bs, _ = scratch.size()
        kc, vc = scratch.view(nb, hk, bs * 2, -1).chunk(2, dim=2)
        return kc, vc

    def _rotation_like(self, t: torch.Tensor) -> torch.Tensor:
        """The store's rotation in `t`'s dtype; hadamard_matrix caches these."""
        return hadamard_matrix(self.head_size, t.device, t.dtype)

    def _prefill(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        plan: _PrefillPlan,
        scratch: torch.Tensor,
    ) -> None:
        """Attend prompts with no prior context over their unquantized K/V,
        staged so vLLM's CPU attention kernel runs instead of per-request SDPA."""
        kc, vc = self._split_scratch(scratch[: plan.num_blocks])
        ops.cpu_attn_reshape_and_cache(key, value, kc, vc, plan.slot_mapping, layer.isa)  # type: ignore
        self._attend(
            layer,
            query,
            kc,
            vc,
            output,
            plan.qsl,
            plan.lens,
            plan.block_table,
            plan.scheduler_metadata,
        )

    def _attend(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        kc: torch.Tensor,
        vc: torch.Tensor,
        output: torch.Tensor,
        qsl: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        scheduler_metadata: torch.Tensor | None = None,
    ) -> None:
        if scheduler_metadata is None:
            scheduler_metadata = ops.cpu_attn_get_scheduler_metadata(
                num_reqs=seq_lens.numel(),
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_size,
                seq_lens=seq_lens,
                dtype=query.dtype,
                query_start_loc=qsl,
                causal=True,
                sliding_window_size=self.sliding_window,
                isa=layer.isa,  # type: ignore
                enable_kv_split=envs.VLLM_CPU_ATTN_SPLIT_KV,
            )
        ops.cpu_attention_with_kv_cache(
            query=query,
            key_cache=kc,
            value_cache=vc,
            output=output,
            query_start_loc=qsl,
            seq_lens=seq_lens,
            scale=self.scale,
            causal=True,
            alibi_slopes=None,  # rejected in __init__, so never set here
            sliding_window=self.sliding_window,
            block_table=block_table,
            softcap=self.logits_soft_cap,
            scheduler_metadata=scheduler_metadata,
            s_aux=self.sinks,
            dynamic_causal=None,
        )

    def _continuation(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        ctx_len: int,
        scratch: torch.Tensor,
    ) -> None:
        """Attend a long chunk against its dequantized prefix."""
        q_len = query.size(0)
        # Rotating Q and the chunk's K is cheaper than un-rotating the prefix,
        # and the Hadamard is orthonormal, so the scores are unchanged.
        block_size = kv_cache.size(2)
        prefix_len = ctx_len - q_len
        pre_blocks = (prefix_len + block_size - 1) // block_size
        k_pre, v_pre = ops.ultraquant_dequant(
            kv_cache, block_table[:pre_blocks], prefix_len, self.head_size
        )

        scratch = scratch[: (ctx_len + block_size - 1) // block_size]
        kc, vc = self._split_scratch(scratch)
        for k, v, lo, hi in (
            (k_pre.to(key.dtype), v_pre.to(value.dtype), 0, prefix_len),
            (key @ self._rotation_like(key), value, prefix_len, ctx_len),
        ):
            ops.cpu_attn_reshape_and_cache(
                k,
                v,
                kc,
                vc,
                torch.arange(lo, hi, dtype=torch.int64),
                layer.isa,  # type: ignore
            )
        self._attend(
            layer,
            query @ self._rotation_like(query),
            kc,
            vc,
            output,
            torch.tensor([0, q_len], dtype=torch.int32),
            torch.tensor([ctx_len], dtype=torch.int32),
            torch.arange(scratch.size(0), dtype=torch.int32)[None, :],
        )

    def _decode(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        ops.ultraquant_decode_attention(
            query,
            kv_cache,
            block_table,
            seq_lens,
            output,
            self.scale,
            self.sinks,
            envs.VLLM_CPU_ATTN_SPLIT_KV,
        )
