# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UltraQuant 4-bit KV-cache attention on CPU.

The slot layout is the one in `v1/attention/ops/ultraquant/format.py`, so a
cache written here is byte-identical to the GPU backend's. Only the seams
differ: the store and decode kernels are the AVX-512 ops in
`csrc/cpu/ultraquant.cpp`, a first prefill chunk attends the unquantized
K/V it was handed, and a continuation chunk stages the dequantized prefix
into a bf16 page so vLLM's own CPU attention kernel can run over it.
"""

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
from vllm.v1.attention.ops.ultraquant.format import (
    DEFAULT_CONSTANT_C,
    GROUP_SIZE,
    slot_size,
)
from vllm.v1.attention.ops.ultraquant.reference import (
    UltraQuantEncoded,
    hadamard_matrix,
    ultraquant_dequant,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout

# Reading the 4-bit cache in place re-reads it once per query row, so it beats
# dequantizing the prefix into a bf16 page only while the chunk is a small
# fraction of the context. An eighth is where the two cross on Turin, which is
# why this is a ratio and not the flat token count the GPU backend uses.
_CONTINUATION_DECODE_RATIO = 8


class _PrefillPlan(NamedTuple):
    """How the prefill group is laid out in the staging page.

    None of it depends on the layer, so the builder computes it once per step
    rather than letting all 32 layers rebuild the same tensors.
    """

    lens: torch.Tensor
    qsl: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    num_blocks: int
    # Filled only for the contiguous group the builder plans; a scattered group
    # is staged a request at a time, so each row's is built where it is used.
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
    """CPU backend for the `ultraquant_4bit` KV-cache dtype."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["ultraquant_4bit"]
    # The decode kernel takes a bf16 query and the staging page is bf16, so the
    # fp16 and fp32 the parent allows cannot be served; the GPU backend narrows
    # this the same way.
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]

    @staticmethod
    def get_name() -> str:
        return "CPU_ULTRAQUANT"

    @classmethod
    def supports_non_causal(cls) -> bool:
        # Every route here attends causally, so inheriting the parent's True
        # would take a bidirectional request and quietly answer a causal one.
        return False

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """UltraQuant packs K and V into one 4-bit slot per head."""
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_ultraquant:
            return spec
        return replace(spec, state_content_bytes=slot_size(spec.head_size))

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # Head-major block interiors, as the kernels index them, and as
        # CPU_ATTN wants: the boundary layers it keeps at the native dtype
        # share one cache layout with the quantized ones.
        return (KVCacheLayout.LBHNC,)

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # Powers of two for the Hadamard rotation, and a multiple of the
        # group size of 32 so a head is a whole number of scale groups.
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
    """CPU attention's metadata, plus the batch split and the staging page.

    Which of the impl's three routes a request takes follows from the batch
    alone, so it is resolved once here instead of once per layer.
    """

    # Row indices into the batch, by route. Empty on a pure-decode step, which
    # the impl recognizes from max_query_len and serves without them.
    prefill_rows: list[int] = field(default_factory=list)
    cont_rows: list[int] = field(default_factory=list)
    decode_rows: list[int] = field(default_factory=list)
    # The two metadata tensors the impl indexes by row, as host lists.
    query_start_loc_list: list[int] = field(default_factory=list)
    seq_lens_list: list[int] = field(default_factory=list)
    # Staged K/V for the prefill and continuation routes; None when neither
    # runs. Shared by every layer in the group, which is safe because CPU
    # layers run one at a time and each stages what it reads before reading it.
    scratch: torch.Tensor | None = None
    # None when the prefill group is not one contiguous token range, which the
    # impl then stages a request at a time.
    prefill_plan: _PrefillPlan | None = None


class CPUUltraQuantAttentionMetadataBuilder(CPUAttentionMetadataBuilder):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._scratch: torch.Tensor | None = None
        # Chunked prefill bounds both staging routes -- a chunk stages at most
        # max_num_batched_tokens, and the dequant route is taken only when
        # ctx < RATIO * q_len -- so the page can be sized once here. Without
        # it the bound is max_model_len, which is worth growing into on demand
        # rather than reserving up front.
        sched = self.vllm_config.scheduler_config
        if sched.enable_chunked_prefill:
            tokens = min(
                _CONTINUATION_DECODE_RATIO * sched.max_num_batched_tokens,
                self.vllm_config.model_config.max_model_len,
            )
            self._scratch = self._alloc(cdiv(tokens, self.block_size))

    def _alloc(self, blocks: int) -> torch.Tensor:
        """Zero-filled: the kernel reads the unwritten tail of a prompt's last
        block and masks it only in the scores, so a stale finite value there is
        harmless but an uninitialized NaN reaches the output.
        """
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
        cont_rows: list[int] = []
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
            else:
                cont_rows.append(req)

        return CPUUltraQuantAttentionMetadata(
            **base,
            prefill_rows=prefill_rows,
            cont_rows=cont_rows,
            decode_rows=decode_rows,
            query_start_loc_list=qsl,
            seq_lens_list=seq_lens,
            scratch=self._staging_page(prefill_rows, cont_rows, qsl, seq_lens),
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
        # Declared as the config's dtype union, but resolved to a torch dtype
        # long before a builder exists.
        dtype = self.dtype
        assert isinstance(dtype, torch.dtype)
        # The kernel reads the same ISA and dtype for every layer in the group
        # -- the builder hands each layer its own `isa` -- so this is one call
        # per step rather than one per layer.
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
        cont_rows: list[int],
        qsl: list[int],
        seq_lens: list[int],
    ) -> torch.Tensor | None:
        """One bf16 paged buffer for the group's staged K/V, preallocated under
        chunked prefill and otherwise grown as needed.
        """
        bs = self.block_size
        # A scattered prefill group is staged a request at a time, so the
        # contiguous case bounds both; a continuation stages its whole context,
        # but only on the dequant route -- the in-place one reads the 4-bit
        # cache, and sizing for it would grow the page toward max_model_len.
        staged_ctx = (
            seq_lens[r]
            for r in cont_rows
            if (qsl[r + 1] - qsl[r]) * _CONTINUATION_DECODE_RATIO > seq_lens[r]
        )
        blocks = max(
            sum((qsl[r + 1] - qsl[r] + bs - 1) // bs for r in prefill_rows),
            max(((ctx + bs - 1) // bs for ctx in staged_ctx), default=0),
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
        # The decode kernel applies neither, so accepting them would bias a
        # prompt against its own continuation: _attend honours both on the
        # prefill and dequant routes while decode silently drops them.
        if self.alibi_slopes is not None:
            raise NotImplementedError("CPU_ULTRAQUANT does not support ALiBi.")
        if self.logits_soft_cap:
            raise NotImplementedError(
                "CPU_ULTRAQUANT does not support logits soft-capping."
            )
        cpu = torch.device("cpu")
        self.rotation = hadamard_matrix(self.head_size, cpu, torch.float32)
        # The decode query wants the transpose, but the Sylvester Hadamard is
        # symmetric and hadamard_matrix caches per dtype, so this is both the
        # transpose and the same matrix the store's bf16 path rotates K with.
        self.rotation_t = hadamard_matrix(self.head_size, cpu, torch.bfloat16)
        # Every FP8 E4M3 bit pattern as bf16. Torch's own fp8->bf16 conversion
        # is scalar and costs more than the rotation it follows; a 256-entry
        # gather gives the identical bytes.
        self.fp8_widen = (
            torch.arange(256, dtype=torch.uint8)
            .view(torch.float8_e4m3fn)
            .to(torch.bfloat16)
        )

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
            # Pure-decode batch: every row is its own request, so the metadata
            # tensors already line up with the kernel's arguments.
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
        cont_rows = attn_metadata.cont_rows
        decode_rows = attn_metadata.decode_rows
        # Both staging routes share the one page the builder sized for them.
        # It is None when nothing in the batch stages, which is every
        # continuation row taking the in-place route and no prefill row.
        if prefill_rows or cont_rows:
            scratch = attn_metadata.scratch

            if prefill_rows:
                assert scratch is not None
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
                    # The scratch page is addressed by a dense token range, so
                    # a scattered group has to go one request at a time.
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

            for r in cont_rows:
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

        if decode_rows:
            idx = torch.tensor(decode_rows, dtype=torch.int64)
            tok = torch.tensor([qsl[r] for r in decode_rows], dtype=torch.int64)
            out = torch.empty(
                (len(decode_rows), self.num_heads, self.head_size),
                dtype=torch.float32,
            )
            self._decode(
                query.index_select(0, tok),
                kv_cache,
                attn_metadata.block_table.index_select(0, idx),
                attn_metadata.seq_lens.index_select(0, idx),
                out,
            )
            output.index_copy_(0, tok, out.to(output.dtype))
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
        """Attend the unquantized K/V of prompts that have no prior context.

        The UltraQuant cache holds nothing these requests can read yet, so the
        raw tensors are the exact inputs. Staging them into a bf16 scratch page
        buys vLLM's own CPU attention kernel, which beats per-request SDPA.
        """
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

    def _dequant_prefix(
        self, kv_cache: torch.Tensor, block_ids: torch.Tensor, prefix_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One request's cached K/V as bf16; K stays in the rotated basis."""
        d = self.head_size
        g = d // GROUP_SIZE
        slots = (
            kv_cache.index_select(0, block_ids)
            .permute(0, 2, 1, 3)
            .reshape(-1, self.num_kv_heads, kv_cache.size(3))[:prefix_len]
        )
        k = ultraquant_dequant(
            UltraQuantEncoded(slots[..., : d // 2], slots[..., d // 2 : d // 2 + g]), d
        )
        v = ultraquant_dequant(
            UltraQuantEncoded(slots[..., d // 2 + g : d + g], slots[..., d + g :]), d
        )
        return k.to(torch.bfloat16), v.to(torch.bfloat16)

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
        scratch: torch.Tensor | None,
    ) -> None:
        """Attend a chunk whose prefix is already in the 4-bit cache.

        The store ran before this call, so a short chunk is just its own rows
        of a decode batch, reading the cache in place; only a long one earns
        back the cost of dequantizing the prefix into a bf16 page.
        """
        q_len = query.size(0)
        if q_len * _CONTINUATION_DECODE_RATIO <= ctx_len:
            self._decode(
                query,
                kv_cache,
                block_table.expand(q_len, -1),
                torch.arange(ctx_len - q_len + 1, ctx_len + 1, dtype=torch.int32),
                output,
            )
            return
        assert scratch is not None

        # Rotating the query and this chunk's K costs less than un-rotating the
        # cached prefix and leaves the scores unchanged, the Hadamard being
        # orthonormal.
        block_size = kv_cache.size(2)
        prefix_len = ctx_len - q_len
        pre_blocks = (prefix_len + block_size - 1) // block_size
        k_pre, v_pre = self._dequant_prefix(
            kv_cache, block_table[:pre_blocks].to(torch.int64), prefix_len
        )

        rot = self._rotation_like(key)
        k_all = torch.cat([k_pre.to(key.dtype), key @ rot])
        v_all = torch.cat([v_pre.to(value.dtype), value])

        scratch = scratch[: (ctx_len + block_size - 1) // block_size]
        kc, vc = self._split_scratch(scratch)
        ops.cpu_attn_reshape_and_cache(
            k_all,
            v_all,
            kc,
            vc,
            torch.arange(ctx_len, dtype=torch.int64),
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
        # The format feeds Q through the rotation and FP8 E4M3 before the dot,
        # so the kernel sees exactly what the reference decoder does. Three
        # bf16 ops rather than four fp32 ones: the kernel dots in bf16 anyway,
        # and FP8 E4M3 keeps only 3 mantissa bits regardless.
        q = (query @ self.rotation_t).to(torch.float8_e4m3fn)
        q = self.fp8_widen[q.view(torch.uint8).int()]

        out = torch.empty(q.shape, dtype=torch.float32)
        ops.ultraquant_decode_attention(
            q, kv_cache, block_table, seq_lens, out, self.scale, self.sinks
        )
        output.copy_(out)
