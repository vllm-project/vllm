# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The attention half of a GLM-5.4 slot as one launch on gfx950.

A launch reads the settled residual stream and returns this rank's unreduced
`o_proj` output, as `self_attn(input_layernorm(stream))` does: input norm, MLA
projections, cache writes, index scoring and top-k (`index` slots) and sparse MLA.
A `dual` launch serves a later loop cycle's slot, which attends to two KV banks in one
softmax: the top-k of its first-cycle source slot in that slot's cache, and its own
sliding window. Without it (`DecodeConfig.dual`) those slots keep vLLM's attention and
read the top-k that the index launches publish.

The weights, scratch and top-k buffers are built after weight loading, before vLLM
profiles memory. The kernels are built on the first step with bound caches (`bind`),
because the cache's block stride is a build parameter. No launch waits on another
rank."""

from __future__ import annotations

import inspect
import os
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import accumulate, combinations_with_replacement
from typing import Any, NamedTuple

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.aiter import row_major_weight

from .memory import UncachedBuffer
from .spec import DecodeConfig
from .tp import tp_barrier, tp_rank_size, tp_reports

logger = init_logger(__name__)

HIDDEN, Q_LORA, KV_LORA, ROPE, NOPE, V_DIM = 6144, 2048, 512, 64, 192, 256
HEADS, INDEX_HEADS, INDEX_DIM, TOPK = 64, 32, 128, 2048
KV_ROW, PAGE = KV_LORA + ROPE, 64
INDEX_MAX_SEQ = 1 << 20
# A wait inside a launch that passes this stops the launch, and with it the worker.
DEADLINE_S = 10.0
EPOCH_WORDS = 16

SHARED, INDEX, DUAL = "shared", "index", "dual"
# Keys of a later cycle's own bank: a row's newest positions, itself included.
WINDOW = 128


def kind_of(attn: Any) -> str:
    if getattr(attn, "loop_source_layer_name", None) is not None:
        return DUAL
    return INDEX if attn.indexer is not None and not attn.skip_topk else SHARED


def model_refusals(slots: dict[int, Any], tp_size: int) -> list[str]:
    """What the kernels build in and this checkpoint or deployment does not have."""
    from vllm.platforms.rocm import on_gfx950

    reasons = [] if on_gfx950() else ["requires gfx950"]
    for slot, layer in slots.items():
        attn = layer.self_attn
        want = {
            "num_local_heads": HEADS // tp_size,
            "q_lora_rank": Q_LORA,
            "kv_lora_rank": KV_LORA,
            "qk_nope_head_dim": NOPE,
            "qk_rope_head_dim": ROPE,
            "v_head_dim": V_DIM,
            "_k_scale_float": 1.0,
            "_index_rope_interleave": True,
        }
        got = {name: getattr(attn, name, None) for name in want}
        eps = {
            float(norm.variance_epsilon)
            for norm in (
                layer.input_layernorm,
                attn.q_a_layernorm,
                attn.kv_a_layernorm,
            )
        }
        if attn.kv_cache_dtype not in ("fp8", "fp8_e4m3"):
            reasons.append(f"slot {slot}: requires an fp8 KV cache")
        if got != want:
            wrong = {k: v for k, v in got.items() if v != want[k]}
            reasons.append(f"slot {slot}: {wrong}")
        if eps != {1e-5}:
            reasons.append(f"slot {slot}: RMSNorm eps {sorted(eps)}")
        if kind_of(attn) == INDEX:
            ix = attn.indexer
            shape = (ix.n_head, ix.head_dim, ix.topk_tokens, float(ix.k_norm.eps))
            if shape != (INDEX_HEADS, INDEX_DIM, TOPK, 1e-6):
                reasons.append(f"slot {slot}: indexer {shape}")
            if ix.max_model_len > INDEX_MAX_SEQ:
                reasons.append(f"slot {slot}: max_model_len {ix.max_model_len}")
        if kind_of(attn) == DUAL:
            reasons += _source_refusals(slot, layer, slots)
        if len(reasons) > 4:
            break
    return reasons


def source_slot(attn: Any, slots: dict[int, Any]) -> int | None:
    """The first-cycle slot whose weights, top-k and cache a later cycle reads."""
    for slot, layer in slots.items():
        if layer.self_attn.layer_name == attn.loop_source_layer_name:
            return slot
    return None


def _source_refusals(slot: int, layer: Any, slots: dict[int, Any]) -> list[str]:
    attn = layer.self_attn
    source = source_slot(attn, slots)
    if source is None or source >= slot or kind_of(slots[source].self_attn) == DUAL:
        return [f"slot {slot}: no earlier source slot {attn.loop_source_layer_name}"]
    of = slots[source]
    # The launch reads the source's weights, so they must be this slot's as well.
    own = [
        name
        for name in (
            "fused_qkv_a_proj",
            "q_a_layernorm",
            "q_b_proj",
            "kv_a_layernorm",
            "kv_b_proj",
            "o_proj",
            "topk_indices_buffer",
        )
        if getattr(attn, name) is not getattr(of.self_attn, name)
    ]
    if layer.input_layernorm is not of.input_layernorm:
        own.append("input_layernorm")
    reasons = [f"slot {slot}: its own {own}"] if own else []
    if attn.loop_window_offsets.tolist() != list(range(0, -WINDOW, -1)):
        shape = tuple(attn.loop_window_offsets.shape)
        reasons.append(f"slot {slot}: window offsets {shape}, expected 0 to -127")
    return reasons


class MX(NamedTuple):
    """MXFP8 [N, K]: e4m3 values and row-major [N, K / 32] E8M0 scales."""

    w: torch.Tensor
    s: torch.Tensor


def _scale(layer: Any, n: int, k: int) -> torch.Tensor:
    s = getattr(layer, "weight_scale", None)
    if s is None:
        s = layer.weight_scale_inv
    s = s.data
    if s.element_size() != 1 or s.shape != (n, k // 32):
        raise ValueError(f"E8M0 scales {tuple(s.shape)} {s.dtype} for {(n, k)}")
    return s.contiguous().view(torch.uint8)


def mx_weight(layer: Any, n: int, k: int) -> MX:
    w = row_major_weight(layer)
    if w.element_size() != 1 or w.shape != (n, k):
        raise ValueError(f"MXFP8 weight {tuple(w.shape)} {w.dtype}, expected {(n, k)}")
    return MX(w.contiguous().view(torch.uint8), _scale(layer, n, k))


def _mx_shuffled(layer: Any, n: int, k: int) -> MX:
    """As `mx_weight`, with the values in AITER's (16, 16) layout."""
    w = layer.weight.data
    if w.element_size() != 1 or w.shape != (n, k):
        raise ValueError(f"MXFP8 weight {tuple(w.shape)} {w.dtype}, expected {(n, k)}")
    if row_major_weight(layer).data_ptr() == w.data_ptr():
        w = rocm_aiter_ops.shuffle_weight(w.contiguous().view(torch.uint8))
    return MX(w.contiguous().view(torch.uint8), _scale(layer, n, k))


def _pack_bf16(w: torch.Tensor) -> torch.Tensor:
    """bf16 [N, K] in the kernel's tiles of 16 rows by 64 columns."""
    n, k = w.shape
    w = w.contiguous().view(torch.int16).reshape(n // 16, 16, k // 64, 2, 4, 8)
    return w.permute(0, 2, 3, 4, 1, 5).contiguous().view(-1)


def exact(x: torch.Tensor, dtype: torch.dtype, shape: tuple[int, ...]):
    if x.dtype != dtype or tuple(x.shape) != shape:
        raise ValueError(f"{tuple(x.shape)} {x.dtype}, expected {shape} {dtype}")
    return x.contiguous()


def _absorbed_key_weight(attn: Any, kv_b: MX, heads: int) -> torch.Tensor:
    """W_UK^T of every local head as bf16 [heads * KV_LORA, NOPE], packed."""
    values = kv_b.w.view(torch.float8_e4m3fn).float()
    scales = torch.exp2(kv_b.s.float() - 127.0).repeat_interleave(32, 1)
    w_uk = (values * scales).view(heads, NOPE + V_DIM, KV_LORA)[:, :NOPE]
    exact = w_uk.to(torch.bfloat16)
    if not torch.equal(exact.float(), w_uk):
        raise ValueError("W_UK is not exact in bf16")
    stock = getattr(attn, "W_UK_T", None)
    if (
        stock is not None
        and stock.shape == exact.shape
        and not torch.equal(stock.to(torch.bfloat16), exact)
    ):
        raise ValueError("kv_b_proj does not reproduce vLLM's W_UK_T")
    return _pack_bf16(exact.transpose(1, 2).reshape(heads * KV_LORA, NOPE))


class SlotWeights:
    def __init__(self, layer: Any, heads: int) -> None:
        attn, bf16 = layer.self_attn, torch.bfloat16
        self.qkv_a = mx_weight(attn.fused_qkv_a_proj, Q_LORA + KV_ROW, HIDDEN)
        self.q_b = mx_weight(attn.q_b_proj, heads * (NOPE + ROPE), Q_LORA)
        self.kv_b = mx_weight(attn.kv_b_proj, heads * (NOPE + V_DIM), KV_LORA)
        self.o = _mx_shuffled(attn.o_proj, HIDDEN, heads * V_DIM)
        self.uk = _absorbed_key_weight(attn, self.kv_b, heads)
        self.g_in = exact(layer.input_layernorm.weight.data, bf16, (HIDDEN,))
        self.g_q = exact(attn.q_a_layernorm.weight.data, bf16, (Q_LORA,))
        self.g_kv = exact(attn.kv_a_layernorm.weight.data, bf16, (KV_LORA,))
        self.index_table: torch.Tensor | None = None
        if kind_of(attn) == INDEX:
            ix = attn.indexer
            wkw = exact(
                ix.wk_weights_proj.weight.data, bf16, (INDEX_DIM + INDEX_HEADS, HIDDEN)
            )
            self.wq = mx_weight(ix.wq_b, INDEX_HEADS * INDEX_DIM, Q_LORA)
            self.wk = _pack_bf16(wkw[:INDEX_DIM])
            self.ww = _pack_bf16(wkw[INDEX_DIM:])
            self.g_k = ix.k_norm.weight.data.float().contiguous()
            self.b_k = ix.k_norm.bias.data.float().contiguous()
            table = (self.wk, self.wk, self.ww, *self.wq, self.g_k, self.b_k)
            self.index_table = torch.tensor(
                [t.data_ptr() for t in table] + [0],
                dtype=torch.int64,
                device=wkw.device,
            )


@dataclass(frozen=True)
class Build:
    """One kernel: `rows` rows, in at most `count` launches a step."""

    rows: int
    kind: str
    count: int


def split_rows(rows: int, sizes: Sequence[int]) -> tuple[tuple[int, int], ...]:
    """`rows` as (first row, launch rows): the fewest launches, and of those the most
    even ones (16 rows as 8 + 8, which is faster than 12 + 4), widest first."""
    for n in range(1, rows // min(sizes) + 1):
        splits = [
            split
            for split in combinations_with_replacement(sorted(sizes, reverse=True), n)
            if sum(split) == rows
        ]
        if splits:
            split = min(splits, key=max)
            return tuple(zip(accumulate(split, initial=0), split, strict=False))
    raise ValueError(f"{rows} rows do not split into launches of {tuple(sizes)}")


@dataclass
class StepInputs:
    """What the launches of one forward read. The launches take raw addresses, so
    this object must outlive the forward's last launch."""

    rows: int
    # Per slot: the block table and each row's request in it. Index and shared slots
    # have their own metadata, over one block table.
    tables: dict[int, tuple[torch.Tensor, torch.Tensor]]
    slots: torch.Tensor
    positions: torch.Tensor
    indptr: torch.Tensor
    rope: torch.Tensor
    # The later cycles' slots: the rows' slots in their KV cache group, and per row
    # WINDOW slots of its own bank, newest first, and their count.
    window_slots: torch.Tensor | None = None
    window: torch.Tensor | None = None


def window_keys(
    positions: torch.Tensor,
    live: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
) -> torch.Tensor:
    """int32 [rows, WINDOW + 1]: the KV slots of each row's positions p, p - 1, ... in
    its block table row, -1 past the first position, and how many there are."""
    back = torch.arange(WINDOW, dtype=torch.int64, device=positions.device)
    keys = positions.unsqueeze(1) - back
    held = (keys >= 0) & live.unsqueeze(1)
    keys = keys.clamp(min=0)
    blocks = table[requests.to(torch.int64).unsqueeze(1), keys // PAGE]
    slots = torch.where(held, blocks * PAGE + keys % PAGE, -1)
    count = held.sum(1, keepdim=True)
    return torch.cat([slots, count], 1).to(torch.int32)


class AttentionLaunch:
    def __init__(self, slots: dict[int, Any], config: DecodeConfig) -> None:
        self.config = config
        self.attn = {slot: layer.self_attn for slot, layer in slots.items()}
        self.kinds = {slot: kind_of(attn) for slot, attn in self.attn.items()}
        heads = HEADS // config.tp_size
        self.heads = heads
        reasons = model_refusals(slots, config.tp_size)
        if reasons:
            raise ValueError("; ".join(reasons))
        # A later cycle's slot -> the slot it shares weights and top-k with.
        self.source: dict[int, int] = {}
        self.weights: dict[int, SlotWeights] = {}
        for slot, layer in slots.items():
            if self.kinds[slot] == DUAL:
                source = source_slot(layer.self_attn, slots)
                assert source is not None
                self.source[slot] = source
                self.weights[slot] = self.weights[source]
            else:
                self.weights[slot] = SlotWeights(layer, heads)
        dev = next(iter(self.weights.values())).g_in.device

        self.parts = {w: split_rows(w, config.launch_rows) for w in config.widths}
        # A slot's place among the slots of its kind.
        self.ordinal: dict[int, int] = {}
        counts = {SHARED: 0, INDEX: 0, DUAL: 0}
        for slot, kind in self.kinds.items():
            self.ordinal[slot] = counts[kind]
            counts[kind] += 1
        self.counts = counts
        self.builds = [
            Build(rows, kind, count * self._repeats(rows))
            for rows in config.launch_rows
            for kind, count in counts.items()
            if count
        ]

        self._buffers: list[UncachedBuffer] = []
        self._scratch: dict[Build, tuple[int, int, torch.Tensor]] = {}
        self._allocate_scratch(dev)
        # Per build: the epoch its hand-offs are tagged with, the wait deadline and
        # the error words.
        self.words = torch.zeros(
            len(self.builds), EPOCH_WORDS, dtype=torch.int32, device=dev
        )
        self._set_deadline()
        # Top-k as KV slots, packed by row; one a logical top-k buffer of vLLM's.
        max_rows = max(config.widths)
        self.topk: dict[int, torch.Tensor] = {}
        for attn in self.attn.values():
            self.topk.setdefault(
                id(attn.topk_indices_buffer),
                torch.zeros(max_rows * TOPK + 1, dtype=torch.int32, device=dev),
            )
        self.kernels: dict[Build, Any] = {}
        self.strides: tuple[int, int, int] | None = None

    def _repeats(self, rows: int) -> int:
        """The most launches of `rows` rows that one slot takes in a step."""
        return max(
            [sum(size == rows for _, size in parts) for parts in self.parts.values()]
            + [1]
        )

    # ------------------------------------------------------------------ build
    def _allocate_scratch(self, dev: torch.device) -> None:
        from .mono.layout import layout

        for b in self.builds:
            index = b.kind == INDEX
            local, mail = layout(
                b.rows, self.heads, TOPK + (WINDOW if b.kind == DUAL else 0), index,
                INDEX_MAX_SEQ if index else 0,
            )  # fmt: skip
            pair = [UncachedBuffer(x["_bytes"]) for x in (local, mail)]
            self._buffers += pair
            # The attention half hands nothing to another rank: every peer is this one.
            peers = torch.full(
                (self.config.tp_size,), pair[1].address, dtype=torch.int64, device=dev
            )
            self._scratch[b] = (pair[0].address, pair[1].address, peers)

    def _set_deadline(self) -> None:
        from .mono.common.guard import GUARD_DEADLINE, deadline_ticks

        ticks = torch.tensor([deadline_ticks(DEADLINE_S)], dtype=torch.int64)
        self.words[:, GUARD_DEADLINE : GUARD_DEADLINE + 2] = ticks.view(torch.int32).to(
            self.words.device
        )

    @property
    def fault_words(self) -> torch.Tensor:
        from .mono.common.guard import ERROR_WORDS

        return self.words[:, ERROR_WORDS[0] : ERROR_WORDS[-1] + 1]

    # ------------------------------------------------------------------- bind
    def cache_strides(self) -> tuple[int, int, int] | None:
        """(KV, index, later cycles' KV) bytes between a layer's blocks, the last 0
        without such slots; None before vLLM binds them."""
        attn = next(a for s, a in self.attn.items() if self.kinds[s] == INDEX)
        kv, index = attn.kv_cache, attn.indexer.k_cache.kv_cache
        if not kv.numel() or not index.numel():
            return None
        if not self.source:
            return kv.stride(0), index.stride(0), 0
        window = self.attn[next(iter(self.source))].kv_cache
        if not window.numel():
            return None
        return kv.stride(0), index.stride(0), window.stride(0)

    def _cache_refusals(self, context: Any) -> list[str]:
        assert self.strides is not None
        reasons = []
        slots = context.slot_mapping
        # One slot mapping for the single-bank slots, one for the later cycles'.
        firsts: dict[bool, str] = {}
        for slot, attn in self.attn.items():
            dual = self.kinds[slot] == DUAL
            first = firsts.setdefault(dual, attn.layer_name)
            kv, stride = attn.kv_cache, self.strides[2 if dual else 0]
            if (
                kv.element_size() != 1
                or kv.shape[1:] != (PAGE, KV_ROW)
                or kv.stride() != (stride, KV_ROW, 1)
            ):
                reasons.append(f"slot {slot}: KV {tuple(kv.shape)} {kv.stride()}")
            names = [attn.layer_name]
            if self.kinds[slot] == INDEX:
                cache = attn.indexer.k_cache
                k = cache.kv_cache
                if (
                    k.dtype != torch.uint8
                    or k.shape[1:] != (PAGE, INDEX_DIM + 4)
                    or k.stride() != (self.strides[1], INDEX_DIM + 4, 1)
                    or not cache.uses_shuffled_layout
                ):
                    reasons.append(f"slot {slot}: index {tuple(k.shape)} {k.stride()}")
                names.append(cache.prefix)
            for name in names:
                mapped = slots.get(name)
                own = slots.get(first)
                if mapped is None or own is None or mapped.data_ptr() != own.data_ptr():
                    reasons.append(f"{name}: its own slot mapping")
            if len(reasons) > 4:
                break
        return reasons

    def bind(self, context: Any) -> None:
        """Build the kernels for the bound caches. Collective over the TP ranks; every
        rank reaches it on the same step."""
        strides = self.cache_strides()
        if strides is None or strides == self.strides:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "GLM-5.4 specialized decode: the KV cache was first seen inside a "
                "CUDA graph capture"
            )
        self.strides = strides
        reasons: list[str] = []
        rank, size = tp_rank_size()
        try:
            reasons = self._cache_refusals(context)
            if not reasons:
                self.kernels = {b: self._kernel(b) for b in self.builds}
                # Each rank compiles its share into FlyDSL's cache; all load the rest.
                for b in self.builds[rank::size]:
                    launch = self.kernels[b]
                    params = inspect.signature(launch.func).parameters
                    zeros = [0] * sum(name != "stream" for name in params)
                    with compile_only():
                        launch(*zeros, stream=torch.cuda.current_stream())
        except Exception as err:
            logger.exception("GLM-5.4 specialized decode: kernel build failed")
            reasons.append(f"{type(err).__name__}: {err}")
        self._raise(reasons)
        tp_barrier()
        try:
            reasons = self._run_padding()
        except Exception as err:
            logger.exception("GLM-5.4 specialized decode: first launch failed")
            reasons = [f"{type(err).__name__}: {err}"]
        self._raise(reasons)
        logger.info(
            "GLM-5.4 specialized decode: attention launches bound, %d index, %d "
            "shared and %d dual-bank slots, launches of %s rows, block stride %d bytes",
            self.counts[INDEX],
            self.counts[SHARED],
            self.counts[DUAL],
            self.config.launch_rows,
            strides[0],
        )

    @staticmethod
    def _raise(reasons: list[str]) -> None:
        reports = tp_reports(reasons)
        if reports:
            raise ValueError(
                "GLM-5.4 specialized decode unsupported: " + "; ".join(reports)
            )

    def _kernel(self, b: Build) -> Any:
        from .mono.kernel import build_glm5_monokernel

        assert self.strides is not None
        index, dual = b.kind == INDEX, b.kind == DUAL
        return build_glm5_monokernel(
            b.rows, b.count, with_indexer=index, window=WINDOW if dual else 0,
            kv_block_stride=self.strides[2 if dual else 0],
            index_block_stride=self.strides[1] if index else 0,
            prefix_block_stride=self.strides[0] if dual else 0,
        )  # fmt: skip

    def _run_padding(self) -> list[str]:
        """Load every kernel with a launch of padding rows, which writes no cache."""
        dev = self.words.device
        table = torch.zeros(1, 16, dtype=torch.int32, device=dev)
        first = {kind: slot for slot, kind in reversed(self.kinds.items())}
        reasons = []
        for b in self.builds:
            slot = first[b.kind]
            requests = torch.zeros(b.rows, dtype=torch.int32, device=dev)
            pads = torch.full((b.rows,), -1, dtype=torch.int64, device=dev)
            inputs = StepInputs(
                rows=b.rows,
                tables={slot: (table, requests)},
                slots=pads,
                positions=torch.zeros(b.rows, dtype=torch.int64, device=dev),
                indptr=torch.zeros(b.rows + 1, dtype=torch.int32, device=dev),
                rope=torch.zeros(b.rows, ROPE, dtype=torch.float32, device=dev),
                window_slots=pads,
                window=torch.zeros(b.rows, WINDOW + 1, dtype=torch.int32, device=dev),
            )
            x = torch.zeros(b.rows, HIDDEN, dtype=torch.bfloat16, device=dev)
            out = torch.ones_like(x)
            self._launch(b, slot, inputs, 0, x, out, 0)
            torch.accelerator.synchronize()
            if int(self.fault_words.abs().sum()) or out.any():
                reasons.append(f"the padding launch of {b} failed")
        self.words[:, 0].add_(1)
        return reasons

    # ------------------------------------------------------------------- step
    def begin_step(self, context: Any, positions: torch.Tensor) -> StepInputs:
        """Once per forward; everything here is recorded into a captured graph."""
        attn = next(iter(self.attn.values()))
        metadata = context.attn_metadata[attn.layer_name]
        rows = positions.shape[-1]
        slots = context.slot_mapping[attn.layer_name][:rows]
        rope_rows, rope_cache, _ = attn._get_rope_inputs(positions)
        # MRoPE positions are not cache positions; the metadata's are.
        cache_positions = (
            positions
            if positions.ndim == 1
            else attn._sequence_positions(metadata).to(torch.int64)
        )
        live = slots >= 0
        cache_positions = torch.where(live, cache_positions, 0)
        keys = torch.where(live, (cache_positions + 1).clamp(max=TOPK), 0)
        indptr = torch.zeros(rows + 1, dtype=torch.int32, device=slots.device)
        indptr[1:] = torch.cumsum(keys, 0)
        # Advance the epoch of the builds this step launches.
        used = {part for _, part in self.parts[rows]}
        for i, b in enumerate(self.builds):
            if b.rows in used:
                self.words[i, 0].add_(1)
        window_slots = window = None
        if self.source:
            later = self.attn[next(iter(self.source))]
            m = context.attn_metadata[later.layer_name]
            window_slots = context.slot_mapping[later.layer_name][:rows]
            window = window_keys(
                cache_positions,
                live & (window_slots >= 0),
                m.block_table,
                m.req_id_per_token[:rows],
            )
        return StepInputs(
            rows=rows,
            tables={
                slot: (m.block_table, m.req_id_per_token)
                for slot, a in self.attn.items()
                for m in (context.attn_metadata[a.layer_name],)
            },
            slots=slots,
            positions=cache_positions,
            indptr=indptr,
            rope=rope_cache[rope_rows].to(torch.float32).contiguous(),
            window_slots=window_slots,
            window=window,
        )

    def __call__(
        self, slot: int, inputs: StepInputs, stream: torch.Tensor
    ) -> torch.Tensor:
        """This rank's unreduced attention output for the settled stream."""
        assert stream.dtype == torch.bfloat16 and stream.is_contiguous()
        out = torch.empty_like(stream)
        kind, attn = self.kinds[slot], self.attn[slot]
        parts = self.parts[inputs.rows]
        for i, (first, rows) in enumerate(parts):
            # The launch's place among its build's launches of this step, which tags
            # its hand-offs: launches of one build share their mailboxes.
            same = [k for k, (_, size) in enumerate(parts) if size == rows]
            ordinal = self.ordinal[slot] * len(same) + same.index(i)
            b = Build(rows, kind, self.counts[kind] * self._repeats(rows))
            self._launch(b, slot, inputs, first, stream, out, ordinal)
        if kind == INDEX and attn.loop_step_cache is not None:
            # The later cycles' slots attend to this top-k through vLLM's attention.
            buffer = attn.topk_indices_buffer
            attn.loop_step_cache.put(
                ("published_csr", id(buffer)), (inputs.indptr, self.topk[id(buffer)])
            )
        return out

    def _launch(
        self,
        b: Build,
        slot: int,
        inputs: StepInputs,
        first: int,
        x: torch.Tensor,
        out: torch.Tensor,
        ordinal: int,
    ) -> None:
        """Rows `first` to `first + b.rows` of the step; writes `out`, the caches (its
        own of a dual slot's two) and, for an index slot, the top-k."""
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        attn, w = self.attn[slot], self.weights[slot]
        scratch, mail, peers = self._scratch[b]
        kv = attn.kv_cache.data_ptr()
        topk = self.topk[id(attn.topk_indices_buffer)].data_ptr()
        index = b.kind == INDEX
        keys = attn.indexer.k_cache.kv_cache.data_ptr() if index else topk
        slots, prefix, window = inputs.slots, kv, topk
        if b.kind == DUAL:
            assert inputs.window_slots is not None and inputs.window is not None
            slots = inputs.window_slots
            prefix = self.attn[self.source[slot]].kv_cache.data_ptr()
            window = _row(inputs.window, first)
        positions = _row(inputs.positions, first)
        rope = _row(inputs.rope, first)
        table, requests = inputs.tables[slot]
        _run_compiled(
            self.kernels[b],
            _row(x, first), _row(out, first),
            positions, positions, _row(slots, first),
            _row(inputs.indptr, first), kv, prefix, keys,
            rope, rope + 4 * (ROPE // 2),
            w.g_in.data_ptr(), w.g_q.data_ptr(), w.g_kv.data_ptr(), w.g_in.data_ptr(),
            w.qkv_a.w.data_ptr(), w.qkv_a.s.data_ptr(),
            w.q_b.w.data_ptr(), w.q_b.s.data_ptr(),
            w.uk.data_ptr(), w.uk.data_ptr(),
            w.kv_b.w.data_ptr(), w.kv_b.s.data_ptr(),
            w.o.w.data_ptr(), w.o.s.data_ptr(),
            0, 0, 0, 0, 0, 0,
            scratch, mail, peers.data_ptr(),
            w.index_table.data_ptr() if w.index_table is not None else 0,
            self.words[self.builds.index(b)].data_ptr(),
            table.data_ptr(), _row(requests, first), window,
            0, ordinal, table.stride(0),
            torch.cuda.current_stream(),
        )  # fmt: skip

    def close(self) -> None:
        for buffer in self._buffers:
            buffer.retire()
        self._buffers = []


def _row(t: torch.Tensor, first: int) -> int:
    return t.data_ptr() + first * t.stride(0) * t.element_size()


@contextmanager
def compile_only() -> Generator[None]:
    """FlyDSL's COMPILE_ONLY: launches compile into its cache and do not run."""
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        yield
    finally:
        if old is None:
            del os.environ["COMPILE_ONLY"]
        else:
            os.environ["COMPILE_ONLY"] = old
