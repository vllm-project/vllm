# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 KDA ReplaySSM speculative decode on ROCm.

A verify (``fused_recurrent_kda(..., ring=...)`` or the specialized decode's K1)
reads each request's committed state, leaves it unchanged, and records in a
ring, per verified position, the recurrence inputs it used: the l2-normalized
key and the decay ``exp(gate)`` (fp32), the raw value and the sigmoid beta. After
sampling, :class:`KDAReplaySSMCommitContext` replays the accepted prefix into the
state in place and compacts the convolution state, so between steps a request's
page holds only its canonical state. One launch commits every layer of every KV
cache group of the step (`merge`): the per-row plan, the convolution state, the
fold and, with prefix caching, the block-boundary snapshot.

The fold repeats the verify's operation order (decay, delta, rank-1 update) on
the exact values the verify used, so it needs no transcendentals and matches the
full-state path's per-position state up to the order of the key reduction.

The ring rows are a step's speculative batch rows, not cache slots: the ring is
empty between steps and is not part of the KV cache, so prefix caching, KV
offload and P/D transfer only ever see canonical pages.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

# the fold's state rows a program (of a head's V rows) and its warps
BLOCK_V = 8
NUM_WARPS = 1
# the widest convolution window history the commit moves (W - 1 entries)
MAX_CONV_HISTORY = 4


@dataclass(frozen=True, slots=True)
class KDAReplaySSMRing:
    """One KDA layer's ReplaySSM ring, contiguous and indexed by the row of a
    step's speculative batch, the head and the verified position."""

    kd: torch.Tensor  # [R, H, Q, 2K] fp32: normalized key, then exp(gate)
    v: torch.Tensor  # [R, H, Q, V] activation dtype: the raw value
    beta: torch.Tensor  # [R, H, Q] fp32: sigmoid(raw beta)

    @classmethod
    def allocate(
        cls,
        max_num_reqs: int,
        num_heads: int,
        spec_query_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> "KDAReplaySSMRing":
        shape = (max_num_reqs, num_heads, spec_query_len)
        return cls(
            torch.zeros((*shape, 2 * head_dim), dtype=torch.float32, device=device),
            torch.zeros((*shape, head_dim), dtype=dtype, device=device),
            torch.zeros(shape, dtype=torch.float32, device=device),
        )

    @property
    def rows(self) -> int:
        return self.kd.shape[0]

    @property
    def length(self) -> int:
        return self.kd.shape[2]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.kd, self.v, self.beta))


@triton.heuristics(
    {
        "HAS_REQUEST_INDICES": lambda args: args["request_indices_ptr"] is not None,
        "ALIGN_MODE": lambda args: args["block_table_addrs_ptr"] is not None,
    }
)
@triton.jit
def _kda_replayssm_commit_kernel(
    state_ref_ptr,
    state_base_addrs_ptr,
    state_slot_strides_ptr,
    kd_base_addrs_ptr,
    v_ref_ptr,
    v_base_addrs_ptr,
    beta_base_addrs_ptr,
    conv_ref_ptr,
    conv_base_addrs_ptr,
    conv_block_strides_ptr,
    conv_dim_strides_ptr,
    conv_token_strides_ptr,
    layer_groups_ptr,
    state_indices_addrs_ptr,
    block_table_addrs_ptr,
    num_accepted_ptr,
    request_indices_ptr,
    query_start_loc_ptr,
    num_computed_ptr,
    null_block_id,
    mamba_block_size,
    block_table_width,
    stride_state_indices,
    stride_block_table_row,
    stride_block_table_col,
    stride_num_accepted,
    stride_request_indices,
    stride_query_start_loc,
    stride_num_computed,
    stride_state_head,
    stride_state_v,
    conv_dim,
    conv_programs,
    conv_per_program,
    NUM_HEADS: tl.constexpr,
    RING_LEN: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BLOCK_CONV: tl.constexpr,
    HISTORY: tl.constexpr,
    HAS_REQUEST_INDICES: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
):
    """State rows [BV] x K of one (layer, head, speculative row): replay the
    first commit_len ring positions, in the verify's operation order; and a
    slice of the layer's convolution channels of the row: keep the W - 1
    (HISTORY) inputs that end at the last folded position (the verify left the
    window's inputs after the W - 1 history entries)."""
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_lh = tl.program_id(2)
    pid_l = pid_lh // NUM_HEADS
    pid_h = pid_lh % NUM_HEADS

    group = tl.load(layer_groups_ptr + pid_l)
    state_indices_ptr = tl.load(state_indices_addrs_ptr + group).to(
        tl.pointer_type(tl.int32)
    )
    source_state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(
        tl.int64
    )
    if source_state_idx <= null_block_id:
        return
    request_idx = pid_b.to(tl.int64)
    if HAS_REQUEST_INDICES:
        request_idx = tl.load(request_indices_ptr + pid_b * stride_request_indices).to(
            tl.int64
        )
    num_accepted = tl.load(num_accepted_ptr + request_idx * stride_num_accepted).to(
        tl.int32
    )
    bos = tl.load(query_start_loc_ptr + pid_b * stride_query_start_loc).to(tl.int32)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_query_start_loc).to(
        tl.int32
    )
    commit_len = tl.minimum(tl.maximum(num_accepted, 0), eos - bos)
    commit_len = tl.minimum(commit_len, RING_LEN)
    if commit_len <= 0:
        return

    final_state_idx = source_state_idx
    boundary_state_idx = null_block_id
    boundary_len = 0
    if ALIGN_MODE:
        block_table_ptr = tl.load(block_table_addrs_ptr + group).to(
            tl.pointer_type(tl.int32)
        )
        block_row = block_table_ptr + request_idx * stride_block_table_row
        num_computed = tl.load(num_computed_ptr + request_idx * stride_num_computed).to(
            tl.int32
        )
        final_num_computed = num_computed + commit_len
        final_state_col = tl.minimum(
            tl.maximum(final_num_computed - 1, 0) // mamba_block_size,
            block_table_width - 1,
        )
        final_state_idx = tl.load(
            block_row + final_state_col * stride_block_table_col
        ).to(tl.int64)
        next_boundary = (num_computed // mamba_block_size + 1) * mamba_block_size
        crosses_boundary = final_num_computed >= next_boundary
        boundary_len = next_boundary - num_computed
        boundary_state_idx = tl.load(
            block_row
            + (next_boundary // mamba_block_size - 1) * stride_block_table_col,
            mask=crosses_boundary,
            other=null_block_id,
        ).to(tl.int64)
    if final_state_idx <= null_block_id:
        return
    has_boundary = boundary_state_idx > null_block_id

    # the row's convolution channels, a slice a program (the first
    # conv_programs): the window moves in place (the boundary slot can be the
    # source), so a channel's entries are all loaded before any is stored, by
    # the one thread that holds the channel (BLOCK_CONV >= the program's threads)
    conv_program = pid_h * tl.num_programs(0) + pid_v
    if conv_program < conv_programs:
        conv_ptr = tl.load(conv_base_addrs_ptr + pid_l).to(
            tl.pointer_type(conv_ref_ptr.dtype.element_ty)
        )
        conv_block_stride = tl.load(conv_block_strides_ptr + pid_l)
        conv_token_stride = tl.load(conv_token_strides_ptr + pid_l)
        o_c = tl.arange(0, BLOCK_CONV)
        offs_c = conv_program * conv_per_program + o_c
        m_c = (o_c < conv_per_program) & (offs_c < conv_dim)
        conv_offs = offs_c * tl.load(conv_dim_strides_ptr + pid_l)
        conv_src = conv_ptr + source_state_idx * conv_block_stride + conv_offs
        f_src = conv_src + (commit_len - 1) * conv_token_stride
        f0 = tl.load(f_src, mask=m_c)
        if HISTORY > 1:
            f1 = tl.load(f_src + conv_token_stride, mask=m_c)
        if HISTORY > 2:
            f2 = tl.load(f_src + 2 * conv_token_stride, mask=m_c)
        if HISTORY > 3:
            f3 = tl.load(f_src + 3 * conv_token_stride, mask=m_c)
        if ALIGN_MODE:
            m_b = m_c & has_boundary
            b_src = conv_src + (boundary_len - 1) * conv_token_stride
            b0 = tl.load(b_src, mask=m_b)
            if HISTORY > 1:
                b1 = tl.load(b_src + conv_token_stride, mask=m_b)
            if HISTORY > 2:
                b2 = tl.load(b_src + 2 * conv_token_stride, mask=m_b)
            if HISTORY > 3:
                b3 = tl.load(b_src + 3 * conv_token_stride, mask=m_b)
            b_dst = conv_ptr + boundary_state_idx * conv_block_stride + conv_offs
            tl.store(b_dst, b0, mask=m_b)
            if HISTORY > 1:
                tl.store(b_dst + conv_token_stride, b1, mask=m_b)
            if HISTORY > 2:
                tl.store(b_dst + 2 * conv_token_stride, b2, mask=m_b)
            if HISTORY > 3:
                tl.store(b_dst + 3 * conv_token_stride, b3, mask=m_b)
        f_dst = conv_ptr + final_state_idx * conv_block_stride + conv_offs
        tl.store(f_dst, f0, mask=m_c)
        if HISTORY > 1:
            tl.store(f_dst + conv_token_stride, f1, mask=m_c)
        if HISTORY > 2:
            tl.store(f_dst + 2 * conv_token_stride, f2, mask=m_c)
        if HISTORY > 3:
            tl.store(f_dst + 3 * conv_token_stride, f3, mask=m_c)

    state_ptr = tl.load(state_base_addrs_ptr + pid_l).to(
        tl.pointer_type(state_ref_ptr.dtype.element_ty)
    )
    slot_stride = tl.load(state_slot_strides_ptr + pid_l)
    kd_ptr = tl.load(kd_base_addrs_ptr + pid_l).to(tl.pointer_type(tl.float32))
    v_ptr = tl.load(v_base_addrs_ptr + pid_l).to(
        tl.pointer_type(v_ref_ptr.dtype.element_ty)
    )
    beta_ptr = tl.load(beta_base_addrs_ptr + pid_l).to(tl.pointer_type(tl.float32))
    ring_row = (pid_b * NUM_HEADS + pid_h) * RING_LEN
    kd_ptr += ring_row * 2 * K
    v_ptr += ring_row * V
    beta_ptr += ring_row

    o_k = tl.arange(0, BK)
    o_v = pid_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_state = m_v[:, None] & m_k[None, :]
    head_offs = pid_h * stride_state_head + o_v[:, None] * stride_state_v + o_k[None, :]
    b_state = tl.load(
        state_ptr + source_state_idx * slot_stride + head_offs,
        mask=m_state,
        other=0.0,
    ).to(tl.float32)

    for i_t in tl.static_range(RING_LEN):
        live = i_t < commit_len
        b_k = tl.load(kd_ptr + i_t * 2 * K + o_k, mask=m_k & live, other=0.0)
        b_decay = tl.load(kd_ptr + i_t * 2 * K + K + o_k, mask=m_k & live, other=0.0)
        b_v = tl.load(v_ptr + i_t * V + o_v, mask=m_v & live, other=0.0).to(tl.float32)
        b_beta = tl.load(beta_ptr + i_t, mask=live, other=0.0)
        if live:
            b_state *= b_decay[None, :]
            b_v -= tl.sum(b_state * b_k[None, :], axis=1)
            b_v *= b_beta
            b_state += b_v[:, None] * b_k[None, :]
            if ALIGN_MODE:  # noqa: SIM102 (constexpr, then a runtime condition)
                if (i_t + 1 == boundary_len) & has_boundary:
                    tl.store(
                        state_ptr + boundary_state_idx * slot_stride + head_offs,
                        b_state.to(state_ptr.dtype.element_ty),
                        mask=m_state,
                    )

    tl.store(
        state_ptr + final_state_idx * slot_stride + head_offs,
        b_state.to(state_ptr.dtype.element_ty),
        mask=m_state,
    )


def _base_addrs(tensors: Sequence[torch.Tensor], device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [t.data_ptr() for t in tensors], dtype=torch.int64, device=device
    )


def _strides(
    tensors: Sequence[torch.Tensor], dim: int, device: torch.device
) -> torch.Tensor:
    return torch.tensor(
        [t.stride(dim) for t in tensors], dtype=torch.int64, device=device
    )


def _same_stride(tensors: Sequence[torch.Tensor], what: str) -> tuple[int, ...]:
    stride = tensors[0].stride()
    if any(t.stride() != stride or t.dtype != torch.int32 for t in tensors):
        raise ValueError(f"KDA ReplaySSM commit: every group's {what} must match")
    return stride


@dataclass
class KDAReplaySSMCommitContext:
    """KDA layers of one or more KV cache groups (`layer_groups`, each group
    with its own state slots): the address tables of their states,
    convolution states and rings."""

    layers: tuple[Any, ...]
    conv_states: tuple[torch.Tensor, ...]
    conv_state_base_addrs: torch.Tensor
    conv_state_block_strides: torch.Tensor
    conv_state_dim_strides: torch.Tensor
    conv_state_token_strides: torch.Tensor
    conv_history_len: int
    states: tuple[torch.Tensor, ...]
    state_base_addrs: torch.Tensor
    state_slot_strides: torch.Tensor
    rings: tuple[KDAReplaySSMRing, ...]
    kd_base_addrs: torch.Tensor
    v_base_addrs: torch.Tensor
    beta_base_addrs: torch.Tensor
    layer_groups: torch.Tensor  # [layers] int32
    num_groups: int
    max_num_reqs: int
    spec_query_len: int
    # the per-step operands' address tables, by their addresses
    _tables: dict[tuple[int, ...], torch.Tensor] = field(
        default_factory=dict, repr=False
    )
    # a single group's: its merge with the other groups of the step (their
    # contexts, then the merged one)
    merged: tuple[tuple["KDAReplaySSMCommitContext", ...], Any] | None = field(
        default=None, repr=False
    )

    @staticmethod
    def _caches(layers: Sequence[Any]) -> tuple[list, list, list]:
        conv_states = [layer.kv_cache[0] for layer in layers]
        if not is_conv_state_dim_first():
            conv_states = [state.transpose(-1, -2) for state in conv_states]
        states = [layer.kv_cache[1] for layer in layers]
        rings = [layer.replayssm_ring for layer in layers]
        return conv_states, states, rings

    def matches(self, layers: Sequence[Any]) -> bool:
        """Whether the layers still use the caches the tables address (the
        KV cache is rebound after the profiling run)."""
        return len(layers) == len(self.states) and all(
            layer.kv_cache[1].data_ptr() == state.data_ptr()
            and layer.kv_cache[0].data_ptr() == self.conv_states[i].data_ptr()
            for i, (layer, state) in enumerate(zip(layers, self.states))
        )

    @classmethod
    def create(
        cls,
        layers: Sequence[Any],
        *,
        spec_query_len: int,
        max_num_reqs: int,
        groups: Sequence[int] | None = None,
    ) -> "KDAReplaySSMCommitContext":
        """`groups`: each layer's KV cache group, 0 .. G - 1 (default: one)."""
        if not layers:
            raise ValueError("KDA ReplaySSM commit requires at least one layer")
        if groups is None:
            groups = [0] * len(layers)
        num_groups = max(groups) + 1
        if len(groups) != len(layers) or set(groups) != set(range(num_groups)):
            raise ValueError("KDA ReplaySSM commit groups must number 0 .. G - 1")
        conv_states, states, rings = cls._caches(layers)
        state_ref = states[0]
        if state_ref.ndim != 4:
            raise ValueError("KDA ReplaySSM state must be four-dimensional")
        _, num_heads, value_dim, key_dim = state_ref.shape
        for state in states:
            if (
                state.shape[1:] != state_ref.shape[1:]
                or state.dtype != state_ref.dtype
                or state.device != state_ref.device
                or state.stride()[1:] != state_ref.stride()[1:]
                or state.stride(3) != 1
            ):
                raise ValueError("KDA ReplaySSM layers need matching state layouts")
        ring_ref = rings[0]
        if ring_ref is None:
            raise ValueError("KDA ReplaySSM layers need a ring")
        for ring in rings:
            if (
                ring is None
                or ring.kd.shape
                != (ring_ref.rows, num_heads, spec_query_len, 2 * key_dim)
                or ring.v.shape != (ring_ref.rows, num_heads, spec_query_len, value_dim)
                or ring.v.dtype != ring_ref.v.dtype
                or not all(t.is_contiguous() for t in (ring.kd, ring.v, ring.beta))
            ):
                raise ValueError("KDA ReplaySSM layers need matching rings")
        if ring_ref.rows < max_num_reqs:
            raise ValueError("KDA ReplaySSM ring has fewer rows than max_num_seqs")

        conv_ref = conv_states[0]
        if conv_ref.ndim != 3:
            raise ValueError("KDA ReplaySSM conv state must be three-dimensional")
        conv_state_len = conv_ref.shape[2]
        conv_history_len = conv_state_len - spec_query_len + 1
        if conv_history_len <= 0:
            raise ValueError("KDA ReplaySSM conv state is shorter than its window")
        if conv_history_len > MAX_CONV_HISTORY:
            raise ValueError(
                f"KDA ReplaySSM commit moves at most {MAX_CONV_HISTORY} conv entries"
            )
        for conv_state, state in zip(conv_states, states):
            if (
                conv_state.shape[1:] != conv_ref.shape[1:]
                or conv_state.dtype != conv_ref.dtype
                or conv_state.shape[0] != state.shape[0]
            ):
                raise ValueError("KDA ReplaySSM layers need matching conv states")

        device = state_ref.device
        return cls(
            layers=tuple(layers),
            conv_states=tuple(conv_states),
            conv_state_base_addrs=_base_addrs(conv_states, device),
            conv_state_block_strides=_strides(conv_states, 0, device),
            conv_state_dim_strides=_strides(conv_states, 1, device),
            conv_state_token_strides=_strides(conv_states, 2, device),
            conv_history_len=conv_history_len,
            states=tuple(states),
            state_base_addrs=_base_addrs(states, device),
            state_slot_strides=_strides(states, 0, device),
            rings=tuple(rings),
            kd_base_addrs=_base_addrs([r.kd for r in rings], device),
            v_base_addrs=_base_addrs([r.v for r in rings], device),
            beta_base_addrs=_base_addrs([r.beta for r in rings], device),
            layer_groups=torch.tensor(groups, dtype=torch.int32, device=device),
            num_groups=num_groups,
            max_num_reqs=max_num_reqs,
            spec_query_len=spec_query_len,
        )

    @classmethod
    def merge(
        cls, contexts: Sequence["KDAReplaySSMCommitContext"]
    ) -> "KDAReplaySSMCommitContext":
        """One context of several KV cache groups' (one group each): context
        i's layers are group i."""
        if any(c.num_groups != 1 for c in contexts):
            raise ValueError("KDA ReplaySSM merges single-group contexts")
        ref = contexts[0]
        if any(c.spec_query_len != ref.spec_query_len for c in contexts):
            raise ValueError("KDA ReplaySSM groups need one speculative length")
        return cls.create(
            [layer for c in contexts for layer in c.layers],
            spec_query_len=ref.spec_query_len,
            max_num_reqs=max(c.max_num_reqs for c in contexts),
            groups=[g for g, c in enumerate(contexts) for _ in c.layers],
        )

    def _addrs(self, tensors: Sequence[torch.Tensor]) -> torch.Tensor:
        """The device table of the tensors' addresses (cached: the FULL-graph
        staged buffers keep theirs)."""
        key = tuple(t.data_ptr() for t in tensors)
        table = self._tables.get(key)
        if table is None:
            if len(self._tables) >= 16:
                self._tables.clear()
            table = async_tensor_h2d(
                list(key), device=self.states[0].device, dtype=torch.int64
            )
            self._tables[key] = table
        return table

    def commit(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor | Sequence[torch.Tensor],
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        block_table: torch.Tensor | Sequence[torch.Tensor] | None = None,
        num_computed_tokens: torch.Tensor | None = None,
        mamba_block_size: int | None = None,
    ) -> None:
        """Fold each speculative row's accepted positions into every layer.

        `state_indices` [B] the rows' state slots (a sequence: each group's),
        `query_start_loc` [B + 1] their verify windows, `num_accepted_tokens`
        the positions to fold (sampled tokens), indexed by `request_indices` [B]
        (identity when None), like `block_table` (each group's in a sequence)
        and `num_computed_tokens` (pre-step) in align mode."""
        if isinstance(state_indices, torch.Tensor):
            state_indices = [state_indices]
        if isinstance(block_table, torch.Tensor):
            block_table = [block_table]
        if len(state_indices) != self.num_groups:
            raise ValueError("KDA ReplaySSM commit needs every group's state slots")
        batch = state_indices[0].shape[0]
        if batch == 0:
            return
        if batch > self.rings[0].rows:
            raise ValueError("KDA ReplaySSM commit batch exceeds its ring rows")
        if (
            any(t.shape != (batch,) for t in state_indices)
            or query_start_loc.shape[0] != batch + 1
        ):
            raise ValueError("KDA ReplaySSM commit metadata is incompatible")
        align_args = (block_table, num_computed_tokens, mamba_block_size)
        if any(a is not None for a in align_args) and any(
            a is None for a in align_args
        ):
            raise ValueError("KDA ReplaySSM align metadata is incomplete")
        if mamba_block_size is not None and mamba_block_size < self.spec_query_len:
            raise ValueError(
                "KDA ReplaySSM align block size must cover one speculative window"
            )
        (stride_state_indices,) = _same_stride(state_indices, "state slots")
        block_table_addrs = None
        block_table_stride = (0, 0)
        block_table_width = 1
        if block_table is not None:
            if len(block_table) != self.num_groups or any(
                t.ndim != 2 or t.shape != block_table[0].shape for t in block_table
            ):
                raise ValueError("KDA ReplaySSM commit needs every group's block table")
            block_table_stride = _same_stride(block_table, "block tables")
            block_table_width = block_table[0].shape[1]
            block_table_addrs = self._addrs(block_table)

        state_ref = self.states[0]
        _, num_heads, value_dim, key_dim = state_ref.shape
        conv_dim = self.conv_states[0].shape[1]
        num_v = triton.cdiv(value_dim, BLOCK_V)
        threads = 64 * NUM_WARPS
        conv_programs = max(1, min(num_heads * num_v, conv_dim // threads))
        conv_per_program = triton.cdiv(conv_dim, conv_programs)
        grid = (num_v, batch, len(self.states) * num_heads)
        _kda_replayssm_commit_kernel[grid](
            state_ref,
            self.state_base_addrs,
            self.state_slot_strides,
            self.kd_base_addrs,
            self.rings[0].v,
            self.v_base_addrs,
            self.beta_base_addrs,
            self.conv_states[0],
            self.conv_state_base_addrs,
            self.conv_state_block_strides,
            self.conv_state_dim_strides,
            self.conv_state_token_strides,
            self.layer_groups,
            self._addrs(state_indices),
            block_table_addrs,
            num_accepted_tokens,
            request_indices,
            query_start_loc,
            num_computed_tokens,
            NULL_BLOCK_ID,
            mamba_block_size or 1,
            block_table_width,
            stride_state_indices,
            block_table_stride[0],
            block_table_stride[1],
            num_accepted_tokens.stride(0),
            request_indices.stride(0) if request_indices is not None else 0,
            query_start_loc.stride(0),
            0 if num_computed_tokens is None else num_computed_tokens.stride(0),
            state_ref.stride(1),
            state_ref.stride(2),
            conv_dim,
            conv_programs,
            conv_per_program,
            NUM_HEADS=num_heads,
            RING_LEN=self.spec_query_len,
            K=key_dim,
            V=value_dim,
            BK=triton.next_power_of_2(key_dim),
            BV=BLOCK_V,
            BLOCK_CONV=max(triton.next_power_of_2(conv_per_program), threads),
            HISTORY=self.conv_history_len,
            num_warps=NUM_WARPS,
        )


__all__ = ["KDAReplaySSMCommitContext", "KDAReplaySSMRing"]
