# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FULL CUDA graphs of single-forward mixed prefill+decode steps.

The model captures them (`ZayaForCausalLM.capture_inner_cudagraphs`) and replays
one from its forward in place of the step the runner dispatched. Each graph
runs a step's scheduled rows and every request's canvas on its own inputs; a
persistent step plan, filled with the graph's inputs in one launch before each
replay, holds the step's requests, so one graph per padded size serves every
step that fits the plan. Other mixed steps run as dispatched, without canvases,
and draft with a forward of their own."""

import bisect
import os
from typing import TYPE_CHECKING, Any

import torch

from vllm.compilation.cudagraph_pool import capture_pool
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed.parallel_state import graph_capture
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.model_states.interface import ModelState
    from vllm.v1.worker.utils import AttentionGroup

    from .model import ZayaForCausalLM

logger = init_logger(__name__)

# Steps of up to this many rows, canvases included, replay a FULL graph; larger
# ones are GPU-bound. ZAYA_SF_FULL_MIXED=0: none do
_MAX_TOKENS = 8192 if os.environ.get("ZAYA_SF_FULL_MIXED", "1") == "1" else 0
# Capacity of the step plan (requests, prefills per step)
_MAX_REQS = 128
_MAX_PREFILLS = 8


class _FullMixedPlan:
    """Persistent per-step tensors of FULL-graph mixed steps, at fixed
    addresses and capacities, filled before each replay (`_fm_prepare_kernel`).
    Entries past the step's counts hold stale values no kernel reads: segments
    past the step's are empty, and per-request kernels return past `counts`."""

    def __init__(self, max_reqs, max_prefills, max_tokens, pages, decode_rows, device):
        i32 = torch.int32
        self.max_reqs = max_reqs
        self.max_prefills = max_prefills
        self.max_segments = max_reqs + max_prefills
        self.pages = pages
        self.decode_rows = decode_rows
        # decodes, decode tokens, prefills, scheduled rows, canvas start (= rows),
        # requests: `cca_qkv`'s counts are [0:5], the canvas merge's base [4:6]
        self.counts = torch.zeros(8, dtype=i32, device=device)
        self.merge_base = self.counts[4:6]
        self.qsl_d = torch.zeros(max_reqs + 1, dtype=i32, device=device)
        self.slot_d = torch.zeros(max_reqs, dtype=i32, device=device)
        self.qsl_p = torch.zeros(max_prefills + 1, dtype=i32, device=device)
        self.slot_p = torch.zeros(max_prefills, dtype=i32, device=device)
        self.init_p = torch.zeros(max_prefills, dtype=torch.bool, device=device)
        # Each prefill's checkpoint offset and slot, 0 for none
        self.checkpoint = MambaPrefillCheckpointMetadata(
            torch.zeros(max_prefills, dtype=i32, device=device),
            torch.zeros(max_prefills, dtype=i32, device=device),
        )
        self.no_checkpoint = torch.zeros(max_prefills, dtype=i32, device=device)
        self.arange = torch.arange(max_tokens, dtype=torch.int64, device=device)
        self.packed = self.arange.clone()
        self.canvas_start = torch.zeros(max_reqs, dtype=torch.int64, device=device)
        self.seg_cu = torch.zeros(self.max_segments + 1, dtype=i32, device=device)
        self.seg_used = torch.zeros(self.max_segments, dtype=i32, device=device)
        self.seg_bt = torch.zeros(self.max_segments, pages, dtype=i32, device=device)
        self.bt = torch.zeros(max_reqs, pages, dtype=i32, device=device)


# Per-step counts are not specialized on (== 1, divisible by 16): every new
# batch composition would compile a variant, a serving stall
@triton.jit(
    do_not_specialize=[
        "nd",
        "npre",
        "n",
        "dec_tokens",
        "rows",
        "num_row_progs",
        "stride_slot_d_src",
        "stride_slot_p_src",
        "stride_init_p_src",
    ]
)
def _fm_prepare_kernel(
    qsl_ptr,
    seq_ptr,
    src_input_ids_ptr,
    src_positions_ptr,
    input_ids_ptr,
    positions_ptr,
    is_padding_ptr,
    bt_ptr,
    stride_bt,
    slot_d_src_ptr,
    stride_slot_d_src,
    slot_p_src_ptr,
    stride_slot_p_src,
    init_p_src_ptr,
    stride_init_p_src,
    ckpt_offset_src_ptr,
    ckpt_slot_src_ptr,
    counts_ptr,
    packed_ptr,
    canvas_start_ptr,
    seg_cu_ptr,
    seg_used_ptr,
    seg_bt_ptr,
    plan_bt_ptr,
    qsl_d_ptr,
    qsl_p_ptr,
    slot_d_ptr,
    slot_p_ptr,
    init_p_ptr,
    ckpt_offset_ptr,
    ckpt_slot_ptr,
    anchors_ptr,
    draft_slot_ptr,
    draft_bt_ptr,
    stride_draft_bt,
    nd,
    npre,
    n,
    dec_tokens,
    rows,
    mask_token_id,
    num_row_progs,
    max_segments,
    pages,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    BT_BLOCK: tl.constexpr,
    SEARCH: tl.constexpr,
):
    """A FULL-graph mixed step's plan and graph inputs (`ZayaMixedGraphs.replay`)
    in one launch: programs below `num_row_progs` stage BLOCK rows each
    (scheduled rows copied from the step's inputs, canvas ids and positions,
    padding, packed row); the rest one request slot each (segments, block
    tables, state slots, anchors), padding past the step. Packed order: decode
    i -> [canvas, verify rows]; prefill j -> [chunk], [canvas] as two
    segments."""
    pid = tl.program_id(0)
    num_reqs = nd + npre
    nc = num_reqs * R
    if pid < num_row_progs:
        t = pid * BLOCK + tl.arange(0, BLOCK)
        live = t < rows
        sched = t < n
        is_canvas = (t >= n) & (t < n + nc)
        # Request of each scheduled row
        lo = tl.zeros_like(t)
        hi = tl.zeros_like(t) + num_reqs - 1
        for _ in tl.static_range(SEARCH):
            mid = (lo + hi + 1) // 2
            go = lo < hi
            upper = tl.load(qsl_ptr + mid, mask=go & sched, other=0) <= t
            lo = tl.where(go & upper, mid, lo)
            hi = tl.where(go & ~upper, mid - 1, hi)
        req = lo
        c = tl.maximum(t - n, 0)
        q = c // R
        k = c % R
        q_dec = q < nd
        # A canvas follows its request's anchor: a decode's first row, a
        # prefill chunk's last
        anchor_end = tl.load(
            qsl_ptr + tl.where(q_dec, q, q + 1), mask=is_canvas, other=1
        )
        cstart = anchor_end + R * q
        packed = tl.where(
            sched,
            t + R * (req + (req < nd).to(tl.int32)),
            tl.where(is_canvas, cstart + k, t),
        )
        tl.store(packed_ptr + t, packed.to(tl.int64), mask=live)
        anchor_row = anchor_end - tl.where(q_dec, 0, 1)
        anchor = tl.load(src_positions_ptr + anchor_row, mask=is_canvas, other=0)
        ids = tl.load(src_input_ids_ptr + t, mask=sched, other=mask_token_id)
        tl.store(input_ids_ptr + t, ids, mask=live)
        pos = tl.where(is_canvas, anchor + 1 + k, 0)
        pos = tl.where(sched, tl.load(src_positions_ptr + t, mask=sched, other=0), pos)
        tl.store(positions_ptr + t, pos.to(positions_ptr.dtype.element_ty), mask=live)
        tl.store(is_padding_ptr + t, ~(sched | is_canvas), mask=live)
        return
    q = pid - num_row_progs
    if q == 0:
        slot = tl.arange(0, 8)
        counts = tl.where(
            slot == 0,
            nd,
            tl.where(
                slot == 1,
                dec_tokens,
                tl.where(
                    slot == 2,
                    npre,
                    tl.where(
                        (slot == 3) | (slot == 4), n, tl.where(slot == 5, num_reqs, 0)
                    ),
                ),
            ),
        )
        tl.store(counts_ptr + slot, counts)
        tl.store(seg_cu_ptr + nd + 2 * npre, n + nc)
    # Segments past the step's: empty, at the end of its rows
    nseg = nd + 2 * npre
    for j in tl.static_range(2):
        s = nseg + 2 * q + j
        if s < max_segments:
            tl.store(seg_cu_ptr + s + 1, n + nc)
            tl.store(seg_used_ptr + s, 0)
    if q >= num_reqs:
        return
    is_dec = q < nd
    start = tl.load(qsl_ptr + q)
    end = tl.load(qsl_ptr + q + 1)
    seq = tl.load(seq_ptr + q)
    tl.store(canvas_start_ptr + q, (tl.where(is_dec, start, end) + R * q).to(tl.int64))
    anchor = tl.load(src_positions_ptr + tl.where(is_dec, start, end - 1))
    tl.store(anchors_ptr + q, anchor.to(anchors_ptr.dtype.element_ty))
    # Decode i: segment i, [canvas, verify rows]; prefill j: segments nd + 2j
    # (chunk) and nd + 2j + 1 (canvas, its keys through the anchor)
    s0 = tl.where(is_dec, q, 2 * q - nd)
    tl.store(seg_cu_ptr + s0, start + R * q)
    tl.store(seg_used_ptr + s0, seq)
    if q >= nd:
        tl.store(seg_cu_ptr + s0 + 1, end + R * q)
        tl.store(seg_used_ptr + s0 + 1, seq - 1)
    if q <= nd:
        tl.store(qsl_d_ptr + q, start)
    if q >= nd:
        tl.store(qsl_p_ptr + q - nd, start - dec_tokens)
    if q == num_reqs - 1:
        tl.store(qsl_p_ptr + npre, end - dec_tokens)
    if q < nd:
        slot = tl.load(slot_d_src_ptr + q * stride_slot_d_src)
        tl.store(slot_d_ptr + q, slot)
    else:
        # The metadata's slots and flags may be strided views
        slot = tl.load(slot_p_src_ptr + (q - nd) * stride_slot_p_src)
        tl.store(slot_p_ptr + q - nd, slot)
        tl.store(
            init_p_ptr + q - nd, tl.load(init_p_src_ptr + (q - nd) * stride_init_p_src)
        )
        tl.store(ckpt_offset_ptr + q - nd, tl.load(ckpt_offset_src_ptr + q - nd))
        tl.store(ckpt_slot_ptr + q - nd, tl.load(ckpt_slot_src_ptr + q - nd))
    tl.store(draft_slot_ptr + q, slot)
    # Block table rows: the request's, its segments' and the draft copy
    cols = tl.arange(0, BT_BLOCK)
    for c0 in range(0, pages, BT_BLOCK):
        m = c0 + cols < pages
        row = tl.load(bt_ptr + q * stride_bt + c0 + cols, mask=m)
        tl.store(plan_bt_ptr + q * pages + c0 + cols, row, mask=m)
        tl.store(seg_bt_ptr + s0 * pages + c0 + cols, row, mask=m)
        if q >= nd:
            tl.store(seg_bt_ptr + (s0 + 1) * pages + c0 + cols, row, mask=m)
        tl.store(draft_bt_ptr + q * stride_draft_bt + c0 + cols, row, mask=m)


class ZayaMixedGraphs:
    """The FULL graphs of single-forward mixed steps, one per padded size of
    the runner's token-keyed graphs up to `_MAX_TOKENS` rows."""

    def __init__(self, model: "ZayaForCausalLM", vllm_config: VllmConfig):
        self.model = model
        self.vllm_config = vllm_config
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.sizes: list[int] = []
        self.plan: _FullMixedPlan | None = None
        # The graphs' inputs and outputs, at fixed addresses
        self.buffers: dict[str, torch.Tensor] = {}

    def release(self) -> None:
        """Drop the graphs and the plan: the graphs hold the KV cache's
        addresses, the plan its block-table width."""
        self.graphs.clear()
        self.sizes = []
        self.plan = None

    def _capture_sizes(self) -> list[int]:
        config = self.vllm_config
        compilation = config.compilation_config
        if (
            not _MAX_TOKENS
            or config.parallel_config.data_parallel_size > 1
            or compilation.cudagraph_mode != CUDAGraphMode.FULL_AND_PIECEWISE
            or not self._supported()
        ):
            return []
        rows = self.model.canvas.rows
        sizes = compilation.prefill_cudagraph_capture_token_sizes or []
        return sorted({n for n in sizes if rows < n <= _MAX_TOKENS})

    def _supported(self) -> bool:
        """Mixed-step canvases need FA4 (Blackwell), with FP8 queries on an FP8
        KV cache."""
        from vllm.v1.kv_cache_interface import is_quantized_kv_cache

        layer = self.model.model.layers[0].self_attn.attn
        return bool(
            getattr(layer.impl, "vllm_flash_attn_version", None) == 4
            and (
                not is_quantized_kv_cache(layer.kv_cache_dtype)
                or layer.query_quant is not None
                and layer.impl.supports_quant_query_input
            )
        )

    def capture(
        self,
        model_state: "ModelState",
        input_buffers: "InputBuffers",
        block_tables: "BlockTables",
        attn_groups: "list[list[AttentionGroup]]",
        kv_cache_config: "KVCacheConfig",
        stream: torch.cuda.Stream | None,
    ) -> None:
        """Capture a graph per size, as the runner's FULL graphs are captured:
        attention metadata of a dummy step, a warm-up run, then the capture,
        into the global graph pool on `stream`."""
        from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture

        self.release()
        sizes = self._capture_sizes()
        if not sizes:
            return
        if not self.buffers:
            device = input_buffers.input_ids.device
            self.buffers = dict(
                input_ids=input_buffers.input_ids.new_zeros(_MAX_TOKENS),
                positions=input_buffers.positions.new_zeros(_MAX_TOKENS),
                is_padding=torch.ones(_MAX_TOKENS, dtype=torch.bool, device=device),
                hidden_states=self.model.canvas_hidden.new_empty(
                    _MAX_TOKENS, self.model.config.hidden_size
                ),
            )
        with graph_capture(input_buffers.input_ids.device, stream) as context:
            # Largest first: the smaller graphs reuse its pool blocks
            for rows in reversed(sizes):
                graph = None
                for mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
                    attn_metadata, slot_mappings = prepare_inputs_to_capture(
                        1,
                        rows,
                        model_state,
                        input_buffers,
                        block_tables,
                        attn_groups,
                        kv_cache_config,
                        full_cudagraph=False,
                    )
                    with set_forward_context(
                        attn_metadata,
                        self.vllm_config,
                        num_tokens=rows,
                        cudagraph_runtime_mode=mode,
                        slot_mapping=slot_mappings,
                        is_padding=self.buffers["is_padding"][:rows],
                    ):
                        if mode == CUDAGraphMode.NONE:
                            self._forward(rows)
                            continue
                        graph = torch.cuda.CUDAGraph()
                        with (
                            capture_pool(
                                current_platform.get_global_graph_pool(),
                                self.vllm_config,
                            ) as pool,
                            torch.cuda.graph(graph, pool, stream=context.stream),
                        ):
                            self._forward(rows)
                assert graph is not None
                self.graphs[rows] = graph
        self.sizes = sizes
        logger.info(
            "ZAYA: captured FULL graphs of %d mixed-step sizes (up to %d rows)",
            len(sizes),
            sizes[-1],
        )

    def _forward(self, rows: int) -> None:
        """A graph's body: the model on the plan's step, its hidden states and
        canvas rows written to the persistent outputs. The plan's buffers are
        written only before replays (as created, they describe an empty step, so
        the warm-up and capture compute nothing)."""
        model = self.model
        canvas = model.canvas
        attn_metadata: Any = get_forward_context().attn_metadata
        attn = attn_metadata[model.model.layers[0].self_attn.attn.layer_name]
        plan = self.plan
        if plan is None:
            plan = self.plan = _FullMixedPlan(
                min(_MAX_REQS, self.vllm_config.scheduler_config.max_num_seqs),
                _MAX_PREFILLS,
                _MAX_TOKENS,
                attn.block_table.shape[1],
                self.vllm_config.num_speculative_tokens + 1,
                attn.block_table.device,
            )
        canvas.num_tokens = rows
        canvas.num_reqs = plan.max_segments
        canvas.segment_rows = canvas.rows
        canvas.leading_token = False
        canvas.anchor_positions = model.canvas_anchor_positions[: plan.max_reqs]
        canvas.block_table = plan.bt
        canvas.packed_rows = plan.packed[:rows]
        canvas.packed_sources = None
        canvas.joint = canvas.pack_queries = True
        canvas.fa4_args = None
        canvas.mixed_plan = plan
        canvas.active = True
        try:
            hidden_states = model.model(
                self.buffers["input_ids"][:rows], self.buffers["positions"][:rows]
            )
        finally:
            canvas.active = False
            canvas.mixed_plan = None
        # The canvas rows follow the step's scheduled rows
        total = plan.max_reqs * canvas.rows
        src = (plan.counts[4].long() + plan.arange[:total]).clamp(max=rows - 1)
        model.canvas_hidden[: plan.max_reqs].view(total, -1).copy_(
            hidden_states.index_select(0, src)
        )
        self.buffers["hidden_states"][:rows].copy_(hidden_states)

    def replay(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor | None:
        """Run a mixed step through the graph of its size, in the step's forward
        context; returns its hidden states. None (nothing launched) when the
        step does not fit a graph, or during a capture (no graph launches inside
        another's capture)."""
        plan = self.plan
        if plan is None or not self.sizes or torch.cuda.is_current_stream_capturing():
            return None
        attn_metadata: Any = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return None
        model = self.model
        layer = model.model.layers[0].self_attn
        cca = attn_metadata.get(layer.qkv_proj.prefix)
        attn = attn_metadata.get(layer.attn.layer_name)
        if cca is None or attn is None:
            return None
        R = model.canvas.rows
        nd, npre = cca.num_decodes, cca.num_prefills
        num_reqs = nd + npre
        n = attn.num_actual_tokens
        dec_tokens = cca.num_decode_tokens
        bt = attn.block_table
        size = bisect.bisect_left(self.sizes, max(n + num_reqs * R, input_ids.shape[0]))
        if (
            npre == 0
            or (nd and dec_tokens != nd * plan.decode_rows)
            or num_reqs > plan.max_reqs
            or npre > plan.max_prefills
            or bt.shape[1] != plan.pages
            or size == len(self.sizes)
        ):
            return None
        rows = self.sizes[size]
        qsl = attn.query_start_loc
        # The kernel indexes these densely
        assert qsl.stride(0) == 1 and attn.seq_lens.stride(0) == 1
        assert positions.stride(0) == 1 and bt.stride(1) == 1
        if model._draft_block_table is None:
            model._draft_block_table = bt.new_zeros(
                model._draft_state_indices.shape[0], bt.shape[1]
            )
        sd = cca.state_indices_tensor_d
        ckpt = cca.checkpoint
        block = 256
        num_row_progs = triton.cdiv(rows, block)
        buffers = self.buffers
        _fm_prepare_kernel[(num_row_progs + plan.max_reqs,)](
            qsl,
            attn.seq_lens,
            input_ids,
            positions,
            buffers["input_ids"],
            buffers["positions"],
            buffers["is_padding"],
            bt,
            bt.stride(0),
            sd if nd else qsl,
            sd.stride(0) if nd else 0,
            cca.state_indices_tensor_p,
            cca.state_indices_tensor_p.stride(0),
            cca.has_initial_states_p,
            cca.has_initial_states_p.stride(0),
            plan.no_checkpoint if ckpt is None else ckpt.checkpoint_offsets,
            plan.no_checkpoint if ckpt is None else ckpt.state_indices,
            plan.counts,
            plan.packed,
            plan.canvas_start,
            plan.seg_cu,
            plan.seg_used,
            plan.seg_bt,
            plan.bt,
            plan.qsl_d,
            plan.qsl_p,
            plan.slot_d,
            plan.slot_p,
            plan.init_p,
            plan.checkpoint.checkpoint_offsets,
            plan.checkpoint.state_indices,
            model.canvas_anchor_positions,
            model._draft_state_indices,
            model._draft_block_table,
            model._draft_block_table.stride(0),
            nd,
            npre,
            n,
            dec_tokens,
            rows,
            model.canvas.mask_token_id,
            num_row_progs,
            plan.max_segments,
            plan.pages,
            R=R,
            BLOCK=block,
            BT_BLOCK=1024,
            SEARCH=max(8, plan.max_reqs.bit_length()),
            num_warps=4,
        )
        self.graphs[rows].replay()
        model.canvas_skipped = False
        return buffers["hidden_states"][: input_ids.shape[0]]
