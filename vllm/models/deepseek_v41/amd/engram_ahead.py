# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram head exchange and WKV GEMM ahead of the decoder layers on CDNA3/4.

With the TP-sharded gate (`RocmEngram`), an Engram layer's head all-gather and
its `wkv` GEMM (each rank's dim slice) read only the step's hash rows, so they
can run on the aux stream behind the decoder layers before it; only the gate's
all-gather, which needs the layer's hidden states, stays inline. The head
exchange must not be a collective there: a collective kernel waits on the GPU
for its peers, and one on a side stream next to the main stream's TP
collectives can deadlock the ranks. Each rank instead pushes its heads into
every peer's buffer with plain stores, and the main stream waits for the push
before a decoder layer whose TP collectives then double as a barrier: once they
complete on a rank, every rank has pushed.

For the Engram layer at index L:

- ``start`` (before the layers): push the heads, once the lookup is done.
- before layer ``HEADS_BARRIER_LAYER``: the main stream waits for the push.
- before the next layer: the side stream runs the `wkv` GEMM on the heads.
- before layer L: the main stream waits for the GEMM, and L reads its output.

A rank pushes again only in the next step, after its main stream passed layer
L's TP collectives, which every peer reaches only after its GEMM read the heads.

The aux stream's other users on this model (shared experts, mHC overlap) only
take it in steps below the minimum here.
"""

from typing import Protocol

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tp_group
from vllm.logger import init_logger
from vllm.models.deepseek_v41.amd.engram import RocmEngram
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import aux_stream

logger = init_logger(__name__)

# The main stream waits for the head push before this layer, so the lookups and
# the push hide behind the layers before it.
HEADS_BARRIER_LAYER = 3
# Smaller eager steps (e.g. decode without CUDA graphs) were not measured.
ENGRAM_AHEAD_MIN_TOKENS = 513
# Enough for full peer bandwidth on MI355X TP4; a push grid sized to the rows
# instead occupies every CU and slows the main stream's kernels.
PUSH_WORKGROUPS = 128


class _PeerMemory(Protocol):
    bytes: torch.Tensor
    addresses: torch.Tensor


@triton.jit(do_not_specialize=["num_rows"])
def _push_rows_kernel(
    src,
    src_stride,
    num_rows,
    peer_bases,
    dst_offset,
    dst_stride,
    NUM_COLS: tl.constexpr,
    NUM_PEERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Store every row of ``src`` at ``dst_offset + row * dst_stride`` elements
    into the bf16 buffer of every peer in ``peer_bases``. Persistent over rows so
    the push occupies only its grid's CUs next to the main stream."""
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < NUM_COLS
    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        row = row.to(tl.int64)
        vals = tl.load(src + row * src_stride + cols, mask=mask)
        dst = dst_offset + row * dst_stride + cols
        for peer in tl.static_range(NUM_PEERS):
            base = tl.load(peer_bases + peer).to(tl.pointer_type(tl.bfloat16))
            tl.store(base + dst, vals, mask=mask)


def _supported(
    vllm_config: VllmConfig, engram: RocmEngram, layer_idx: int, replay_start: int
) -> bool:
    """CDNA3/4 with the sharded gate (`kv_shards > 1`), for a `wkv` whose
    kernels keep no state shared with other streams: the ROCm MXFP8 kernels
    (AITER's split-K buffers and PyTorch's BLAS workspaces are per stream)."""
    if not current_platform.is_rocm():
        return False
    from vllm.model_executor.kernels.linear.mxfp8.aiter_flydsl import (
        AiterFlyDSLMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.emulation import (
        EmulationMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        RocmDotScaledMxfp8LinearKernel,
    )

    table = engram.embed_tokens
    parallel_config = vllm_config.parallel_config
    kernel = getattr(getattr(engram.wkv, "quant_method", None), "kernel", None)
    stream_safe = (
        AiterFlyDSLMxfp8LinearKernel,
        RocmDotScaledMxfp8LinearKernel,
        EmulationMxfp8LinearKernel,
    )
    return (
        isinstance(kernel, stream_safe)
        and engram.kv_shards > 1
        and table.tp_size > 1
        and table.dp_size == 1
        and not engram.use_sequence_parallel
        and engram._batch is None
        and get_pp_group().world_size == 1
        and layer_idx > HEADS_BARRIER_LAYER + 1
        and layer_idx < replay_start
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and not parallel_config.use_ubatching
        and vllm_config.lora_config is None
    )


class EngramAhead:
    """Runs one Engram layer's head exchange and `wkv` GEMM ahead of the
    decoder layers on `stream`, through `peer`: every rank's buffer of at least
    `buffer_bytes(...)`, mapped on every rank."""

    def __init__(
        self,
        engram: RocmEngram,
        layer_idx: int,
        max_tokens: int,
        min_tokens: int,
        rank: int,
        tp_size: int,
        peer: _PeerMemory,
        stream: torch.cuda.Stream,
    ) -> None:
        table = engram.embed_tokens
        self.engram = engram
        self.layer_idx = layer_idx
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.rank = rank
        self.tp_size = tp_size
        self.head_cols = table.part_n_hash_cols * table.dim
        self.peer = peer
        # Uncached, so reads see the peers' stores without cache maintenance.
        self.heads = peer.bytes.view(torch.bfloat16)[
            : max_tokens * tp_size * self.head_cols
        ].view(max_tokens, tp_size * self.head_cols)
        self.stream = stream
        self._heads_pushed = torch.cuda.Event()
        self._kv_ready = torch.cuda.Event()
        self._kv: torch.Tensor | None = None
        self._num_tokens = 0

    @staticmethod
    def buffer_bytes(engram: RocmEngram, max_tokens: int, tp_size: int) -> int:
        table = engram.embed_tokens
        return 2 * max_tokens * tp_size * table.part_n_hash_cols * table.dim

    def _push(self, src: torch.Tensor, dst_offset: int, dst_stride: int) -> None:
        num_rows, num_cols = src.shape
        block = 1024
        col_blocks = triton.cdiv(num_cols, block)
        grid_rows = min(num_rows, max(1, PUSH_WORKGROUPS // col_blocks))
        _push_rows_kernel[(grid_rows, col_blocks)](
            src,
            src.stride(0),
            num_rows,
            self.peer.addresses,
            dst_offset,
            dst_stride,
            NUM_COLS=num_cols,
            NUM_PEERS=self.tp_size,
            BLOCK=block,
        )

    def start(self, num_tokens: int) -> None:
        """Push this rank's heads once the step's lookup is done. Every TP rank
        sees the same ``num_tokens``, so all of them take the same branch."""
        self._num_tokens = 0
        self.engram._ahead_kv = None
        if (
            not self.min_tokens <= num_tokens <= self.max_tokens
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        engram = self.engram
        self.stream.wait_stream(torch.cuda.current_stream())
        if engram._prefetch_done is not None:
            self.stream.wait_event(engram._prefetch_done)
        with torch.cuda.stream(self.stream):
            rows = engram.staged_rows[:num_tokens].flatten(1)
            self._push(rows, self.rank * self.head_cols, self.tp_size * self.head_cols)
        self._heads_pushed.record(self.stream)
        self._num_tokens = num_tokens

    def before_layer(self, idx: int) -> None:
        num_tokens = self._num_tokens
        if not num_tokens:
            return
        main = torch.cuda.current_stream()
        if idx == HEADS_BARRIER_LAYER:
            main.wait_event(self._heads_pushed)
        elif idx == HEADS_BARRIER_LAYER + 1:
            # The previous layer's TP collectives passed: every rank pushed.
            self.stream.wait_stream(main)
            table = self.engram.embed_tokens
            with torch.cuda.stream(self.stream):
                heads = self.heads[:num_tokens].view(num_tokens, -1, table.dim)
                self._kv = self.engram.wkv(heads[:, : table.n_hash_cols].flatten(1))
            self._kv_ready.record(self.stream)
        elif idx == self.layer_idx:
            main.wait_event(self._kv_ready)
            kv, self._kv = self._kv, None
            assert kv is not None
            kv.record_stream(main)
            self.engram._ahead_kv = kv
            self._num_tokens = 0


def maybe_create_engram_ahead(
    vllm_config: VllmConfig,
    engram: RocmEngram,
    layer_idx: int,
    replay_start: int,
) -> EngramAhead | None:
    """The `EngramAhead` for this Engram layer, or None where it does not apply
    or the peer buffer handshake fails. Collective over the TP group when the
    configuration applies, which every rank decides alike."""
    if not _supported(vllm_config, engram, layer_idx, replay_start):
        return None
    try:
        from vllm.models.deepseek_v41.amd.mono.common.peer_memory import (
            MonoUnsupported,
            PeerBuffer,
        )
    except ImportError as err:
        logger.warning_once("Engram layer %d runs inline: %s", layer_idx, err)
        return None

    tp_group = get_tp_group()
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    capture_size = vllm_config.compilation_config.max_cudagraph_capture_size or 0
    device = torch.device(f"cuda:{torch.accelerator.current_device_index()}")
    try:
        peer = PeerBuffer(
            EngramAhead.buffer_bytes(engram, max_tokens, tp_group.world_size),
            tp_group.cpu_group,
            tp_group.rank_in_group,
            tp_group.world_size,
            device,
        )
    except MonoUnsupported as err:
        # Raised on every rank alike, so all of them keep the inline path.
        logger.warning_once("Engram layer %d runs inline: %s", layer_idx, err)
        return None
    min_tokens = max(ENGRAM_AHEAD_MIN_TOKENS, capture_size + 1)
    logger.info_once(
        "Engram layer %d: head exchange and wkv GEMM run ahead in eager steps "
        "of %d to %d tokens",
        layer_idx,
        min_tokens,
        max_tokens,
    )
    return EngramAhead(
        engram,
        layer_idx,
        max_tokens,
        min_tokens,
        tp_group.rank_in_group,
        tp_group.world_size,
        peer,
        aux_stream(),
    )
