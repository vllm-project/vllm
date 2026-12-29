# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ShardQ support for DeepSeek-V4.1 prefill.

ShardQ (`vllm.v1.attention.ops.shardq`) gives every rank of the attention PCP
group a zigzag slice of a prefill step's tokens. V4.1's attention runs its
prefill as one chunk per request, so this module re-expresses the slice as a
`CommonAttentionMetadata` whose "requests" are the rank's contiguous token
runs: a rank owns at most two runs per request (the early and late zigzag
chunk), and each run is a chunk whose context ends at its last token. The
existing V4.1 SWA / FlashMLA metadata builders then build the sharded metadata
unchanged.

The compact top-k layout is the one the sparse indexer already writes under
ShardQ: the step's decode tokens in place, then this rank's tokens ascending.
The runs are emitted in that same ascending token order, so the attention reads
the indexer's output without a remap.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.ops.shardq import ShardQMetadata, build_shardq_split

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


@dataclass
class DSV41ShardQExchange:
    """One cache builder's ShardQ view for V4.1.

    The split fields are shared by every builder of the step; each builder
    makes its own exchange so the per-builder sharded metadata does not
    overwrite another builder's. `attn_metadata` is the builder's sharded
    metadata: a per-cache object, or the combined per-cache map the attention
    reads.
    """

    q_proj_pcp: bool
    num_decode_tokens: int
    num_tokens_per_rank: list[int]
    token_ids: torch.Tensor
    rank_offsets: torch.Tensor
    local_token_ids: torch.Tensor
    attn_metadata: object | None = None


@dataclass
class DSV41ShardQ:
    """One step's ShardQ view for V4.1.

    `sharded_cm` describes this rank's prefill runs as requests; each builder
    turns it into the SWA or FlashMLA metadata `forward_mqa` reads.
    """

    split: ShardQMetadata
    sharded_cm: CommonAttentionMetadata
    run_req: torch.Tensor
    exchange: DSV41ShardQExchange = field(init=False)

    def __post_init__(self) -> None:
        self.exchange = self.new_exchange()

    def new_exchange(self) -> DSV41ShardQExchange:
        """A fresh exchange metadata, for a builder to attach its metadata to."""
        split = self.split
        return DSV41ShardQExchange(
            q_proj_pcp=split.q_proj_pcp,
            num_decode_tokens=split.num_decode_tokens,
            num_tokens_per_rank=split.num_tokens_per_rank,
            token_ids=split.token_ids,
            rank_offsets=split.rank_offsets,
            local_token_ids=split.local_token_ids,
        )

    def shard_replay_start(
        self, replay_start: torch.Tensor | None
    ) -> torch.Tensor | None:
        if replay_start is None:
            return None
        return replay_start.index_select(0, self.run_req)


def build_dsv41_shardq(
    cm: CommonAttentionMetadata,
    vllm_config: "VllmConfig",
    device: torch.device,
) -> DSV41ShardQ | None:
    """This step's ShardQ, or None when the step stays head-sharded.

    The plan is built per builder rather than cached on `cm`:
    `CommonAttentionMetadata` is a slots dataclass, and every builder already
    keeps its own copy of the exchange metadata.
    """
    split = build_shardq_split(cm, vllm_config)
    if split is None:
        return None

    num_decode_tokens = split.num_decode_tokens
    local = split.local_token_ids_cpu + num_decode_tokens
    if local.size == 0:
        return None

    qsl_cpu = cm.query_start_loc_cpu.numpy()
    seq_cpu = cm.seq_lens_cpu_upper_bound
    assert seq_cpu is not None
    seq_cpu = seq_cpu.numpy()

    # Request index of each local token. The batch is request-major, so
    # searchsorted over the cumulative query starts is exact.
    req = np.searchsorted(qsl_cpu[1:], local, side="right")

    # Split the ascending token list into contiguous runs of one request. A
    # zigzag slice yields at most two runs per request.
    boundary = np.ones(local.size, dtype=bool)
    boundary[1:] = (local[1:] != local[:-1] + 1) | (req[1:] != req[:-1])
    starts = np.flatnonzero(boundary)
    ends = np.r_[starts[1:], local.size]
    run_qlen = (ends - starts).astype(np.int32)
    run_req = req[starts]
    run_last = local[ends - 1]

    # ``seq_lens`` is the uncompressed context length at each run's last token,
    # which the builders compress themselves.
    run_seq = (seq_cpu[run_req] - qsl_cpu[run_req + 1] + run_last + 1).astype(np.int32)

    run_qsl_cpu = np.zeros(starts.size + 1, dtype=np.int32)
    np.cumsum(run_qlen, out=run_qsl_cpu[1:])
    run_req_gpu = async_tensor_h2d(run_req.astype(np.int32), device=device)
    token_gpu = async_tensor_h2d(local.astype(np.int64), device=device)

    sharded_cm = CommonAttentionMetadata(
        query_start_loc=async_tensor_h2d(run_qsl_cpu, device=device),
        query_start_loc_cpu=torch.from_numpy(run_qsl_cpu),
        seq_lens=async_tensor_h2d(run_seq, device=device),
        seq_lens_cpu_upper_bound=torch.from_numpy(run_seq),
        num_reqs=int(starts.size),
        num_actual_tokens=int(local.size),
        max_query_len=int(run_qlen.max()),
        max_seq_len=int(run_seq.max()),
        block_table_tensor=cm.block_table_tensor.index_select(0, run_req_gpu),
        slot_mapping=cm.slot_mapping.index_select(0, token_gpu),
        positions=(
            cm.positions.index_select(0, token_gpu)
            if cm.positions is not None
            else None
        ),
        is_prefilling=torch.ones(starts.size, dtype=torch.bool, device=device),
        req_idx=(
            cm.req_idx[run_req].astype(np.int32) if cm.req_idx is not None else None
        ),
    )
    logger.info_once(
        "DeepSeek-V4.1 ShardQ prefill: %d requests, %d local tokens on this rank.",
        cm.num_reqs,
        local.size,
    )
    return DSV41ShardQ(
        split=split,
        sharded_cm=sharded_cm,
        run_req=run_req_gpu,
    )


def copy_shardq_out(
    output: torch.Tensor,
    restored: torch.Tensor,
    num_decode_tokens: int,
    local_heads: int,
) -> None:
    """Write the unsharded prefill rows into the caller's head-sharded output.

    `output` may hold a padded batch (e.g. a PIECEWISE CUDA-graph bucket) while
    the split restores only the step's tokens; write exactly the rows the split
    covered and leave any padding after them untouched, as the head-sharded path
    does.
    """
    active_end = restored.shape[0]
    assert active_end <= output.shape[0]
    output[num_decode_tokens:active_end, :local_heads].copy_(
        restored[num_decode_tokens:]
    )
