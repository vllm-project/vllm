# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft's token embedding in one launch, without a TP all-reduce.

vLLM looks the block's tokens up in this rank's vocab shard (zeros for the
other ranks' tokens), all-reduces the [T, hidden] rows over the TP group, and
copies them into the hc_mult streams the draft's first layer takes: about 6
launches.

The embedding is a table that does not change while serving, so each rank keeps
a copy of its vocab shard in peer memory (`PeerBuffer`) and every rank reads the
rows it needs straight from the owner's copy, writing the [T, hidden] rows and
the [T, hc, hidden] streams. No rank waits for another: no flags, no epoch, one
read hop.

The rows are the same bits as the all-reduce's (a row plus zeros). A token
outside the vocabulary is zeros, as in vLLM's masked lookup. The copy is made at
the first call (outside a CUDA graph capture, on every rank at the same point:
the handshake is collective) and is kept on the embedding module, so a target
model that aliases it shares it; a weight that changed afterwards makes the
step take vLLM's lookup.
"""

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

MAX_PEERS = 8  # the launch's peer pointers

# Words (2 bf16 each) a program moves, a power of two.
WORDS = 2048
_ENV_SWITCH = "VLLM_DSV41_MONO_DRAFT_EMBED"


@triton.jit
def _embed_gather_kernel(
    ids_ptr,
    out_ptr,  # [T, hidden] bf16
    res_ptr,  # [T, HC, hidden] bf16
    p0,  # every rank's copy of its vocab shard (p0 .. p7: the first TP)
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    per_rank,  # token ids a rank holds
    vocab,  # token ids in the vocabulary
    HIDDEN2: tl.constexpr,  # hidden / 2
    HC: tl.constexpr,
    TP: tl.constexpr,
    W: tl.constexpr,  # words a program moves
):
    t = tl.program_id(0)
    word = tl.program_id(1) * W + tl.arange(0, W)
    wmask = word < HIDDEN2
    token = tl.load(ids_ptr + t).to(tl.int64)
    inside = (token >= 0) & (token < vocab)
    owner = tl.where(inside, token // per_rank, 0)
    base = p0
    if TP > 1:
        base = tl.where(owner == 1, p1, base)
    if TP > 2:
        base = tl.where(owner == 2, p2, base)
    if TP > 3:
        base = tl.where(owner == 3, p3, base)
    if TP > 4:
        base = tl.where(owner == 4, p4, base)
    if TP > 5:
        base = tl.where(owner == 5, p5, base)
    if TP > 6:
        base = tl.where(owner == 6, p6, base)
    if TP > 7:
        base = tl.where(owner == 7, p7, base)
    row = tl.where(inside, token - owner * per_rank, 0)
    val = tl.load(
        base.to(tl.pointer_type(tl.int32)) + row * HIDDEN2 + word,
        mask=wmask & inside,
        other=0,
    )
    out = out_ptr.to(tl.pointer_type(tl.int32))
    tl.store(out + t * HIDDEN2 + word, val, mask=wmask)
    res = res_ptr.to(tl.pointer_type(tl.int32))
    for h in tl.static_range(HC):
        tl.store(res + (t * HC + h) * HIDDEN2 + word, val, mask=wmask)


class DraftEmbedGather:
    """This rank's copy of its vocab shard in peer memory and the peers'
    addresses. Built at the same point on every TP rank."""

    def __init__(self, embed_tokens, group, rank: int, tp: int):
        from vllm.models.deepseek_v41.amd.mono.common.peer_memory import (
            PeerBuffer,
            tp_agree,
        )

        weight = embed_tokens.weight
        self.device = weight.device
        self.hidden = weight.shape[1]
        self.tp = tp
        self.per_rank = embed_tokens.num_embeddings_per_partition
        self.vocab = embed_tokens.org_vocab_size
        self.weight = weight
        self.source = (weight.data_ptr(), weight._version)
        self.peer = PeerBuffer(weight.nbytes, group, rank, tp, self.device)
        self.peer.bytes.view(weight.dtype).view_as(weight).copy_(weight)
        self.addresses = (self.peer.addresses.tolist() + [0] * MAX_PEERS)[:MAX_PEERS]
        # no rank may read a peer's copy before every rank has made it
        torch.accelerator.synchronize()
        tp_agree(True, group)

    def unchanged(self) -> bool:
        return self.source == (self.weight.data_ptr(), self.weight._version)

    def launch(
        self, input_ids: torch.Tensor, hc: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """([T, hidden] rows, [T, hc, hidden] streams or None for hc == 0)."""
        n = input_ids.shape[0]
        out = torch.empty(n, self.hidden, dtype=torch.bfloat16, device=self.device)
        res = torch.empty(n, hc, self.hidden, dtype=torch.bfloat16, device=self.device)
        _embed_gather_kernel[(n, triton.cdiv(self.hidden // 2, WORDS))](
            input_ids,
            out,
            res,
            *self.addresses,
            self.per_rank,
            self.vocab,
            HIDDEN2=self.hidden // 2,
            HC=hc,
            TP=self.tp,
            W=WORDS,
            num_warps=8,
        )
        return out, res

    def close(self) -> None:
        self.peer.close()


def _why_not(embed_tokens, input_ids: torch.Tensor) -> str | None:
    """Why this embedding takes vLLM's lookup, or None. Reads only what every
    TP rank holds alike."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    if os.environ.get(_ENV_SWITCH, "1") == "0":
        return f"{_ENV_SWITCH}=0"
    idx = embed_tokens.shard_indices
    weight = embed_tokens.weight
    if embed_tokens.tp_size == 1 or not embed_tokens.reduce_results:
        return "no TP reduce"
    if embed_tokens.tp_size > MAX_PEERS:
        return f"TP {embed_tokens.tp_size}"
    if embed_tokens.parallel_group is not None:
        return "a custom embedding group"
    if not isinstance(embed_tokens.quant_method, UnquantizedEmbeddingMethod):
        return "a quantized embedding"
    if idx.added_vocab_end_index != idx.added_vocab_start_index:
        return "added vocabulary"
    if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return "embedding weight layout"
    if weight.shape[1] % 2 or (
        embed_tokens.num_embeddings_per_partition * embed_tokens.tp_rank
        != idx.org_vocab_start_index
    ):
        return "vocab shard layout"
    if input_ids.dim() != 1 or input_ids.shape[0] == 0:
        return f"{tuple(input_ids.shape)} tokens"
    return None


def _gather_of(embed_tokens, input_ids: torch.Tensor) -> DraftEmbedGather | None:
    """The embedding's gather (built at the first call, outside a CUDA graph
    capture, on every rank at the same point; kept on the embedding, so the
    target and the draft that alias it share one copy), or None where vLLM's
    lookup must run (`_why_not`, a weight that changed)."""
    why = _why_not(embed_tokens, input_ids)
    if why is not None:
        logger.debug_once("DSpark embedding gather off for a step: %s", why)
        return None
    gather = getattr(embed_tokens, "_embed_gather", None)
    if gather is None:
        if torch.cuda.is_current_stream_capturing():
            logger.warning_once(
                "DSpark embedding gather first reached inside a CUDA graph "
                "capture: this step keeps vLLM's embedding"
            )
            return None
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            get_tp_group,
        )

        gather = embed_tokens._embed_gather = DraftEmbedGather(
            embed_tokens,
            get_tp_group().cpu_group,
            get_tensor_model_parallel_rank(),
            get_tensor_model_parallel_world_size(),
        )
        logger.info(
            "DSpark embedding gather: %d ranks, one launch, a %d MB copy of the "
            "vocab shard in peer memory",
            gather.tp,
            gather.weight.nbytes >> 20,
        )
    if not gather.unchanged():
        logger.warning_once("DSpark embedding gather: the weight changed; off")
        return None
    return gather


def embed_rows(embed_tokens, input_ids: torch.Tensor) -> torch.Tensor | None:
    """`embed_tokens(input_ids)` by the gather launch, or None where vLLM's
    lookup and all-reduce must run."""
    gather = _gather_of(embed_tokens, input_ids)
    return None if gather is None else gather.launch(input_ids, 0)[0]


def embed_expanded(
    model, input_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`(embed_tokens(input_ids), the same rows repeated hc_mult times)` by the
    gather launch, or None where vLLM's path must run."""
    gather = _gather_of(model.embed_tokens, input_ids)
    return None if gather is None else gather.launch(input_ids, model.hc_mult)
