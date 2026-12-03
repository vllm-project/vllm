# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The TreeFlash tree head network: its checkpoint, the tables derived from
the target's token embedding, and the forward that scores every candidate of
every draft row under every possible parent."""

from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from vllm.logger import init_logger

logger = init_logger(__name__)

# Sizes and constants of the head's training. The number of draft rows K is
# the depth of the checkpoint, and the hedge's weight is `tree_hedge_weight`.
# Candidates per draft row. A row's parent is one of the previous row's
# candidates or the root, hence one more parent slot.
NUM_CANDIDATES = 20
NUM_PARENT_SLOTS = NUM_CANDIDATES + 1
# Entries per token in the Markov tables.
MARKOV_SLOTS = 8
# Nucleus of the hedge's keep set and of the Markov transition rows.
NUCLEUS_TOP_P = 0.95
# Rows of the embedding per product of the token-table build.
_TABLE_CHUNK_ROWS = 16384


class TreeHeadWeights(NamedTuple):
    """The head's fp32 weights, each with its shape and checkpoint tensor."""

    log_a: torch.Tensor  # [K], `log_a`
    bn: torch.Tensor  # [K], `bn`
    t: torch.Tensor  # [K, 21, 20], `T`
    q: torch.Tensor  # [1, 42], `q.weight`
    w1_t: torch.Tensor  # [inputs, hidden], `mlp.0.weight` transposed
    b1: torch.Tensor  # [hidden], `mlp.0.bias`
    w2: torch.Tensor  # [22, hidden], `mlp.2.weight`
    b2: torch.Tensor  # [22], `mlp.2.bias`
    g: torch.Tensor  # [K, rank], `g`
    eq: torch.Tensor  # [K], `eq`
    gh: torch.Tensor  # [K, rank], `gh`
    wm: torch.Tensor  # [features, rank], `Wm.weight`
    m: torch.Tensor  # [rank, rank], `M.weight`
    mk_in_t: torch.Tensor  # [20, hidden], `mk_in.weight` transposed
    alpha: torch.Tensor  # [K], `alpha`


class TokenTables(NamedTuple):
    """Projections of every token's normalised target embedding, in bf16."""

    cand_v: torch.Tensor  # [vocab, rank], `Wv`
    cand_u: torch.Tensor  # [vocab, rank], `Wu`
    cand_w: torch.Tensor  # [vocab], `w`


def load_head_checkpoint(
    path: str, embed_dim: int, hidden_size: int, num_drafts: int
) -> dict[str, torch.Tensor]:
    """Read the head's state dict (the `state` entry of a `torch.save` dict)
    and check it against the target's embedding width, the drafter's hidden
    width and the draft rows of a step (`num_speculative_tokens`)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state") if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict) or not all(
        isinstance(value, torch.Tensor) for value in state.values()
    ):
        raise ValueError(
            "tree_head requires a tree-head checkpoint (a dict with a 'state' "
            f"dict of tensors), got {path}"
        )
    # Projection rank, hidden width, hidden-feature width (0 for a missing
    # tensor, which the key check below names).
    rank, hidden, feat = (
        state[name].shape[0] if name in state and state[name].dim() else 0
        for name in ("M.weight", "mlp.0.bias", "Wm.weight")
    )
    # The head's depth: one transition table per draft row.
    depth = state["T"].shape[0] if "T" in state and state["T"].dim() else num_drafts
    if depth != num_drafts:
        raise ValueError(
            f"tree_head requires num_speculative_tokens equal to the depth of the "
            f"head: {path} has {depth} draft rows, num_speculative_tokens is "
            f"{num_drafts}"
        )
    # These tensors and no others.
    d, k, s = num_drafts, NUM_CANDIDATES, NUM_PARENT_SLOTS
    shapes = {
        "log_a": (d,),
        "bn": (d,),
        "eq": (d,),
        "alpha": (d,),
        "T": (d, s, k),
        "g": (d, rank),
        "gh": (d, rank),
        "q.weight": (1, 2 * (k + 1)),
        "w.weight": (1, embed_dim),
        "Wv.weight": (rank, embed_dim),
        "Wu.weight": (rank, embed_dim),
        "Wh.weight": (rank, hidden_size),
        "Wm.weight": (feat, rank),
        "M.weight": (rank, rank),
        "mlp.0.weight": (hidden, 3 * k + s + 3 + d + feat),
        "mlp.0.bias": (hidden,),
        "mlp.2.weight": (k + 2, hidden),
        "mlp.2.bias": (k + 2,),
        "mk_in.weight": (hidden, k),
    }
    if state.keys() != shapes.keys():
        raise ValueError(
            f"tree_head requires the tensors of the head network in {path}: "
            f"missing {sorted(shapes.keys() - state.keys())}, unexpected "
            f"{sorted(state.keys() - shapes.keys())}"
        )
    for name, shape in shapes.items():
        found = tuple(state[name].shape)
        if found != shape:
            raise ValueError(
                f"tree_head requires a head for a {embed_dim}-wide target "
                f"embedding and {hidden_size}-wide drafter hidden states: "
                f"'{name}' in {path} is {found}, expected {shape}"
            )
    return state


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


@torch.no_grad()
def _build_token_tables(
    embedding: torch.Tensor, wv: torch.Tensor, wu: torch.Tensor, w: torch.Tensor
) -> TokenTables:
    """Project every token's normalised target embedding with `Wv`, `Wu` and
    `w`, in the dtype of the weights."""
    parts = []
    for chunk in embedding.split(_TABLE_CHUNK_ROWS):
        x = _rms_norm(chunk).to(wv.dtype)
        parts.append((F.linear(x, wv), F.linear(x, wu), F.linear(x, w)[:, 0]))
    cand_v, cand_u, cand_w = (torch.cat(part) for part in zip(*parts))
    return TokenTables(cand_v, cand_u, cand_w)


class TreeHeadNetwork(nn.Module):
    """Scores every candidate of the K draft rows under every parent slot.

    The forward is the projection of the drafter rows and one CuTe DSL kernel
    (`ops/cute_dsl/tree_head_network.py`). It has no host sync and every
    tensor it touches keeps its address (the weights are plain attributes),
    so it can be captured in a CUDA graph.

    Attributes:
        vocab_size: rows of the token embedding and of every Markov table.
        hidden_size: width of the drafter rows.
        rank: the head's projection rank.
        num_drafts: K, the draft rows of a step: the depth of the head.
        hedge_weight: w of the hedge, see `ops/cute_dsl/tree_head_network.py`.

    """

    # The head's sizes, for the speculator.

    num_candidates = NUM_CANDIDATES
    num_parent_slots = NUM_PARENT_SLOTS
    markov_slots = MARKOV_SLOTS
    nucleus_top_p = NUCLEUS_TOP_P

    def __init__(
        self,
        state: dict[str, torch.Tensor],
        embedding: torch.Tensor,
        device: torch.device,
        hedge_weight: float,
    ) -> None:
        """Build the network from a checked state dict (`load_head_checkpoint`),
        the target's token embedding, bf16 [vocab, embed_dim], and the weight
        of the hedge."""
        super().__init__()
        # Imported here: the module needs cutlass.
        from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_head_network import (
            _TREE_HEAD_NETWORK_KERNEL,
        )

        self._kernel = _TREE_HEAD_NETWORK_KERNEL
        self.vocab_size = embedding.shape[0]
        self.rank, self.hidden_size = state["Wh.weight"].shape
        self.num_drafts = state["T"].shape[0]
        self.hedge_weight = hedge_weight
        # Built outside the kernel warm-up registry: compile now, never in a
        # draft step. A head that the kernel cannot hold is refused here.
        self._kernel.warmup(
            rank=self.rank,
            hidden_width=state["mlp.0.bias"].shape[0],
            feature_width=state["Wm.weight"].shape[0],
            num_drafts=self.num_drafts,
            hedge_weight=hedge_weight,
        )

        def fp32(name: str) -> torch.Tensor:
            return state[name].to(device, torch.float32).contiguous()

        def bf16(name: str) -> torch.Tensor:
            return state[name].to(device, torch.bfloat16).contiguous()

        self.weights = TreeHeadWeights(
            log_a=fp32("log_a"),
            bn=fp32("bn"),
            t=fp32("T"),
            q=fp32("q.weight"),
            w1_t=fp32("mlp.0.weight").t().contiguous(),
            b1=fp32("mlp.0.bias"),
            w2=fp32("mlp.2.weight"),
            b2=fp32("mlp.2.bias"),
            g=fp32("g"),
            eq=fp32("eq"),
            gh=fp32("gh"),
            wm=fp32("Wm.weight"),
            m=fp32("M.weight"),
            mk_in_t=fp32("mk_in.weight").t().contiguous(),
            alpha=fp32("alpha"),
        )
        self._wh_t = bf16("Wh.weight").t()
        logger.info(
            "Building the TreeFlash head tables for %d tokens.", self.vocab_size
        )
        self.token_tables = _build_token_tables(
            embedding.to(device), bf16("Wv.weight"), bf16("Wu.weight"), bf16("w.weight")
        )

        def zeros(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(*shape, dtype=dtype, device=device)

        # Projection of the drafter rows: normalised input, bf16 product and
        # the fp32 copy the kernel reads.
        self._proj_in = zeros(self.num_drafts, self.hidden_size, dtype=torch.bfloat16)
        self._proj_out = zeros(self.num_drafts, self.rank, dtype=torch.bfloat16)
        self._hidden_proj = zeros(self.num_drafts, self.rank, dtype=torch.float32)

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        embedding: torch.Tensor,
        hidden_size: int,
        device: torch.device,
        num_drafts: int,
        hedge_weight: float,
    ) -> "TreeHeadNetwork":
        """Load the head of `speculative_config.tree_head` for the target's
        bf16 `embedding`, [vocab, embed_dim], `hidden_size`-wide drafter rows,
        `num_drafts` (`num_speculative_tokens`) draft rows per step and the
        hedge weight `tree_hedge_weight`."""
        if embedding.dtype != torch.bfloat16:
            raise ValueError(
                "tree_head requires a bfloat16 target token embedding, got "
                f"{embedding.dtype}"
            )
        state = load_head_checkpoint(path, embedding.shape[1], hidden_size, num_drafts)
        return cls(state, embedding, device, hedge_weight)

    def forward(
        self,
        ids: torch.Tensor,
        lp: torch.Tensor,
        root: torch.Tensor,
        hidden: torch.Tensor,
        kept: torch.Tensor,
        noise: torch.Tensor,
        markov: Sequence[torch.Tensor],
        out: torch.Tensor,
    ) -> None:
        """Score the candidates of one draft step. Device work only.

        Args:
            ids: candidate tokens of each draft row, int64 [K, 20], below the
                vocabulary size.
            lp: their log-probabilities, fp32 [K, 20].
            root: the pending token, int64 [1], below the vocabulary size.
            hidden: the drafter's K mask-slot rows, [K, hidden_size].
            kept: the hedge's keep set, uint8 [K, 20].
            noise: the target sampler's noise at each candidate, fp64 [K, 20].
            markov: the request's Markov tables, [vocab, 8] each: bigram ids,
                counts and stamps (int32), transition ids (int32) and
                probabilities (fp32).
            out: fp64 [K, 21, 20], written in place: the hedged
                log-probability of each candidate under each parent slot (a
                candidate of the previous row; the root for slot 20 and for
                every slot of the first row).

        """
        # Normalise in fp32, project in bf16, as in the head's training.
        self._proj_in.copy_(_rms_norm(hidden))
        torch.mm(self._proj_in, self._wh_t, out=self._proj_out)
        self._hidden_proj.copy_(self._proj_out)
        bigram_ids, bigram_counts, _, transition_ids, transition_probs = markov
        self._kernel(
            ids=ids,
            lp=lp,
            root=root,
            hidden=self._hidden_proj,
            kept=kept,
            noise=noise,
            bigram_ids=bigram_ids,
            bigram_counts=bigram_counts,
            transition_ids=transition_ids,
            transition_probs=transition_probs,
            weights=self.weights,
            token_tables=self.token_tables,
            out=out,
            hedge_weight=self.hedge_weight,
        )
