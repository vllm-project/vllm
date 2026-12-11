# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The LiteTree tree head network: its config and weights in the draft
checkpoint, the tables derived from the target's token embedding, and the
forward that scores every candidate of every draft row under every possible
parent."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from safetensors.torch import load as safetensors_load
from torch import nn

from vllm.logger import init_logger
from vllm.transformers_utils.repo_utils import get_hf_file_bytes

logger = init_logger(__name__)

# The head's weights in the draft checkpoint.
TREE_HEAD_WEIGHTS = "tree_head/model.safetensors"
# Rows of the embedding per product of the token-table build.
_TABLE_CHUNK_ROWS = 16384


@dataclass(frozen=True)
class TreeHeadConfig:
    """What a tree head was trained with: the `litetree_*` keys of the
    `dflash_config` of the draft checkpoint that ships it.

    Attributes:
        num_drafts: draft rows, one per tree depth below the root.
        num_candidates: candidates per draft row. A row's parent is one of
            the previous row's candidates or the root, hence one more parent
            slot than candidates.
        bigram_entries_per_token: entries per token in the Markov tables.
        nucleus_top_p: top-p of the nucleus of a draft row's candidates and
            of the Markov transition rows.
        sampled_token_weight: weight, in the score of a candidate inside the
            nucleus of its row, of the token that the target's sampler picks
            with the step's noise.

    """

    num_drafts: int
    num_candidates: int
    bigram_entries_per_token: int
    nucleus_top_p: float
    sampled_token_weight: float

    @classmethod
    def from_draft_config(cls, dflash_config: Mapping[str, Any]) -> "TreeHeadConfig":
        """Read the head's keys from the `dflash_config` of a draft
        checkpoint; raises `ValueError` naming a key that is missing or holds
        no value of its kind."""

        def invalid(key: str, expected: str) -> ValueError:
            return ValueError(
                f"LiteTree requires {expected} as '{key}' in the dflash_config "
                f"of the draft model, got {dflash_config.get(key)!r}"
            )

        # A bool is an int in Python; none of these keys is a flag.
        def count(key: str) -> int:
            value = dflash_config.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise invalid(key, "a positive integer")
            return value

        def fraction(key: str) -> float:
            value = dflash_config.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= 1
            ):
                raise invalid(key, "a number from 0 to 1")
            return float(value)

        return cls(
            num_drafts=count("litetree_num_drafts"),
            num_candidates=count("litetree_num_candidates"),
            bigram_entries_per_token=count("litetree_bigram_entries_per_token"),
            nucleus_top_p=fraction("litetree_nucleus_top_p"),
            sampled_token_weight=fraction("litetree_sampled_token_weight"),
        )


class TreeHeadWeights(NamedTuple):
    """The head's fp32 weights, each with its shape and checkpoint tensor; d
    is `num_drafts` and K is `num_candidates` of the head's config."""

    log_a: torch.Tensor  # [d], `log_a`
    bn: torch.Tensor  # [d], `bn`
    t: torch.Tensor  # [d, K + 1, K], `T`
    q: torch.Tensor  # [1, 2 (K + 1)], `q.weight`
    w1_t: torch.Tensor  # [inputs, hidden], `mlp.0.weight` transposed
    b1: torch.Tensor  # [hidden], `mlp.0.bias`
    w2: torch.Tensor  # [K + 2, hidden], `mlp.2.weight`
    b2: torch.Tensor  # [K + 2], `mlp.2.bias`
    g: torch.Tensor  # [d, rank], `g`
    eq: torch.Tensor  # [d], `eq`
    gh: torch.Tensor  # [d, rank], `gh`
    wm: torch.Tensor  # [features, rank], `Wm.weight`
    m: torch.Tensor  # [rank, rank], `M.weight`
    mk_in_t: torch.Tensor  # [K, hidden], `mk_in.weight` transposed
    alpha: torch.Tensor  # [d], `alpha`


class TokenTables(NamedTuple):
    """Projections of every token's normalised target embedding, in bf16."""

    cand_v: torch.Tensor  # [vocab, rank], `Wv`
    cand_u: torch.Tensor  # [vocab, rank], `Wu`
    cand_w: torch.Tensor  # [vocab], `w`


def load_head_checkpoint(
    model: str,
    revision: str | None,
    config: TreeHeadConfig,
    embed_dim: int,
    hidden_size: int,
) -> dict[str, torch.Tensor]:
    """Read the head's state dict, the file `TREE_HEAD_WEIGHTS` of the draft
    checkpoint `model` (a local folder or a Hub repository, at `revision`),
    and check it against the head's config, the target's embedding width and
    the drafter's hidden width."""
    data = get_hf_file_bytes(TREE_HEAD_WEIGHTS, model, revision)
    if data is None:
        raise ValueError(
            f"LiteTree requires the file {TREE_HEAD_WEIGHTS} in the draft "
            f"checkpoint {model}"
        )
    state = safetensors_load(data)
    # Projection rank, hidden width, hidden-feature width (0 for a missing
    # tensor, which the key check below names).
    rank, hidden, feat = (
        state[name].shape[0] if name in state and state[name].dim() else 0
        for name in ("M.weight", "mlp.0.bias", "Wm.weight")
    )
    # These tensors and no others. A row's parent is one of the previous
    # row's candidates or the root: one more parent slot than candidates.
    d, k = config.num_drafts, config.num_candidates
    s = k + 1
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
            "LiteTree requires the tensors of the head network in "
            f"{TREE_HEAD_WEIGHTS} of the draft checkpoint {model}: missing "
            f"{sorted(shapes.keys() - state.keys())}, unexpected "
            f"{sorted(state.keys() - shapes.keys())}"
        )
    for name, shape in shapes.items():
        found = tuple(state[name].shape)
        if found != shape:
            raise ValueError(
                f"LiteTree requires a head of {d} draft rows and {k} candidates "
                "per row (litetree_num_drafts and litetree_num_candidates in "
                f"the dflash_config of the draft model) for a {embed_dim}-wide "
                f"target embedding and {hidden_size}-wide drafter hidden states: "
                f"'{name}' in {TREE_HEAD_WEIGHTS} of the draft checkpoint {model} "
                f"is {found}, expected {shape}"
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
    """Scores every candidate of every draft row under every parent slot.

    The forward is the projection of the drafter rows and one CuTe DSL kernel
    (`ops/cute_dsl/tree_head_network.py`). It has no host sync and every
    tensor it touches keeps its address (the weights are plain attributes),
    so it can be captured in a CUDA graph.

    Attributes:
        config: what the head was trained with.
        num_drafts: draft rows, d below.
        num_candidates: candidates per draft row, K below.
        num_parent_slots: parents a draft row can have, K + 1: a candidate
            of the previous row, or the root.
        vocab_size: rows of the token embedding and of every Markov table.
        hidden_size: width of the drafter rows.
        rank: the head's projection rank.

    """

    config: TreeHeadConfig
    num_drafts: int
    num_candidates: int
    num_parent_slots: int

    def __init__(
        self,
        state: dict[str, torch.Tensor],
        config: TreeHeadConfig,
        embedding: torch.Tensor,
        device: torch.device,
    ) -> None:
        """Build the network from a checked state dict (`load_head_checkpoint`),
        the config it was checked against and the target's token embedding,
        bf16 [vocab, embed_dim]."""
        super().__init__()
        # Imported here: the module needs cutlass.
        from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_head_network import (
            _TREE_HEAD_NETWORK_KERNEL,
        )

        self._kernel = _TREE_HEAD_NETWORK_KERNEL
        self.config = config
        self.num_drafts = config.num_drafts
        self.num_candidates = config.num_candidates
        self.num_parent_slots = config.num_candidates + 1
        self.vocab_size = embedding.shape[0]
        self.rank, self.hidden_size = state["Wh.weight"].shape
        # Built outside the kernel warm-up registry: compile now, never in a
        # draft step. A head that the kernel cannot hold is refused here.
        self._kernel.warmup(
            config=config,
            rank=self.rank,
            hidden_width=state["mlp.0.bias"].shape[0],
            feature_width=state["Wm.weight"].shape[0],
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
        logger.info("Building the LiteTree head tables for %d tokens.", self.vocab_size)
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
        model: str,
        revision: str | None,
        config: TreeHeadConfig,
        embedding: torch.Tensor,
        hidden_size: int,
        device: torch.device,
    ) -> "TreeHeadNetwork":
        """Load the head that the draft checkpoint `model` (a local folder
        or a Hub repository, at `revision`) ships as `TREE_HEAD_WEIGHTS` and
        declares as `config`, for the target's bf16 `embedding`, [vocab,
        embed_dim], and `hidden_size`-wide drafter rows."""
        if embedding.dtype != torch.bfloat16:
            raise ValueError(
                "LiteTree requires a bfloat16 target token embedding, got "
                f"{embedding.dtype}"
            )
        state = load_head_checkpoint(
            model, revision, config, embedding.shape[1], hidden_size
        )
        return cls(state, config, embedding, device)

    def forward(
        self,
        ids: torch.Tensor,
        lp: torch.Tensor,
        root: torch.Tensor,
        hidden: torch.Tensor,
        in_nucleus: torch.Tensor,
        noise: torch.Tensor,
        markov: Sequence[torch.Tensor],
        out: torch.Tensor,
    ) -> None:
        """Score the candidates of one draft step. Device work only.

        Args:
            ids: candidate tokens of each draft row, int64 [d, K], below the
                vocabulary size.
            lp: their log-probabilities, fp32 [d, K].
            root: the pending token, int64 [1], below the vocabulary size.
            hidden: the drafter's mask-slot rows, [d, hidden_size].
            in_nucleus: 1 for the candidates inside the top-p nucleus of
                their row, uint8 [d, K].
            noise: the target sampler's noise at each candidate, fp64 [d, K].
            markov: the request's Markov tables, [vocab,
                `config.bigram_entries_per_token`] each: bigram ids, counts
                and last seen (int32), transition ids (int32) and
                probabilities (fp32).
            out: fp64 [d, K + 1, K], written in place: the log-probability
                of each candidate under each parent slot (a candidate of the
                previous row; the root for slot K and for every slot of the
                first row), mixed with the token that the target's sampler
                picks for the candidates inside the nucleus.

        """
        # Normalise in fp32, project in bf16, as in the head's training.
        self._proj_in.copy_(_rms_norm(hidden))
        torch.mm(self._proj_in, self._wh_t, out=self._proj_out)
        self._hidden_proj.copy_(self._proj_out)
        bigram_ids, bigram_counts, _, transition_ids, transition_probs = markov
        self._kernel(
            config=self.config,
            ids=ids,
            lp=lp,
            root=root,
            hidden=self._hidden_proj,
            in_nucleus=in_nucleus,
            noise=noise,
            bigram_ids=bigram_ids,
            bigram_counts=bigram_counts,
            transition_ids=transition_ids,
            transition_probs=transition_probs,
            weights=self.weights,
            token_tables=self.token_tables,
            out=out,
        )
