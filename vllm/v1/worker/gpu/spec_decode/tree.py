# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static draft-token trees for tree speculative decoding.

`speculative_token_tree` keeps the format of upstream vLLM's tree drafting
(v0.10-v0.11): the string form of a list of paths, each path a tuple of child ranks from
the root (0 = the drafter's top-1 child, 1 = its top-2 child, ...), e.g. "[(0,), (1,),
(0, 0), (0, 0, 0)]". Node 0 is the root (the request's last verified token); nodes
1..V-1 are the paths in lexicographic order, i.e. depth-first pre-order with the
top-ranked child first. That is the order of the draft tokens in the verify batch and of
their KV-cache slots (flattened positions context_len + node), while the RoPE position
of a node is context_len + depth. Pre-order puts the drafter's top-1 chain at nodes
1..D, where node == depth: when the accepted path is a prefix of it (the common case)
every cache entry is already at its canonical position. Unlike upstream's breadth-first
order, a depth level is not contiguous (`levels` lists its nodes). A chain of K drafts
is the tree [(0,), (0, 0), ...] (K paths); every node may have several children, whose
ranks must be 0..c-1 under each parent.
"""

import ast
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig

MAX_TREE_NODES = 64  # ancestor masks are int64 bitmasks over the nodes


@dataclass
class SpecTree:
    paths: list  # sorted node paths, without the root
    num_nodes: int  # V = len(paths) + 1 (root included)
    max_depth: int  # D
    depth: list  # per node; root 0
    parent: list  # per node; root -1
    rank: list  # child rank under its parent; root 0
    children: list  # per node, child node indices ordered by rank
    levels: list  # per depth 0..D, node indices
    ancestor_mask: (
        list  # per node, bitmask of the nodes on its root path (itself included)
    )
    _tensors: dict = field(default_factory=dict, repr=False)

    @classmethod
    def parse(cls, spec) -> "SpecTree":
        paths = ast.literal_eval(spec) if isinstance(spec, str) else spec
        paths = sorted({tuple(int(c) for c in p) for p in paths})
        if not paths or any(len(p) == 0 or min(p) < 0 for p in paths):
            raise ValueError(
                f"speculative_token_tree: empty tree or bad path in {spec!r}"
            )
        index = {(): 0}
        for i, p in enumerate(paths):
            index[p] = i + 1
        for p in paths:
            if p[:-1] not in index:
                raise ValueError(
                    f"speculative_token_tree: path {p} has no parent {p[:-1]}"
                )
        num_nodes = len(paths) + 1
        if num_nodes > MAX_TREE_NODES:
            raise ValueError(
                f"speculative_token_tree: {num_nodes} nodes > {MAX_TREE_NODES}"
            )
        depth, parent, rank = [0], [-1], [0]
        children = [[] for _ in range(num_nodes)]
        for p in paths:
            i, par = index[p], index[p[:-1]]
            depth.append(len(p))
            parent.append(par)
            rank.append(p[-1])
            children[par].append(i)
        for n, ch in enumerate(children):
            ch.sort(key=lambda c: rank[c])
            if [rank[c] for c in ch] != list(range(len(ch))):
                raise ValueError(
                    f"speculative_token_tree: child ranks of node {n} "
                    f"are {[rank[c] for c in ch]}, "
                    "expected 0..c-1"
                )
        max_depth = max(depth)
        levels = [
            [n for n in range(num_nodes) if depth[n] == d] for d in range(max_depth + 1)
        ]
        mask = [0] * num_nodes
        for n in range(num_nodes):
            m, a = 0, n
            while a >= 0:
                m |= 1 << a
                a = parent[a]
            mask[n] = m
        return cls(
            paths, num_nodes, max_depth, depth, parent, rank, children, levels, mask
        )

    @classmethod
    def chain(cls, k: int) -> "SpecTree":
        return cls.parse([(0,) * d for d in range(1, k + 1)])

    @property
    def is_chain(self) -> bool:
        return all(len(ch) <= 1 for ch in self.children)

    @property
    def max_children(self) -> int:
        return max(len(ch) for ch in self.children)

    def path_to(self, node: int) -> list:
        """Nodes from the first draft level down to `node` (root excluded)."""
        out = []
        while node > 0:
            out.append(node)
            node = self.parent[node]
        return out[::-1]

    def accept_greedy(self, draft_tokens: list, target_tokens: list) -> list:
        """Compute the greedy accepted nodes, excluding the root.

        Reference acceptance for one request: draft_tokens[n] is node n's token (n >=
        1), target_tokens[n] the target's greedy token after node n. Returns the
        accepted nodes, root excluded; the bonus token is target_tokens[last accepted
        node or 0].
        """
        acc, cur = [], 0
        while True:
            nxt = next(
                (
                    c
                    for c in self.children[cur]
                    if draft_tokens[c] == target_tokens[cur]
                ),
                None,
            )
            if nxt is None:
                return acc
            acc.append(nxt)
            cur = nxt

    def tensors(self, device):
        """Construct device tensors for the tree topology.

        Device tensors: parent / depth / rank (int32 [V]), ancestor bitmask (int64 [V]),
        children (int32 [V, C], -1 padded), the nodes of each depth level (int32 [D + 1,
        W], -1 padded) and, per node, its ancestor at every depth (int32 [V, D + 1]:
        anc[n, d] = the node at depth d on n's root path, -1 below n).
        """
        import torch

        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.accelerator.current_device_index())
        key = str(device)
        if key not in self._tensors:
            if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Static tree tables must be prepared before CUDA graph capture"
                )
            cmax = max(1, self.max_children)
            ch = [c + [-1] * (cmax - len(c)) for c in self.children]
            wmax = max(len(lv) for lv in self.levels)
            lv = [x + [-1] * (wmax - len(x)) for x in self.levels]
            anc = []
            for n in range(self.num_nodes):
                row = [-1] * (self.max_depth + 1)
                a = n
                while a >= 0:
                    row[self.depth[a]] = a
                    a = self.parent[a]
                anc.append(row)
            mask = [m - (1 << 64) if m >= 1 << 63 else m for m in self.ancestor_mask]
            i32 = dict(dtype=torch.int32, device=device)
            self._tensors[key] = dict(
                parent=torch.tensor(self.parent, **i32),
                depth=torch.tensor(self.depth, **i32),
                rank=torch.tensor(self.rank, **i32),
                children=torch.tensor(ch, **i32),
                levels=torch.tensor(lv, **i32),
                ancestor_at_depth=torch.tensor(anc, **i32),
                ancestor_mask=torch.tensor(mask, dtype=torch.int64, device=device),
            )
        return self._tensors[key]


# Dynamic trees: per-request topology chosen by the drafter every
# step.
@dataclass
class DynamicTreeSpec:
    """Describe a dynamic tree from the configured node, depth and width limits.

    speculative_token_tree = "dynamic:N:D[:W]": every spec-decode request verifies V = N
    + 1 nodes of depth <= D, the N most probable draft nodes (cumulative draft
    probability); W nodes per level are expanded (1 = the top-1 spine plus sibling
    leaves). C = max children of a node = N.
    """

    num_nodes: int
    max_depth: int
    width: int
    is_dynamic: bool = True

    @property
    def max_children(self) -> int:
        return self.num_nodes - 1

    @property
    def is_chain(self) -> bool:
        return False

    @classmethod
    def parse(cls, spec: str) -> "DynamicTreeSpec":
        parts = spec.split(":")
        if parts[0] != "dynamic" or len(parts) not in (3, 4):
            raise ValueError(f"dynamic tree spec {spec!r}: expected dynamic:N:D[:W]")
        n, d = int(parts[1]), int(parts[2])
        w = int(parts[3]) if len(parts) == 4 else 1
        if not (1 <= d <= n <= MAX_TREE_NODES - 1 and w >= 1):
            raise ValueError(f"dynamic tree spec {spec!r}: need 1 <= D <= N")
        return cls(n + 1, d, w)


def parse_tree_spec(spec):
    """SpecTree for a static tree, DynamicTreeSpec for "dynamic:N:D[:W]"."""
    if isinstance(spec, str) and spec.strip().startswith("dynamic"):
        return DynamicTreeSpec.parse(spec.strip())
    return SpecTree.parse(spec)


def tree_from_config(vllm_config: "VllmConfig") -> SpecTree | DynamicTreeSpec | None:
    """Read the tree configured for this engine, including during model construction."""
    config = vllm_config.speculative_config
    if config is None or not config.speculative_token_tree:
        return None
    return parse_tree_spec(config.speculative_token_tree)


@dataclass
class TreeTopology:
    """Store int32 topology tensors for each request in the verify batch.

    Before the target forward, the runner gathers per-request rows in verify-batch
    order. The target forward reads those same buffers during graph replay.
    """

    num_nodes: int
    max_depth: int
    max_children: int
    parent: "torch.Tensor"  # [R, V], root -1
    depth: "torch.Tensor"  # [R, V]
    anc: "torch.Tensor"  # [R, V, D + 1], -1 below the node
    children: "torch.Tensor"  # [R, V, C], -1 padded, most probable first

    @classmethod
    def empty(
        cls, rows: int, num_nodes: int, max_depth: int, max_children: int, device
    ) -> "TreeTopology":
        import torch

        i32 = dict(dtype=torch.int32, device=device)
        return cls(
            num_nodes,
            max_depth,
            max_children,
            torch.full((rows, num_nodes), -1, **i32),
            torch.zeros((rows, num_nodes), **i32),
            torch.full((rows, num_nodes, max_depth + 1), -1, **i32),
            torch.full((rows, num_nodes, max(1, max_children)), -1, **i32),
        )

    def fill_static(self, tree: SpecTree) -> None:
        t = tree.tensors(self.parent.device)
        self.parent.copy_(t["parent"].expand_as(self.parent))
        self.depth.copy_(t["depth"].expand_as(self.depth))
        d = t["ancestor_at_depth"].shape[1]
        self.anc[:, :, :d].copy_(
            t["ancestor_at_depth"].expand(self.anc.shape[0], -1, -1)
        )
        c = t["children"].shape[1]
        self.children[:, :, :c].copy_(
            t["children"].expand(self.children.shape[0], -1, -1)
        )


_verify_batch: ContextVar[
    tuple[SpecTree | DynamicTreeSpec, TreeTopology | None] | None
] = ContextVar("vllm_tree_verify_batch", default=None)


@contextmanager
def verify_scope(
    tree: SpecTree | DynamicTreeSpec | None, topology: TreeTopology | None = None
) -> Iterator[None]:
    """Make this target forward's tree visible to its layers and restore its caller."""
    batch = (tree, topology) if tree is not None and not tree.is_chain else None
    token = _verify_batch.set(batch)
    try:
        yield
    finally:
        _verify_batch.reset(token)


def verify_tree() -> SpecTree | DynamicTreeSpec | None:
    batch = _verify_batch.get()
    return batch[0] if batch is not None else None


def batch_topology() -> TreeTopology | None:
    batch = _verify_batch.get()
    return batch[1] if batch is not None else None


def select_dynamic_tree(
    tok, lp, par, dep, rnk, n_sel: int, depth_max: int, k: int, num_child_cols: int
):
    """Select an ancestor-closed tree in depth-first order.

    Take the N most probable candidates, visiting the more probable child first.
    Candidates per row [B, M]: token, cumulative
    log-probability (-inf = unused), parent candidate slot (-1 = child of the root;
    parents come before children in slot order), depth (1..D) and rank among its
    siblings (0..k-1). A child scores strictly below its parent (minus 1e-6 per depth),
    so the top-N set is ancestor-closed. Returns tokens [B, N] in node order and the
    topology parent / depth [B, N+1], anc [B, N+1, D+1], children [B, N+1,
    num_child_cols] (int64, -1 = none). Device ops only.
    """
    import torch

    b, m = tok.shape
    dev = tok.device
    v = n_sel + 1
    rows_b = torch.arange(b, device=dev)
    score = lp - 1e-6 * dep.float()
    chosen = score.topk(n_sel, dim=-1).indices
    key = torch.zeros(b, m, dtype=torch.int64, device=dev)
    for d in range(1, depth_max + 1):
        lv = dep == d
        pkey = torch.where(
            par >= 0, key.gather(1, par.clamp(min=0)), torch.zeros_like(key)
        )
        key = torch.where(lv, pkey + (rnk + 1) * (k + 1) ** (depth_max - d), key)
    order = key.gather(1, chosen).argsort(dim=-1)
    chosen = chosen.gather(1, order)
    node_of = torch.full((b, m), -1, dtype=torch.int64, device=dev)
    node_of.scatter_(
        1, chosen, torch.arange(1, v, device=dev).expand(b, -1).contiguous()
    )
    cpar = par.gather(1, chosen)
    parent = torch.cat(
        [
            torch.full((b, 1), -1, dtype=torch.int64, device=dev),
            torch.where(
                cpar >= 0, node_of.gather(1, cpar.clamp(min=0)), torch.zeros_like(cpar)
            ),
        ],
        1,
    )
    depth = torch.cat(
        [torch.zeros(b, 1, dtype=torch.int64, device=dev), dep.gather(1, chosen)], 1
    )
    anc = torch.full((b, v, depth_max + 1), -1, dtype=torch.int64, device=dev)
    anc[:, 0, 0] = 0
    children = torch.full((b, v, num_child_cols), -1, dtype=torch.int64, device=dev)
    count = torch.zeros(b, v, dtype=torch.int64, device=dev)
    for n in range(1, v):
        pn = parent[:, n]
        anc[:, n] = anc[rows_b, pn]
        anc[rows_b, n, depth[:, n]] = n
        slot = count[rows_b, pn]
        children[rows_b, pn, slot] = n
        count[rows_b, pn] += 1
    return tok.gather(1, chosen), parent, depth, anc, children
