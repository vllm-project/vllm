# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The waiting queue as a radix tree of block hashes, for the PEEK policies.

`peek-lpm` ranks by the cached prefix the tree's walk gives; `peek` also reads
the tree's shared-prefix clusters and interleaves a fairness lane
(`PendingTree.cluster_order`).

Backed by the optional `peek-kv` package (`pip install vllm[peek]`). Each
waiting request is a path of its prompt's block hashes, so requests that share
a prefix share a path, and one walk of the tree against the prefix cache checks
each shared block once instead of once per request. Block hashes already cover
everything that keys the cache (multimodal inputs, LoRA, cache salt), so the
tree's shared prefixes are exactly the cache's.
Reference: PEEK (Xie et al., 2026), https://arxiv.org/abs/2607.02525
"""

from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from vllm.distributed.kv_events import (
    MEDIUM_CPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    ExternalBlockHash,
    KVCacheEvent,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    hash_block_tokens,
    make_block_hash_with_group_id,
)
from vllm.v1.request import Request

try:
    from peek_kv._core import PendingTree as _PendingTree
except ImportError:  # pragma: no cover - peek-kv is an optional extra
    _PendingTree = None

# peek: shortest shared prefix, in tokens, that forms a cluster (so a short
# chat template forms none); a request with more cached tokens is warm.
CLUSTER_MIN_TOKENS = 32
# peek: initial share of the order given to the fairness lane; peek-kv's
# dynamic lane keeps it in [0.15, 0.6].
INITIAL_FAIRNESS_SHARE = 0.3
# peek: wait, in seconds, of the oldest request outside any cluster at which
# the fairness lane's age pressure saturates.
AGE_BUDGET_S = 2.0


class PendingTree:
    """Waiting requests' block hashes as a radix tree, synced by diffing.

    Diffing membership covers every way a request joins or leaves the waiting
    queue (arrival, admission, abort, preemption) without hooking any of them.
    """

    def __init__(self, policy: str) -> None:
        if _PendingTree is None:
            raise ImportError(
                f"--scheduling-policy {policy} requires the 'peek-kv' package; "
                "install it with `pip install vllm[peek]`."
            )
        # peek's cluster order needs clpm_order's min_cluster_depth (peek-kv
        # 0.3.0); fail at startup, not on the first reorder.
        if policy == "peek" and "min_cluster_depth" not in (
            getattr(_PendingTree.clpm_order, "__text_signature__", None) or ""
        ):
            raise ImportError(
                "--scheduling-policy peek requires peek-kv>=0.3.0; upgrade "
                "it with `pip install -U vllm[peek]`."
            )
        self.tree = _PendingTree()
        # The tree's tokens are 32-bit ids: each held block hash is interned
        # with a reference count, and freed ids are reused.
        self._block_id: dict[BlockHash, int] = {}
        self._block_hash: list[BlockHash | None] = []
        # Each block id's cache key in KV cache group 0, built when the walk
        # first reaches the block (most blocks of a long, uncached prompt never
        # are), then kept.
        self._cache_key: list[BlockHashWithGroupId | None] = []
        self._refs: list[int] = []
        self._free: list[int] = []
        # request_id -> (tree id, path of block ids, request).
        self._held: dict[str, tuple[int, list[int], Request]] = {}
        self._next_id = 0

    def sync(self, requests: Sequence[Request]) -> None:
        """Make the tree hold exactly `requests`."""
        held = self._held
        # Keyed by object too, so a request id reused since the last sync does
        # not keep the old prompt.
        current = {r.request_id: r for r in requests}
        gone = [rid for rid, (_, _, r) in held.items() if current.get(rid) is not r]
        for request_id in gone:
            tree_id, path, _ = held.pop(request_id)
            self.tree.discard(tree_id)
            self._release(path)
        if gone and not held:
            # Nothing held: drop the intern tables, which otherwise stay at
            # their peak size.
            self._block_id.clear()
            self._block_hash.clear()
            self._cache_key.clear()
            self._refs.clear()
            self._free.clear()
        for request in requests:
            if request.request_id not in held:
                path = self._intern(request.block_hashes)
                tree_id = self._next_id
                self._next_id += 1
                self.tree.insert(tree_id, path)
                held[request.request_id] = (tree_id, path, request)

    def __len__(self) -> int:
        return len(self._held)

    def cached_blocks(self, block_pool: BlockPool) -> dict[int, int]:
        """Each held request's leading cached blocks, by tree id, from one walk
        of the tree against the cache of KV cache group 0."""
        get_one_block = block_pool.cached_block_hash_to_block.get_one_block
        block_hash = self._block_hash
        cache_key = self._cache_key

        def step(cursor: None, edge: list[int]) -> tuple[int, None]:
            matched = 0
            for block_id in edge:
                key = cache_key[block_id]
                if key is None:
                    key = cache_key[block_id] = make_block_hash_with_group_id(
                        block_hash[block_id],  # type: ignore[arg-type]
                        0,
                    )
                if get_one_block(key) is None:
                    break
                matched += 1
            return matched, None

        return self.tree.compute_main_hits_stepwise(step, None)

    def tier_blocks(self, mirror: "TierMirror") -> dict[int, int]:
        """Each held request's leading blocks on a connector tier, by tree id,
        from one walk of the tree against `mirror`: whole chunks only."""
        cb = mirror.chunk_blocks
        hits = self.tree.compute_main_hits_stepwise(mirror.step(self._block_hash), 0)
        return {tree_id: hit - hit % cb for tree_id, hit in hits.items()}

    def cluster_order(
        self,
        requests: Sequence[Request],
        cached_blocks: Sequence[int],
        block_size: int,
        now: float,
        fairness_share: float,
    ) -> tuple[list[int], float] | None:
        """PEEK's cluster order of `requests` (indices into it), and the next
        fairness share; None if peek-kv returns no usable order.

        Two lanes, interleaved by stride so `fairness_share` of the order comes
        from the second. Cluster lane: warm requests (cached past
        `CLUSTER_MIN_TOKENS`) ahead of cold ones; within each, requests
        sharing the deepest prefix of at least `CLUSTER_MIN_TOKENS` with other
        waiting requests form a cluster, contiguous in this lane, larger and
        deeper clusters first. Fairness lane: oldest first, warm ahead of
        cold. The next share is peek-kv's dynamic lane: more when many
        requests are outside any cluster or the oldest of them has waited
        long.
        """
        held = self._held
        out = self.tree.clpm_order(
            rids=[held[r.request_id][0] for r in requests],
            main_hits=list(cached_blocks),
            tok_lens=[len(held[r.request_id][1]) for r in requests],
            arrival=[r.arrival_time for r in requests],
            has_arrival=True,
            now=now,
            check_threshold=CLUSTER_MIN_TOKENS // block_size,
            # No in-batch dedup: vLLM caches a request's blocks when it is
            # scheduled, so requests sharing a cold prefix already reuse it
            # once the first is admitted, even within the same step.
            deprioritize_threshold=-1,
            age_alpha=0.0,
            big_lane_share=1.0 - fairness_share,
            group_major=True,
            dynamic_lane=True,
            slo_budget_s=AGE_BUDGET_S,
            prev_b=fairness_share,
            min_cluster_depth=-(-CLUSTER_MIN_TOKENS // block_size),
        )
        if out is None or out[2] is None:
            return None
        order, _, lane = out
        if sorted(order) != list(range(len(requests))):
            return None
        # lane[5]: the fairness share smoothed for the next step.
        return order, lane[5]

    def tree_id(self, request: Request) -> int:
        return self._held[request.request_id][0]

    def tree_ids(self, requests: Sequence[Request]) -> list[int]:
        held = self._held
        return [held[r.request_id][0] for r in requests]

    def _intern(self, block_hashes: list[BlockHash]) -> list[int]:
        """Block ids for a prompt's block hashes, each with one more reference."""
        block_id_of = self._block_id
        refs = self._refs
        path: list[int] = []
        for i, block_hash in enumerate(block_hashes):
            block_id = block_id_of.get(block_hash)
            if block_id is None:
                # Hashes chain, so once a block is new to the tree every later
                # block of the prompt is too: allocate the rest in bulk.
                path += self._allocate(block_hashes[i:])
                break
            refs[block_id] += 1
            path.append(block_id)
        return path

    def _allocate(self, block_hashes: list[BlockHash]) -> list[int]:
        """New block ids, one reference each, reusing freed ids first."""
        free = self._free
        num_reused = min(len(block_hashes), len(free))
        block_ids = free[len(free) - num_reused :]
        del free[len(free) - num_reused :]
        for block_id, block_hash in zip(block_ids, block_hashes):
            self._block_hash[block_id] = block_hash
            self._refs[block_id] = 1
        rest = block_hashes[num_reused:]
        first = len(self._block_hash)
        self._block_hash += rest
        self._cache_key += [None] * len(rest)
        self._refs += [1] * len(rest)
        block_ids += range(first, first + len(rest))
        self._block_id.update(zip(block_hashes, block_ids))
        return block_ids

    def _release(self, path: list[int]) -> None:
        refs = self._refs
        # A block's requests include all of its successors', so references
        # never rise along a path and the blocks this frees are its tail.
        end = len(path)
        while end and refs[path[end - 1]] == 1:
            end -= 1
        for block_id in path[:end]:
            refs[block_id] -= 1
        block_hash = self._block_hash
        cache_key = self._cache_key
        block_id_of = self._block_id
        for block_id in path[end:]:
            del block_id_of[block_hash[block_id]]  # type: ignore[arg-type]
            block_hash[block_id] = None
            cache_key[block_id] = None
            refs[block_id] = 0
        self._free += path[end:]


class TierMirror:
    """Which prefixes a KV connector holds on its CPU tier (for example
    LMCache's), mirrored from the connector's KV events.

    A connector that publishes `BlockStored` / `BlockRemoved` events for its
    own medium reports each stored entry's tokens and parent: LMCache's
    `LMCacheMPConnector` one entry per LMCache chunk (the `lmcache`
    package's connector; vLLM's builtin one publishes no events), vLLM's native
    `OffloadingConnector` (with `self_describing_kv_events`) and
    `SimpleCPUOffloadConnector` one per vLLM block. Chaining vLLM's own block
    hashes over those tokens gives the vLLM block hash at each entry's end, so
    whether a waiting request's prefix is on the tier is a lookup of its own
    block hashes, with no call to the connector. Hits are counted in whole
    chunks of the connector's load grid: the entry size, unless the connector
    loads in larger chunks (`chunk_blocks`).

    A request's tier hit runs from the end of its GPU hit (the connector loads
    only what the GPU cache lacks) through whole chunks held on the tier, up to
    the first that is not. Data the connector must first fetch from a further
    tier (disk, remote) counts once it has reached the CPU tier, as it does
    when the connector serves it. Only the CPU medium counts: a hit on a
    slower tier is not as cheap as a GPU hit.

    The mirror affects ranking only, never what is loaded. It under-counts:
    requests with extra hash keys (cache salt, multimodal inputs, prompt
    embeddings) never match; partial chunks are not mirrored; a chunk whose
    parent was never announced (stored after a GPU-covered prefix, or before
    a restart) stays unplaced. It can over-count: the events carry no cache
    salt or request tag, so a chunk stored for a salted or tagged request
    counts for a plain one with the same tokens; a chunk announced without
    its parent mid-sequence is taken as a prompt's first; and a request whose
    connector lookup was already answered is ranked by the tier as it is now.
    """

    # Ends of chunks no longer held, kept so their children still chain.
    MAX_GONE = 1 << 16
    # Chunks stored before their parent was seen, awaiting it.
    MAX_ORPHANS = 1 << 12

    def __init__(
        self,
        block_size: int,
        hash_fn: Callable[[Any], bytes],
        chunk_blocks: int = 0,
    ) -> None:
        self.block_size = block_size
        self.hash_fn = hash_fn
        # Tokens per stored entry; one size, so entry ends stay on one grid.
        self._entry_size = 0
        # Held chunks: vLLM block hash at the chunk's end, and how many
        # announcements hold it (one per announcement, defensively).
        self._end: dict[ExternalBlockHash, BlockHash] = {}
        self._stores: dict[ExternalBlockHash, int] = {}
        # Chunk ends held, with how many held chunks end there.
        self._held: dict[BlockHash, int] = {}
        self._gone: OrderedDict[ExternalBlockHash, BlockHash] = OrderedDict()
        # Orphan chunk -> (parent chunk, tokens); parent -> orphan children.
        self._orphans: dict[ExternalBlockHash, tuple[ExternalBlockHash, list[int]]]
        self._orphans = {}
        self._children: dict[ExternalBlockHash, set[ExternalBlockHash]] = {}
        # vLLM blocks per chunk the connector loads: a hit counts whole
        # chunks. Given, or else the entry size, learned from the first one.
        self._fixed_chunk_blocks = chunk_blocks
        self.chunk_blocks = chunk_blocks

    def __bool__(self) -> bool:
        return bool(self._held)

    def apply(self, events: Iterable[KVCacheEvent]) -> None:
        """Apply a connector's KV events in order; events for other media
        than the CPU tier are skipped."""
        for event in events:
            if isinstance(event, AllBlocksCleared):
                self.clear()
            elif getattr(event, "medium", None) != MEDIUM_CPU:
                continue
            elif isinstance(event, BlockStored):
                self._store(event)
            elif isinstance(event, BlockRemoved):
                for chunk_hash in event.block_hashes:
                    self._remove(chunk_hash)

    def clear(self) -> None:
        """Forget every chunk held, as when the connector's tier is reset;
        their ends are kept so chunks stored again still chain."""
        for chunk_hash, end in self._end.items():
            self._forget(chunk_hash, end)
        self._end.clear()
        self._stores.clear()
        self._held.clear()
        self._orphans.clear()
        self._children.clear()

    def _store(self, event: BlockStored) -> None:
        size = event.block_size
        bs = self.block_size
        # Chunks keyed by extra inputs (LoRA, multimodal) are not hashed
        # here, so their prefixes never match a request's hashes.
        if not size or size % bs:
            return
        if event.lora_name is not None or event.lora_id is not None:
            return
        if any(getattr(event, "extra_keys", None) or ()):
            return
        if self._entry_size and size != self._entry_size:
            return
        if self._fixed_chunk_blocks % (size // bs):
            return  # entries must tile the connector's chunks
        tokens = event.token_ids
        if len(tokens) != len(event.block_hashes) * size:
            return  # only whole entries are mirrored, each with its tokens
        self._entry_size = size
        if not self._fixed_chunk_blocks:
            self.chunk_blocks = size // bs
        parent = event.parent_block_hash
        for i, chunk_hash in enumerate(event.block_hashes):
            self._place(chunk_hash, parent, tokens[i * size : (i + 1) * size])
            parent = chunk_hash

    def _place(
        self,
        chunk_hash: ExternalBlockHash,
        parent: ExternalBlockHash | None,
        chunk: list[int],
    ) -> None:
        """Hold a chunk, or keep it as an orphan until its parent is seen;
        then place the orphans waiting on it."""
        todo = [(chunk_hash, parent, chunk)]
        while todo:
            chunk_hash, parent, chunk = todo.pop()
            if parent is None:
                end = None
            else:
                end = self._end.get(parent)
                if end is None:
                    end = self._gone.get(parent)
                if end is None:
                    self._orphan(chunk_hash, parent, chunk)
                    continue
            bs = self.block_size
            for j in range(0, len(chunk), bs):
                end = hash_block_tokens(self.hash_fn, end, chunk[j : j + bs])
            assert end is not None
            self._drop_orphan(chunk_hash)  # placed now, under a known parent
            self._hold(chunk_hash, end)
            for child in self._children.pop(chunk_hash, ()):
                todo.append((child, chunk_hash, self._orphans.pop(child)[1]))

    def _orphan(
        self,
        chunk_hash: ExternalBlockHash,
        parent: ExternalBlockHash,
        chunk: list[int],
    ) -> None:
        orphans = self._orphans
        self._drop_orphan(chunk_hash)  # announced again: now the newest
        if len(orphans) >= self.MAX_ORPHANS:
            self._drop_orphan(next(iter(orphans)))  # the oldest
        orphans[chunk_hash] = (parent, chunk)
        self._children.setdefault(parent, set()).add(chunk_hash)

    def _drop_orphan(self, chunk_hash: ExternalBlockHash) -> bool:
        """Forget an orphan chunk, if it is one, and its parent's index entry."""
        entry = self._orphans.pop(chunk_hash, None)
        if entry is None:
            return False
        siblings = self._children[entry[0]]
        siblings.discard(chunk_hash)
        if not siblings:
            del self._children[entry[0]]
        return True

    def _hold(self, chunk_hash: ExternalBlockHash, end: BlockHash) -> None:
        if chunk_hash in self._end:
            # Announced again: one more store of the chunk, at the end first
            # seen.
            self._stores[chunk_hash] += 1
            return
        self._gone.pop(chunk_hash, None)
        self._end[chunk_hash] = end
        self._stores[chunk_hash] = 1
        self._held[end] = self._held.get(end, 0) + 1

    def _remove(self, chunk_hash: ExternalBlockHash) -> None:
        if self._drop_orphan(chunk_hash):
            return
        stores = self._stores.get(chunk_hash)
        if stores is None:
            return
        if stores > 1:
            self._stores[chunk_hash] = stores - 1
            return
        del self._stores[chunk_hash]
        end = self._end.pop(chunk_hash)
        count = self._held[end] - 1
        if count:
            self._held[end] = count
        else:
            del self._held[end]
        self._forget(chunk_hash, end)

    def _forget(self, chunk_hash: ExternalBlockHash, end: BlockHash) -> None:
        gone = self._gone
        gone[chunk_hash] = end
        gone.move_to_end(chunk_hash)
        if len(gone) > self.MAX_GONE:
            gone.popitem(last=False)

    def hit_blocks(self, block_hashes: Sequence[BlockHash], start: int = 0) -> int:
        """A request's leading blocks through whole chunks held on the tier,
        from `start` (a chunk boundary, covered by the GPU cache)."""
        held = self._held
        cb = self.chunk_blocks
        if not held or not cb:
            return start
        hit = start
        for k in range(start + cb - 1, len(block_hashes), cb):
            if block_hashes[k] not in held:
                break
            hit = k + 1
        return hit

    def step(
        self, block_hash: list[BlockHash | None]
    ) -> Callable[[int, list[int]], tuple[int, int]]:
        """A step for `PendingTree.tier_blocks`' walk from the first block:
        the cursor is the depth, and an edge matches up to the first chunk end
        not held; `tier_blocks` rounds the depth down to whole chunks."""
        held = self._held
        cb = self.chunk_blocks

        def step(depth: int, edge: list[int]) -> tuple[int, int]:
            for k in range(cb - 1 - depth % cb, len(edge), cb):
                if block_hash[edge[k]] not in held:
                    return k, depth + k
            return len(edge), depth + len(edge)

        return step
