# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hierarchical Mooncake Store lookup (opt-in `VLLM_K31_LOOKUP_HIER=1`).

With fine-grained prefix matching (hash unit < store chunk) the one-round probe
asks for one key per hash unit per group per rank namespace, so unit 64 sends
8x the keys of unit 512. This probes in up to four small rounds instead:

1. every group's chunk-end keys (all namespaces) -> bound U of any hit (the
   first absent full-attention chunk end minus one unit);
2. one sentinel key (first Mamba group, first namespace) per unit <= U, plus
   every full-attention unit of its frontier chunk (all namespaces);
3. every group's keys at the units where the sentinel is present;
4. (rare) the full-attention units in (L, chunk end] of a hit L below the
   frontier whose own key is absent (the tail-key scan of
   `_tail_key_boundaries`).

Why the hit is the one-round probe's on any store state: the hybrid
coordinator returns the largest L every manager accepts. Full attention
accepts L only if every chunk-end key below L is present (page-gated) and a
key at L or the first one past it in its chunk is; Mamba only if every Mamba
group's state at exactly L is; the drafter window only if its chunk keys from
its first read page and its key at L (or no key, below its first read) are.
So L <= U and L is a position where the sentinel is present; every key such
an L reads is probed. Only the older-tail GC list can miss "orphan" tails (a
non-sentinel group's tail whose sentinel key is gone); those fall to the
store's eviction. Any case it does not decide falls back to one round.

`VLLM_K31_LOOKUP_HIER_SHADOW=<frac>`: also run the one-round probe on that
share of lookups and count disagreements (diagnostic; costs one full probe per
sampled lookup). Same hits, bit-exact KV: scheduling/RPC volume only.
"""

import os
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    PoolKey,
)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import BlockHash

logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_K31_LOOKUP_HIER", "0") == "1"
try:
    SHADOW = float(os.environ.get("VLLM_K31_LOOKUP_HIER_SHADOW", "0") or 0)
except ValueError:
    SHADOW = 0.0
_LOG_S = 60.0


class ProbeError(Exception):
    """A store existence RPC of the hierarchical lookup failed."""


class HierStats:
    """Counters of the hierarchical lookup (one log line per 60 s)."""

    FIELDS = (
        "lookups",
        "keys",
        "one_round_keys",
        "rounds",
        "candidates",
        "probe_s",
        "fallback",
        "internal",
        "errors",
        "shadow",
        "shadow_hit_mismatch",
        "shadow_hit_tokens_lost",
        "shadow_older_missing",
        "shadow_older_extra",
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.c: dict[str, float] = dict.fromkeys(self.FIELDS, 0)
        self.max_probe_s = 0.0
        self.mismatch_logged = 0
        self._n_sample = 0
        self._next_log = time.monotonic() + _LOG_S

    def add(self, **kw: float) -> int:
        """Add counters; returns the updated value of the first one."""
        with self._lock:
            first = None
            for k, v in kw.items():
                self.c[k] += v
                if first is None:
                    first = self.c[k]
            if "probe_s" in kw:
                self.max_probe_s = max(self.max_probe_s, kw["probe_s"])
            return int(first or 0)

    def sample(self, frac: float) -> bool:
        """Deterministic 1-in-round(1/frac) sampling."""
        with self._lock:
            self._n_sample += 1
            return self._n_sample % max(1, round(1.0 / frac)) == 0

    def maybe_log(self) -> None:
        now = time.monotonic()
        if now < self._next_log:
            return
        with self._lock:
            if now < self._next_log:
                return
            self._next_log = now + _LOG_S
            c = dict(self.c)
            max_ms = self.max_probe_s * 1e3
        n = max(c["lookups"], 1)
        logger.info(
            "k31 hierarchical store lookup (cumulative): lookups %d, keys %d "
            "(one-round equivalent %d, x%.3f), rounds/lookup %.2f, sentinel "
            "candidates/lookup %.2f, probe ms mean %.2f max %.1f, fallbacks %d "
            "(internal %d), rpc errors %d, shadow %d (hit mismatch %d, hit "
            "tokens lost %d, older tails missing %d / extra %d)",
            c["lookups"],
            c["keys"],
            c["one_round_keys"],
            c["keys"] / max(c["one_round_keys"], 1),
            c["rounds"] / n,
            c["candidates"] / n,
            c["probe_s"] * 1e3 / n,
            max_ms,
            c["fallback"],
            c["internal"],
            c["errors"],
            c["shadow"],
            c["shadow_hit_mismatch"],
            c["shadow_hit_tokens_lost"],
            c["shadow_older_missing"],
            c["shadow_older_extra"],
        )


def build_plan(worker: Any) -> dict | None:
    """Group roles for the hierarchical probe, or None (one-round probe).

    Covered: plain full attention, Mamba and the DFlash/DSpark drafter window,
    with no hash lookahead, at least one full-attention group and one Mamba
    group that has store keys.
    """
    plan = getattr(worker, "_k31_hier_plan_cache", False)
    if plan is not False:
        return plan
    plan = None
    reason = ""
    try:
        from vllm.v1.core.single_type_kv_cache_manager import (
            DFlashSlidingWindowManager,
            FullAttentionManager,
            MambaManager,
        )

        coord = worker.coord
        groups = worker._kv_cache_groups
        if coord.num_hash_lookahead_tokens:
            reason = "hash lookahead"
        elif len(coord.kv_cache_groups) != len(groups) or not all(
            g.prefix_cacheable for g in groups
        ):
            reason = "coordinator groups do not index like the worker's"
        else:
            fa: list[int] = []
            mamba: list[int] = []
            swa: list[int] = []
            for group in coord.attention_groups:
                cls = group.manager_cls
                if cls is FullAttentionManager:
                    fa.extend(group.group_ids)
                elif cls is MambaManager:
                    mamba.extend(group.group_ids)
                elif cls is DFlashSlidingWindowManager:
                    swa.extend(group.group_ids)
                else:
                    reason = f"unsupported manager {cls.__name__}"
                    break
            else:
                sentinel = next(
                    (g for g in sorted(mamba) if worker._lookup_key_prefixes[g]),
                    None,
                )
                if not fa:
                    reason = "no full-attention group"
                elif sentinel is None:
                    reason = "no Mamba group with store keys"
                else:
                    plan = {
                        "fa": sorted(fa),
                        "mamba": sorted(mamba),
                        "swa": sorted(swa),
                        "sentinel": sentinel,
                    }
    except Exception as e:  # noqa: BLE001
        reason = f"plan error: {e!r}"
        plan = None
    if plan is not None:
        logger.info(
            "k31 hierarchical store lookup ON: fa=%s mamba=%s swa=%s "
            "sentinel=group %d prefix 0; keys/unit per group %s; hash unit %d, "
            "chunks %s",
            plan["fa"],
            plan["mamba"],
            plan["swa"],
            plan["sentinel"],
            [len(p) for p in worker._lookup_key_prefixes],
            worker.hash_block_size,
            [db.chunk_size for db in worker.token_dbs],
        )
    else:
        logger.info("k31 hierarchical store lookup OFF (one round): %s", reason)
    worker._k31_hier_plan_cache = plan
    return plan


def _ranges(
    worker: Any, num_tokens: int, token_len: int, block_hashes: Sequence[BlockHash]
) -> dict[int, tuple[int, int]]:
    """Per group, the one-round probe's unit range `[first, end)`."""
    H = worker.hash_block_size
    max_units = min(token_len, len(block_hashes) * H) // H
    start_blocks = worker.coord.lookup_start_blocks(num_tokens)
    ranges: dict[int, tuple[int, int]] = {}
    for g_idx in range(len(worker.token_dbs)):
        group = worker._kv_cache_groups[g_idx]
        if not group.prefix_cacheable:
            continue
        # The one-round probe skips units whose block is below the group's
        # first read block (DFlash/DSpark drafter window).
        first_unit = -(-start_blocks[g_idx] * group.block_size // H)
        if first_unit < max_units:
            ranges[g_idx] = (first_unit, max_units)
    return ranges


def _exists(
    worker: Any,
    plan: dict,
    num_tokens: int,
    token_len: int,
    block_hashes: Sequence[BlockHash],
    exists_fn: Callable[[list[str]], list[int]],
    stats: dict,
) -> tuple[set[tuple[int, bytes]], list[tuple[int, int]]] | None:
    """`(exists_set, present_tails)` of the one-round probe from rounds 1-3;
    None when the one-round probe would have no keys."""
    H = worker.hash_block_size
    ranges = _ranges(worker, num_tokens, token_len, block_hashes)
    prefixes = worker._lookup_key_prefixes
    if not any(prefixes[g] for g in ranges):
        return None
    chunk = {g: worker.token_dbs[g].chunk_size for g in ranges}
    known: dict[tuple[int, int], bool] = {}
    stats["known"] = known

    def probe(
        pairs: list[tuple[int, int]],
        first_only: bool = False,
        full_pairs: Sequence[tuple[int, int]] = (),
    ) -> None:
        items = [(pr, first_only) for pr in pairs] + [(pr, False) for pr in full_pairs]
        if not items:
            return
        keys: list[str] = []
        counts: list[int] = []
        for (g, end), fo in items:
            hash_hex = block_hashes[end // H - 1].hex()
            ps = prefixes[g][:1] if fo else prefixes[g]
            keys.extend(PoolKey.build_key_string(p, hash_hex) for p in ps)
            counts.append(len(ps))
        res: Sequence[int] = ()
        if keys:
            res = _probe_keys(exists_fn, keys, stats)
        pos = 0
        for (pair, _), cnt in zip(items, counts):
            known[pair] = all(res[pos + j] == 1 for j in range(cnt))
            pos += cnt

    def chunk_ends(g: int, lo_unit: int, hi_end: int) -> range:
        c = chunk[g]
        return range((lo_unit * H) // c * c + c, hi_end + 1, c)

    # Round 1: every group's chunk ends over its whole range.
    probe(
        [(g, e) for g, (lo, hi) in ranges.items() for e in chunk_ends(g, lo, hi * H)]
    )
    bound = max(hi for _, hi in ranges.values()) * H
    # Full attention's frontier chunk: the coordinator takes full attention's
    # hit once (its largest present key, page-gated) and truncates it to the
    # converged L, so L may sit below that key inside one chunk and load the
    # first present key in (L, chunk end]. Read every non-chunk-end unit of
    # the chunk ending at the first absent chunk end (or past the last one)
    # with round 2; a hit in an earlier chunk reads them in round 4.
    frontier: list[tuple[int, int]] = []
    for g in plan["fa"]:
        if g not in ranges:
            continue
        lo, hi = ranges[g]
        top = hi * H
        for e in chunk_ends(g, lo, hi * H):
            if not known[(g, e)]:
                bound = min(bound, e - H)
                top = e - H
                break
        base = max(top // chunk[g] * chunk[g], lo * H)
        frontier.extend(
            (g, e)
            for e in range(base + H, top + 1, H)
            if e % chunk[g] and (g, e) not in known
        )
    # Round 2: the sentinel at every non-chunk-end unit <= bound.
    s = plan["sentinel"]
    sentinel_pairs: list[tuple[int, int]] = []
    if s in ranges:
        lo, hi = ranges[s]
        sentinel_pairs = [
            (s, e)
            for e in range((lo + 1) * H, min(hi * H, bound) + 1, H)
            if e % chunk[s]
        ]
    probe(sentinel_pairs, first_only=True, full_pairs=frontier)
    candidates = [e for _, e in sentinel_pairs if known[(s, e)]]
    stats["candidates"] += len(candidates)
    # Round 3: every group at each sentinel position.
    full_sentinel = len(prefixes[s]) <= 1
    third: list[tuple[int, int]] = []
    for e in candidates:
        for g, (lo, hi) in ranges.items():
            if not lo * H < e <= hi * H:
                continue
            if (g, e) in known and not (g == s and not full_sentinel):
                continue
            third.append((g, e))
    probe(third)

    # The one-round probe's page gating over the probed keys (an unprobed key
    # is absent: it is neither a chunk end nor read by any accepted hit).
    groups = worker._kv_cache_groups
    exists_set: set[tuple[int, bytes]] = set()
    present_tails: list[tuple[int, int]] = []
    previous_page = None
    preceding_chunks_present = True
    for g_idx, end_token in sorted(known):
        page = (g_idx, (end_token - 1) // groups[g_idx].block_size)
        if page != previous_page:
            preceding_chunks_present = True
            previous_page = page
        present = known[(g_idx, end_token)]
        if preceding_chunks_present and present:
            exists_set.add((g_idx, bytes(block_hashes[end_token // H - 1])))
        if end_token % chunk[g_idx] == 0:
            preceding_chunks_present &= present
        elif present and worker._keep_loaded_tail:
            present_tails.append((g_idx, end_token))
    stats["one_round_keys"] += sum(
        (hi - lo) * len(prefixes[g]) for g, (lo, hi) in ranges.items()
    )
    return exists_set, present_tails


def _probe_keys(
    exists_fn: Callable[[list[str]], list[int]], keys: list[str], stats: dict
) -> Sequence[int]:
    stats["keys"] += len(keys)
    try:
        res = exists_fn(keys)
    except Exception as e:
        raise ProbeError(e) from e
    stats["rounds"] += 1
    if len(res) != len(keys) or any(v < 0 for v in res):
        raise ProbeError(
            RuntimeError(f"{sum(v < 0 for v in res)} failed of {len(keys)} keys")
        )
    return res


def _tail_round(
    worker: Any,
    plan: dict,
    block_hashes: Sequence[BlockHash],
    exists_set: set[tuple[int, bytes]],
    present_tails: list[tuple[int, int]],
    exists_fn: Callable[[list[str]], list[int]],
    stats: dict,
    hit_length: int,
    masks: tuple[list[bool], ...],
) -> bool:
    """Round 4 (rare): a full-attention hit L in a chunk below the frontier
    whose key at L is absent loads the first present key in (L, chunk end].
    Read that group's units there; every chunk end below them is present, so
    a present key is loadable. Returns whether keys were read."""
    H = worker.hash_block_size
    boundary = bytes(block_hashes[hit_length // H - 1])
    known = stats.setdefault("known", {})
    pairs: list[tuple[int, int]] = []
    for g in plan["fa"]:
        mask = masks[g] if g < len(masks) else None
        if not mask or not mask[-1] or (g, boundary) in exists_set:
            continue
        c = worker.token_dbs[g].chunk_size
        end = min(-(-hit_length // c) * c, len(block_hashes) * H)
        pairs.extend(
            (g, e) for e in range(hit_length + H, end + 1, H) if (g, e) not in known
        )
    if not pairs:
        return False
    prefixes = worker._lookup_key_prefixes
    keys: list[str] = []
    for g, e in pairs:
        hh = block_hashes[e // H - 1].hex()
        keys.extend(PoolKey.build_key_string(p, hh) for p in prefixes[g])
    res = _probe_keys(exists_fn, keys, stats)
    pos = 0
    for g, e in pairs:
        cnt = len(prefixes[g])
        known[(g, e)] = all(res[pos + j] == 1 for j in range(cnt))
        if known[(g, e)]:
            exists_set.add((g, bytes(block_hashes[e // H - 1])))
            if worker._keep_loaded_tail:
                present_tails.append((g, e))
        pos += cnt
    return True


_NOT_DECIDED = object()


def lookup(
    worker: Any,
    plan: dict,
    num_tokens: int,
    token_len: int,
    block_hashes: Sequence[BlockHash],
) -> Any:
    """The hierarchical lookup's `MooncakeLookupResult`, None on an RPC error
    (as the one-round lookup), or `_NOT_DECIDED` to run the one-round probe."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
        MooncakeLookupResult,
    )

    st = getattr(worker, "_k31_hier_stats", None)
    if st is None:
        st = worker._k31_hier_stats = HierStats()
    stats: dict = {"keys": 0, "rounds": 0, "candidates": 0, "one_round_keys": 0}
    exists_fn = (
        worker.store.batch_is_exist
        if worker._selective_lease is None
        else worker._selective_lease.probe
    )
    start = time.perf_counter()
    try:
        probed = _exists(
            worker, plan, num_tokens, token_len, block_hashes, exists_fn, stats
        )
        if probed is None:
            return MooncakeLookupResult(0)
        exists_set, present_tails = probed
        longest = worker._longest_hit(num_tokens, token_len, block_hashes, exists_set)
        hit0, masks = longest
        if hit0.hit_length > 0 and _tail_round(
            worker,
            plan,
            block_hashes,
            exists_set,
            present_tails,
            exists_fn,
            stats,
            hit0.hit_length,
            masks,
        ):
            longest = worker._longest_hit(
                num_tokens, token_len, block_hashes, exists_set
            )
            hit0, masks = longest
        dt = time.perf_counter() - start
        worker._record_kv_connector_operation("lookup_exists", dt, stats["keys"])
        if hit0.hit_length > 0:
            H = worker.hash_block_size
            boundary = bytes(block_hashes[hit0.hit_length // H - 1])
            known = stats.get("known", {})
            for g_idx, mask in enumerate(masks):
                if not (mask and mask[-1]) or (g_idx, boundary) in exists_set:
                    continue
                if g_idx in plan["fa"]:
                    c = worker.token_dbs[g_idx].chunk_size
                    L = hit0.hit_length
                    end = min(-(-L // c) * c, len(block_hashes) * H)
                    if all((g_idx, e) in known for e in range(L + H, end + 1, H)):
                        # Every key the tail-boundary scan reads is known.
                        continue
                # A tail-boundary scan past the hit that the frontier / round 4
                # did not cover: not decided here.
                st.add(fallback=1)
                return _NOT_DECIDED
    except ProbeError as e:
        worker._record_kv_connector_operation(
            "lookup_exists",
            time.perf_counter() - start,
            stats["keys"],
            status="error",
            num_failed_keys=stats["keys"],
        )
        logger.error("Remote connection failed in lookup: %s", e.__cause__)
        st.add(errors=1)
        return None
    except Exception:  # noqa: BLE001
        if st.add(fallback=1, internal=1) <= 3:
            logger.exception("k31 hierarchical store lookup failed; one round")
        return _NOT_DECIDED
    result = worker._finish_lookup(
        num_tokens, token_len, block_hashes, exists_set, present_tails, longest
    )
    st.add(
        lookups=1,
        keys=stats["keys"],
        one_round_keys=stats["one_round_keys"],
        rounds=stats["rounds"],
        candidates=stats["candidates"],
        probe_s=dt,
    )
    if SHADOW > 0 and result is not None and st.sample(SHADOW):
        _shadow(worker, st, num_tokens, block_hashes, result)
    st.maybe_log()
    return result


def _shadow(
    worker: Any,
    st: HierStats,
    num_tokens: int,
    block_hashes: Sequence[BlockHash],
    result: Any,
) -> None:
    """Diagnostic: the one-round lookup on the same request, compared."""
    try:
        ref = worker.lookup(
            num_tokens,
            block_hashes,
            k31_one_round=True,
            op_name="lookup_shadow_exists",
        )
    except Exception:  # noqa: BLE001
        return
    if ref is None:
        return
    older = set(result.older_tail_boundaries)
    ref_older = set(ref.older_tail_boundaries)
    mism = ref.hit_length != result.hit_length or tuple(
        ref.tail_key_boundaries
    ) != tuple(result.tail_key_boundaries)
    n = st.add(
        shadow=1,
        shadow_hit_mismatch=int(mism),
        shadow_hit_tokens_lost=max(ref.hit_length - result.hit_length, 0),
        shadow_older_missing=len(ref_older - older),
        shadow_older_extra=len(older - ref_older),
    )
    if mism and st.mismatch_logged < 5:
        st.mismatch_logged += 1
        logger.warning(
            "k31 hierarchical lookup shadow mismatch (#%d of %d sampled): "
            "num_tokens=%d hier=%d %s one_round=%d %s",
            st.mismatch_logged,
            n,
            num_tokens,
            result.hit_length,
            result.tail_key_boundaries,
            ref.hit_length,
            ref.tail_key_boundaries,
        )
