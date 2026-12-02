# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Suffix-only prompt shipment between an engine-core client and EngineCore.

Multi-turn (agentic) prompts extend the previous turn's prompt. Shipping and
re-hashing the whole prompt every turn costs O(prompt) on the host per request
(the out-of-band copy of the packed prompt, and sha256 block hashing at
~0.021 ms per 1K tokens, ~8 ms for a 375K-token prompt, on the engine's input
thread), although only the new suffix differs.

The client keeps the last prompts it sent (per engine), keyed by their first
``KEY_TOKENS`` ids + cache salt. A new prompt that starts with a stored prompt
is sent as ``(store_seq, ref_seq, prefix_len, evicted)`` + the suffix ids only.
EngineCore mirrors the store exactly (same message order: one input thread,
the client sends in order; every eligible ADD stores under a client-chosen
``store_seq`` on both sides; evictions travel with the message), rebuilds the
prompt as stored + suffix, and seeds ``Request.block_hashes`` with the stored
prompt's block hashes, so only the suffix is shipped and hashed.

Exact: the rebuilt prompt is bitwise the client's prompt (the client compares
the whole prefix before referencing it) and the seeded hashes are the ones the
hasher computes for that prefix (chained hashes of the same tokens and salt;
lookahead hashes are only emitted for blocks whose lookahead lies inside the
stored prompt). Length-blind: uses prompt ids only.

Prompts may be Python lists or the int32 ndarrays the async client packs
(``_with_packed_prompt``); both sides keep copies in the form they received.
Ineligible requests (prompt embeds, multimodal, LoRA, mixed token/embeds
prompts, streaming-input requests, short prompts) take the normal path.
Enabled by ``SchedulerConfig.prompt_suffix_shipment``.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import msgspec
import numpy as np

from vllm.utils.gc_utils import gc_untrack

KEY_TOKENS = 1024
MIN_PROMPT_TOKENS = 8192
MAX_STORED_TOKENS = 32 << 20
PER_KEY = 4


def _eligible(request: Any) -> bool:
    ids = request.prompt_token_ids
    return (
        ids is not None
        and len(ids) >= MIN_PROMPT_TOKENS
        and request.prompt_embeds is None
        and not request.mm_features
        and request.lora_request is None
        and request.prompt_is_token_ids is None
        and not request.resumable
    )


def _key(ids: Any, salt: str | None) -> int:
    head = np.asarray(ids[:KEY_TOKENS], dtype=np.int64).tobytes()
    return hash((salt, head))


def _extends(new: Any, old: Any) -> bool:
    n = len(old)
    if n >= len(new):
        return False
    # Cheap rejections first, then the exact full-prefix compare.
    if new[n - 1] != old[-1] or new[n // 2] != old[n // 2]:
        return False
    if isinstance(new, np.ndarray) or isinstance(old, np.ndarray):
        return bool(np.array_equal(new[:n], old))
    return new[:n] == old


def _copy(ids: Any) -> Any:
    # Untracked: a list of ints the cyclic GC would otherwise rescan (at the
    # store cap, ~33M ints and ~66 ms per full collection). Arrays are not
    # tracked by the GC at all.
    if isinstance(ids, np.ndarray):
        return ids.copy()
    return gc_untrack(list(ids))


def _concat(prefix: Any, suffix: Any) -> Any:
    if isinstance(prefix, list) and isinstance(suffix, list):
        return prefix + suffix
    return np.concatenate(
        (np.asarray(prefix, dtype=np.int32), np.asarray(suffix, dtype=np.int32))
    )


@dataclass
class _ClientEngineStore:
    # seq -> (key, prompt); insertion order = LRU order (oldest first)
    entries: OrderedDict[int, tuple[int, Any]] = field(default_factory=OrderedDict)
    by_key: dict[int, list[int]] = field(default_factory=dict)  # key -> seqs
    tokens: int = 0
    pending_evict: list[int] = field(default_factory=list)


class ClientPromptShip:
    """Client side: decides what to ship; mirrors are per engine identity."""

    def __init__(self) -> None:
        self.stores: dict[bytes, _ClientEngineStore] = {}
        self.next_seq = 1
        # request_id -> (engine, seq it stored): to drop it if the engine fails
        # the request in preprocessing (it then did not store it either).
        self.inflight: dict[str, tuple[bytes, int]] = {}
        self.stats = [0, 0, 0]  # eligible, referenced, suffix tokens shipped

    def _evict(self, st: _ClientEngineStore, seq: int) -> None:
        key, prompt = st.entries.pop(seq)
        st.tokens -= len(prompt)
        seqs = st.by_key.get(key)
        if seqs is not None:
            if seq in seqs:
                seqs.remove(seq)
            if not seqs:
                del st.by_key[key]
        st.pending_evict.append(seq)

    def prepare(self, request: Any, engine: bytes) -> Any:
        """Return the request to encode (a copy carrying ``prompt_ship`` and the
        suffix only, when a stored prompt prefixes it)."""
        if not _eligible(request):
            return request
        ids = request.prompt_token_ids
        st = self.stores.setdefault(engine, _ClientEngineStore())
        key = _key(ids, request.cache_salt)
        ref_seq, best = -1, 0
        for seq in reversed(st.by_key.get(key, ())):
            old = st.entries[seq][1]
            if len(old) > best and _extends(ids, old):
                ref_seq, best = seq, len(old)
        store_seq = self.next_seq
        self.next_seq += 1
        # Store a copy: connectors may edit a request's prompt list in place
        # (e.g. the P/D producer drops its last token).
        st.entries[store_seq] = (key, _copy(ids))
        seqs = st.by_key.setdefault(key, [])
        seqs.append(store_seq)
        st.tokens += len(ids)
        if ref_seq > 0:
            st.entries.move_to_end(ref_seq)
        while len(seqs) > PER_KEY:
            self._evict(st, seqs[0])
        while st.tokens > MAX_STORED_TOKENS and len(st.entries) > 1:
            oldest = next(iter(st.entries))
            if oldest in (store_seq, ref_seq):
                st.entries.move_to_end(oldest)
                continue
            self._evict(st, oldest)
        evicted, st.pending_evict = st.pending_evict, []
        self.stats[0] += 1
        if ref_seq > 0:
            self.stats[1] += 1
            self.stats[2] += len(ids) - best
        self.inflight[request.request_id] = (engine, store_seq)
        return msgspec.structs.replace(
            request,
            prompt_token_ids=ids[best:] if ref_seq > 0 else ids,
            prompt_ship=(store_seq, ref_seq, best, evicted),
        )

    def finished(self, request_id: str, failed: bool) -> None:
        item = self.inflight.pop(request_id, None)
        if item is None or not failed:
            return
        engine, seq = item
        st = self.stores.get(engine)
        if st is not None and seq in st.entries:
            # The engine may not hold it (preprocessing failed): never
            # reference it again. Evicting it tells the engine to drop it too.
            self._evict(st, seq)


class CorePromptShip:
    """EngineCore side (input thread only): rebuild + store, per client."""

    def __init__(self) -> None:
        # (client_index, seq) -> [prompt, block_hashes or None]
        self.entries: dict[tuple[int, int], list[Any]] = {}

    def restore(self, request: Any) -> list[Any] | None:
        """Rebuild ``request.prompt_token_ids`` in place; return
        ``[entry, seed]``: the new store entry (fill its hashes with
        ``record_hashes``) and the referenced prompt's block hashes to seed the
        new Request with (or None)."""
        ship = request.prompt_ship
        if ship is None:
            return None
        store_seq, ref_seq, prefix_len, evicted = ship
        c = request.client_index
        try:
            seed = None
            if ref_seq > 0:
                ref = self.entries.get((c, ref_seq))
                if ref is None or len(ref[0]) != prefix_len:
                    raise RuntimeError(
                        f"prompt_ship: no stored prompt {ref_seq} of length "
                        f"{prefix_len} for client {c} (have "
                        f"{None if ref is None else len(ref[0])})"
                    )
                request.prompt_token_ids = _concat(ref[0], request.prompt_token_ids)
                seed = ref[1]
            request.prompt_ship = None
            ent = [_copy(request.prompt_token_ids), None]  # copy: see the client
            self.entries[(c, store_seq)] = ent
            return [ent, seed]
        finally:
            # Evictions apply after this message's reference and store (the
            # client evicts after choosing the reference), also on failure.
            for seq in evicted:
                self.entries.pop((c, seq), None)

    @staticmethod
    def record_hashes(entry: list[Any] | None, block_hashes: list[Any]) -> None:
        """``entry`` is ``restore(...)[0]``: [prompt, hashes]."""
        if entry is not None:
            # Prompt-only hashes at creation time (output tokens come later).
            entry[1] = gc_untrack(list(block_hashes))
