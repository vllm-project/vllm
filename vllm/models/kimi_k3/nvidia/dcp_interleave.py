# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP KV interleave for the Kimi K3.1 stack: the token <-> (owner, local) map and
when the configured value is final.

DCP rank `r` of `W` owns global token `t` iff `(t // I) % W == r`, at local
position `(t // (W * I)) * I + t % I` (I = `cp_kv_cache_interleave_size`). A rank
stores its tokens in global order, so the tokens of any causal prefix `[0, n)` it
owns are exactly its local positions `[0, local_len(n, r))`.

When the interleave is final. The model (and the whole specialized decode) is
built in `load_model`; only later does `EngineCore._initialize_kv_caches` run
`VllmConfig.adjust_dcp_kv_cache_interleave_size`, which, on a NIXL (or MoRIIO)
P/D instance whose interleave was not set explicitly, raises it to the KV block
size, and hands the value to every worker (`WorkerBase.set_kv_cache_layout`
assigns it to the worker's own `parallel_config`, in place). So code built at
load reads the interleave at its first use, from the `parallel_config` object
(`live`), or sizes its buffers with `bound`, which is >= every value the engine
can still resolve to along the divisibility chain that `local_max_len` is
monotonic on. Everything here is plain integer arithmetic (ints or torch
integer tensors), so it runs on the CPU in tests.
"""

from typing import Any


# -- index math ---------------------------------------------------------------------


def is_pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def owner_of(t: Any, world: int, interleave: int) -> Any:
    """DCP rank holding global token `t`."""
    return (t // interleave) % world


def local_of(t: Any, world: int, interleave: int) -> Any:
    """Position of global token `t` in its owner's local shard."""
    return (t // (world * interleave)) * interleave + t % interleave


def global_of(local: Any, rank: Any, world: int, interleave: int) -> Any:
    """Global token id of local position `local` on `rank`."""
    return ((local // interleave) * world + rank) * interleave + local % interleave


def local_len(n: Any, rank: Any, world: int, interleave: int) -> Any:
    """Tokens of the prefix `[0, n)` held by `rank` (`get_dcp_local_seq_lens`)."""
    span = world * interleave
    full = n // span
    rest = n - full * span - rank * interleave
    if isinstance(rest, int):
        rest = min(max(rest, 0), interleave)
    else:
        rest = rest.clamp(0, interleave)
    return full * interleave + rest


def local_max_len(max_len: int, world: int, interleave: int) -> int:
    """Longest local shard of a `max_len`-token context: rank 0's,
    `cdiv(max_len, W * I) * I` (`dcp_decode_logits_width`). Exceeds
    `cdiv(max_len, W)` by less than `I`; non-decreasing in `I` along divisors
    (for `I | J`: `local_max_len(., ., I) <= local_max_len(., ., J)`)."""
    if world <= 1:
        return max_len
    span = world * interleave
    return -(-max_len // span) * interleave


def merge_id(local: Any, owner: Any, world: int) -> Any:
    """The #63 merge's candidate id of (owner, local): `local * W + owner`.

    An interleave-free bijection of the pair (the global id at interleave 1),
    shared by the merge's select keys, the NVLink exchange and DsaCore's SSC
    cut, which order ties at the K-th score by it."""
    return local * world + owner


def merge_id_to_global(mid: Any, world: int, interleave: int) -> Any:
    """Global token id of merge id `mid`."""
    return global_of(mid // world, mid % world, world, interleave)


def max_global_id(max_len: int, world: int, interleave: int) -> int:
    """Exclusive bound of the global ids of the tokens whose local position is
    below `local_max_len(max_len, W, I)`: `max_len + W * I` covers them."""
    return max_len + world * interleave


# -- when the configured value is final ----------------------------------------------


def interleave_may_change(vllm_config: Any) -> bool:
    """Whether `adjust_dcp_kv_cache_interleave_size` can still change the
    configured interleave after the model is built: a DCP P/D instance whose
    interleave was not set explicitly (`--cp-kv-cache-interleave-size`) on a
    connector the engine aligns to the KV block (NIXL; MoRIIO without spec
    decode), or the deprecated `dcp_kv_cache_interleave_size` override."""
    parallel = vllm_config.parallel_config
    dcp = getattr(parallel, "decode_context_parallel_size", None)
    if dcp is not None and dcp <= 1:  # (the engine leaves DCP 1 alone)
        return False
    kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer is None or not kv_transfer.is_kv_transfer_instance:
        return False
    dcp_override = getattr(parallel, "dcp_kv_cache_interleave_size", 1)
    if dcp_override > 1 and dcp_override != parallel.cp_kv_cache_interleave_size:
        return True
    if not getattr(parallel, "_allow_auto_resolve_cp_interleave_size", False):
        return False
    if kv_transfer.has_connector("NixlPullConnector"):
        return True
    return (
        kv_transfer.has_connector("MoRIIOConnector")
        and getattr(vllm_config, "speculative_config", None) is None
    )


def interleave_stays_one(vllm_config: Any) -> bool:
    """Whether the final interleave is 1, decided before it is final."""
    parallel = vllm_config.parallel_config
    if getattr(parallel, "cp_kv_cache_interleave_size", 1) != 1:
        return False
    if getattr(parallel, "dcp_kv_cache_interleave_size", 1) > 1:
        kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
        if kv_transfer is not None and kv_transfer.is_kv_transfer_instance:
            return False
    return not interleave_may_change(vllm_config)


def live(parallel_config: Any) -> int:
    """The interleave now (final from `set_kv_cache_layout` on)."""
    return int(getattr(parallel_config, "cp_kv_cache_interleave_size", 1))


def bound(vllm_config: Any) -> int:
    """An interleave >= the final one along divisors, for sizing at build time:
    the configured value when final, else the largest the engine can resolve to
    (`validate_block_size`: the final interleave divides the cache block size;
    the deprecated override when set; `max_model_len` when neither is known).

    The model is built before `update_block_size_for_backend` raises
    `cache_config.block_size` to a hybrid model's packed block
    (`get_packed_hybrid_block_size`; K3.1: `dsa_cache.packed_dsa_block_size`),
    and the engine resolves a NIXL instance's interleave to the DCP-sharded
    groups' block. So a pinned `cache_config.packed_kv_block_size` is a
    candidate too. An unpinned packed block is derived only after the build:
    such an instance can still resolve above this bound, which the consumers
    sized from it check once the interleave is final
    (`dcp_topk_merge.check_final_interleave`)."""
    parallel = vllm_config.parallel_config
    value = live(parallel)
    if not interleave_may_change(vllm_config):
        return value
    candidates = [value, getattr(parallel, "dcp_kv_cache_interleave_size", 1)]
    cache_config = getattr(vllm_config, "cache_config", None)
    block = getattr(cache_config, "block_size", None)
    if block:
        candidates.append(int(block))
    else:
        candidates.append(int(vllm_config.model_config.max_model_len))
    pinned = getattr(cache_config, "packed_kv_block_size", None)
    if pinned:
        candidates.append(int(pinned))
    return max(candidates)


def local_max_len_bound(vllm_config: Any, max_len: int | None = None) -> int:
    """`local_max_len` at `bound`: sizes every buffer built before the
    interleave is final."""
    parallel = vllm_config.parallel_config
    if max_len is None:
        max_len = vllm_config.model_config.max_model_len
    return local_max_len(
        max_len, parallel.decode_context_parallel_size, bound(vllm_config)
    )


class LiveInterleave:
    """An interleave read at use: a fixed int, or `parallel_config`'s current
    value. `int()` gives it."""

    __slots__ = ("_fixed", "_parallel")

    def __init__(self, source: Any):
        if isinstance(source, LiveInterleave):
            self._fixed, self._parallel = source._fixed, source._parallel
        elif isinstance(source, int):
            self._fixed, self._parallel = int(source), None
        else:
            self._fixed, self._parallel = None, source

    def __int__(self) -> int:
        if self._fixed is not None:
            return self._fixed
        return live(self._parallel)

    def __repr__(self) -> str:
        return f"LiveInterleave({int(self)})"
