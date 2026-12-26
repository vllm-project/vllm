# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-local ring for the drafter's sliding-window KV (VLLM_K31_SWA_RING).

`VLLM_K31_SWA_RING=<R>` (opt-in, PD decode pools). Without it every running
request holds about 1.17 pool blocks (11264 tokens each) per drafter SWA group
for a 2048-token window: 5 groups under VLLM_K31_SWA_GROUPS=5 hold ~1.1 GB per
request against a ~42 MB live window.

With the ring:
  * the KV cache groups, pool blocks, NIXL registration and store layout are
    unchanged: a request still gets its draft SWA blocks at admission (the
    staging blocks a P->D push or a store load lands in);
  * the drafter layers are bound to a separate ring tensor per layer,
    `[max_num_reqs + 1, H, R, C]` (slot 0 = null), and the draft groups' block
    tables hold the request's ring slot (req_index + 1) in every column with
    block size R, so the stock slot mapping `bt[pos // R] * R + pos % R` and the
    stock paged attention kernel address the ring (no kernel change);
  * when a request enters the worker batch (new or resumed), its window
    `[num_computed - reach, num_computed)` is copied from its staging blocks
    into its ring before the step's forward; the scheduler frees the staging
    blocks once that step's output is back and allocates no more draft SWA
    blocks for the request (single_type_kv_cache_manager.SlidingWindowManager).

Ring groups: the DFlash / DSpark drafter's sliding-window groups
(DFlashSlidingWindowManager, chosen only for draft layers that project context
KV) whose layers are all draft layers. The scheduler side uses the same manager
class test, so both sides agree on the groups.

Exactness (bit-exact): the ring holds the same bytes at the same positions; R is
a multiple of 256 so no 128/176-token attention tile straddles a page.
Constraint: a step writes at most max_num_batched_tokens + k positions per
request, so R >= reach + MNBT + 2k + 2 (checked at init). Decode pools run a
small MNBT; local-prefill servers with big chunks need a big R.
"""

import os

import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import KVCacheConfig, get_block_table_width

logger = init_logger(__name__)

# The active ring of this process (one model runner per worker process).
ACTIVE: "SwaRing | None" = None
# Ring tensors persist across (profiling / final) KV cache initializations.
_TENSORS: dict[str, torch.Tensor] = {}


def ring_tokens() -> int:
    """R, the ring's tokens per request (0: off)."""
    try:
        return max(0, int(os.environ.get("VLLM_K31_SWA_RING", "0") or 0))
    except ValueError:
        return 0


def ring_layer_names() -> set[str]:
    return set(ACTIVE.layer_group) if ACTIVE is not None else set()


def is_ring_manager(manager_cls) -> bool:
    """Whether a KV cache group of this manager class is a ring group (the
    drafter's context-KV sliding window). Shared by the scheduler and worker."""
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

    return isinstance(manager_cls, type) and issubclass(
        manager_cls, DFlashSlidingWindowManager
    )


def group_reach(group) -> int:
    """Tokens a request's ring row must hold below its computed length (sizing
    check only): the window reach, or for a DFlash tail manager its tail (the
    window plus the drafts of the in-flight steps) and lookahead, if larger."""
    reach = int(group.sliding_window_reach)
    params = group.manager_config.params
    tail = getattr(params, "tail_tokens", None)
    if tail is not None:
        extra = int(getattr(params, "extra_retained_tokens", 0) or 0)
        look = int(getattr(params, "num_lookahead_tokens", 0) or 0)
        reach = max(reach, int(tail) + extra + look)
    return reach


class SwaRing:
    def __init__(
        self,
        R: int,
        groups: dict[int, tuple[list[str], int, int]],
        n_slots: int,
        device: torch.device,
    ):
        # groups: gid -> (layer names, manager block size, retained reach)
        self.R = R
        self.groups = groups
        self.n_slots = n_slots
        self.device = device
        self.layer_group = {n: g for g, (names, _, _) in groups.items() for n in names}
        self.widths: dict[int, int] = {}
        # (slot, hi, {gid: staging block ids})
        self._pending: list[tuple[int, int, dict[int, list[int]]]] = []
        self.num_copies = 0
        self.num_pieces = 0
        self._warned_null = False

    # ------------------------------------------------------------ binding
    def ring_view(self, name: str, like: torch.Tensor) -> torch.Tensor:
        """The ring tensor for one drafter layer, shaped like its pool view
        `[num_blocks, H, page, C]` with n_slots blocks of R tokens and the same
        physical dimension order."""
        t = _TENSORS.get(name)
        if t is not None:
            return t
        if like.dim() != 4:
            raise ValueError(f"{name}: unexpected KV view rank {like.dim()}")
        _, bs, _ = self.groups[self.layer_group[name]]  # (names, block size, reach)
        if like.shape[2] != bs:  # not an assert: must survive python -O
            raise ValueError(
                f"VLLM_K31_SWA_RING: {name}'s bound view pages {like.shape[2]} "
                f"tokens, its group's blocks {bs}: kernel-block views are not "
                "supported"
            )
        shape = list(like.shape)
        shape[0] = self.n_slots
        shape[2] = self.R
        perm = sorted(range(4), key=lambda d: (-like.stride(d), d))
        phys = torch.zeros(
            [shape[d] for d in perm], dtype=like.dtype, device=like.device
        )
        inv = [perm.index(d) for d in range(4)]
        t = phys.permute(inv)
        _TENSORS[name] = t
        return t

    def override_bindings(self, caches: dict[str, torch.Tensor]) -> None:
        n = 0
        for name in list(caches):
            if name in self.layer_group and isinstance(caches[name], torch.Tensor):
                caches[name] = self.ring_view(name, caches[name])
                n += 1
        if n:
            gib = sum(t.numel() * t.element_size() for t in _TENSORS.values()) / 2**30
            logger.info(
                "K31_SWA_RING: %d drafter layers bound to %d-token rings "
                "(%d slots, %.2f GiB)",
                n,
                self.R,
                self.n_slots,
                gib,
            )

    # ------------------------------------------------------------ per step
    def on_new_request(
        self, req_index: int, num_computed_tokens: int, block_ids
    ) -> tuple[list[int], ...]:
        """Replace the draft groups' staging ids by the ring row and record the
        staging->ring copy of the window."""
        slot = req_index + 1
        out = list(block_ids)
        staging: dict[int, list[int]] = {}
        for gid in self.groups:
            if gid >= len(out):
                continue
            staging[gid] = list(out[gid])
            out[gid] = [slot] * self.widths[gid]
        if num_computed_tokens > 0:
            self._pending.append((slot, num_computed_tokens, staging))
        return tuple(out)

    def filter_cached(self, new_block_ids):
        """Running requests' new draft SWA blocks (only possible before the
        scheduler has released the request) are not used: the row is the ring."""
        if new_block_ids is None:
            return None
        out = list(new_block_ids)
        for gid in self.groups:
            if gid < len(out) and out[gid]:
                out[gid] = []
        return tuple(out)

    def has_pending(self) -> bool:
        return bool(self._pending)

    @torch.inference_mode()
    def run_copies(self, kv_caches_by_layer: dict[str, torch.Tensor]) -> None:
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        R = self.R
        for slot, hi, staging in pending:
            for gid, (names, bs, reach) in self.groups.items():
                ids = staging.get(gid)
                if not ids:
                    continue
                lo = max(0, hi - reach)
                for name in names:
                    src = kv_caches_by_layer[name]
                    dst = _TENSORS[name]
                    p = lo
                    while p < hi:
                        end = min(hi, (p // bs + 1) * bs, (p // R + 1) * R)
                        lb = p // bs
                        blk = ids[lb] if lb < len(ids) else 0
                        if blk <= 0:
                            if not self._warned_null:
                                self._warned_null = True
                                logger.warning(
                                    "K31_SWA_RING: window position %d of slot %d "
                                    "has no staging block (group %d); skipped",
                                    p,
                                    slot,
                                    gid,
                                )
                        else:
                            so, ro, n = p % bs, p % R, end - p
                            dst[slot, :, ro : ro + n, :].copy_(
                                src[blk, :, so : so + n, :]
                            )
                            self.num_pieces += 1
                        p = end
            self.num_copies += 1
            if self.num_copies in (1, 100, 10000):
                logger.info(
                    "K31_SWA_RING: %d window copies (%d pieces)",
                    self.num_copies,
                    self.num_pieces,
                )


def setup(runner, kv_cache_config: KVCacheConfig) -> "SwaRing | None":
    """Build the ring for the drafter SWA groups of this runner, or None."""
    global ACTIVE
    R = ring_tokens()
    if R <= 0:
        ACTIVE = None
        return None
    speculator = getattr(runner, "speculator", None)
    draft_names = set(getattr(speculator, "draft_attn_layer_names", ()) or ())
    groups: dict[int, tuple[list[str], int, int]] = {}
    reaches: dict[int, int] = {}
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        if not is_ring_manager(group.manager_cls):
            continue
        if draft_names and not set(group.layer_names) <= draft_names:
            # The scheduler releases every DFlash SWA group's staging blocks:
            # a group the worker would not ring must not exist.
            raise ValueError(
                f"VLLM_K31_SWA_RING: DFlash sliding-window group {gid} holds "
                "non-draft layers"
            )
        if group.dcp_sharded and runner.dcp_size > 1:
            raise ValueError(
                "VLLM_K31_SWA_RING does not support DCP-sharded drafter KV"
            )
        # The staging->ring copy covers the window reach (window - 1 + extra).
        reaches[gid] = group_reach(group)
        groups[gid] = (
            list(group.layer_names),
            group.block_size,
            int(group.sliding_window_reach),
        )
    if not groups:
        logger.warning("VLLM_K31_SWA_RING=%d: no drafter sliding-window groups; off", R)
        ACTIVE = None
        return None
    _check_store_role(runner.vllm_config)
    reach = max(max(r for _, _, r in groups.values()), max(reaches.values()))
    k = int(getattr(runner, "num_speculative_steps", 0) or 0)
    if not k and speculator is not None:
        k = int(getattr(speculator, "num_speculative_steps", 0) or 0)
    mnbt = int(runner.scheduler_config.max_num_batched_tokens)
    need = reach + mnbt + 2 * k + 2
    if R < need:
        raise ValueError(
            f"VLLM_K31_SWA_RING={R} < {need} = window reach {reach} + "
            f"max_num_batched_tokens {mnbt} + 2k + 2 (k={k}): a step could overwrite "
            "positions it still reads. Raise R or lower max_num_batched_tokens."
        )
    if R % 256:
        raise ValueError(f"VLLM_K31_SWA_RING={R} must be a multiple of 256")
    ring = SwaRing(R, groups, int(runner.max_num_reqs) + 1, runner.device)
    ACTIVE = ring
    logger.info(
        "K31_SWA_RING: R %d for groups %s (reach %d, mnbt %d, k %d, %d slots)",
        R,
        sorted(groups),
        reach,
        mnbt,
        k,
        ring.n_slots,
    )
    return ring


def check_attn_groups(ring: SwaRing, attn_groups) -> None:
    """The ring binds plain [blocks, H, page, C] views: refuse kernel-block
    remapped groups. Both forms misaddress an R-token ring row: splitting
    (kernel_block_size set by create_metadata_builders in init_attn_backend;
    map_to_kernel_block_table rewrites entries to slot x (bs/kbs) + j) and
    packed remapping (kernel_block_stride, set only when the KV cache is bound).
    Called after init_attn_backend (catches splitting) and again after the KV
    bind with the speculator's groups too (catches both)."""
    for groups in attn_groups:
        for group in groups:
            if group.kv_cache_group_id not in ring.groups:
                continue
            if group.kernel_block_size is not None or group.kernel_block_stride:
                raise ValueError(
                    "VLLM_K31_SWA_RING: drafter group "
                    f"{group.kv_cache_group_id} uses kernel-block remapping "
                    f"(kernel block size {group.kernel_block_size}, stride "
                    f"{group.kernel_block_stride}); not supported"
                )


def block_table_width(ring: SwaRing, gid: int, max_model_len: int, align) -> int:
    w = get_block_table_width(
        cdiv(max_model_len, ring.R), ring.R, token_alignment=align
    )
    ring.widths[gid] = w
    return w


def _check_store_role(vllm_config) -> None:
    """Staging blocks are freed one step after admission. A store connector that
    may still save them (kv_role kv_producer / kv_both on this engine) could put
    reused-block bytes under the request's keys, so refuse it unless explicitly
    allowed. PD decodes should run the store as kv_consumer (capacity-only)."""
    if os.environ.get("VLLM_K31_SWA_RING_ALLOW_STORE_SAVE", "0") == "1":
        return
    kvt = getattr(vllm_config, "kv_transfer_config", None)
    if kvt is None:
        return
    conns = [{"kv_connector": kvt.kv_connector, "kv_role": kvt.kv_role}]
    extra = getattr(kvt, "kv_connector_extra_config", None) or {}
    conns += list(extra.get("connectors", []) or [])
    for c in conns:
        name = str(c.get("kv_connector", ""))
        role = str(c.get("kv_role", ""))
        if "Mooncake" in name and "Store" in name and role != "kv_consumer":
            raise ValueError(
                "VLLM_K31_SWA_RING needs the decode's MooncakeStoreConnector as "
                f"kv_consumer (got {role}): staging blocks are released one step "
                "after admission. Set VLLM_K31_SWA_RING_ALLOW_STORE_SAVE=1 to "
                "override."
            )
