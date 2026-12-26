# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata dataclasses and helpers for the NIXL connector."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from huggingface_hub import ResolvedRevision

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.dcp_pair_exchange import (
        PairUnit,
    )

logger = init_logger(__name__)

TransferHandle = int
ReqId = str
# Router-assigned id shared by the prefill and decode request of one dispatch.
TransferId = str

GET_META_MSG = b"get_meta_msg"

# Push-mode (WRITE-based) registration notification.
# Sent worker-to-worker over NIXL: D worker -> P worker, encoded as
# PUSH_REG_NOTIF_PREFIX + msgpack(registration_data).
PUSH_REG_NOTIF_PREFIX = b"PUSH_REG:"

# Lease renewal notification, D worker -> P worker: HB_NOTIF_PREFIX + "req1,req2".
HB_NOTIF_PREFIX = "HB:"
# Push-mode WRITE completion notif carrying the producer's KV checksums:
# KV_CHECKSUM_NOTIF_PREFIX + msgpack((request_id, tp_size, checksums)).
# Without checksums the notif is "request_id:tp_size".
KV_CHECKSUM_NOTIF_PREFIX = b"KV_CHECKSUM:"
#
# NIXL Connector Version
#
# Increment this version whenever there is an incompatible change to:
#   - NixlAgentMetadata schema
#   - kv_transfer_params schema or semantics
#   - NIXL transfer protocol or wire format
#   - KV cache memory layout or block organization
#   - Any other change that breaks P/D interoperability
#
# Version History:
#   1: Initial version with compatibility checking
#   2: Add remote_request_id to kv_transfer_params
#   3: Add physical_blocks_per_logical_kv_block to NixlAgentMetadata
#   4: Add KV block lease renewal through heartbeats
#   5: Add remote_blocks_expiry_time to kv_transfer_params + handshake
#      clock-sync timestamp
#   6: Validate EAGLE/MTP speculative configuration compatibility
#   7: Include NIXL transfer mode (push vs pull) in the compatibility hash
#   8: Add dcp_size and pcp_size to NixlAgentMetadata
#   9: Add block_strides
#  10: Add dense virtual transfer pages for compressed MLA caches
#  11: Add per-region transfer geometry and memory types to NixlAgentMetadata
#  12: Add per-region member names for PP push
#  13: Add packed-member layouts and order-independent packed-push backend hashes
#  14: Add Qwen3.8-Flash-Next PLE page length - #59997
#  15: Add remote_registration_generation to kv_transfer_params
#  16: Pair regions by the layers both sides hold: every peer advertises
#      region_members and the cache group of each layer
#  17: Export remote_blocks_expiry_time for P blocks too, plus
#      remote_lease_extension; the consumer gates every remote read on it
#  18: (rebase line) pull-mode lease pin message; not carried on GB dev
#  19: Add cp_kv_cache_interleave_size, mamba_state_geometry and
#      region_dcp_sharded to NixlAgentMetadata (hybrid pulls across DCP sizes,
#      DCP-replicated draft pairing)
#  20: PUSH_REG and push matching carry the router's transfer_id when set
#  21: Push WRITE completion notifs can carry KV checksums
#
NIXL_CONNECTOR_VERSION: int = 21


@dataclass(slots=True)
class NixlAgentMetadata:
    engine_id: str
    agent_metadata: bytes
    kv_caches_base_addr: list[int]
    device_id: int
    num_blocks: int
    block_lens: list[int]
    block_strides: list[int]
    kv_cache_layout: str
    block_size: int
    ssm_sizes: tuple[int, int]
    attn_backend_name: str
    physical_blocks_per_logical_kv_block: int
    region_num_blocks: list[int] | None = None
    region_group_ids: list[int] | None = None
    region_names: list[str] | None = None
    region_mem_types: list[str] | None = None
    dcp_size: int = 1
    pcp_size: int = 1
    # DCP token interleave of the attention KV (cp_kv_cache_interleave_size).
    # Peers with different DCP sizes match blocks by global position, which
    # needs block-sized interleave on each DCP-sharded side. None: unknown.
    cp_kv_cache_interleave_size: int | None = None
    # Page length of the PLE short-conv state (None when the model has none).
    ple_block_len: int | None = None
    # Layer names sharing each advertised region, in region order.
    region_members: list[list[str]] = field(default_factory=list)
    # Cache group of each layer in region_members.
    layer_group_ids: dict[str, int] = field(default_factory=dict)
    # Packed member -> (byte offset in its region's block, bytes per page).
    packed_member_layouts: dict[str, tuple[int, int]] = field(default_factory=dict)
    # K31 (VLLM_K31_NIXL_REG_CHUNK_GB): start addresses of this agent's VRAM KV
    # registration pieces; peers split their strided descs at them.
    k31_reg_cuts: list[int] | None = None
    # Per-rank Mamba state page geometry: (TP size, state shapes, state dtypes).
    # Dim 0 of each shape is the TP-sharded one; peers must agree on the rest
    # (e.g. conv rows = conv width - 1 + num_speculative_tokens). None: no Mamba.
    mamba_state_geometry: tuple[int, list[list[int]], list[str]] | None = None
    # Per region, whether DCP shards its token positions (KVCacheSpec.dcp_sharded
    # of its attention layers). False for state and for a drafter that runs at
    # DCP 1 under a DCP target: each rank holds every token of its own heads.
    # None: unknown.
    region_dcp_sharded: list[bool] | None = None


@dataclass
class NixlHandshakePayload(KVConnectorHandshakeMetadata):
    """Wrapper for NIXL handshake sent over the wire.

    Enables two-phase decoding for graceful compatibility checking:
    1. Decode NixlHandshakePayload to get compatibility_hash
    2. Compute local hash and compare
    3. Only if hashes match, decode agent_metadata_bytes

    This prevents decoder errors when NixlAgentMetadata schema is
    incompatible, allowing graceful failure with clear error message.
    """

    compatibility_hash: str
    agent_metadata_bytes: bytes  # NixlAgentMetadata encoded


def _get_speculative_compatibility_factors(
    vllm_config: VllmConfig,
) -> dict[str, Any] | None:
    """Return NIXL compatibility factors for hidden-state-based speculators."""
    speculative_config = vllm_config.speculative_config
    if speculative_config is None or not speculative_config.uses_target_hidden_states:
        return None

    draft_model_config = speculative_config.draft_model_config
    assert draft_model_config is not None
    auxiliary_layer_ids = getattr(
        draft_model_config.hf_config,
        "eagle_aux_hidden_state_layer_ids",
        None,
    )

    # kv_cache_dtype is a user override that defaults to None, meaning "inherit
    # the target's --kv-cache-dtype". Resolve it to the effective value so an
    # explicit setting on one side and inheritance on the other (same effective
    # dtype) don't spuriously mismatch.
    kv_cache_dtype = (
        speculative_config.kv_cache_dtype or vllm_config.cache_config.cache_dtype
    )

    # Note: the draft attention_backend is intentionally not hashed. Its only
    # transfer-relevant effect is the KV block layout/size, which is validated
    # per region at runtime in _validate_remote_agent_handshake. The connector
    # only sees the raw override here (usually None = auto-select), never the
    # resolved backend, so hashing it would cause false mismatches without
    # catching anything the runtime layout check misses.
    return {
        "method": speculative_config.method,
        "model": draft_model_config.model,
        "revision": _revision_compat_factor(draft_model_config.revision),
        "code_revision": draft_model_config.code_revision,
        "parallel_drafting": speculative_config.parallel_drafting,
        "kv_cache_dtype": str(kv_cache_dtype),
        "auxiliary_layer_ids": (
            tuple(auxiliary_layer_ids) if auxiliary_layer_ids is not None else None
        ),
    }


def _revision_compat_factor(revision: str | None) -> str | None:
    """Hash the resolved commit only when `--revision` was explicitly passed."""
    if isinstance(revision, ResolvedRevision):
        return revision.resolved if revision.initial is not None else None
    return revision


def get_nixl_compatibility_factors(
    vllm_config: VllmConfig,
    attn_backend_name: str,
    transfer_mode: str = "pull",
) -> dict[str, Any]:
    """Return the factors hashed by `compute_nixl_compatibility_hash`.

    Hash only the factors that affect whether two NIXL instances can
    successfully transfer KV cache data.

    Factors included:
    - vLLM version and NIXL connector version
    - Model identity (name, and resolved revision when pinned with `--revision`)
    - Model architecture (dtype, KV heads, layers)
    - KV cache format (dtype, sliding window)
    - Attention backend
    - EAGLE/MTP configuration that affects transferred state
    - Transfer mode (push vs pull)
    - Push mode: the Mamba checkpoint backoff, when enabled

    The transfer mode is included because the push (WRITE) and pull (READ)
    connectors use incompatible transfer protocols; a push connector and a
    pull connector must never complete a handshake with each other.

    Note: Factors like tensor_parallel_size, block_size, and kv_cache_layout
    are validated at runtime in _validate_remote_agent_handshake and are not
    included in this hash to support heterogeneous deployments.

    Note - the set of factors are likely to evolve significantly over
    time to be more or less permissive.

    Returns:
        The factors, keyed by name.

    """
    from vllm import __version__ as vllm_version

    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    is_hma_enabled = not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager

    factors = {
        # Version compatibility
        "vllm_version": vllm_version,
        "nixl_connector_version": NIXL_CONNECTOR_VERSION,
        # Model architecture - affects KV cache shape
        "model": model_config.model,
        "revision": _revision_compat_factor(model_config.revision),
        "dtype": str(model_config.dtype),
        "num_kv_heads": model_config.get_total_num_kv_heads(),
        "head_size": model_config.get_head_size(),
        "num_hidden_layers": model_config.get_total_num_hidden_layers(),
        # Attention backend and KV cache dtype affect memory layout
        "attn_backend_name": attn_backend_name,
        "cache_dtype": str(cache_config.cache_dtype),
        "sliding_window_cache_dtype": str(cache_config.sliding_window_cache_dtype),
        "is_hma_enabled": is_hma_enabled,
        "speculative_config": _get_speculative_compatibility_factors(vllm_config),
        # push (WRITE) and pull (READ) connectors are protocol-incompatible
        "transfer_mode": transfer_mode,
    }
    # Push mode registers the decoder's blocks at the cut it mirrors before the
    # prefiller computes, so both must agree on the Mamba checkpoint backoff
    # (pull mode follows the prefiller's count). Off, the hash is unchanged.
    kv_transfer_config = vllm_config.kv_transfer_config
    if (
        transfer_mode == "push"
        and kv_transfer_config is not None
        and kv_transfer_config.get_from_extra_config("mamba_checkpoint_backoff", False)
    ):
        factors["mamba_checkpoint_backoff"] = True
    return factors


def compute_nixl_compatibility_hash(
    vllm_config: VllmConfig,
    attn_backend_name: str,
    transfer_mode: str = "pull",
) -> str:
    """Compute compatibility hash for NIXL KV transfer.

    See `get_nixl_compatibility_factors` for the factors hashed.

    Returns:
        SHA-256 hex digest

    """
    from vllm.config.utils import hash_factors

    factors = get_nixl_compatibility_factors(
        vllm_config, attn_backend_name, transfer_mode=transfer_mode
    )
    compat_hash = hash_factors(factors)
    logger.debug("NIXL compatibility hash: %s, factors: %s", compat_hash, factors)
    return compat_hash


@dataclass(slots=True)
class HeartbeatInfo:
    """Heartbeat data for a single remote engine, sent from D worker to P."""

    req_ids: set[ReqId]
    host: str
    port: int
    tp_size: int
    dcp_size: int = 1
    pp_size: int = 1
    # remote req id -> (exported lease deadline, seconds per renewal), when the
    # remote exports both; used to model the lease (`_record_heartbeat_sent`).
    leases: dict[ReqId, tuple[float, int]] = field(default_factory=dict)
    # Newest `RemoteMeta.registration_generation` among the engine's requests.
    registration_generation: int = 0


@dataclass(slots=True)
class RemoteMeta:
    block_ids: BlockIds
    host: str
    port: int
    engine_id: str
    request_id: str
    blocks_expiry_time: float | None = None
    num_tokens: int | None = None
    # Bumped each time the remote publishes a changed KV cache registration.
    registration_generation: int = 0
    # Sub-blocks per remote block the scheduler expanded `block_ids` into
    # (DCP pair mode with a larger remote per-rank block); 1 when unexpanded.
    sub_blocks: int = 1


@dataclass(slots=True)
class ReqMeta:
    local_block_ids: BlockIds
    # To be used when logical block size does not match the kernel block size
    local_physical_block_ids: BlockIds
    tp_size: int
    dcp_size: int = 1
    # Per-KV-cache-group logical blocks this rank already holds, i.e. its
    # prefix-cache hit. Fixes where this rank's DCP slice starts relative to
    # the remote's; kept per-group since hybrid models (e.g. SWA+FA) can have
    # different cache-hit counts per group.
    local_num_computed_blocks: tuple[int, ...] = ()
    remote: RemoteMeta | None = None
    # Remote block size, discovered during NIXL handshake (push mode).
    remote_block_size: int | None = None
    # Remote producer pipeline-parallel size (push mode, D side).
    pp_size: int = 1
    # True only when the scheduler parked the request in WAITING_FOR_REMOTE_KVS
    # and expects it in finished_recving; notify-only recvs must not be reported.
    awaiting_kvs: bool = False
    # Worker-only, per-region physical pages to zero after a successful pull.
    # None selects group-based completion; empty lists mean no zeroing.
    region_blocks_to_zero: BlockIds | None = None
    # Worker-only, per-group range of the remote-sized sub-blocks of each local
    # group a pull covers. None derives it from the block counts.
    covered_sub_blocks: list[range] | None = None
    # Worker-only, group -> local attention kernel blocks the pull leaves
    # unwritten. Set only with a host buffer, whose h2d sync would restore the
    # stale bytes: zeroed on the device after that sync. Device pulls zero them
    # when the reads are posted.
    unwritten_blocks: dict[int, list[int]] | None = None


class NixlConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        self.reqs_to_recv: dict[ReqId, ReqMeta] = {}
        self.reqs_to_save: dict[ReqId, ReqMeta] = {}
        self.reqs_to_send: dict[ReqId, float] = {}
        # The scheduler process's time.perf_counter() when this metadata was
        # built. reqs_to_send deadlines are stamped with the scheduler's
        # clock, which is NOT comparable across processes (perf_counter is
        # process/boot-local): workers must rebase the remaining TTL onto
        # their own clock via this reference. 0.0 = unset (legacy metadata).
        self.scheduler_clock: float = 0.0
        self.reqs_in_batch: set[ReqId] = set()
        self.reqs_not_processed: set[ReqId] = set()
        # Heartbeat data grouped by remote engine, sent by D worker to P.
        self.heartbeat_by_engine: dict[EngineId, HeartbeatInfo] = {}
        # Push mode (D side): registration data the D worker should send to
        # P workers via NIXL notification on this step.
        self.push_registrations: dict[ReqId, dict[str, Any]] = {}
        # Push mode (P side): newly finished request blocks to be matched
        # against pending D registrations on the P worker.
        self.push_finished_blocks: dict[ReqId, BlockIds] = {}
        # Push mode (P side): the router's transfer_id of push_finished_blocks
        # requests, when it set one (else they pair by base request id).
        self.push_finished_transfer_ids: dict[ReqId, TransferId] = {}
        # Push mode (P side): KV checksums of push_finished_blocks requests,
        # sent to D on the WRITE completion notif.
        self.push_finished_kv_checksums: dict[ReqId, bytes] = {}
        # Push mode (P side): requests whose earlier `push_finished_blocks`
        # entry is withdrawn (e.g. preempted after an early announcement).
        self.push_revoked_blocks: set[ReqId] = set()
        # K31 VLLM_K31_PUSH_F1 (P side): requests of push_finished_blocks whose
        # push takes the F1 path (k31_push_f1.py), decided by the scheduler.
        self.k31_f1_reqs: set[ReqId] = set()
        # DCP pair mode (D side): the blocks each finished pull exchanges with
        # the partner rank, run by finalize_loaded_kv before the next forward.
        self.reqs_to_pair_exchange: dict[ReqId, list[PairUnit]] = {}
        # K31 hetero-DCP debug gate (VLLM_K31_HDCP_CKSUM, P side): finished
        # requests' block ids per group and computed token count.
        self.k31_hdcp_cksum: dict[ReqId, tuple[list[list[int]], int]] = {}
        # K31 early pull fence (VLLM_K31_PULL_EARLY_FENCE, D side, pull): this
        # step's sequence number (SchedulerOutput.step_seq) and, per pull of
        # reqs_to_recv, the step whose pre-forward fence its READ waits for
        # (the oldest step not yet processed when this one was built). A pull
        # absent from the map keeps this step's own fence.
        self.k31_step_seq: int | None = None
        self.k31_recv_fence_seq: dict[ReqId, int] = {}

    def _add_new_req(
        self,
        local_block_ids: BlockIds,
        kv_transfer_params: dict[str, Any],
        local_num_computed_blocks: tuple[int, ...] = (),
        awaiting_kvs: bool = False,
    ) -> ReqMeta:
        return ReqMeta(
            local_block_ids=local_block_ids,
            local_physical_block_ids=local_block_ids,
            # P workers don't need to receive these from proxy here.
            tp_size=kv_transfer_params.get("tp_size", 1),
            dcp_size=kv_transfer_params.get("dcp_size", 1),
            remote_block_size=kv_transfer_params.get("remote_block_size"),
            pp_size=kv_transfer_params.get("pp_size", 1),
            local_num_computed_blocks=local_num_computed_blocks,
            awaiting_kvs=awaiting_kvs,
        )

    def add_new_req_to_save(
        self,
        request_id: ReqId,
        local_block_ids: BlockIds,
        kv_transfer_params: dict[str, Any],
    ):
        self.reqs_to_save[request_id] = self._add_new_req(
            local_block_ids, kv_transfer_params
        )

    def add_new_req_to_recv(
        self,
        request_id: ReqId,
        local_block_ids: BlockIds,
        kv_transfer_params: dict[str, Any],
        local_num_computed_blocks: tuple[int, ...] = (),
        awaiting_kvs: bool = False,
    ):
        req = self._add_new_req(
            local_block_ids,
            kv_transfer_params,
            local_num_computed_blocks,
            awaiting_kvs,
        )
        req.remote = RemoteMeta(
            block_ids=kv_transfer_params["remote_block_ids"],
            engine_id=kv_transfer_params["remote_engine_id"],
            request_id=kv_transfer_params["remote_request_id"],
            host=kv_transfer_params["remote_host"],
            port=kv_transfer_params["remote_port"],
            blocks_expiry_time=kv_transfer_params.get("remote_blocks_expiry_time"),
            num_tokens=kv_transfer_params.get("remote_num_tokens"),
            registration_generation=kv_transfer_params.get(
                "remote_registration_generation", 0
            ),
            sub_blocks=kv_transfer_params.get("remote_sub_blocks", 1),
        )
        self.reqs_to_recv[request_id] = req
