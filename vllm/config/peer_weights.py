# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any, Literal

from pydantic import Field, field_validator

from vllm import envs
from vllm.config.utils import CompileFactors, config

PeerWeightsTransport = Literal["auto", "vmm_fabric", "mooncake"]


def parse_peer_addresses(peers: list[str] | str) -> list[tuple[str, int]]:
    """Parse `host:port` (or `[ipv6]:port`) peer addresses."""
    items = peers.split(",") if isinstance(peers, str) else peers
    addresses: list[tuple[str, int]] = []
    for raw in items:
        item = raw.strip()
        if not item:
            continue
        host, sep, port_str = item.rpartition(":")
        if not sep or not host:
            raise ValueError(f"Expected host:port peer address, got {item!r}")
        addresses.append((host.strip("[]"), int(port_str)))
    return addresses


def resolve_token() -> str:
    """Return the peer-weights shared secret from `VLLM_WEIGHT_SEED_TOKEN`."""
    return envs.VLLM_WEIGHT_SEED_TOKEN


@config
class PeerWeightsConfig:
    """Configuration for copying weights from live peer vLLM engines."""

    peers: list[str] = Field(default_factory=list)
    """Static peer engine `host:base_port` addresses (one per source node, or
    comma-separated string). Each rank connects to its node's in-process seed
    transport on `base_port + local_rank`."""
    ranks_per_node: int | None = Field(default=None, ge=1)
    """Global ranks per source node when using static `peers` (defaults to
    visible device count)."""
    export: bool = True
    """Export this engine's post-processed weights (and draft, if any) after
    warmup so peer engines can copy from it."""
    seed_port: int | None = Field(default=None, ge=1, le=65535)
    """Base TCP port for this engine's in-process seed transport; each rank
    binds `seed_port + local_gpu_index` (defaults to `VLLM_WEIGHT_SEED_PORT`)."""
    transport: PeerWeightsTransport = "auto"
    """Weight transfer transport: `auto` (NVLink `vmm_fabric`, then RDMA
    `mooncake`), `vmm_fabric`, or `mooncake`."""
    overlap: bool = True
    """Overlap large RDMA weight transfers (>=64 MiB weight/scale storages)
    with engine warmup and CUDA graph capture."""
    slab: bool = True
    """Pack small GPU storages (<64 MiB) into one 4 KiB-aligned slab to cut
    RDMA memory registration overhead."""
    compile_caches: bool = False
    """Copy the source engine's compile caches over RDMA before warmup."""
    fallback: bool = True
    """Fall back to loading from disk when no peer can serve the weights
    (drafts always fall back to disk)."""
    timeout_s: float = Field(default=60.0, gt=0.0)
    """Socket timeout in seconds for peer seed control-plane requests."""
    rdma_gbps: float | None = Field(default=None, ge=0.0)
    """Per-rank RDMA read rate cap in GB/s (`None` or `0` for no cap)."""

    @field_validator("peers", mode="before")
    @classmethod
    def _parse_peers(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    def compile_factors(self) -> CompileFactors:
        """Peer-weight transfer settings do not affect compiled graphs."""
        return {}

    @property
    def has_source(self) -> bool:
        """Whether static `peers` are configured."""
        return bool(self.peers)

    @property
    def effective_seed_port(self) -> int:
        """Base TCP port for this engine's in-process seed transport."""
        return (
            self.seed_port if self.seed_port is not None else envs.VLLM_WEIGHT_SEED_PORT
        )

    @property
    def backends(self) -> list[str]:
        """Ordered transfer backends implied by `transport`."""
        if self.transport == "auto":
            return ["vmm_fabric", "mooncake"]
        return [self.transport]
