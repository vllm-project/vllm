# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path
from typing import Any

from pydantic import Field, field_validator, model_validator

from vllm.config.utils import CompileFactors, config
from vllm.utils.network_utils import split_host_port


def parse_peer_addresses(peers: list[str] | str) -> list[tuple[str, int]]:
    """Parse `host:port` (or `[ipv6]:port`) peer addresses."""
    items = peers.split(",") if isinstance(peers, str) else peers
    addresses: list[tuple[str, int]] = []
    for item in (entry.strip() for entry in items if entry.strip()):
        try:
            host, port = split_host_port(item)
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Expected host:port peer address, got {item!r}") from exc
        if not host or not 1 <= port <= 65535:
            raise ValueError(f"Invalid peer address: {item!r}")
        addresses.append((host, port))
    return addresses


@config
class ModelSharingConfig:
    """Configuration for copying weights from live peer vLLM engines."""

    peers: list[str] = Field(default_factory=list)
    """Peer `host:base_port` addresses (list or comma-separated)."""
    ranks_per_node: int | None = Field(default=None, ge=1)
    """Global ranks per source node (defaults to visible device count)."""
    export: bool = True
    """Export post-processed weights after loading for peers to copy."""
    port: int = Field(default=29700, ge=1, le=65535)
    """Base TCP port for this engine's in-process seed transport."""
    token_file: str | None = None
    """Path to shared-secret file (recommended mode `0600`)."""
    token: str | None = Field(default=None, repr=False)
    """Inline shared secret (mutually exclusive with `token_file`)."""
    fallback: bool = True
    """Fall back to disk when no peer can serve the weights."""

    @field_validator("peers", mode="before")
    @classmethod
    def _parse_peers(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [entry.strip() for entry in value.split(",") if entry.strip()]
        return [] if value is None else value

    @model_validator(mode="after")
    def _validate(self) -> "ModelSharingConfig":
        parse_peer_addresses(self.peers)
        if self.token is not None and self.token_file is not None:
            raise ValueError("Specify at most one of `token` or `token_file`.")
        return self

    def compile_factors(self) -> CompileFactors:
        return {}

    def resolve_token(self) -> str:
        if self.token_file is not None:
            return Path(self.token_file).expanduser().read_text("utf-8").strip()
        return self.token.strip() if self.token is not None else ""

    def peer_address(self, rank: int, device_count: int = 1) -> tuple[str, int]:
        addresses = parse_peer_addresses(self.peers)
        if not addresses:
            raise ValueError("model_sharing requires static `peers`")
        ranks_per_node = self.ranks_per_node or max(1, device_count)
        node_index = 0 if len(addresses) == 1 else rank // ranks_per_node
        if node_index >= len(addresses):
            raise ValueError(f"No static peer address for rank {rank}")
        host, base_port = addresses[node_index]
        return host, base_port + (rank % ranks_per_node)

    def listen_address(self, rank: int, device_index: int = 0) -> tuple[str, int]:
        local_offset = (
            rank % self.ranks_per_node
            if self.ranks_per_node is not None
            else device_index
        )
        return ("0.0.0.0", self.port + local_offset)
