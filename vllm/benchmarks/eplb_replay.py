# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline replay of source-conditioned expert-parallel routing traces."""

import argparse
import json
import math
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

SCHEMA_VERSION = 1
DEFAULT_MAX_TRACE_BYTES = 1 << 30
DEFAULT_MAX_IMBALANCE_REGRESSION = 0.02
KNUTH_MULTIPLIER = 2654435769

ReplicaSelection = Literal["all", "rank", "node"]

_ARRAY_NAMES = (
    "schema_version",
    "expert_counts",
    "rank_to_node",
    "physical_to_logical",
    "sample_layer_ids",
    "sample_source_ranks",
    "sample_token_indices",
    "sample_topk_ids",
    "payload_bytes",
)


def _require_integer(name: str, value: np.ndarray) -> None:
    if not np.issubdtype(value.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype, got {value.dtype}")


def _require_scalar(name: str, value: np.ndarray) -> int:
    if value.shape != ():
        raise ValueError(f"{name} must be a scalar, got shape {value.shape}")
    _require_integer(name, value)
    return int(value)


def _validate_placement(
    placement: np.ndarray,
    *,
    num_layers: int,
    num_ranks: int,
    num_experts: int,
) -> None:
    _require_integer("physical_to_logical", placement)
    if placement.ndim != 2 or placement.shape[0] != num_layers:
        raise ValueError(
            "physical_to_logical must have shape [layers, physical_experts]"
        )
    if placement.shape[1] % num_ranks != 0:
        raise ValueError("physical experts must divide evenly across ranks")
    if np.any((placement < 0) | (placement >= num_experts)):
        raise ValueError("physical_to_logical contains an invalid expert id")
    for layer in range(num_layers):
        if np.unique(placement[layer]).size != num_experts:
            raise ValueError(f"every logical expert must be placed in layer {layer}")


@dataclass(frozen=True)
class SourceExpertTrace:
    """One source-conditioned EPLB observation window.

    `expert_counts` contains exact marginal counts with shape
    `[layers, source_ranks, logical_experts]`. The sample arrays retain bounded
    per-token top-k sets for backend fanout estimates.
    """

    expert_counts: np.ndarray
    rank_to_node: np.ndarray
    physical_to_logical: np.ndarray
    sample_layer_ids: np.ndarray
    sample_source_ranks: np.ndarray
    sample_token_indices: np.ndarray
    sample_topk_ids: np.ndarray
    payload_bytes: int

    def __post_init__(self) -> None:
        arrays = {
            "expert_counts": self.expert_counts,
            "rank_to_node": self.rank_to_node,
            "physical_to_logical": self.physical_to_logical,
            "sample_layer_ids": self.sample_layer_ids,
            "sample_source_ranks": self.sample_source_ranks,
            "sample_token_indices": self.sample_token_indices,
            "sample_topk_ids": self.sample_topk_ids,
        }
        for name, value in arrays.items():
            if not isinstance(value, np.ndarray):
                raise TypeError(f"{name} must be a numpy array")
            _require_integer(name, value)

        counts = self.expert_counts
        if counts.ndim != 3:
            raise ValueError("expert_counts must have shape [layers, sources, experts]")
        num_layers, num_ranks, num_experts = counts.shape
        if min(counts.shape) <= 0:
            raise ValueError("expert_counts dimensions must be positive")
        if np.any(counts < 0):
            raise ValueError("expert_counts must be nonnegative")

        if self.rank_to_node.shape != (num_ranks,):
            raise ValueError(
                f"rank_to_node must have shape ({num_ranks},), got "
                f"{self.rank_to_node.shape}"
            )
        if np.any(self.rank_to_node < 0):
            raise ValueError("rank_to_node must be nonnegative")

        placement = self.physical_to_logical
        _validate_placement(
            placement,
            num_layers=num_layers,
            num_ranks=num_ranks,
            num_experts=num_experts,
        )

        samples = self.sample_topk_ids
        if samples.ndim != 2 or samples.shape[1] <= 0:
            raise ValueError("sample_topk_ids must have shape [samples, top_k]")
        num_samples = samples.shape[0]
        for name in (
            "sample_layer_ids",
            "sample_source_ranks",
            "sample_token_indices",
        ):
            if arrays[name].shape != (num_samples,):
                raise ValueError(
                    f"{name} must have shape ({num_samples},), got {arrays[name].shape}"
                )
        if np.any((self.sample_layer_ids < 0) | (self.sample_layer_ids >= num_layers)):
            raise ValueError("sample_layer_ids contains an invalid layer")
        if np.any(
            (self.sample_source_ranks < 0) | (self.sample_source_ranks >= num_ranks)
        ):
            raise ValueError("sample_source_ranks contains an invalid rank")
        if np.any(self.sample_token_indices < 0):
            raise ValueError("sample_token_indices must be nonnegative")
        if np.any((samples < -1) | (samples >= num_experts)):
            raise ValueError("sample_topk_ids contains an invalid expert id")
        if num_samples and np.any(np.all(samples < 0, axis=1)):
            raise ValueError("every sample must contain at least one expert")
        if self.payload_bytes <= 0:
            raise ValueError("payload_bytes must be positive")

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        max_uncompressed_bytes: int = DEFAULT_MAX_TRACE_BYTES,
    ) -> "SourceExpertTrace":
        """Load a data-only NPZ trace from a trusted producer.

        Args:
            path: Trace path.
            max_uncompressed_bytes: Limit on ZIP entry sizes, not on peak
                working memory or replay time.

        Raises:
            ValueError: If the archive or trace schema is invalid.

        """
        if max_uncompressed_bytes <= 0:
            raise ValueError("max_uncompressed_bytes must be positive")
        path = Path(path)
        try:
            archive_bytes = path.stat().st_size
        except OSError as exc:
            raise ValueError(f"failed to stat trace {path}: {exc}") from exc
        if archive_bytes > max_uncompressed_bytes:
            raise ValueError(
                f"trace archive is {archive_bytes} bytes, exceeding "
                f"the {max_uncompressed_bytes}-byte limit"
            )
        try:
            with zipfile.ZipFile(path) as archive:
                infos = archive.infolist()
                names = tuple(sorted(info.filename for info in infos))
                expected = tuple(sorted(f"{name}.npy" for name in _ARRAY_NAMES))
                if names != expected:
                    raise ValueError(
                        f"trace archive entries must be {expected}, got {names}"
                    )
                total_bytes = sum(info.file_size for info in infos)
                if total_bytes > max_uncompressed_bytes:
                    raise ValueError(
                        f"trace expands to {total_bytes} bytes, exceeding "
                        f"the {max_uncompressed_bytes}-byte limit"
                    )
        except zipfile.BadZipFile as exc:
            raise ValueError(f"trace is not a valid NPZ archive: {path}") from exc

        try:
            with np.load(path, allow_pickle=False) as data:
                names = tuple(sorted(data.files))
                expected = tuple(sorted(_ARRAY_NAMES))
                if names != expected:
                    raise ValueError(f"trace arrays must be {expected}, got {names}")
                schema_version = _require_scalar(
                    "schema_version", data["schema_version"]
                )
                if schema_version != SCHEMA_VERSION:
                    raise ValueError(
                        f"unsupported trace schema {schema_version}; "
                        f"expected {SCHEMA_VERSION}"
                    )
                payload_bytes = _require_scalar("payload_bytes", data["payload_bytes"])
                arrays = {name: data[name] for name in _ARRAY_NAMES[1:-1]}
        except (OSError, ValueError) as exc:
            if isinstance(exc, ValueError) and str(exc).startswith(
                ("trace arrays", "unsupported trace schema")
            ):
                raise
            raise ValueError(f"failed to load trace {path}: {exc}") from exc
        return cls(payload_bytes=payload_bytes, **arrays)

    def save(self, path: str | Path) -> None:
        """Write the trace without executable object serialization."""
        np.savez_compressed(
            path,
            schema_version=np.array(SCHEMA_VERSION, dtype=np.int64),
            expert_counts=self.expert_counts,
            rank_to_node=self.rank_to_node,
            physical_to_logical=self.physical_to_logical,
            sample_layer_ids=self.sample_layer_ids,
            sample_source_ranks=self.sample_source_ranks,
            sample_token_indices=self.sample_token_indices,
            sample_topk_ids=self.sample_topk_ids,
            payload_bytes=np.array(self.payload_bytes, dtype=np.int64),
        )


@dataclass(frozen=True)
class ReplayResult:
    """Communication and compute metrics for one placement."""

    rank_load: np.ndarray
    load_imbalance: float
    cross_rank_pairs: float
    cross_node_pairs: float
    linear_cross_node_bytes: float
    sampled_remote_rank_fanout: float
    sampled_remote_node_fanout: float
    sampled_cross_node_bytes_per_token: float
    sample_count: int

    def as_dict(self) -> dict[str, object]:
        return {
            "rank_load": self.rank_load.tolist(),
            "load_imbalance": self.load_imbalance,
            "cross_rank_pairs": self.cross_rank_pairs,
            "cross_node_pairs": self.cross_node_pairs,
            "linear_cross_node_bytes": self.linear_cross_node_bytes,
            "sampled_remote_rank_fanout": self.sampled_remote_rank_fanout,
            "sampled_remote_node_fanout": self.sampled_remote_node_fanout,
            "sampled_cross_node_bytes_per_token": (
                self.sampled_cross_node_bytes_per_token
            ),
            "sample_count": self.sample_count,
        }


def _candidate_replicas(
    physical: np.ndarray,
    source_rank: int,
    rank_to_node: np.ndarray,
    slots_per_rank: int,
    mode: ReplicaSelection,
) -> np.ndarray:
    owner_ranks = physical // slots_per_rank
    if mode == "all":
        return physical
    if mode == "rank":
        preferred = physical[owner_ranks == source_rank]
    elif mode == "node":
        source_node = rank_to_node[source_rank]
        preferred = physical[rank_to_node[owner_ranks] == source_node]
    else:
        raise ValueError(f"unknown replica selection mode: {mode}")
    return preferred if preferred.size else physical


def _ordered_replicas(
    physical: np.ndarray,
    source_rank: int,
    rank_to_node: np.ndarray,
    slots_per_rank: int,
    mode: ReplicaSelection,
) -> np.ndarray:
    if mode == "all":
        return physical
    owner_ranks = physical // slots_per_rank
    source_node = rank_to_node[source_rank]
    same_rank = owner_ranks == source_rank
    same_node = rank_to_node[owner_ranks] == source_node
    key = np.where(same_rank, 0, np.where(same_node, 1, 2))
    ordered = physical[np.argsort(key, kind="stable")]
    return _candidate_replicas(ordered, source_rank, rank_to_node, slots_per_rank, mode)


def _select_replica(
    physical: np.ndarray,
    token_index: int,
) -> int:
    hashed = (int(token_index) * KNUTH_MULTIPLIER) & 0xFFFFFFFF
    return int(physical[hashed % physical.size])


def _sample_destinations(
    trace: SourceExpertTrace, placement: np.ndarray, mode: ReplicaSelection
) -> Iterator[tuple[int, set[int]]]:
    slots_per_rank = placement.shape[1] // trace.rank_to_node.size
    for layer, source, token_index, experts in zip(
        trace.sample_layer_ids,
        trace.sample_source_ranks,
        trace.sample_token_indices,
        trace.sample_topk_ids,
    ):
        destinations = set()
        for expert in experts:
            if expert < 0:
                continue
            physical = np.flatnonzero(placement[layer] == expert)
            replicas = _ordered_replicas(
                physical, int(source), trace.rank_to_node, slots_per_rank, mode
            )
            destinations.add(
                _select_replica(replicas, int(token_index)) // slots_per_rank
            )
        yield int(source), destinations


def replay(
    trace: SourceExpertTrace,
    *,
    replica_selection: ReplicaSelection = "all",
    physical_to_logical: np.ndarray | None = None,
) -> ReplayResult:
    """Evaluate traffic and expected compute load under a candidate placement."""
    counts = trace.expert_counts.astype(np.float64, copy=False)
    num_layers, num_ranks, num_experts = counts.shape
    placement = (
        trace.physical_to_logical
        if physical_to_logical is None
        else physical_to_logical
    )
    _validate_placement(
        placement,
        num_layers=num_layers,
        num_ranks=num_ranks,
        num_experts=num_experts,
    )
    slots_per_rank = placement.shape[1] // num_ranks
    rank_load = np.zeros((num_layers, num_ranks), dtype=np.float64)
    cross_rank_pairs = 0.0
    cross_node_pairs = 0.0

    for layer in range(num_layers):
        for source in range(num_ranks):
            source_node = trace.rank_to_node[source]
            for expert in range(num_experts):
                count = counts[layer, source, expert]
                if count == 0:
                    continue
                physical = np.flatnonzero(placement[layer] == expert)
                physical = _candidate_replicas(
                    physical,
                    source,
                    trace.rank_to_node,
                    slots_per_rank,
                    replica_selection,
                )
                owners = physical // slots_per_rank
                per_replica = count / physical.size
                np.add.at(rank_load[layer], owners, per_replica)
                cross_rank_pairs += per_replica * np.count_nonzero(owners != source)
                cross_node_pairs += per_replica * np.count_nonzero(
                    trace.rank_to_node[owners] != source_node
                )

    mean_load = rank_load.mean(axis=1).sum()
    load_imbalance = (
        float(rank_load.max(axis=1).sum() / mean_load) if mean_load else 1.0
    )

    remote_rank_fanout = 0
    remote_node_fanout = 0
    for source, destinations in _sample_destinations(
        trace, placement, replica_selection
    ):
        remote_ranks = {rank for rank in destinations if rank != source}
        source_node = trace.rank_to_node[source]
        remote_nodes = {
            int(trace.rank_to_node[rank])
            for rank in destinations
            if trace.rank_to_node[rank] != source_node
        }
        remote_rank_fanout += len(remote_ranks)
        remote_node_fanout += len(remote_nodes)

    sample_count = trace.sample_topk_ids.shape[0]
    divisor = sample_count or 1
    rank_fanout = remote_rank_fanout / divisor
    node_fanout = remote_node_fanout / divisor
    return ReplayResult(
        rank_load=rank_load,
        load_imbalance=load_imbalance,
        cross_rank_pairs=cross_rank_pairs,
        cross_node_pairs=cross_node_pairs,
        linear_cross_node_bytes=cross_node_pairs * trace.payload_bytes,
        sampled_remote_rank_fanout=rank_fanout,
        sampled_remote_node_fanout=node_fanout,
        sampled_cross_node_bytes_per_token=node_fanout * trace.payload_bytes,
        sample_count=sample_count,
    )


@dataclass(frozen=True)
class DispatchLayoutComparison:
    sample_count: int
    rank_mismatch_rows: int
    node_mismatch_rows: int
    predicted_remote_node_sends: int
    observed_remote_node_sends: int


def compare_dispatch_layout(
    trace: SourceExpertTrace, observed_rank_mask: np.ndarray
) -> DispatchLayoutComparison:
    """Compare captured-placement replay against sample-aligned rank membership.

    Each boolean row describes the ranks selected for the corresponding trace
    sample, including the source rank if it is a destination. Compare remote
    node membership after deduplication, separately from rank membership.
    """
    sample_count = len(trace.sample_topk_ids)
    if not sample_count:
        raise ValueError("dispatch comparison requires at least one sampled row")
    if (
        observed_rank_mask.shape != (sample_count, trace.rank_to_node.size)
        or observed_rank_mask.dtype != np.bool_
    ):
        raise ValueError(
            "observed_rank_mask must be boolean with shape [samples, ranks]"
        )

    rank_mismatches = node_mismatches = predicted_sends = observed_sends = 0
    predicted = _sample_destinations(trace, trace.physical_to_logical, "all")
    for (source, ranks), observed in zip(predicted, observed_rank_mask):
        observed_ranks = set(np.flatnonzero(observed))
        rank_mismatches += ranks != observed_ranks
        source_node = trace.rank_to_node[source]
        predicted_nodes = {trace.rank_to_node[r] for r in ranks} - {source_node}
        observed_nodes = {trace.rank_to_node[r] for r in observed_ranks} - {source_node}
        node_mismatches += predicted_nodes != observed_nodes
        predicted_sends += len(predicted_nodes)
        observed_sends += len(observed_nodes)
    return DispatchLayoutComparison(
        sample_count, rank_mismatches, node_mismatches, predicted_sends, observed_sends
    )


@dataclass(frozen=True)
class ReplayComparison:
    """Paired metrics with an explicit compute-balance tolerance."""

    control: ReplayResult
    candidate: ReplayResult
    max_imbalance_regression: float
    relative_imbalance_change: float
    within_balance_tolerance: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "control": self.control.as_dict(),
            "candidate": self.candidate.as_dict(),
            "max_imbalance_regression": self.max_imbalance_regression,
            "relative_imbalance_change": self.relative_imbalance_change,
            "within_balance_tolerance": self.within_balance_tolerance,
        }


def compare(
    trace: SourceExpertTrace,
    *,
    replica_selection: ReplicaSelection = "all",
    physical_to_logical: np.ndarray | None = None,
    max_imbalance_regression: float = DEFAULT_MAX_IMBALANCE_REGRESSION,
) -> ReplayComparison:
    """Compare a candidate with the captured placement and all-replica hash."""
    if not math.isfinite(max_imbalance_regression) or max_imbalance_regression < 0:
        raise ValueError("max_imbalance_regression must be finite and nonnegative")
    if (
        physical_to_logical is not None
        and physical_to_logical.shape != trace.physical_to_logical.shape
    ):
        raise ValueError("candidate and control placements must have the same shape")

    control = replay(trace)
    candidate = replay(
        trace,
        replica_selection=replica_selection,
        physical_to_logical=physical_to_logical,
    )
    relative_change = (candidate.load_imbalance - control.load_imbalance) / (
        control.load_imbalance
    )
    return ReplayComparison(
        control=control,
        candidate=candidate,
        max_imbalance_regression=max_imbalance_regression,
        relative_imbalance_change=relative_change,
        within_balance_tolerance=(
            candidate.load_imbalance
            <= control.load_imbalance * (1 + max_imbalance_regression)
        ),
    )


@dataclass(frozen=True)
class MigrationCost:
    """Required rank-to-rank receives and their expert-weight payload bytes."""

    incoming_replicas: int
    incoming_bytes: int


def migration_cost(
    old_physical_to_logical: np.ndarray,
    new_physical_to_logical: np.ndarray,
    rank_to_node: np.ndarray,
    expert_bytes_per_layer: np.ndarray,
) -> MigrationCost:
    """Count each newly acquired logical expert once per destination rank."""
    _require_integer("old_physical_to_logical", old_physical_to_logical)
    _require_integer("new_physical_to_logical", new_physical_to_logical)
    _require_integer("rank_to_node", rank_to_node)
    _require_integer("expert_bytes_per_layer", expert_bytes_per_layer)
    if rank_to_node.ndim != 1 or np.any(rank_to_node < 0):
        raise ValueError("rank_to_node must be a nonnegative one-dimensional array")
    if old_physical_to_logical.shape != new_physical_to_logical.shape:
        raise ValueError("old and new placements must have the same shape")
    if old_physical_to_logical.ndim != 2:
        raise ValueError("placements must have shape [layers, physical_experts]")
    num_layers, num_physical = old_physical_to_logical.shape
    num_ranks = rank_to_node.size
    if not num_layers or not num_physical or not num_ranks or num_physical % num_ranks:
        raise ValueError("physical experts must divide evenly across ranks")
    if expert_bytes_per_layer.shape != (num_layers,):
        raise ValueError(f"expert_bytes_per_layer must have shape ({num_layers},)")
    if np.any(expert_bytes_per_layer < 0):
        raise ValueError("expert_bytes_per_layer must be nonnegative")
    if np.any(old_physical_to_logical < 0) or np.any(new_physical_to_logical < 0):
        raise ValueError("placements must contain nonnegative expert ids")
    max_expert = int(max(old_physical_to_logical.max(), new_physical_to_logical.max()))
    if max_expert >= num_physical:
        raise ValueError("placement expert ids must be smaller than physical slots")
    num_experts = max_expert + 1
    expected_experts = np.arange(num_experts)
    for layer in range(num_layers):
        if not np.array_equal(
            np.unique(old_physical_to_logical[layer]), expected_experts
        ) or not np.array_equal(
            np.unique(new_physical_to_logical[layer]), expected_experts
        ):
            raise ValueError(f"every logical expert must be placed in layer {layer}")

    slots = num_physical // num_ranks
    incoming = 0
    incoming_bytes = 0
    for layer in range(num_layers):
        for rank in range(num_ranks):
            rank_slice = slice(rank * slots, (rank + 1) * slots)
            old_experts = set(old_physical_to_logical[layer, rank_slice])
            new_experts = set(new_physical_to_logical[layer, rank_slice])
            copies = len(new_experts - old_experts)
            incoming += copies
            incoming_bytes += copies * int(expert_bytes_per_layer[layer])
    return MigrationCost(incoming, incoming_bytes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="SourceExpertTraceV1 NPZ file")
    parser.add_argument(
        "--replica-selection",
        choices=("all", "rank", "node"),
        default="all",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare the selected routing mode with the captured layout and hash",
    )
    parser.add_argument(
        "--max-imbalance-regression",
        type=float,
        help=f"Relative tolerance for --compare (default: "
        f"{DEFAULT_MAX_IMBALANCE_REGRESSION})",
    )
    parser.add_argument(
        "--max-trace-bytes",
        type=int,
        default=DEFAULT_MAX_TRACE_BYTES,
        help="Maximum uncompressed NPZ bytes (default: 1 GiB)",
    )
    args = parser.parse_args()
    tolerance = args.max_imbalance_regression
    if tolerance is not None and not args.compare:
        parser.error("--max-imbalance-regression requires --compare")
    trace = SourceExpertTrace.load(
        args.trace, max_uncompressed_bytes=args.max_trace_bytes
    )
    if args.compare:
        try:
            result = compare(
                trace,
                replica_selection=args.replica_selection,
                max_imbalance_regression=(
                    DEFAULT_MAX_IMBALANCE_REGRESSION if tolerance is None else tolerance
                ),
            ).as_dict()
        except ValueError as exc:
            parser.error(str(exc))
    else:
        result = replay(trace, replica_selection=args.replica_selection).as_dict()
    print(json.dumps(result))


if __name__ == "__main__":
    main()
