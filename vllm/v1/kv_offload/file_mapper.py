# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import json
from collections.abc import Callable, Iterable

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    canonical_format_id,
)
from vllm.v1.kv_offload.base import (
    OffloadingSpec,
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
)

_BASE_PATH_HASH_LEN = 12
_CONFIG_FILENAME = "config.json"


class FileMapper:
    """FileMapper maps KV blocks (given by their hash) to file names."""

    def __init__(
        self,
        root_dir: str,
        model_name: str,
        tokens_per_hash: int,
        blocks_per_file: int,
        tp_size: int,
        pp_size: int,
        pcp_size: int,
        dcp_size: int,
        rank: int,
        dtype: str,
        kv_cache_groups: list[dict] | None = None,
        inference_engine: str = "vllm",
        parallel_agnostic: bool = False,
        replicated_layout: bool = False,
        canonical_format: str | None = None,
        kv_cache_layout: str | None = None,
        source_tp_namespace: bool = False,
        source_tp_candidates: tuple[int, ...] = (),
    ):
        """Initialize the file mapper. Each worker constructs its own, but
        `config.json` is shared across workers since rank lives outside the hash.
        When `parallel_agnostic=True`, tp/pp/pcp/dcp are forced to 1 and rank
        to 0 so multiple parallelism layouts collapse into the same folder.

        `source_tp_namespace` collapses the topology in the same way for
        canonical pages whose byte layout is bound to the writer's TP (GDN is
        stored rank-major): the storage namespace is shared across TP sizes,
        and the writer TP that selects the page layout moves into the file
        name (`_tp<n>` instead of `_r<n>`).
        """
        # Writer TP of this engine's canonical pages, captured before the
        # topology is collapsed into the namespace identity.
        self.source_tp: int | None = tp_size if source_tp_namespace else None
        candidate_tps = tuple(
            dict.fromkeys(
                (tp_size, *(tp for tp in sorted(source_tp_candidates) if tp > 0))
            )
        )
        self.source_tp_candidates: tuple[int, ...] = (
            candidate_tps if source_tp_namespace and source_tp_candidates else ()
        )
        if parallel_agnostic or source_tp_namespace:
            tp_size = pp_size = pcp_size = dcp_size = 1
            rank = 0
        self.rank: int = rank
        self.fields: dict = {
            "model_name": model_name,
            "tokens_per_hash": tokens_per_hash,
            "blocks_per_file": blocks_per_file,
            "tp_size": tp_size,
            "pp_size": pp_size,
            "pcp_size": pcp_size,
            "dcp_size": dcp_size,
            "dtype": str(dtype),
            "kv_cache_groups": kv_cache_groups or [],
            "inference_engine": inference_engine,
        }
        if not parallel_agnostic:
            self.fields["parallel_agnostic"] = False
        # Only written when True so existing deployments' hashed fields are
        # unchanged (False is the historical default and must not appear).
        if replicated_layout:
            self.fields["replicated_layout"] = True
        # Rank-major canonical pages share one namespace across TP sizes even
        # though their bytes are TP-bound; mark it so the hashed identity never
        # collides with a portable canonical layout.
        if source_tp_namespace:
            self.fields["source_tp_namespace"] = True
        # The canonical byte format is not interchangeable with the direct
        # layout (or with other canonical format versions/families), so its
        # identity participates in the storage namespace.
        if canonical_format is not None:
            self.fields["canonical_format"] = canonical_format
        else:
            if kv_cache_layout is None:
                raise ValueError(
                    "KV cache layout has not been resolved; the direct page "
                    "format records it in the storage namespace."
                )
            self.fields["kv_cache_layout"] = kv_cache_layout
            # Raise when the position of a page in a file changes. Version 1 is the
            # CPU row layout. Direct FS files without a version can have another.
            self.fields["file_layout_version"] = 1
        self.base_path: str = self._compute_base_path(root_dir, self.fields)

    @classmethod
    def from_offloading_spec(
        cls,
        root_dir: str,
        offloading_spec: OffloadingSpec,
        blocks_per_file: int = 1,
        parallel_agnostic: bool = False,
        source_tp_namespace: bool = False,
    ) -> "FileMapper":
        """Build a FileMapper from an OffloadingSpec.

        `parallel_agnostic` opts into collapsing the topology for a portable
        canonical page. `source_tp_namespace` additionally opts tiers that can
        read a TP-bound canonical page (`cross_tp_runs`) into sharing the
        namespace across TP sizes, with the writer TP carried in the name.
        """
        config = offloading_spec.config
        parallel = config.parallel
        parallel_agnostic = parallel_agnostic and (
            parallel.is_parallelism_agnostic or config.replicated_layout
        )
        # The bytes depend on which pipeline stage holds which layers, except in
        # layouts shared across parallelism sizes.
        kv_cache_groups = [
            {
                "tokens_per_block": group.tokens_per_block,
                "layer_names": list(
                    group.layer_names
                    if parallel_agnostic
                    else group.stage_layer_names or group.layer_names
                ),
            }
            for group in config.groups
        ]
        canonical_format = None
        if config.canonical_layout:
            assert config.kv_cache_layout is not None
            canonical_format = canonical_format_id(
                config.kv_cache_layout, config.canonical_state_formats
            )
        # Rank-major canonical pages are TP-bound, so they share the namespace
        # only with tiers that can re-map another writer's TP.
        rank_major = source_tp_namespace and config.canonical_gdn_rank_major
        if rank_major:
            # A short read may invalidate an otherwise valid writer's file.
            # Isolate incompatible rows before lookup, including old formats.
            row_size = getattr(offloading_spec, "kv_bytes_per_chunk", None)
            if type(row_size) is not int or row_size <= 0:
                raise ValueError("Rank-major GDN requires a positive row size")
            canonical_format = f"{canonical_format}-row{row_size}"
        return cls(
            root_dir=root_dir,
            model_name=config.model.name,
            tokens_per_hash=config.cache.tokens_per_hash,
            blocks_per_file=blocks_per_file,
            tp_size=parallel.tp_size,
            pp_size=parallel.pp_size,
            pcp_size=parallel.pcp_size,
            dcp_size=parallel.dcp_size,
            rank=parallel.rank,
            dtype=config.model.dtype,
            kv_cache_groups=kv_cache_groups,
            parallel_agnostic=parallel_agnostic,
            replicated_layout=(parallel_agnostic and config.replicated_layout),
            canonical_format=canonical_format,
            kv_cache_layout=config.kv_cache_layout,
            source_tp_namespace=rank_major,
            source_tp_candidates=(
                config.canonical_gdn_tp_candidates if rank_major else ()
            ),
        )

    def get_file_name(self, key: OffloadKey, source_tp: int | None = None) -> str:
        """Map an OffloadKey to <base>_r<rank>/<hhh>/<hh>_g<group_idx>/<hash>.bin.

        With a source-TP namespace the prefix is `<base>_tp<source_tp>`
        instead: `source_tp` names the TP whose canonical layout the page is
        stored in, defaulting to this engine's own TP.
        """
        if self.source_tp is None:
            if source_tp is not None:
                raise ValueError("source_tp requires a source-tp namespace")
            return self._get_file_name(key, self.rank)
        tp = self.source_tp if source_tp is None else source_tp
        if tp not in self.source_tp_candidates:
            raise ValueError(
                f"TP {tp} is not a compatible GDN canonical writer for this "
                f"engine (candidates: {self.source_tp_candidates})"
            )
        return self._get_file_name(key, source_tp=tp)

    def lookup_writer_tps(
        self, keys: list[OffloadKey], exists: Callable[[list[str]], Iterable[bool]]
    ) -> list[int | None]:
        """Probe local pages first, then batch other writers only for misses."""
        local, *others = self.source_tp_candidates
        hits = exists([self.get_file_name(key) for key in keys])
        writers = [local if hit else None for _, hit in zip(keys, hits, strict=True)]
        missing = [i for i, tp in enumerate(writers) if tp is None]
        if not missing or not others:
            return writers

        paths = [
            self.get_file_name(keys[i], source_tp=tp) for i in missing for tp in others
        ]
        for j, (_, hit) in enumerate(zip(paths, exists(paths), strict=True)):
            if hit:
                row, col = divmod(j, len(others))
                i = missing[row]
                if writers[i] is None:
                    writers[i] = others[col]
        return writers

    @property
    def ranks(self) -> range:
        """Every rank of this engine."""
        f = self.fields
        # DCP splits KV across the TP ranks, so it adds no ranks of its own.
        num_ranks = f["tp_size"] * f["pp_size"] * f["pcp_size"]
        # Ranks are laid out replica-major (e.g. DP with external_launcher), so
        # this engine's ranks start at the first multiple of num_ranks.
        first = self.rank - self.rank % num_ranks
        return range(first, first + num_ranks)

    def get_file_names(self, keys: Iterable[OffloadKey], rank: int) -> list[str]:
        """File names of `keys` for one rank."""
        return [self._get_file_name(key, rank) for key in keys]

    def _get_file_name(
        self, key: OffloadKey, rank: int = 0, source_tp: int | None = None
    ) -> str:
        hash_hex = get_offload_block_hash(key).hex()
        group_idx = get_offload_group_idx(key)
        subfolder1, subfolder2 = hash_hex[:3], hash_hex[3:5]
        prefix = f"_r{rank}" if source_tp is None else f"_tp{source_tp}"
        return (
            f"{self.base_path}{prefix}"
            f"/{subfolder1}/{subfolder2}_g{group_idx}/{hash_hex}.bin"
        )

    def get_run_config(self) -> dict:
        return dict(self.fields)

    def get_config_file_path(self) -> str:
        return f"{self.base_path}/{_CONFIG_FILENAME}"

    @staticmethod
    def _compute_base_path(root_dir: str, fields: dict) -> str:
        """Layout: <root_dir>/<safe_model_name>_<sha256-prefix>/.
        safe_model_name replaces '/' with '_' so HuggingFace IDs don't nest.
        """
        canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[
            :_BASE_PATH_HASH_LEN
        ]
        safe_model_name = fields["model_name"].replace("/", "_")
        return f"{root_dir}/{safe_model_name}_{digest}"
