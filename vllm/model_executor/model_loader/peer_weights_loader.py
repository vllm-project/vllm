# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load an engine's weights from a live peer engine (`--load-format peer_weights`)."""

import contextlib
import dataclasses
import functools
import gc
import threading
import time
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn as nn

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.config.peer_weights import (
    PeerWeightsConfig,
    parse_peer_addresses,
    resolve_token,
)
from vllm.logger import init_logger
from vllm.model_executor.layers import rotary_embedding
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import (
    build_model_from_processed_weights,
    initialize_model,
)
from vllm.preload.peer_weights.compile_caches import pull_caches_from_peer
from vllm.preload.peer_weights.session import (
    EPLB_PREFIX,
    EngineWeightSeed,
    PeerWeightsSession,
    build_cache_key,
    host_buffer,
    rank_layout,
)
from vllm.preload.protocol import check_ipc_platform_support, check_ipc_quant_support
from vllm.preload.transport import SeedConfig, SeedTransport
from vllm.preload.weight_seed.core import (
    MOONCAKE_BACKEND,
    acknowledge_lease,
    get_mover,
    parse_seed_backend,
)
from vllm.preload.weight_seed.mooncake import MooncakeMover
from vllm.preload.weight_seed.utils import (
    SLAB_MAX_BYTES,
    allocate_storages,
    rebuild_tensors,
)
from vllm.utils.torch_utils import set_default_torch_dtype

logger = init_logger(__name__)

_CACHE_PULL_TIMEOUT_S = 60.0
_OVERLAP_MIN_BYTES = SLAB_MAX_BYTES
_OVERLAP_SUFFIXES = ("weight", "weight_scale", "weight_scale_inv")


class PeerWeightsModelLoader(BaseModelLoader):
    """Copy a running peer engine's weights instead of reading the checkpoint."""

    def __init__(self, load_config: LoadConfig) -> None:
        super().__init__(load_config)
        extra = (
            load_config.model_loader_extra_config
            if isinstance(load_config.model_loader_extra_config, dict)
            else {}
        )
        self.is_draft = bool(extra.get("is_draft", False))
        self.token = resolve_token()
        self._times: dict[str, float] = {}
        self._session: PeerWeightsSession | None = None
        self._apply_config(PeerWeightsConfig())

    def _apply_config(self, cfg: PeerWeightsConfig) -> None:
        self.addresses = parse_peer_addresses(cfg.peers)
        self.ranks_per_node = cfg.ranks_per_node
        self.backends = cfg.backends
        self.fallback = cfg.fallback
        self.timeout_s = cfg.timeout_s
        self.rdma_gbps = float(cfg.rdma_gbps or 0.0)
        self.overlap = cfg.overlap
        self.compile_caches = cfg.compile_caches
        self.slab = cfg.slab
        self._gbps = self.rdma_gbps

    @contextlib.contextmanager
    def _timed(self, step: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._times[step] = self._times.get(step, 0.0) + time.perf_counter() - t0

    def download_model(self, model_config: ModelConfig) -> None:
        return None

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        raise NotImplementedError("peer_weights does not support weight reload")

    def load_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ) -> nn.Module:
        check_ipc_platform_support()
        if (pw_cfg := getattr(vllm_config, "peer_weights_config", None)) is not None:
            self._apply_config(pw_cfg)

        session = PeerWeightsSession.current()
        self._session = session
        role = "draft" if self.is_draft else "target"
        key = build_cache_key(vllm_config, model_config, is_draft=self.is_draft)
        target_source = session.target_source if session is not None else None

        if self.is_draft and not target_source:
            logger.info("Loading the draft from disk: the target was not copied")
        elif vllm_config.parallel_config.enable_elastic_ep:
            logger.warning(
                "peer_weights does not support elastic EP; loading from disk"
            )
        else:
            comp = vllm_config.compilation_config
            saved: list[tuple[dict[Any, Any], dict[Any, Any]]] = [
                (live, dict(live))
                for live in (comp.static_forward_context, rotary_embedding._ROPE_DICT)
            ]
            moe_layers = list(comp.static_all_moe_layers)
            try:
                if self.is_draft:
                    assert target_source is not None
                    model = self._load_draft(
                        key, target_source, vllm_config, model_config, prefix
                    )
                    if session is not None and session.draft_cache_key is None:
                        session.draft_cache_key = key
                    return model
                return self._load_target(key, vllm_config, model_config, prefix)
            except Exception as e:
                if not self.fallback and not self.is_draft:
                    raise
                logger.warning(
                    "Could not copy the %s weights from a peer (%s); loading from disk",
                    role,
                    e,
                )
            for live, before in saved:
                live.clear()
                live.update(before)
            comp.static_all_moe_layers[:] = moe_layers
            gc.collect()
            torch.accelerator.empty_cache()

        fallback = dataclasses.replace(
            self.load_config, load_format="auto", model_loader_extra_config={}
        )
        model = DefaultModelLoader(fallback).load_model(
            vllm_config=vllm_config, model_config=model_config, prefix=prefix
        )
        if self.is_draft and session is not None and session.draft_cache_key is None:
            session.draft_cache_key = key
        return model

    def _peer_address(self, rank: int) -> tuple[str, int]:
        """Resolve static `host:base_port` to this rank's in-process seed port."""
        if not self.addresses:
            raise ValueError("peer_weights requires static `peers`")
        per_node = int(
            self.ranks_per_node
            or (
                torch.accelerator.device_count()
                if torch.accelerator.is_available()
                else 1
            )
            or 1
        )
        node_idx = 0 if len(self.addresses) == 1 else rank // per_node
        if node_idx >= len(self.addresses):
            raise ValueError(
                f"No static peer address for rank {rank} "
                f"(node_idx={node_idx}, peers={len(self.addresses)})"
            )
        host, base_port = self.addresses[node_idx]
        return host, base_port + (rank % per_node)

    @contextlib.contextmanager
    def _compile_cache_pull(self, address: tuple[str, int]):
        if not self.compile_caches or self.is_draft:
            yield
            return
        from vllm.distributed.parallel_state import get_world_group

        group = get_world_group()
        pull: threading.Thread | None = None
        if not group.local_rank:

            def _pull() -> None:
                try:
                    summary = pull_caches_from_peer(
                        *address, token=self.token, timeout_s=_CACHE_PULL_TIMEOUT_S
                    )
                    logger.info("Took the source's compile caches (%s)", summary)
                except Exception as e:
                    logger.warning(
                        "Could not take the source's compile caches (%s); "
                        "compiling as usual",
                        e,
                    )

            pull = threading.Thread(
                target=_pull, name="peer-compile-caches", daemon=True
            )
            pull.start()
        try:
            yield
        finally:
            if pull is not None:
                pull.join(timeout=_CACHE_PULL_TIMEOUT_S)
                if pull.is_alive():
                    logger.warning(
                        "Compile caches still arriving after %.0f s; "
                        "compiling meanwhile",
                        _CACHE_PULL_TIMEOUT_S,
                    )
            if group.world_size > 1:
                group.barrier()

    def _load_target(
        self,
        key: dict[str, Any],
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str,
    ) -> nn.Module:
        rank, _ = rank_layout()
        self._times = {}
        address = self._peer_address(rank)
        with self._compile_cache_pull(address):
            return self._load_from(
                address, self.backends, key, vllm_config, model_config, prefix
            )

    def _load_draft(
        self,
        key: dict[str, Any],
        source: dict[str, Any],
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str,
    ) -> nn.Module:
        self._times = {}
        overlap, gbps = self.overlap, self._gbps
        self.overlap, self._gbps = False, source["gbps"]
        try:
            return self._load_from(
                source["address"],
                [source["backend"]],
                key,
                vllm_config,
                model_config,
                prefix,
            )
        finally:
            self.overlap, self._gbps = overlap, gbps

    def _load_from(
        self,
        address: tuple[str, int],
        backends: list[str],
        key: dict[str, Any],
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str,
    ) -> nn.Module:
        role = "draft" if self.is_draft else "target"
        rank, _ = rank_layout()
        transport = SeedTransport(seed_config=SeedConfig(token=self.token))
        seed_client = EngineWeightSeed()
        built: dict[str, Any] = {}
        errors: list[str] = []
        for backend in backends:
            reply: dict[str, Any] = {}
            acked = False
            try:
                fetched = transport.fetch(
                    seed_client,
                    {
                        "role": role,
                        "rank": rank,
                        "model": getattr(model_config, "model", ""),
                        "cache_config": key,
                        "seed_backend": backend,
                    },
                    source=address,
                    timeout_s=self.timeout_s,
                )
                if fetched is None:
                    raise RuntimeError(f"peer has no {role} weights for rank {rank}")
                reply, error = fetched, None
            except Exception as e:
                error = e
            try:
                self._agree(error)
                if not built:
                    with self._timed("meta model"):
                        built["model"] = self._init_meta(
                            vllm_config, model_config, prefix, on_device=self.is_draft
                        )
                    with self._timed("shared host tables"):
                        built["shared"] = self._shared_host_tables(
                            built["model"], reply["manifest"]
                        )
                    with self._timed("local tables"):
                        built["local"] = self._local_tables(
                            built["model"], reply["manifest"]
                        )
                model = built["model"]
                shared = _index_shared(built["shared"], reply["manifest"])
                local = _index_shared(built["local"], reply["manifest"])
                started = time.perf_counter()
                buffers, deferred = self._copy(reply, backend, shared, local)
                acked = True
                if deferred is None:
                    self._agree(self._check_unmoved(transport, address, reply))
            except Exception as e:
                errors.append(f"{backend}: {e}")
                continue
            finally:
                if "lease_id" in reply and not acked:
                    self._release_lease(transport, address, reply)

            self._log_copy(
                role,
                rank,
                address,
                backend,
                reply,
                buffers,
                shared,
                deferred,
                time.perf_counter() - started,
            )
            try:
                with self._timed("install"):
                    model = self._install(
                        vllm_config,
                        model,
                        model_config,
                        prefix,
                        reply,
                        buffers,
                        shared,
                        local,
                    )
                if deferred is not None:
                    seed = (
                        reply["seed"]
                        if backend == MOONCAKE_BACKEND
                        else reply.get("host_seed")
                    )
                    pending = MooncakeMover().copy_into_async(
                        seed,
                        buffers,
                        deferred,
                        rdma_gbps=self._gbps,
                        on_transfer_complete=functools.partial(
                            self._check_unmoved, transport, address, reply
                        ),
                        agree=self._agree,
                    )
                    if self._session is not None:
                        self._session.pending_copy = pending
                    else:
                        pending.wait()
            except Exception:
                if deferred is not None and "lease_id" in reply:
                    self._release_lease(transport, address, reply)
                raise
            logger.info(
                "Peer load steps of %s rank %d: %s",
                role,
                rank,
                ", ".join(f"{s} {t:.1f} s" for s, t in self._times.items()),
            )
            if not self.is_draft and self._session is not None:
                self._session.target_source = {
                    "address": address,
                    "backend": backend,
                    "gbps": self._gbps,
                }
            return model
        raise RuntimeError("; ".join(errors) or "no backend")

    def _release_lease(
        self, transport: SeedTransport, address: tuple[str, int], reply: dict[str, Any]
    ) -> None:
        with contextlib.suppress(Exception):
            acknowledge_lease(
                transport,
                lease_id=reply["lease_id"],
                role=reply.get("role"),
                source=address,
                timeout_s=self.timeout_s,
            )

    @staticmethod
    def _log_copy(
        role: str,
        rank: int,
        address: tuple[str, int],
        backend: str,
        reply: dict[str, Any],
        buffers: list[torch.Tensor],
        shared: dict[int, Any],
        deferred: list[int] | None,
        elapsed: float,
    ) -> None:
        storages = reply["manifest"]["storages"]
        gpu = sum(s["nbytes"] for s in storages if s["device"] == "cuda")
        host = sum(s["nbytes"] for s in storages if s["device"] == "cpu")
        later = sum(buffers[i].numel() for i in deferred) if deferred else 0
        suffix = (
            f"; {later / 2**30:.2f} GiB follows during warmup"
            if deferred is not None
            else ""
        )
        logger.info(
            "Copied %s rank %d from %s:%d over %s in %.2f s: GPU %.2f GiB, "
            "host %.2f GiB (%d shared table(s))%s",
            role,
            rank,
            *address,
            backend,
            elapsed,
            gpu / 2**30,
            host / 2**30,
            len(shared),
            suffix,
        )

    def _check_unmoved(
        self, transport: SeedTransport, address: tuple[str, int], reply: dict[str, Any]
    ) -> Exception | None:
        try:
            ack = acknowledge_lease(
                transport,
                lease_id=reply.get("lease_id"),
                role=reply.get("role"),
                source=address,
                timeout_s=self.timeout_s,
            )
        except Exception as e:
            if reply.get("weights_version") is None:
                logger.debug("Lease acknowledgement failed", exc_info=True)
                return None
            return RuntimeError(f"could not check the source's weights version: {e}")
        if ack is not None and not ack.get("version_ok", True):
            return RuntimeError(
                "the source moved experts during the copy "
                f"({reply.get('weights_version')} -> {ack.get('weights_version')})"
            )
        return None

    @staticmethod
    def _agree(error: Exception | None) -> None:
        from vllm.distributed.parallel_state import get_world_group

        group = get_world_group()
        outcome = None if error is None else repr(error)
        outcomes: list[str | None] = [outcome]
        if group.world_size > 1:
            outcomes = [None] * group.world_size
            torch.distributed.all_gather_object(
                outcomes, outcome, group=group.cpu_group
            )
        if failed := [f"{r}: {e}" for r, e in enumerate(outcomes) if e is not None]:
            raise RuntimeError("peer copy failed on rank(s) " + "; ".join(failed))

    @staticmethod
    def _init_meta(
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str,
        on_device: bool = False,
    ) -> nn.Module:
        dev = (
            torch.device("cuda", torch.accelerator.current_device_index())
            if on_device
            else torch.device("meta")
        )
        with set_default_torch_dtype(cast(torch.dtype, model_config.dtype)), dev:
            model = initialize_model(
                vllm_config=vllm_config, model_config=model_config, prefix=prefix
            )
        check_ipc_quant_support(model)
        return model

    @staticmethod
    def _shared_host_tables(
        model: nn.Module, manifest: dict[str, Any]
    ) -> dict[str, tuple[torch.Tensor, nn.Module, Any]]:
        tables: dict[str, tuple[torch.Tensor, nn.Module, Any]] = {}
        for name, module in model.named_modules():
            if not (
                getattr(module, "dp_shared_memory", False)
                and getattr(module, "cpu_offload", False)
                and not getattr(module, "peer_rows", 0)
            ):
                continue
            if (view := manifest["tensors"].get(f"{name}.weight")) is None:
                continue
            from vllm.distributed.parallel_state import get_engram_dp_group
            from vllm.models.deepseek_v41.common.engram import DPSharedEngramStorage

            engram_dp = get_engram_dp_group()
            assert engram_dp is not None
            storage = DPSharedEngramStorage(
                module.part_num_embeddings,
                module.dim,
                module.block_size,
                engram_dp,
                getattr(module, "packed_fp4", False),
            )
            nbytes = manifest["storages"][view["storage"]]["nbytes"]
            table = torch.empty(0, dtype=torch.uint8).set_(
                storage.weight.untyped_storage()
            )
            if storage.weight.storage_offset() or table.numel() < nbytes:
                raise RuntimeError(f"Shared table of {name} does not match the peer")
            tables[f"{name}.weight"] = (table[:nbytes], module, storage)
        return tables

    @staticmethod
    def _local_tables(
        model: nn.Module, manifest: dict[str, Any]
    ) -> dict[str, tuple[torch.Tensor, nn.Module, str]]:
        tables: dict[str, tuple[torch.Tensor, nn.Module, str]] = {}
        for name, module in model.named_modules():
            if (view := manifest["tensors"].get(f"{name}.weight")) is None:
                continue
            nbytes = manifest["storages"][view["storage"]]["nbytes"]
            if getattr(module, "peer_rows", 0) and hasattr(
                module, "allocate_peer_buffer"
            ):
                buf, kind = module.allocate_peer_buffer(), "symmetric"
            elif (
                getattr(module, "use_thp", False)
                and getattr(module, "cpu_offload", False)
                and not getattr(module, "dp_shared_memory", False)
            ):
                from vllm.models.deepseek_v41.common.engram import (
                    _allocate_huge_page_storage,
                )

                buf, kind = _allocate_huge_page_storage(nbytes), "thp"
                if buf is None:
                    continue
                module._packed = buf
            else:
                continue
            if buf.numel() < nbytes:
                raise RuntimeError(
                    f"The {kind} table of {name} does not match the peer"
                )
            tables[f"{name}.weight"] = (buf[:nbytes], module, kind)
        return tables

    def _allocate(
        self, manifest: dict[str, Any], shared: dict[int, Any], local: dict[int, Any]
    ) -> list[torch.Tensor]:
        device = torch.device("cuda", torch.accelerator.current_device_index())
        preallocated = {
            **{i: entry[0] for i, entry in shared.items()},
            **{i: entry[0] for i, entry in local.items()},
        }
        session = getattr(self, "_session", None)
        host_alloc: Callable[[int], torch.Tensor] = (
            session.allocate_host_buffer if session is not None else host_buffer
        )
        return allocate_storages(
            manifest["storages"],
            device,
            slab=self.slab,
            preallocated=preallocated,
            host_allocator=host_alloc,
        )

    def _copy(
        self,
        reply: dict[str, Any],
        backend: str,
        shared: dict[int, Any],
        local: dict[int, Any],
    ) -> tuple[list[torch.Tensor], list[int] | None]:
        manifest = reply["manifest"]
        storages = manifest["storages"]
        with self._timed("allocate"):
            buffers = self._allocate(manifest, shared, local)
        leader = True
        if shared:
            from vllm.distributed.parallel_state import get_engram_dp_group

            group = get_engram_dp_group()
            leader = group is None or group.rank_in_group == 0
        on_gpu = [i for i, s in enumerate(storages) if s["device"] == "cuda"]
        on_host = [
            i
            for i, s in enumerate(storages)
            if s["device"] == "cpu" and (leader or i not in shared)
        ]
        deferred = None
        if self.overlap:
            deferred = self._defer(manifest, backend, on_gpu, on_host)
            later = set(deferred)
            on_gpu = [i for i in on_gpu if i not in later]
            on_host = [i for i in on_host if i not in later]
            for i in later:
                if i not in shared:
                    buffers[i].zero_()
            torch.accelerator.synchronize()
        error: Exception | None = None
        try:
            mover = get_mover(parse_seed_backend(backend))
            primary = on_gpu + on_host if backend == MOONCAKE_BACKEND else on_gpu
            with self._timed(f"{backend} copy"):
                mover.copy_into(
                    storages,
                    reply["seed"],
                    buffers,
                    indices=primary,
                    rdma_gbps=self._gbps,
                )
            if backend != MOONCAKE_BACKEND and any(buffers[i].numel() for i in on_host):
                if not (host_seed := reply.get("host_seed")):
                    raise RuntimeError("host storages need the source's Mooncake seed")
                with self._timed("RDMA host copy"):
                    get_mover(MOONCAKE_BACKEND).copy_into(
                        storages,
                        host_seed,
                        buffers,
                        indices=on_host,
                        rdma_gbps=self._gbps,
                    )
        except Exception as e:
            error = e
        self._agree(error)
        return buffers, deferred

    def _defer(
        self,
        manifest: dict[str, Any],
        backend: str,
        on_gpu: list[int],
        on_host: list[int],
    ) -> list[int]:
        from vllm.config import get_current_vllm_config

        names: dict[int, list[str]] = {}
        for name, view in manifest["tensors"].items():
            names.setdefault(view["storage"], []).append(name)

        def weights_only(i: int) -> bool:
            return (
                manifest["storages"][i]["nbytes"] >= _OVERLAP_MIN_BYTES
                and bool(names.get(i))
                and all(
                    not n.startswith(EPLB_PREFIX) and n.endswith(_OVERLAP_SUFFIXES)
                    for n in names[i]
                )
            )

        engram = get_current_vllm_config().engram_config
        candidates = [] if (engram is not None and engram.use_thp) else list(on_host)
        if backend == MOONCAKE_BACKEND:
            candidates += on_gpu
        return [i for i in candidates if weights_only(i)]

    def _install(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        model_config: ModelConfig,
        prefix: str,
        reply: dict[str, Any],
        buffers: list[torch.Tensor],
        shared: dict[int, Any],
        local: dict[int, Any],
    ) -> nn.Module:
        manifest = reply["manifest"]
        module_names = {id(m): n for n, m in model.named_modules()}
        own = {
            f"{module_names[id(module)]}.peer_ptrs"
            for _, module, kind in local.values()
            if kind == "symmetric"
        }
        tensors = rebuild_tensors(manifest, buffers)
        eplb_maps = {
            n.removeprefix(EPLB_PREFIX): t
            for n, t in tensors.items()
            if n.startswith(EPLB_PREFIX)
        }
        if eplb_maps and self._session is not None:
            self._session.eplb_maps = eplb_maps

        def _attach_shared(_model: nn.Module) -> None:
            for _, module, storage in shared.values():
                module._shared_memory = storage
                module._weight_loader = storage.load_weight

        def _rebuild_runtime(m: nn.Module, device: torch.device) -> None:
            rebuild = getattr(m, "rebuild_runtime_state_after_ipc", None) or getattr(
                getattr(m, "language_model", None),
                "rebuild_runtime_state_after_ipc",
                None,
            )
            if rebuild is not None:
                with torch.device(device):
                    rebuild(device)

        return build_model_from_processed_weights(
            vllm_config,
            model_config,
            prefix,
            tensors,
            manifest,
            aliases=reply.get("aliases", {}),
            attrs=reply.get("attrs", {}),
            load_config=self.load_config,
            model=model,
            on_device=self.is_draft,
            preserve_param_attrs=True,
            skip_prefixes=(EPLB_PREFIX,),
            skip_names=own,
            pre_process=_attach_shared if shared else None,
            post_process=_rebuild_runtime,
        )


def _index_shared(
    tables: dict[str, tuple[torch.Tensor, nn.Module, Any]], manifest: dict[str, Any]
) -> dict[int, tuple[torch.Tensor, nn.Module, Any]]:
    shared = {}
    for name, entry in tables.items():
        if (view := manifest["tensors"].get(name)) is None:
            raise RuntimeError(f"The source has no shared table {name}")
        if manifest["storages"][view["storage"]]["nbytes"] != entry[0].numel():
            raise RuntimeError(f"Shared table {name} does not match the source")
        shared[view["storage"]] = entry
    return shared
