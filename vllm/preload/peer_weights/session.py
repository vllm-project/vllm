# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-worker session and in-process weight seed for peer-to-peer weight copy."""

import contextlib
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from pydantic import TypeAdapter

from vllm.config.peer_weights import PeerWeightsConfig, resolve_token
from vllm.config.utils import hash_config_cached
from vllm.logger import init_logger
from vllm.preload.peer_weights.compile_caches import CompileCacheSeed
from vllm.preload.protocol import WeightCacheKey
from vllm.preload.transport import Seedable, SeedConfig, SeedTransport
from vllm.preload.utils import (
    build_weight_cache_key,
    collect_tensors,
    export_model_attrs,
)
from vllm.preload.weight_seed import (
    MOONCAKE_BACKEND,
    PEER_IPC_BACKEND,
    VMM_FABRIC_BACKEND,
    WeightMover,
    build_manifest,
    get_mover,
)
from vllm.preload.weight_seed.core import parse_seed_backend
from vllm.preload.weight_seed.utils import seed_mismatches

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.preload.weight_seed.mooncake import PendingMooncakeCopy

logger = init_logger(__name__)

EPLB_PREFIX = "__eplb__."
DEFAULT_LEASE_TTL_S = 300.0
_MAX_CONCURRENT_PEERS = 32
_LEASE_SWEEP_INTERVAL_S = 10.0
_SETTLE_POLL_S = 0.05
_DEFAULT_SETTLE_TIMEOUT_S = 60.0
_KEY_FIELDS = frozenset(f.name for f in fields(WeightCacheKey))
_KEY_ADAPTER = TypeAdapter(WeightCacheKey)

_CURRENT_SESSION: ContextVar["PeerWeightsSession | None"] = ContextVar(
    "vllm_peer_weights_session", default=None
)


def rank_layout() -> tuple[int, int]:
    """Return `(global_rank, ranks_per_dp_replica)` of this worker."""
    from vllm.distributed import (
        get_dp_group,
        get_pp_group,
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    tp_size = get_tensor_model_parallel_world_size()
    pp = get_pp_group()
    per_dp = tp_size * pp.world_size
    rank = pp.rank_in_group * tp_size + get_tensor_model_parallel_rank()
    return get_dp_group().rank_in_group * per_dp + rank, per_dp


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return repr(value)


def build_cache_key(
    vllm_config: Any, model_config: Any, *, is_draft: bool
) -> dict[str, Any]:
    """JSON-safe shard fingerprint: `WeightCacheKey` + `eplb_redundant_experts`."""
    key = build_weight_cache_key(vllm_config, model_config, is_draft=is_draft)
    data = {k: _json_safe(v) for k, v in asdict(key).items()}
    pc = vllm_config.parallel_config
    data["eplb_redundant_experts"] = (
        pc.eplb_config.num_redundant_experts if pc.enable_eplb else None
    )
    return data


def host_buffer(
    nbytes: int, *, session: "PeerWeightsSession | None" = None
) -> torch.Tensor:
    """Pinned, GPU-mapped host bytes of exact size (without power-of-two rounding)."""
    buf = torch.empty(nbytes, dtype=torch.uint8)
    result = torch.cuda.cudart().cudaHostRegister(buf.data_ptr(), nbytes, 0)
    if int(result) != 0:
        raise RuntimeError(f"cudaHostRegister failed: {result}")
    active = session if session is not None else PeerWeightsSession.current()
    if active is not None:
        active.host_buffers.append(buf)
    return buf


def _cache_key_mismatches(
    req: Mapping[str, Any],
    src: Mapping[str, Any],
    req_model: str | None,
    src_model: str,
) -> list[str]:
    """Compare peer cache keys, preserving safetensors-absent checkpoint fallback."""
    if _KEY_FIELDS.issubset(req) and _KEY_FIELDS.issubset(src):
        req_key = _KEY_ADAPTER.validate_python({k: req[k] for k in _KEY_FIELDS})
        src_key = _KEY_ADAPTER.validate_python({k: src[k] for k in _KEY_FIELDS})
        bad = seed_mismatches(req_key, src_key, req_model or "", src_model)
        extras = (set(req) | set(src)) - _KEY_FIELDS
        return bad + [k for k in sorted(extras) if req.get(k) != src.get(k)]
    bad = [k for k in sorted(set(req) | set(src)) if req.get(k) != src.get(k)]
    if (
        "checkpoint" in bad
        and req_model
        and req.get("checkpoint") == req_model == src_model
    ):
        bad.remove("checkpoint")
    return bad


@dataclass
class _SeedEntry:
    role: str
    rank: int
    cache_config: dict[str, Any]
    model: str
    manifest: dict[str, Any]
    aliases: dict[str, str]
    attrs: dict[str, Any]
    seeds: dict[str, dict[str, Any]]
    weights_version: Callable[[], tuple[int, bool]] | None = None


@dataclass
class _LeaseRecord:
    lease_id: str
    entry_key: tuple[str, int]
    expires_at: float
    holds_eplb: bool
    initial_version: tuple[int, bool] | None = None


class EngineWeightSeed(Seedable):
    """In-process engine `Seedable` serving target/draft shards with EPLB leases."""

    kind = "weights"

    def __init__(
        self,
        *,
        lease_ttl_s: float = DEFAULT_LEASE_TTL_S,
        settle_timeout_s: float = _DEFAULT_SETTLE_TIMEOUT_S,
    ) -> None:
        self._entries: dict[tuple[str, int], _SeedEntry] = {}
        self._leases: dict[str, _LeaseRecord] = {}
        self._holds: dict[tuple[str, int], set[str]] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._closed = False
        self._lease_ttl_s = lease_ttl_s
        self._settle_timeout_s = settle_timeout_s
        self._expiry_thread: threading.Thread | None = None

    def register_entry(
        self,
        *,
        role: str,
        rank: int,
        cache_config: dict[str, Any],
        manifest: dict[str, Any],
        seeds: dict[str, dict[str, Any]],
        model: str = "",
        aliases: dict[str, str] | None = None,
        attrs: dict[str, Any] | None = None,
        weights_version: Callable[[], tuple[int, bool]] | None = None,
    ) -> None:
        entry = _SeedEntry(
            role,
            rank,
            dict(cache_config),
            model,
            manifest,
            dict(aliases or {}),
            dict(attrs or {}),
            dict(seeds),
            weights_version,
        )
        with self._lock:
            self._entries[(role, rank)] = entry
            if self._expiry_thread is None and not self._closed:
                self._expiry_thread = threading.Thread(
                    target=self._expiry_loop,
                    name="peer-weights-lease-expiry",
                    daemon=True,
                )
                self._expiry_thread.start()

    def hold_requested(self) -> bool:
        with self._lock:
            return any(self._holds.values())

    def expire_stale_leases(self, now: float | None = None) -> int:
        cutoff = time.monotonic() if now is None else now
        with self._lock:
            stale = [k for k, r in self._leases.items() if r.expires_at <= cutoff]
            for lid in stale:
                self._drop_lease_locked(lid)
            return len(stale)

    def _drop_lease_locked(self, lease_id: str) -> _LeaseRecord | None:
        rec = self._leases.pop(lease_id, None)
        if rec is not None and rec.holds_eplb:
            holds = self._holds.get(rec.entry_key)
            if holds is not None:
                holds.discard(lease_id)
                if not holds:
                    self._holds.pop(rec.entry_key, None)
        return rec

    def _expiry_loop(self) -> None:
        while not self._stop.wait(_LEASE_SWEEP_INTERVAL_S):
            self.expire_stale_leases()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._leases.clear()
            self._holds.clear()
        self._stop.set()

    def __enter__(self) -> "EngineWeightSeed":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def validate_remote(self, request: dict[str, Any]) -> None:
        if request.get("acknowledge"):
            return
        if (
            parse_seed_backend(request.get("seed_backend", MOONCAKE_BACKEND))
            == PEER_IPC_BACKEND
        ):
            raise ValueError(
                "Seed backend 'peer_ipc' requires node-local weight sharing"
            )

    def _acknowledge(self, request: dict[str, Any]) -> dict[str, Any]:
        lease_id = request.get("lease_id")
        if not isinstance(lease_id, str) or not lease_id:
            raise ValueError("Missing lease_id in acknowledgement")
        with self._lock:
            rec = self._drop_lease_locked(lease_id)
            entry = self._entries.get(rec.entry_key) if rec is not None else None
        if rec is None:
            return {"acknowledged": True, "version_ok": False, "weights_version": None}
        if entry is None or entry.weights_version is None:
            return {"acknowledged": True, "version_ok": True}
        raw = entry.weights_version()
        cur = (int(raw[0]), bool(raw[1]))
        return {
            "acknowledged": True,
            "version_ok": cur == rec.initial_version and not cur[1],
            "weights_version": list(cur),
        }

    def resolve(self, request: dict[str, Any]) -> dict[str, Any] | None:
        if request.get("acknowledge"):
            return self._acknowledge(request)
        role, rank = str(request.get("role", "target")), int(request.get("rank", 0))
        backend = parse_seed_backend(request.get("seed_backend", MOONCAKE_BACKEND))
        entry_key = (role, rank)
        with self._lock:
            if self._closed:
                raise ValueError("Weights are being released")
            entry = self._entries.get(entry_key)
            if entry is None:
                return None
            req_cfg = request.get("cache_config")
            if req_cfg is not None:
                if not isinstance(req_cfg, Mapping):
                    raise ValueError("Malformed cache_config")
                req_model = request.get("model")
                mismatched = _cache_key_mismatches(
                    req_cfg,
                    entry.cache_config,
                    req_model if isinstance(req_model, str) else None,
                    entry.model,
                )
                if mismatched:
                    raise ValueError(
                        f"Peer cache differs on fields {mismatched}; refusing to copy"
                    )
            seed = entry.seeds.get(backend)
            if seed is None:
                raise ValueError(
                    f"Backend {backend!r} is not available for {role} rank {rank}"
                )
            host_seed = (
                entry.seeds.get(MOONCAKE_BACKEND)
                if backend != MOONCAKE_BACKEND
                else None
            )
            lease_id = uuid.uuid4().hex
            version_fn = entry.weights_version
            self._leases[lease_id] = _LeaseRecord(
                lease_id,
                entry_key,
                time.monotonic() + self._lease_ttl_s,
                version_fn is not None,
            )
            if version_fn is not None:
                self._holds.setdefault(entry_key, set()).add(lease_id)
            payload: dict[str, Any] = {
                "cache_config": entry.cache_config,
                "model": entry.model,
                "manifest": entry.manifest,
                "aliases": entry.aliases,
                "attrs": entry.attrs,
                "seed": seed,
                "lease_id": lease_id,
                "role": entry.role,
            }
            if host_seed is not None:
                payload["host_seed"] = host_seed

        if version_fn is not None:
            try:
                version = self._wait_eplb_settled(version_fn)
            except Exception:
                with self._lock:
                    self._drop_lease_locked(lease_id)
                raise
            with self._lock:
                if (active := self._leases.get(lease_id)) is not None:
                    active.initial_version = version
            payload["weights_version"] = list(version)
        return payload

    def _wait_eplb_settled(
        self, version_fn: Callable[[], tuple[int, bool]]
    ) -> tuple[int, bool]:
        raw = version_fn()
        version = (int(raw[0]), bool(raw[1]))
        deadline = time.monotonic() + self._settle_timeout_s
        while version[1] and time.monotonic() < deadline:
            if self._stop.wait(
                min(_SETTLE_POLL_S, max(0.0, deadline - time.monotonic()))
            ):
                raise ValueError("Weight seed is shutting down")
            raw = version_fn()
            version = (int(raw[0]), bool(raw[1]))
        if version[1]:
            raise TimeoutError("EPLB is still moving experts")
        return version

    def request_params(self, ctx: Any) -> dict[str, Any]:
        params = dict(ctx) if isinstance(ctx, Mapping) else {}
        params.setdefault("seed_backend", MOONCAKE_BACKEND)
        return params

    def validate_payload(self, payload: Any) -> dict[str, Any]:
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("manifest"), dict)
            or not isinstance(payload["manifest"].get("storages"), list)
            or not isinstance(payload["manifest"].get("tensors"), dict)
            or not isinstance(payload.get("seed"), dict)
            or not isinstance(payload["seed"].get("backend"), str)
        ):
            raise ValueError("Peer returned a malformed weights payload")
        return payload


class PeerWeightsSession:
    """Per-worker coordinator for `--load-format peer_weights` and export."""

    def __init__(self, vllm_config: "VllmConfig", *, export_enabled: bool) -> None:
        self.vllm_config = vllm_config
        pw_cfg = getattr(vllm_config, "peer_weights_config", None)
        self.cfg: PeerWeightsConfig = (
            pw_cfg if pw_cfg is not None else PeerWeightsConfig(export=False)
        )
        self._export_enabled = export_enabled
        self.transport: SeedTransport | None = None
        self.weight_seed: EngineWeightSeed | None = None
        self.cache_seed: CompileCacheSeed | None = None
        self.movers: list[WeightMover] = []
        self.address: str | None = None
        self.target_source: dict[str, Any] | None = None
        self.pending_copy: PendingMooncakeCopy | None = None
        self.eplb_maps: dict[str, torch.Tensor] | None = None
        self.target_cache_key: dict[str, Any] | None = None
        self.draft_cache_key: dict[str, Any] | None = None
        self.host_buffers: list[torch.Tensor] = []
        self._publish_threads: list[threading.Thread] = []
        self._model: nn.Module | None = None
        self._draft_model: nn.Module | None = None
        self._eplb_state: Any = None
        self._share_after_warmup = False
        self._lock = threading.Lock()
        self._closed = False

    @classmethod
    def current(cls) -> "PeerWeightsSession | None":
        return _CURRENT_SESSION.get()

    @classmethod
    def maybe_create(cls, vllm_config: "VllmConfig") -> "PeerWeightsSession | None":
        """Create a session when peer-weight loading or export is active."""
        pw_cfg = getattr(vllm_config, "peer_weights_config", None)
        export_enabled = bool(pw_cfg is not None and pw_cfg.export)
        if vllm_config.load_config.load_format != "peer_weights" and not export_enabled:
            return None
        return cls(vllm_config, export_enabled=export_enabled)

    @contextlib.contextmanager
    def loading(
        self, *, load_dummy_weights: bool = False
    ) -> Iterator["PeerWeightsSession"]:
        """Snapshot cache keys and bind this session for target & draft loaders."""
        if self._export_enabled and not load_dummy_weights:
            self.target_cache_key = build_cache_key(
                self.vllm_config, self.vllm_config.model_config, is_draft=False
            )
            spec = self.vllm_config.speculative_config
            self.draft_cache_key = (
                build_cache_key(
                    self.vllm_config, spec.draft_model_config, is_draft=True
                )
                if spec is not None and spec.draft_model_config is not None
                else None
            )
        else:
            self.target_cache_key = self.draft_cache_key = None
        token = _CURRENT_SESSION.set(self)
        try:
            yield self
        finally:
            _CURRENT_SESSION.reset(token)

    def allocate_host_buffer(self, nbytes: int) -> torch.Tensor:
        return host_buffer(nbytes, session=self)

    def hold_requested(self) -> bool:
        return bool(self.weight_seed is not None and self.weight_seed.hold_requested())

    def after_load_model(
        self,
        model: nn.Module,
        draft_model: nn.Module | None = None,
        *,
        eplb: Any = None,
        eplb_state: Any = None,
        draft_on_eplb: bool = False,
        load_dummy_weights: bool = False,
    ) -> None:
        self._model, self._draft_model = model, draft_model
        state = eplb.state if eplb is not None else eplb_state
        self._eplb_state = state

        if (peer_maps := self.eplb_maps) is not None:
            self.eplb_maps = None
            mapping = peer_maps["physical_to_logical_map"]
            if eplb is not None:
                eplb.setup_from_mapping(self.vllm_config.model_config, mapping)
            elif state is not None:
                state.update_mapping(self.vllm_config.model_config, mapping)

        if (
            draft_model is not None
            and self.draft_cache_key is not None
            and not draft_on_eplb
        ):
            self.draft_cache_key = {
                **self.draft_cache_key,
                "eplb_redundant_experts": None,
            }
        self._share_after_warmup = bool(self._export_enabled and not load_dummy_weights)

    def on_before_cudagraph_capture(self) -> None:
        if self.pending_copy is not None:
            self.pending_copy.wait_registered()

    def wait_for_peer_weights(self) -> None:
        pending, self.pending_copy = self.pending_copy, None
        if pending is not None:
            pending.wait()
        self.share_weights_when_ready(after_kv_extend=False)

    def share_weights_when_ready(self, *, after_kv_extend: bool = False) -> None:
        if (
            self.vllm_config.cache_config.enable_extensible_kv_cache
            and not after_kv_extend
        ) or not self._share_after_warmup:
            return
        self._share_after_warmup = False
        self._share_weights(background=True)

    def _prepare_entry(
        self,
        model_config: Any,
        model: nn.Module,
        *,
        is_draft: bool,
        exclude: list[torch.Tensor] | None = None,
        cache_key: dict[str, Any] | None = None,
        eplb_maps: dict[str, torch.Tensor] | None = None,
        weights_version: Callable[[], tuple[int, bool]] | None = None,
    ) -> Callable[[], bool] | None:
        role = "draft" if is_draft else "target"
        tensors, kinds, aliases = collect_tensors(model, {id(t) for t in exclude or ()})
        for name, tensor in (eplb_maps or {}).items():
            tensors[EPLB_PREFIX + name] = tensor
            kinds[EPLB_PREFIX + name] = "buffer"

        manifest, storages = build_manifest(tensors, kinds)
        if bad := {
            s.device.type for s in storages if s.device.type not in ("cuda", "cpu")
        }:
            logger.warning("Not sharing the %s weights: storages on %s", role, bad)
            return None
        if any(
            s.device.type == "cpu" and s.nbytes() and not s.is_pinned()
            for s in storages
        ):
            logger.warning("Not sharing the %s weights: pageable host storages", role)
            return None

        attrs = export_model_attrs(model)
        effective_key = cache_key or build_cache_key(
            self.vllm_config, model_config, is_draft=is_draft
        )
        model_name, token = getattr(model_config, "model", ""), resolve_token()

        def publish() -> bool:
            with self._lock:
                if self._closed:
                    return False
            seeds: dict[str, dict[str, Any]] = {}
            movers: list[WeightMover] = []
            seconds: dict[str, float] = {}
            for backend in (MOONCAKE_BACKEND, VMM_FABRIC_BACKEND):
                with self._lock:
                    if self._closed:
                        for mover in movers:
                            with contextlib.suppress(Exception):
                                mover.release()
                        return False
                t0 = time.perf_counter()
                mover = get_mover(backend)
                try:
                    seeds[backend] = mover.prepare_seed(storages)
                    movers.append(mover)
                except Exception as e:
                    logger.warning(
                        "No %s seed for the %s weights: %s", backend, role, e
                    )
                seconds[backend] = time.perf_counter() - t0
            if not seeds:
                return False
            rank, _ = rank_layout()
            try:
                where = self._publish_entry(
                    _SeedEntry(
                        role,
                        rank,
                        effective_key,
                        model_name,
                        manifest,
                        aliases,
                        attrs,
                        seeds,
                        weights_version,
                    ),
                    token=token,
                    movers=movers,
                )
            except Exception as e:
                for mover in movers:
                    with contextlib.suppress(Exception):
                        mover.release()
                if not self._closed:
                    logger.warning("Could not share the %s weights: %s", role, e)
                return False
            gpu = sum(s.nbytes() for s in storages if s.device.type == "cuda")
            host = sum(s.nbytes() for s in storages if s.device.type == "cpu")
            logger.info(
                "Shared %d %s storages of rank %d %s (GPU %.2f GiB, host %.2f GiB) "
                "over %s",
                len(storages),
                role,
                rank,
                where,
                gpu / 2**30,
                host / 2**30,
                ", ".join(f"{b} ({seconds[b]:.1f} s)" for b in seeds),
            )
            return True

        return publish

    def _publish_entry(
        self,
        entry: _SeedEntry,
        *,
        token: str,
        movers: list[WeightMover],
    ) -> str:
        from vllm.utils.network_utils import get_ip

        if entry.role == "draft":
            with self._lock:
                if self._closed:
                    raise RuntimeError("peer weights session is closed")
                if self.weight_seed is None:
                    raise RuntimeError("this engine does not share its target weights")
                self.weight_seed.register_entry(**asdict(entry))
                self.movers.extend(movers)
                return f"at {self.address} beside the target"

        with self._lock:
            if self._closed:
                raise RuntimeError("peer weights session is closed")
        port = self.cfg.effective_seed_port + torch.accelerator.current_device_index()
        weight_seed = EngineWeightSeed()
        weight_seed.register_entry(**asdict(entry))
        cache_seed = CompileCacheSeed() if self.cfg.compile_caches else None
        seedables: list[Seedable] = (
            [weight_seed, cache_seed] if cache_seed is not None else [weight_seed]
        )
        try:
            transport = SeedTransport(
                seedables,
                SeedConfig(listen=("0.0.0.0", port), token=token),
                max_workers=_MAX_CONCURRENT_PEERS,
                reuse_port=True,
            )
            bound = transport.start_listener()
        except BaseException:
            if cache_seed is not None:
                cache_seed.close()
            weight_seed.close()
            raise
        assert bound is not None
        address = f"{get_ip()}:{bound[1]}"
        with self._lock:
            if self._closed:
                closed_mid_flight = True
            else:
                closed_mid_flight = False
                self.transport, self.weight_seed, self.cache_seed = (
                    transport,
                    weight_seed,
                    cache_seed,
                )
                self.movers, self.address = list(movers), address
        if closed_mid_flight:
            transport.close()
            if cache_seed is not None:
                cache_seed.close()
            weight_seed.close()
            raise RuntimeError("peer weights session is closed")
        if cache_seed is not None:
            cache_seed.pack_in_background()
        return f"at {address} (in-process seed transport)"

    def _share_weights(self, *, background: bool = False) -> None:
        if self._model is None:
            return
        if self.vllm_config.parallel_config.enable_elastic_ep:
            logger.warning("Not sharing weights: elastic EP resizes the experts")
            return
        eplb_maps, weights_version = None, None
        if (state := self._eplb_state) is not None:
            state.rearrangement_hold = self.hold_requested
            weights_version = state.weights_version
            moe = state.model_states.get(
                hash_config_cached(self.vllm_config.model_config)
            )
            if moe is not None:
                eplb_maps = {"physical_to_logical_map": moe.physical_to_logical_map}

        publishers: list[Callable[[], bool]] = []
        publish = self._prepare_entry(
            self.vllm_config.model_config,
            self._model,
            is_draft=False,
            cache_key=self.target_cache_key,
            eplb_maps=eplb_maps,
            weights_version=weights_version,
        )
        if publish is not None:
            publishers.append(publish)
            draft, spec = self._draft_model, self.vllm_config.speculative_config
            if (
                draft is not None
                and self.draft_cache_key is not None
                and spec is not None
            ):
                draft_pub = self._prepare_entry(
                    spec.draft_model_config,
                    draft,
                    is_draft=True,
                    exclude=[*self._model.parameters(), *self._model.buffers()],
                    cache_key=self.draft_cache_key,
                )
                if draft_pub is not None:
                    publishers.append(draft_pub)

        if not publishers:
            return
        if not background:
            for fn in publishers:
                fn()
            return

        dev = (
            torch.accelerator.current_device_index()
            if torch.accelerator.is_available()
            else None
        )

        def _run() -> None:
            if dev is not None:
                torch.accelerator.set_device_index(dev)
            for fn in publishers:
                try:
                    fn()
                except Exception as e:
                    logger.warning("Could not share weights: %s", e)

        thread = threading.Thread(target=_run, name="share-weights", daemon=True)
        thread.start()
        self._publish_threads.append(thread)

    def close(self) -> None:
        """Stop serving weights, release movers, and drop retained host buffers."""
        with self._lock:
            self._closed = True
            cache_seed, self.cache_seed = self.cache_seed, None
            transport, self.transport = self.transport, None
            weight_seed, self.weight_seed = self.weight_seed, None
            movers, self.movers = self.movers, []
            self.address = self.pending_copy = None
            self.host_buffers.clear()
            self._publish_threads.clear()
        if (
            self._eplb_state is not None
            and getattr(self._eplb_state, "rearrangement_hold", None)
            == self.hold_requested
        ):
            self._eplb_state.rearrangement_hold = None
        for obj in (cache_seed, transport, weight_seed):
            if obj is not None:
                obj.close()
        for mover in movers:
            with contextlib.suppress(Exception):
                mover.release()
