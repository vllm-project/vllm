# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-worker session exporting live engine weights via `WeightShardSeed`."""

import threading

import torch

from vllm.config import VllmConfig, WeightSharingConfig
from vllm.logger import init_logger
from vllm.preload import protocol, utils
from vllm.preload.ipc_backends.base import StorageRecord
from vllm.preload.transport import SeedConfig, SeedTransport
from vllm.preload.weight_seed import core, seed
from vllm.preload.weight_seed.utils import build_manifest

logger = init_logger(__name__)


def global_rank() -> int:
    from vllm import distributed as dist

    tp, pp = dist.get_tensor_model_parallel_world_size(), dist.get_pp_group()
    dp_pp = dist.get_dp_group().rank_in_group * pp.world_size + pp.rank_in_group
    return dp_pp * tp + dist.get_tensor_model_parallel_rank()


class WeightSharingSession:
    transport: SeedTransport | None = None
    weight_seed: seed.WeightShardSeed | None = None
    _model: torch.nn.Module | None = None
    _publish_thread: threading.Thread | None = None
    _closed = False

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config, self._lock = vllm_config, threading.Lock()
        ws = vllm_config.load_config.weight_sharing_config
        self.cfg = ws or WeightSharingConfig(export=False)
        mcfg = vllm_config.model_config
        self.cache_key = utils.build_weight_cache_key(vllm_config, mcfg)

    def after_load_model(self, model: torch.nn.Module) -> None:
        self._model = model

    def share_weights_when_ready(self, *, after_kv_extend: bool = False) -> None:
        ext = self.vllm_config.cache_config.enable_extensible_kv_cache
        if (ext and not after_kv_extend) or self._model is None:
            return
        model, self._model = self._model, None
        try:
            pc = self.vllm_config.parallel_config
            if pc.enable_elastic_ep or pc.enable_eplb:
                raise ValueError("elastic EP / EPLB unsupported")
            if not (token := self.cfg.resolve_token()):
                raise ValueError("no token configured")
            tensors, kinds, aliases = utils.collect_tensors(model)
            manifest, storages = build_manifest(tensors, kinds)
            if any(s.device.type not in ("cuda", "cpu") for s in storages):
                raise ValueError("unsupported storage device")
            cpu = [s for s in storages if s.device.type == "cpu" and s.nbytes()]
            if any(not s.is_pinned() for s in cpu):
                raise ValueError("pageable host storages")
        except (OSError, ValueError) as e:
            logger.warning("Not sharing weights: %s", e)
            return
        recs = [StorageRecord(s, s) for s in storages]
        attrs, a = utils.export_model_attrs(model), torch.accelerator
        state = protocol.WeightCacheState(manifest, recs, aliases, attrs)
        dev = a.current_device_index() if a.is_available() else None

        def _publish() -> None:
            if dev is not None:
                a.set_device_index(dev)
            if self._closed:
                return
            rank, rpn = global_rank(), self.cfg.ranks_per_node
            port = self.cfg.port + (rank % rpn if rpn is not None else (dev or 0))
            WS, mname = seed.WeightShard, self.vllm_config.model_config.model
            shard = WS(self.cache_key, mname, state, rank, "target", dev)
            wseed, tr = seed.WeightShardSeed(shard), None
            try:
                wseed.prepare(core.MOONCAKE_BACKEND)
                if self._closed:
                    raise RuntimeError("session closed")
                tr = SeedTransport([wseed], SeedConfig(("0.0.0.0", port), token=token))
                bound = tr.start_listener()
                assert bound is not None
                with self._lock:
                    if self._closed:
                        raise RuntimeError("session closed")
                    self.transport, self.weight_seed = tr, wseed
            except BaseException as e:
                if tr is not None:
                    tr.close()
                wseed.close()
                if not isinstance(e, Exception):
                    raise
                if not self._closed:
                    logger.warning("Could not share weights: %s", e)
                return
            logger.info("Shared %d rank-%d shards :%d", len(storages), rank, bound[1])

        thread = threading.Thread(target=_publish, name="share-weights", daemon=True)
        with self._lock:
            if not self._closed:
                self._publish_thread = thread
                thread.start()

    def close(self) -> None:
        with self._lock:
            self._closed, self._model = True, None
            tr, wseed, thread = self.transport, self.weight_seed, self._publish_thread
            self.transport = self.weight_seed = self._publish_thread = None
        if tr is not None:
            tr.close()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        if wseed is not None:
            wseed.close()
