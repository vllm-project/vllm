# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load a daemon or engine's weights from a peer (`--load-format weight_sharing`)."""

import gc
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import torch

from vllm.config import ModelConfig, VllmConfig, load
from vllm.logger import init_logger
from vllm.model_executor.layers import rotary_embedding
from vllm.model_executor.model_loader import base_loader, default_loader, utils
from vllm.preload import utils as preload_utils
from vllm.preload.protocol import check_weight_cache_loader_support as _check_support
from vllm.preload.transport import SeedConfig, SeedTransport
from vllm.preload.weight_seed import core, engine
from vllm.preload.weight_seed.seed import WeightShard, WeightShardSeed
from vllm.preload.weight_seed.utils import WeightsSeedPayload
from vllm.tracing import instrument

logger = init_logger(__name__)


def _run_agreed(fn: Callable[[], Any], agree: Any) -> Any:
    try:
        res = fn()
    except Exception as e:
        if agree is not None:
            agree(e)
        raise
    if agree is not None:
        agree(None)
    return res


@instrument(span_name="Load model")
def load_peer_model(
    vllm_config: VllmConfig,
    model_config: ModelConfig,
    prefix: str = "",
    *,
    is_draft: bool = False,
    payload: WeightsSeedPayload,
    transport: SeedTransport,
    device: torch.device | None = None,
    load_config: load.LoadConfig | None = None,
    ack_timeout_s: float | None = None,
    ignore_ack_errors: bool = False,
    agree: Callable[[Exception | None], None] | None = None,
) -> torch.nn.Module:
    manifest, seed = payload["manifest"], payload["seed"]
    lc, ack = load_config or vllm_config.load_config, core.acknowledge_lease
    try:
        _check_support(vllm_config, model_config, is_draft=is_draft)
        if device is None:
            d, idx = utils._load_device(lc, vllm_config)
            device = torch.device(d.type, idx)
        mover = core.get_mover(seed["backend"])
        tensors = _run_agreed(lambda: mover.fill(manifest, seed, device), agree)
    except BaseException:
        ack(transport, timeout_s=ack_timeout_s, ignore_errors=True)
        raise
    ack(transport, timeout_s=ack_timeout_s, ignore_errors=ignore_ack_errors)
    al, at = dict(payload.get("aliases") or {}), dict(payload.get("attrs") or {})
    fn, v, m = utils.build_model_from_processed_weights, vllm_config, model_config
    model: torch.nn.Module = _run_agreed(
        lambda: fn(v, m, prefix, tensors, manifest, al, at, lc), agree
    )
    logger.info("Loaded %d tensors from a peer over %s", len(tensors), seed["backend"])
    return model


class WeightSharingLoader(base_loader.BaseModelLoader):
    def __init__(self, load_config: load.LoadConfig) -> None:
        super().__init__(load_config)
        self.cfg = load_config.weight_sharing_config or load.WeightSharingConfig()

    def download_model(self, model_config: ModelConfig) -> None:
        return None

    def load_weights(self, model: torch.nn.Module, model_config: ModelConfig) -> None:
        raise NotImplementedError("weight_sharing does not support weight reload")

    def load_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ) -> torch.nn.Module:
        _check_support(vllm_config, model_config, is_draft=False)
        self.cfg = vllm_config.load_config.weight_sharing_config or self.cfg
        key = preload_utils.build_weight_cache_key(vllm_config, model_config)
        comp = vllm_config.compilation_config
        ctx, rope = comp.static_forward_context, rotary_embedding._ROPE_DICT
        saved_ctx, saved_rope = dict(ctx), dict(rope)
        moe = list(comp.static_all_moe_layers)
        try:
            if vllm_config.parallel_config.enable_elastic_ep:
                raise ValueError("weight_sharing does not support elastic EP")
            rank, t_s, err = engine.global_rank(), self.cfg.timeout_s, None
            tr: SeedTransport | None = None
            reply: WeightsSeedPayload | None = None
            try:
                addr, tok = self._peer_address(rank), self.cfg.resolve_token()
                tr = SeedTransport(seed_config=SeedConfig(None, addr, tok))
                seed = WeightShardSeed(WeightShard(key, model_config.model, d2d=tr))
                req = {"role": "target", "rank": rank}
                if (reply := tr.fetch(seed, req, timeout_s=t_s)) is None:
                    raise RuntimeError(f"peer has no weights for rank {rank}")
            except Exception as e:
                err = e
            try:
                self._agree(err)
            except BaseException:
                if tr is not None and reply is not None:
                    core.acknowledge_lease(tr, timeout_s=t_s, ignore_errors=True)
                raise
            assert tr is not None and reply is not None
            return load_peer_model(
                vllm_config,
                model_config,
                prefix,
                payload=reply,
                transport=tr,
                ack_timeout_s=t_s,
                ignore_ack_errors=True,
                agree=self._agree,
            )
        except Exception as e:
            if not self.cfg.fallback:
                raise
            logger.warning("Peer weight copy failed (%s); loading from disk", e)
        ctx.clear()
        ctx.update(saved_ctx)
        rope.clear()
        rope.update(saved_rope)
        comp.static_all_moe_layers[:] = moe
        gc.collect()
        if torch.accelerator.is_available():
            torch.accelerator.empty_cache()
        fb = replace(self.load_config, load_format="auto", weight_sharing_config=None)
        fb.model_loader_extra_config = {}
        dl = default_loader.DefaultModelLoader(fb)
        return dl.load_model(vllm_config, model_config, prefix)

    def _peer_address(self, rank: int) -> tuple[str, int]:
        if not (addrs := load.parse_peer_addresses(self.cfg.peers)):
            raise ValueError("weight_sharing requires static `peers`")
        a = torch.accelerator
        dev_n = max(1, a.device_count()) if a.is_available() else 1
        per_node = self.cfg.ranks_per_node or dev_n
        idx = 0 if len(addrs) == 1 else rank // per_node
        if idx >= len(addrs):
            raise ValueError(f"No static peer address for rank {rank}")
        return addrs[idx][0], addrs[idx][1] + (rank % per_node)

    @staticmethod
    def _agree(error: Exception | None) -> None:
        from vllm.distributed.parallel_state import get_world_group

        g = get_world_group()
        if g.world_size <= 1:
            if error is not None:
                raise error
            return
        out: list[str | None] = [None] * g.world_size
        torch.distributed.all_gather_object(out, error and repr(error), g.cpu_group)
        if bad := [f"{r}: {e}" for r, e in enumerate(out) if e is not None]:
            raise RuntimeError("peer copy failed on rank(s) " + "; ".join(bad))
