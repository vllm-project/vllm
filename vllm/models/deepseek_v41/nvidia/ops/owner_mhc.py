# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform

from .owner_mhc_policy import MAX_ROWS, prepared_geometries, select

logger = init_logger(__name__)

_pools = {}
_runtime = None
_workspace = None
_partials = None
_max_rows = 0
_seen = set()


def initialize_owner(vllm_config: VllmConfig) -> bool:
    global _runtime, _workspace, _partials, _max_rows
    cfg = vllm_config.model_config.hf_config
    p = vllm_config.parallel_config
    if not (
        current_platform.is_device_capability_family(120)
        and cfg.hidden_size == 5120
        and cfg.hc_mult == 4
        and p.tensor_parallel_size == 4
        and p.pipeline_parallel_size == 1
        and p.data_parallel_size == 1
        and p.decode_context_parallel_size == 1
        and getattr(p, "prefill_context_parallel_size", 1) == 1
        and not p.enable_elastic_ep
        and not p.use_ubatching
        and vllm_config.lora_config is None
        and vllm_config.speculative_config is None
    ):
        return False
    if torch.accelerator.device_count() != 4 or not all(
        torch.cuda.can_device_access_peer(source, target)
        for source in range(4)
        for target in range(4)
        if source != target
    ):
        return False
    if _runtime is not None:
        return False
    _max_rows = min(int(vllm_config.scheduler_config.max_num_batched_tokens), MAX_ROWS)
    geometries = prepared_geometries(_max_rows)
    if not geometries:
        return False
    from b12x.preparation import prepare_default

    from .owner_mhc_dma import GeneralOwnerMappedDmaAllReduce
    from .owner_mhc_replay import SharedEagerDmaReplay
    from .owner_mhc_workspace import GeneralOwnerPool

    device = torch.device("cuda", torch.accelerator.current_device_index())
    _runtime = GeneralOwnerMappedDmaAllReduce(
        exchange_group=get_tp_group().cpu_group,
        device=device,
        max_bytes=max(g.tokens for g in geometries) * 5120 * 2,
        fp8="off",
    )
    for geometry in geometries:
        pool = GeneralOwnerPool(
            _runtime,
            geometry=geometry,
            rms_eps=cfg.rms_norm_eps,
            hc_eps=cfg.hc_eps,
            iterations=cfg.hc_sinkhorn_iters,
            device=device,
        )
        pool.compile()  # Different geometries can share the same DMA query.
        prepare_default(pool.request())
        _pools[geometry] = pool
    # One bounded workspace shared by serialized calls across shapes, not one
    # full workspace per geometry. All private streams are joined at return.
    _workspace = torch.empty(
        (max(g.tokens for g in geometries), 5120), dtype=torch.bfloat16, device=device
    )
    _partials = torch.empty(
        (max(g.rows for g in geometries), 5, 25), dtype=torch.float32, device=device
    )
    replay = SharedEagerDmaReplay(_pools, _workspace, _max_rows, device)
    for pool in _pools.values():
        pool.eager_replayer = replay
    logger.info("Prepared BF16 Owner-MHC workspaces up to %s rows", _max_rows)
    return True


def supports(x, residual, post, comb, pre, norm, capture_aux):
    return (
        _runtime is not None
        and isinstance(x, torch.Tensor)
        and x.ndim == 2
        and x.shape[1] == 5120
        and 4096 <= x.shape[0] <= _max_rows
        and residual.shape == (x.shape[0], 4, 5120)
        and post.shape in ((x.shape[0], 4), (x.shape[0], 4, 1))
        and comb.shape == (x.shape[0], 4, 4)
        and pre is not None
        and pre.shape == (x.shape[0], 4)
        and norm is not None
        and norm.shape == (5120,)
        and not capture_aux
        and x.dtype == residual.dtype == norm.dtype == torch.bfloat16
        and post.dtype == comb.dtype == pre.dtype == torch.float32
        and all(t.is_contiguous() for t in (x, residual, post, comb, pre, norm))
        and all(t.device == x.device for t in (residual, post, comb, pre, norm))
    )


def _outputs(x, residual, post, comb, pre):
    return (
        torch.empty_like(residual),
        torch.empty_like(post),
        torch.empty_like(comb),
        torch.empty_like(x),
        torch.empty_like(pre),
        x.new_empty((0, x.shape[1])),
    )


@torch.library.custom_op("vllm::deepseek_v41_owner_mhc", mutates_args=())
def owner_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm: torch.Tensor,
    pre: torch.Tensor,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    assert supports(x, residual, post, comb, pre, norm, False)
    assert _workspace is not None and _partials is not None
    geometry = select(int(x.shape[0]), _max_rows)
    pool = _pools[geometry]  # No runtime compile or workspace allocation.
    bulk = geometry.tokens
    output = _outputs(x, residual, post, comb, pre)
    fields = {
        "residual_out": output[0][:bulk],
        "post": output[1][:bulk].view(bulk, 4),
        "comb": output[2][:bulk],
        "y": output[3][:bulk],
        "pre_out": output[4][:bulk],
    }
    packed = tuple(
        _workspace[i * geometry.rows : (i + 1) * geometry.rows]
        for i in range(geometry.parts)
    )
    pool.run(
        x[:bulk],
        residual[:bulk],
        post[:bulk].view(bulk, 4),
        comb[:bulk],
        fn,
        scale,
        base,
        norm,
        pre[:bulk],
        fields,
        packed,
        _partials[: geometry.rows],
    )
    if bulk < x.shape[0]:
        from vllm.models.deepseek_v41.nvidia.ops.mhc import mhc_shifted_post_pre

        numeric = pool.numeric
        tail = mhc_shifted_post_pre(
            x[bulk:],
            residual[bulk:],
            post[bulk:],
            comb[bulk:],
            fn,
            scale,
            base,
            numeric["rms_eps"],
            numeric["hc_eps"],
            numeric["hc_eps"],
            2.0,
            numeric["sinkhorn_iters"],
            pre_mix=pre[bulk:],
            norm_weight=norm,
            norm_eps=numeric["norm_eps"],
            capture_aux=False,
            reduce_results=True,
        )
        for destination, source in zip(output[:5], tail[:5], strict=True):
            view = destination[bulk:]
            view.copy_(source.reshape_as(view))
    identity = (int(x.shape[0]), geometry, torch.cuda.is_current_stream_capturing())
    if identity not in _seen:
        _seen.add(identity)
        logger.debug("Owner-MHC selected %s rows, bulk %s", identity[0], bulk)
    return output


@owner_mhc.register_fake
def _fake(x, residual, post, comb, fn, scale, base, norm, pre):
    return _outputs(x, residual, post, comb, pre)
