# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local, immutable K3.1 scale storage for dedicated CUDA decode workers."""

import ctypes as C
from contextlib import ExitStack, contextmanager
from math import prod

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)
_SHAPES = ((896, 768, 112), (896, 3584, 12))
_LAYERS = 92
_BYTES = _LAYERS * sum(map(prod, _SHAPES))
# Published VA may be embedded in raw CUDA descriptors and captured graphs.
# Keep it mapped until worker exit, even if initialization subsequently fails.
_live = {}


def enabled(config):
    from vllm import envs
    from vllm.model_executor.model_loader.reload.direct import direct_reload_enabled
    from vllm.model_executor.utils import is_weights_pre_processed
    from vllm.models.kimi_k3.nvidia import nvfp4_view

    p = config.parallel_config
    m = config.model_config
    h = m.hf_text_config
    o = config.offload_config
    spec = config.speculative_config
    extra = config.additional_config
    return (
        isinstance(extra, dict)
        and extra.get("decode_backend") == "latency_specialized"
        and spec is not None
        and spec.num_speculative_tokens == 5
        # A worker owns the mapping until process exit. Other executors can
        # destroy the engine and reuse the same process and device.
        and p.distributed_executor_backend == "mp"
        and o.offload_backend == "auto"
        and p.tensor_parallel_size == p.decode_context_parallel_size == 8
        and p.pipeline_parallel_size == p.data_parallel_size == 1
        and not (p.enable_expert_parallel or p.enable_eplb or p.enable_elastic_ep)
        and not envs.VLLM_KIMI_K3_HYBRID_EP_MOE
        and not (
            m.enable_sleep_mode or o.uva.cpu_offload_gb or o.prefetch.offload_group_size
        )
        and config.weight_transfer_config is None
        and config.lora_config is None
        and config.load_config.load_format == "fastsafetensors"
        and not nvfp4_view.enabled(m.hf_config)
        and not nvfp4_view.enabled(h)
        and h.is_moe
        and h.num_experts == 896
        and h.num_hidden_layers == 93
        and h.first_k_dense_replace == h.moe_layer_freq == 1
        and h.moe_intermediate_size == 3072
        and h.dsa_config is not None
        and not is_weights_pre_processed()
        and not direct_reload_enabled()
    )


def _supported(method):
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import TRTLLM_BACKENDS

    return (
        type(method).__name__
        in ("CompressedTensorsW4A8Mxfp4MoEMethod", "Mxfp4MoEMethod")
        and method.mxfp4_backend in TRTLLM_BACKENDS
    )


def _params(layer):
    routed = getattr(getattr(layer.mlp, "experts", None), "routed_experts", None)
    if routed is None or not _supported(getattr(routed, "quant_method", None)):
        return None
    return routed.w13_weight_scale, routed.w2_weight_scale


def _valid(params, device, dtype):
    return (
        params is not None
        and len(params) == 2
        and all(
            p.device == device
            and p.dtype == dtype
            and p.shape == shape
            and not p.requires_grad
            and p.is_contiguous()
            and p.storage_offset() == 0
            and p.untyped_storage().nbytes() == prod(shape)
            for p, shape in zip(params, _SHAPES, strict=True)
        )
    )


class _ReleaseError(Exception):
    pass


def _release(fn, *args):
    try:
        fn(*args)
    except Exception as exc:
        raise _ReleaseError("Failed to release CUDA VMM resources") from exc


def _map(index, mod, driver, wrap):
    if not isinstance(driver, mod.CudaVmmDriver):
        return None
    driver.ensure_context(index)
    if not driver._device_attribute(107, index):
        return None
    # Local-only weights, no FABRIC, export or RDMA.
    prop = mod.VmmDriver._make_alloc_prop(driver, index, 0)
    prop.allocFlags.compressionType = 1  # CU_MEM_ALLOCATION_COMP_GENERIC
    get = driver._lib.cuMemGetAllocationPropertiesFromHandle
    get.argtypes = [C.POINTER(mod._MemAllocationProp), mod.MemHandle]
    get.restype = C.c_int
    g = C.c_size_t()
    check = driver._check
    check(driver._fns["get_granularity"](C.byref(g), C.byref(prop), 0))
    if not g.value:
        return None
    size = (_BYTES + g.value - 1) // g.value * g.value
    with ExitStack() as cleanup:
        ptr = driver.reserve(size)
        cleanup.callback(_release, driver.free_reserved, ptr, size)
        handle = mod.MemHandle()
        check(driver._fns["create"](C.byref(handle), size, C.byref(prop), 0))
        try:
            got = mod._MemAllocationProp()
            check(get(C.byref(got), handle))
            if (
                got.allocFlags.compressionType != 1
                or got.type != prop.type
                or got.location.type != prop.location.type
                or got.location.id != index
            ):
                return None
            driver.map(ptr, size, handle.value)
            cleanup.callback(_release, driver.unmap, ptr, size)
        finally:
            _release(driver.release, handle.value)
        driver.set_access(ptr, size, index)
        views = []
        offset = ptr
        for shape in _SHAPES * _LAYERS:
            n = prod(shape)
            # Separate storage bounds preserve whole-storage loader semantics.
            view = wrap(offset, n, index).view(shape)
            if (
                view.data_ptr() != offset
                or offset % 128
                or view.storage_offset()
                or view.device != torch.device("cuda", index)
                or view.dtype != torch.uint8
                or not view.is_contiguous()
                or view.untyped_storage().nbytes() != n
            ):
                return None
            views.append(view)
            offset += n
        _live[index] = (cleanup.pop_all(), views)
        logger.info(
            "K3 compressed scale mapping device=%d grant=1 bytes=%d", index, size
        )
        return views


def _try_map(device):
    if (
        device.type != "cuda"
        or device.index in _live
        or torch.accelerator.current_device_index() != device.index
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.get_device_capability(device) != (10, 3)
        or torch.cuda.get_device_properties(device).multi_processor_count != 152
    ):
        return None
    try:
        from vllm.utils import vmm_driver
        from vllm.utils.extensible_tensor import uint8_tensor_from_ptr

        return _map(
            device.index, vmm_driver, vmm_driver.get_vmm_driver(), uint8_tensor_from_ptr
        )
    except (RuntimeError, AttributeError, OSError, ImportError, MemoryError) as exc:
        logger.warning("Keeping stock K3 scale storage: %s", exc)
        return None


@contextmanager
def construction(active):
    """Limit the weight factory to this model's synchronous layer construction."""
    if not active:
        yield None
        return
    from vllm.model_executor.layers.quantization.mxfp4 import scale_factory

    if scale_factory.get() is not None:
        raise RuntimeError("Nested MXFP4 scale allocation")
    pool = _ScalePool()
    token = scale_factory.set(pool.factory)
    try:
        yield pool
    finally:
        pool.closed = True
        scale_factory.reset(token)


class _ScalePool:
    def __init__(self):
        self.views = None
        self.issued = 0
        self.attempted = False
        self.closed = False

    def factory(self, method, device):
        if self.closed:
            raise RuntimeError("Stale MXFP4 factory")
        if self.attempted and self.views is None:
            return torch.zeros
        valid = (
            _supported(method)
            and method.num_experts == 896
            and method.hidden_size == 3584
            and method.intermediate_size == 384
            and method.moe.w13_num_shards == 2
        )
        if not self.attempted:
            self.attempted = True
            if valid:
                self.views = _try_map(device)
        if self.views is None:
            return torch.zeros
        if not valid or self.views[0].device != device or self.issued % 2:
            raise RuntimeError("K3 scale geometry changed during construction")
        return self.zeros

    def zeros(self, *shape, dtype):
        if (
            self.closed
            or self.views is None
            or self.issued >= len(self.views)
            or shape != _SHAPES[self.issued % 2]
            or dtype != torch.uint8
        ):
            raise RuntimeError("Unexpected K3 scale request after VMM publication")
        view = self.views[self.issued].zero_()
        self.issued += 1
        return view

    def finish(self, layers):
        if self.views is None:
            return None
        if not self.closed or self.issued != 2 * _LAYERS:
            raise RuntimeError("Incomplete K3 compressed scales")
        index = self.views[0].device.index
        verify(layers, index, torch.uint8)
        return index


def verify(layers, index, dtype=torch.float8_e4m3fn):
    """Check that native repacking and any reload preserve all live scale pointers."""
    _, views = _live[index]
    if len(layers) != _LAYERS + 1 or len(views) != _LAYERS * 2:
        raise RuntimeError("Unexpected K3 layer count")
    for i in range(_LAYERS):
        params = _params(layers[i + 1])
        if not _valid(params, views[0].device, dtype):
            raise RuntimeError("Unexpected K3 packed scale layout")
        for p, view in zip(params, views[2 * i : 2 * i + 2], strict=True):
            if p.data_ptr() != view.data_ptr():
                raise RuntimeError("K3 scale storage replaced during repack")
    return views


def finalize(layers, index):
    """Rewrite once after loading and before constructing the specialized engine."""
    views = verify(layers, index)
    for view in views:
        # Write final raw bits through SMs even if repack used a copy engine.
        view.view(torch.int32).bitwise_xor_(0)
    torch.accelerator.synchronize(views[0].device)
    logger.info("K3 verified %d compressed scale pointers", len(views))
