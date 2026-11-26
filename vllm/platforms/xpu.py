# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import ctypes
import os
import uuid
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

# import custom ops, trigger op registration
import vllm_xpu_kernels._C  # noqa
import vllm_xpu_kernels._moe_C  # noqa
import vllm_xpu_kernels._xpu_C  # noqa

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.v1.attention.backends.registry import (
    AttentionBackendEnum,
    register_backend,
)

from . import interface as platform_interface
from .interface import DeviceCapability, Platform, PlatformEnum

if TYPE_CHECKING:
    from torch.distributed import PrefixStore, ProcessGroup

    from vllm.config import VllmConfig
    from vllm.config.kernel import IrOpPriorityConfig
    from vllm.v1.attention.selector import AttentionSelectorConfig
else:
    VllmConfig = None

logger = init_logger(__name__)

# On XPU, FLASH_ATTN_MLA resolves to the XPU-specific subclass everywhere
# (get_path()/get_class()), not only in the platform's backend selection.
register_backend(
    AttentionBackendEnum.FLASH_ATTN_MLA,
    "vllm.v1.attention.backends.mla.flashattn_mla.XPUFlashAttnMLABackend",
)


def get_mem_info_wrapper(
    device: int | str | torch.device | None = None,
) -> tuple[int, int]:
    """Get memory info for a device, matching `torch.accelerator.get_memory_info`.

    Args:
        device: Device specification. Can be:
            - None: Use current XPU device
            - int: Device index
            - str: Device string (e.g., "xpu:0", "xpu")
            - torch.device: Device object

    Returns:
        Tuple[int, int]: (free_memory, total_memory) in bytes

    """
    # Handle None - use current device
    if device is None:
        device = torch.xpu.current_device()

    # Handle torch.device objects
    elif isinstance(device, torch.device):
        if device.type != "xpu":
            raise RuntimeError(f"Expected 'xpu' device, got '{device.type}'")
        # If device index is not specified, use current device
        device = (
            device.index if device.index is not None else torch.xpu.current_device()
        )

    # Handle string device specifications (e.g., "xpu:0", "xpu")
    elif isinstance(device, str):
        if not device.startswith("xpu"):
            raise RuntimeError(f"Expected 'xpu' device string, got '{device}'")
        # Parse device string
        parts = device.split(":")
        if len(parts) == 1:
            # "xpu" -> use current device
            device = torch.xpu.current_device()
        elif len(parts) == 2:
            # "xpu:0" -> use index 0
            try:
                device = int(parts[1])
            except ValueError as err:
                raise RuntimeError(
                    f"Invalid device index: '{device}', expected integer after ':'"
                ) from err
        else:
            raise RuntimeError(f"Invalid device string format: '{device}'")

    # At this point, device should be an int
    if isinstance(device, int):
        # bounds check
        device_count = torch.xpu.device_count()
        if not (0 <= device < device_count):
            raise ValueError(
                f"Invalid device index {device}, must be in range [0, {device_count})"
            )

    elif not isinstance(device, int):
        raise TypeError(
            f"device must be int, str, torch.device, or None, got {type(device)}"
        )

    # Call the underlying C++ implementation
    free, total = torch.ops._C_cache_ops.getMemoryInfo(device)

    return free, total


torch.accelerator.get_memory_info = get_mem_info_wrapper


class XPUPlatformBase(Platform):
    _enum = PlatformEnum.XPU
    device_name: str = "xpu"
    device_type: str = "xpu"
    dispatch_key: str = "XPU"
    # Intel XPU's device key is "GPU" for Ray.
    # see https://github.com/ray-project/ray/blob/6a5eb5865eeb9ccf058a79b44f107e327e360673/python/ray/_private/accelerators/intel_gpu.py#L20
    ray_device_key: str = "GPU"
    dist_backend: str = "xccl"  # xccl only
    device_control_env_var: str = "ZE_AFFINITY_MASK"
    supported_quantization: list[str] = [
        "awq",
        "gptq",
        "moe_wna16",
        "auto_awq",
        "auto_gptq",
        "inc",
        "fp8",
        "deepseek_v4_fp8",
        "mxfp4",
        "mxfp8",
        "fp8_per_tensor",
        "fp8_per_block",
        "fp8_per_channel",
        "online",
        "gpt_oss_mxfp4",
        "modelopt",
        "modelopt_mxfp8",
        "compressed-tensors",
    ]

    @classmethod
    def import_kernels(cls) -> None:
        # Do not import vllm._C
        with contextlib.suppress(ImportError):
            import vllm._moe_C  # noqa: F401

    @classmethod
    def check_runner_kv_caches_multi_layer(cls) -> None:
        pass

    @classmethod
    def _get_flash_attn_path(cls, block_size: int | None) -> str:
        # block_size is set only when the user passed --block-size. Reject
        # sizes Flash Attention cannot run here rather than at KV cache setup.
        from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

        if not FlashAttentionBackend.supports_block_size(block_size):
            raise ValueError(
                f"Flash Attention on {cls.device_name} does not support "
                f"block_size={block_size}. Supported: "
                f"{FlashAttentionBackend.get_supported_kernel_block_sizes()}."
            )
        if block_size is not None and block_size % 64 != 0:
            logger.warning_once(
                "block_size=%d is supported by Flash Attention on XPU but is not "
                "a multiple of 64, performance may be lower.",
                block_size,
            )
        logger.debug_once("Using Flash Attention backend.")
        return AttentionBackendEnum.FLASH_ATTN.get_path()

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        # TurboQuant KV cache: route directly to TQ backend
        kv_cache_dtype = attn_selector_config.kv_cache_dtype
        if kv_cache_dtype is not None and kv_cache_dtype.startswith("turboquant_"):
            logger.debug_once("Using TurboQuant attention backend.")
            return AttentionBackendEnum.TURBOQUANT.get_path()

        dtype = attn_selector_config.dtype
        if attn_selector_config.use_sparse:
            logger.debug_once("Using XPU MLA Sparse backend.")
            return AttentionBackendEnum.XPU_MLA_SPARSE.get_path()
        if attn_selector_config.use_mla:
            if selected_backend == AttentionBackendEnum.TRITON_MLA:
                logger.debug_once("Using Triton MLA backend on V1 engine.")
                return AttentionBackendEnum.TRITON_MLA.get_path()
            if selected_backend not in (None, AttentionBackendEnum.FLASH_ATTN_MLA):
                raise ValueError(
                    f"Invalid attention backend for {cls.device_name}, "
                    f"with use_mla: {attn_selector_config.use_mla}"
                )
            from vllm.v1.attention.backends.mla.flashattn_mla import (
                XPUFlashAttnMLABackend,
            )

            invalid_reasons = XPUFlashAttnMLABackend.validate_configuration(
                device_capability=cls.get_device_capability(),  # type: ignore[arg-type]
                **attn_selector_config._asdict(),
            )
            if invalid_reasons:
                if selected_backend == AttentionBackendEnum.FLASH_ATTN_MLA:
                    raise ValueError(
                        f"FlashAttnMLA on XPU is not valid for this "
                        f"configuration: {invalid_reasons}"
                    )
                logger.info_once(
                    "FlashAttnMLA on XPU is not valid for this configuration "
                    "(%s); falling back to Triton MLA backend.",
                    tuple(invalid_reasons),
                )
                return AttentionBackendEnum.TRITON_MLA.get_path()
            logger.debug_once("Using Flash Attention MLA backend on XPU.")
            return AttentionBackendEnum.FLASH_ATTN_MLA.get_path()
        if selected_backend == AttentionBackendEnum.TRITON_ATTN:
            logger.debug_once("Using Triton backend.")
            return AttentionBackendEnum.TRITON_ATTN.get_path()
        elif attn_selector_config.use_batch_invariant:
            # Flash Attention on XPU has not been validated for batch
            # invariance. Honor an explicit Flash Attention request;
            # otherwise fall back to Triton Attention, which implements
            # batch-invariant kernels.
            if selected_backend == AttentionBackendEnum.FLASH_ATTN:
                logger.warning_once(
                    "Using Flash Attention on XPU with batch invariance "
                    "enabled because it was explicitly requested. This "
                    "backend has not been validated for batch invariance "
                    "on XPU and may produce non-deterministic results "
                    "across batch sizes."
                )
                return cls._get_flash_attn_path(attn_selector_config.block_size)
            logger.info_once(
                "VLLM_BATCH_INVARIANT is enabled. Using Triton Attention "
                "backend on XPU, which implements batch-invariant kernels."
            )
            return AttentionBackendEnum.TRITON_ATTN.get_path()
        elif attn_selector_config.use_mm_prefix:
            # Flash Attention on XPU has no FA4 kernel, so it cannot apply the
            # multimodal prefix-LM bidirectional mask. Honor an explicit Flash
            # Attention request (for text-only workloads); otherwise use the
            # Triton/FlashAttention composite, falling back to Triton Attention.
            if selected_backend == AttentionBackendEnum.FLASH_ATTN:
                logger.warning_once(
                    "Using Flash Attention on XPU for a multimodal prefix-LM "
                    "model because it was explicitly requested. The prefix-LM "
                    "bidirectional mask cannot be applied, so image/video "
                    "inputs will produce incorrect results; only use this for "
                    "text-only workloads."
                )
                return cls._get_flash_attn_path(attn_selector_config.block_size)
            if (
                selected_backend in (None, AttentionBackendEnum.TRITON_FLASH_ATTN)
                and dtype != torch.float32
            ):
                from vllm.v1.attention.backends.triton_flash_attn import (
                    TritonFlashAttentionBackend,
                )

                if TritonFlashAttentionBackend.supports_head_size(
                    attn_selector_config.head_size
                ):
                    logger.info_once(
                        "Using the Triton/FlashAttention composite backend on "
                        "XPU: batches with multimodal prefix masks run Triton "
                        "Attention, causal batches run Flash Attention."
                    )
                    return AttentionBackendEnum.TRITON_FLASH_ATTN.get_path()
                if selected_backend == AttentionBackendEnum.TRITON_FLASH_ATTN:
                    raise ValueError(
                        "TRITON_FLASH_ATTN on XPU supports head sizes "
                        f"{TritonFlashAttentionBackend.get_supported_head_sizes()}"
                        f", got {attn_selector_config.head_size}."
                    )
            logger.warning_once(
                "Flash Attention on XPU does not support multimodal prefix-LM "
                "attention. Falling back to Triton Attention backend."
            )
            return AttentionBackendEnum.TRITON_ATTN.get_path()
        elif dtype == torch.float32:
            logger.warning_once(
                "Flash Attention on XPU does not support float32 dtype. "
                "Falling back to Triton Attention backend."
            )
            return AttentionBackendEnum.TRITON_ATTN.get_path()
        elif selected_backend == AttentionBackendEnum.FLASH_ATTN:
            return cls._get_flash_attn_path(attn_selector_config.block_size)
        elif selected_backend:
            raise ValueError(
                f"Invalid attention backend for {cls.device_name}, "
                f"with use_mla: {attn_selector_config.use_mla}"
            )

        return cls._get_flash_attn_path(attn_selector_config.block_size)

    @classmethod
    def get_supported_vit_attn_backends(cls) -> list["AttentionBackendEnum"]:
        return [
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.TRITON_ATTN,
            AttentionBackendEnum.TORCH_SDPA,
        ]

    @classmethod
    def get_vit_attn_backend(
        cls,
        head_size: int,
        dtype: torch.dtype,
        backend: "AttentionBackendEnum | None" = None,
    ) -> "AttentionBackendEnum":
        if dtype == torch.float32:
            logger.warning_once(
                "Flash Attention on XPU does not support float32 dtype. "
                "Falling back to Triton Attention backend for vit attention."
            )
            return AttentionBackendEnum.TRITON_ATTN

        if backend is not None:
            assert backend in cls.get_supported_vit_attn_backends(), (
                f"Backend {backend} is not supported for vit attention. "
                f"Supported backends are: "
                f"{cls.get_supported_vit_attn_backends()}."
            )
            logger.debug_once(f"Using backend {backend} for vit attention")
            return backend

        logger.debug_once(
            f"Using backend {AttentionBackendEnum.FLASH_ATTN} for vit attention"
        )
        return AttentionBackendEnum.FLASH_ATTN

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        """Set the device for the current platform."""
        torch.xpu.set_device(device)

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        torch.xpu.manual_seed_all(seed)

    @classmethod
    def get_device_capability(
        cls,
        device_id: int = 0,
    ) -> DeviceCapability | None:
        # capacity format differs from cuda's and will cause unexpected
        # failure, so use None directly
        return None

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return torch.xpu.get_device_name(device_id)

    @classmethod
    def get_punica_wrapper(cls) -> str:
        xpu_use_triton_kernel = (
            envs.VLLM_BATCH_INVARIANT or os.getenv("XPU_USE_TRITON_KERNEL", "0") == "1"
        )
        if not xpu_use_triton_kernel:
            return "vllm.lora.punica_wrapper.punica_xpu.PunicaWrapperXPU"
        else:
            return "vllm.lora.punica_wrapper.punica_gpu.PunicaWrapperGPU"

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        device_props = torch.xpu.get_device_properties(device_id)
        return device_props.total_memory

    @classmethod
    def inference_mode(cls):
        return torch.no_grad()

    @classmethod
    def get_static_graph_wrapper_cls(cls) -> str:
        return "vllm.compilation.cuda_graph.CUDAGraphWrapper"

    @classmethod
    def is_current_stream_capturing(cls) -> bool:
        return torch.xpu.is_current_stream_capturing()

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        # lazy import to avoid circular import
        from vllm.config import CUDAGraphMode

        if envs.VLLM_BATCH_INVARIANT:
            model_config = vllm_config.model_config
            if model_config is not None and (
                model_config.quantization is not None
                or vllm_config.quant_config is not None
            ):
                from vllm.model_executor.layers.quantization.fp8 import Fp8Config

                quant_config = vllm_config.quant_config
                # Without online overrides, block FP8 uses the W8A8 BI path.
                # Overrides can change the activation scheme or execution kernel.
                supported_fp8 = (
                    isinstance(quant_config, Fp8Config)
                    and quant_config.weight_block_size is not None
                    and quant_config.online_quantization_config is None
                )
                if not supported_fp8:
                    raise ValueError(
                        "XPU batch invariance currently supports only unquantized "
                        "models or block-wise FP8 models without online overrides; "
                        f"got quantization={model_config.quantization!r}. "
                        "Use a supported configuration or disable "
                        "VLLM_BATCH_INVARIANT."
                    )

            cache_dtype = vllm_config.cache_config.cache_dtype
            if cache_dtype not in ("auto", "float16", "bfloat16"):
                raise ValueError(
                    "XPU batch invariance currently does not support quantized "
                    f"KV caches; got kv_cache_dtype={cache_dtype!r}. "
                    "Use an unquantized KV cache dtype or disable "
                    "VLLM_BATCH_INVARIANT."
                )

        compilation_config = vllm_config.compilation_config
        if compilation_config.compile_sizes is None:
            compilation_config.compile_sizes = []

        if (
            vllm_config.model_config is not None
            and vllm_config.model_config.enable_sleep_mode
            and compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        ):
            compilation_config.cudagraph_mode = CUDAGraphMode.NONE
            logger.warning_once(
                "XPU Graph is not compatible with sleep mode, disabling cudagraph_mode."
            )

        # Disable fusion passes not yet supported on XPU.
        from vllm.config.compilation import CompilationMode

        pass_config = compilation_config.pass_config
        fusion_passes_to_disable = {
            "fuse_allreduce_rms": "AllReduce + RMSNorm fusion",
            "fuse_attn_quant": "Attention + quant fusion",
            "fuse_act_padding": "Activation + padding fusion",
            "fuse_rope_kvcache": "RoPE + KV cache fusion",
            "fuse_rope_kvcache_cat_mla": "RoPE + KV cache + MLA fusion",
        }
        if compilation_config.mode != CompilationMode.NONE:
            if envs.VLLM_BATCH_INVARIANT and pass_config.fuse_norm_quant:
                logger.warning_once(
                    "Disabling RMSNorm + quant fusion on XPU because its "
                    "token-count-dependent reductions are not batch invariant."
                )
                pass_config.fuse_norm_quant = False
            for flag, feature_name in fusion_passes_to_disable.items():
                if getattr(pass_config, flag):
                    logger.warning_once(
                        "Feature %r is not yet supported on XPU and will be disabled.",
                        feature_name,
                    )
                    setattr(pass_config, flag, False)

        # UVA-offloaded weights are host USM allocations, which Inductor's
        # static Triton launcher rejects ("Pointer argument doesn't reference
        # XPU device memory"). Fall back to Triton's own launcher. Remove once
        # the released torch contains pytorch/pytorch#188240, which relaxes
        # that check to any memory type known by the driver.
        offload_config = vllm_config.offload_config
        uva_offloading = offload_config.offload_backend == "uva" or (
            offload_config.offload_backend == "auto"
            and offload_config.prefetch.offload_group_size == 0
            and offload_config.uva.cpu_offload_gb > 0
        )
        if (
            uva_offloading
            and not envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA
            and compilation_config.mode != CompilationMode.NONE
        ):
            compilation_config.inductor_compile_config.setdefault(
                "use_static_cuda_launcher", False
            )
            logger.info_once(
                "Disabling Inductor's static Triton launcher because UVA "
                "weight offloading is enabled."
            )

        # check and update parallel config
        parallel_config = vllm_config.parallel_config
        # Only override worker_cls if it's still the default "auto"
        # This allows custom workers (like vllm-omni workers) to be used on XPU
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "vllm.v1.worker.xpu_worker.XPUWorker"

        # Batched experts can only be fed by a batched dispatch.
        if (
            parallel_config.enable_expert_parallel
            and vllm_config.kernel_config.moe_backend == "batched_triton"
            and parallel_config.all2all_backend == "allgather_reducescatter"
        ):
            parallel_config.all2all_backend = "alltoall_batched"
            # The token budget was already sized for a non-batched dispatch.
            sched = vllm_config.scheduler_config
            sched.max_num_batched_tokens = min(
                sched.max_num_batched_tokens,
                sched.DEFAULT_MAX_NUM_BATCHED_TOKENS_FOR_BATCHED_DP,
            )
            logger.info_once(
                "XPU MoE: using alltoall_batched dispatch, max_num_batched_tokens=%d",
                sched.max_num_batched_tokens,
            )

        if vllm_config.kv_transfer_config is not None:
            vllm_config.kv_transfer_config.enable_permute_local_kv = True

        # In some cases, the internal memory type cache can misdetect GPU
        # memory as host memory, also leading to invalid memory access.
        # This cache can be disabled by setting UCX_MEMTYPE_CACHE=n.
        # ref. https://openucx.readthedocs.io/en/master/faq.html
        os.environ["UCX_MEMTYPE_CACHE"] = "n"

        # spawn is the only supported multiprocessing method on XPU
        if "VLLM_WORKER_MULTIPROC_METHOD" not in os.environ:
            os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        # XPU requires graceful shutdown to allow oneCCL/Level Zero resources
        # to be properly released. Without this, subsequent server startups on
        # the same devices may hang during CCL initialization.
        if vllm_config.shutdown_timeout == 0:
            vllm_config.shutdown_timeout = 5
            logger.info(
                "XPU platform: set server shutdown_timeout=%d.",
                vllm_config.shutdown_timeout,
            )

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: "VllmConfig") -> None:
        super().update_block_size_for_backend(vllm_config)
        from vllm.config.vllm import get_layers_from_vllm_config
        from vllm.model_executor.layers.attention_layer_base import (
            AttentionLayerBase,
        )
        from vllm.utils.math_utils import cdiv

        cache_config = vllm_config.cache_config
        # special fix for GDN since kernel only supports block size dividable by 64
        attn_layers = get_layers_from_vllm_config(
            vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )

        kernel_block_size = None
        for layer in attn_layers.values():
            b = layer.get_attn_backend()
            if b.get_name() == "GDN_ATTN":
                kernel_block_size = 64
                break

        if kernel_block_size is None:
            return
        new_block_size = (
            cdiv(cache_config.block_size, kernel_block_size) * kernel_block_size
        )
        if new_block_size == cache_config.block_size:
            return

        pre_block_size = cache_config.block_size
        if cache_config.enable_prefix_caching:
            cache_config.mamba_block_size = new_block_size
        original_mamba_page_size_padded = cache_config.mamba_page_size_padded
        if cache_config.mamba_page_size_padded is not None:
            attn_page_size_1_token = (
                cache_config.mamba_page_size_padded // cache_config.block_size
            )
            cache_config.mamba_page_size_padded = (
                new_block_size * attn_page_size_1_token
            )
        cache_config.block_size = new_block_size
        logger.info(
            "[XPU]Setting attention block size to %d tokens to ensure multiple of %d.",
            new_block_size,
            kernel_block_size,
        )
        if original_mamba_page_size_padded is not None:
            logger.info(
                "[XPU]Scaled mamba_page_size_padded from %d to %d bytes accordingly.",
                original_mamba_page_size_padded,
                cache_config.mamba_page_size_padded,
            )
        # This rounding runs after super()'s check, so check its result too.
        cls._check_aligned_block_size(
            vllm_config, cls._find_non_ssm_backends(vllm_config), pre_block_size
        )

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    def support_static_graph_mode(cls) -> bool:
        return True

    @classmethod
    def is_pin_memory_available(cls):
        return True

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
        torch.xpu.empty_cache()
        torch.xpu.reset_peak_memory_stats(device)
        return torch.xpu.max_memory_allocated(device)

    @classmethod
    def fp8_dtype(cls) -> torch.dtype:
        return torch.float8_e4m3fn

    @classmethod
    def is_data_center_gpu(cls) -> bool:
        device_name = cls.get_device_name().lower()
        return device_name.count("data center gpu") > 0

    @classmethod
    def support_fp8_query(cls) -> bool:
        """Whether XPU attention takes an FP8 query.

        VLLM_XPU_SUPPORT_FP8_QUERY overrides; if unset, on for Xe3p only.
        """
        if envs.VLLM_XPU_SUPPORT_FP8_QUERY is not None:
            return envs.VLLM_XPU_SUPPORT_FP8_QUERY
        from vllm._xpu_ops import xpu_ops

        return xpu_ops.supports_fp8_compute()

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        if not torch.distributed.is_xccl_available():
            # Supports xccl with PyTorch versions >= 2.8.0.dev for XPU platform
            logger.warning(
                "xccl is not enabled in this torch build, communication"
                " is not available."
            )
        return "vllm.distributed.device_communicators.xpu_communicator.XpuCommunicator"  # noqa

    @classmethod
    def supports_fp8(cls) -> bool:
        return True

    @classmethod
    def get_default_ir_op_priority(
        cls, vllm_config: "VllmConfig"
    ) -> "IrOpPriorityConfig":
        from vllm.config.compilation import CompilationMode
        from vllm.config.kernel import IrOpPriorityConfig

        # Native used by default when compiling,
        # use fused kernels where available when no codegen
        cc = vllm_config.compilation_config
        using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE
        default = ["native"] if using_inductor else ["vllm_c", "native"]

        return IrOpPriorityConfig.with_default(default, gelu_and_mul_sparse=["native"])

    @classmethod
    def device_count(cls) -> int:
        return torch.xpu.device_count()

    @classmethod
    def check_if_supports_dtype(cls, dtype: torch.dtype):
        if dtype == torch.bfloat16:  # noqa: SIM102
            device_name = cls.get_device_name().lower()
            # client gpu a770
            if device_name.count("a770") > 0:
                raise ValueError(
                    "Intel Arc A770 have bfloat16 accuracy known issue. "
                    "You can use float16 instead by explicitly setting the "
                    "`dtype` flag in CLI, for example: --dtype=half."
                )

    @classmethod
    def opaque_attention_op(cls) -> bool:
        return True

    @classmethod
    def insert_blocks_to_device(
        cls,
        src_cache: torch.Tensor,
        dst_cache: torch.Tensor,
        src_block_indices: torch.Tensor,
        dst_block_indices: torch.Tensor,
    ) -> None:
        """Copy blocks from src_cache to dst_cache on XPU."""
        _src_cache = src_cache[src_block_indices]
        dst_cache[dst_block_indices] = _src_cache.to(dst_cache.device)

    @classmethod
    def swap_out_blocks_to_host(
        cls,
        src_cache: torch.Tensor,
        dst_cache: torch.Tensor,
        src_block_indices: torch.Tensor,
        dst_block_indices: torch.Tensor,
    ) -> None:
        """Copy blocks from XPU to host (CPU)."""
        _src_cache = src_cache[src_block_indices]
        dst_cache[dst_block_indices] = _src_cache.cpu()

    @classmethod
    def stateless_init_device_torch_dist_pg(
        cls,
        backend: str,
        prefix_store: "PrefixStore",
        group_rank: int,
        group_size: int,
        timeout: timedelta,
    ) -> "ProcessGroup":
        assert torch.distributed.is_xccl_available()
        from torch.distributed import ProcessGroup
        from torch.distributed.distributed_c10d import ProcessGroupXCCL

        pg: ProcessGroup = ProcessGroup(prefix_store, group_rank, group_size)

        backend_options = ProcessGroupXCCL.Options()
        backend_options._timeout = timeout

        backend_class = ProcessGroupXCCL(
            prefix_store, group_rank, group_size, backend_options
        )
        backend_type = ProcessGroup.BackendType.XCCL
        pg._set_default_backend(backend_type)
        backend_class._set_sequence_number_for_group()

        pg._register_backend(torch.device("xpu"), backend_type, backend_class)
        return pg

    @classmethod
    def num_compute_units(cls, device_id: int = 0) -> int:
        return torch.xpu.get_device_properties(device_id).max_compute_units

    @classmethod
    def use_custom_op_collectives(cls) -> bool:
        return True


def _decode_c_str(raw: bytes | str) -> str:
    if isinstance(raw, bytes):
        return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
    return raw.strip()


_ZES_DEVICE_PROPERTY_FLAG_INTEGRATED = 1 << 0
_PCI_ADDR_SORT_SENTINEL = (0xFFFFFFFF, 0xFF, 0xFF, 0xFF)


# Level Zero Sysman (pyzes) utils.
# Note that Sysman enumerates all physical devices regardless of
# `ZE_AFFINITY_MASK` and does not apply core Level Zero's PCI bus sort.
# We sort by PCI BDF (and discrete-before-integrated unless
# `ZE_ENABLE_PCI_ID_DEVICE_ORDER` is set) to match SYCL / `torch.xpu`
# ordering without initializing a SYCL/XPU runtime context.
class ZesXPUPlatform(XPUPlatformBase):
    @classmethod
    def _get_zes_drivers(cls) -> list[Any]:
        driver_count = ctypes.c_uint32(0)
        if (
            pyzes.zesDriverGet(ctypes.byref(driver_count), None)
            != pyzes.ZE_RESULT_SUCCESS
            or driver_count.value == 0
        ):
            return []
        drivers = (pyzes.zes_driver_handle_t * driver_count.value)()
        if (
            pyzes.zesDriverGet(ctypes.byref(driver_count), drivers)
            != pyzes.ZE_RESULT_SUCCESS
        ):
            return []
        return list(drivers)

    @classmethod
    def _get_zes_device_properties(cls, handle: Any) -> Any:
        props = pyzes.zes_device_properties_t()
        props.stype = pyzes.ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES
        props.pNext = None
        if (
            pyzes.zesDeviceGetProperties(handle, ctypes.byref(props))
            != pyzes.ZE_RESULT_SUCCESS
        ):
            raise RuntimeError("zesDeviceGetProperties failed")
        return props

    @classmethod
    def _get_zes_pci_address(cls, handle: Any) -> tuple[int, int, int, int] | None:
        pci_props = pyzes.zes_pci_properties_t()
        pci_props.stype = pyzes.ZES_STRUCTURE_TYPE_PCI_PROPERTIES
        pci_props.pNext = None
        if (
            pyzes.zesDevicePciGetProperties(handle, ctypes.byref(pci_props))
            != pyzes.ZE_RESULT_SUCCESS
        ):
            return None
        addr = pci_props.address
        return (int(addr.domain), int(addr.bus), int(addr.device), int(addr.function))

    @classmethod
    def _get_zes_pci_bdf(cls, handle: Any) -> str | None:
        addr = cls._get_zes_pci_address(handle)
        if addr is None:
            return None
        domain, bus, device, function = addr
        return f"{domain:04x}:{bus:02x}:{device:02x}.{function:x}"

    @classmethod
    def _get_zes_gpu_entries(
        cls,
    ) -> list[tuple[Any, bool, int, tuple[int, int, int, int]]]:
        """Return (handle, is_integrated, num_subdevices, pci_addr) in core L0 order."""
        entries: list[tuple[Any, bool, int, tuple[int, int, int, int]]] = []
        for driver in cls._get_zes_drivers():
            dev_count = ctypes.c_uint32(0)
            if (
                pyzes.zesDeviceGet(driver, ctypes.byref(dev_count), None)
                != pyzes.ZE_RESULT_SUCCESS
                or dev_count.value == 0
            ):
                continue
            devs = (pyzes.zes_device_handle_t * dev_count.value)()
            if (
                pyzes.zesDeviceGet(driver, ctypes.byref(dev_count), devs)
                != pyzes.ZE_RESULT_SUCCESS
            ):
                continue
            for dev in devs:
                props = pyzes.zes_device_properties_t()
                props.stype = pyzes.ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES
                ext_props = pyzes.zes_device_ext_properties_t()
                ext_props.stype = pyzes.ZES_STRUCTURE_TYPE_DEVICE_EXT_PROPERTIES
                ext_props.pNext = None
                props.pNext = ctypes.cast(ctypes.pointer(ext_props), ctypes.c_void_p)
                if (
                    pyzes.zesDeviceGetProperties(dev, ctypes.byref(props))
                    != pyzes.ZE_RESULT_SUCCESS
                ):
                    continue
                if props.core.type != pyzes.ZE_DEVICE_TYPE_GPU:
                    continue
                is_integrated = bool(
                    (ext_props.flags | props.core.flags)
                    & _ZES_DEVICE_PROPERTY_FLAG_INTEGRATED
                )
                pci_addr = cls._get_zes_pci_address(dev) or _PCI_ADDR_SORT_SENTINEL
                entries.append((dev, is_integrated, int(props.numSubdevices), pci_addr))

        # Match NEO::ExecutionEnvironment::comparePciIdBusNumber:
        # discrete GPUs before integrated GPUs unless ZE_ENABLE_PCI_ID_DEVICE_ORDER
        # is enabled, then ascending PCI (domain, bus, device, function).
        pci_order_env = os.environ.get("ZE_ENABLE_PCI_ID_DEVICE_ORDER", "").strip()
        if pci_order_env not in ("", "0", "false", "False", "FALSE"):
            entries.sort(key=lambda e: e[3])
        else:
            entries.sort(key=lambda e: (e[1], e[3]))
        return entries

    @classmethod
    def _get_zes_gpu_handles(cls) -> list[Any]:
        return [entry[0] for entry in cls._get_zes_gpu_entries()]

    @classmethod
    def _get_physical_zes_device_entries(
        cls,
    ) -> list[tuple[Any, int | None, bool]]:
        """Enumerate physical (handle, subdevice_id, is_integrated) entries."""
        root_entries = cls._get_zes_gpu_entries()
        hierarchy = os.environ.get("ZE_FLAT_DEVICE_HIERARCHY", "").upper()
        if hierarchy == "COMPOSITE":
            return [(h, None, is_igpu) for h, is_igpu, _, _ in root_entries]

        devices: list[tuple[Any, int | None, bool]] = []
        for handle, is_igpu, num_subdevices, _ in root_entries:
            if not is_igpu and num_subdevices > 0:
                sub_props = (pyzes.zes_subdevice_exp_properties_t * num_subdevices)()
                for p in sub_props:
                    p.stype = pyzes.ZES_STRUCTURE_TYPE_SUBDEVICE_EXP_PROPERTIES
                    p.pNext = None
                count = ctypes.c_uint32(num_subdevices)
                if (
                    pyzes.zesDeviceGetSubDevicePropertiesExp(
                        handle, ctypes.byref(count), sub_props
                    )
                    == pyzes.ZE_RESULT_SUCCESS
                    and count.value > 0
                ):
                    for i in range(count.value):
                        devices.append((handle, int(sub_props[i].subdeviceId), is_igpu))
                else:
                    for sub_id in range(num_subdevices):
                        devices.append((handle, sub_id, is_igpu))
            else:
                devices.append((handle, None, is_igpu))
        return devices

    @classmethod
    def _get_visible_zes_devices(cls) -> list[tuple[Any, int | None]]:
        """Return visible (handle, subdevice_id) entries honoring ZE_AFFINITY_MASK."""
        root_entries = cls._get_zes_gpu_entries()
        physical_entries = cls._get_physical_zes_device_entries()
        mask = os.environ.get(cls.device_control_env_var, "").strip()
        if not mask:
            visible_entries = physical_entries
        else:
            visible_entries = []
            for token in (t.strip() for t in mask.split(",") if t.strip()):
                if "." in token:
                    root_str, sub_str = token.split(".", 1)
                    root_idx = int(root_str)
                    sub_idx = int(sub_str)
                    handle, is_igpu, _, _ = root_entries[root_idx]
                    visible_entries.append((handle, sub_idx, is_igpu))
                elif "-" in token:
                    start_str, end_str = token.split("-", 1)
                    for idx in range(int(start_str), int(end_str) + 1):
                        visible_entries.append(physical_entries[idx])
                else:
                    idx = cls.device_control_id_to_physical_device_id(token)
                    visible_entries.append(physical_entries[idx])

        # Match PyTorch/SYCL: discrete GPUs take priority when any are visible.
        dgpu_devices = [(h, sub) for h, sub, is_igpu in visible_entries if not is_igpu]
        if dgpu_devices:
            return dgpu_devices
        return [(h, sub) for h, sub, _ in visible_entries]

    @classmethod
    def _resolve_zes_device(cls, device_id: int) -> tuple[Any, int | None]:
        if platform_interface._assigned_physical_gpu_ids is not None:
            physical_id = cls.device_id_to_physical_device_id(device_id)
            handle, subdevice_id, _ = cls._get_physical_zes_device_entries()[
                physical_id
            ]
            return handle, subdevice_id
        return cls._get_visible_zes_devices()[device_id]

    @classmethod
    def device_control_id_to_physical_device_id(cls, device_id: str) -> int:
        try:
            return int(device_id)
        except ValueError:
            pass
        if "." in device_id:
            return int(device_id.split(".", 1)[0])

        raw_uuid = uuid.UUID(device_id).bytes
        zes_uuid = pyzes.zes_uuid_t()
        for i, b in enumerate(raw_uuid):
            zes_uuid.id[i] = b

        handles = cls._get_zes_gpu_handles()
        handle_ptrs = [ctypes.cast(h, ctypes.c_void_p).value for h in handles]
        for driver in cls._get_zes_drivers():
            dev_handle = pyzes.zes_device_handle_t()
            on_subdevice = pyzes.ze_bool_t(0)
            subdevice_id = ctypes.c_uint32(0)
            res = pyzes.zesDriverGetDeviceByUuidExp(
                driver,
                zes_uuid,
                ctypes.byref(dev_handle),
                ctypes.byref(on_subdevice),
                ctypes.byref(subdevice_id),
            )
            if res == pyzes.ZE_RESULT_SUCCESS:
                ptr = ctypes.cast(dev_handle, ctypes.c_void_p).value
                if ptr in handle_ptrs:
                    return handle_ptrs.index(ptr)
        raise ValueError(f"Could not resolve XPU device_id {device_id!r} via pyzes")

    @classmethod
    def device_count(cls) -> int:
        return len(cls._get_visible_zes_devices())

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        handle, _ = cls._resolve_zes_device(device_id)
        props = cls._get_zes_device_properties(handle)
        return _decode_c_str(props.core.name) or _decode_c_str(props.modelName)

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        handle, subdevice_id = cls._resolve_zes_device(device_id)
        if subdevice_id is not None:
            sub_count = ctypes.c_uint32(0)
            if (
                pyzes.zesDeviceGetSubDevicePropertiesExp(
                    handle, ctypes.byref(sub_count), None
                )
                == pyzes.ZE_RESULT_SUCCESS
                and sub_count.value > 0
            ):
                sub_props = (pyzes.zes_subdevice_exp_properties_t * sub_count.value)()
                for p in sub_props:
                    p.stype = pyzes.ZES_STRUCTURE_TYPE_SUBDEVICE_EXP_PROPERTIES
                    p.pNext = None
                if (
                    pyzes.zesDeviceGetSubDevicePropertiesExp(
                        handle, ctypes.byref(sub_count), sub_props
                    )
                    == pyzes.ZE_RESULT_SUCCESS
                ):
                    for p in sub_props:
                        if p.subdeviceId == subdevice_id:
                            return str(uuid.UUID(bytes=bytes(p.uuid.id)))

        props = cls._get_zes_device_properties(handle)
        return str(uuid.UUID(bytes=bytes(props.core.uuid.id)))

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        handle, subdevice_id = cls._resolve_zes_device(device_id)
        mem_count = ctypes.c_uint32(0)
        if (
            pyzes.zesDeviceEnumMemoryModules(handle, ctypes.byref(mem_count), None)
            != pyzes.ZE_RESULT_SUCCESS
            or mem_count.value == 0
        ):
            return super().get_device_total_memory(device_id)

        mem_handles = (pyzes.zes_mem_handle_t * mem_count.value)()
        if (
            pyzes.zesDeviceEnumMemoryModules(
                handle, ctypes.byref(mem_count), mem_handles
            )
            != pyzes.ZE_RESULT_SUCCESS
        ):
            return super().get_device_total_memory(device_id)

        total_bytes = 0
        for mem_handle in mem_handles:
            mem_props = pyzes.zes_mem_properties_t()
            mem_props.stype = pyzes.ZES_STRUCTURE_TYPE_MEM_PROPERTIES
            mem_props.pNext = None
            if (
                pyzes.zesMemoryGetProperties(mem_handle, ctypes.byref(mem_props))
                != pyzes.ZE_RESULT_SUCCESS
            ):
                continue
            if mem_props.location != pyzes.ZES_MEM_LOC_DEVICE:
                continue
            if (
                subdevice_id is not None
                and mem_props.onSubdevice
                and mem_props.subdeviceId != subdevice_id
            ):
                continue

            mem_state = pyzes.zes_mem_state_t()
            mem_state.stype = pyzes.ZES_STRUCTURE_TYPE_MEM_STATE
            mem_state.pNext = None
            if (
                pyzes.zesMemoryGetState(mem_handle, ctypes.byref(mem_state))
                == pyzes.ZE_RESULT_SUCCESS
                and mem_state.size > 0
            ):
                total_bytes += int(mem_state.size)
            elif mem_props.physicalSize > 0:
                total_bytes += int(mem_props.physicalSize)

        if total_bytes > 0:
            return total_bytes
        return super().get_device_total_memory(device_id)

    @classmethod
    def num_compute_units(cls, device_id: int = 0) -> int:
        handle, _ = cls._resolve_zes_device(device_id)
        props = cls._get_zes_device_properties(handle)
        core = props.core
        eus = (
            int(core.numSlices)
            * int(core.numSubslicesPerSlice)
            * int(core.numEUsPerSubslice)
        )
        if eus > 0:
            return eus
        return super().num_compute_units(device_id)

    @classmethod
    def get_all_gpu_pci_bus_ids(cls) -> dict[int, str]:
        """Query pyzes for physical GPU index -> PCI bus ID mapping."""
        out: dict[int, str] = {}
        for idx, handle in enumerate(cls._get_zes_gpu_handles()):
            bdf = cls._get_zes_pci_bdf(handle)
            if bdf is not None:
                out[idx] = bdf
        if not out:
            raise RuntimeError("pyzes returned no GPU PCI bus ID rows")
        return out

    @classmethod
    def get_device_numa_node(cls, device_id: int = 0) -> int | None:
        """Get the NUMA node ID for a visible XPU device."""
        try:
            handle, _ = cls._resolve_zes_device(device_id)
            bdf = cls._get_zes_pci_bdf(handle)
            if bdf is None:
                return None
            numa_node_path = Path(f"/sys/bus/pci/devices/{bdf}/numa_node")
            numa_node = int(numa_node_path.read_text().strip())
            return numa_node if numa_node >= 0 else None
        except Exception as e:
            logger.warning("Failed to get NUMA node for XPU %d: %s", device_id, e)
            return None

    @classmethod
    def get_all_device_numa_nodes(cls) -> list[int] | None:
        """Get NUMA nodes for all visible XPU devices."""
        try:
            device_count = cls.device_count()
            if device_count <= 0:
                return None
            numa_nodes: list[int] = []
            for device_id in range(device_count):
                numa_node = cls.get_device_numa_node(device_id)
                if numa_node is None:
                    logger.warning(
                        "Could not detect NUMA node for XPU %d, "
                        "disabling automatic NUMA binding",
                        device_id,
                    )
                    return None
                numa_nodes.append(numa_node)
            return numa_nodes
        except Exception as e:
            logger.warning("Failed to get NUMA nodes for XPUs: %s", e)
            return None


class NonZesXPUPlatform(XPUPlatformBase):
    @classmethod
    def get_device_numa_node(cls, device_id: int = 0) -> int | None:
        return None

    @classmethod
    def get_all_device_numa_nodes(cls) -> list[int] | None:
        return None


# Autodetect either pyzes-enabled or non-pyzes XPU platform
# based on whether Level Zero Sysman (pyzes) is available.
zes_available = False
try:
    import pyzes

    if pyzes.zesInit(0) == pyzes.ZE_RESULT_SUCCESS:
        _driver_count = ctypes.c_uint32(0)
        if (
            pyzes.zesDriverGet(ctypes.byref(_driver_count), None)
            == pyzes.ZE_RESULT_SUCCESS
            and _driver_count.value > 0
        ):
            zes_available = True
except Exception:
    zes_available = False

XPUPlatform = ZesXPUPlatform if zes_available else NonZesXPUPlatform
