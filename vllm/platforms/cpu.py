# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import glob
import os
import platform
import subprocess
import sys
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.utils.cpu_resource_utils import (
    DEVICE_CONTROL_ENV_VAR,
    get_memory_node_info,
    get_visible_memory_node,
)
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.attention.backends.mla.prefill.registry import MLAPrefillBackendEnum
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .interface import (
    CpuArchEnum,
    Platform,
    PlatformEnum,
    get_assigned_physical_gpu_ids,
)

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backends.mla.prefill.base import (
        MLAPrefillBackend,
    )
    from vllm.v1.attention.backends.mla.prefill.selector import MLAPrefillSelectorConfig
    from vllm.v1.attention.selector import AttentionSelectorConfig
else:
    VllmConfig = None

_TRITON_CPU_KERNEL_HEURISTICS = {
    # Triton-CPU lowers the bitmask unpack in these kernels to IR quadratic in
    # the block size: ~70 s per cold compile at 8192, ~2 s at 1024, at no
    # runtime cost.
    "vllm.v1.worker.gpu.sample.penalties._penalties_kernel": {"BLOCK_SIZE": 1024},
    "vllm.v1.worker.gpu.structured_outputs._apply_grammar_bitmask_kernel": {
        "BLOCK_SIZE": 1024
    },
}


def _cpu_mamba_backend(vllm_config: VllmConfig) -> str:
    """Return the CPU state backend selected by the model configuration."""
    model_config = vllm_config.model_config
    if model_config is None:
        return "none"

    hf_config = getattr(model_config, "hf_text_config", None)
    model_type = str(getattr(hf_config, "model_type", "")).lower()
    architecture = str(getattr(model_config, "architecture", "")).lower()
    layer_types = getattr(hf_config, "layer_types", None)
    has_linear_attention = isinstance(layer_types, (list, tuple)) and (
        "linear_attention" in layer_types
    )

    try:
        has_inner_state = bool(model_config.has_inner_state)
    except (AttributeError, RuntimeError):
        has_inner_state = False

    if not (has_inner_state or has_linear_attention):
        return "none"

    fallback_backend = model_type or architecture or "unknown"
    if not has_linear_attention:
        return fallback_backend

    try:
        model_cls, _ = model_config.registry.resolve_model_cls(
            model_config.architecture,
            model_config=model_config,
        )
    except Exception:
        return fallback_backend

    try:
        state_dtypes = model_cls.get_mamba_state_dtype_from_config(vllm_config)
    except Exception:
        return fallback_backend

    if not isinstance(state_dtypes, tuple) or len(state_dtypes) != 2:
        return fallback_backend

    if vllm_config.cache_config.mamba_ssm_cache_dtype == "float16":
        cache_dtype = torch.float16
    elif vllm_config.cache_config.mamba_ssm_cache_dtype == "bfloat16":
        cache_dtype = torch.bfloat16
    else:
        return fallback_backend

    if state_dtypes[1] == cache_dtype:
        return "gdn"

    return fallback_backend


def get_max_threads(pid=0):
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(pid))
    elif platform.system() == "Darwin":
        return os.cpu_count()
    else:
        raise NotImplementedError("Unsupported OS")


class CpuPlatform(Platform):
    _enum = PlatformEnum.CPU
    device_name: str = "cpu"
    device_type: str = "cpu"
    dispatch_key: str = "CPU"
    dist_backend: str = "gloo"
    device_control_env_var = DEVICE_CONTROL_ENV_VAR

    @property
    def supported_dtypes(self) -> list[torch.dtype]:
        if self.get_cpu_architecture() == CpuArchEnum.POWERPC:
            return [torch.bfloat16, torch.float32, torch.float16]
        elif self.get_cpu_architecture() == CpuArchEnum.ARM and sys.platform.startswith(
            "darwin"
        ):
            # sysctl exits non-zero when the OID is absent, so check_output would
            # raise instead of letting the fp16/fp32 fallback below run.
            bf16 = (
                subprocess.run(
                    ["sysctl", "-n", "hw.optional.arm.FEAT_BF16"], capture_output=True
                ).stdout.strip()
                == b"1"
            )
            if bf16:
                return [torch.bfloat16, torch.float16, torch.float32]
            return [torch.float16, torch.float32]
        elif self.get_cpu_architecture() == CpuArchEnum.RISCV:
            return [torch.bfloat16, torch.float16, torch.float32]
        # x86/aarch64 CPU has supported both bf16 and fp16 natively.
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def check_runner_kv_caches_multi_layer(cls) -> None:
        pass

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return "cpu"

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        if attn_selector_config.use_sparse:
            raise NotImplementedError("Sparse Attention is not supported on CPU.")
        kv_cache_dtype = attn_selector_config.kv_cache_dtype
        if attn_selector_config.use_mla:
            if kv_cache_dtype not in (None, "auto", "bfloat16", "float16"):
                raise ValueError(
                    f"--kv-cache-dtype {kv_cache_dtype} is not supported by "
                    "MLA attention on CPU."
                )
            amx_available = (
                cls.get_cpu_architecture() == CpuArchEnum.X86
                and torch.cpu._is_amx_tile_supported()
            )
            if amx_available and selected_backend != AttentionBackendEnum.CPU_MLA:
                # Prefer AMX when available, unless CPU_MLA was explicitly requested.
                if (
                    selected_backend is not None
                    and selected_backend != AttentionBackendEnum.AMX_MLA
                ):
                    logger.info("Cannot use %s backend on CPU.", selected_backend)
                logger.debug_once(
                    "Using %s backend.", AttentionBackendEnum.AMX_MLA.name
                )
                return AttentionBackendEnum.AMX_MLA.get_path()
            # Reference MLA implementation on CPU. Performance is not the
            # goal here; the backend simply wires the CPU decode kernel
            # (`mla_decode_kvcache`) and an SDPA-based prefill together with
            # the shared MLA scaffolding so that DeepSeek-style models can
            # execute on CPU.
            if selected_backend is not None and selected_backend not in (
                AttentionBackendEnum.CPU_MLA,
                AttentionBackendEnum.AMX_MLA,
            ):
                logger.info("Cannot use %s backend on CPU.", selected_backend)
            logger.debug_once("Using %s backend.", AttentionBackendEnum.CPU_MLA.name)
            return AttentionBackendEnum.CPU_MLA.get_path()
        if (
            selected_backend is not None
            and selected_backend != AttentionBackendEnum.CPU_ATTN
        ):
            logger.info("Cannot use %s backend on CPU.", selected_backend)
        if not AttentionBackendEnum.CPU_ATTN.get_class().supports_kv_cache_dtype(
            kv_cache_dtype
        ):
            raise ValueError(
                f"--kv-cache-dtype {kv_cache_dtype} is not supported by the CPU "
                "attention backend on this host."
            )
        return AttentionBackendEnum.CPU_ATTN.get_path()

    @classmethod
    def get_mla_prefill_backend_cls(
        cls,
        mla_selector_config: "MLAPrefillSelectorConfig",
    ) -> "type[MLAPrefillBackend]":
        """Get the MLA prefill backend class of a device."""
        for backend_enum in (MLAPrefillBackendEnum.ZEN_CPU, MLAPrefillBackendEnum.CPU):
            try:
                cpu_backend_cls = backend_enum.get_class()
            except ImportError:
                continue
            if cpu_backend_cls.is_available():
                return cpu_backend_cls
        raise ValueError("No valid CPU MLA prefill backend found.")

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        meminfo = get_memory_node_info(device_id)

        return meminfo.total_memory

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        """Set the device for the current platform."""
        torch.cpu.set_device(device)

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        pass

    @classmethod
    def inference_mode(cls):
        return torch.no_grad()

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        model_config = vllm_config.model_config

        # Import lazily: vllm.triton_utils imports vllm.platforms.current_platform,
        # which is still being resolved while this platform class is loading.
        from vllm.triton_utils import HAS_TRITON

        # Non-x86 CPUs without Triton use the standalone CPU model runner.
        if cls.get_cpu_architecture() == CpuArchEnum.X86 and not HAS_TRITON:
            raise RuntimeError("vLLM on x86 CPUs requires Triton (triton-cpu).")

        # Models that choose their own attention backend (e.g. MiMo-V2's DiffKV
        # gate) honor the requested one, so request CPU_ATTN explicitly.
        if (
            model_config is not None
            and not model_config.use_mla
            and vllm_config.attention_config.backend is None
        ):
            vllm_config.attention_config.backend = AttentionBackendEnum.CPU_ATTN

        cache_config = vllm_config.cache_config

        is_deepseek_v4 = (
            model_config is not None
            and getattr(model_config.hf_config, "model_type", None) == "deepseek_v4"
        )

        # The CPU MLA decode kernel only compiles with block_size=16 today
        # (see csrc/cpu/mla_decode.cpp). If the model uses MLA we override
        # the default block size regardless of user preference to avoid a
        # runtime kernel dispatch failure. AMX MLA has no such constraint
        # (same AMX-available condition as get_attn_backend_cls), so it's
        # excluded from this override. DeepSeek-V4 is also excluded here and
        # handled in its own branch below: its sparse-MLA and indexer
        # backends declare block_size=256 as their only supported kernel
        # block size (DeepseekV4SparseMLABackend/DeepseekV4IndexerBackend),
        # so it needs the same override-regardless-of-preference treatment
        # as CPU MLA, just with a different value.
        cpu_mla_enabled = (
            not is_deepseek_v4
            and model_config is not None
            and getattr(model_config, "use_mla", False)
        )
        amx_mla_enabled = (
            cpu_mla_enabled
            and cls.get_cpu_architecture() == CpuArchEnum.X86
            and torch.cpu._is_amx_tile_supported()
            and vllm_config.attention_config.backend != AttentionBackendEnum.CPU_MLA
        )
        reference_cpu_mla_enabled = cpu_mla_enabled and not amx_mla_enabled
        # DeepSeek-V4's CPU attention/indexer kernels
        # (csrc/cpu/sgl-kernels/{flash_mla,store_cache,compressor,
        # paged_mqa_logits,topk}.cpp) are AMX-kernel-backed and built on the
        # same paged/position-indexed conventions as the GPU/XPU backends
        # (block_table/slot_mapping addressing throughout, chunk metadata
        # that already carries per-token causal offsets for partial/extend
        # continuation) -- so they support chunked prefill and prefix
        # caching the same way. `amx_mla_enabled` above deliberately
        # excludes DeepSeek-V4 (it has its own block-size requirements,
        # unrelated to chunked-prefill support), so it can't be reused here.
        amx_mla_or_dsv4_enabled = amx_mla_enabled or (
            is_deepseek_v4
            and cls.get_cpu_architecture() == CpuArchEnum.X86
            and torch.cpu._is_amx_tile_supported()
        )
        if reference_cpu_mla_enabled:
            if cache_config.user_specified_block_size and cache_config.block_size != 16:
                logger.warning(
                    "CPU MLA backend requires block_size=16, overriding "
                    "user-specified block_size=%s.",
                    cache_config.block_size,
                )
            cache_config.block_size = 16
        elif is_deepseek_v4:
            if (
                cache_config.user_specified_block_size
                and cache_config.block_size != 256
            ):
                logger.warning(
                    "DeepSeek-V4 CPU backend requires block_size=256, "
                    "overriding user-specified block_size=%s.",
                    cache_config.block_size,
                )
            cache_config.block_size = 256
        elif (
            cache_config.user_specified_block_size and cache_config.block_size % 32 != 0
        ):
            logger.warning(
                "CPU backend prefers block_size is multiples of 32, "
                "otherwise the performance is not optimized."
            )

        # Accelerated GDN uses AMX tiles or AVX-512BF16 VDPBF16PS.
        if (
            torch.cpu._is_avx512_bf16_supported()
            and cache_config.mamba_ssm_cache_dtype != "float32"
        ):
            mamba_backend = _cpu_mamba_backend(vllm_config)
            if (
                cache_config.mamba_ssm_cache_dtype in ("float16", "bfloat16")
                and mamba_backend == "gdn"
            ):
                logger.info(
                    "Using %s SSM state storage for the CPU accelerated GDN backend.",
                    cache_config.mamba_ssm_cache_dtype,
                )
            else:
                cache_config.mamba_ssm_cache_dtype = "float32"
                logger.warning(
                    "Reset SSM cache type to float32 for accelerated GDN mamba "
                    "backend '%s'.",
                    mamba_backend,
                )

        # Legacy setting
        env_key = "VLLM_CPU_KVCACHE_SPACE"
        if env_key in os.environ and os.environ[env_key] != "":
            kv_cache_space = int(os.environ[env_key])
            cache_config.kv_cache_memory_bytes = kv_cache_space * GiB_bytes

        scheduler_config = vllm_config.scheduler_config
        # async scheduling is not required on CPU
        scheduler_config.async_scheduling = False

        parallel_config = vllm_config.parallel_config
        if (
            os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1") == "1"
            and parallel_config.distributed_executor_backend == "uni"
        ):
            # OMP requires the MP executor to function correctly, UniProc
            # is not supported as it is not possible to set the OMP
            # environment correctly
            parallel_config.distributed_executor_backend = "mp"

        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "vllm.v1.worker.cpu_worker.CPUWorker"
        # Disable DBO
        if parallel_config.enable_dbo:
            logger.warning_once("Dual-Batch Overlap is not supported on CPU, disabled.")
            parallel_config.enable_dbo = False

        # CPU doesn't capture CUDA graphs. compile_sizes can expand these sizes.
        from vllm.config import CompilationMode

        vllm_config.compilation_config.cudagraph_capture_sizes = []

        compilation_config = vllm_config.compilation_config
        if vllm_config.compilation_config.mode == CompilationMode.VLLM_COMPILE:
            # Note: vLLM V1 is using PIECEWISE level compilation, which will
            # take time to compile kernels just-in-time with the inductor
            # backend. For CPU CI tests, most of them are executed fast and
            # compilations consume too much time, even with torch compile
            # cache. So use VLLM_CPU_CI_ENV to indicate the CI environment,
            # and just execute model with dynamo + eager mode to save time.
            # VLLM_CPU_CI_ENV is only used as an internal variable.
            backend = "eager" if envs.VLLM_CPU_CI_ENV else "inductor"

            compilation_config.mode = CompilationMode.DYNAMO_TRACE_ONCE
            compilation_config.backend = backend
            compilation_config.inductor_compile_config.update(
                {
                    "dce": True,
                    "size_asserts": False,
                    "nan_asserts": False,
                    "epilogue_fusion": True,
                }
            )
            compilation_config.inductor_compile_config.setdefault(
                "cpp.dynamic_threads", True
            )
            compilation_config.ir_enable_torch_wrap = False

        if vllm_config.lora_config is not None:
            compilation_config.mode = CompilationMode.NONE

        if (
            cls.get_cpu_architecture() == CpuArchEnum.ARM
            and "+gelu" not in compilation_config.custom_ops
            and "-gelu" not in compilation_config.custom_ops
        ):
            compilation_config.custom_ops.append("+gelu")
        if (
            cls.get_cpu_architecture() == CpuArchEnum.ARM
            and "+gelu_tanh" not in compilation_config.custom_ops
            and "-gelu_tanh" not in compilation_config.custom_ops
        ):
            compilation_config.custom_ops.append("+gelu_tanh")
        if (
            cls.get_cpu_architecture() == CpuArchEnum.ARM
            and "+gelu_and_mul" not in compilation_config.custom_ops
            and "-gelu_and_mul" not in compilation_config.custom_ops
        ):
            compilation_config.custom_ops.append("+gelu_and_mul")

        vllm_config.profiler_config.torch_profiler_dump_cuda_time_total = False

        assert vllm_config.device_config.device_type == "cpu"

        #
        # Environment variables for CPU executor
        #

        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        # Note: to avoid the error 'nthreads cannot be larger than environment
        # variable "NUMEXPR_MAX_THREADS" (64)'.
        os.environ["NUMEXPR_MAX_THREADS"] = str(get_max_threads())

        # Disable torch async compiling which won't work with daemonic processes
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"

        # Disable multi-stream for shared experts as no Stream on CPU
        os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"

        # Avoid inductor generates num_thread() and breaks the thread binding
        os.environ["TORCHINDUCTOR_CPP_DYNAMIC_THREADS"] = "1"

        # NIXL's Mamba descriptors require DS conv state storage. Select it
        # before cache shapes are created, while preserving an explicit layout.
        conv_state_layout_env = "VLLM_SSM_CONV_STATE_LAYOUT"
        if conv_state_layout_env not in os.environ:
            kv_transfer_config = vllm_config.kv_transfer_config
            uses_nixl = kv_transfer_config is not None and any(
                kv_transfer_config.has_connector(name)
                for name in (
                    "NixlConnector",
                    "NixlPullConnector",
                    "NixlPushConnector",
                )
            )
            if uses_nixl:
                os.environ[conv_state_layout_env] = "DS"
            elif torch.cpu._is_avx512_bf16_supported():
                os.environ[conv_state_layout_env] = "SD"

        ld_preload_str = os.getenv("LD_PRELOAD", "")
        cpu_architecture = Platform.get_cpu_architecture()

        if (
            platform.system() == "Linux"
            and cpu_architecture
            in (
                CpuArchEnum.ARM,
                CpuArchEnum.POWERPC,
                CpuArchEnum.X86,
                CpuArchEnum.S390X,
            )
            and not (
                "libomp" in ld_preload_str
                or "libgomp" in ld_preload_str
                or "libiomp" in ld_preload_str
            )
        ):
            # We need to LD_PRELOAD PyTorch's libgomp, otherwise only
            # one core will be properly utilized when we thread-bind
            # See: https://github.com/vllm-project/vllm/issues/27369
            # TODO: Remove once:
            # https://github.com/pytorch/pytorch/issues/166087 is fixed

            # We need to find the location of PyTorch's libgomp
            torch_pkg = os.path.dirname(torch.__file__)
            site_root = os.path.dirname(torch_pkg)
            # Search both torch.libs and torch/lib - See:
            # https://github.com/vllm-project/vllm/issues/30470
            torch_libs_paths = [
                os.path.join(site_root, "torch.libs"),
                os.path.join(torch_pkg, "lib"),
            ]
            pytorch_libgomp_so_candidates = []
            for torch_libs in torch_libs_paths:
                pytorch_libgomp_so_candidates.extend(
                    glob.glob(os.path.join(torch_libs, "libgomp*.so*"))
                )
            if pytorch_libgomp_so_candidates:
                pytorch_libgomp_so = pytorch_libgomp_so_candidates[0]
                if ld_preload_str:
                    ld_preload_str += ":"
                ld_preload_str += pytorch_libgomp_so
                os.environ["LD_PRELOAD"] = ld_preload_str

        # LD_PRELOAD libtcmalloc, bundled under vllm/libs to reduce
        # memory allocation overhead
        if (
            platform.system() == "Linux"
            and cpu_architecture
            in (CpuArchEnum.ARM, CpuArchEnum.X86, CpuArchEnum.S390X)
            and "libtcmalloc" not in ld_preload_str
        ):
            vllm_pkg = os.path.dirname(os.path.dirname(__file__))
            tcmalloc_so = None
            for pattern in ("libtcmalloc_minimal*.so*", "libtcmalloc.so*"):
                tcmalloc_so_candidates = glob.glob(
                    os.path.join(vllm_pkg, "libs", pattern)
                )
                if tcmalloc_so_candidates:
                    tcmalloc_so = tcmalloc_so_candidates[0]
                    break

            if tcmalloc_so is not None:
                if ld_preload_str:
                    ld_preload_str = f"{tcmalloc_so}:{ld_preload_str}"
                else:
                    ld_preload_str = tcmalloc_so
                os.environ["LD_PRELOAD"] = ld_preload_str

        os.environ["LOCAL_WORLD_SIZE"] = str(
            vllm_config.parallel_config.tensor_parallel_size
        )

        if (
            model_config is not None
            and model_config.use_mla
            and not amx_mla_or_dsv4_enabled
        ):
            if (
                model_config.is_hybrid
                and vllm_config.cache_config.enable_prefix_caching
            ):
                raise ValueError(
                    "MLA on a non-GPU platform does not support prefix caching "
                    "for hybrid Mamba models; pass --no-enable-prefix-caching."
                )
            logger.info_once(
                "MLA is enabled on a non-GPU platform; forcing chunked "
                "prefill and prefix caching to be disabled."
            )
            vllm_config.scheduler_config.enable_chunked_prefill = False
            vllm_config.cache_config.enable_prefix_caching = False
            vllm_config.scheduler_config.max_num_batched_tokens = max(
                vllm_config.model_config.max_model_len,
                vllm_config.scheduler_config.DEFAULT_MAX_NUM_BATCHED_TOKENS,
            )

    @classmethod
    def uses_packed_hybrid_kv_cache(cls, vllm_config: "VllmConfig") -> bool:
        from vllm.config.cache import _layout_from_name
        from vllm.distributed.kv_transfer.kv_connector.utils import (
            get_current_attn_backends,
            get_kv_connector_cache_layout,
        )
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
        from vllm.v1.kv_cache_layout import KVCacheLayout

        model_config = vllm_config.model_config
        compilation_config = getattr(vllm_config, "compilation_config", None)
        if (
            model_config is None
            or not model_config.is_hybrid
            or compilation_config is None
            or not compilation_config.static_forward_context
            or vllm_config.parallel_config.pipeline_parallel_size > 1
            or vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
        ):
            return False

        requested = (
            vllm_config.cache_config.kv_cache_layout
            or envs.VLLM_KV_CACHE_LAYOUT
            or get_kv_connector_cache_layout(vllm_config)
        )
        if (
            requested is not None
            and _layout_from_name(requested) != KVCacheLayout.BLHNC
        ):
            return False

        backends = get_current_attn_backends(vllm_config)
        attn_backends = [b for b in backends if not b.is_ssm()]
        return (
            any(issubclass(b, GDNAttentionBackend) for b in backends)
            and bool(attn_backends)
            and all(
                (layouts := b.supported_kv_cache_layouts()) is not None
                and KVCacheLayout.BLHNC in layouts
                for b in attn_backends
            )
        )

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: "VllmConfig") -> None:
        model_config = vllm_config.model_config
        if model_config is None:
            return
        backend_classes = cls._find_non_ssm_backends(vllm_config)
        if not backend_classes:
            return

        # Not in check_and_update_config(), which reruns with every
        # VllmConfig.__post_init__ and would undo the hybrid alignment below.
        cache_config = vllm_config.cache_config
        use_packed_hybrid = cls.uses_packed_hybrid_kv_cache(vllm_config)
        if not cache_config.user_specified_block_size:
            # 256 tokens lets a packed attention row fit an FP32 GDN state
            # even under FP8 KV without re-coupling block_size to KV dtype.
            cache_config.block_size = cls._preferred_block_size_for_backends(
                backend_classes, 256 if use_packed_hybrid else 128, vllm_config
            )
        if not model_config.is_hybrid:
            return

        pre_block_size = cache_config.block_size
        if use_packed_hybrid:
            from math import lcm

            from vllm.config.vllm import set_current_vllm_config
            from vllm.model_executor.layers.mamba.abstract import (
                get_mamba_prefill_checkpoint_alignment,
            )
            from vllm.utils.math_utils import cdiv
            from vllm.v1.attention.backend import MultipleOf

            with set_current_vllm_config(vllm_config):
                alignment = lcm(
                    *(
                        min(s.base if isinstance(s, MultipleOf) else s for s in sizes)
                        for b in backend_classes
                        if (sizes := b.get_supported_kernel_block_sizes())
                    )
                )
            if cache_config.enable_prefix_caching:
                alignment = lcm(
                    alignment,
                    get_mamba_prefill_checkpoint_alignment(vllm_config) or 1,
                )
            aligned_block_size = alignment * cdiv(cache_config.block_size, alignment)
            if aligned_block_size != cache_config.block_size:
                logger.info(
                    "Rounding attention block size from %d to %d tokens to satisfy "
                    "packed hybrid alignment (%d).",
                    cache_config.block_size,
                    aligned_block_size,
                    alignment,
                )
                cache_config.block_size = aligned_block_size
            if cache_config.enable_prefix_caching:
                cache_config.mamba_block_size = cache_config.block_size
            cache_config.mamba_page_size_padded = None
        else:
            cls._align_hybrid_block_size(vllm_config, backend_classes[0])
        cls._check_aligned_block_size(vllm_config, backend_classes, pre_block_size)

    @classmethod
    def discover_numa_topology(cls) -> list[list[int]]:
        """Discover NUMA topology and keep the last physical core of each numa
        into one core group list for nixl start_kv_load()
        """
        SYS_NODE = "/sys/devices/system/node"
        SYS_CPU = "/sys/devices/system/cpu"

        if not (os.path.exists(SYS_NODE) and os.path.exists(SYS_CPU)):
            return []

        use_highest_sibling = cls.get_cpu_architecture() == CpuArchEnum.X86
        core_rsv_for_kv = []
        for node in os.listdir(SYS_NODE):
            if not node.startswith("node") or not node[4:].isdigit():
                continue
            node_path = f"{SYS_NODE}/{node}"

            seen_phys = set()
            for cpu in os.listdir(node_path):
                if not cpu.startswith("cpu") or not cpu[3:].isdigit():
                    continue

                cpu_id = int(cpu[3:])
                # thread_siblings based on cpu_id
                path = f"{SYS_CPU}/cpu{cpu_id}/topology/thread_siblings_list"

                if os.path.exists(path):
                    try:
                        with open(path) as f:
                            s = f.read()
                        cpus: list[int] = []
                        for part in s.strip().split(","):
                            if "-" in part:
                                a, b = map(int, part.split("-"))
                                cpus.extend(range(a, b + 1))
                            else:
                                cpus.append(int(part))
                        siblings = cpus if cpus else [cpu_id]
                    except (OSError, ValueError):
                        siblings = [cpu_id]
                else:
                    siblings = [cpu_id]

                phys = max(siblings) if use_highest_sibling else min(siblings)

                if phys not in seen_phys:
                    seen_phys.add(phys)

            if len(seen_phys) > 0:
                core_rsv_for_kv.append(list(seen_phys))

        return core_rsv_for_kv

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        return False

    @classmethod
    def is_uva_available(cls) -> bool:
        return True

    @classmethod
    def get_punica_wrapper(cls) -> str:
        return "vllm.lora.punica_wrapper.punica_cpu.PunicaWrapperCPU"

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        """Get device specific communicator class for distributed communication."""
        return "vllm.distributed.device_communicators.cpu_communicator.CpuCommunicator"  # noqa

    @classmethod
    def supports_structured_output(cls) -> bool:
        return True

    @classmethod
    def opaque_attention_op(cls) -> bool:
        return True

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    def uses_standalone_cpu_model_runner(cls) -> bool:
        # Only non-x86 CPUs have a standalone no-Triton MRV2 runner.
        from vllm.triton_utils import HAS_TRITON

        return not HAS_TRITON and cls.get_cpu_architecture() != CpuArchEnum.X86

    @classmethod
    def num_compute_units(cls, device_id: int = 0) -> int:
        return torch.get_num_threads()

    @classmethod
    def import_kernels(cls) -> None:
        # Note: The lib name is _C_AVX2/AVX512/SVE128/SVE256, but the module name is _C.
        # This will cause a exception "dynamic module does define
        # module export function". But the library is imported
        # successfully. So ignore the exception for now, until we find
        # a solution.
        ignored_msg = "dynamic module does not define module export function"
        if Platform.get_cpu_architecture() in (CpuArchEnum.X86,):
            if torch.cpu._is_avx512_supported():
                if torch.cpu._is_avx512_bf16_supported():
                    try:
                        import vllm._C  # noqa: F401
                    except ImportError as e:
                        logger.warning_once(
                            "Failed to import from vllm._C: %s", repr(e)
                        )
                else:
                    try:
                        import vllm._C_AVX512  # noqa: F401
                    except ImportError as e:
                        if ignored_msg not in e.msg:
                            logger.warning_once(
                                "Failed to import from vllm._C_AVX512: %s", repr(e)
                            )
            else:
                try:
                    import vllm._C_AVX2  # noqa: F401
                except ImportError as e:
                    if ignored_msg not in e.msg:
                        logger.warning_once(
                            "Failed to import from vllm._C_AVX2: %s", repr(e)
                        )
        elif (
            Platform.get_cpu_architecture() in (CpuArchEnum.ARM,)
            and torch.cpu.get_capabilities().get("bf16", False)
            and torch.cpu.get_capabilities().get("sve", False)
        ):
            if (
                find_spec("vllm._C_SVE256") is not None
                and torch.cpu.get_capabilities().get("sve_max_length", False) == 256
            ):
                try:
                    import vllm._C_SVE256  # noqa: F401
                except ImportError as e:
                    if ignored_msg not in e.msg:
                        logger.warning_once(
                            "Failed to import from vllm._C_SVE256: %s", repr(e)
                        )
            elif (
                find_spec("vllm._C_SVE128") is not None
                and torch.cpu.get_capabilities().get("sve_max_length", False) == 128
            ):
                try:
                    import vllm._C_SVE128  # noqa: F401
                except ImportError as e:
                    if ignored_msg not in e.msg:
                        logger.warning_once(
                            "Failed to import from vllm._C_SVE128: %s", repr(e)
                        )
            else:
                try:
                    import vllm._C  # noqa: F401
                except ImportError as e:
                    logger.warning_once("Failed to import from vllm._C: %s", repr(e))
        else:
            try:
                import vllm._C  # noqa: F401
            except ImportError as e:
                logger.warning_once("Failed to import from vllm._C: %s", repr(e))

    @classmethod
    def register_triton_kernel_overrides(cls) -> None:
        """Tune core Triton kernels for Triton-CPU."""
        from vllm.triton_utils import HAS_TRITON
        from vllm.triton_utils.dispatcher import override_kernel_heuristics

        if HAS_TRITON:
            override_kernel_heuristics(_TRITON_CPU_KERNEL_HEURISTICS)

    @classmethod
    def pack_kv_cache(
        cls,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
    ) -> None:
        """Rewrite the kv cache shape for the current platform."""
        # Import lazily: cpu_attn pulls in _cpu_ops, which needs a fully
        # initialized vllm.platforms (avoid circular import while CpuPlatform loads).
        from vllm._cpu_ops import cpu_attn_reshape_and_cache
        from vllm.v1.attention.backends.cpu_attn import _get_attn_isa

        # MLA uses a single latent cache of shape [N, block_size, head_size],
        # so the classic key/value split does not apply. The MLA backend
        # writes the cache itself via `concat_and_cache_mla` inside
        # `do_kv_cache_update`, so there is nothing to pack here.
        if kv_cache.dim() == 3:
            return

        num_blocks, num_kv_heads, block_size, fused_head_size = kv_cache.shape
        head_size = fused_head_size // 2

        # Fused path used by heterogeneous NIXL CPU_ATTN post-processing.
        blocks_to_update = kv_cache.index_select(0, indices)
        key = blocks_to_update[..., :head_size]
        value = blocks_to_update[..., head_size:]

        key_cache, value_cache = kv_cache.view(
            num_blocks, num_kv_heads, block_size * 2, head_size
        ).chunk(2, dim=2)

        dtype = key.dtype
        # For CPU_ATTN, the shape is [N, num_kv_heads, block_size, head_size]
        key = key.permute(0, 2, 1, 3).flatten(0, 1)
        value = value.permute(0, 2, 1, 3).flatten(0, 1)

        isa = _get_attn_isa(dtype, block_size, head_size)
        block_offsets = torch.arange(block_size, device="cpu", dtype=torch.long)
        num_blocks = indices.numel()
        slot_mapping = (
            block_offsets.reshape(1, block_size)
            + indices.reshape(num_blocks, 1) * block_size
        ).flatten()
        if key_cache.dtype == torch.uint8:
            raise NotImplementedError(
                "FP8 KV cache is not yet supported with KV transfer on CPU"
            )
        cpu_attn_reshape_and_cache(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            isa,
        )

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
        allowed_mem_node_list = get_visible_memory_node(get_assigned_physical_gpu_ids())
        mem_status_list = [get_memory_node_info(i) for i in allowed_mem_node_list]
        memory_usage = 0
        for s in mem_status_list:
            memory_usage += s.total_memory - s.available_memory

        return memory_usage
