# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import enum
import functools
import itertools
import math
import os
import platform
import sys
from datetime import timedelta
from typing import TYPE_CHECKING, Any, NamedTuple, get_args

import torch

from vllm.logger import init_logger
from vllm.v1.attention.backends.registry import AttentionBackendEnum

if TYPE_CHECKING:
    from torch.distributed import PrefixStore, ProcessGroup

    from vllm.config import ParallelConfig, VllmConfig
    from vllm.config.compilation import CUDAGraphCaptureDefaults
    from vllm.config.kernel import IrOpPriorityConfig
    from vllm.device_allocator import MemAllocator
    from vllm.inputs import EngineInput
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEExperts
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.backends.mla.prefill.base import MLAPrefillBackend
    from vllm.v1.attention.backends.mla.prefill.selector import MLAPrefillSelectorConfig
    from vllm.v1.attention.selector import AttentionSelectorConfig
else:
    FlexibleArgumentParser = object

logger = init_logger(__name__)

_assigned_physical_gpu_ids: list[int] | None = None
_assigned_visible_device_ids: list[int] | None = None
_remapped_visible_to_physical_gpu_ids: dict[int, int] | None = None


def set_assigned_physical_gpu_ids(
    ids: list[int], visible_ids: list[int] | None = None
) -> None:
    """Set the physical GPU IDs assigned to this worker process.
    Called during worker init so that device_id_to_physical_device_id()
    can map local_rank to the correct physical device without relying
    on CUDA_VISIBLE_DEVICES. Physical IDs can be ambiguous for MIG devices,
    so visible_ids gives the visible ordinal of each ID when it is known.

    Idempotent: a second call with the same value is a no-op.
    Raises RuntimeError if called again with a different value.

    This is expected to run during single-threaded worker initialization."""
    global _assigned_physical_gpu_ids, _assigned_visible_device_ids
    global _remapped_visible_to_physical_gpu_ids
    if _assigned_physical_gpu_ids is not None:
        if _assigned_physical_gpu_ids != ids:
            raise RuntimeError(
                f"set_assigned_physical_gpu_ids called with conflicting values: "
                f"existing={_assigned_physical_gpu_ids}, new={ids}"
            )
        return
    _assigned_physical_gpu_ids = ids
    _assigned_visible_device_ids = visible_ids
    _remapped_visible_to_physical_gpu_ids = None


def get_assigned_physical_gpu_ids() -> list[int] | None:
    return _assigned_physical_gpu_ids


def remap_assigned_physical_gpu_ids(ids: list[int], visible_ids: list[int]) -> None:
    """Replace the physical GPU IDs assigned to this process after a
    checkpoint restore onto different GPUs."""
    global _assigned_physical_gpu_ids, _assigned_visible_device_ids
    global _remapped_visible_to_physical_gpu_ids
    _remapped_visible_to_physical_gpu_ids = dict(zip(visible_ids, ids, strict=True))
    _assigned_physical_gpu_ids = list(ids)
    _assigned_visible_device_ids = list(visible_ids)


@functools.cache
def in_wsl() -> bool:
    # Reference: https://github.com/microsoft/WSL/issues/4071
    return "microsoft" in " ".join(platform.uname()).lower()


class PlatformEnum(enum.Enum):
    """Enumeration of supported hardware platforms."""

    CUDA = enum.auto()
    ROCM = enum.auto()
    TPU = enum.auto()
    XPU = enum.auto()
    CPU = enum.auto()
    OOT = enum.auto()
    UNSPECIFIED = enum.auto()


class CpuArchEnum(enum.Enum):
    X86 = enum.auto()
    ARM = enum.auto()
    POWERPC = enum.auto()
    S390X = enum.auto()
    RISCV = enum.auto()
    OTHER = enum.auto()
    UNKNOWN = enum.auto()


class DeviceCapability(NamedTuple):
    major: int
    minor: int

    def __lt__(self, other: Any) -> bool:
        if not isinstance(other, DeviceCapability):
            return NotImplemented
        return (self.major, self.minor) < (other.major, other.minor)

    def __le__(self, other: Any) -> bool:
        if not isinstance(other, DeviceCapability):
            return NotImplemented
        return (self.major, self.minor) <= (other.major, other.minor)

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, DeviceCapability):
            return NotImplemented
        return (self.major, self.minor) == (other.major, other.minor)

    def __ge__(self, other: Any) -> bool:
        if not isinstance(other, DeviceCapability):
            return NotImplemented
        return (self.major, self.minor) >= (other.major, other.minor)

    def __gt__(self, other: Any) -> bool:
        if not isinstance(other, DeviceCapability):
            return NotImplemented
        return (self.major, self.minor) > (other.major, other.minor)

    def __hash__(self) -> int:
        return hash((self.major, self.minor))

    def as_version_str(self) -> str:
        return f"{self.major}.{self.minor}"

    def to_int(self) -> int:
        """Express device capability as an integer `<major><minor>`.

        It is assumed that the minor version is always a single digit.
        """
        assert 0 <= self.minor < 10
        return self.major * 10 + self.minor


def _largest_common_kernel_block_size(backends, desired: int) -> int:
    """Largest block size <= `desired` that every backend can execute.

    A backend reports its supported kernel block sizes as a mix of `MultipleOf`
    (any multiple of that value, so unbounded) and plain ints (exactly that
    size). The usable sizes are therefore the intersection of the concrete
    values of every backend that reports any, keeping only values that are also
    a multiple of every `MultipleOf` entry. Returns `desired` unchanged when no
    backend constrains it.
    """
    concrete_sets: list[set[int]] = []
    multiples: list[int] = []
    # Imported here like the other users of MultipleOf in this module, to keep
    # the attention backends out of the platform import cycle.
    from vllm.v1.attention.backend import MultipleOf

    for backend in backends:
        sizes = backend.get_supported_kernel_block_sizes()
        if not sizes:
            continue
        concrete = {s for s in sizes if isinstance(s, int) and s > 0}
        if concrete:
            concrete_sets.append(concrete)
        multiples.extend(s.base for s in sizes if isinstance(s, MultipleOf))

    candidates: set[int] | None = None
    for concrete in concrete_sets:
        candidates = concrete if candidates is None else candidates & concrete
    if candidates is None:
        candidates = {desired}

    usable = [
        c for c in candidates if c <= desired and all(c % m == 0 for m in multiples)
    ]
    if not usable:
        return desired
    return max(usable)


class Platform:
    _enum: PlatformEnum
    device_name: str
    device_type: str

    # available dispatch keys:
    # check https://github.com/pytorch/pytorch/blob/313dac6c1ca0fa0cde32477509cce32089f8532a/torchgen/model.py#L134
    # use "CPU" as a fallback for platforms not registered in PyTorch
    dispatch_key: str = "CPU"

    # available ray device keys:
    # https://github.com/ray-project/ray/blob/10ba5adadcc49c60af2c358a33bb943fb491a171/python/ray/_private/ray_constants.py#L438
    # empty string means the device does not support ray
    ray_device_key: str = ""

    @classmethod
    def log_warnings(cls) -> None:
        """Log platform-specific diagnostics after logging is configured."""

    # platform-agnostic way to specify the device control environment variable,
    # .e.g. CUDA_VISIBLE_DEVICES for CUDA.
    # hint: search for "get_visible_accelerator_ids_env_var" in
    # https://github.com/ray-project/ray/tree/master/python/ray/_private/accelerators
    device_control_env_var: str = "VLLM_DEVICE_CONTROL_ENV_VAR_PLACEHOLDER"

    # environment variables that need to be set to 1 to prevent ray from
    # setting the visible devices e.g.
    # RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES
    ray_noset_device_env_vars: list[str] = []

    # The torch.compile backend for compiling simple and
    # standalone functions. The default value is "inductor" to keep
    # the same behavior as PyTorch.
    # NOTE: for the forward part of the model, vLLM has another separate
    # compilation strategy.
    simple_compile_backend: str = "inductor"

    # The backend used for distributed communication.
    dist_backend: str = ""

    supported_quantization: list[str] = []

    additional_env_vars: list[str] = []

    _global_graph_pool: Any | None = None

    @property
    def pass_key(self) -> str:
        """Inductor config key for the PassManager custom pass."""
        return "post_grad_custom_post_pass"

    @property
    def supported_dtypes(self) -> list[torch.dtype]:
        """Returns the supported dtypes for the current platform."""
        # Be careful with the order of the dtypes. The first dtype will
        # be used as the default dtype fallback for the current platform,
        # when encountering unsupported dtypes in "auto" dtype.
        return [torch.bfloat16, torch.float16, torch.float32]

    def is_cuda(self) -> bool:
        return self._enum == PlatformEnum.CUDA

    @classmethod
    def get_hisparse_backend_cls(cls) -> str | None:
        """Return the device implementation for the common HiSparse runtime."""
        return None

    @classmethod
    def get_vmm_driver_cls(cls) -> str | None:
        """Return the fully qualified `VmmDriver` class name for this platform,
        or None if VMM is not supported. Platforms returning a driver class must
        expose `set_per_process_memory_fraction` on their torch device module."""
        return None

    def is_rocm(self) -> bool:
        return self._enum == PlatformEnum.ROCM

    def is_tpu(self) -> bool:
        return self._enum == PlatformEnum.TPU

    def is_xpu(self) -> bool:
        return self._enum == PlatformEnum.XPU

    def is_cpu(self) -> bool:
        return self._enum == PlatformEnum.CPU

    def uses_host_device_handling(self) -> bool:
        """Whether vLLM should leave DeviceConfig.device unset."""
        return self.is_tpu()

    def is_zen_cpu(self) -> bool:
        return False

    def is_out_of_tree(self) -> bool:
        return self._enum == PlatformEnum.OOT

    def is_unspecified(self) -> bool:
        return self._enum == PlatformEnum.UNSPECIFIED

    def get_max_output_tokens(self, prompt_len: int) -> int:
        return sys.maxsize

    def is_cuda_alike(self) -> bool:
        """Stateless version of [torch.cuda.is_available][]."""
        return self._enum in (PlatformEnum.CUDA, PlatformEnum.ROCM)

    def is_sleep_mode_available(self) -> bool:
        # TODO: Actually only mi3xx has the sleep mode support now
        # for ROCm, but currently we don't have a way to detect the
        # exact GPU model statelessly here. So we return True for
        # all ROCm platforms for now.
        return self._enum in (PlatformEnum.CUDA, PlatformEnum.ROCM, PlatformEnum.XPU)

    def is_cumem_allocator_available(self) -> bool:
        try:
            from vllm.device_allocator.cumem import cumem_available
        except ImportError:
            return False

        return cumem_available

    @classmethod
    def get_mem_allocator_instance(cls) -> "MemAllocator":
        """Return the platform's sleep-mode memory allocator instance."""
        raise RuntimeError(
            "Sleep mode allocator is not available on platform "
            f"{cls.__name__} (device_type={getattr(cls, 'device_type', '')})."
        )

    def defer_lora_linear_bias(self) -> bool:
        """Whether row-parallel LoRA adds bias after the TP all-reduce.

        Platforms that require matching GEMM graphs across TP ranks can opt in.
        """
        return False

    @classmethod
    def is_confidential_compute(cls) -> bool:
        """Whether the device runs in a confidential-computing mode that makes
        host<->device copies host-synchronous and host mappings incoherent."""
        return False

    @classmethod
    def get_pass_manager_cls(cls) -> str:
        """Get the pass manager class for this platform.
        It will be registered as a custom pass under the current_platform.pass_key.
        """
        return "vllm.compilation.passes.pass_manager.PostGradPassManager"

    @classmethod
    def get_compile_backend(cls) -> str:
        """Get the custom compile backend for current platform."""
        return cls.simple_compile_backend

    @classmethod
    def import_ir_kernels(cls) -> None:
        """The default implementation imports `vllm.kernels`, which registers
        the built-in IR op implementations. Out-of-tree (OOT) platforms should
        override this method to import their own kernel modules.
        """
        import vllm.kernels  # noqa: F401

    @classmethod
    def device_control_id_to_physical_device_id(cls, device_id: str) -> int:
        """Map one device-control env entry to an integer physical device ID."""
        try:
            return int(device_id)
        except ValueError as e:
            raise ValueError(
                f"Non-integer device ID {device_id!r} is not supported by "
                f"{cls.device_name}."
            ) from e

    # GPU device IDs can refer to three distinct namespaces:
    # - logical: vLLM-local IDs such as local ranks. These index
    #   assigned_physical_gpu_ids when it is set.
    # - visible: torch/CUDA ordinals in the current process after applying
    #   the device-control env var, e.g. CUDA_VISIBLE_DEVICES.
    # - physical: global GPU IDs used by topology and management APIs such as
    #   NVML, which are not remapped by CUDA_VISIBLE_DEVICES.
    # Keep conversions explicit. In particular, torch device indices are
    # visible IDs, not vLLM logical IDs.

    @classmethod
    def device_id_to_physical_device_id(cls, device_id: int):
        """Map a vLLM-local logical device ID to a physical device ID.

        The input is a logical local ID (e.g. a local rank), NOT a visible
        device ordinal; for the latter use
        visible_device_id_to_physical_device_id(). The two coincide only
        when no logical-to-physical mapping is in effect.
        """
        if _assigned_physical_gpu_ids is not None:
            if device_id >= len(_assigned_physical_gpu_ids):
                raise IndexError(
                    f"device_id {device_id} is out of range for "
                    f"assigned_physical_gpu_ids {_assigned_physical_gpu_ids} "
                    f"({len(_assigned_physical_gpu_ids)} devices assigned)"
                )
            return _assigned_physical_gpu_ids[device_id]
        # Treat empty device control env var as unset. This is a valid
        # configuration in Ray setups where the engine is launched in
        # a CPU-only placement group located on a GPU node.
        if (
            cls.device_control_env_var in os.environ
            and os.environ[cls.device_control_env_var] != ""
        ):
            device_ids = os.environ[cls.device_control_env_var].split(",")
            physical_device_id = device_ids[device_id]
            return cls.device_control_id_to_physical_device_id(physical_device_id)
        else:
            return device_id

    @classmethod
    def logical_device_id_to_visible_device_id(cls, device_id: int) -> int:
        """Map a vLLM-local logical device ID to the current process's
        visible accelerator ordinal.

        vLLM internals use logical local IDs. Physical IDs are used only
        at platform/topology boundaries. This helper performs the final
        translation needed by APIs such as `torch.device("cuda:N")`.
        """
        if _assigned_physical_gpu_ids is None:
            # Do not go through physical IDs: MIG devices can share one.
            return device_id
        if _assigned_visible_device_ids is not None:
            return _assigned_visible_device_ids[device_id]
        physical_device_id = cls.device_id_to_physical_device_id(device_id)
        device_control_env = os.environ.get(cls.device_control_env_var, "")
        if not device_control_env:
            return physical_device_id

        visible_physical_device_ids = [
            cls.device_control_id_to_physical_device_id(physical_id)
            for physical_id in device_control_env.split(",")
        ]
        if physical_device_id not in visible_physical_device_ids:
            raise RuntimeError(
                f"Physical device {physical_device_id} for logical device "
                f"{device_id} is not visible in {cls.device_control_env_var}="
                f"{device_control_env}"
            )
        return visible_physical_device_ids.index(physical_device_id)

    @classmethod
    def visible_device_id_to_physical_device_id(cls, device_id: int) -> int:
        """Map a visible accelerator ordinal (e.g. `torch.device.index`)
        to a physical device ID.

        This is the inverse of the env-var translation performed by
        logical_device_id_to_visible_device_id() and is independent of any
        logical-to-physical mapping set via set_assigned_physical_gpu_ids().
        When `remap_assigned_physical_gpu_ids` has remapped a visible ordinal
        at runtime, the remapped physical ID takes precedence over the env var.
        """
        if (
            _assigned_physical_gpu_ids is not None
            and _remapped_visible_to_physical_gpu_ids is not None
            and device_id in _remapped_visible_to_physical_gpu_ids
        ):
            return _remapped_visible_to_physical_gpu_ids[device_id]
        device_control_env = os.environ.get(cls.device_control_env_var, "")
        if not device_control_env:
            return device_id
        visible_device_ids = device_control_env.split(",")
        if device_id >= len(visible_device_ids):
            raise IndexError(
                f"visible device ordinal {device_id} is out of range for "
                f"{cls.device_control_env_var}={device_control_env}"
            )
        return cls.device_control_id_to_physical_device_id(
            visible_device_ids[device_id]
        )

    @classmethod
    def remap_device(cls, device_control_id: int | str, visible_id: int = 0) -> None:
        """Remap this process's assigned GPU after checkpoint restore."""
        physical_id = (
            device_control_id
            if isinstance(device_control_id, int)
            else cls.device_control_id_to_physical_device_id(device_control_id)
        )
        remap_assigned_physical_gpu_ids([physical_id], [visible_id])

    @classmethod
    def import_kernels(cls) -> None:
        """Import any platform-specific C kernels."""
        try:
            import vllm._C  # noqa: F401
        except ImportError as e:
            logger.warning_once("Failed to import from vllm._C: %s", repr(e))

    @classmethod
    def register_triton_kernel_overrides(cls) -> None:
        """Override core Triton kernels with platform implementations.

        Platforms whose Triton kernels need replacement implementations
        override this method and call
        `vllm.triton_utils.dispatcher.register_kernels`
        with their overrides. Platforms that only need other launch values
        (e.g. block sizes) call
        `vllm.triton_utils.dispatcher.override_kernel_heuristics`.
        It runs during model runner init, before any kernel launch. The
        default implementation does nothing.
        """
        return

    @classmethod
    def get_moe_backends(cls) -> dict[str, type["FusedMoEExperts"]]:
        """Out-of-tree MoE backends by `--moe-backend` name, in the priority
        order used by `auto`. Names are lowercase with underscores and must not
        reuse an in-tree backend's."""
        return {}

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        """Get the attention backend class of a device."""
        return ""

    @classmethod
    def get_supported_vit_attn_backends(cls) -> list["AttentionBackendEnum"]:
        return [
            AttentionBackendEnum.TORCH_SDPA,
        ]

    @classmethod
    def get_vit_attn_backend(
        cls,
        head_size: int,
        dtype: torch.dtype,
        backend: "AttentionBackendEnum | None" = None,
    ) -> "AttentionBackendEnum":
        """Get the vision attention backend class of a device.

        NOTE: ViT Attention should be checked and override in the platform-specific
        implementation. we should not override this in any other places, like
        the model_executor/models/<model_name>.py.

        We check if the backend is None or not:
            1. If not, check if the backend is supported by the platform.
            2. If None, continue to the default selection logic.
        """
        if backend is not None:
            assert backend in cls.get_supported_vit_attn_backends(), (
                f"Backend {backend} is not supported for vit attention"
                f"Supported backends are: {cls.get_supported_vit_attn_backends()}"
            )
            logger.debug_once(f"Using backend {backend} for vit attention")
            return backend

        logger.debug_once(
            f"Using default backend {AttentionBackendEnum.TORCH_SDPA} for vit attention"
        )
        return AttentionBackendEnum.TORCH_SDPA

    @classmethod
    def get_mla_prefill_backend_cls(
        cls,
        mla_selector_config: "MLAPrefillSelectorConfig",
    ) -> "type[MLAPrefillBackend]":
        """Get the MLA prefill backend class of a device.

        Platforms that have a single, fixed MLA prefill backend can override
        this to return it directly. The default implementation selects the
        best backend from a device-capability-based priority list.

        Returns:
            The selected backend class.

        Raises:
            ValueError: If no MLA prefill backend is valid for the
                configuration.

        """
        from vllm.v1.attention.backends.mla.prefill.base import MLADimensions
        from vllm.v1.attention.backends.mla.prefill.registry import (
            MLAPrefillBackendEnum,
        )

        device_capability = cls.get_device_capability()
        if device_capability is None:
            return MLAPrefillBackendEnum.FLASH_ATTN.get_class()

        if device_capability.major == 10:  # Blackwell
            if mla_selector_config.mla_dimensions == MLADimensions(
                qk_nope_head_dim=192,
                qk_rope_head_dim=64,
                v_head_dim=256,
            ):
                priorities = [
                    MLAPrefillBackendEnum.TRTLLM_RAGGED,
                    MLAPrefillBackendEnum.FLASH_ATTN,
                    MLAPrefillBackendEnum.FLASHINFER,
                    MLAPrefillBackendEnum.TOKENSPEED_MLA,
                ]
            else:
                priorities = [
                    MLAPrefillBackendEnum.FLASH_ATTN,
                    MLAPrefillBackendEnum.TRTLLM_RAGGED,
                    MLAPrefillBackendEnum.FLASHINFER,
                    MLAPrefillBackendEnum.TOKENSPEED_MLA,
                ]
        else:  # Hopper (SM90) and older
            priorities = [MLAPrefillBackendEnum.FLASH_ATTN]

        all_invalid_reasons: dict[str, list[str]] = {}

        for backend_enum in priorities:
            try:
                backend_cls = backend_enum.get_class()
                invalid_reasons = backend_cls.validate_configuration(
                    device_capability, mla_selector_config
                )
            except ImportError:
                invalid_reasons = ["ImportError"]
            if not invalid_reasons:
                return backend_cls
            all_invalid_reasons[backend_enum.name] = invalid_reasons

        reasons_str = (
            "{"
            + ", ".join(
                f"{name}: [{', '.join(reasons)}]"
                for name, reasons in all_invalid_reasons.items()
            )
            + "}"
        )
        logger.debug_once(
            "Some MLA prefill backends are not valid with %s. Reasons: %s.",
            repr(mla_selector_config),
            reasons_str,
        )
        raise ValueError(
            f"No valid MLA prefill backend found with {mla_selector_config!r}. "
            f"Reasons: {reasons_str}."
        )

    @classmethod
    def get_device_capability(
        cls,
        device_id: int = 0,
    ) -> DeviceCapability | None:
        """Stateless version of [torch.cuda.get_device_capability][].

        Args:
            device_id: Device index in the visible device namespace, matching
                the argument accepted by torch.cuda.

        """
        return None

    @classmethod
    def has_device_capability(
        cls,
        capability: tuple[int, int] | int,
        device_id: int = 0,
    ) -> bool:
        """Test whether this platform is compatible with a device capability.

        The `capability` argument can either be:

        - A tuple `(major, minor)`.
        - An integer `<major><minor>`. (See
        [`DeviceCapability.to_int`][vllm.platforms.interface.DeviceCapability.to_int])
        """
        current_capability = cls.get_device_capability(device_id=device_id)
        if current_capability is None:
            return False

        if isinstance(capability, tuple):
            return current_capability >= capability

        return current_capability.to_int() >= capability

    @classmethod
    def is_device_capability(
        cls,
        capability: tuple[int, int] | int,
        device_id: int = 0,
    ) -> bool:
        """Test whether this platform has exactly the specified device capability.

        The `capability` argument can either be:

        - A tuple `(major, minor)`.
        - An integer `<major><minor>`. (See
        [`DeviceCapability.to_int`][vllm.platforms.interface.DeviceCapability.to_int])
        """
        current_capability = cls.get_device_capability(device_id=device_id)
        if current_capability is None:
            return False

        if isinstance(capability, tuple):
            return current_capability == capability

        return current_capability.to_int() == capability

    @classmethod
    def is_device_capability_family(
        cls,
        capability: int,
        device_id: int = 0,
    ) -> bool:
        """Returns True if the device capability is any <major>.x.
        Mirrors CUDA 13 'family' architecture semantics (e.g. 10.x, 11.x, 12.x).
        """
        current_capability = cls.get_device_capability(device_id=device_id)
        if current_capability is None:
            return False
        return (current_capability.to_int() // 10) == (capability // 10)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        """Get the name of a device."""
        raise NotImplementedError

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        """Get the uuid of a device, e.g. the PCI bus ID."""
        raise NotImplementedError

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        """Get the total memory of a device in bytes."""
        raise NotImplementedError

    @classmethod
    def get_all_gpu_pci_bus_ids(cls) -> dict[int, str]:
        """Return a mapping of device index to PCI bus ID string.

        Used by `VLLM_GPU_NIC_PCIE_MAPPING` for RDMA NIC selection.
        Subclasses should override with platform-specific discovery
        (e.g. pynvml for CUDA).
        """
        raise NotImplementedError(
            "VLLM_GPU_NIC_PCIE_MAPPING is not supported on the "
            f"current platform ({cls.device_name})"
        )

    @classmethod
    def inference_mode(cls):
        """A device-specific wrapper of `torch.inference_mode`.

        This wrapper is recommended because some hardware backends such as TPU
        do not support `torch.inference_mode`. In such a case, they will fall
        back to `torch.no_grad` by overriding this method.
        """
        return torch.inference_mode(mode=True)

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        """Set the device for the current platform."""
        raise NotImplementedError

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        """Set RNG seed across all devices for the current platform."""
        raise NotImplementedError

    @classmethod
    def pre_register_and_update(
        cls, parser: FlexibleArgumentParser | None = None
    ) -> None:
        """Do some pre-registration or update action for the current platform.

        This function is called before global VllmConfig is initialized or cli
        arguments are parsed. It's used for out-of-tree platforms to register or
        update the configuration.

        For example, the out-of-tree quantization config can be imported and
        registered here dynamically.
        """
        pass

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config: "VllmConfig") -> None:
        """Apply the platform-specific default values to the config.

        This function is called during the initialization of global VllmConfig, after
        parsing cli arguments.
        It can modify the defaults of the config according to the platform. For example,
        it can enable custom_ops based on the enabled features.

        The config is passed by reference, so it can be modified in place.
        """
        pass

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Check and update the configuration for the current platform.

        It can raise an exception if the configuration is not compatible with
        the current platform, or it can update the configuration to make it
        compatible with the current platform.

        The config is passed by reference, so it can be modified in place.
        """
        pass

    @classmethod
    def _find_non_ssm_backends(
        cls, vllm_config: "VllmConfig"
    ) -> "list[type[AttentionBackend]]":
        """Distinct non-SSM attention backends, in layer order."""
        from vllm.config.vllm import get_layers_from_vllm_config
        from vllm.model_executor.layers.attention_layer_base import (
            AttentionLayerBase,
        )

        attn_layers = get_layers_from_vllm_config(
            vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )
        backends: list[type[AttentionBackend]] = []
        for layer in attn_layers.values():
            b = layer.get_attn_backend()
            if not b.is_ssm() and b not in backends:
                backends.append(b)
        return backends

    @classmethod
    def _preferred_block_size_for_backends(
        cls,
        backend_classes: "list[type[AttentionBackend]]",
        default_block_size: int,
        vllm_config: "VllmConfig",
    ) -> int:
        """Block size every backend accepts.

        One backend keeps its preferred size. When every backend accepts the
        default, several backends keep that preference only when they all ask
        for the same size and all accept it. Differing preferences keep the
        default. If any backend rejects the default, the LCM search is
        unchanged.

        `supports_block_size` may be overridden to accept exact sizes only
        (CPU_MLA takes 16 and no multiple of it), so candidates are the LCMs of
        one supported size per backend, each checked against every backend.

        Raises:
            ValueError: If the backends share no supported block size.

        """
        from vllm.config.vllm import set_current_vllm_config
        from vllm.v1.attention.backend import MultipleOf

        # Backends may read the current config to decide a preference.
        with set_current_vllm_config(vllm_config):
            if len(backend_classes) == 1:
                return backend_classes[0].get_preferred_block_size(default_block_size)
            if all(b.supports_block_size(default_block_size) for b in backend_classes):
                # Take a preference only when every backend asks for that same
                # size. The max of disagreeing preferences would move
                # DeepSeek-V4.1 from 64 to the SWA preference of 256.
                preferences = [
                    b.get_preferred_block_size(default_block_size)
                    for b in backend_classes
                ]
                chosen = preferences[0]
                if all(p == chosen for p in preferences) and all(
                    b.supports_block_size(chosen) for b in backend_classes
                ):
                    return chosen
                return default_block_size
            # A backend declaring no sizes accepts any, so it contributes 1.
            per_backend_sizes = [
                [
                    s.base if isinstance(s, MultipleOf) else s
                    for s in b.get_supported_kernel_block_sizes()
                ]
                or [1]
                for b in backend_classes
            ]
            candidates = sorted(
                {math.lcm(*sizes) for sizes in itertools.product(*per_backend_sizes)}
            )
            for candidate in candidates:
                if all(b.supports_block_size(candidate) for b in backend_classes):
                    return candidate
            raise ValueError(
                "The attention backends share no supported KV cache block size ("
                + "; ".join(
                    f"{b.get_name()}: {b.get_supported_kernel_block_sizes()}"
                    for b in backend_classes
                )
                + ")."
            )

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: "VllmConfig") -> None:
        """Ensure block_size is compatible with the attention backend.
        For hybrid models, also aligns block_size with mamba page sizes.
        """
        from vllm.config.cache import CacheConfig

        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config

        # model_config may be None during testing.
        if not model_config:
            return

        backend_classes = cls._find_non_ssm_backends(vllm_config)
        if not backend_classes:
            return

        # Phase 1: Pick a block size every attention backend supports (skip if
        # user set --block-size). Models can mix backends with disjoint
        # preferences, and a size from the first alone later fails
        # select_common_block_size().
        if not cache_config.user_specified_block_size:
            preferred = cls._preferred_block_size_for_backends(
                backend_classes, CacheConfig.DEFAULT_BLOCK_SIZE, vllm_config
            )
            if preferred != CacheConfig.DEFAULT_BLOCK_SIZE:
                logger.info(
                    "Setting kv cache block size to %d for %s backend(s).",
                    preferred,
                    "/".join(b.get_name() for b in backend_classes),
                )
            cache_config.block_size = preferred

        # Phase 2: Align block/mamba sizes for hybrid models
        # (may override user settings).
        pre_block_size = cache_config.block_size
        if model_config.is_hybrid:
            cls._align_hybrid_block_size(vllm_config, backend_classes[0])

        # Phase 3: Align block/page sizes when multiple KV dtypes share the
        # block pool (e.g. nvfp4 primary + unquantized skip layers).
        # May override the user's --block-size.
        if (
            cache_config.kv_cache_dtype_skip_layers
            or cache_config.sliding_window_cache_dtype is not None
        ):
            cls._align_heterogeneous_kv_block_size(vllm_config, backend_classes[0])
        cls._check_aligned_block_size(vllm_config, backend_classes, pre_block_size)

    @classmethod
    def _check_aligned_block_size(
        cls,
        vllm_config: "VllmConfig",
        backend_classes: "list[type[AttentionBackend]]",
        pre_block_size: int,
    ) -> None:
        """Fail now, not at worker setup, if alignment left a rejected size.

        Alignment rounds by the first backend's kernel block only, so it can
        land on a size a sibling backend rejects.
        """
        from vllm.config.vllm import set_current_vllm_config

        block_size = vllm_config.cache_config.block_size
        if block_size == pre_block_size:
            return
        with set_current_vllm_config(vllm_config):
            rejecting = [
                b.get_name()
                for b in backend_classes
                if not b.supports_block_size(block_size)
            ]
        if rejecting:
            raise ValueError(
                f"Aligned KV cache block size {block_size} is not supported by "
                f"attention backend(s): {', '.join(rejecting)}."
            )

    @classmethod
    def _align_heterogeneous_kv_block_size(
        cls,
        vllm_config: "VllmConfig",
        backend_cls: "type[AttentionBackend]",
    ) -> None:
        """Align block size when several KV dtypes share one block pool.

        A quantized primary (e.g. nvfp4) shares the block pool with one or more
        higher-precision "padded specs" (skip layers today; the first/last-N
        sibling in the future). A padded spec's per-token page is larger than
        the primary's *and not an integer multiple of it*, so the trivial
        `unify_kv_cache_spec_page_size` cannot reconcile them. We do it here
        instead, before the specs are built:

        1. Bump the primary `block_size` (kernel-aligned) until the primary
           page is large enough to cover the largest padded-spec page.
        2. Record that shared page in each padded spec's `*_page_size_padded`
           hint, so it pads up to the shared page.

        `unify` then sees equal pages and stays trivial.

        To add a padded-spec type: append its per-token page to `padded_pages`
        and set its `*_page_size_padded` hint below.
        """
        from vllm.config.vllm import set_current_vllm_config
        from vllm.utils.math_utils import cdiv
        from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
        from vllm.v1.attention.backend import MultipleOf
        from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        if not model_config:
            return

        def per_token_page_bytes(dtype: "torch.dtype", cache_dtype: str) -> int:
            """Bytes one token occupies in one layer, for the given dtype."""
            spec = AttentionSpec(
                block_size=1,
                num_kv_heads=model_config.get_num_kv_heads(parallel_config),
                head_size=model_config.get_head_size(),
                dtype=dtype,
                kv_quant_mode=get_kv_quant_mode(cache_dtype),
            )
            # The backend owns its packing
            with set_current_vllm_config(vllm_config):
                return backend_cls.customize_spec(spec).page_size_bytes

        primary_dtype = (
            STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
            if cache_config.cache_dtype != "auto"
            else model_config.dtype
        )
        primary_page = per_token_page_bytes(primary_dtype, cache_config.cache_dtype)

        # Per-token page of every higher-precision padded spec sharing the pool.
        padded_pages: list[int] = []
        if cache_config.kv_cache_dtype_skip_layers:
            padded_pages.append(per_token_page_bytes(model_config.dtype, "auto"))
        sliding_window_dtype = cache_config.sliding_window_cache_dtype
        if sliding_window_dtype is not None:
            padded_pages.append(
                per_token_page_bytes(
                    STR_DTYPE_TO_TORCH_DTYPE[sliding_window_dtype],
                    sliding_window_dtype,
                )
            )
        # To add the first/last-N sibling:
        #   padded_pages.append(per_token_page_bytes(<sibling_dtype>, "auto"))
        if not padded_pages:
            return

        largest_padded_page = max(padded_pages)
        assert largest_padded_page >= primary_page, (
            f"padded-spec per-token page ({largest_padded_page}B) < primary "
            f"({primary_page}B); a higher-precision padded spec must not be "
            "smaller than the quantized primary."
        )
        if largest_padded_page == primary_page:
            # Pages already match per token; ``unify`` reconciles the differing
            # block sizes by integer scaling, so no bump or padding is needed.
            return

        # Smallest block the kernel supports, and the granularity the primary
        # block is rounded up to (never below the already-chosen block_size).
        with set_current_vllm_config(vllm_config):
            supported = backend_cls.get_supported_kernel_block_sizes()
        smallest_kernel_block = min(
            s.base if isinstance(s, MultipleOf) else s for s in supported
        )
        block_alignment = max(smallest_kernel_block, cache_config.block_size)

        # Bytes one padded-spec page spans at its own smallest kernel block;
        # also cover any mamba page a hybrid model already padded.
        required_page = max(
            largest_padded_page * smallest_kernel_block,
            cache_config.mamba_page_size_padded or 0,
        )

        # Smallest kernel-aligned primary block whose page covers required_page.
        primary_block_size = block_alignment * cdiv(
            required_page, block_alignment * primary_page
        )
        if cache_config.block_size < primary_block_size:
            cache_config.block_size = primary_block_size
            logger.info(
                "Setting attention block size to %d tokens so the quantized "
                "primary KV page covers the higher-precision padded-spec page.",
                primary_block_size,
            )

        # The shared page that every padded spec (and mamba) pads up to.
        shared_page = cache_config.block_size * primary_page
        # Sliding-window specs pad to `skip_page_size_padded` (see
        # `Attention.get_kv_cache_config`), so it also covers their own dtype.
        if (
            cache_config.kv_cache_dtype_skip_layers
            or cache_config.sliding_window_cache_dtype is not None
        ):
            cache_config.skip_page_size_padded = shared_page
        # To add the first/last-N sibling:
        #   cache_config.sibling_page_size_padded = shared_page
        if cache_config.mamba_page_size_padded is not None:
            cache_config.mamba_page_size_padded = shared_page

    @classmethod
    def _align_hybrid_block_size(
        cls,
        vllm_config: "VllmConfig",
        backend_cls: "type[AttentionBackend]",
    ) -> None:
        """For hybrid attention/mamba models, ensure that the attention page
        size is >= the mamba page size, and pad the mamba page size to match.
        """
        from math import lcm

        from vllm.config.vllm import set_current_vllm_config
        from vllm.model_executor.layers.mamba.abstract import (
            get_mamba_prefill_checkpoint_alignment,
        )
        from vllm.model_executor.models import ModelRegistry
        from vllm.utils.math_utils import cdiv
        from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
        from vllm.v1.attention.backend import MultipleOf
        from vllm.v1.kv_cache_interface import (
            AttentionSpec,
            MambaSpec,
            MLAAttentionSpec,
            get_kv_quant_mode,
        )

        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config

        if cache_config.cache_dtype == "auto":
            kv_cache_dtype = model_config.dtype
        else:
            kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]

        kv_quant_mode = get_kv_quant_mode(cache_config.cache_dtype)

        # Compute attention page size for 1 token
        if model_config.use_mla:
            from vllm.v1.attention.ops.mxfp4_mla import row_bytes as mxfp4_row_bytes
            from vllm.v1.kv_cache_interface import DS_MLA_STATE_CONTENT_BYTES

            mla_spec = MLAAttentionSpec(
                block_size=1,
                num_kv_heads=model_config.get_num_kv_heads(parallel_config),
                head_size=model_config.get_head_size(),
                dtype=kv_cache_dtype,
                cache_dtype_str=cache_config.cache_dtype,
                kv_quant_mode=kv_quant_mode,
                # Must match MLAAttention.get_kv_cache_config, else the mamba
                # state no longer fits the real (smaller) MLA page.
                # test_hybrid_block_size_matches_the_layer_page checks both.
                state_content_bytes=(
                    mxfp4_row_bytes(model_config.get_head_size())
                    if cache_config.cache_dtype == "mxfp4_mla"
                    else DS_MLA_STATE_CONTENT_BYTES.get(cache_config.cache_dtype)
                ),
            )
            with set_current_vllm_config(vllm_config):
                attn_page_size_1_token = backend_cls.customize_spec(
                    mla_spec
                ).page_size_bytes
        elif (
            cache_config.cache_dtype.startswith("turboquant_")
            or cache_config.cache_dtype == "ultraquant_4bit"
        ):
            # TurboQuant and UltraQuant have packed K|V layouts; the standard
            # AttentionSpec formula over-sizes them and trips
            # unify_kv_cache_spec_page_size when all attention layers are
            # packed. With mixed skip+packed the skip layers still use the
            # standard layout — take max so mamba padding covers the largest
            # actual page. Each dtype packs via its own backend.
            _pack_backend: type[AttentionBackend]
            if cache_config.cache_dtype == "ultraquant_4bit":
                from vllm.v1.attention.backends.ultraquant_attn import (
                    UltraQuantAttentionBackend,
                )

                _pack_backend = UltraQuantAttentionBackend
            else:
                from vllm.v1.attention.backends.turboquant_attn import (
                    TurboQuantAttentionBackend,
                )

                _pack_backend = TurboQuantAttentionBackend

            tq_spec = AttentionSpec(
                block_size=1,
                num_kv_heads=model_config.get_num_kv_heads(parallel_config),
                head_size=model_config.get_head_size(),
                dtype=kv_cache_dtype,
                kv_quant_mode=kv_quant_mode,
            )
            tq_page = _pack_backend.customize_spec(tq_spec).page_size_bytes
            if cache_config.kv_cache_dtype_skip_layers:
                skip_page = AttentionSpec(
                    block_size=1,
                    num_kv_heads=model_config.get_num_kv_heads(parallel_config),
                    head_size=model_config.get_head_size(),
                    dtype=model_config.dtype,
                ).page_size_bytes
                # lcm, not max: skip_page is often not a multiple of
                # tq_page, so max would leave per-layer page sizes
                # un-unifiable downstream.
                attn_page_size_1_token = lcm(tq_page, skip_page)
            else:
                attn_page_size_1_token = tq_page
        else:
            attn_spec = AttentionSpec(
                block_size=1,
                num_kv_heads=model_config.get_num_kv_heads(parallel_config),
                head_size=model_config.get_head_size(),
                dtype=kv_cache_dtype,
                kv_quant_mode=kv_quant_mode,
            )
            # customize_spec may read the model config (e.g. Octave's rotary dim).
            with set_current_vllm_config(vllm_config):
                attn_page_size_1_token = backend_cls.customize_spec(
                    attn_spec
                ).page_size_bytes
                # A drafter whose attention layers hold more KV per token than the
                # target's (e.g. an EAGLE head with more KV heads) sets the common
                # page; size the block for it too (lcm, as for the skip layers
                # above), or every Mamba page is later padded up to the drafter's.
                spec_config = vllm_config.speculative_config
                if (
                    spec_config is not None
                    and (draft_config := spec_config.draft_model_config) is not None
                    and not draft_config.use_mla
                ):
                    draft_parallel_config = (
                        spec_config.draft_parallel_config or parallel_config
                    )
                    draft_spec = AttentionSpec(
                        block_size=1,
                        num_kv_heads=draft_config.get_num_kv_heads(
                            draft_parallel_config
                        ),
                        head_size=draft_config.get_head_size(),
                        dtype=kv_cache_dtype,
                        kv_quant_mode=kv_quant_mode,
                    )
                    draft_page_size_1_token = backend_cls.customize_spec(
                        draft_spec
                    ).page_size_bytes
                    if draft_page_size_1_token > attn_page_size_1_token:
                        attn_page_size_1_token = lcm(
                            attn_page_size_1_token, draft_page_size_1_token
                        )

        # Compute mamba page size
        model_cls, _ = ModelRegistry.resolve_model_cls(
            model_config.architecture,
            model_config=model_config,
        )
        # Qwen4Exp has multiple Mamba state layouts with different sizes.
        if hasattr(model_cls, "get_mamba_specs_from_config"):
            mamba_page_size = max(
                spec.page_size_bytes
                for spec in model_cls.get_mamba_specs_from_config(vllm_config)
            )
        else:
            mamba_page_size = MambaSpec(
                shapes=model_cls.get_mamba_state_shape_from_config(vllm_config),
                dtypes=model_cls.get_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ).page_size_bytes

        if mamba_page_size == 0:
            return

        # Get kernel block alignment from the backend's supported sizes
        with set_current_vllm_config(vllm_config):
            kernel_block_alignment_size = max(
                min(
                    s.base if isinstance(s, MultipleOf) else s
                    for s in backend_cls.get_supported_kernel_block_sizes()
                ),
                cache_config.block_size,
            )
            # Also a multiple of every backend's smallest kernel block.
            backend_block_alignment = lcm(
                *(
                    min(s.base if isinstance(s, MultipleOf) else s for s in sizes)
                    for b in cls._find_non_ssm_backends(vllm_config)
                    if (sizes := b.get_supported_kernel_block_sizes())
                )
            )
            if model_config.use_mla:
                # TRTLLM/FlashInfer MLA decode kernels require the physical
                # number of kernel blocks to be aligned to 128 / kernel_block_size.
                # For hybrid MLA/Mamba models, make the manager block size a
                # multiple of 128 so split kernel blocks keep that invariant.
                kernel_block_alignment_size = max(kernel_block_alignment_size, 128)
        checkpoint_alignment = 1
        if cache_config.enable_prefix_caching:
            # Internal prefill checkpoints land on block boundaries.
            checkpoint_alignment = (
                get_mamba_prefill_checkpoint_alignment(vllm_config) or 1
            )
            kernel_block_alignment_size = lcm(
                kernel_block_alignment_size, checkpoint_alignment
            )

        # Models that pack every layer's page into one block row (BLHNC) size
        # the row themselves; no page is padded then.
        packed_block_size = None
        if hasattr(model_cls, "get_packed_hybrid_block_size"):
            packed_block_size = model_cls.get_packed_hybrid_block_size(
                vllm_config,
                attn_page_size_1_token,
                mamba_page_size,
                lcm(backend_block_alignment, checkpoint_alignment),
            )
        # Diagnostic for the hybrid alignment inputs. These must be identical on
        # every worker: the packed-vs-generic decision changes both the block
        # size and the mamba page padding, so a rank that decides differently
        # makes the KV cache specs of one layer differ across workers.
        _text_config = vllm_config.model_config.hf_text_config
        logger.info_once(
            "hybrid block size: model_cls=%s.%s packed=%s mamba_page=%d "
            "attn_page_1tok=%d align=%d dsa_config=%s linear_attn_config=%s",
            model_cls.__module__,
            model_cls.__name__,
            packed_block_size,
            mamba_page_size,
            attn_page_size_1_token,
            lcm(backend_block_alignment, checkpoint_alignment),
            getattr(_text_config, "dsa_config", None) is not None,
            getattr(_text_config, "linear_attn_config", None) is not None,
        )
        if packed_block_size is not None:
            attn_block_size = packed_block_size
            # The packed row sizes itself to fit the per-block mamba states, so
            # it is free to pick a size that every backend can execute. It must
            # do so: a packed block no backend can execute fails at KV-cache
            # init ("no kernel for this shape", or a block that cannot be split
            # into kernel blocks), and the failure happens while sizing the cache
            # so it cannot be recovered at runtime.
            clamped = _largest_common_kernel_block_size(
                cls._find_non_ssm_backends(vllm_config), packed_block_size
            )
            if clamped < packed_block_size:
                logger.info(
                    "Capping the packed hybrid block size from %d to %d tokens "
                    "to match the block sizes every attention backend can "
                    "execute.",
                    packed_block_size,
                    clamped,
                )
                attn_block_size = clamped
        else:
            # Use minimum block size that satisfies both backend alignment and
            # mamba page size compatibility
            attn_block_size = kernel_block_alignment_size * cdiv(
                mamba_page_size,
                kernel_block_alignment_size * attn_page_size_1_token,
            )
            attn_block_size = backend_block_alignment * cdiv(
                attn_block_size, backend_block_alignment
            )

        if cache_config.block_size < attn_block_size:
            cache_config.block_size = attn_block_size
            logger.info(
                "Setting attention block size to %d tokens "
                "to ensure that attention page size is >= mamba page size.",
                attn_block_size,
            )

        if cache_config.enable_prefix_caching:
            cache_config.mamba_block_size = cache_config.block_size

        if packed_block_size is not None:
            return

        # Pad mamba page size to exactly match attention page size
        attn_page_size = cache_config.block_size * attn_page_size_1_token
        assert attn_page_size >= mamba_page_size

        if attn_page_size == mamba_page_size:
            return

        if (
            cache_config.mamba_page_size_padded is None
            or cache_config.mamba_page_size_padded != attn_page_size
        ):
            cache_config.mamba_page_size_padded = attn_page_size
            mamba_padding_pct = (
                100 * (attn_page_size - mamba_page_size) / mamba_page_size
            )
            logger.info(
                "Padding mamba page size by %.2f%% to ensure "
                "that mamba page size and attention page size are "
                "exactly equal.",
                mamba_padding_pct,
            )

    @classmethod
    def verify_model_arch(cls, model_arch: str) -> None:
        """Verify whether the current platform supports the specified model
        architecture.

        - This will raise an Error or Warning based on the model support on
        the current platform.
        - By default all models are considered supported.
        """
        pass

    @classmethod
    def verify_quantization(cls, quant: str) -> None:
        """Verify whether the quantization is supported by the current platform."""
        if cls.supported_quantization and quant not in cls.supported_quantization:
            raise ValueError(
                f"{quant} quantization is currently not supported in {cls.device_name}."
            )

    @classmethod
    def get_cpu_architecture(cls) -> CpuArchEnum:
        """Determine the CPU architecture of the current system.
        Returns CpuArchEnum indicating the architecture type.
        """
        machine = platform.machine().lower()

        if machine in ("x86_64", "amd64", "i386", "i686"):
            return CpuArchEnum.X86
        elif machine.startswith("arm") or machine.startswith("aarch"):
            return CpuArchEnum.ARM
        elif machine.startswith("ppc"):
            return CpuArchEnum.POWERPC
        elif machine == "s390x":
            return CpuArchEnum.S390X
        elif machine.startswith("riscv"):
            return CpuArchEnum.RISCV

        return CpuArchEnum.OTHER if machine else CpuArchEnum.UNKNOWN

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        """Checks whether pin memory is available on the current platform."""
        if in_wsl():
            # https://docs.nvidia.com/cuda/wsl-user-guide/index.html#known-limitations-for-linux-cuda-applications
            # Pinned memory support under WSL depends on the vendor and driver
            # version. Conservative default: return False. Platform subclasses
            # that can verify support (e.g. CudaPlatformBase) override this.
            # warning_once() causes a circular import on WSL, see #48397.
            logger.warning(
                "Using 'pin_memory=False' as WSL is detected. "
                "This may slow down performance."
            )
            return False
        return True

    @classmethod
    def is_uva_available(cls) -> bool:
        """Checks whether Unified Virtual Addressing (UVA) is available."""
        # Pinned host memory views are incoherent under confidential compute.
        return cls.is_pin_memory_available() and not cls.is_confidential_compute()

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
        """Return the memory usage in bytes."""
        raise NotImplementedError

    @classmethod
    def free_device_memory(cls, device: torch.device | None = None) -> int:
        """Free bytes on device (None: the current one) to size memory from.
        Platforms whose reported free memory is too low override this.
        """
        from vllm.utils.mem_utils import device_memory_info

        return device_memory_info(device)[0]

    @classmethod
    def get_punica_wrapper(cls) -> str:
        """Return the punica wrapper for current platform."""
        raise NotImplementedError

    @classmethod
    def get_infinity_values(cls, dtype: torch.dtype) -> tuple[float, float]:
        """Return the platform specific values for (-inf, inf)."""
        return float("-inf"), float("inf")

    @classmethod
    def can_update_inplace(cls) -> bool:
        """Checks if the platform allows inplace memory updates."""
        return True

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        """Get device specific communicator class for distributed communication."""
        return "vllm.distributed.device_communicators.base_device_communicator.DeviceCommunicatorBase"  # noqa

    @classmethod
    def kv_cache_transient_reserve_bytes(cls, vllm_config: "VllmConfig") -> int:
        """Bytes of torch memory growth to keep free for serving transients
        when sizing the KV cache from the profile run (without the extensible
        KV cache), at least. The sizing keeps the larger of this and the
        profiled peak. 0: the profiled peak alone."""
        return 0

    @classmethod
    def supports_non_gated_moe(cls) -> bool:
        """Whether this platform supports non-gated MoE activations."""
        return cls._enum in (
            PlatformEnum.CUDA,
            PlatformEnum.ROCM,
            PlatformEnum.XPU,
            PlatformEnum.CPU,
        )

    @classmethod
    def supports_eplb(cls) -> bool:
        """Whether this platform can run expert parallel load balancing."""
        return cls._enum in (PlatformEnum.CUDA, PlatformEnum.ROCM, PlatformEnum.XPU)

    @classmethod
    def check_and_update_eplb_config(cls, parallel_config: "ParallelConfig") -> None:
        """Choose and validate the platform's EPLB policy and communicator.

        Out-of-tree overrides validate their own policy and communicator names.
        """
        eplb_config = parallel_config.eplb_config
        from vllm.config.parallel import EPLBCommunicatorBackend, EPLBPolicyOption

        if eplb_config.policy is None:
            eplb_config.policy = "default"
        if eplb_config.policy not in get_args(EPLBPolicyOption):
            raise ValueError(f"Unknown EPLB policy: {eplb_config.policy}")
        if eplb_config.communicator is None:
            # Prefer NIXL when available: zero-copy RDMA reads, compatible
            # with both async EPLB and elastic EP.
            # Fallbacks: pynccl for elastic EP (stateless groups need it),
            # torch_gloo for static EP.  torch_nccl is avoided because NCCL
            # is incompatible with async EPLB (multi-stream conflicts) and
            # batched isend/irecv hangs under high load.
            # See https://github.com/pytorch/pytorch/issues/174288
            from vllm.distributed.nixl_utils import is_nixl_available

            if cls._enum == PlatformEnum.XPU:
                # On XPU, use the device-native XCCL P2P backend.
                eplb_config.communicator = "torch_xccl"
            elif is_nixl_available():
                eplb_config.communicator = "nixl"
            elif parallel_config.enable_elastic_ep:
                eplb_config.communicator = "pynccl"
            else:
                eplb_config.communicator = "torch_gloo"

        if eplb_config.communicator not in get_args(EPLBCommunicatorBackend):
            raise ValueError(f"Unknown EPLB communicator: {eplb_config.communicator}")

        if eplb_config.use_async and eplb_config.communicator in (
            "torch_nccl",
            "pynccl",
        ):
            raise ValueError(
                f"{eplb_config.communicator} communicator is incompatible with "
                "async EPLB due to NCCL multi-stream conflicts. Use "
                "'torch_gloo' or 'nixl' instead, or leave communicator "
                "unset for automatic selection."
            )

    @classmethod
    def is_integrated_gpu(cls, device_id: int | None = 0) -> bool:
        """Returns whether the GPU is an integrated (UMA) device that shares
        system memory with the CPU. device_id None means the current device.

        On UMA systems (e.g. NVIDIA DGX Spark, Jetson Orin),
        cudaMemGetInfo may underreport free memory because it does not
        account for reclaimable OS memory (page cache, buffers).
        """
        return False

    @classmethod
    def enable_multi_stream_overlap(
        cls,
        aux_stream_list: list[torch.cuda.Stream] | None,
        attn_metadata: object,
    ) -> bool:
        """Whether the current platform should enable multi-stream overlap
        for the given aux streams and attention metadata."""
        return False

    @classmethod
    def prepare_ubatch_streams(
        cls,
        device: torch.device,
        streams: tuple[torch.cuda.Stream, ...],
        num_threads: int,
    ) -> None:
        """Set up per-stream library state before dual batch overlap runs its
        microbatches on `streams` from `num_threads` new threads."""
        return

    @classmethod
    def supports_mx(cls) -> bool:
        """Returns whether the current platform supports MX types."""
        return False

    @classmethod
    def supports_fp8(cls) -> bool:
        """Returns whether the current platform supports FP8 types."""
        return False

    @classmethod
    def is_fp8_fnuz(cls) -> bool:
        """Returns whether the preferred FP8 type is FNUZ on the current platform.

        There are two representations of FP8, OCP FP8 and FNUZ FP8.
        The OCP specification can be found at https://tinyurl.com/b7jvwpft.
        The FNUZ specification can be found at https://tinyurl.com/5n6hwwu5.

        AMD's MI300 and MI325 have native hardware support for FNUZ. All other
        hardware has converged on the OCP FP8 standard.
        """
        return False

    @classmethod
    def fp8_dtype(cls) -> torch.dtype:
        """Returns the preferred FP8 type on the current platform.

        See the documentation for is_fp8_fnuz for details.
        """
        return torch.float8_e4m3fn

    @classmethod
    def use_all_gather(cls) -> bool:
        """Whether to use allgather in LogitsProcessor to gather the logits."""
        return True

    @classmethod
    def use_custom_allreduce(cls) -> bool:
        """Returns if custom allreduce is supported on the current platform."""
        return False

    @classmethod
    def opaque_attention_op(cls) -> bool:
        """Returns True if we register attention as one giant opaque custom op
        on the current platform
        """
        return False

    @classmethod
    def validate_request(
        cls,
        processed_inputs: "EngineInput",
        params: "SamplingParams | PoolingParams",
    ) -> None:
        """Raises if this request is unsupported on this platform."""

    def __getattr__(self, key: str):
        # Pickle checks dunder methods like __getstate__. If we return None
        # for them, pickle treats it like a real value and tries to call it.
        if key.startswith("__") and key.endswith("__"):
            raise AttributeError(key)

        device = getattr(torch, self.device_type, None)
        if device is not None and hasattr(device, key):
            attr = getattr(device, key)
            # NOTE: `hasattr(device, key)=True` can only avoid AttributeError,
            # but the value of this attr could be `None`.
            if attr is not None:
                return attr

        logger.warning_once(
            "Current platform %s does not have '%s' attribute.",
            self.device_type,
            key,
        )
        return None

    def get_global_graph_pool(self) -> Any:
        """Return the global graph pool for this platform."""
        cls = self.__class__
        if cls._global_graph_pool is None:
            cls._global_graph_pool = self.graph_pool_handle()
        return cls._global_graph_pool

    @classmethod
    def reset_global_graph_pool(cls) -> None:
        """Make the next `get_global_graph_pool` call create a new pool.

        Call this once all graphs in the pool are destroyed. Their outputs can
        keep the old pool allocated, and capturing into it would fail.
        """
        cls._global_graph_pool = None

    def get_cudagraph_capture_defaults(
        self, vllm_config: "VllmConfig"
    ) -> "CUDAGraphCaptureDefaults":
        """Return capture defaults without mutating user configuration.

        The common resolver applies these only to unset settings; explicit
        legacy settings retain their shared-grid semantics.
        """
        from vllm.config.compilation import CUDAGraphCaptureDefaults

        return CUDAGraphCaptureDefaults()

    @classmethod
    def get_prefill_cudagraph_capture_grid(
        cls, max_tokens: int, dense_head: bool = False
    ) -> list[int]:
        """Return prefill token sizes within `max_tokens`; zero returns `[]`."""
        from vllm.config.compilation import prefill_cudagraph_capture_grid

        return prefill_cudagraph_capture_grid(max_tokens, dense_head)

    @classmethod
    def get_decode_cudagraph_capture_grid(cls, max_requests: int) -> list[int]:
        """Return uniform decode request counts, independent of query length."""
        from vllm.config.compilation import decode_cudagraph_capture_grid

        return decode_cudagraph_capture_grid(max_requests)

    @classmethod
    def get_varlen_decode_cudagraph_capture_grid(
        cls, max_tokens: int, dense_head: bool = False
    ) -> list[int]:
        """Return adaptive verification token sizes within `max_tokens`."""
        from vllm.config.compilation import varlen_decode_cudagraph_capture_grid

        return varlen_decode_cudagraph_capture_grid(max_tokens, dense_head)

    @classmethod
    def get_static_graph_wrapper_cls(cls) -> str:
        """Get static graph wrapper class for static graph."""
        return "vllm.compilation.base_static_graph.AbstractStaticGraphWrapper"

    @classmethod
    def is_current_stream_capturing(cls) -> bool:
        """Return whether the current accelerator stream is capturing a graph."""
        return False

    @classmethod
    def stateless_init_device_torch_dist_pg(
        cls,
        backend: str,
        prefix_store: "PrefixStore",
        group_rank: int,
        group_size: int,
        timeout: timedelta,
    ) -> "ProcessGroup":
        """Init platform-specific torch distributed process group."""
        raise NotImplementedError

    @classmethod
    def check_if_supports_dtype(cls, dtype: torch.dtype):
        """Check if the dtype is supported by the current platform."""
        raise NotImplementedError

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        """Returns if the hybrid kv cache is supported by the current platform."""
        return False

    @classmethod
    def uses_standalone_cpu_model_runner(cls) -> bool:
        """Returns if Model Runner V2 runs as the standalone (no-Triton) CPU
        runner instead of the Triton-based one."""
        return False

    @classmethod
    def support_static_graph_mode(cls) -> bool:
        """Returns if the graph mode is supported by the current platform."""
        return False

    @classmethod
    def check_runner_kv_caches_multi_layer(cls) -> None:
        """Check whether the platform's ModelRunner can handle multiple attention
        layers that share the same layer index (e.g. cross attention and self
        attention in the same decoder block of an encoder-decoder model such as
        BART).

        Platforms that have verified that their `runner_kv_caches` is not
        impacted by this case should override this to a no-op. Otherwise the
        default implementation raises `NotImplementedError`.
        """
        raise NotImplementedError(
            "Multiple attention layers with the same layer index are not "
            "supported on the current platform."
        )

    @classmethod
    def support_deep_gemm(cls) -> bool:
        """Returns if DeepGEMM is supported by the current platform."""
        return False

    @classmethod
    def use_custom_op_collectives(cls) -> bool:
        """Whether this platform should use torch.ops.vllm.* custom ops for collectives.

        Returns False by default - platforms must explicitly opt-in.
        """
        return False

    @classmethod
    def use_sync_weight_loader(cls) -> bool:
        """Returns if the current platform needs to sync weight loader."""
        return False

    @classmethod
    def make_synced_weight_loader(cls, original_weight_loader):
        """Wrap the original weight loader to make it synced."""
        if not cls.use_sync_weight_loader():
            return original_weight_loader

        def _synced_weight_loader(param, *args, **kwargs):
            out = original_weight_loader(param, *args, **kwargs)
            if param.device != torch.device("cpu"):
                torch._sync(param)
            return out

        return _synced_weight_loader

    @classmethod
    def get_nixl_supported_devices(cls) -> dict[str, tuple[str, ...]]:
        """Returns a mapping from device_type to a tuple of supported
        kv_buffer_device for nixl.
        """
        return {}

    @classmethod
    def get_nixl_memory_type(cls) -> str | None:
        """Returns the nixl memory type for the current platform."""
        return None

    @classmethod
    def check_max_model_len(cls, max_model_len: int) -> int:
        """Check max_model_len for the current platform."""
        return max_model_len

    @classmethod
    def set_additional_forward_context(cls, *args, **kwargs) -> dict[str, Any]:
        """Set some additional forward context for the current platform if needs."""
        return {}

    @classmethod
    def num_compute_units(cls, device_id: int = 0) -> int:
        """Get the number of compute units for the current platform.
        (NVIDIA SM / AMD CU / Intel EU)
        """
        raise NotImplementedError(
            "num_compute_units is not implemented for the current platform."
        )

    @classmethod
    def get_default_ir_op_priority(
        cls, vllm_config: "VllmConfig"
    ) -> "IrOpPriorityConfig":
        """Get the default IR op priority for the current platform."""
        from vllm.config.kernel import IrOpPriorityConfig

        # Native always used by default. Platforms can override this behavior.
        return IrOpPriorityConfig.with_default(["native"])

    @classmethod
    def is_arch_support_pdl(cls) -> bool:
        """Does the current platform support PDL (Programmatic Dependent Launch)?"""
        return False

    @classmethod
    def validate_environ(cls, hard_fail: bool) -> None:
        """Validate environment variables for the current platform."""
        from vllm import envs

        for env, value in os.environ.items():
            if env == "VLLM_USE_V2_MODEL_RUNNER":
                if value != "1":
                    raise ValueError(
                        f"VLLM_USE_V2_MODEL_RUNNER={value} is no longer supported: "
                        "Model Runner V1 has been removed. Unset this variable."
                    )
                logger.warning(
                    "VLLM_USE_V2_MODEL_RUNNER=1 is redundant and can be unset: "
                    "Model Runner V1 has been removed."
                )
                continue
            if hint := envs.removed_environment_variables.get(env):
                raise ValueError(f"{env} has been removed. {hint}")
            if env.startswith("VLLM_") and env not in envs.environment_variables:
                if hard_fail:
                    raise ValueError(
                        f"Unknown vLLM environment variable detected: {env}"
                    )
                else:
                    logger.warning(
                        "Unknown vLLM environment variable detected: %s", env
                    )

    @classmethod
    def get_kv_cache_config_builder_cls(cls, vllm_config: "VllmConfig") -> str:
        """Resolve the fully-qualified class path of the platform's KV cache
        config builder.

        !!! note
            Experimental, like the `KVCacheConfigBuilder` interface it selects.

        The builder supplies grouping (`get_kv_cache_groups`) and tensor
        placement (`get_kv_cache_config_from_groups`). Vendors may override
        this to return a platform-specific builder. The default builder honors a
        model implementing
        `SupportsKVCacheGrouping`;
        a builder that overrides `get_kv_cache_groups` owns grouping and
        bypasses that model hook unless it calls `super()`.

        Returns:
            Fully-qualified class path of a `KVCacheConfigBuilder` subclass.

        """
        return "vllm.v1.core.kv_cache_planning.DefaultKVCacheConfigBuilder"

    @classmethod
    def get_accelerator_view_from_cpu_tensor(
        cls, cpu_tensor: torch.Tensor
    ) -> torch.Tensor:
        """Create an accelerator view of a CPU tensor via UVA."""
        raise NotImplementedError(
            f"UVA tensor views are not supported on {cls.device_name}"
        )


class UnspecifiedPlatform(Platform):
    _enum = PlatformEnum.UNSPECIFIED
    device_type = ""
