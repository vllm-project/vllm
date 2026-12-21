# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for model weight offloading."""

import warnings
from typing import Literal

from pydantic import Field, model_validator

from vllm.config.utils import CompileFactors, config, get_compile_factors

OffloadBackend = Literal["auto", "uva", "prefetch", "moe_placement"]
MoEPlacementPolicy = Literal["global", "per-layer"]


@config
class UVAOffloadConfig:
    """Configuration for UVA (Unified Virtual Addressing) CPU offloading.

    Uses zero-copy access from CPU-pinned memory. Simple but requires
    fast CPU-GPU interconnect.
    """

    cpu_offload_gb: float = Field(default=0, ge=0)
    """The space in GiB to offload to CPU, per GPU. Default is 0, which means
    no offloading. Intuitively, this argument can be seen as a virtual way to
    increase the GPU memory size. For example, if you have one 24 GB GPU and
    set this to 10, virtually you can think of it as a 34 GB GPU. Then you can
    load a 13B model with BF16 weight, which requires at least 26GB GPU memory.
    Note that this requires fast CPU-GPU interconnect, as part of the model is
    loaded from CPU memory to GPU memory on the fly in each model forward pass.
    This uses UVA (Unified Virtual Addressing) for zero-copy access.
    With `--cpu-offload-moe-counts`, it is the budget of MoE expert placement
    instead (`MoEPlacementOffloadConfig.cpu_offload_gb`).
    """

    cpu_offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for CPU offloading.
    Unmatched parameters are not offloaded. If this set is empty, parameters
    are offloaded non-selectively until the memory limit defined by
    `cpu_offload_gb` is reached.
    Examples:
        - For parameter name "mlp.experts.w2_weight":
            - "experts" or "experts.w2_weight" will match.
            - "expert" or "w2" will NOT match (must be exact segments).
    This allows distinguishing parameters like "w2_weight" and "w2_weight_scale".
    """


@config
class PrefetchOffloadConfig:
    """Configuration for prefetch-based CPU offloading.

    Groups layers and uses async H2D prefetch to hide transfer latency.
    """

    offload_group_size: int = Field(default=0, ge=0)
    """Group every N layers together. Offload last `offload_num_in_group`
    layers of each group. Default is 0 (disabled).
    Example: group_size=8, num_in_group=2 offloads layers 6,7,14,15,22,23,...
    Unlike cpu_offload_gb, this uses explicit async prefetching to hide transfer
    latency.
    """

    offload_num_in_group: int = Field(default=1, ge=1)
    """Number of layers to offload per group.
    Must be <= offload_group_size. Default is 1."""

    offload_prefetch_step: int = Field(default=1, ge=0)
    """Number of layers to prefetch ahead.
    Higher values hide more latency but use more GPU memory. Default is 1."""

    offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for prefetch offloading.
    Unmatched parameters are not offloaded. If this set is empty, ALL
    parameters of each offloaded layer are offloaded.
    Uses segment matching: "w13_weight" matches "mlp.experts.w13_weight"
    but not "mlp.experts.w13_weight_scale".
    """


@config
class MoEPlacementOffloadConfig:
    """Configuration for count-based placement of routed MoE experts.

    Inside each expert weight tensor, the least-routed experts are read from
    CPU memory in place and the others stay in GPU memory, so MoE kernels run
    unchanged. Needs a GPU whose memory the driver exposes as a NUMA node
    (GH200 with `NVreg_CoherentGPUMemoryMode=numa`) and libnuma.
    """

    counts: str | None = None
    """Path to MoE routing counts, JSON `{layer_id: {expert_id: count}}`, with
    absolute decoder block indices as layer ids and global expert ids, as
    returned by `--enable-return-routed-experts`; missing experts count as 0.
    Setting it enables MoE expert placement."""

    policy: MoEPlacementPolicy = "global"
    """How the experts kept in GPU memory are picked: "global" keeps the
    most-routed (layer, expert) pairs over all layers; "per-layer" keeps the
    same number of most-routed experts in every layer."""

    cpu_offload_gb: float = Field(default=0, ge=0)
    """GiB of routed expert weights read from CPU memory, per GPU, rounded up
    to whole experts. Set through `--cpu-offload-gb`."""

    gpu_experts: int | None = Field(default=None, ge=0)
    """Number of (layer, expert) pairs kept in GPU memory, per GPU, instead of
    a `cpu_offload_gb` budget."""


@config
class OffloadConfig:
    """Configuration for model weight offloading to reduce GPU memory usage."""

    offload_backend: OffloadBackend = "auto"
    """The backend for weight offloading. Options:
    - "auto": Selects based on which sub-config has non-default values
      (prefetch if offload_group_size > 0, uva if cpu_offload_gb > 0).
    - "uva": UVA (Unified Virtual Addressing) zero-copy offloading.
    - "prefetch": Async prefetch with group-based layer offloading.
    - "moe_placement": Count-based placement of routed MoE experts between GPU
      and CPU memory (selected by "auto" when `moe_placement.counts` is set).
    """

    uva: UVAOffloadConfig = Field(default_factory=UVAOffloadConfig)
    """Parameters for UVA offloading backend."""

    prefetch: PrefetchOffloadConfig = Field(default_factory=PrefetchOffloadConfig)
    """Parameters for prefetch offloading backend."""

    moe_placement: MoEPlacementOffloadConfig = Field(
        default_factory=MoEPlacementOffloadConfig
    )
    """Parameters for MoE expert placement backend."""

    @property
    def offloads_weights(self) -> bool:
        """Whether any backend keeps model weights outside GPU memory."""
        return (
            self.uva.cpu_offload_gb > 0
            or self.prefetch.offload_group_size > 0
            or self.moe_placement.counts is not None
        )

    @model_validator(mode="after")
    def validate_offload_config(self) -> "OffloadConfig":
        """Validate offload configuration constraints."""
        if self.offload_backend == "prefetch" or self.prefetch.offload_group_size > 0:
            if self.prefetch.offload_num_in_group > self.prefetch.offload_group_size:
                raise ValueError(
                    f"offload_num_in_group ({self.prefetch.offload_num_in_group})"
                    f" must be <= offload_group_size"
                    f" ({self.prefetch.offload_group_size})"
                )
            if self.prefetch.offload_prefetch_step < 1:
                raise ValueError(
                    f"offload_prefetch_step"
                    f" ({self.prefetch.offload_prefetch_step})"
                    f" must be >= 1 when prefetch offloading is enabled"
                    f" (offload_group_size > 0)"
                )

        moe = self.moe_placement
        if (
            moe != MoEPlacementOffloadConfig()
            or self.offload_backend == "moe_placement"
        ):
            conflicts = {
                "needs --cpu-offload-moe-counts": moe.counts is None,
                "needs exactly one of --cpu-offload-gb > 0 and "
                "--cpu-offload-moe-gpu-experts": (moe.cpu_offload_gb > 0)
                == (moe.gpu_experts is not None),
                "offload_backend must be auto or moe_placement": self.offload_backend
                not in ("auto", "moe_placement"),
                "prefetch offloading must be off": self.prefetch.offload_group_size > 0,
                "cpu_offload_params must be empty": bool(self.uva.cpu_offload_params),
                "UVA offloading must be off": self.uva.cpu_offload_gb > 0,
            }
            if bad := [msg for msg, hit in conflicts.items() if hit]:
                raise ValueError(f"MoE expert placement: {'; '.join(bad)}")

        # Warn if both backends have non-default values
        uva_active = self.uva.cpu_offload_gb > 0
        prefetch_active = self.prefetch.offload_group_size > 0
        if self.offload_backend == "uva" and prefetch_active:
            warnings.warn(
                "Prefetch offload fields are set but offload_backend='uva'. "
                "Prefetch settings will be ignored.",
                stacklevel=2,
            )
        elif self.offload_backend == "prefetch" and uva_active:
            warnings.warn(
                "UVA offload fields are set but offload_backend='prefetch'. "
                "UVA settings will be ignored.",
                stacklevel=2,
            )
        elif self.offload_backend == "auto" and uva_active and prefetch_active:
            warnings.warn(
                "Both UVA and prefetch offload fields are set with "
                "offload_backend='auto'. Prefetch backend will be selected. "
                "Set offload_backend explicitly to suppress this warning.",
                stacklevel=2,
            )
        return self

    def compile_factors(self) -> CompileFactors:
        """Provide a hash that uniquely identifies all the offload configs.

        All fields are included because PrefetchOffloader patches module
        forwards and inserts custom ops (wait_prefetch, start_prefetch)
        into the computation graph. Changing any offload setting can
        alter which layers are hooked and how prefetch indices are
        computed, so the compilation cache must distinguish them.
        """
        return get_compile_factors(self, ignored_factors=set())
