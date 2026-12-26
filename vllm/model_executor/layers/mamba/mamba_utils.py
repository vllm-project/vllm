# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal, TypeAlias

import torch

import vllm.envs as envs
from vllm.config.cache import QUANTIZED_MAMBA_SSM_DTYPES, MambaDType, MambaSSMDType
from vllm.config.mamba import MambaBackendEnum
from vllm.config.model import ModelDType
from vllm.distributed import divide
from vllm.logger import init_logger
from vllm.utils.torch_utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    get_kv_cache_torch_dtype,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    ComponentSpec,
    KVCacheSpec,
    MambaSpec,
    MultiComponentSpec,
)

logger = init_logger(__name__)

ConvStateLayoutType = Literal["SD", "DS"]


@functools.lru_cache
def get_conv_state_layout() -> ConvStateLayoutType:
    """Return the SSM conv state layout.

    SD = (state_len, dim) — dim is the innermost contiguous dimension.
    DS = (dim, state_len) — TP-sharded dim is on dim-1 (like HND for KV
         cache), consistent with SSM temporal state layout.
    """
    layout: ConvStateLayoutType | None = envs.VLLM_SSM_CONV_STATE_LAYOUT
    if layout is not None:
        logger.info_once(
            "VLLM_SSM_CONV_STATE_LAYOUT env detected. "
            "Setting SSM conv state layout to %s.",
            layout,
        )
        return layout

    return "SD"


def is_conv_state_dim_first() -> bool:
    """True when the conv state is stored as (dim, state_len) per block."""
    return get_conv_state_layout() == "DS"


class MambaStateDtypeCalculator:
    @classmethod
    def linear_attention_state_dtype(
        cls,
        model_dtype: ModelDType | torch.dtype,
        mamba_cache_dtype: MambaDType,
    ) -> tuple[torch.dtype, ...]:
        state_dtype = get_kv_cache_torch_dtype(mamba_cache_dtype, model_dtype)
        return (state_dtype,)

    @classmethod
    def mamba2_state_dtype(
        cls,
        model_dtype: ModelDType | torch.dtype,
        mamba_cache_dtype: MambaDType,
        mamba_ssm_cache_dtype: MambaSSMDType,
    ) -> tuple[torch.dtype, ...]:
        """`(conv, ssm)`, plus an FP32 per-row scale page for 8-bit SSM state."""
        if mamba_ssm_cache_dtype in QUANTIZED_MAMBA_SSM_DTYPES:
            conv_state_dtype = get_kv_cache_torch_dtype(mamba_cache_dtype, model_dtype)
            ssm_state_dtype = (
                torch.int8 if mamba_ssm_cache_dtype == "int8" else torch.float8_e4m3fn
            )
            return (conv_state_dtype, ssm_state_dtype, torch.float32)
        return cls._mamba_state_dtype(
            model_dtype, mamba_cache_dtype, mamba_ssm_cache_dtype
        )

    @classmethod
    def append_replayssm_ring(
        cls,
        base_dtypes: tuple[torch.dtype, ...],
        model_dtype: ModelDType | torch.dtype,
    ) -> tuple[torch.dtype, ...]:
        """Append the ReplaySSM ring dtypes after the Mamba2 state dtypes:
        `(x_cache, B_cache, dt_cache, trackers)` =
        `(activation, activation, fp32, int32)`.
        """
        activation_dtype = get_kv_cache_torch_dtype("auto", model_dtype)
        return (
            *base_dtypes,
            activation_dtype,
            activation_dtype,
            torch.float32,
            torch.int32,
        )

    @classmethod
    def _mamba_state_dtype(
        cls,
        model_dtype: ModelDType | torch.dtype,
        mamba_cache_dtype: MambaDType,
        mamba_ssm_cache_dtype: MambaSSMDType,
    ) -> tuple[torch.dtype, ...]:
        if mamba_ssm_cache_dtype in QUANTIZED_MAMBA_SSM_DTYPES:
            # Only Mamba2 layers store the per-row scales 8-bit state needs.
            raise ValueError(
                f"--mamba-ssm-cache-dtype {mamba_ssm_cache_dtype} is supported "
                "only for Mamba2 layers"
            )
        conv_state_dtype = get_kv_cache_torch_dtype(mamba_cache_dtype, model_dtype)
        if mamba_ssm_cache_dtype == "auto":
            temporal_state_dtype = conv_state_dtype
        else:
            temporal_state_dtype = STR_DTYPE_TO_TORCH_DTYPE[mamba_ssm_cache_dtype]

        return (conv_state_dtype, temporal_state_dtype)

    @classmethod
    def short_conv_state_dtype(
        cls,
        model_dtype: ModelDType | torch.dtype,
        mamba_cache_dtype: MambaDType,
    ) -> tuple[torch.dtype, ...]:
        conv_state_dtype = get_kv_cache_torch_dtype(mamba_cache_dtype, model_dtype)
        return (conv_state_dtype,)

    @classmethod
    def gated_delta_net_state_dtype(
        cls,
        model_dtype: ModelDType | torch.dtype,
        mamba_cache_dtype: MambaDType,
        mamba_ssm_cache_dtype: MambaSSMDType = "auto",
        use_replayssm: bool = False,
    ) -> tuple[torch.dtype, ...]:
        """`(conv, ssm)`, optional per-row FP32 scale for 8-bit SSM state, or the
        ReplaySSM `(d, k, g)` rings and int32 trackers when enabled.
        """
        if mamba_ssm_cache_dtype in QUANTIZED_MAMBA_SSM_DTYPES:
            if mamba_ssm_cache_dtype != "int8":
                raise ValueError(
                    f"--mamba-ssm-cache-dtype {mamba_ssm_cache_dtype} is not "
                    "supported for GatedDeltaNet layers (use 'int8')"
                )
            if use_replayssm:
                raise ValueError(
                    f"--mamba-ssm-cache-dtype {mamba_ssm_cache_dtype} is not "
                    "supported together with ReplaySSM"
                )
            conv_state_dtype = get_kv_cache_torch_dtype(mamba_cache_dtype, model_dtype)
            return (conv_state_dtype, torch.int8, torch.float32)
        base_dtypes = cls._mamba_state_dtype(
            model_dtype, mamba_cache_dtype, mamba_ssm_cache_dtype
        )
        if not use_replayssm:
            return base_dtypes
        ring_dtype = base_dtypes[1]
        return (*base_dtypes, ring_dtype, ring_dtype, torch.float32, torch.int32)

    @classmethod
    def kda_state_dtype(
        cls,
        model_dtype: ModelDType | torch.dtype,
        mamba_cache_dtype: MambaDType,
        mamba_ssm_cache_dtype: MambaSSMDType = "auto",
    ) -> tuple[torch.dtype, torch.dtype]:
        conv_state_dtype = get_kv_cache_torch_dtype(mamba_cache_dtype, model_dtype)
        if mamba_ssm_cache_dtype == "auto":
            recurrent_state_dtype = torch.float32
        elif mamba_ssm_cache_dtype in ("float32", "bfloat16"):
            recurrent_state_dtype = STR_DTYPE_TO_TORCH_DTYPE[mamba_ssm_cache_dtype]
        else:
            raise ValueError(
                "KDA recurrent state supports only auto, float32, and bfloat16; "
                f"got {mamba_ssm_cache_dtype}"
            )
        return (conv_state_dtype, recurrent_state_dtype)


class MambaStateShapeCalculator:
    @classmethod
    def linear_attention_state_shape(
        cls,
        num_heads: int,
        tp_size: int,
        head_dim: int,
    ) -> tuple[tuple[int, int, int]]:
        state_shape = (num_heads // tp_size, head_dim, head_dim)
        return (state_shape,)

    @staticmethod
    def _orient_conv_shape(dim: int, state_len: int) -> tuple[int, int]:
        """Return (dim, state_len) for DS layout, (state_len, dim) for SD."""
        if is_conv_state_dim_first():
            return (dim, state_len)
        return (state_len, dim)

    @classmethod
    def mamba2_state_shape(
        cls,
        tp_world_size: int,
        intermediate_size: int,
        n_groups: int,
        num_heads: int,
        head_dim: int,
        state_size: int,
        conv_kernel: int,
        num_spec: int = 0,
        mamba_ssm_cache_dtype: MambaSSMDType = "auto",
    ) -> (
        tuple[tuple[int, int], tuple[int, int, int]]
        | tuple[tuple[int, int], tuple[int, int, int], tuple[int, int]]
    ):
        """`(conv, ssm)`, plus a `(heads, head_dim)` scale page for 8-bit SSM state."""
        # if n_groups is not divisible by world_size, need to extend the shards
        # to ensure all groups needed by a head is sharded along with it
        n_groups = n_groups + cls.extra_groups_for_head_shards(n_groups, tp_world_size)
        # heads and n_groups are TP-ed
        conv_dim = intermediate_size + 2 * n_groups * state_size

        conv_state_shape = cls._orient_conv_shape(
            divide(conv_dim, tp_world_size), conv_kernel - 1 + num_spec
        )

        # These are not TP-ed as they depend on A, dt_bias, D
        # - they are typically small
        #   e.g., (h_heads, head_dim, state_size) = (128, 64, 128)
        temporal_state_shape = (divide(num_heads, tp_world_size), head_dim, state_size)
        if mamba_ssm_cache_dtype in QUANTIZED_MAMBA_SSM_DTYPES:
            return conv_state_shape, temporal_state_shape, temporal_state_shape[:2]
        return conv_state_shape, temporal_state_shape

    @classmethod
    def append_replayssm_ring(
        cls,
        base_shapes: tuple[tuple[int, ...], ...],
        n_groups: int,
        tp_world_size: int,
        logical_window: int,
        backend: MambaBackendEnum,
        num_speculative_tokens: int = 0,
    ) -> tuple[tuple[int, ...], ...]:
        """Append the physical ReplaySSM ring shapes `(x, B, dt)` and the
        per-slot ring trackers `(ring_start, num_committed)`.

        The fp32 dt ring goes after the x and B rings: FlashInfer reads the
        state and the x and B rings with 16-byte copies, while dt and the
        trackers need only 4-byte alignment. With dt after them, every
        16-byte-sensitive state starts at a multiple of 16 bytes for the
        supported head_dim / d_state values, without padding.

        The rings and trackers are always the last four states, so
        `(conv, ssm)` and `(conv, ssm, ssm_scale)` both work.
        `base_shapes[1]` is `(nheads // tp, head_dim, state_size)`;
        B_cache extends `n_groups` for head shards as in `mamba2_state_shape`.
        """
        ring_buffer_len = logical_window
        if backend == MambaBackendEnum.FLASHINFER or num_speculative_tokens > 0:
            # The tracker contract keeps the live and current verify windows.
            ring_buffer_len += 1 + num_speculative_tokens
        local_nheads, head_dim, state_size = base_shapes[1]
        n_groups = n_groups + cls.extra_groups_for_head_shards(n_groups, tp_world_size)
        local_ngroups = divide(n_groups, tp_world_size)
        return (
            *base_shapes,
            (local_nheads, ring_buffer_len, head_dim),
            (local_ngroups, ring_buffer_len, state_size),
            (local_nheads, ring_buffer_len),
            (2,),
        )

    @classmethod
    def short_conv_state_shape(
        cls,
        tp_world_size: int,
        intermediate_size: int,
        conv_kernel: int,
        num_spec: int = 0,
    ) -> tuple[tuple[int, int]]:
        conv_dim = divide(intermediate_size, tp_world_size)
        conv_state_shape = cls._orient_conv_shape(conv_dim, conv_kernel - 1 + num_spec)
        return (conv_state_shape,)

    @classmethod
    def extra_groups_for_head_shards(cls, ngroups: int, tp_size: int):
        """Compute the increase in group numbers to account for
        replication in order to accompany the head shards."""
        # in the case ngoups % tp_size == 0, this will be zero
        if ngroups % tp_size == 0:
            return 0

        # for n_groups == 1, this is exactly tp_size - n_groups
        return tp_size - ngroups

    @classmethod
    def gated_delta_net_state_shape(
        cls,
        tp_world_size: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_kernel_size: int,
        num_spec: int = 0,
        replayssm_buffer_len: int | None = None,
        mamba_ssm_cache_dtype: MambaSSMDType = "auto",
    ):
        """Return `(conv, ssm)`, plus per-row `(v_heads, head_v_dim)` scale page for
        8-bit SSM state or ReplaySSM rings when enabled."""
        conv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads
        conv_state_shape = cls._orient_conv_shape(
            divide(conv_dim, tp_world_size),
            conv_kernel_size - 1 + num_spec,
        )

        local_v_heads = divide(num_v_heads, tp_world_size)
        temporal_state_shape = (local_v_heads, head_v_dim, head_k_dim)
        if mamba_ssm_cache_dtype in QUANTIZED_MAMBA_SSM_DTYPES:
            if mamba_ssm_cache_dtype != "int8":
                raise ValueError(
                    f"--mamba-ssm-cache-dtype {mamba_ssm_cache_dtype} is not "
                    "supported for GatedDeltaNet layers (use 'int8')"
                )
            if replayssm_buffer_len is not None:
                raise ValueError(
                    f"--mamba-ssm-cache-dtype {mamba_ssm_cache_dtype} is not "
                    "supported together with ReplaySSM"
                )
            return conv_state_shape, temporal_state_shape, temporal_state_shape[:2]
        if replayssm_buffer_len is None:
            return conv_state_shape, temporal_state_shape
        if num_spec > 0:
            # The tracker contract keeps the live and current verify windows.
            replayssm_buffer_len += 1 + num_spec
        return (
            conv_state_shape,
            temporal_state_shape,
            (local_v_heads, replayssm_buffer_len, head_v_dim),
            (divide(num_k_heads, tp_world_size), replayssm_buffer_len, head_k_dim),
            (local_v_heads, replayssm_buffer_len),
            (2,),
        )

    @classmethod
    def kda_state_shape(
        cls,
        tp_world_size: int,
        num_heads: int,
        head_dim: int,
        num_k_heads: int | None = None,
        head_k_dim: int | None = None,
        conv_kernel_size: int = 4,
        num_spec: int = 0,
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        if num_k_heads is None:
            num_k_heads = num_heads
        if head_k_dim is None:
            head_k_dim = head_dim

        proj_size = num_heads * head_dim
        proj_k_size = num_k_heads * head_k_dim

        conv_dim = proj_size + 2 * proj_k_size
        conv_state_shape = cls._orient_conv_shape(
            divide(conv_dim, tp_world_size), conv_kernel_size - 1 + num_spec
        )
        recurrent_state_shape = (divide(num_heads, tp_world_size), head_dim, head_dim)
        return (conv_state_shape, recurrent_state_shape)


@dataclass(frozen=True, kw_only=True)
class ConvComponentSpec(MultiComponentSpec):
    """A conv state: `state_len` states of the channels of each of `parts`
    (e.g. Q, K and V), each part sharded across TP by its channels. Stored
    `(dim, state_len)` if `dim_first`, else `(state_len, dim)`."""

    parts: tuple[tuple[str, int], ...]
    state_len: int
    element_bytes: int
    dim_first: bool
    part_max_tp_shards: tuple[tuple[str, int], ...] = ()

    @property
    def components(self) -> dict[str, KVCacheSpec]:
        max_tp_shards = dict(self.part_max_tp_shards)
        return {
            name: ComponentSpec(
                block_size=self.block_size,
                num_heads=size,
                num_kernel_states=self.state_len,
                state_content_bytes=self.element_bytes,
                max_tp_shards=max_tp_shards.get(name),
            )
            for name, size in self.parts
        }

    def get_num_kernel_states(self, kernel_block_size: int) -> int:
        return 1 if self.dim_first else self.state_len

    @property
    def state_content_size_bytes(self) -> int:
        if self.dim_first:
            return super().state_content_size_bytes
        return sum(size for _, size in self.parts) * self.element_bytes

    def split(self, cache: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.dim_first:
            return super().split(cache)
        # (state_len, dim): every state holds each part's channels in turn.
        sizes = [size * self.element_bytes for _, size in self.parts]
        parts = cache.squeeze(1).split(sizes, dim=-1)
        return {
            name: part.unflatten(-1, (size, -1)).transpose(1, 2)
            for (name, size), part in zip(self.parts, parts)
        }


def create_conv_temporal_state_spec(
    spec: MambaSpec,
    conv_parts: dict[str, int],
    dim_first: bool | None = None,
    conv_part_max_tp_shards: dict[str, int] | None = None,
) -> MambaSpec:
    """`spec`, the spec of a (conv, temporal) page, with its states named as
    components that are each sharded across TP: the conv state by the
    channels of each of `conv_parts` (e.g. Q, K and V), the temporal state by
    its first dim. A page every TP rank holds whole is left as it is.

    The page, for conv parts Q, K and V and two conv states (n0, n1):

        (dim, state_len): each part's channels, then the next part

        |<---------------- conv ----------------->|
        | Q n0 | Q n1 | K n0 | K n1 | V n0 | V n1 | temporal |

        (state_len, dim): each state holds every part's channels

        |<---------------- conv ----------------->|
        | Q n0 | K n0 | V n0 | Q n1 | K n1 | V n1 | temporal |
    """
    if spec.tp_replicated:
        return spec
    if dim_first is None:
        dim_first = is_conv_state_dim_first()
    conv, temporal = spec.shapes[:2]
    dim, state_len = conv if dim_first else conv[::-1]
    assert sum(conv_parts.values()) == dim, f"{conv_parts} do not fill {conv}"
    conv_spec = ConvComponentSpec(
        block_size=spec.block_size,
        parts=tuple(conv_parts.items()),
        state_len=state_len,
        element_bytes=spec.dtypes[0].itemsize,
        dim_first=dim_first,
        part_max_tp_shards=tuple((conv_part_max_tp_shards or {}).items()),
    )
    temporal_spec = ComponentSpec(
        block_size=spec.block_size,
        num_heads=temporal[0],
        state_content_bytes=math.prod(temporal[1:]) * spec.dtypes[1].itemsize,
    )
    components = (("conv", conv_spec), ("temporal", temporal_spec))
    if len(spec.shapes) == 3:
        if (
            spec.mamba_type != MambaAttentionBackendEnum.GDN_ATTN
            or spec.dtypes[1:] != (torch.int8, torch.float32)
            or spec.shapes[2] != temporal[:2]
        ):
            raise ValueError("invalid GDN temporal scale page")
        # Strides are page based. Each TP rank owns its local heads' scales.
        scale_spec = ComponentSpec(
            block_size=spec.block_size,
            num_heads=temporal[0],
            state_content_bytes=temporal[1] * spec.dtypes[2].itemsize,
        )
        components += (("scale", scale_spec),)
    return replace(spec, component_specs=components)


@dataclass(slots=True)
class MambaCopySpec:
    """Data class specifying the memory-copy parameters for Mamba states used for
    prefix caching.

    Attributes:
        start_addr (int): Starting address for the memory copy operation.
        num_elements (int): Number of elements to copy from the starting address.

    """

    start_addr: int
    num_elements: int


MambaStateCopyFunc: TypeAlias = Callable[
    [torch.Tensor, list[int], int, int], MambaCopySpec
]
"""
Type alias for a function that computes a MambaCopySpec for copying state slices.
Parameters:
  state: torch.Tensor - the Mamba state tensor (e.g., conv or temporal states).
  block_ids: list[int] - the list of block indices for the state to copy.
  cur_block_idx: int - current block index within `block_ids` to copy from.
  num_accepted_tokens: int - number of accepted tokens used to compute the copy offset.
      Range: 1 .. 1 + num_speculative_tokens (inclusive).
"""
MambaStateCopyFuncs: TypeAlias = tuple[MambaStateCopyFunc, ...]
MambaStateCopyFuncsByType: TypeAlias = dict[
    MambaAttentionBackendEnum, MambaStateCopyFuncs
]


def get_conv_copy_spec(
    state: torch.Tensor,
    block_ids: list[int],
    cur_block_idx: int,
    num_accepted_tokens: int,
) -> MambaCopySpec:
    """Return a MambaCopySpec for copying a convolutional state slice.

    Works for both SD layout `(num_blocks, state_len, dim)` and
    DS layout `(num_blocks, dim, state_len)`.
    """
    src_block_id = block_ids[cur_block_idx]
    offset = num_accepted_tokens - 1
    if is_conv_state_dim_first():
        # DS offset > 0 is handled by the fused postprocess kernel.
        assert offset == 0, (
            "DS conv state with num_accepted_tokens > 1 must be handled by "
            "the fused postprocess kernel, not get_conv_copy_spec"
        )
        src_state = state[src_block_id]
    else:
        # SD layout: (num_blocks, state_len, dim), with dim contiguous.
        src_state = state[src_block_id, offset:]
    return MambaCopySpec(
        start_addr=src_state.data_ptr(), num_elements=src_state.numel()
    )


def get_temporal_copy_spec(
    state: torch.Tensor,
    block_ids: list[int],
    cur_block_idx: int,
    num_accepted_tokens: int,
) -> MambaCopySpec:
    """Return a MambaCopySpec for copying a temporal state slice."""
    src_block_id = block_ids[cur_block_idx + num_accepted_tokens - 1]
    src_state = state[src_block_id]
    return MambaCopySpec(
        start_addr=src_state.data_ptr(), num_elements=src_state.numel()
    )


def get_positional_copy_spec(
    state: torch.Tensor,
    block_ids: list[int],
    cur_block_idx: int,
    num_accepted_tokens: int,
) -> MambaCopySpec:
    """Return a MambaCopySpec for copying a whole state block as is.

    For states indexed by token position (e.g. a ring buffer): the request's
    one running block holds every speculative token's entry, so whatever prefix
    was accepted, the next step finds its history in that block. Unlike
    `get_temporal_copy_spec`, the accepted count selects no other block.
    """
    src_state = state[block_ids[cur_block_idx]]
    return MambaCopySpec(
        start_addr=src_state.data_ptr(), num_elements=src_state.numel()
    )


class MambaStateCopyFuncCalculator:
    @classmethod
    def linear_attention_state_copy_func(cls):
        return (get_temporal_copy_spec,)

    @classmethod
    def mamba2_state_copy_func(cls):
        return get_conv_copy_spec, get_temporal_copy_spec

    @classmethod
    def short_conv_state_copy_func(cls):
        return (get_conv_copy_spec,)

    @classmethod
    def gated_delta_net_state_copy_func(cls):
        return (get_conv_copy_spec, get_temporal_copy_spec)

    @classmethod
    def kda_state_copy_func(cls):
        return (get_conv_copy_spec, get_temporal_copy_spec)
