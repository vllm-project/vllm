# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Mamba2 mixer core of a SoloSpec draft block in one launch.

Between its input and its output projection, a Mamba2 mixer runs a causal
convolution, a selective scan and a gated norm, each in kernels of its own. A
read-only pass reads the committed state and stores none, so the CuTe DSL
kernel of `ops/cute_dsl/solospec_fused_mamba.py` computes the three steps in
one launch, in fp32 up to the output.

The kernel runs on the SM100 and SM120 families, for the layer shapes of
`_SHAPES`.
`unsupported_reason` names what a mixer lacks; such a mixer keeps the stock
kernels in the draft pass.
"""

import functools

import torch

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata

logger = init_logger(__name__)

# The layer shapes and the block lengths that the kernel is checked for:
# heads, channels of a head, state size, groups, convolution width. The mixers
# of Nemotron-3.5-Lightning and of Nemotron-3.5-Super.
_SHAPES = ((64, 64, 128, 8, 4), (128, 64, 128, 8, 4))
_BLOCK_LENS = (8, 12, 16)


def unsupported_reason(mixer: MambaMixer2, block_len: int) -> str | None:
    """Why the kernel cannot run this mixer for blocks of `block_len` rows, or
    None."""
    if not has_cutedsl():
        return "CuTe DSL (nvidia-cutlass-dsl) is not installed"
    if not (
        current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability_family(120)
    ):
        return "the kernel runs on the SM100 and SM120 families"
    if block_len not in _BLOCK_LENS:
        return f"a draft block has {block_len} rows, not one of {_BLOCK_LENS}"
    shape = (
        mixer.num_heads,
        mixer.head_dim,
        mixer.ssm_state_size,
        mixer.n_groups,
        mixer.conv_kernel_size,
    )
    if shape not in _SHAPES or mixer.activation not in ("silu", "swish"):
        return f"the mixer has shape {shape} and activation {mixer.activation}"
    norm = mixer.norm
    if (
        not norm.use_rms_norm
        or norm.weight.dtype != torch.bfloat16
        or norm.n_groups != mixer.n_groups
    ):
        return "the gated norm has no BF16 weight or other groups"
    weights = mixer.conv_weights
    if (
        tuple(weights.shape) != (mixer.conv_dim, mixer.conv_kernel_size)
        or weights.dtype != torch.bfloat16
        or not weights.is_contiguous()
        or mixer.conv1d.bias is None
        or mixer.conv1d.bias.dtype != torch.bfloat16
    ):
        return "the convolution has no BF16 weight and bias"
    # With ReplaySSM, the dtypes of the replay rings follow.
    conv_dtype, ssm_dtype = mixer.get_state_dtype()[:2]
    if conv_dtype != torch.bfloat16 or ssm_dtype != torch.float32:
        return f"the state is {conv_dtype} and {ssm_dtype}, not BF16 and FP32"
    # A cluster holds the heads of one group.
    heads_per_group = mixer.num_heads // mixer.n_groups
    if max_active_clusters(heads_per_group, mixer.A.device.index) == 0:
        return "the GPU holds no cluster of the heads of a group"
    return None


@functools.cache
def max_active_clusters(cluster_size: int, device_index: int) -> int:
    """Clusters of `cluster_size` thread blocks that the device holds at once
    with one block on each SM, as for the kernel's 320 threads."""
    import cutlass.utils

    return cutlass.utils.HardwareInfo(device_index).get_max_active_clusters(
        cluster_size
    )


class FusedMambaCore:
    """The core of a mixer in a read-only pass: `output` receives the output
    of the gated norm. The custom op `solospec_nemotron_h_fused_mamba` finds
    this object by `name` in the forward context."""

    def __init__(
        self, mixer: MambaMixer2, block_len: int, vllm_config: VllmConfig
    ) -> None:
        # Imported here: the module needs CuTe DSL.
        from .ops.cute_dsl.solospec_fused_mamba import SOLOSPEC_FUSED_MAMBA_KERNEL

        self.mixer = mixer
        self.block_len = block_len
        self.kernel = SOLOSPEC_FUSED_MAMBA_KERNEL
        # Compiled now, never in a draft step (the draft pass is a CUDA graph).
        self.kernel.warmup(
            num_heads=mixer.num_heads,
            num_groups=mixer.n_groups,
            block_len=block_len,
            d_dtype=mixer.D.dtype,
            dt_bias_dtype=mixer.dt_bias.dtype,
            eps=mixer.norm.variance_epsilon,
        )
        self.max_clusters = max_active_clusters(
            mixer.num_heads // mixer.n_groups, mixer.A.device.index
        )
        self.name = f"{mixer.prefix}.solospec_fused_mamba"
        vllm_config.compilation_config.static_forward_context[self.name] = self

    def __call__(self, projected_states: torch.Tensor, output: torch.Tensor) -> None:
        """Writes the gated norm's output of the draft blocks to `output`."""
        mixer = self.mixer
        attn_metadata = get_forward_context().attn_metadata
        assert attn_metadata is None or isinstance(attn_metadata, dict)
        metadata = None if attn_metadata is None else attn_metadata[mixer.prefix]
        if metadata is None:
            # A pass without state, which the mixer's own path handles.
            mixer.conv_ssm_forward(projected_states, output)
            gate = projected_states[..., : mixer.tped_intermediate_size]
            output.copy_(mixer.norm(output, gate))
            return
        assert isinstance(metadata, Mamba2AttentionMetadata)
        assert metadata.read_only_state_indices_d is not None
        ssm_state_indices = metadata.read_only_ssm_state_indices_d
        if ssm_state_indices is None:
            ssm_state_indices = metadata.state_indices_tensor_d
        conv_state = mixer.kv_cache[0]
        if is_conv_state_dim_first():
            conv_state = conv_state.transpose(1, 2)
        # n_groups clusters a block; the larger thread blocks while they fit.
        large, small = self.kernel.threads
        clusters = mixer.n_groups * projected_states.shape[0] // self.block_len
        self.kernel(
            projected_states=projected_states,
            conv_state=conv_state,
            conv_weights=mixer.conv_weights,
            conv_bias=mixer.conv1d.bias,
            A=mixer.A,
            D=mixer.D,
            dt_bias=mixer.dt_bias,
            ssm_state=mixer.kv_cache[1],
            state_indices=metadata.state_indices_tensor_d,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=metadata.num_accepted_tokens,
            norm_weight=mixer.norm.weight,
            norm_eps=mixer.norm.variance_epsilon,
            output=output,
            num_groups=mixer.n_groups,
            block_len=self.block_len,
            threads=large if clusters <= self.max_clusters else small,
        )


def _fused_mamba(
    projected_states: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    get_forward_context().no_compile_layers[layer_name](projected_states, output)


def _fused_mamba_fake(
    projected_states: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    return


direct_register_custom_op(
    op_name="solospec_nemotron_h_fused_mamba",
    op_func=_fused_mamba,
    mutates_args=["output"],
    fake_impl=_fused_mamba_fake,
)


def fused_mamba_core(mixer: MambaMixer2, vllm_config: VllmConfig) -> str | None:
    """The name of the fused core of this mixer in the draft pass (for
    `solospec_nemotron_h_fused_mamba`), or None if the kernel cannot run it."""
    block_len = 1 + vllm_config.num_speculative_tokens
    reason = unsupported_reason(mixer, block_len)
    if reason is not None:
        logger.info_once("SoloSpec drafts without the fused Mamba kernel: %s.", reason)
        return None
    return FusedMambaCore(mixer, block_len, vllm_config).name
