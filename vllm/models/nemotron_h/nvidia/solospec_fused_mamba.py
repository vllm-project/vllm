# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SoloSpec: a Nemotron-H draft block's Mamba-2 mixer core in one launch.

Between its input and its output projection, a Mamba-2 mixer runs a causal
convolution, a selective scan and a gated norm, each in kernels of its own. A
draft block reads the committed state and stores none, so the kernel of
`csrc/solospec/fused_mamba_*` computes the three steps in one launch, in fp32
up to the output.

The build has the kernel for the SM100 family and for the layer shapes of
`_SHAPES`. `unsupported_reason` names what a mixer lacks; then the mixers keep
their own path.

The Nemotron-H draft forward runs such a layer as a `FusedMambaBlock`, which
calls the kernel through a custom op of its own. The target's layer is not
changed, and its own passes keep its own path.
"""

from collections.abc import Collection

import torch
import torch.nn as nn

from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.models.nemotron_h import NemotronHMambaDecoderLayer
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata

logger = init_logger(__name__)

# The layer shapes and the block lengths that the build has the kernel for
# (the variants of csrc/solospec/fused_mamba_entry.h): heads, channels of a
# head, state size, groups, convolution width. The mixers of
# Nemotron-3.5-Lightning and of Nemotron-3.5-Super.
_SHAPES = ((64, 64, 128, 8, 4), (128, 64, 128, 8, 4))
_BLOCK_LENS = (8, 12, 16)
# The kernel has two thread block sizes. The larger one is faster when all the
# clusters of a launch fit on the device at once.
_THREADS = (320, 256)


def unsupported_reason(
    mixer: MambaMixer2, block_len: int, replaced_layers: Collection[nn.Module]
) -> str | None:
    """Why the kernel cannot run this mixer for blocks of `block_len` rows, or
    None. `replaced_layers` are the layers with a draft weight of their own,
    which the kernel does not read."""
    if not ops.solospec_fused_kernels_available():
        return "this build of vLLM has no fused Mamba kernel"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (
        10,
        11,
    ):
        return "the kernel is built for the SM100 family"
    if block_len not in _BLOCK_LENS:
        return f"a draft block has {block_len} rows, not one of {_BLOCK_LENS}"
    if mixer.tp_size != 1:
        return "the mixer runs on more than one device"
    shape = _shape(mixer)
    if shape not in _SHAPES or mixer.activation not in ("silu", "swish"):
        return f"the mixer has shape {shape} and activation {mixer.activation}"
    norm = mixer.norm
    if (
        not norm.use_rms_norm
        or norm.weight.dtype != torch.bfloat16
        or norm.n_groups != mixer.n_groups
    ):
        return "the gated norm has no BF16 weight or other groups"
    if any(mixer.conv1d is layer for layer in replaced_layers):
        return "the convolution has a draft weight of its own"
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
    return None


def _shape(mixer: MambaMixer2) -> tuple[int, int, int, int, int]:
    return (
        mixer.num_heads,
        mixer.head_dim,
        mixer.ssm_state_size,
        mixer.n_groups,
        mixer.conv_kernel_size,
    )


class _FusedMixer:
    """The core of a mixer in a draft pass: `output` receives the output of
    the gated norm."""

    def __init__(self, mixer: MambaMixer2, block_len: int) -> None:
        self.mixer = mixer
        self.block_len = block_len
        self.max_clusters = {
            threads: ops.solospec_fused_mamba_max_active_clusters(
                *_shape(mixer), block_len, threads
            )
            for threads in _THREADS
        }
        # The custom op finds this mixer by `name` in the forward context of
        # the engine, which holds it as long as the engine's layers.
        self.name = f"{mixer.prefix}.solospec_fused_mamba"
        context = get_current_vllm_config().compilation_config.static_forward_context
        context[self.name] = self

    def __call__(self, projected_states: torch.Tensor, output: torch.Tensor) -> None:
        mixer = self.mixer
        attn_metadata = get_forward_context().attn_metadata
        assert attn_metadata is None or isinstance(attn_metadata, dict)
        metadata = None if attn_metadata is None else attn_metadata.get(mixer.prefix)
        if metadata is None:
            # A pass without state, which the mixer's own path handles.
            mixer.conv_ssm_forward(projected_states, output)
            gate = projected_states[..., : mixer.tped_intermediate_size]
            output.copy_(mixer.norm(output, gate))
            return
        assert isinstance(metadata, Mamba2AttentionMetadata)
        # With ReplaySSM, the replay rings follow the two states.
        conv_state, ssm_state = mixer.kv_cache[0], mixer.kv_cache[1]
        # A ReplaySSM state block does not hold the committed scan state; the
        # draft pass gives a slot that does.
        ssm_state_indices = metadata.src_state_indices_tensor_d
        if mixer.use_replayssm and ssm_state_indices is None:
            raise RuntimeError(
                "SoloSpec: a ReplaySSM draft pass gives the fused Mamba kernel "
                "no slot with the committed scan state "
                "(src_state_indices_tensor_d)"
            )
        if is_conv_state_dim_first():
            block_stride, channel_stride, token_stride = conv_state.stride()
            state_len = conv_state.shape[2]
        else:
            block_stride, token_stride, channel_stride = conv_state.stride()
            state_len = conv_state.shape[1]
        num_blocks = projected_states.shape[0] // self.block_len
        # A cluster holds the heads of one group: n_groups clusters a block.
        large, small = _THREADS
        clusters = mixer.n_groups * num_blocks
        threads = large if clusters <= self.max_clusters[large] else small
        ops.solospec_fused_mamba_mixer(
            projected_states,
            conv_state,
            block_stride,
            token_stride,
            channel_stride,
            state_len,
            mixer.conv_weights,
            mixer.conv1d.bias,
            mixer.A,
            mixer.D,
            mixer.dt_bias,
            ssm_state,
            metadata.state_indices_tensor_d,
            metadata.num_accepted_tokens,
            mixer.norm.weight,
            mixer.norm.variance_epsilon,
            output,
            num_blocks,
            self.block_len,
            threads,
            ssm_state_indices,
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


class FusedMambaBlock(nn.Module):
    """A Mamba decoder layer of the Nemotron-H draft forward: the mixer's
    projections, and the fused kernel in place of its convolution, scan and
    gated norm."""

    def __init__(self, layer: NemotronHMambaDecoderLayer, fused: _FusedMixer):
        super().__init__()
        self.layer = layer
        self.fused_name = fused.name

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # NemotronHMambaDecoderLayer.forward and MambaMixer2.forward, on one
        # device.
        layer = self.layer
        if residual is None:
            residual = hidden_states
            hidden_states = layer.norm(hidden_states)
        else:
            hidden_states, residual = layer.norm(hidden_states, residual)
        mixer = layer.mixer
        projected_states, _ = mixer.in_proj(hidden_states)
        output = torch.empty(
            hidden_states.shape[0],
            mixer.num_heads * mixer.head_dim,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops.vllm.solospec_nemotron_h_fused_mamba(
            projected_states, output, self.fused_name
        )
        output, _ = mixer.out_proj(output)
        return output, residual


def fused_mamba_blocks(
    layers: dict[int, nn.Module],
    block_len: int,
    replaced_layers: Collection[nn.Module] = (),
) -> dict[int, nn.Module]:
    """The fused draft blocks of the Mamba decoder layers in `layers` (by
    index), or none if the kernel does not support one of them."""
    blocks: dict[int, nn.Module] = {}
    for i, layer in layers.items():
        if not isinstance(layer, NemotronHMambaDecoderLayer):
            continue
        reason = unsupported_reason(layer.mixer, block_len, replaced_layers)
        if reason is not None:
            logger.info("SoloSpec drafts without the fused Mamba kernel: %s.", reason)
            return {}
        blocks[i] = FusedMambaBlock(layer, _FusedMixer(layer.mixer, block_len))
    if blocks:
        logger.info(
            "SoloSpec drafts %d Mamba mixers with the fused kernel.", len(blocks)
        )
    return blocks
