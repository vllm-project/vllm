# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba2 mixer of Nemotron-H that also verifies a TreeFlash draft tree."""

from typing import TYPE_CHECKING, Any

import torch

from vllm.config import get_current_vllm_config
from vllm.config.mamba import MambaBackendEnum
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_causal_conv1d import (
    _TREE_CAUSAL_CONV1D_KERNEL,
)
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_ssu import _TREE_SSU_KERNEL
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.treeflash.tree import TreeState

_CONV_TAPS = _TREE_CAUSAL_CONV1D_KERNEL.kernel_width


class TreeMambaMixer2(MambaMixer2):
    """`MambaMixer2` whose decode step can verify its rows as a draft tree.

    On a tree step row `i` of the one request continues its parent
    `parent[i] < i`, not row `i - 1`. The two kernels of the decode branch are
    replaced by kernels that hold the same math and take the plan tables of
    the bound `TreeState`. They write the stock caches only: the conv line as
    the stock kernel leaves it, and the state of every node in one of the
    request's own state slots. With FlashInfer ReplaySSM no node state is
    stored: the state update starts from the committed state that SoloSpec's
    draft pass wrote to the request's second slot and appends the rows to the
    ring, as the stock kernel does.

    The layer is its base class until a tree is bound, and on every step that
    the tree does not mark as active.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tree: TreeState | None = None
        # The rows of a tree step: the pending token and one per draft token.
        self.num_tree_nodes = self.num_spec + 1
        self._check_tree_requirements()
        _TREE_CAUSAL_CONV1D_KERNEL.register_warmup(
            dim=self.tped_conv_size, num_nodes=self.num_tree_nodes
        )
        _TREE_SSU_KERNEL.register_warmup(
            num_heads=self.num_heads // self.tp_size,
            head_dim=self.head_dim,
            state_size=self.ssm_state_size,
            num_groups=self.n_groups // self.tp_size,
            num_nodes=self.num_tree_nodes,
            state_dtype=self.get_state_dtype()[1],
            replay=self.use_replayssm,
        )

    def _check_tree_requirements(self) -> None:
        """Raise `ValueError` unless the tree kernels support this layer."""
        assert self.model_config is not None
        mamba_config = self.mamba_config
        conv_state_dtype, ssm_state_dtype = self.get_state_dtype()[:2]
        speculative_config = get_current_vllm_config().speculative_config
        requirements = {
            # The tree state update uses packed fp32 instructions.
            "a GPU with compute capability 10.x or 12.x": (
                current_platform.is_device_capability_family(100)
                or current_platform.is_device_capability_family(120)
            ),
            # The tree kernels hold the math of this backend's kernels for "auto".
            "--mamba-backend flashinfer": (
                mamba_config.backend == MambaBackendEnum.FLASHINFER
            ),
            "the default Mamba SSU algorithm (--mamba-ssu-algorithm auto)": (
                mamba_config.ssu_algorithm in (None, "auto")
            ),
            # Activations and conv lines are bfloat16, rounded to nearest
            # even; SSM states are bfloat16, so rounded, or float32.
            "a bfloat16 model": self.model_config.dtype == torch.bfloat16,
            "a bfloat16 Mamba conv state (--mamba-cache-dtype)": (
                conv_state_dtype == torch.bfloat16
            ),
            "a bfloat16 or float32 Mamba SSM state (--mamba-ssm-cache-dtype)": (
                ssm_state_dtype in (torch.bfloat16, torch.float32)
            ),
            "no Mamba cache stochastic rounding": (
                not mamba_config.enable_stochastic_rounding
            ),
            # The tree reads the committed state from the second slot, which
            # only SoloSpec's draft pass fills before each verify.
            "ReplaySSM only with method='solospec'": (
                not self.use_replayssm
                or getattr(speculative_config, "method", None) == "solospec"
            ),
            # The tree conv kernel is the conv of Nemotron-H: a bias, SiLU.
            f"a Mamba conv kernel of {_CONV_TAPS} taps": (
                self.conv_kernel_size == _CONV_TAPS
            ),
            "a Mamba conv bias": self.conv1d.bias is not None,
            "the SiLU conv activation": self.activation in ("silu", "swish"),
        }
        if unmet := [name for name, met in requirements.items() if not met]:
            raise ValueError(f"tree_head requires {'; '.join(unmet)}")

    def bind_tree(self, tree: "TreeState") -> None:
        """Take the tree state whose plan the layer executes on tree steps."""
        num_nodes = self.num_tree_nodes
        built_for = (num_nodes, num_nodes // 2, _CONV_TAPS - 1)
        sizes = (tree.num_nodes, tree.num_carry_slots, tree.conv_history)
        if sizes != built_for:
            raise ValueError(
                "tree_head requires a tree of (nodes, carry slots, conv history) "
                f"= {built_for} for the Mamba2 tree kernels, got {sizes}"
            )
        self.tree = tree

    def conv_ssm_forward(
        self,
        projected_states: torch.Tensor,
        output: torch.Tensor,
    ):
        tree = self.tree
        if tree is None or not tree.active:
            return super().conv_ssm_forward(projected_states, output)

        # The owner of the tree sets `active` on decode-only steps with
        # metadata. What follows is the decode branch of
        # `MambaMixer2.conv_ssm_forward` with its two kernels replaced.
        attn_metadata = get_forward_context().attn_metadata
        assert isinstance(attn_metadata, dict)
        metadata = attn_metadata[self.prefix]
        assert isinstance(metadata, Mamba2AttentionMetadata)
        assert metadata.num_prefills == 0
        num_tokens = metadata.num_decode_tokens
        state_indices = metadata.state_indices_tensor_d
        num_accepted_tokens = metadata.num_accepted_tokens
        query_start_loc = metadata.query_start_loc_d
        assert state_indices is not None
        assert num_accepted_tokens is not None
        assert query_start_loc is not None

        hidden_states_B_C, dt = torch.split(
            projected_states[:num_tokens, self.tped_intermediate_size :],
            [self.tped_conv_size, self.tped_dt_size],
            dim=-1,
        )

        # The conv outputs go to a tensor of their own, whose rows are 16-byte
        # aligned as the state update requires of B and C. A request on the
        # null block is skipped: its rows stay unwritten, and the state update
        # stores nothing for it.
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        conv_out = hidden_states_B_C.new_empty(hidden_states_B_C.shape)
        _TREE_CAUSAL_CONV1D_KERNEL(
            x=hidden_states_B_C,
            conv_state=conv_state,
            weight=self.conv_weights,
            bias=self.conv1d.bias,
            conv_state_indices=state_indices,
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=query_start_loc,
            conv_src=tree.conv_src,
            out=conv_out,
        )
        hidden_states, B, C = self.split_hidden_states_B_C_fn(conv_out)

        num_heads = self.num_heads // self.tp_size
        num_groups = self.n_groups // self.tp_size
        ring = None
        if self.use_replayssm:
            x_cache, B_cache, dt_cache = self.kv_cache[2:5]
            ring = (
                x_cache,
                B_cache,
                dt_cache,
                self._replayssm_ring_start,
                self._replayssm_prev_num_accepted,
            )
        _TREE_SSU_KERNEL(
            state=self.kv_cache[1],
            x=hidden_states.view(num_tokens, num_heads, self.head_dim),
            dt=dt,
            A=self.A,
            B=B.view(num_tokens, num_groups, -1),
            C=C.view(num_tokens, num_groups, -1),
            D=self.D,
            dt_bias=self.dt_bias,
            state_indices=state_indices,
            num_accepted_tokens=num_accepted_tokens,
            cu_seqlens=query_start_loc,
            out=output[:num_tokens].view(num_tokens, num_heads, self.head_dim),
            carry_load=tree.carry_load,
            carry_save=tree.carry_save,
            state_col=tree.state_col,
            ring=ring,
        )
