# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba2 mixer of Nemotron-H that also verifies a LiteTree draft tree."""

from typing import TYPE_CHECKING, Any

import torch

from vllm.config.mamba import MambaBackendEnum
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    flashinfer_replayssm_supports_trees,
    selective_state_update_replayssm_flashinfer,
)
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_causal_conv1d import (
    _TREE_CAUSAL_CONV1D_KERNEL,
)
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_ssu import _TREE_SSU_KERNEL
from vllm.platforms import current_platform
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.mamba2_attn import (
    Mamba2AttentionBackend,
    Mamba2AttentionMetadata,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState


class TreeVerifyMamba2AttentionBackend(Mamba2AttentionBackend):
    """Mamba2 backend whose mixers can verify a draft tree."""

    # The mixers read the tables of the bound `TreeState`, which the model
    # state derives from `InputBatch.spec_tree_parents` on every step.
    supports_spec_tree_verify = True


class TreeMambaMixer2(MambaMixer2):
    """`MambaMixer2` whose decode step can verify its rows as a draft tree.

    On a tree step row `i` of the one request continues its parent
    `parent[i] < i`, not row `i - 1`. The two kernels of the decode branch are
    replaced by kernels that hold the same math and take the index tables of
    the bound `TreeState`. They write the stock caches only: the conv line as
    the stock kernel leaves it, and the state of every node in one of the
    request's own state slots. With FlashInfer ReplaySSM the state update is
    the stock one, FlashInfer's, given the ancestor masks of the tree.

    The layer is its base class until a tree is bound, and on every step that
    the tree does not mark as active.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tree: TreeState | None = None
        self._check_tree_requirements()
        # The sizes of a tree step: the rows (the root and one per speculative
        # token), the rows before a row that the conv reads, and the states
        # that the state update of a tree saves at one time for later
        # children (its carry slots).
        self.num_nodes = self.num_spec + 1
        self.conv_history = self.conv_kernel_size - 1
        self.num_carry_slots = self.num_nodes // 2
        _TREE_CAUSAL_CONV1D_KERNEL.register_warmup(
            dim=self.tped_conv_size,
            num_nodes=self.num_nodes,
            conv_history=self.conv_history,
        )
        if not self.use_replayssm:
            _TREE_SSU_KERNEL.register_warmup(
                num_heads=self.num_heads // self.tp_size,
                head_dim=self.head_dim,
                state_size=self.ssm_state_size,
                num_groups=self.n_groups // self.tp_size,
                num_nodes=self.num_nodes,
                num_carry_slots=self.num_carry_slots,
            )

    def _check_tree_requirements(self) -> None:
        """Raise `ValueError` unless the tree kernels support this layer."""
        assert self.model_config is not None
        mamba_config = self.mamba_config
        conv_state_dtype, ssm_state_dtype = self.get_state_dtype()[:2]
        requirements = {
            # The tree state update uses packed fp32 instructions.
            "compute capability 10.x or 12.x with ReplaySSM": (
                self.is_blackwell
                or (
                    self.use_replayssm
                    and current_platform.is_device_capability_family(120)
                )
            ),
            # The tree kernels hold the math of this backend's kernels for "auto".
            "--mamba-backend flashinfer": (
                mamba_config.backend == MambaBackendEnum.FLASHINFER
            ),
            "the default Mamba SSU algorithm (--mamba-ssu-algorithm auto)": (
                mamba_config.ssu_algorithm in (None, "auto")
            ),
            "a bfloat16 model": self.model_config.dtype == torch.bfloat16,
            "a bfloat16 Mamba conv state (--mamba-cache-dtype)": (
                conv_state_dtype == torch.bfloat16
            ),
            "a bfloat16 SSM state or int8 with ReplaySSM": (
                ssm_state_dtype == torch.bfloat16
                or (self.use_replayssm and ssm_state_dtype == torch.int8)
            ),
            "stochastic rounding only with int8 ReplaySSM": (
                not mamba_config.enable_stochastic_rounding
                or (self.use_replayssm and ssm_state_dtype == torch.int8)
            ),
            # The tree conv kernel is the conv of Nemotron-H: a bias, SiLU.
            "a Mamba conv bias": self.conv1d.bias is not None,
            "the SiLU conv activation": self.activation in ("silu", "swish"),
        }
        if unmet := [name for name, met in requirements.items() if not met]:
            raise ValueError(f"tree verification requires {'; '.join(unmet)}")
        if self.use_replayssm and not flashinfer_replayssm_supports_trees():
            raise ValueError(
                "ReplaySSM with LiteTree needs a FlashInfer with checkpointing_ssu "
                "tree_mask (flashinfer-ai/flashinfer#10611)"
            )

    def get_attn_backend(self) -> type[AttentionBackend]:
        backend = super().get_attn_backend()
        # A backend registered in place of the stock one keeps its own flag.
        if backend is Mamba2AttentionBackend:
            return TreeVerifyMamba2AttentionBackend
        return backend

    def bind_tree(self, tree: "TreeState") -> None:
        """Take the tree state whose index tables the layer reads on tree steps."""
        registered = (self.num_nodes, self.num_carry_slots, self.conv_history)
        sizes = (tree.num_nodes, tree.num_carry_slots, tree.conv_history)
        if sizes != registered:
            raise ValueError(
                "tree verification requires a tree of (nodes, carry slots, conv "
                f"history) = {registered}, which the Mamba2 layer takes from "
                "num_speculative_tokens and its conv kernel size for its tree "
                f"kernels, got {sizes}"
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

        if len(self.in_proj_groups) == 1:
            # The fused in_proj output still holds the gate (z) up front.
            projected_states = projected_states[..., self.tped_intermediate_size :]
        hidden_states_B_C, dt = torch.split(
            projected_states[:num_tokens],
            [self.tped_conv_size, self.tped_dt_size],
            dim=-1,
        )

        # The conv outputs go to a tensor of their own, whose rows are 16-byte
        # aligned as the state update requires of B and C. The conv kernel
        # stores every row of it: zeros for a request on the null block (the
        # request of a capture or another dummy batch), for which the state
        # update stores no state and computes the output rows from the zeros.
        # Stock leaves the input row for a null-block request; the tree path
        # writes zeros; both are defined, and neither reaches a real request.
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

        if self.use_replayssm:
            self._replayssm_state_update(
                metadata, hidden_states, dt, B, C, output[:num_tokens]
            )
            return
        num_heads = self.num_heads // self.tp_size
        num_groups = self.n_groups // self.tp_size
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
            num_carry_slots=tree.num_carry_slots,
        )

    def _replayssm_state_update(
        self,
        metadata: Mamba2AttentionMetadata,
        x: torch.Tensor,
        dt: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """The state update of a tree step with FlashInfer ReplaySSM: the call
        of the stock speculative decode step, with the ancestor masks of the
        tree. It appends the rows of the nodes to the ring in node order;
        `MambaCommit` moves those of the accepted path into chain order."""
        tree = self.tree
        assert tree is not None
        state_indices = metadata.replayssm_state_indices_d
        assert state_indices is not None
        assert metadata.replayssm_scratch is not None
        batch = state_indices.shape[0]
        assert x.shape[0] == batch * self.num_nodes
        num_heads = self.num_heads // self.tp_size
        num_groups = self.n_groups // self.tp_size
        x_cache, B_cache, dt_cache = self.kv_cache[-4:-1]

        def rows(tensor: torch.Tensor, *shape: int) -> torch.Tensor:
            # The (batch, N, ...) operands of the stock call.
            return tensor.view(batch, self.num_nodes, *shape)

        if self._replayssm_rand_seeds is not None:
            self._replayssm_rand_seeds.random_(0, 2**32)
        selective_state_update_replayssm_flashinfer(
            self.kv_cache[1],
            rows(x, num_heads, self.head_dim),
            rows(dt, num_heads)[..., None].expand(-1, -1, -1, self.head_dim),
            self.A[:, None, None]
            .expand(-1, self.head_dim, self.ssm_state_size)
            .to(dtype=torch.float32),
            rows(B, num_groups, self.ssm_state_size),
            rows(C, num_groups, self.ssm_state_size),
            rows(out, num_heads, self.head_dim),
            x_cache,
            B_cache,
            dt_cache,
            self._replayssm_ring_start,
            self._replayssm_prev_num_accepted,
            D=self.D[:, None].expand(-1, self.head_dim),
            dt_bias=self.dt_bias[:, None].expand(-1, self.head_dim),
            dt_softplus=True,
            state_batch_indices=state_indices,
            scratch=metadata.replayssm_scratch,
            tree_mask=tree.ancestors[:batch],
            state_scale=self.ssm_state_scale if self.ssm_state_quantized else None,
            enable_stochastic_rounding=self.mamba_config.enable_stochastic_rounding,
            stochastic_rounding_philox_rounds=(
                self.mamba_config.stochastic_rounding_philox_rounds
            ),
            rand_seed=self._replayssm_rand_seed,
        )
