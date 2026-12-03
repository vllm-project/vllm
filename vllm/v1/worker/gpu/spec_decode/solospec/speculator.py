# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn

from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.compilation.wrapper import remove_bytecode_hooks
from vllm.config import VllmConfig, get_layers_from_vllm_config, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.lora.utils import get_adapter_absolute_path
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import has_compiled_submodule
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import (
    ModelSpecificAttnMetadata,
    ModelState,
)
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridAttnMetadata
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import prepare_dflash_inputs
from vllm.v1.worker.gpu.spec_decode.solospec.adapter import DraftAdapter
from vllm.v1.worker.gpu.spec_decode.solospec.carry import (
    blend_carry,
    carry_source_rows,
    carry_top_k,
    tree_carry_source_rows,
)
from vllm.v1.worker.gpu.spec_decode.solospec.config import SoloSpecSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.solospec.cudagraph import (
    SoloSpecCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.solospec.draft_pass import mark_draft_pass
from vllm.v1.worker.gpu.spec_decode.solospec.replay import ReplayDraftState
from vllm.v1.worker.gpu.spec_decode.solospec.routing import DraftRouting
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.utils import AttentionGroup

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.treeflash.head import TreeHead
    from vllm.v1.worker.gpu.spec_decode.treeflash.tree import TreeState
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)


def unsupported_reason(vllm_config: VllmConfig) -> str | None:
    """Why SoloSpec can't draft for this setup, or None."""
    parallel_config = vllm_config.parallel_config
    cache_config = vllm_config.cache_config
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    if vllm_config.lora_config is not None:
        return "request LoRA adapters change the target the draft adapter is for"
    if cache_config.use_replayssm and not vllm_config.use_flashinfer_replayssm:
        return (
            "the Triton ReplaySSM path has no materialization of the committed "
            "state, which the draft pass reads; use --mamba-backend flashinfer"
        )
    if vllm_config.model_config.is_hybrid and cache_config.enable_prefix_caching:
        return (
            "prefix caching places recurrent state by sequence length, which the "
            "draft block changes (use --no-enable-prefix-caching)"
        )
    if (
        parallel_config.tensor_parallel_size > 1
        or parallel_config.pipeline_parallel_size > 1
        or parallel_config.data_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
    ):
        return (
            "the adapter is applied to whole layers on one device, so tensor, "
            "pipeline, data and context parallelism are not supported"
        )
    if parallel_config.enable_eplb:
        return "expert load balancing would register the target model twice"
    if speculative_config.enable_adaptive_verification:
        return "adaptive verification is not supported"
    if speculative_config.use_local_argmax_reduction:
        return "local argmax reduction cannot exclude the mask token"
    if vllm_config.kv_transfer_config is not None:
        return "the draft block writes temporary KV into the target's cache"
    return None


# The adapter's tensors are not in the module tree, so the compiled graph
# cannot be rebuilt from a cache on disk.
@support_torch_compile(
    dynamic_arg_dims={"positions": -1, "inputs_embeds": 0}, use_aot_compile=False
)
class DraftForward(nn.Module):
    """The draft pass over a draft block, compiled apart from the target's
    graph: inside it the adapted layers add the adapter's product. `model`
    is the target or the draft model of its model folder (see
    `SoloSpecSpeculator.build_draft_model`)."""

    def __init__(
        self, model: nn.Module, *, vllm_config: VllmConfig, prefix: str = ""
    ) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, positions: torch.Tensor, inputs_embeds: torch.Tensor
    ) -> torch.Tensor:
        return self.model(
            input_ids=None, positions=positions, inputs_embeds=inputs_embeds
        )


class SoloSpecSpeculator(DraftModelSpeculator):
    """Drafts a block of tokens with the target model itself.

    The draft pass runs the target's own layers with the SoloSpec adapter
    applied, over one block per request: the pending token followed by one row
    per draft token. Each row attends to the committed prefix and to the whole
    block. The block's KV goes into the lookahead slots that the next
    verification overwrites, and recurrent layers read the committed state
    without storing theirs, so drafting leaves the target's state as it was.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        req_states: "RequestState | None" = None,
    ):
        if (reason := unsupported_reason(vllm_config)) is not None:
            raise ValueError(f"SoloSpec is not supported here: {reason}.")
        super().__init__(vllm_config, device)

        config = self.speculative_config.speculator_config
        assert isinstance(config, SoloSpecSpeculatorConfig)
        options = config.options
        self.adapter_path = get_adapter_absolute_path(options.adapter_path)
        assert options.mask_token_id is not None
        if options.mask_token_id >= self.vocab_size:
            raise ValueError(
                f"mask_token_id {options.mask_token_id} is outside the target "
                f"vocabulary of {self.vocab_size} tokens."
            )
        self.options = options
        self.mask_token_id = options.mask_token_id
        self.carry_top_k = options.carry_top_k
        self.carry_last_verify_row = options.carry_last_verify_row
        self.adapter: DraftAdapter | None = None
        self.draft_routing: DraftRouting | None = None

        # Each request's block is the pending token plus one row per draft.
        self.num_query_per_req = 1 + self.num_speculative_steps
        self.inputs_embeds = torch.zeros(
            self.max_num_tokens, self.hidden_size, dtype=self.dtype, device=device
        )

        max_num_sampled_tokens = self.max_num_reqs * self.num_speculative_steps
        self.sample_indices = torch.zeros(
            max_num_sampled_tokens, dtype=torch.int64, device=device
        )
        self.sample_pos = torch.zeros(
            max_num_sampled_tokens, dtype=torch.int64, device=device
        )
        # -1 marks a row that sampling must not act on.
        self.sample_idx_mapping = torch.full(
            (max_num_sampled_tokens,), -1, dtype=torch.int64, device=device
        )
        self.sample_col = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        ).repeat(self.max_num_reqs)
        # The carry of each draft row: the verifier's top-k token ids, their
        # probabilities, and whether the row has one.
        carry_shape = (max_num_sampled_tokens, max(self.carry_top_k, 1))
        self.carry_ids = torch.zeros(carry_shape, dtype=torch.int64, device=device)
        self.carry_probs = torch.zeros(carry_shape, dtype=torch.float32, device=device)
        self.carry_valid = torch.zeros(
            max_num_sampled_tokens, dtype=torch.bool, device=device
        )
        # The sampler's logits of this step (observe_target_logits), which the
        # next propose reads and drops.
        self.target_logits: torch.Tensor | None = None
        # Each request's first row in the logits of the carry's source rows.
        self.carry_row_starts = self.num_speculative_steps * torch.arange(
            self.max_num_reqs, dtype=torch.int64, device=device
        )
        # Outputs of prepare_dflash_inputs that only a drafter with its own
        # context KV needs.
        self._unused_context_positions = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )
        self._unused_context_slots = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )

        self.target_layer_names: set[str] = set()
        self.kv_group_ids: list[int] = []
        self.has_recurrent_layers = False
        # The recurrent layers' groups, and the model state's count of
        # committed tokens of each request (set in set_attn).
        self.recurrent_groups: list[AttentionGroup] = []
        self.num_accepted_tokens: torch.Tensor | None = None
        # Whether a recurrent backend needs each row's draft count (set_attn).
        self.pass_draft_counts = False
        # Whether the draft graph has run at its full size (see _dummy_draft).
        self._ran_full_size = False
        self.replay_state: ReplayDraftState | None = None
        self.cudagraph_manager: SoloSpecCudaGraphManager | None = None

        # With `tree_head`, the tree head arranges the drafts of the one
        # request as a tree (vllm/v1/worker/gpu/spec_decode/treeflash/).
        self.req_states = req_states
        self.tree_head: TreeHead | None = None
        self.tree: TreeState | None = None
        if self.speculative_config.tree_head is not None:
            from vllm.v1.worker.gpu.spec_decode.treeflash.speculator import (
                check_requirements,
            )

            check_requirements(vllm_config)
            # The parent of each node: the target's tree once set_attn binds it.
            self._tree_parent = torch.zeros(
                self.num_query_per_req, dtype=torch.int32, device=device
            )

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        layers = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )
        for name in target_attn_layer_names:
            layer = layers[name]
            if isinstance(layer, MambaBase):
                # Their backends must support a read-only pass too (set_attn).
                if not layer.supports_read_only_pass:
                    raise ValueError(
                        "SoloSpec cannot draft through "
                        f"{type(layer).__name__} layers: they cannot run a "
                        "pass that leaves their state unchanged."
                    )
                self.has_recurrent_layers = True
            elif not layer.get_attn_backend().supports_non_causal():
                raise ValueError(
                    f"SoloSpec needs non-causal attention, which the "
                    f"{layer.get_attn_backend().get_name()} backend lacks."
                )
        self.target_layer_names = set(target_attn_layer_names)
        # The target's own entry point, which applies any scaling it has.
        self.embed_tokens = target_model.embed_input_ids
        # The adapter folder names modules of the language model, which a
        # multimodal target wraps.
        language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        allocated = torch.accelerator.memory_allocated(self.device)
        self.adapter = DraftAdapter(
            language_model,
            self.adapter_path,
            self.dtype,
            self.device,
            self.options.skip_layers,
        )
        self.adapter.install()
        if self.options.moe_routing == "shared" or self.options.moe_top_k is not None:
            self.draft_routing = DraftRouting(
                target_model, self.num_query_per_req, self.options
            )
            self.draft_routing.install()
        model = self.build_draft_model(target_model, language_model)
        self.draft_forward: Callable[..., torch.Tensor]
        if has_compiled_submodule(target_model):
            with set_model_tag("solospec_draft"):
                self.draft_forward = DraftForward(model, vllm_config=self.vllm_config)
        else:
            # A target that runs eagerly is not written for torch.compile, so
            # its draft pass runs eagerly too.
            self.draft_forward = partial(model, input_ids=None)
        # The draft pass uses the target's own weights: it adds the adapter's
        # factors and the buffers of the draft pass.
        logger.info(
            "SoloSpec draft pass: %.3f GB of adapter factors; the draft setup "
            "allocated %.3f GB.",
            self.adapter.nbytes / 1e9,
            (torch.accelerator.memory_allocated(self.device) - allocated) / 1e9,
        )
        if self.speculative_config.tree_head is not None:
            from vllm.v1.worker.gpu.spec_decode.treeflash.speculator import (
                load_tree_head,
            )

            self.tree_head = load_tree_head(
                self.speculative_config,
                language_model.model.embed_tokens,
                self.hidden_size,
                self.device,
            )
        return target_model

    def build_draft_model(
        self, target_model: nn.Module, language_model: nn.Module
    ) -> nn.Module:
        """The module that runs a draft block. It takes `input_ids=None`,
        `positions` and `inputs_embeds` and returns the last hidden states.
        This is the target itself. A target with a draft forward of its own
        (to skip decoder blocks, or to call fused draft kernels) has a
        speculator subclass in its model folder that overrides this; see
        `vllm/models/nemotron_h/`."""
        if self.options.skip_layers:
            raise ValueError(
                "SoloSpec skip_layers needs a draft forward of the target's own, "
                f"and the {type(language_model).__name__} target has none."
            )
        return target_model

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        # The block is built from token embeddings only.
        self.supports_mm_inputs = False

    def shutdown(self) -> None:
        # The compiled draft forward is not in the target's module tree, and
        # its bytecode hook would keep it and the target alive.
        draft_forward = getattr(self, "draft_forward", None)
        if isinstance(draft_forward, nn.Module):
            remove_bytecode_hooks(draft_forward)
        self.adapter = None
        self.draft_routing = None
        self.replay_state = None
        super().shutdown()

    @property
    def attn_layer_names(self) -> set[str]:
        return self.target_layer_names

    @property
    def attn_vllm_config(self) -> VllmConfig:
        config = super().attn_vllm_config
        config.attention_config = replace(config.attention_config, use_non_causal=True)
        return config

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
        kernel_block_sizes: list[int],
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )
        if self.has_recurrent_layers:
            self.num_accepted_tokens = getattr(
                model_state, "num_accepted_tokens_gpu", None
            )
            if self.num_accepted_tokens is None:
                raise ValueError(
                    "SoloSpec reads where each request's committed recurrent "
                    "state is from the model state's num_accepted_tokens_gpu, "
                    f"which {type(model_state).__name__} lacks."
                )
        self.recurrent_groups = [
            group
            for groups in self.attn_groups
            for group in groups
            if isinstance(group.kv_cache_spec, MambaSpec)
        ]
        for group in self.recurrent_groups:
            builder = group.get_metadata_builder()
            if not getattr(builder, "supports_read_only_pass", False):
                raise ValueError(
                    "SoloSpec cannot draft through the layers of the "
                    f"{group.backend.get_name()} backend: it cannot run a pass "
                    "that leaves their state unchanged."
                )
        # The counts cost host time on each draft pass, in each group's
        # builder, so only the backends that need them get them.
        self.pass_draft_counts = any(
            getattr(
                group.get_metadata_builder(), "read_only_pass_needs_draft_counts", False
            )
            for group in self.recurrent_groups
        )
        self.kv_group_ids = []
        for group_id, groups in enumerate(self.attn_groups):
            is_recurrent = any(
                isinstance(group.kv_cache_spec, MambaSpec) for group in groups
            )
            if groups and not is_recurrent:
                self.kv_group_ids.append(group_id)
        if not self.kv_group_ids:
            raise ValueError("SoloSpec needs a target with attention layers.")
        if self.tree_head is not None:
            from vllm.v1.worker.gpu.spec_decode.treeflash.speculator import bind_tree

            self.tree = bind_tree(model_state, self._on_accept)
            self._tree_parent = self.tree.parent[0]

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        if cudagraph_mode != CUDAGraphMode.NONE:
            # A draft pass is a forward of the target model, so it never runs
            # outside a graph when the target runs in one.
            if cudagraph_mode.decode_mode() != CUDAGraphMode.FULL:
                raise ValueError(
                    "SoloSpec needs full CUDA graphs for decode, not "
                    f"cudagraph_mode={cudagraph_mode.name}."
                )
            if (
                self.attn_cg_support.min_cg_support.value
                < AttentionCGSupport.UNIFORM_BATCH.value
            ):
                raise ValueError(
                    "SoloSpec needs full CUDA graphs for its draft block, which "
                    f"the {self.attn_cg_support.min_cg_attn_backend} attention "
                    "backend does not support."
                )
            cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        self.cudagraph_manager = SoloSpecCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_lens={self.num_query_per_req: self.max_num_reqs},
        )

    def capture(self) -> None:
        logger.info("Capturing model for SoloSpec speculator...")
        # Padded sample rows must not reach a live request during capture.
        self.sample_indices.zero_()
        self.sample_pos.zero_()
        self.sample_idx_mapping.fill_(-1)
        if not self._ran_full_size:
            self._dummy_draft()
        self._init_replay_state()
        assert self.cudagraph_manager is not None
        self.cudagraph_manager.capture_draft(
            self._generate_draft,
            self.input_buffers,
            self.block_tables,
            self.attn_groups,
            self.kv_cache_config,
            self.max_model_len,
            self.draft_is_prefilling,
        )

    def compute_draft_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int
    ) -> torch.Tensor:
        logits = self.model.compute_logits(hidden_states)
        logits[:, self.mask_token_id] = float("-inf")
        return logits

    def supports_batch_sharded_draft_logits(self) -> bool:
        # Every draft logits write goes through sample_draft.
        return True

    def observe_target_logits(self, logits: torch.Tensor) -> None:
        if self.carry_top_k > 0:
            self.target_logits = logits

    def _prepare_inputs_embeds(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        input_batch: InputBatch,
        last_hidden_states: torch.Tensor,
        num_rejected: torch.Tensor,
        target_logits: torch.Tensor | None,
    ) -> None:
        """The block's input: the pending token, then for each draft position
        the distribution the verifier predicted for it, or the mask token."""
        embeds = self.inputs_embeds[:num_tokens_padded]
        embeds.copy_(
            self.embed_tokens(self.input_buffers.input_ids[:num_tokens_padded])
        )
        if self.carry_top_k == 0:
            return
        num_steps = self.num_speculative_steps
        num_rejected = num_rejected[:num_reqs]
        query_start_loc = input_batch.query_start_loc[: num_reqs + 1]
        tree = self.tree
        if tree is not None and tree.active and not input_batch.has_prefill:
            # After a tree step, the rows past the stop node can be on other
            # branches: the carry reads the first-child chain below that node,
            # gathered into num_steps rows for each request. Request i's nodes
            # start at cu_num_logits[i] in the sampler's logits and at
            # query_start_loc[i] in the hidden states.
            if target_logits is not None:
                starts, source = input_batch.cu_num_logits, target_logits
            else:
                starts, source = query_start_loc, last_hidden_states
            rows, num_rejected = tree_carry_source_rows(
                starts[: num_reqs + 1],
                tree.parent[:num_reqs],
                tree.path[:num_reqs],
                tree.count[:num_reqs],
                num_steps,
                source.shape[0],
            )
            logits = source[rows.flatten()]
            if target_logits is None:
                logits = self.model.compute_logits(logits)
            row_ends = self.carry_row_starts[:num_reqs] + num_rejected
        elif target_logits is not None:
            # The sampler's logits: request i's rows end at cu_num_logits[i + 1].
            logits = target_logits
            row_ends = input_batch.cu_num_logits[1 : num_reqs + 1].to(torch.int64)
        else:
            # Without them, the LM head again, on the rows the carry reads.
            rows, _ = carry_source_rows(
                query_start_loc, num_rejected, num_steps, last_hidden_states.shape[0]
            )
            logits = self.model.compute_logits(last_hidden_states[rows.flatten()])
            row_ends = self.carry_row_starts[:num_reqs] + num_rejected
        num_rows = num_reqs * num_steps
        carry_top_k(
            logits,
            row_ends,
            num_rejected,
            num_steps,
            self.mask_token_id,
            self.carry_ids[:num_rows],
            self.carry_probs[:num_rows],
            self.carry_valid[:num_rows],
            self.carry_last_verify_row,
        )
        blend_carry(
            embeds[: num_reqs * self.num_query_per_req].view(
                num_reqs, self.num_query_per_req, -1
            ),
            self.embed_tokens,
            self.carry_ids[:num_rows].view(num_reqs, num_steps, -1),
            self.carry_probs[:num_rows].view(num_reqs, num_steps, -1),
            self.carry_valid[:num_rows].view(num_reqs, num_steps),
        )

    def _recurrent_attn_metadata(
        self, input_batch: InputBatch, num_reqs: int, num_reqs_padded: int
    ) -> ModelSpecificAttnMetadata | None:
        """Where each request's committed recurrent state is. The draft block
        starts from it, as the next verification will."""
        if self.num_accepted_tokens is None:
            return None
        committed = self.num_accepted_tokens
        num_accepted_tokens = committed.new_ones(num_reqs_padded)
        num_accepted_tokens[:num_reqs] = committed[input_batch.idx_mapping[:num_reqs]]
        num_decode_draft_tokens_cpu = None
        if self.pass_draft_counts:
            # As in a verification, each row has its draft tokens: such a
            # layer then starts it from the committed state. Padded rows have
            # none.
            num_decode_draft_tokens_cpu = torch.full(
                (num_reqs_padded,), -1, dtype=torch.int32
            )
            num_decode_draft_tokens_cpu[:num_reqs] = self.num_speculative_steps
        return MambaHybridAttnMetadata(
            is_prefilling=self.draft_is_prefilling,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        )

    def _init_replay_state(self) -> None:
        """With ReplaySSM, what gives the draft pass the committed SSM state.
        It needs the KV caches, so it is built at the first draft pass or
        before the capture of the draft graph. The read-only check of the
        recurrent backends (set_attn) leaves Mamba-2 layers only."""
        if (
            self.replay_state is not None
            or not self.has_recurrent_layers
            or not self.vllm_config.cache_config.use_replayssm
        ):
            return
        layers = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )
        groups = [
            [cast(MambaMixer2, layers[name]) for name in group.layer_names]
            for group in self.kv_cache_config.kv_cache_groups
            if any(isinstance(s, MambaSpec) for s in group.distinct_specs)
        ]
        self.replay_state = ReplayDraftState(
            groups, self.max_num_reqs, self.num_query_per_req
        )

    def _with_read_only_state(self, attn_metadata: dict[str, Any]) -> dict[str, Any]:
        """The same metadata, with the recurrent layers reading the committed
        state and storing nothing, as their backends make it."""
        # With ReplaySSM the committed SSM state is a checkpoint plus a ring;
        # the draft's SSM reads a second slot that holds it.
        read_slots: dict[int, torch.Tensor] = {}
        self._init_replay_state()
        if self.replay_state is not None:
            read_slots = self.replay_state.prepare(attn_metadata)
        read_only = dict(attn_metadata)
        for group in self.recurrent_groups:
            builder = group.get_metadata_builder()
            # The layers of a group share one metadata object.
            metadata = attn_metadata[group.layer_names[0]]
            metadata = builder.read_only_metadata(  # type: ignore[attr-defined]
                metadata, read_slots.get(id(metadata))
            )
            for name in group.layer_names:
                read_only[name] = metadata
        return read_only

    def _dummy_draft(self, num_reqs: int = 1) -> None:
        """A draft pass without attention over as many rows as a draft pass
        can have. When the target is compiled, the first draft pass traces the
        draft graph. The target's graph is traced at its full size too, so a
        branch on the number of rows (for example a kernel for a few rows that
        cannot be traced) takes the same side in both graphs."""
        num_tokens = (
            self.max_num_tokens // self.num_query_per_req * self.num_query_per_req
        )
        self.inputs_embeds[:num_tokens].zero_()
        self._generate_draft(num_reqs, num_tokens, None, None)
        self._ran_full_size = True

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        if attn_metadata is not None:
            attn_metadata = self._with_read_only_state(attn_metadata)
        # The target's tree layers verify a tree while `tree.active` is set,
        # which keeps the last verify step's value: the draft block is no tree.
        tree_active = self.tree is not None and self.tree.active
        if self.tree is not None:
            self.tree.active = False
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens_padded,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            slot_mapping=slot_mappings,
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens_padded),
            is_padding=self.input_buffers.is_padding[:num_tokens_padded],
        ):
            # Also while the draft graph compiles: the layers with a draft
            # weight or a draft router fix that branch into it.
            mark_draft_pass()
            hidden_states = self.draft_forward(
                positions=self.input_buffers.positions[:num_tokens_padded],
                inputs_embeds=self.inputs_embeds[:num_tokens_padded],
            )
        if self.tree is not None:
            self.tree.active = tree_active
        num_sample = num_reqs * self.num_speculative_steps
        self._draft_from_rows(hidden_states[self.sample_indices[:num_sample]], num_reqs)

    def _draft_from_rows(self, hidden_rows: torch.Tensor, num_reqs: int) -> None:
        """Draft the block's tokens from the hidden states of its draft rows,
        `[num_reqs * num_speculative_steps, hidden_size]`, request by request.
        A draft head replaces the sampler here."""
        num_sample = num_reqs * self.num_speculative_steps
        if self.tree_head is not None:
            # One request; the head keys its noise as sample_draft does.
            self.tree_head.draft(
                hidden_rows,
                self.compute_draft_logits(hidden_rows, 0),
                self.input_buffers.input_ids[:1],
                self.seeds,
                self.temperature,
                self.sample_pos[:num_sample],
                self.sample_idx_mapping[:num_sample],
                self.use_fp64_gumbel,
                self._tree_parent,
                self.draft_tokens[0],
            )
            return
        draft_tokens = self.sample_draft(
            hidden_rows,
            # A draw is keyed by the position before the sampled token.
            self.sample_pos[:num_sample] - 1,
            self.sample_idx_mapping[:num_sample],
            self.temperature,
            self.seeds,
            self.sample_col[:num_sample],
            self.draft_logits,
            num_steps=self.num_speculative_steps,
        )
        self.draft_tokens[:num_reqs] = draft_tokens.view(
            num_reqs, self.num_speculative_steps
        )

    def _on_accept(
        self, logits: torch.Tensor, node_tokens: torch.Tensor, sampled: torch.Tensor
    ) -> None:
        """Fold a verified tree into the tree head's Markov tables."""
        assert self.tree_head is not None and self.tree is not None
        tree = self.tree
        self.tree_head.update(logits, node_tokens, tree.path[0], tree.count, sampled)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        # [num_tokens, hidden_size]
        last_hidden_states: torch.Tensor,
        # num_layers x [num_tokens, hidden_size]
        aux_hidden_states: list[torch.Tensor] | None,
        # [num_reqs]
        num_sampled: torch.Tensor,
        # [num_reqs]
        num_rejected: torch.Tensor,
        # [max_num_reqs]
        last_sampled: torch.Tensor,
        # [num_prefill_lookahead, max_num_reqs]
        next_prefill_tokens: torch.Tensor,
        # [max_num_reqs]
        temperature: torch.Tensor,
        # [max_num_reqs]
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        num_query_tokens = num_reqs * self.num_query_per_req
        # Valid for this step only.
        target_logits, self.target_logits = self.target_logits, None

        if dummy_run and skip_attn_for_dummy_run:
            # Memory profiling runs before the block tables exist.
            self._dummy_draft(num_reqs)
            return self.draft_tokens[:num_reqs]
        if self.tree_head is not None and not dummy_run:
            from vllm.v1.worker.gpu.spec_decode.treeflash.speculator import (
                maybe_start_request,
            )

            assert self.req_states is not None
            maybe_start_request(self.tree_head, self.req_states, input_batch)
        if num_speculative_tokens == 0:
            return self.draft_tokens[:num_reqs]

        max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
        self.draft_max_seq_len = min(
            max_seq_len + self.num_query_per_req, self.max_model_len
        )
        # The block's slots are the lookahead slots of the target's own cache,
        # so the next verification overwrites the KV drafted here.
        for group_id in self.kv_group_ids:
            # Pages of a group can be split into kernel blocks that sit a fixed
            # stride apart (as in DFlashSpeculator).
            block_stride = self.block_tables.block_sizes[group_id]
            group = self.attn_groups[group_id][0]
            if group.kernel_block_stride:
                assert group.kernel_block_size is not None
                block_stride = group.kernel_block_stride * group.kernel_block_size
            prepare_dflash_inputs(
                self.input_buffers,
                self.block_tables.slot_mappings[group_id],
                self._unused_context_positions,
                self._unused_context_slots,
                self.sample_indices,
                self.sample_pos,
                self.sample_idx_mapping,
                self.temperature,
                self.seeds,
                input_batch,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                self.block_tables.input_block_tables[group_id],
                self.block_tables.block_sizes[group_id],
                block_stride,
                self.block_tables.cp_rank,
                self.dcp_size,
                self.block_tables.cp_interleave,
                self.mask_token_id,
                self.num_query_per_req,
                self.num_speculative_steps,
                self.max_num_reqs,
                self.max_num_tokens,
                self.max_model_len,
            )

        # Every block has num_query_per_req rows, so a full graph fits.
        batch_desc, _ = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_query_tokens,
            uniform_token_count=self.num_query_per_req,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            need_eager=is_profile,
            parallel_config=self.vllm_config.parallel_config,
        )
        num_tokens_padded = batch_desc.num_tokens

        self._prepare_inputs_embeds(
            num_reqs,
            num_tokens_padded,
            input_batch,
            last_hidden_states,
            num_rejected,
            target_logits,
        )
        draft_attn_metadata = self._build_uniform_attn_metadata(
            num_reqs=num_reqs,
            batch_desc=batch_desc,
            num_query_per_req=self.num_query_per_req,
            seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
            step=self.num_query_per_req,
            causal=False,
            model_specific_attn_metadata=self._recurrent_attn_metadata(
                input_batch, num_reqs, batch_desc.num_reqs or num_reqs
            ),
        )

        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            # The graph reads the builders' persistent buffers refreshed above.
            assert self.cudagraph_manager is not None
            self.cudagraph_manager.run_fullgraph(batch_desc)
        else:
            self._generate_draft(
                num_reqs,
                num_tokens_padded,
                draft_attn_metadata,
                build_slot_mappings_by_layer(
                    self.block_tables.slot_mappings[:, :num_tokens_padded],
                    self.kv_cache_config,
                ),
                batch_desc.cg_mode,
            )
        return self.draft_tokens[:num_reqs]
