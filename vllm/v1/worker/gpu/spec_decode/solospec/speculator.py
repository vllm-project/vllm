# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SoloSpec: the target model drafts for itself through a LoRA adapter.

`K` is `num_speculative_tokens`. The *pending token* of a request is the last
token that the sampler produced; it has no KV yet. One decode step:

1. Verification runs the target on the pending token and the `K` drafts and
   commits the accepted tokens, as with any drafter.
2. The *draft pass* (`propose`) runs the target's own layers, with the adapter
   applied, once over a *draft block* for each request: `1 + K` rows at
   positions `n .. n + K`, where `n` is the position of the new pending token.
   Row 0 is the pending token. Draft row `r >= 1` is a *carry row* if the last
   verification predicted position `n + r` (see Carry), else a *mask row*,
   whose input is the embedding of `mask_token_id`. Attention is non-causal:
   each row sees the committed context and every row of its block.
3. The sampler draws draft `r` from the output of row `r`, unless a draft
   head picks the drafts of the block (`_draft_from_rows`).

The draft pass leaves the *committed state*, the KV and recurrent state of
the accepted tokens, as it was:
- KV: the rows write into the slots of positions `n .. n + K`, the lookahead
  slots that the scheduler reserves (`num_lookahead_tokens`). The next
  verification runs the same positions and overwrites all of them, so no
  draft KV is ever committed. The slots below `n` are only read.
- Recurrent layers run a *read-only pass*: each request starts from its
  committed state and the layer stores none (`read_only_metadata`).

Carry (`carry.py`): verification also scores the drafts after the first
rejection. If row `j` of the verification produced the pending token, its row
`j + r` predicts position `n + r`. Draft row `r` then starts from the
probability-weighted embedding of that row's top-k tokens, without the mask
token. The model state's `solospec` add-on takes the top k of each logits row
when it computes the logits (`compute_sample_logits`), before the sampler's
token masks or a grammar change them.

The target builds the draft pass (`interface.py`). When the speculative method
is SoloSpec, the model builds layers that can run it: Mamba mixers with a
read-only pass, and an attention backend for draft blocks. Its
`build_solospec_draft` returns the draft model, which adds the adapter's
low-rank products in its own forward and can leave out decoder blocks
(`skip_layers`). Nothing in the target changes at run time. The Nemotron-H
draft pass is in `vllm/models/nemotron_h/`.

The draft model is compiled apart from the target's graph (`DraftForward`).
Every block has `1 + K` rows, so the draft pass and its sampling replay one
FULL CUDA graph per batch size (`cudagraph.py`). The block's inputs and
attention metadata go to persistent buffers before the replay.
"""

from collections.abc import Callable
from functools import partial
from typing import Any

import torch
import torch.nn as nn

from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.compilation.wrapper import remove_bytecode_hooks
from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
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
from vllm.v1.worker.gpu.spec_decode.solospec.carry import SoloSpecCarry, blend_carry
from vllm.v1.worker.gpu.spec_decode.solospec.config import (
    SoloSpecSpeculatorConfig,
    unmet_correlator_requirements,
    unmet_requirements,
)
from vllm.v1.worker.gpu.spec_decode.solospec.correlator import CorrelatorHead
from vllm.v1.worker.gpu.spec_decode.solospec.cudagraph import (
    SoloSpecCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.solospec.interface import (
    SoloSpecDraft,
    SupportsSoloSpec,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)

# A draft head writes the drafts of a block to `draft_tokens` from the hidden
# states of its draft rows, `[num_reqs * num_speculative_steps, hidden_size]`,
# and the number of requests, in place of sampling each row on its own.
DraftHead = Callable[[torch.Tensor, int], None]


class DraftHeadSlot:
    """The draft head of SoloSpec, if it has one. There is one slot."""

    def __init__(self) -> None:
        self.head: DraftHead | None = None

    def fill(self, head: DraftHead) -> None:
        """Puts `head` in the slot. Refuses a second draft head."""
        if self.head is not None:
            raise ValueError(
                "SoloSpec takes one draft head: a correlator or a tree head"
            )
        self.head = head


@support_torch_compile(dynamic_arg_dims={"positions": -1, "inputs_embeds": 0})
class DraftForward(nn.Module):
    """The draft model over a draft block, compiled apart from the target's
    graph."""

    def __init__(
        self, model: nn.Module, *, vllm_config: VllmConfig, prefix: str = ""
    ) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, positions: torch.Tensor, inputs_embeds: torch.Tensor
    ) -> torch.Tensor:
        """The last hidden states of the block rows, from embeddings only."""
        return self.model(
            input_ids=None, positions=positions, inputs_embeds=inputs_embeds
        )


class SoloSpecSpeculator(DraftModelSpeculator):
    """Drafts a block of tokens with the target model itself (see the module
    docstring)."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        config = vllm_config.speculative_config.speculator_config  # type: ignore[union-attr]
        assert isinstance(config, SoloSpecSpeculatorConfig)
        self.adapter_dir = config.adapter_dir
        self.settings = config.settings
        correlator_dir = config.correlator_dir
        unmet = unmet_requirements(vllm_config, self.settings)
        if correlator_dir is not None:
            unmet += unmet_correlator_requirements(
                correlator_dir,
                vllm_config.model_config.get_hidden_size(),
                config.num_speculative_tokens,
            )
        if unmet:
            raise ValueError(
                f"SoloSpec requires {'; '.join(unmet)}. Adapter: {self.adapter_dir}."
            )
        if ignored := sorted(self.settings.model_extra or {}):
            logger.warning(
                "SoloSpec ignores %s in the adapter's settings: they configure "
                "draft paths that SoloSpec does not have. MoE layers route each "
                "draft row as the target routes a token.",
                ignored,
            )
        super().__init__(vllm_config, device)
        self.mask_token_id = self.settings.mask_token_id
        self.draft: SoloSpecDraft | None = None
        self.carry: SoloSpecCarry | None = None
        self.draft_head_slot = DraftHeadSlot()
        self.correlator: CorrelatorHead | None = None
        if correlator_dir is not None:
            self.correlator = CorrelatorHead(
                correlator_dir,
                num_steps=self.num_speculative_steps,
                max_num_reqs=self.max_num_reqs,
                hidden_size=self.hidden_size,
                dtype=self.dtype,
                device=device,
            )
            self.draft_head_slot.fill(self._draft_with_correlator)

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
        # The model state's count of committed tokens of each request, which
        # places its committed recurrent state (set in set_attn).
        self.num_accepted_tokens: torch.Tensor | None = None
        # Whether the draft graph has run at its full size (see _dummy_draft).
        self._ran_full_size = False
        self.cudagraph_manager: SoloSpecCudaGraphManager | None = None

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        """Builds the target's draft pass and compiles its draft model.
        Returns the target: there is no separate draft checkpoint."""
        # The target's own entry point, which applies any scaling it has.
        self.embed_tokens = target_model.embed_input_ids
        if not isinstance(target_model, SupportsSoloSpec):
            raise ValueError(
                f"SoloSpec cannot draft with {type(target_model).__name__}: it has "
                "no SoloSpec draft pass (build_solospec_draft)."
            )
        self.target_layer_names = set(target_attn_layer_names)
        allocated = torch.accelerator.memory_allocated(self.device)
        self.draft = target_model.build_solospec_draft(
            self.adapter_dir, self.settings.skip_layers
        )
        self.draft_forward: Callable[..., torch.Tensor]
        if has_compiled_submodule(target_model):
            with set_model_tag("solospec_draft"):
                self.draft_forward = DraftForward(
                    self.draft.model, vllm_config=self.vllm_config
                )
        else:
            # A target that runs eagerly is not written for torch.compile, so
            # its draft pass runs eagerly too.
            self.draft_forward = partial(self.draft.model, input_ids=None)
        if self.correlator is not None:
            self.correlator.load(self.vllm_config)
        logger.info(
            "SoloSpec draft pass with the adapter in %s: it allocated %.3f GB.",
            self.adapter_dir,
            (torch.accelerator.memory_allocated(self.device) - allocated) / 1e9,
        )
        return target_model

    def load_model(self, target_model: nn.Module) -> None:
        """Loads as other drafters do, without multimodal inputs: the block is
        built from token embeddings only."""
        super().load_model(target_model)
        self.supports_mm_inputs = False

    def shutdown(self) -> None:
        """Drops the references to the target's layers. The compiled draft
        forward is not in the target's module tree, and its bytecode hook would
        keep it and the target alive."""
        draft_forward = getattr(self, "draft_forward", None)
        if isinstance(draft_forward, nn.Module):
            remove_bytecode_hooks(draft_forward)
        if self.correlator is not None and self.correlator.head is not None:
            remove_bytecode_hooks(self.correlator.head)
        self.draft = None
        self.correlator = None
        # A draft head can refer back to the speculator.
        self.draft_head_slot = DraftHeadSlot()
        super().shutdown()

    @property
    def attn_layer_names(self) -> set[str]:
        """All layers of the target: the draft pass runs each of them."""
        return self.target_layer_names

    @property
    def attn_vllm_config(self) -> VllmConfig:
        """The target's config with non-causal attention, so that each block
        row sees its whole block."""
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
        """Builds the draft pass's metadata builders for the target's KV cache
        groups, and takes the carry and the committed token counts from the
        model state."""
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )
        if self.settings.carry_top_k > 0:
            self.carry = getattr(model_state, "solospec", None)
            if self.carry is None:
                raise ValueError(
                    "SoloSpec carries the verifier's predictions through the model "
                    f"state's solospec add-on, which {type(model_state).__name__} "
                    "lacks."
                )
        self.kv_group_ids = []
        has_recurrent_layers = False
        for group_id, groups in enumerate(self.attn_groups):
            if any(isinstance(group.kv_cache_spec, MambaSpec) for group in groups):
                has_recurrent_layers = True
            elif groups:
                self.kv_group_ids.append(group_id)
        if not self.kv_group_ids:
            raise ValueError("SoloSpec needs a target with attention layers.")
        if has_recurrent_layers:
            self.num_accepted_tokens = getattr(
                model_state, "num_accepted_tokens_gpu", None
            )
            if self.num_accepted_tokens is None:
                raise ValueError(
                    "SoloSpec reads where each request's committed recurrent "
                    "state is from the model state's num_accepted_tokens_gpu, "
                    f"which {type(model_state).__name__} lacks."
                )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        """The draft pass runs in a FULL CUDA graph whenever the target uses
        CUDA graphs. Refuses a decode mode or a backend without FULL graphs."""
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
        """Captures the draft pass for each batch size, after one pass at the
        largest size (see `_dummy_draft`)."""
        logger.info("Capturing model for SoloSpec speculator...")
        # Padded sample rows must not reach a live request during capture.
        self.sample_indices.zero_()
        self.sample_pos.zero_()
        self.sample_idx_mapping.fill_(-1)
        if not self._ran_full_size:
            self._dummy_draft()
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
        """The target's logits without the mask token, which is never a
        draft."""
        logits = self.model.compute_logits(hidden_states)
        logits[:, self.mask_token_id] = float("-inf")
        return logits

    def supports_batch_sharded_draft_logits(self) -> bool:
        """True: every write of the draft logits goes through `sample_draft` or
        the draft head, which map the rows (`DraftLogitsCache.row_mapping`)."""
        return True

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        """With a correlator, FP32 with -inf outside the candidates, as for
        LiLiCorr: its sampler writes the scores of the candidates only."""
        if self.correlator is not None:
            return torch.float32, -float("inf")
        return super().draft_logits_spec(vllm_config)

    def _prepare_inputs_embeds(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
    ) -> None:
        """The block's input: the pending token, then for each draft position
        the distribution the verifier predicted for it, or the mask token."""
        embeds = self.inputs_embeds[:num_tokens_padded]
        embeds.copy_(
            self.embed_tokens(self.input_buffers.input_ids[:num_tokens_padded])
        )
        if self.carry is None:
            return
        # Request i's logits rows end at cu_num_logits[i + 1].
        token_ids, probs, is_carry = self.carry.block_rows(
            input_batch.cu_num_logits[1 : num_reqs + 1], num_rejected[:num_reqs]
        )
        blend_carry(
            embeds[: num_reqs * self.num_query_per_req].view(
                num_reqs, self.num_query_per_req, -1
            ),
            self.embed_tokens,
            token_ids,
            probs,
            is_carry,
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
        return MambaHybridAttnMetadata(
            is_prefilling=self.draft_is_prefilling,
            num_accepted_tokens=num_accepted_tokens,
        )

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
        """Runs the draft pass over the prepared blocks and samples draft `r`
        of each request from block row `r` into `draft_tokens`. The CUDA graph
        captures this function."""
        assert self.draft is not None
        if attn_metadata is not None:
            attn_metadata = self.draft.read_only_metadata(attn_metadata)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens_padded,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            slot_mapping=slot_mappings,
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens_padded),
            is_padding=self.input_buffers.is_padding[:num_tokens_padded],
        ):
            hidden_states = self.draft_forward(
                positions=self.input_buffers.positions[:num_tokens_padded],
                inputs_embeds=self.inputs_embeds[:num_tokens_padded],
            )
        num_sample = num_reqs * self.num_speculative_steps
        self._draft_from_rows(hidden_states[self.sample_indices[:num_sample]], num_reqs)

    def _draft_from_rows(self, hidden_rows: torch.Tensor, num_reqs: int) -> None:
        """Writes the drafts of each request to `draft_tokens` from the hidden
        states of its draft rows, `[num_reqs * num_speculative_steps,
        hidden_size]`: the draft head's pick, or else the argmax or a sample of
        each row's logits."""
        if (head := self.draft_head_slot.head) is not None:
            head(hidden_rows, num_reqs)
            return
        num_sample = num_reqs * self.num_speculative_steps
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

    def _draft_with_correlator(self, hidden_rows: torch.Tensor, num_reqs: int) -> None:
        """The correlator as the draft head: it picks the drafts among the
        top-k candidates of the draft rows' logits."""
        assert self.correlator is not None
        candidates = self.correlator.candidates(
            self.compute_draft_logits(hidden_rows, 0)
        )
        self.correlator.draft(
            hidden_rows,
            *candidates,
            num_reqs,
            self.embed_tokens,
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            self.seeds,
            self.draft_tokens,
            self.draft_logits,
            self.use_fp64_gumbel,
        )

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
        """Builds the draft block of each request and runs the draft pass on
        it. Returns the drafts, `[num_reqs, num_speculative_tokens]`."""
        num_reqs = input_batch.num_reqs
        num_query_tokens = num_reqs * self.num_query_per_req

        if dummy_run and skip_attn_for_dummy_run:
            # Memory profiling runs before the block tables exist.
            self._dummy_draft(num_reqs)
            return self.draft_tokens[:num_reqs]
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
            num_reqs, num_tokens_padded, input_batch, num_rejected
        )
        if self.correlator is not None:
            self.correlator.prepare_anchor(
                last_hidden_states, input_batch.query_start_loc, num_rejected, num_reqs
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
