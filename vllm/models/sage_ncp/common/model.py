# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sage-NCP causal language model integrating dual-clock towers and state.

Purpose and Design
------------------
`SageNCPForCausalLM` sequences three compiled towers across two clocks:
1. `encoder` (8 layers, text clock, 1 state per token)
2. `predictor` (16 layers, concept clock, 1 state per `concept_stride` tokens)
3. `decoder` (8 layers, text clock, cross-attending to both published banks
   and injecting the current concept at every layer)

Uniform single-token decode batches share a single phase across all requests
(enforced by the scheduler), so a decode step closes a chunk either for the
entire batch or for none of it. Decode steps are captured as per-phase FULL
CUDA graphs (`_forward_decode`), while prefill and mixed prefill-decode steps
execute compiled tower subgraphs without outer graph replay (`_forward_mixed`).

Cross-chunk concept vectors and predictor banks are stored in engine-managed
Mamba-style pages via `NCPConceptStore` so prefix-cache hits and block
migrations preserve concept state automatically, while within-chunk partial
sums live in per-request `ConceptState` accumulator slots.

Public Classes
--------------
- `SageNCPForCausalLM(*, vllm_config, prefix="")`:
  - Interface:
    - `forward(input_ids, positions, intermediate_tensors=None,
      inputs_embeds=None) -> torch.Tensor`:
      Computes `[num_tokens, hidden_size]` final hidden states.
    - `compute_logits(hidden_states) -> torch.Tensor`: Projects hidden states
      through `lm_head` via `LogitsProcessor`.
    - `embed_input_ids(input_ids) -> torch.Tensor`: Token embedding lookup.
    - `load_weights(weights) -> set[str]`: Loads checkpoint shards, packs
      per-codebook prediction heads and GDN input projections, folds absorbed
      weights across submodules, and returns initialized parameter names.
    - `is_unused_checkpoint_weight(name) -> bool`: Identifies training-only
      auxiliary checkpoint tensors omitted from inference.
    - `get_mamba_state_dtype_from_config(vllm_config)`,
      `get_mamba_state_shape_from_config(vllm_config)`,
      `get_mamba_state_copy_funcs(mamba_types)`: Hybrid Mamba/concept-store
      cache state declarations for vLLM's unified block pool.

Usage
-----
::

    model = SageNCPForCausalLM(vllm_config=vllm_config, prefix="")
    model.load_weights(weights)
    hidden = model(input_ids, positions)
    logits = model.compute_logits(hidden)
"""

from collections.abc import Iterable
from typing import cast

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import IsHybrid
from vllm.model_executor.models.utils import maybe_prefix
from vllm.sequence import IntermediateTensors

from ..nvidia.concept_mla import NCPConceptMLAMetadata
from ..nvidia.concept_store import (
    CONCEPT_STATE,
    NCPConceptStore,
    concept_state_copy_funcs,
)
from ..nvidia.ops.route_kernels import concept_fusion
from .clock import closes
from .concept_state import ConceptState
from .heads import PackedConceptHeads
from .mudd import MuddRoutes, bank_width
from .tower import NCPDecoderTower, NCPEncoderTower, NCPPredictorTower


class SageNCPForCausalLM(nn.Module, IsHybrid):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.stride = config.concept_stride
        self.concept_stride = config.concept_stride
        self.gdn_key_width = config.linear_num_key_heads * config.linear_key_head_dim
        self.gdn_value_width = (
            config.linear_num_value_heads * config.linear_value_head_dim
        )

        self.mudd = MuddRoutes(config)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.encoder = NCPEncoderTower(
            config,
            vllm_config=vllm_config,
            num_layers=config.encoder_layers,
            tokens_per_state=1,
            num_cross_banks=0,
            injects_concept=False,
            self_routes=self.mudd.routes["encoder"],
            prefix=maybe_prefix(prefix, "encoder"),
        )
        self.predictor = NCPPredictorTower(
            config,
            vllm_config=vllm_config,
            num_layers=config.predictor_layers,
            tokens_per_state=self.stride,
            num_cross_banks=1,
            injects_concept=False,
            self_routes=self.mudd.routes["predictor"],
            prefix=maybe_prefix(prefix, "predictor"),
        )
        self.decoder = NCPDecoderTower(
            config,
            vllm_config=vllm_config,
            num_layers=config.decoder_layers,
            tokens_per_state=1,
            num_cross_banks=2,
            injects_concept=True,
            self_routes=self.mudd.routes["decoder"],
            prefix=maybe_prefix(prefix, "decoder"),
        )
        self.concept_heads = PackedConceptHeads(config)
        self.concept_layer_name = self.predictor.first_mla_layer_name()

        self.concept_store = NCPConceptStore(
            hidden=config.hidden_size,
            bank=bank_width(config.predictor_layers, config.cross_mudd_block_size),
            dtype=vllm_config.model_config.dtype,
            prefix=maybe_prefix(prefix, "concept_store.0"),
        )
        self.concepts = ConceptState(
            store=self.concept_store,
            stride=self.stride,
            num_sources=1
            + bank_width(config.encoder_layers, config.cross_mudd_block_size),
            hidden_size=config.hidden_size,
            max_requests=vllm_config.scheduler_config.max_num_seqs + 1,
            dtype=vllm_config.model_config.dtype,
            device=vllm_config.device_config.device,
        )

        self.fusion_encoder_norm = nn.RMSNorm(
            config.hidden_size, eps=config.concept_route_epsilon
        )
        self.fusion_repeated_norm = nn.RMSNorm(
            config.hidden_size, eps=config.concept_route_epsilon
        )
        self.fusion_alpha = nn.Parameter(torch.ones(()))

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    @staticmethod
    def _phase(context: ForwardContext) -> int | None:
        return context.concept_phase

    @staticmethod
    def _padding() -> torch.Tensor | None:
        return get_forward_context().is_padding

    def _step(self, context: ForwardContext) -> NCPConceptMLAMetadata | None:
        metadata = context.attn_metadata
        if not isinstance(metadata, dict):
            return None
        return cast(NCPConceptMLAMetadata, metadata[self.concept_layer_name])

    def _fuse_decoder_input(
        self, encoded: torch.Tensor, concept: torch.Tensor
    ) -> torch.Tensor:
        return concept_fusion(
            encoded,
            self.fusion_encoder_norm.weight,
            concept,
            self.fusion_repeated_norm.weight,
            self.fusion_alpha,
            self.config.concept_route_epsilon,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_copy_func(cls):
        # IsHybrid declares this for models with a single Mamba state type.
        # Sage-NCP mixes gated-delta-net state with the concept store, so the
        # engine must go through get_mamba_state_copy_funcs instead.
        raise NotImplementedError(
            "Sage-NCP has more than one Mamba state type; "
            "use get_mamba_state_copy_funcs(mamba_types)"
        )

    @classmethod
    def get_mamba_state_copy_funcs(cls, mamba_types):
        gdn = MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
        concept = concept_state_copy_funcs()
        return {
            mamba_type: (concept if mamba_type.name == CONCEPT_STATE else gdn)
            for mamba_type in mamba_types
        }

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, ...], ...]:
        config = vllm_config.model_config.hf_text_config
        speculative = vllm_config.speculative_config
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            vllm_config.parallel_config.tensor_parallel_size,
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
            config.linear_conv_kernel_dim,
            speculative.num_speculative_tokens if speculative else 0,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return name.removeprefix("model.") == "concept_vq_pred_norm.weight"

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        token_input = (
            inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        )
        context = get_forward_context()
        step = self._step(context)
        if step is None:
            return self._forward_mixed(token_input, positions, None)
        if step.pure_decode:
            phase = self._phase(context)
            if phase is None:
                phase = 0
            return self._forward_decode(token_input, positions, step, phase)
        return self._forward_mixed(token_input, positions, step)

    def _forward_mixed(
        self,
        token_input: torch.Tensor,
        positions: torch.Tensor,
        step: NCPConceptMLAMetadata | None,
    ) -> torch.Tensor:
        encoded, encoder_ends = self.encoder(token_input, positions)
        sources = torch.stack((encoded, token_input, *encoder_ends), dim=1)
        rows = self.concepts.pool(sources, positions, step)

        if rows.pooled.shape[0]:
            pooled_input = rows.pooled[:, 0].contiguous()
            concept_hidden, predictor_ends = self.predictor(
                pooled_input,
                rows.pooled_positions,
                rows.pooled[:, 1:],
            )
            concepts = self.concept_heads.concept(concept_hidden)
            banks = torch.stack((pooled_input, *predictor_ends), dim=1)
        else:
            concepts, banks = self.concepts.empty_rows()

        pages = self.concept_store.pages
        if step is not None:
            self.concepts.store(rows, concepts, banks, pages)
        concept, concept_bank = self.concepts.row_concepts(
            rows, concepts, banks, positions, pages, self._padding()
        )

        decoder_input = self._fuse_decoder_input(encoded, concept)
        decoded, _ = self.decoder(
            decoder_input,
            positions,
            sources[:, 1:],
            concept_bank,
            concept=concept,
        )
        return decoded

    def _forward_decode(
        self,
        token_input: torch.Tensor,
        positions: torch.Tensor,
        step: NCPConceptMLAMetadata,
        phase: int,
    ) -> torch.Tensor:
        rows = positions.numel()
        if step.layout is not None:
            live = len(step.layout.decoding)
            expected = live if closes(phase, self.stride) else 0
            if (
                not torch.compiler.is_compiling()
                and step.layout.offsets[-1] != expected
            ):
                raise ValueError(
                    f"decode step dispatched in phase {phase} of {self.stride} "
                    f"expects {expected} concept rows for {rows} positions, "
                    f"but metadata describes {step.layout.offsets[-1]} rows "
                    f"(metadata phase {step.layout.decode_phase})"
                )

        encoded, encoder_ends = self.encoder(token_input, positions)
        sources = torch.stack((encoded, token_input, *encoder_ends), dim=1)

        slots = step.request_slots[:rows]
        pages = self.concept_store.pages[:rows]
        pooled = self.concepts.accumulate(phase, sources, rows, slots)
        if pooled is not None:
            pooled_input = pooled[:, 0].contiguous()
            concept_hidden, predictor_ends = self.predictor(
                pooled_input,
                positions // self.stride,
                pooled[:, 1:],
            )
            self.concepts.write(
                self.concept_heads.concept(concept_hidden),
                torch.stack((pooled_input, *predictor_ends), dim=1),
                pages,
            )

        concept, concept_bank = self.concepts.read(
            rows, positions, pages, self._padding()
        )
        decoder_input = self._fuse_decoder_input(encoded, concept)
        decoded, _ = self.decoder(
            decoder_input,
            positions,
            sources[:, 1:],
            concept_bank,
            concept=concept,
        )
        return decoded

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        heads: dict[int, torch.Tensor] = {}
        head_biases: dict[int, torch.Tensor] = {}
        codebooks: dict[int, torch.Tensor] = {}
        filled: set[str] = set()

        for name, weight in weights:
            short = name.removeprefix("model.")
            if short == "concept_vq_pred_norm.weight":
                if weight.shape != (self.config.hidden_size,):
                    raise ValueError(f"unexpected shape for {name}: {weight.shape}")
                continue
            if short.startswith("prediction_heads."):
                index, kind = short.split(".")[1:3]
                (head_biases if kind == "bias" else heads)[int(index)] = weight
                continue
            if short.startswith("codebooks."):
                codebooks[int(short.split(".")[1])] = weight
                continue
            if short.endswith(".attention.out_norm.weight"):
                self._copy(
                    parameters,
                    filled,
                    short.replace(".out_norm.weight", ".norm.weight"),
                    weight,
                )
                continue
            if short.endswith(".attention.in_proj.weight"):
                base = short.removesuffix("in_proj.weight")
                gate_end = 2 * (self.gdn_key_width + self.gdn_value_width)
                self._copy(
                    parameters,
                    filled,
                    f"{base}in_proj_qkvz.weight",
                    weight[:gate_end],
                )
                self._copy(
                    parameters,
                    filled,
                    f"{base}in_proj_ba.weight",
                    weight[gate_end:],
                )
                continue
            self._copy(parameters, filled, short, weight)

        order = range(self.config.num_codebooks)
        self._copy(
            parameters,
            filled,
            "concept_heads.projection.weight",
            torch.cat([heads[i] for i in order]),
        )
        self._copy(
            parameters,
            filled,
            "concept_heads.projection.bias",
            torch.cat([head_biases[i] for i in order]),
        )
        self._copy(
            parameters,
            filled,
            "concept_heads.codebooks",
            torch.stack([codebooks[i] for i in order]),
        )
        for module in self.modules():
            fold = getattr(module, "fold_absorbed", None)
            if fold is not None:
                fold()
        return filled

    @staticmethod
    def _copy(
        parameters: dict[str, torch.nn.Parameter],
        filled: set[str],
        name: str,
        weight: torch.Tensor,
    ) -> None:
        parameter = parameters.get(name)
        if parameter is None:
            raise ValueError(f"unexpected checkpoint parameter: {name}")
        loader = getattr(parameter, "weight_loader", default_weight_loader)
        loader(parameter, weight)
        filled.add(name)
