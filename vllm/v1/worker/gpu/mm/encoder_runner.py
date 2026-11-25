# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
import time
from collections.abc import Collection, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import SupportsMultiModal, supports_realtime
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.inputs import MultiModalKwargsItem
from vllm.multimodal.utils import (
    get_mm_features_in_window,
    group_and_batch_mm_kwargs,
    set_mm_embedding_modality,
)
from vllm.utils.mem_utils import format_gib
from vllm.utils.torch_utils import PIN_MEMORY, async_tensor_h2d
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.utils import (
    EncoderTimingStats,
    reserve_encoder_cache_residency,
    sanity_check_mm_encoder_outputs,
)

if TYPE_CHECKING:
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

logger = init_logger(__name__)


class EncoderRunner:
    def __init__(
        self,
        model: SupportsMultiModal,
        max_num_tokens: int,
        hidden_size: int,
        encoder_cache: EncoderCache,
        dtype: torch.dtype,
        device: torch.device,
        cudagraph_manager: "EncoderCudaGraphManager | None" = None,
        enable_timing: bool = False,
    ):
        self.model = model
        self.max_num_tokens = max_num_tokens
        self.hidden_size = hidden_size
        self.encoder_cache = encoder_cache
        self.dtype = dtype
        self.device = device
        self.is_realtime = supports_realtime(model)
        self.cudagraph_manager = cudagraph_manager
        self.enable_timing = enable_timing
        self.encoder_timing_registry: dict[str, EncoderTimingStats] = {}
        self._timing_lock = threading.Lock()

        self.inputs_embeds = torch.zeros(
            max_num_tokens, hidden_size, dtype=dtype, device=device
        )

    def has_cudagraph(self) -> bool:
        return self.cudagraph_manager is not None

    @torch.inference_mode()
    def capture(self) -> None:
        manager = self.cudagraph_manager
        assert manager is not None

        from vllm.distributed.parallel_state import graph_capture
        from vllm.platforms import current_platform

        with graph_capture(device=self.device):
            manager.capture(graph_pool=current_platform.graph_pool_handle())
            torch.accelerator.synchronize()

    def clear(self) -> None:
        if self.cudagraph_manager is not None:
            self.cudagraph_manager.clear()

    def prepare_mm_inputs(
        self, scheduled_encoder_inputs: dict[str, list[int]]
    ) -> tuple[list[str], list[tuple[str, MultiModalKwargsItem]]]:
        mm_hashes: list[str] = []
        mm_kwargs: list[tuple[str, MultiModalKwargsItem]] = []
        for req_id, encoder_input_ids in scheduled_encoder_inputs.items():
            mm_features = self.encoder_cache.mm_features[req_id]
            for mm_input_id in encoder_input_ids:
                mm_feature = mm_features[mm_input_id]
                if mm_feature.data is None:
                    continue
                if mm_feature.identifier in self.encoder_cache.encoder_outputs:
                    continue
                if mm_feature.modality == "prompt_embeds":
                    # Passthrough modality: the tensor is already in the
                    # model's embedding space, so no encoder runs. Cache it
                    # directly so gather_mm_embeddings splices it via the
                    # standard is_mm_embed path.
                    embeds = mm_feature.data["embedding"].data
                    assert isinstance(embeds, torch.Tensor)
                    self.encoder_cache.encoder_outputs[mm_feature.identifier] = (
                        async_tensor_h2d(embeds, device=self.device)
                    )
                    continue
                mm_hashes.append(mm_feature.identifier)
                mm_kwargs.append((mm_feature.modality, mm_feature.data))

        return mm_hashes, mm_kwargs

    @torch.inference_mode()
    def profile_encoder_cache(
        self,
        dummy_mm_inputs: list[tuple[str, MultiModalKwargsItem]],
        budget: MultiModalBudget,
    ) -> None:
        """Profile multimodal encoder and temporary encoder cache memory."""
        if (encoder_budget := budget.get_encoder_budget()) <= 0:
            return

        if not budget.mm_max_toks_per_item:
            logger.info(
                "Skipping encoder profiling for embedding-only mode "
                "(all modality limits=0 with enable_mm_embeds=True).",
            )
            return

        assert dummy_mm_inputs, "Dummy inputs should be generated for encoder profiling"
        dummy_modality = dummy_mm_inputs[0][0]
        max_mm_items_per_batch = len(dummy_mm_inputs)

        logger.info_once(
            "Encoder cache will be initialized with a budget of %s tokens, "
            "and profiled with %s %s items of the maximum feature size.",
            encoder_budget,
            max_mm_items_per_batch,
            dummy_modality,
        )

        if single_input := budget.get_dummy_encoder_profile_single_input(
            dummy_mm_inputs
        ):
            logger.info_once(
                "Encoder profiling also runs one %s item that fills the budget "
                "of %s tokens.",
                dummy_modality,
                encoder_budget,
            )
            self.execute_mm_encoder(single_input)

        for modality_inputs in budget.get_dummy_encoder_profile_modality_inputs(
            dummy_mm_inputs
        ):
            logger.info_once(
                "Encoder profiling also runs %s %s items.",
                len(modality_inputs),
                modality_inputs[0][0],
            )
            self.execute_mm_encoder(modality_inputs)

        dummy_encoder_outputs = self.execute_mm_encoder(dummy_mm_inputs)

        sanity_check_mm_encoder_outputs(
            dummy_encoder_outputs,
            expected_num_items=max_mm_items_per_batch,
        )
        self.encoder_cache.encoder_outputs.update(
            (f"tmp_{i}", output) for i, output in enumerate(dummy_encoder_outputs)
        )
        cache_bytes = reserve_encoder_cache_residency(
            self.encoder_cache.encoder_outputs,
            dummy_encoder_outputs,
            budget.encoder_cache_size,
        )
        logger.info_once(
            "Encoder cache can hold %s tokens of %s embeddings across requests "
            "(%s GiB, taken from the KV cache).",
            budget.encoder_cache_size,
            dummy_modality,
            format_gib(cache_bytes),
        )

    @torch.inference_mode()
    def execute_mm_encoder(
        self, mm_kwargs: list[tuple[str, MultiModalKwargsItem]]
    ) -> list[torch.Tensor]:
        # Stable-sort items by modality so each modality is encoded in as few
        # batches as possible. The returned outputs are restored to input order.
        order = sorted(range(len(mm_kwargs)), key=lambda i: mm_kwargs[i][0])
        encoder_outputs: list[torch.Tensor] = []
        for modality, num_items, mm_kwargs_batch in group_and_batch_mm_kwargs(
            [mm_kwargs[i] for i in order], device=self.device, pin_memory=PIN_MEMORY
        ):
            # Bucket by true length BEFORE the cudagraph decision, at the
            # fbank/feature stage. Each rung is a fixed-shape sub-batch, so
            # bucketing and CUDA graphs are complementary: a rung's fixed shape
            # matches one captured graph, and each rung picks graph or eager on
            # its own.
            batch_outputs: list[torch.Tensor | None] = [None] * num_items
            for indices, rung_kwargs in self._bucket_mm_batch(
                mm_kwargs_batch, num_items
            ):
                cg_manager = self.cudagraph_manager
                cudagraph_output = (
                    cg_manager.execute(rung_kwargs)
                    if cg_manager is not None
                    and cg_manager.is_captured()
                    and cg_manager.supports_batch(modality, rung_kwargs)
                    else None
                )
                rung_outputs = (
                    cudagraph_output
                    if cudagraph_output is not None
                    else self.model.embed_multimodal(**rung_kwargs)
                )
                sanity_check_mm_encoder_outputs(
                    rung_outputs, expected_num_items=len(indices)
                )
                for position, output in zip(indices, rung_outputs):
                    batch_outputs[position] = output
            encoder_outputs.extend(batch_outputs)
        return [encoder_outputs[i] for i in np.argsort(order)]

    def _bucket_mm_batch(
        self, mm_kwargs_batch: Mapping[str, torch.Tensor], num_items: int
    ) -> list[tuple[list[int], Mapping[str, torch.Tensor]]]:
        """Split a batch into rungs when the model declares bucketing, else one.

        Args:
            mm_kwargs_batch: The batched encoder kwargs.
            num_items: Number of items in the batch.

        Returns:
            `(indices, rung_kwargs)` pairs covering every batch row exactly once.

        """
        bucketer = getattr(self.model, "_encoder_bucketing", None)
        if bucketer is None:
            return [(list(range(num_items)), mm_kwargs_batch)]
        return bucketer.bucket(mm_kwargs_batch, num_items)

    @contextmanager
    def timed_encoder_operation(self, request_ids: Collection[str]):
        if not (self.enable_timing and request_ids):
            yield
            return

        torch.accelerator.synchronize()
        start_time = time.perf_counter()
        try:
            yield
        finally:
            torch.accelerator.synchronize()
            per_request_time = (time.perf_counter() - start_time) / len(request_ids)
            with self._timing_lock:
                for req_id in request_ids:
                    stats = self.encoder_timing_registry.setdefault(
                        req_id, EncoderTimingStats()
                    )
                    stats.encoder_forward_secs += per_request_time
                    stats.num_encoder_calls += 1

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        with self._timing_lock:
            stats = {
                req_id: stats_obj.to_dict()
                for req_id, stats_obj in self.encoder_timing_registry.items()
            }
            self.encoder_timing_registry.clear()
            return stats

    def gather_mm_embeddings(
        self,
        req_ids: list[str],
        total_num_scheduled_tokens: int,
        num_scheduled_tokens: np.ndarray,
        query_start_loc: np.ndarray,
        prefill_lens: np.ndarray,
        num_computed_tokens: np.ndarray,
        draft_lookahead: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        if draft_lookahead:
            num_computed_tokens = num_computed_tokens + draft_lookahead

        is_mm_embed = torch.zeros(
            total_num_scheduled_tokens,
            dtype=torch.bool,
            device="cpu",
            pin_memory=PIN_MEMORY,
        )

        # Whether to gather media embeddings this step.
        exclude_embeddings: list[bool] | None = None
        if not self.is_realtime:
            # Non-realtime models only have media embeddings within the prompt.
            is_decode = num_computed_tokens >= prefill_lens
            if is_decode.all():
                # All decode requests, so no need to gather any embeddings.
                return [], is_mm_embed
            exclude_embeddings = is_decode.tolist()

        query_start = num_computed_tokens.tolist()
        query_end = (num_computed_tokens + num_scheduled_tokens).tolist()

        mm_embeds: list[torch.Tensor] = []
        for i, req_id in enumerate(req_ids):
            if exclude_embeddings is not None and exclude_embeddings[i]:
                continue

            cur_query_start = query_start[i]
            cur_query_end = query_end[i]
            # An idle PCP rank can retain a request with no local tokens.
            if cur_query_start == cur_query_end:
                continue

            mm_features = self.encoder_cache.mm_features[req_id]
            lo, hi = get_mm_features_in_window(
                mm_features, start=cur_query_start, end=cur_query_end
            )
            for idx in range(lo, hi):
                mm_feature = mm_features[idx]
                pos_info = mm_feature.mm_position
                start_pos = pos_info.offset
                num_encoder_tokens = pos_info.length

                start_idx = max(cur_query_start - start_pos, 0)
                end_idx = min(cur_query_end - start_pos, num_encoder_tokens)
                assert start_idx < end_idx
                curr_embeds_start, curr_embeds_end = (
                    pos_info.get_embeds_indices_in_range(start_idx, end_idx)
                )
                # If there are no embeddings in the current range, we skip
                # gathering the embeddings.
                if curr_embeds_start == curr_embeds_end:
                    continue

                mm_hash = mm_feature.identifier
                encoder_output = self.encoder_cache.encoder_outputs.get(mm_hash, None)
                if encoder_output is None:
                    # A feature starting at/after the processed boundary is only
                    # reached via the drafter's +1 look-ahead and might not be
                    # encoded yet; fall back to the token embedding for drafting.
                    if start_pos + draft_lookahead >= cur_query_end:
                        continue
                    raise RuntimeError(f"Encoder cache miss for {mm_hash}.")

                if (is_embed := pos_info.is_embed) is not None:
                    is_embed = is_embed[start_idx:end_idx]
                    mm_embeds_item = encoder_output[curr_embeds_start:curr_embeds_end]
                else:
                    mm_embeds_item = encoder_output[start_idx:end_idx]

                req_start_pos = int(query_start_loc[i]) + start_pos - cur_query_start
                # Attach modality and placement for the Omni interleaved merge.
                set_mm_embedding_modality(
                    mm_embeds_item,
                    mm_feature.modality,
                    (req_start_pos + start_idx, req_start_pos + end_idx, is_embed),
                )
                is_mm_embed[req_start_pos + start_idx : req_start_pos + end_idx] |= (
                    True if is_embed is None else is_embed
                )
                mm_embeds.append(mm_embeds_item)

        return mm_embeds, is_mm_embed

    @torch.inference_mode()
    def get_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        mm_embeds: list[torch.Tensor],
        is_mm_embed: torch.Tensor,
    ) -> torch.Tensor:
        x = self.model.embed_input_ids(
            input_ids, multimodal_embeddings=mm_embeds, is_multimodal=is_mm_embed
        )
        # Copy to the pre-allocated buffer for CUDA graphs.
        self.inputs_embeds[: x.shape[0]] = x
        return self.inputs_embeds
