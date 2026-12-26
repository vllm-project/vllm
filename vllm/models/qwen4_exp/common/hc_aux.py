# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp auxiliary hidden-state placement for pipeline parallelism."""

from bisect import bisect_left

import torch

from vllm.distributed.parallel_state import (
    get_pp_group,
    model_parallel_is_initialized,
)
from vllm.model_executor.models.interfaces import EagleModelMixin
from vllm.models.common.ops.sequence_parallel import sp_all_gather_packed


class Qwen4ExpAuxHiddenStateMixin(EagleModelMixin):
    _aux_hidden_state_source: str = "hc_mean"

    def _cache_aux_pp_layout(self) -> None:
        super()._cache_aux_pp_layout()
        if (
            self._aux_hidden_state_source == "hc_mix"
            and model_parallel_is_initialized()
            and not get_pp_group().is_first_rank
        ):
            # At a stage boundary hc_mix is the next layer's attention input.
            self._aux_slot_base_cached = bisect_left(
                self.aux_hidden_state_layers, self.start_layer
            )

    def aux_hidden_state_slot_keys(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if self._aux_hidden_state_source != "hc_mix":
            return super().aux_hidden_state_slot_keys()
        pp = get_pp_group()
        if pp.world_size < 2:
            return (), ()
        base = self._aux_slot_base_cached
        end = (
            base
            if pp.is_last_rank
            else bisect_left(self.aux_hidden_state_layers, self.end_layer)
        )
        key = self.AUX_HIDDEN_STATE_KEY
        return (
            tuple(f"{key}{i}" for i in range(base)),
            tuple(f"{key}{i}" for i in range(base, end)),
        )

    def _pack_hc_aux_for_pp(
        self,
        aux_hidden_states: list[torch.Tensor],
        num_tokens: int,
        sequence_parallel: bool,
    ) -> dict[str, torch.Tensor]:
        if sequence_parallel and aux_hidden_states:
            aux_hidden_states = sp_all_gather_packed(aux_hidden_states, num_tokens)
            aux_hidden_states = [state.contiguous() for state in aux_hidden_states]
        return self.pack_local_aux_hidden_states(aux_hidden_states)
