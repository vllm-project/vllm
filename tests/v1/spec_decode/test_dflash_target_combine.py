# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A target that applies the draft's aux hidden state combine itself
(`SupportsDraftCombine` + `SupportsCombineOnTarget`): the DFlash speculator binds
it at load and stores the same context features as when it combines them."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.models.interfaces import (
    SupportsCombineOnTarget,
    SupportsDraftCombine,
)
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

HIDDEN, LAYERS, TOKENS = 8, 3, 6


class _Draft(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(HIDDEN * LAYERS, HIDDEN, bias=False)
        self.rows_replicated: list[bool] = []

    def combine_hidden_states(
        self, hidden_states: torch.Tensor, rows_replicated: bool = True
    ) -> torch.Tensor:
        self.rows_replicated.append(rows_replicated)
        return self.fc(hidden_states)


class _CombiningDraft(_Draft, SupportsCombineOnTarget):
    pass


class _Target(nn.Module, SupportsDraftCombine):
    """Returns its aux hidden states, combined when a draft combine is bound."""

    def __init__(self) -> None:
        super().__init__()
        self.combine = None

    def set_draft_combine(self, combine) -> None:
        self.combine = combine

    def forward(self, aux: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.combine is None:
            return aux
        return [self.combine(torch.cat(aux, dim=-1), rows_replicated=True)]


def _speculator(draft: nn.Module, pp: int) -> DFlashSpeculator:
    spec = DFlashSpeculator.__new__(DFlashSpeculator)
    spec.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp)
    )
    spec.model = draft
    spec.dtype = torch.float32
    spec._aux_staging = torch.zeros(TOKENS, HIDDEN * LAYERS)
    spec._aux_combined_by_target = False
    spec.hidden_states = torch.zeros(TOKENS, HIDDEN)
    return spec


@pytest.mark.parametrize(
    "draft_cls, pp, bound",
    [(_CombiningDraft, 1, True), (_CombiningDraft, 2, False), (_Draft, 1, False)],
)
@torch.inference_mode()
def test_target_combine_stores_the_same_context_features(draft_cls, pp, bound):
    torch.manual_seed(0)
    draft, target = draft_cls(), _Target()
    aux = [torch.randn(TOKENS, HIDDEN) for _ in range(LAYERS)]
    expected = draft.fc(torch.cat(aux, dim=-1))

    spec = _speculator(draft, pp)
    spec._bind_target_combine(target)
    target_aux = target(aux)
    spec._store_hidden_states(TOKENS, torch.zeros(TOKENS, HIDDEN), target_aux)

    torch.testing.assert_close(spec.hidden_states, expected)
    # Bound: the target returns the combined features, once; else the raw aux
    # states, which the speculator combines.
    assert len(target_aux) == (1 if bound else LAYERS)
    assert draft.rows_replicated == [True]
