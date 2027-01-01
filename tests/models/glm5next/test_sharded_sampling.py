# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5-Next must offer `compute_logits_local` for batch-sharded sampling.
`batch_sharded_sampling_enabled` gates the feature on
`hasattr(target_model, "compute_logits_local")`, so a served class without the
method turns `--enable-batch-sharded-sampling` into a silent no-op: the runner
logs that it is disabling the feature and samples the replicated logits
instead. Both GLM-5-Next entry points need the method, the text one must ask
the logits processor for the rank-local shard rather than the gathered logits,
and the multimodal wrapper must defer to the text model that owns the head.
See tests/v1/e2e/general/test_sharded_sampling.py for the multi-GPU check that
the local shards reassemble into the replicated logits.
"""

from types import SimpleNamespace

import torch

from vllm.models.glm5next.common import model as glm_model
from vllm.v1.worker.gpu.sample.batch_shard import batch_sharded_sampling_enabled

ENTRY_POINTS = (
    glm_model.Glm5NextForCausalLM,
    glm_model.Glm5NextForConditionalGeneration,
)


class _RecordingLogitsProcessor:
    """Stands in for `LogitsProcessor`, recording how it was asked for logits."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(
        self,
        lm_head,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
        skip_gather: bool = False,
    ) -> torch.Tensor:
        self.calls.append({"lm_head": lm_head, "skip_gather": skip_gather})
        return hidden_states


def test_the_feature_gate_accepts_both_entry_points() -> None:
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_batch_sharded_sampling=True)
    )
    for cls in ENTRY_POINTS:
        assert batch_sharded_sampling_enabled(vllm_config, cls), cls.__name__


def test_the_text_model_asks_for_the_rank_local_shard() -> None:
    processor = _RecordingLogitsProcessor()
    lm_head = object()
    hidden_states = torch.zeros(2, 4)

    logits = glm_model.Glm5NextForCausalLM.compute_logits_local(
        SimpleNamespace(logits_processor=processor, lm_head=lm_head),
        hidden_states,
    )

    assert logits is hidden_states
    assert processor.calls == [{"lm_head": lm_head, "skip_gather": True}]


def test_the_multimodal_wrapper_defers_to_its_language_model() -> None:
    hidden_states = torch.zeros(2, 4)
    shard = torch.zeros(2, 2)
    language_model = SimpleNamespace(
        compute_logits_local=lambda hs: shard if hs is hidden_states else None
    )

    logits = glm_model.Glm5NextForConditionalGeneration.compute_logits_local(
        SimpleNamespace(language_model=language_model),
        hidden_states,
    )

    assert logits is shard
