# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import DeviceConfig, SchedulerConfig, VllmConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget

from ..models.utils import build_model_context

pytestmark = pytest.mark.cpu_test

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


@pytest.mark.parametrize(
    ("image_limit", "max_num_seqs", "num_profile_items"),
    [
        ({"count": 1, "width": 540, "height": 960}, 256, 25),
        ({"count": 1, "width": 540, "height": 960}, 1, 1),
        (1, 256, 1),
    ],
)
def test_profile_items_follow_processed_dummy(
    image_limit: dict[str, int] | int, max_num_seqs: int, num_profile_items: int
):
    ctx = build_model_context(
        MODEL,
        model_config_kwargs={"max_model_len": 32768},
        limit_mm_per_prompt={"image": image_limit, "video": 0},
    )
    vllm_config = VllmConfig(
        model_config=ctx.model_config,
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=8192,
            max_num_seqs=max_num_seqs,
            max_model_len=32768,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    budget = MultiModalBudget(vllm_config, MULTIMODAL_REGISTRY, enable_cache=False)

    assert budget.mm_max_toks_per_item["image"] == 16384
    assert len(budget.get_dummy_encoder_profile_inputs()) == num_profile_items


def test_multimodal_budget_sorts_modality_order_deterministically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modality dicts must stay sorted regardless of set hash order."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import vllm.multimodal.encoder_budget as eb

    seen_mm_counts_keys: list[list[str]] = []

    def _fake_max_toks(_processor, *, cache=None, mm_counts=None):
        seen_mm_counts_keys.append(list((mm_counts or {}).keys()))
        # Deliberately return keys in reverse order to verify MultiModalBudget
        # builds its dicts from the sorted modality sequence.
        return {"video": 256, "image": 256, "audio": 128}

    monkeypatch.setattr(eb, "get_mm_max_toks_per_item", _fake_max_toks)
    monkeypatch.setattr(
        eb,
        "compute_mm_encoder_budget",
        lambda _sched, _toks: (8192, 8192),
    )

    processor = SimpleNamespace(
        info=SimpleNamespace(
            supported_mm_limits={"video": 2, "image": 4, "audio": 2},
            allowed_mm_limits={"video": 2, "image": 4, "audio": 2},
        )
    )
    mm_registry = MagicMock()
    mm_registry.create_processor.return_value = processor
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=8192,
            is_encoder_decoder=False,
            get_multimodal_config=lambda: None,
        ),
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=8192,
            max_num_seqs=16,
            max_model_len=8192,
            is_encoder_decoder=False,
        ),
    )

    budget = MultiModalBudget(vllm_config, mm_registry, enable_cache=False)

    expected_order = ["audio", "image", "video"]
    assert seen_mm_counts_keys == [expected_order]
    assert list(budget.mm_max_toks_per_item.keys()) == expected_order
    assert list(budget.mm_max_items_per_prompt.keys()) == expected_order
    assert list(budget.mm_max_items_per_batch.keys()) == expected_order


def test_item_budget_is_capped_at_max_model_len():
    ctx = build_model_context(
        MODEL,
        model_config_kwargs={"max_model_len": 4096},
        limit_mm_per_prompt={"image": 1, "video": 0},
    )
    vllm_config = VllmConfig(
        model_config=ctx.model_config,
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=2048,
            max_num_seqs=256,
            max_model_len=4096,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    budget = MultiModalBudget(vllm_config, MULTIMODAL_REGISTRY, enable_cache=False)

    assert budget.mm_max_toks_per_item["image"] == 4096
    assert budget.encoder_cache_size == 4096


def test_item_budget_is_not_capped_for_encoder_decoder():
    ctx = build_model_context(
        "openai/whisper-large-v3",
        limit_mm_per_prompt={"audio": 1},
    )
    model_config = ctx.model_config
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=2048,
            max_num_seqs=8,
            max_model_len=model_config.max_model_len,
            is_encoder_decoder=True,
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    budget = MultiModalBudget(vllm_config, MULTIMODAL_REGISTRY, enable_cache=False)

    assert budget.mm_max_toks_per_item["audio"] > model_config.max_model_len


@pytest.mark.parametrize("larger", ["audio", "image"])
def test_capped_modalities_are_ranked_by_uncapped_size(larger):
    budget = MultiModalBudget.__new__(MultiModalBudget)
    budget.mm_max_toks_per_item = {"audio": 4096, "image": 4096}
    budget._uncapped_mm_max_toks_per_item = {"audio": 5000, "image": 5000}
    budget._uncapped_mm_max_toks_per_item[larger] = 9000

    assert budget.get_modality_with_max_tokens() == larger
