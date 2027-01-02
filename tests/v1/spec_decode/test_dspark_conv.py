# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tests.models.cosmos4_utils import write_dspec_configs
from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)


@contextmanager
def _edit_config(checkpoint: Path) -> Iterator[dict[str, Any]]:
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    yield config
    path.write_text(json.dumps(config))


def _spec(
    target: Path,
    draft: Path | None = None,
    *,
    parallel: ParallelConfig | None = None,
    **options: Any,
) -> SpeculativeConfig:
    options.setdefault("method", "dspark")
    return SpeculativeConfig(
        target_model_config=ModelConfig(
            model=str(target), skip_tokenizer_init=True, dtype="bfloat16"
        ),
        target_parallel_config=parallel or ParallelConfig(),
        model=str(draft) if draft is not None else None,
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
        **options,
    )


@pytest.mark.parametrize(
    ("depth", "target_ids", "expected"),
    [
        pytest.param(48, [1, 12, 23, 34, 45], (2, 13, 24, 35, 46), id="super"),
        pytest.param(94, [1, 24, 46, 68, 91], (2, 25, 47, 69, 92), id="ultra"),
    ],
)
@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "vlm"])
def test_dspec_resolves_exported_layer_ids_once(
    tmp_path: Path,
    depth: int,
    target_ids: list[int],
    expected: tuple[int, ...],
    multimodal: bool,
) -> None:
    target, draft = write_dspec_configs(tmp_path)
    target_file = target / "config.json"
    target_cfg = json.loads(target_file.read_text())
    target_cfg["num_hidden_layers"] = depth
    if multimodal:
        target_cfg = {
            "model_type": "cosmos4",
            "architectures": ["Cosmos4ForConditionalGeneration"],
            "text_config": target_cfg,
            "vision_config": {"deepstack_visual_indexes": []},
        }
    target_file.write_text(json.dumps(target_cfg))
    with _edit_config(draft) as cfg:
        cfg["num_target_layers"] = depth
        cfg["dflash_config"]["target_layer_ids"] = target_ids

    bundled = draft.rename(target / "dspec")
    spec = _spec(target, enable_adaptive_verification=True, num_speculative_tokens=8)
    assert spec.draft_model_config.model == str(bundled)
    assert get_eagle3_aux_layers_from_config(spec) == expected
    assert spec.speculator_config.num_lookahead_tokens == 8
    assert spec.uses_aux_hidden_states


@pytest.mark.parametrize("method", ["dspec", "dspark"])
def test_dspec_method_loads_bundled_draft(tmp_path: Path, method: str) -> None:
    target, draft = write_dspec_configs(tmp_path)
    bundled = draft.rename(target / "dspec")
    spec = _spec(target, method=method)
    assert spec.method == "dspark"
    assert spec.draft_model_config.model == str(bundled)
    assert spec.num_speculative_tokens == 8


def test_dspec_missing_bundle_requires_explicit_draft(tmp_path: Path) -> None:
    target, draft = write_dspec_configs(tmp_path)
    draft = draft.rename(target / "dspark")
    with pytest.raises(ValueError, match=r"dspec/.*speculative_config.model"):
        _spec(target)
    assert _spec(target, subfolder="dspark").draft_model_config.model == str(draft)
    assert _spec(target, draft).draft_model_config.model == str(draft)


@pytest.mark.parametrize("draft_tp", [1, 2])
def test_dspec_rejects_batch_sharded_verification(
    tmp_path: Path, draft_tp: int
) -> None:
    # Qwen3 implements compute_logits_local, so the runner would otherwise
    # verify rank zero's proposals using each request owner's draft logits.
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(target) as cfg:
        cfg.update(model_type="qwen3", architectures=["Qwen3ForCausalLM"])
    parallel = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_batch_sharded_sampling=True,
    )
    with pytest.raises(ValueError, match="DSpec.*batch-sharded sampling"):
        _spec(target, draft, parallel=parallel, draft_tensor_parallel_size=draft_tp)


@pytest.mark.parametrize("anchor", [True, False], ids=["anchor", "fill-in"])
@pytest.mark.parametrize(
    ("location", "method"),
    [("both", "dspark"), ("nested", "dspark"), ("top", "dspark"), ("nested", None)],
)
def test_dspec_defaults_to_all_prediction_slots(
    tmp_path: Path, anchor: bool, location: str, method: str | None
) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(draft) as cfg:
        cfg["sample_from_anchor"] = anchor
        if location == "nested":
            del cfg["block_size"]
        elif location == "top":
            del cfg["dflash_config"]["block_size"]
    spec = _spec(target, draft, method=method)
    assert spec.num_speculative_tokens == (8 if anchor else 7)
    assert spec.speculator_config.num_lookahead_tokens == 8


def test_dspec_fill_in_explicit_width_reserves_anchor(tmp_path: Path) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(draft) as cfg:
        cfg["sample_from_anchor"] = False
    spec = _spec(target, draft, num_speculative_tokens=4)
    assert spec.speculator_config.num_lookahead_tokens == 5
    with pytest.raises(ValueError, match="block_size"):
        _spec(target, draft, num_speculative_tokens=8)
    with _edit_config(draft) as cfg:
        cfg["block_size"] = cfg["dflash_config"]["block_size"] = 1
    with pytest.raises(ValueError, match="block_size"):
        _spec(target, draft)


def test_dspec_accepts_matching_eagle_layers_and_null_mlp(tmp_path: Path) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(draft) as cfg:
        cfg["eagle_aux_hidden_state_layer_ids"] = [1, 2]
        cfg["dflash_config"]["markov_hidden_mlp"] = None
    spec = _spec(target, draft)
    assert get_eagle3_aux_layers_from_config(spec) == (1, 2)


@pytest.mark.parametrize("eagle_ids", [[2, 3], [True, 2]])
def test_dspec_rejects_eagle_layer_override(
    tmp_path: Path, eagle_ids: list[int]
) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(target) as target_cfg:
        target_cfg["num_hidden_layers"] = 3
    with _edit_config(draft) as cfg:
        cfg["num_target_layers"] = 3
        cfg["eagle_aux_hidden_state_layer_ids"] = eagle_ids
    with pytest.raises(ValueError, match="eagle_aux_hidden_state_layer_ids"):
        _spec(target, draft)


@pytest.mark.parametrize("key", ["markov_rank", "block_size"])
@pytest.mark.parametrize("nested", [False, True])
def test_dspec_rejects_boolean_dimensions_equal_to_one(
    tmp_path: Path, key: str, nested: bool
) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(draft) as cfg:
        cfg[key] = cfg["dflash_config"][key] = 1
        section = cfg["dflash_config"] if nested else cfg
        section[key] = True
    with pytest.raises(ValueError, match=key):
        _spec(target, draft, num_speculative_tokens=1)


def test_dspec_rejects_draft_quantization(tmp_path: Path) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with pytest.raises(ValueError, match="DSpec.*quantization"):
        _spec(target, draft, quantization="fp8")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hidden_size", 256),
        ("vocab_size", 128),
        ("block_size", 7),
        ("num_target_layers", 3),
        ("markov_rank", 32),
        ("draft_vocab_size", 128),
        ("mask_token_id", 256),
        ("mask_token_id", True),
        ("mask_token_id", None),
        ("sample_from_anchor", 1),
        ("target_layer_ids", [0, 0]),
        ("target_layer_ids", [0, 2]),
        ("target_layer_ids", [0, "1"]),
        ("target_layer_ids", [False, True]),
        ("conv_group_size", 21),
        ("conv_group_size", True),
        ("conv_kernel_size", True),
        ("markov_hidden_mlp", False),
        ("slot_embed", True),
        ("markov_hidden_gate", True),
    ],
)
def test_dspec_rejects_incompatible_exports(
    tmp_path: Path, key: str, value: object
) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(draft) as config:
        section = config if key in config else config["dflash_config"]
        section[key] = value
    with pytest.raises(ValueError, match=key):
        _spec(target, draft)
