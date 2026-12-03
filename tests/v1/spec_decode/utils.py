# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from transformers import Qwen3Config

from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    SpeculatorConfig,
    get_speculator_config_class,
)


def local_speculative_config(
    path: Path,
    method: str,
    *,
    draft_architecture: str = "Qwen3ForCausalLM",
    target_vocab_size: int = 64,
    draft_vocab_size: int = 64,
    draft_hf_overrides: dict[str, Any] | None = None,
    **spec_options: Any,
) -> SpeculativeConfig:
    """Construct real draft and target configs from local metadata only."""
    tiny = dict(
        hidden_size=16,
        intermediate_size=32,
        head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        max_position_embeddings=32,
    )
    target_path = path / "target"
    Qwen3Config(
        **tiny, architectures=["Qwen3ForCausalLM"], vocab_size=target_vocab_size
    ).save_pretrained(target_path)
    draft_path = path / method
    Qwen3Config(
        **(tiny | (draft_hf_overrides or {})),
        architectures=[draft_architecture],
        vocab_size=draft_vocab_size,
    ).save_pretrained(draft_path)
    return SpeculativeConfig(
        method=method,
        model=str(draft_path),
        target_model_config=ModelConfig(model=str(target_path), dtype="float32"),
        target_parallel_config=ParallelConfig(),
        num_speculative_tokens=1,
        **spec_options,
    )


class _FakeSpeculativeConfig(SimpleNamespace):
    def __getattr__(self, name: str) -> Any:
        # Like SpeculativeConfig's shortcuts to speculator config properties.
        if name != "speculator_config" and "speculator_config" in vars(self):
            return getattr(self.speculator_config, name)
        raise AttributeError(name)


def fake_speculative_config(
    speculator_config_cls: type[SpeculatorConfig] | None = None, **fields: Any
) -> Any:
    """A `SimpleNamespace` standing in for a `SpeculativeConfig` with `fields`.

    Its `speculator_config` is of `speculator_config_cls`, or by default of the
    class a real config with the same `method` would use (ignoring the draft
    architecture). It reads `fields` lazily, as for a real config. Attributes
    that aren't fields are taken from the speculator config, like
    SpeculativeConfig's shortcuts to its properties.
    """
    spec = _FakeSpeculativeConfig(**{"custom_method": None, **fields})
    if speculator_config_cls is None:
        probe = SimpleNamespace(
            method=fields["method"],
            custom_method=None,
            draft_model_config=SimpleNamespace(architectures=[]),
            use_multi_module_mtp=lambda: False,
        )
        speculator_config_cls = get_speculator_config_class(probe)
    spec.speculator_config = speculator_config_cls(spec)
    return spec


# SpeculativeConfig's shortcuts to speculator config properties.
_SPECULATOR_CONFIG_SHORTCUTS = (
    "uses_target_hidden_states",
    "uses_aux_hidden_states",
    "uses_separate_workspace_lane",
)


def attach_speculator_config(
    spec: Any, speculator_config_cls: type[SpeculatorConfig]
) -> Any:
    """Give a mock standing in for a `SpeculativeConfig` a real
    `speculator_config` of `speculator_config_cls` (and the shortcuts to its
    properties), which reads the mock's attributes lazily."""
    spec.speculator_config = speculator_config_cls(spec)
    spec.method = speculator_config_cls.base_method
    spec.custom_method = None
    for name in _SPECULATOR_CONFIG_SHORTCUTS:
        setattr(spec, name, getattr(spec.speculator_config, name))
    return spec
