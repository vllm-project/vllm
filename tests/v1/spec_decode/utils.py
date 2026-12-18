# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from typing import Any

import torch

from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    SpeculatorConfig,
    get_speculator_config_class,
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


def mock_draft_configs(
    monkeypatch,
    hf_config,
    dtype=torch.float32,
    speculator_config_cls: type[SpeculatorConfig] = DFlash2SpeculatorConfig,
):
    """The current and draft vLLM configs for building a draft model on CPU."""
    mock_current_vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=16,
            user_specified_block_size=False,
            kv_cache_dtype_skip_layers=[],
            sliding_window_cache_dtype=None,
            cache_dtype="auto",
            sliding_window=None,
            enable_prefix_caching=False,
        ),
        kv_transfer_config=None,
        speculative_config=None,
        attention_config=SimpleNamespace(
            use_non_causal=False,
            backend=None,
            backend_per_kind={},
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(
            compile_custom_ops=False,
            custom_ops="all",
            enabled_custom_ops=set(),
            static_forward_context={},
            mode=0,  # CompilationMode.NONE is 0
        ),
        model_config=SimpleNamespace(
            dtype=dtype,
            is_mm_prefix_lm=False,
            rswa_window=None,
            head_dtype=None,
        ),
        kernel_config=SimpleNamespace(
            linear_backend="auto",
        ),
    )
    monkeypatch.setattr(
        current_platform,
        "get_attn_backend_cls",
        lambda *args, **kwargs: (
            "vllm.v1.attention.backends.cpu_attn.CPUAttentionBackend"
        ),
    )

    class MockGroup:
        rank_in_group = 0
        world_size = 1

    monkeypatch.setattr(
        "vllm.distributed.parallel_state._TP",
        MockGroup(),
    )

    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config=hf_config,
                quantization=None,
            ),
            num_speculative_tokens=4,
            enable_adaptive_verification=False,
            prefill_context_kv_only=False,
        ),
        model_config=SimpleNamespace(
            dtype=dtype,
            is_mm_prefix_lm=False,
            get_total_num_hidden_layers=lambda: 2,
            get_vocab_size=lambda: hf_config.vocab_size,
        ),
        load_config=SimpleNamespace(
            quantization=None,
            quantization_param_path=None,
        ),
    )
    vllm_config.speculative_config.speculator_config = speculator_config_cls(
        vllm_config.speculative_config
    )
    mock_current_vllm_config.speculative_config = vllm_config.speculative_config
    vllm_config.compilation_config = mock_current_vllm_config.compilation_config
    return mock_current_vllm_config, vllm_config
