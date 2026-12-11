# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from pathlib import Path

import pytest
import torch
from torch import nn

import vllm.envs as envs
from vllm.compilation.backends import set_model_tag
from vllm.compilation.counter import compilation_counter
from vllm.compilation.decorators import support_torch_compile
from vllm.compilation.wrapper import remove_bytecode_hooks
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import set_forward_context


def _make_vllm_config() -> VllmConfig:
    return VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            backend="inductor",
        )
    )


def _find_cache_subdirs(cache_root: Path, bucket: str) -> list[Path]:
    base = cache_root / "torch_compile_cache"
    if not base.exists():
        return []
    if bucket == "jit":
        return [
            p
            for p in base.glob("*/rank_0_0/*")
            if p.parent.parent.name != "torch_aot_compile" and p.is_dir()
        ]
    return list((base / "torch_aot_compile").glob("*/rank_0_0/*"))


def test_default_preserves_legacy_compile_prefix(
    fresh_vllm_cache: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Without use_module_prefix=True, prefix is ignored for compile_prefix."""
    monkeypatch.setenv("VLLM_USE_AOT_COMPILE", "0")
    envs.disable_envs_cache()

    @support_torch_compile
    class LegacyMod(nn.Module):
        def __init__(
            self, *, vllm_config: VllmConfig, prefix: str = "", **kwargs
        ) -> None:
            super().__init__()
            self.prefix = prefix

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2 + 1

    vllm_config = _make_vllm_config()
    torch._dynamo.reset()
    with set_current_vllm_config(vllm_config):
        mod = LegacyMod(vllm_config=vllm_config, prefix="model.layers.0").eval().cuda()

    assert mod._compile_prefix == ""
    assert mod._compile_tag == "backbone"
    assert mod._aot_compile_prefix == ""

    x = torch.randn(4, 8, device="cuda")
    with set_forward_context({}, vllm_config=vllm_config):
        out = mod(x)
    torch.testing.assert_close(out, x * 2 + 1)

    subdirs = _find_cache_subdirs(Path(fresh_vllm_cache), "jit")
    assert [p.name for p in subdirs] == ["backbone"]
    remove_bytecode_hooks(mod)


def test_empty_prefix_with_use_module_prefix_falls_back_to_model_tag(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")
    envs.disable_envs_cache()

    @support_torch_compile(use_module_prefix=True)
    class OptInMod(nn.Module):
        def __init__(
            self, *, vllm_config: VllmConfig, prefix: str = "", **kwargs
        ) -> None:
            super().__init__()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1

    vllm_config = _make_vllm_config()
    with (
        set_current_vllm_config(vllm_config),
        set_model_tag("custom_tag"),
    ):
        mod = OptInMod(vllm_config=vllm_config, prefix="").eval()

    assert mod._compile_prefix == ""
    assert mod._compile_tag == "custom_tag"
    assert mod._aot_compile_prefix == ""
    remove_bytecode_hooks(mod)


def test_is_encoder_uses_module_prefix_when_opted_in(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")
    envs.disable_envs_cache()

    @support_torch_compile(is_encoder=True, use_module_prefix=True)
    class VisionEncoderSubmod(nn.Module):
        def __init__(
            self, *, vllm_config: VllmConfig, prefix: str = "", **kwargs
        ) -> None:
            super().__init__()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1

    vllm_config = _make_vllm_config()
    with set_current_vllm_config(vllm_config):
        mod_with_prefix = VisionEncoderSubmod(
            vllm_config=vllm_config, prefix="model.visual.blocks.0"
        ).eval()
        mod_empty_prefix = VisionEncoderSubmod(
            vllm_config=vllm_config, prefix=""
        ).eval()

    assert mod_with_prefix._is_encoder is True
    assert mod_with_prefix._compile_prefix == "model.visual.blocks.0"
    assert mod_with_prefix._compile_tag == "model.visual.blocks.0"
    assert mod_with_prefix._aot_compile_prefix == "model.visual.blocks.0"

    assert mod_empty_prefix._is_encoder is True
    assert mod_empty_prefix._compile_prefix == "VisionEncoderSubmod"
    assert mod_empty_prefix._compile_tag == "VisionEncoderSubmod"
    assert mod_empty_prefix._aot_compile_prefix == ""

    remove_bytecode_hooks(mod_with_prefix)
    remove_bytecode_hooks(mod_empty_prefix)


@pytest.mark.parametrize(
    "bad_prefix",
    [
        "../escape",
        "a/b",
        "a\\b",
        "a\x00b",
        "..",
        ".",
        "   ",
        "model layers",
        " model.layers.0",
    ],
)
def test_unsafe_module_prefix_raises_value_error(
    bad_prefix: str,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")
    envs.disable_envs_cache()

    @support_torch_compile(use_module_prefix=True)
    class OptInMod(nn.Module):
        def __init__(
            self, *, vllm_config: VllmConfig, prefix: str = "", **kwargs
        ) -> None:
            super().__init__()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1

    vllm_config = _make_vllm_config()
    with set_current_vllm_config(vllm_config), pytest.raises(ValueError):
        OptInMod(vllm_config=vllm_config, prefix=bad_prefix)


@pytest.mark.parametrize("is_encoder", [False, True])
@torch.inference_mode()
def test_per_instance_compile_prefix_isolated_cache_and_swapped_reload(
    fresh_vllm_cache: str,
    monkeypatch: pytest.MonkeyPatch,
    is_encoder: bool,
):
    """Two instances of the same class with different graphs get separate caches
    and hit their own caches even when reloaded in swapped order."""
    monkeypatch.setenv("VLLM_USE_AOT_COMPILE", "0")
    envs.disable_envs_cache()

    @support_torch_compile(is_encoder=is_encoder, use_module_prefix=True)
    class PerLayerSubmod(nn.Module):
        def __init__(
            self,
            *,
            vllm_config: VllmConfig,
            prefix: str = "",
            variant: int = 0,
            **kwargs,
        ) -> None:
            super().__init__()
            self.variant = variant

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.variant == 0:
                return x * 2 + 1
            return x * 3 - 5

    x = torch.randn(4, 16, device="cuda")
    expected_0 = x * 2 + 1
    expected_1 = x * 3 - 5

    # Phase 1: compile layer 0 then layer 1
    torch._dynamo.reset()
    vllm_config_1 = _make_vllm_config()
    with set_current_vllm_config(vllm_config_1):
        layer_0 = (
            PerLayerSubmod(
                vllm_config=vllm_config_1,
                prefix="model.layers.0.sub",
                variant=0,
            )
            .eval()
            .cuda()
        )
        layer_1 = (
            PerLayerSubmod(
                vllm_config=vllm_config_1,
                prefix="model.layers.1.sub",
                variant=1,
            )
            .eval()
            .cuda()
        )

    assert layer_0._is_encoder is is_encoder
    assert layer_0._compile_prefix == "model.layers.0.sub"
    assert layer_0._compile_tag == "model.layers.0.sub"
    assert layer_1._is_encoder is is_encoder
    assert layer_1._compile_prefix == "model.layers.1.sub"
    assert layer_1._compile_tag == "model.layers.1.sub"

    with (
        set_forward_context({}, vllm_config=vllm_config_1),
        compilation_counter.expect(
            num_graphs_seen=2,
            num_inductor_compiles=2,
            num_compiled_artifacts_saved=2,
        ),
    ):
        out_0 = layer_0(x)
        out_1 = layer_1(x)

    torch.testing.assert_close(out_0, expected_0)
    torch.testing.assert_close(out_1, expected_1)
    assert not torch.allclose(out_0, out_1)

    subdirs = _find_cache_subdirs(Path(fresh_vllm_cache), "jit")
    assert sorted(p.name for p in subdirs) == [
        "model.layers.0.sub",
        "model.layers.1.sub",
    ]
    for d in subdirs:
        assert (d / "vllm_compile_cache.py").is_file()

    remove_bytecode_hooks(layer_0)
    remove_bytecode_hooks(layer_1)

    # Phase 2: swapped-order reload (layer 1 first, then layer 0)
    torch._dynamo.reset()
    vllm_config_2 = _make_vllm_config()
    with set_current_vllm_config(vllm_config_2):
        reloaded_1 = (
            PerLayerSubmod(
                vllm_config=vllm_config_2,
                prefix="model.layers.1.sub",
                variant=1,
            )
            .eval()
            .cuda()
        )
        reloaded_0 = (
            PerLayerSubmod(
                vllm_config=vllm_config_2,
                prefix="model.layers.0.sub",
                variant=0,
            )
            .eval()
            .cuda()
        )

    with (
        set_forward_context({}, vllm_config=vllm_config_2),
        compilation_counter.expect(
            num_graphs_seen=2,
            num_inductor_compiles=0,
            num_compiled_artifacts_saved=0,
        ),
    ):
        reloaded_out_1 = reloaded_1(x)
        reloaded_out_0 = reloaded_0(x)

    torch.testing.assert_close(reloaded_out_1, expected_1)
    torch.testing.assert_close(reloaded_out_0, expected_0)

    remove_bytecode_hooks(reloaded_1)
    remove_bytecode_hooks(reloaded_0)


@torch.inference_mode()
def test_aot_compile_path_per_instance_prefix_vs_legacy(
    fresh_vllm_cache: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """AOT compilation filenames include per-instance prefix only when
    use_module_prefix=True produces a non-empty prefix."""
    monkeypatch.setenv("VLLM_USE_AOT_COMPILE", "1")
    envs.disable_envs_cache()

    @support_torch_compile
    class LegacyAotMod(nn.Module):
        def __init__(
            self, *, vllm_config: VllmConfig, prefix: str = "", **kwargs
        ) -> None:
            super().__init__()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 7

    @support_torch_compile(use_module_prefix=True)
    class OptInAotMod(nn.Module):
        def __init__(
            self,
            *,
            vllm_config: VllmConfig,
            prefix: str = "",
            variant: int = 0,
            **kwargs,
        ) -> None:
            super().__init__()
            self.variant = variant

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.variant == 0:
                return x * 2 + 1
            return x * 3 - 5

    x = torch.randn(4, 16, device="cuda")

    # 1. Legacy use_module_prefix=False preserves bit-identical "rank_0_0/model"
    torch._dynamo.reset()
    vllm_config_legacy = _make_vllm_config()
    with set_current_vllm_config(vllm_config_legacy):
        legacy_mod = (
            LegacyAotMod(vllm_config=vllm_config_legacy, prefix="model.layers.0")
            .eval()
            .cuda()
        )
    with (
        set_forward_context({}, vllm_config=vllm_config_legacy),
        compilation_counter.expect(num_aot_compiles=1, num_aot_artifacts_saved=1),
    ):
        torch.testing.assert_close(legacy_mod(x), x + 7)

    assert os.path.basename(legacy_mod._aot_compilation_path) == "model"
    assert os.path.isfile(legacy_mod._aot_compilation_path)
    remove_bytecode_hooks(legacy_mod)

    # 2. Opt-in use_module_prefix=True isolates AOT artifacts per prefix
    torch._dynamo.reset()
    vllm_config_1 = _make_vllm_config()
    with set_current_vllm_config(vllm_config_1):
        aot_0 = (
            OptInAotMod(
                vllm_config=vllm_config_1,
                prefix="model.layers.0.sub",
                variant=0,
            )
            .eval()
            .cuda()
        )
        aot_1 = (
            OptInAotMod(
                vllm_config=vllm_config_1,
                prefix="model.layers.1.sub",
                variant=1,
            )
            .eval()
            .cuda()
        )

    with (
        set_forward_context({}, vllm_config=vllm_config_1),
        compilation_counter.expect(num_aot_compiles=2, num_aot_artifacts_saved=2),
    ):
        out_0 = aot_0(x)
        out_1 = aot_1(x)

    torch.testing.assert_close(out_0, x * 2 + 1)
    torch.testing.assert_close(out_1, x * 3 - 5)
    assert os.path.basename(aot_0._aot_compilation_path) == "model.model.layers.0.sub"
    assert os.path.basename(aot_1._aot_compilation_path) == "model.model.layers.1.sub"
    assert aot_0._aot_compilation_path != aot_1._aot_compilation_path
    remove_bytecode_hooks(aot_0)
    remove_bytecode_hooks(aot_1)

    # 3. Swapped-order AOT reload loads each instance's own artifact
    torch._dynamo.reset()
    vllm_config_2 = _make_vllm_config()
    with set_current_vllm_config(vllm_config_2):
        reloaded_1 = (
            OptInAotMod(
                vllm_config=vllm_config_2,
                prefix="model.layers.1.sub",
                variant=1,
            )
            .eval()
            .cuda()
        )
        reloaded_0 = (
            OptInAotMod(
                vllm_config=vllm_config_2,
                prefix="model.layers.0.sub",
                variant=0,
            )
            .eval()
            .cuda()
        )

    with (
        set_forward_context({}, vllm_config=vllm_config_2),
        compilation_counter.expect(
            num_aot_compiles=0,
            num_aot_artifacts_loaded=2,
        ),
    ):
        reloaded_out_1 = reloaded_1(x)
        reloaded_out_0 = reloaded_0(x)

    assert reloaded_1.was_aot_compile_fn_loaded_from_disk
    assert reloaded_0.was_aot_compile_fn_loaded_from_disk
    torch.testing.assert_close(reloaded_out_1, x * 3 - 5)
    torch.testing.assert_close(reloaded_out_0, x * 2 + 1)

    remove_bytecode_hooks(reloaded_1)
    remove_bytecode_hooks(reloaded_0)
