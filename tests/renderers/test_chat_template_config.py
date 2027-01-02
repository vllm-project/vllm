# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest

from vllm.exceptions import VLLMValidationError
from vllm.renderers.types import ChatTemplateConfig


class TestChatTemplateConfigToChatParams:
    """`to_chat_params` resolves chat defaults without a request."""

    def test_explicit_values_forwarded(self) -> None:
        config = ChatTemplateConfig(
            chat_template="template.jinja",
            chat_template_content_format="string",
            default_chat_template_kwargs={"foo": "bar"},
        )
        params = config.to_chat_params()
        assert params.chat_template == "template.jinja"
        assert params.chat_template_content_format == "string"
        assert params.chat_template_kwargs == {
            "foo": "bar",
            "add_generation_prompt": True,
            "continue_final_message": False,
        }

    def test_default_params(self) -> None:
        params = ChatTemplateConfig().to_chat_params()
        assert params.chat_template is None
        assert params.chat_template_kwargs == {
            "add_generation_prompt": True,
            "continue_final_message": False,
        }


class TestChatTemplateConfigSource:
    """Validate template sources and content format at construction."""

    def test_invalid_template_raises(self) -> None:
        with pytest.raises(VLLMValidationError, match="not a valid chat template type"):
            ChatTemplateConfig(chat_template={"default": "Hello"})

    def test_invalid_nested_default_raises_at_startup(self) -> None:
        with pytest.raises(VLLMValidationError, match="not a valid chat template type"):
            ChatTemplateConfig(default_chat_template_kwargs={"chat_template": {}})

    def test_missing_template_file_raises_with_filename(self, tmp_path: Path) -> None:
        template = tmp_path / "missing.jinja"
        with pytest.raises(FileNotFoundError) as exc:
            ChatTemplateConfig(chat_template=template)
        assert exc.value.filename == str(template)

    def test_unknown_configured_format_raises(self) -> None:
        with pytest.raises(ValueError, match="chat_template_content_format"):
            ChatTemplateConfig(chat_template_content_format="opneai")


class TestChatTemplateConfigReasoningEffortMap:
    """Validate key and value types before checking the supported effort names."""

    @pytest.mark.parametrize(
        "effort_map",
        [[("medium", "high")], {1: "high", "ultra": "max"}, {"medium": 1}],
        ids=["list", "mixed_key_types", "non_string_value"],
    )
    def test_malformed_effort_map_raises(self, effort_map: object) -> None:
        with pytest.raises(ValueError, match="mapping reasoning efforts to strings"):
            ChatTemplateConfig(reasoning_effort_map=effort_map)

    def test_unknown_effort_key_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown efforts"):
            ChatTemplateConfig(reasoning_effort_map={"ultra": "max"})


class TestResolveOfflineChatTemplateConfig:
    """Resolve startup templates and preserve their source across config reuse."""

    def test_nested_template_path_overrides_legacy_template(self, tmp_path: Path):
        template = tmp_path / "template.jinja"
        template.write_text("Hello")
        config = ChatTemplateConfig(
            default_chat_template_kwargs={"chat_template": str(template)}
        )
        resolved = ChatTemplateConfig.resolve_offline_chat_template_config(
            config, legacy_chat_template="{{ legacy }}"
        )
        assert resolved is not None
        assert resolved.chat_template == "Hello"
        assert resolved.default_chat_template_kwargs == {}

    def test_missing_template_string_still_raises(self, tmp_path: Path) -> None:
        config = ChatTemplateConfig(chat_template=str(tmp_path / "missing.jinja"))
        with pytest.raises(VLLMValidationError, match="missing.jinja"):
            ChatTemplateConfig.resolve_offline_chat_template_config(config)

    @pytest.mark.parametrize(
        ("configured_template", "expected"),
        [(None, "{{ legacy }}"), ("{{ configured }}", "{{ configured }}")],
        ids=["legacy_fallback", "config_wins"],
    )
    def test_legacy_template_only_fills_unset_config_template(
        self, configured_template: str | None, expected: str
    ) -> None:
        config = ChatTemplateConfig(chat_template=configured_template)
        resolved = ChatTemplateConfig.resolve_offline_chat_template_config(
            config, legacy_chat_template="{{ legacy }}"
        )
        assert resolved is not None
        assert resolved.chat_template == expected
