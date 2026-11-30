# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import logging
from argparse import Namespace

import pytest

from vllm.entrypoints.common import startup
from vllm.entrypoints.common.startup import log_version_and_model, redact_sensitive_args


class TestRedactSensitiveArgs:
    API_KEY = "sk-test-secret-12345"

    def test_redact_replaces_sensitive_values_only(self):
        args = {
            "api_key": self.API_KEY,
            "hf_token": "hf_secret",
            "watermark_config": {"algorithm": "gumbel", "key": 42},
            "other": "visible",
        }
        redacted = redact_sensitive_args(args)
        assert redacted == {
            "api_key": "***",
            "hf_token": "***",
            "watermark_config": "***",
            "other": "visible",
        }
        # original dict must not be mutated
        assert args == {
            "api_key": self.API_KEY,
            "hf_token": "hf_secret",
            "watermark_config": {"algorithm": "gumbel", "key": 42},
            "other": "visible",
        }

    def test_no_sensitive_fields_returns_original(self):
        args = {"model_tag": "org/model", "other": "visible"}
        assert redact_sensitive_args(args) is args

    def test_api_key_not_in_log(self, monkeypatch, caplog):
        non_default = {
            "model_tag": "org/model",
            "default_chat_template_kwargs": {"enable_thinking": False},
            "api_key": self.API_KEY,
            "enable_auto_tool_choice": True,
            "tool_call_parser": "qwen3_coder",
        }
        monkeypatch.setattr(startup, "get_non_default_args", lambda args: non_default)
        with caplog.at_level("INFO", logger="vllm.entrypoints.common.startup"):
            startup.log_non_default_args(args=Namespace())
        message = caplog.text
        assert self.API_KEY not in message
        assert "'api_key': '***'" in message
        # non-sensitive args are still logged
        assert "org/model" in message
        assert "qwen3_coder" in message

    def test_hf_token_not_in_log(self, monkeypatch, caplog):
        hf_token = "hf_TESTTOKENVALUE123"
        non_default = {
            "model_tag": "org/model",
            "hf_token": hf_token,
            "tool_call_parser": "qwen3_coder",
        }
        monkeypatch.setattr(startup, "get_non_default_args", lambda args: non_default)
        with caplog.at_level("INFO", logger="vllm.entrypoints.common.startup"):
            startup.log_non_default_args(args=Namespace())
        message = caplog.text
        assert hf_token not in message
        assert "'hf_token': '***'" in message
        assert "org/model" in message


class TestLogVersionAndModel:
    @pytest.mark.parametrize(
        ("flag", "env_value", "expect_plain"),
        [
            (None, None, False),
            (True, None, True),
            (False, None, False),
            # Deprecated env var still applies when CLI flag is omitted.
            (None, "1", True),
            (None, "0", False),
            # Explicit CLI flag overrides inherited env var in both directions.
            (True, "0", True),
            (False, "1", False),
        ],
    )
    def test_disable_log_logo_resolution(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        flag: bool | None,
        env_value: str | None,
        expect_plain: bool,
    ) -> None:
        if env_value is None:
            monkeypatch.delenv("VLLM_DISABLE_LOG_LOGO", raising=False)
        else:
            monkeypatch.setenv("VLLM_DISABLE_LOG_LOGO", env_value)

        monkeypatch.setattr(startup, "current_formatter_type", lambda _lgr: "color")
        test_logger = logging.getLogger("test.vllm.startup.logo")
        with caplog.at_level("INFO", logger=test_logger.name):
            log_version_and_model(
                test_logger, "0.35.0", "org/model", disable_log_logo=flag
            )

        if expect_plain:
            assert "vLLM server version 0.35.0, serving model org/model" in caplog.text
            assert "█" not in caplog.text
        else:
            assert "█" in caplog.text
            assert "0.35.0" in caplog.text
            assert "org/model" in caplog.text
