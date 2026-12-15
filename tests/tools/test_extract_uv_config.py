# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import tomllib
from pathlib import Path

import pytest

from tools.ci.extract_uv_config import extract_uv_config

PROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_project_uv_settings():
    text = PROJECT.read_text()
    assert tomllib.loads(extract_uv_config(text)) == {
        "tool": {"uv": tomllib.loads(text)["tool"]["uv"]}
    }


def test_unrelated_edits_keep_uv_input_identical():
    settings = '[tool.uv]\nexclude-dependencies = ["a"]\n'
    edited = """
[project]
name = "other"
[tool.uv]  # settings for the test image

# Ignore this comment.
exclude-dependencies = ["a"]
[tool.pytest.ini_options]
addopts = "-v"
"""
    assert extract_uv_config(edited) == extract_uv_config(settings) == settings


def test_no_uv_section():
    assert extract_uv_config('[project]\nname = "x"\n') == "[tool.uv]\n"


@pytest.mark.parametrize(
    "text",
    [
        '[tool.uv.sources]\npkg = { path = "pkg" }',
        '[tool]\nuv = { index = "example" }',
    ],
)
def test_never_silently_drop_settings(text):
    with pytest.raises(ValueError, match="tool.uv"):
        extract_uv_config(text)
