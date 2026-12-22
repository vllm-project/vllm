# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep the CUDA test dependency layer keyed on [tool.uv] alone."""

import sys
import tomllib
from pathlib import Path


def extract_uv_config(text: str) -> str:
    """Keep the original TOML spelling and reject any loss of settings."""
    lines = ["[tool.uv]"]
    in_uv = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_uv = stripped.partition("#")[0].rstrip() == "[tool.uv]"
        elif in_uv and stripped and not stripped.startswith("#"):
            lines.append(line)

    result = "\n".join(lines) + "\n"
    expected = tomllib.loads(text).get("tool", {}).get("uv", {})
    if tomllib.loads(result)["tool"]["uv"] != expected:
        raise ValueError("Extraction changed [tool.uv] settings")
    return result


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    Path(destination).write_text(extract_uv_config(Path(source).read_text()))
