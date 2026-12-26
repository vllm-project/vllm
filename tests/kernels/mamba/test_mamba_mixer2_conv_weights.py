# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression check that MambaMixer2 does not cache a stale conv_weights buffer."""

import ast
from pathlib import Path


def test_mamba_mixer2_does_not_register_conv_weights_buffer():
    path = (
        Path(__file__).resolve().parents[3]
        / "vllm"
        / "model_executor"
        / "layers"
        / "mamba"
        / "mamba_mixer2.py"
    )
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "register_buffer"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "conv_weights"
        ):
            raise AssertionError(
                "MambaMixer2 must not register a cached conv_weights buffer; "
                "derive the view from self.conv1d.weight in forward() so CPU "
                "weight offloaders replacing param.data are respected."
            )
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr == "conv_weights"
        ):
            raise AssertionError(
                "MambaMixer2 must not reference self.conv_weights; compute "
                "self.conv1d.weight.view(...) from the live parameter."
            )
