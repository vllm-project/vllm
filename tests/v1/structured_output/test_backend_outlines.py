# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import StructuredOutputsParams

pytestmark = pytest.mark.cpu_test

STRUCTURAL_TAG = (
    '{"type": "structural_tag", "format": {"type": "const_string", "value": "hi"}}'
)


@pytest.mark.parametrize(
    "structured_outputs",
    [
        pytest.param(
            {"json": {"type": "object", "properties": {"name": {"type": "str"}}}},
            id="invalid-json-schema",
        ),
        pytest.param({"regex": "("}, id="invalid-regex"),
        pytest.param({"grammar": 'root ::= "a"'}, id="grammar"),
        pytest.param({"structural_tag": STRUCTURAL_TAG}, id="structural-tag"),
        pytest.param({"json_object": True}, id="json-object"),
    ],
)
def test_unsupported_spec_is_rejected(compile_request, structured_outputs):
    """Outlines only compiles json, regex, and choice."""
    with pytest.raises(VLLMValidationError):
        compile_request(StructuredOutputsParams(**structured_outputs), "outlines")


# ================================================
# Test regex features unsupported by outlines_core
# ================================================


class TestPR60359Regressions:
    """Regression tests for PR #60359 (issue #60344).

    Word boundaries, backreferences, and look-arounds used to slip through and
    crash the outlines_core DFA build. They must be rejected.
    """

    @pytest.mark.parametrize(
        "regex",
        [
            # top-level word boundary \b
            r"a\b",
            # top-level backreference
            r"(a)\1",
            # positive lookahead
            r"(a(?=b))",
        ],
    )
    def test_unsupported_regex(self, compile_request, regex: str):
        with pytest.raises(VLLMValidationError):
            compile_request(StructuredOutputsParams(regex=regex), "outlines")

    @pytest.mark.parametrize(
        "regex",
        [
            # escaped backslash + "b", not word-boundary \b
            r"a\\b",
            # BRANCH and MAX_REPEAT must be ok
            r"(a|b)+c",
        ],
    )
    def test_supported_regex(self, compile_request, regex: str):
        compile_request(StructuredOutputsParams(regex=regex), "outlines")

    def test_backspace_character_class_is_rejected_by_outlines_core(
        self, compile_request
    ):
        # `\b` inside a character class is a backspace, not a word boundary,
        # but outlines_core cannot build an NFA for it, so it is a 400 either
        # way.
        with pytest.raises(VLLMValidationError):
            compile_request(StructuredOutputsParams(regex=r"[\b]"), "outlines")


class TestUniversalStartState:
    """A trailing anchor is only a problem when nothing before it has to
    consume a character, which is what outlines_core requires to build a DFA."""

    def test_buildable(self, compile_request):
        # every match of the prefix consumes a character, so `$` is fine
        compile_request(StructuredOutputsParams(regex=r"abc$"), "outlines")

    def test_not_buildable(self, compile_request):
        # the prefix can match the empty string, so the anchor comes first
        with pytest.raises(VLLMValidationError):
            compile_request(StructuredOutputsParams(regex=r"a*$"), "outlines")
