# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from array import array

import numpy as np
import pytest

from vllm.exceptions import VLLMValidationError
from vllm.v1.token_buffer import TokenBuffer


class TestValidateTokenIds:
    """Validate token ID bounds across Sequence, array, and TokenBuffer inputs."""

    @pytest.mark.parametrize(
        "token_ids",
        [[], (), array("i"), TokenBuffer()],
        ids=["list", "tuple", "array_i", "token_buffer"],
    )
    def test_empty_inputs_accepted(self, make_renderer, token_ids) -> None:
        make_renderer().validate_token_ids(token_ids)

    @pytest.mark.parametrize("typecode", tuple("bBhHiIlLqQ"))
    def test_valid_integer_array_typecodes(self, make_renderer, typecode: str) -> None:
        renderer = make_renderer()
        vocab_size = renderer.model_config.get_vocab_size()
        upper = min(vocab_size - 1, int(np.iinfo(typecode).max))
        renderer.validate_token_ids(array(typecode, [0, 1, upper]))

    @pytest.mark.parametrize(
        "factory",
        [
            lambda v: [0, 1, v - 1],
            lambda v: (0, 1, v - 1),
            lambda v: TokenBuffer([0, 1, v - 1]),
        ],
        ids=["list", "tuple", "token_buffer"],
    )
    def test_valid_sequences(self, make_renderer, factory) -> None:
        renderer = make_renderer()
        renderer.validate_token_ids(factory(renderer.model_config.get_vocab_size()))

    @pytest.mark.parametrize(
        "token_ids",
        [
            [0, -1, 5],
            array("b", [0, -1]),
            array("i", [0, -1, 5]),
            TokenBuffer([0, -1, 5]),
        ],
        ids=["list", "array_b", "array_i", "token_buffer"],
    )
    def test_negative_token_id_rejected(self, make_renderer, token_ids) -> None:
        with pytest.raises(
            VLLMValidationError, match="Token id -1 is out of vocabulary"
        ) as exc_info:
            make_renderer().validate_token_ids(token_ids, parameter="prompt_token_ids")
        assert exc_info.value.parameter == "prompt_token_ids"

    @pytest.mark.parametrize(
        "factory",
        [
            lambda v: [0, v],
            lambda v: array("i", [0, v]),
            lambda v: array("I", [0, v]),
            lambda v: array("q", [0, v]),
            lambda v: TokenBuffer([0, v]),
        ],
        ids=["list", "array_i", "array_I", "array_q", "token_buffer"],
    )
    def test_upper_bound_token_id_rejected(self, make_renderer, factory) -> None:
        renderer = make_renderer()
        vocab_size = renderer.model_config.get_vocab_size()
        param = "kv_transfer_params.prompt_token_ids"
        with pytest.raises(
            VLLMValidationError, match=f"Token id {vocab_size} is out of vocabulary"
        ) as exc_info:
            renderer.validate_token_ids(factory(vocab_size), parameter=param)
        assert exc_info.value.parameter == param

    def test_non_integer_array_fallback_no_truncation(self, make_renderer) -> None:
        renderer = make_renderer()
        vocab_size = renderer.model_config.get_vocab_size()
        with pytest.raises(
            VLLMValidationError, match="Token id -0.5 is out of vocabulary"
        ):
            renderer.validate_token_ids(array("f", [0.0, -0.5]))
        with pytest.raises(
            VLLMValidationError,
            match=f"Token id {float(vocab_size) - 0.5} is out of vocabulary",
        ):
            renderer.validate_token_ids(array("d", [0.0, float(vocab_size) - 0.5]))
