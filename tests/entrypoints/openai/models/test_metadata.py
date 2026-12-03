# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import cast

from vllm.entrypoints.openai.models.metadata import (
    attach_metadata,
    warnings_for_describedby,
)


def _cards(payload: dict[str, object]) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], payload["data"])


def test_attach_metadata_describes_the_grammar_on_every_card():
    payload = {"object": "list", "data": [{"id": "a"}, {"id": "b"}]}
    cards = _cards(attach_metadata(payload))
    assert len(cards) == 2
    for card in cards:
        descriptor = cast(list[dict[str, object]], card["describedby"])[0]
        assert descriptor["mediaType"] == "text/tab-separated-values"
        assert str(descriptor["digest"]).startswith("sha256:")
        assert cast(int, descriptor["size"]) > 0


def test_the_descriptor_is_inside_the_grammar():
    card = _cards(attach_metadata({"object": "list", "data": [{"id": "a"}]}))[0]
    assert warnings_for_describedby(card["describedby"]) == []


def test_outside_the_grammar_is_a_warning_not_an_error():
    extension = [{"mediaType": "text/tab-separated-values", "digest": "sha256:x", "size": 1, "bogus": 2}]
    warnings = warnings_for_describedby(extension)
    assert [warning["path"] for warning in warnings] == ["describedby.bogus"]


def test_a_payload_without_data_is_returned_unchanged():
    assert attach_metadata({"object": "list"}) == {"object": "list"}
