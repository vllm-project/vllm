# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The models-metadata extension for the /v1/models response.

Each model card carries ``describedby``: an OCI content descriptor for the grammar its route
profile is written in. The descriptor's mediaType says what it points at (an Arazzo profile or a
facts document). This module attaches the descriptor and validates it against the grammar. A key
outside the grammar is logged as a warning and nothing else: the listing is served either way.
"""

from collections.abc import Mapping
from typing import Final

from vllm.entrypoints.openai.models.metadata_grammar import (
    GRAMMAR_DIGEST,
    GRAMMAR_MEDIA_TYPE,
    GRAMMAR_SIZE,
    GRAMMAR_TABLE,
    GRAMMAR_URL,
)
from vllm.logger import init_logger

logger = init_logger(__name__)


class _Spec:
    __slots__ = ("types", "values", "nullable")

    def __init__(self) -> None:
        self.types: set[str] = set()
        self.values: list[str] = []
        self.nullable = False


def _parse(table: str) -> Mapping[str, _Spec]:
    paths: dict[str, _Spec] = {}
    for line in table.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = (line.split("\t") + ["", "", "", ""])[:4]
        entry = paths.setdefault(fields[0], _Spec())
        entry.types |= {name for name in fields[1].split("|") if name} or {"any"}
        entry.nullable = entry.nullable or "nullable" in fields[3]
        entry.values += [value for value in fields[2].split(",") if value]
    return paths


PATHS: Final[Mapping[str, _Spec]] = _parse(GRAMMAR_TABLE)


def _json_type(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _walk(value: object, doc: str, grammar: str, warnings: list[dict[str, str]]) -> None:
    spec: Final[_Spec | None] = PATHS.get(grammar)
    if spec is not None:
        if value is None:
            if not spec.nullable:
                warnings.append({"path": doc or "(document)", "message": "null where a value is expected"})
            return
        got: Final[str] = _json_type(value)
        if "any" not in spec.types and got not in spec.types and not (got == "integer" and "number" in spec.types):
            warnings.append({"path": doc, "message": f"expected {' or '.join(sorted(spec.types))}, got {got}"})
            return
        if spec.values and not isinstance(value, (dict, list)) and str(value) not in spec.values:
            warnings.append({"path": doc, "message": f"value {value!r} is not one of {spec.values}"})

    if isinstance(value, list):
        for item in value:
            _walk(item, doc, grammar, warnings)
        return
    if not isinstance(value, dict):
        return
    for key, child in value.items():
        if key.startswith("x-"):
            continue
        doc_child = f"{doc}.{key}" if doc else key
        grammar_child = f"{grammar}.{key}" if grammar else key
        if grammar_child in PATHS:
            _walk(child, doc_child, grammar_child, warnings)
        elif f"{grammar}.*" in PATHS:
            _walk(child, doc_child, f"{grammar}.*", warnings)
        else:
            warnings.append({"path": doc_child, "message": "unknown member (not in models-metadata v0)"})


def warnings_for_describedby(extension: object) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    _walk(extension, "describedby", "describedby", warnings)
    return warnings


def descriptor() -> dict[str, object]:
    """The OCI content descriptor for the grammar this server speaks."""
    return {
        "mediaType": GRAMMAR_MEDIA_TYPE,
        "digest": GRAMMAR_DIGEST,
        "size": GRAMMAR_SIZE,
        "urls": [GRAMMAR_URL],
    }


def attach_metadata(payload: dict[str, object]) -> dict[str, object]:
    """Attach the descriptor to every model card and warn about keys outside the grammar.

    Returns the payload unchanged apart from the descriptor, and never raises.
    """
    data = payload.get("data")
    if not isinstance(data, list):
        return payload
    for card in data:
        if not isinstance(card, dict):
            continue
        card["describedby"] = [descriptor()]
        try:
            warnings = warnings_for_describedby(card["describedby"])
        except Exception as error:  # a document the walker cannot read is itself a warning
            logger.warning("models-metadata: describedby not checked: %s", error)
            continue
        for warning in warnings:
            logger.warning("models-metadata: describedby.%s: %s", warning["path"], warning["message"])
    return payload
