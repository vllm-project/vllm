# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from argparse import Namespace
from collections import Counter
from collections.abc import Iterator
from typing import Any, get_args

import pytest
from fastapi.routing import APIRoute
from pydantic import BaseModel
from transformers import BertConfig

from tests.config_utils import create_test_model_config
from vllm.entrypoints.common.cli_args import FrontendArgs
from vllm.entrypoints.launchers.app import build_app
from vllm.entrypoints.serve.engine.field_owner import REQUEST_FIELDS
from vllm.tasks import SupportedTask


def _body_models(annotation: Any) -> Iterator[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    for arg in get_args(annotation):
        yield from _body_models(arg)


def test_every_request_field_has_one_owner(monkeypatch: pytest.MonkeyPatch):
    """A field added to an inference endpoint needs a decision on who may set it.

    Reads the request models from the production app, so that a new endpoint is
    covered too. Fields of operator endpoints belong to the operator.
    """
    pytest.importorskip("cohere")  # `/cohere/v2/chat` needs its SDK
    monkeypatch.setenv("VLLM_ENABLE_COHERE_API", "1")
    args = Namespace(**vars(FrontendArgs(enable_scale_out=True)))
    pooling_config = create_test_model_config(
        BertConfig(architectures=["BertModel"]), runner="pooling"
    )
    declared = {
        field
        for task in get_args(SupportedTask)
        for route in build_app(args, (task,), pooling_config).routes
        if isinstance(route, APIRoute) and route.body_field is not None
        for model in _body_models(route.body_field.field_info.annotation)
        for field in model.model_fields
    }
    rows = Counter(field for fields in REQUEST_FIELDS.values() for field in fields)

    missing = declared - rows.keys()
    assert not missing, f"add to REQUEST_FIELDS: {missing}"
    stale = rows.keys() - declared
    assert not stale, f"remove from REQUEST_FIELDS: {stale}"
    twice = [field for field, count in rows.items() if count > 1]
    assert not twice, f"more than one owner: {twice}"
