# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E2E server tests for disabling the built-in SageMaker endpoint plugin."""

from http import HTTPStatus

import pytest
import requests

from tests.utils import RemoteOpenAIServer

from .conftest import MODEL_NAME_SMOLLM

DISABLED = [["--disable-endpoint-plugins", "sagemaker"]]


@pytest.mark.parametrize("basic_server_with_lora", DISABLED, indirect=True)
def test_sagemaker_routes_are_not_registered(
    basic_server_with_lora: RemoteOpenAIServer,
):
    server = basic_server_with_lora
    assert requests.get(server.url_for("health")).status_code == HTTPStatus.OK
    assert requests.get(server.url_for("ping")).status_code == HTTPStatus.NOT_FOUND
    assert (
        requests.post(
            server.url_for("invocations"),
            json={"model": MODEL_NAME_SMOLLM, "prompt": "Hello", "max_tokens": 1},
        ).status_code
        == HTTPStatus.NOT_FOUND
    )
    assert (
        requests.post(server.url_for("adapters"), json={}).status_code
        == HTTPStatus.NOT_FOUND
    )


@pytest.mark.parametrize("basic_server_with_lora", DISABLED, indirect=True)
def test_native_lora_adapter_endpoints_still_work(
    basic_server_with_lora: RemoteOpenAIServer,
    smollm2_lora_files,
):
    """Runtime LoRA updating keeps working without the SageMaker plugin."""
    server = basic_server_with_lora
    adapter_name = "smollm2-native-lora"
    load_response = requests.post(
        server.url_for("v1/load_lora_adapter"),
        json={"lora_name": adapter_name, "lora_path": smollm2_lora_files},
    )
    assert load_response.status_code == HTTPStatus.OK
    unload_response = requests.post(
        server.url_for("v1/unload_lora_adapter"),
        json={"lora_name": adapter_name},
    )
    assert unload_response.status_code == HTTPStatus.OK
