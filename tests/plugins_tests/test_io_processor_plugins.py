# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence
from unittest.mock import MagicMock, patch

import pytest
from transformers import BertConfig

from vllm.config import VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.inputs import PromptType
from vllm.outputs import PoolingRequestOutput
from vllm.plugins.io_processors import get_io_processor, has_io_processor
from vllm.plugins.io_processors.interface import IOProcessor
from vllm.renderers import BaseRenderer


class DummyIOProcessor(IOProcessor):
    """Minimal IOProcessor used as the target of the mocked plugin entry point."""

    def pre_process(
        self,
        prompt: object,
        request_id: str | None = None,
        **kwargs,
    ) -> PromptType | Sequence[PromptType]:
        raise NotImplementedError

    def post_process(
        self,
        model_output: Sequence[PoolingRequestOutput],
        request_id: str | None = None,
        **kwargs,
    ) -> object:
        raise NotImplementedError


@pytest.fixture
def my_plugin_entry_points():
    """Return a discoverable plugin backed by a local test processor."""
    qualname = f"{DummyIOProcessor.__module__}.{DummyIOProcessor.__qualname__}"
    ep = MagicMock()
    ep.name = "my_plugin"
    ep.value = qualname
    ep.load.return_value = lambda: qualname
    with patch("importlib.metadata.entry_points", return_value=[ep]) as discover:
        yield discover


@pytest.fixture
def make_vllm_config(tmp_path):
    BertConfig(
        architectures=["BertModel"], io_processor_plugin="model_config_plugin"
    ).save_pretrained(tmp_path)

    def make_config(plugin=None, *, trust_remote_code=False):
        args = EngineArgs(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            io_processor_plugin=plugin,
            trust_remote_code=trust_remote_code,
        )
        return VllmConfig(model_config=args.create_model_config())

    return make_config


def test_loading_missing_plugin(make_vllm_config, my_plugin_entry_points):
    config = make_vllm_config("missing_plugin")
    renderer = MagicMock(spec=BaseRenderer)

    with pytest.raises(ValueError, match="missing_plugin"):
        get_io_processor(config, renderer)


def test_loading_explicit_plugin(make_vllm_config, my_plugin_entry_points):
    config = make_vllm_config("my_plugin")
    renderer = MagicMock(spec=BaseRenderer)

    assert has_io_processor(config)
    assert isinstance(get_io_processor(config, renderer), DummyIOProcessor)


def test_explicit_init_plugin_overrides_configured_plugin(
    make_vllm_config, my_plugin_entry_points
):
    config = make_vllm_config("another_plugin")
    renderer = MagicMock(spec=BaseRenderer)

    result = get_io_processor(config, renderer, plugin_from_init="my_plugin")

    assert isinstance(result, DummyIOProcessor)


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_hf_config_does_not_select_io_processor(
    make_vllm_config, my_plugin_entry_points, trust_remote_code
):
    config = make_vllm_config(trust_remote_code=trust_remote_code)
    renderer = MagicMock(spec=BaseRenderer)

    assert not has_io_processor(config)
    assert get_io_processor(config, renderer) is None
    my_plugin_entry_points.assert_not_called()


@pytest.mark.parametrize(
    "plugin", ["terratorch_segmentation", "terratorch_tm_segmentation"]
)
def test_terratorch_plugin_requires_trust_before_discovery(
    make_vllm_config, my_plugin_entry_points, plugin
):
    config = make_vllm_config(plugin)
    renderer = MagicMock(spec=BaseRenderer)

    with pytest.raises(ValueError, match="trust_remote_code=True"):
        get_io_processor(config, renderer)

    my_plugin_entry_points.assert_not_called()


@pytest.mark.parametrize(
    "plugin", ["terratorch_segmentation", "terratorch_tm_segmentation"]
)
def test_explicit_terratorch_plugin_loads_with_trust(make_vllm_config, plugin):
    config = make_vllm_config(plugin, trust_remote_code=True)
    renderer = MagicMock(spec=BaseRenderer)
    qualname = f"{DummyIOProcessor.__module__}.{DummyIOProcessor.__qualname__}"

    with patch(
        "vllm.plugins.io_processors.load_plugins_by_group",
        return_value={plugin: lambda: qualname},
    ):
        assert isinstance(get_io_processor(config, renderer), DummyIOProcessor)


def test_terratorch_plugin_alias_requires_trust_before_import(make_vllm_config):
    config = make_vllm_config("segmentation")
    renderer = MagicMock(spec=BaseRenderer)
    qualname = (
        "terratorch.vllm.plugins.segmentation."
        "segmentation_io_processor.SegmentationIOProcessor"
    )
    with (
        patch(
            "vllm.plugins.io_processors.load_plugins_by_group",
            return_value={"segmentation": lambda: qualname},
        ),
        patch("vllm.plugins.io_processors.resolve_obj_by_qualname") as resolve,
    ):
        with pytest.raises(ValueError, match="trust_remote_code=True"):
            get_io_processor(config, renderer)
        resolve.assert_not_called()
