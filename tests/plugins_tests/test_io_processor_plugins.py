# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from collections.abc import Sequence
from unittest.mock import MagicMock, patch

import pytest
from transformers import BertConfig

from vllm.config import VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.pooling.factories import init_pooling_io_processors
from vllm.inputs import PromptType
from vllm.outputs import PoolingRequestOutput
from vllm.plugins.io_processors import get_io_processor, has_io_processor
from vllm.plugins.io_processors.interface import IOProcessor
from vllm.renderers import renderer_from_config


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


def _plugin_entry_points(name="my_plugin", qualname=None):
    """Expose a test processor through the external entry point registry."""
    if qualname is None:
        qualname = f"{DummyIOProcessor.__module__}.{DummyIOProcessor.__qualname__}"
    ep = MagicMock()
    ep.name = name
    ep.value = qualname
    ep.load.return_value = lambda: qualname
    return patch("importlib.metadata.entry_points", return_value=[ep])


@pytest.fixture
def make_config_and_renderer(tmp_path, request):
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
        config = VllmConfig(model_config=args.create_model_config())
        renderer = renderer_from_config(config)
        request.addfinalizer(renderer.shutdown)
        return config, renderer

    return make_config


def test_loading_missing_plugin(make_config_and_renderer):
    config, renderer = make_config_and_renderer("missing_plugin")

    with _plugin_entry_points(), pytest.raises(ValueError, match="missing_plugin"):
        get_io_processor(config, renderer)


def test_loading_explicit_plugin(make_config_and_renderer):
    config, renderer = make_config_and_renderer("my_plugin")

    assert has_io_processor(config)
    with _plugin_entry_points():
        assert isinstance(get_io_processor(config, renderer), DummyIOProcessor)


def test_explicit_init_plugin_overrides_configured_plugin(make_config_and_renderer):
    config, renderer = make_config_and_renderer("another_plugin")

    with _plugin_entry_points():
        result = get_io_processor(config, renderer, plugin_from_init="my_plugin")

    assert isinstance(result, DummyIOProcessor)


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_hf_config_does_not_select_io_processor(
    make_config_and_renderer, trust_remote_code
):
    config, renderer = make_config_and_renderer(trust_remote_code=trust_remote_code)

    with _plugin_entry_points() as discover:
        assert not has_io_processor(config)
        assert get_io_processor(config, renderer) is None
        discover.assert_not_called()


def test_hf_config_does_not_register_plugin_task(make_config_and_renderer):
    config, renderer = make_config_and_renderer()

    processors = init_pooling_io_processors(("classify",), config, renderer, None)

    assert processors.keys() == {"classify"}


def test_llm_ignores_hf_config_plugin(vllm_runner):
    with (
        vllm_runner(
            "cross-encoder/ms-marco-TinyBERT-L-2-v2",
            runner="pooling",
            hf_overrides={"io_processor_plugin": "missing_plugin"},
            max_model_len=64,
            enforce_eager=True,
        ) as runner,
        pytest.raises(ValueError, match="No IOProcessor plugin installed"),
    ):
        runner.llm.encode("hello", pooling_task="plugin")


@pytest.mark.parametrize(
    "plugin", ["terratorch_segmentation", "terratorch_tm_segmentation"]
)
def test_terratorch_plugin_requires_trust_before_discovery(
    make_config_and_renderer, plugin
):
    config, renderer = make_config_and_renderer(plugin)

    with _plugin_entry_points() as discover:
        with pytest.raises(ValueError, match="trust_remote_code=True"):
            get_io_processor(config, renderer)
        discover.assert_not_called()


_TERRATORCH_MODULE = "terratorch.vllm.plugins.segmentation.segmentation_io_processor"
_TERRATORCH_CLASS = f"{_TERRATORCH_MODULE}.SegmentationIOProcessor"


@pytest.mark.parametrize(
    "plugin", ["terratorch_segmentation", "terratorch_tm_segmentation", "segmentation"]
)
def test_explicit_terratorch_plugin_loads_with_trust(make_config_and_renderer, plugin):
    config, renderer = make_config_and_renderer(plugin, trust_remote_code=True)
    module = MagicMock(SegmentationIOProcessor=DummyIOProcessor)

    with (
        _plugin_entry_points(plugin, _TERRATORCH_CLASS),
        patch.dict(sys.modules, {_TERRATORCH_MODULE: module}),
    ):
        assert isinstance(get_io_processor(config, renderer), DummyIOProcessor)


def test_terratorch_plugin_alias_requires_trust_before_import(make_config_and_renderer):
    config, renderer = make_config_and_renderer("segmentation")

    with (
        _plugin_entry_points("segmentation", _TERRATORCH_CLASS),
        patch("vllm.plugins.io_processors.resolve_obj_by_qualname") as resolve,
    ):
        with pytest.raises(ValueError, match="trust_remote_code=True"):
            get_io_processor(config, renderer)
        resolve.assert_not_called()
