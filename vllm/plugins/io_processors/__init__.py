# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging

from vllm.config import VllmConfig
from vllm.plugins import IO_PROCESSOR_PLUGINS_GROUP, load_plugins_by_group
from vllm.plugins.io_processors.interface import IOProcessor
from vllm.renderers import BaseRenderer
from vllm.utils.import_utils import resolve_obj_by_qualname

logger = logging.getLogger(__name__)

_TERRATORCH_SEGMENTATION_PLUGINS = frozenset(
    {"terratorch_segmentation", "terratorch_tm_segmentation"}
)


def has_io_processor(
    vllm_config: VllmConfig,
    plugin_from_init: str | None = None,
) -> bool:
    return bool(plugin_from_init or vllm_config.model_config.io_processor_plugin)


def _require_terratorch_plugin_trust(vllm_config: VllmConfig) -> None:
    if not vllm_config.model_config.trust_remote_code:
        raise ValueError(
            "TerraTorch segmentation plugins can execute code from the model "
            "configuration. Only load trusted models with trust_remote_code=True "
            "(--trust-remote-code)."
        )


def get_io_processor(
    vllm_config: VllmConfig,
    renderer: BaseRenderer,
    plugin_from_init: str | None = None,
) -> IOProcessor | None:
    # Input.Output processors are loaded as plugins under the
    # 'vllm.io_processor_plugins' group. Similar to platform
    # plugins, these plugins register a function that returns the class
    # name for the processor to install.

    model_plugin = plugin_from_init or vllm_config.model_config.io_processor_plugin
    if not model_plugin:
        logger.debug("No IOProcessor plugin explicitly selected")
        return None

    if model_plugin in _TERRATORCH_SEGMENTATION_PLUGINS:
        _require_terratorch_plugin_trust(vllm_config)

    logger.debug("IOProcessor plugin to be loaded %s", model_plugin)

    # Load all installed plugin in the group
    multimodal_data_processor_plugins = load_plugins_by_group(
        IO_PROCESSOR_PLUGINS_GROUP
    )

    loadable_plugins = {}
    for name, func in multimodal_data_processor_plugins.items():
        try:
            assert callable(func)
            processor_cls_qualname = func()
            if processor_cls_qualname is not None:
                loadable_plugins[name] = processor_cls_qualname
        except Exception:
            logger.warning("Failed to load plugin %s.", name, exc_info=True)

    num_available_plugins = len(loadable_plugins.keys())
    if num_available_plugins == 0:
        raise ValueError(
            f"No IOProcessor plugins installed but one is required ({model_plugin})."
        )

    if model_plugin not in loadable_plugins:
        raise ValueError(
            f"The model requires the '{model_plugin}' IO Processor plugin "
            "but it is not installed. "
            f"Available plugins: {list(loadable_plugins.keys())}"
        )

    plugin_class = loadable_plugins[model_plugin]
    if plugin_class.startswith("terratorch.vllm.plugins.segmentation."):
        _require_terratorch_plugin_trust(vllm_config)
    activated_plugin_cls = resolve_obj_by_qualname(plugin_class)

    return activated_plugin_cls(vllm_config, renderer)
