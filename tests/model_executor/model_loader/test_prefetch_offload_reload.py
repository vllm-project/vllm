# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for layerwise reload with PrefetchOffloader."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from vllm.model_executor.model_loader.reload import layerwise
from vllm.model_executor.offloader import PrefetchOffloader


def test_copy_and_restore_writes_offloaded_param_to_cpu_storage():
    offloaded_param = SimpleNamespace(data=MagicMock())
    resident_param = SimpleNamespace(data=MagicMock())
    cpu_storage = MagicMock()
    new_offloaded = object()
    new_resident = object()

    layer = SimpleNamespace(
        offloaded=new_offloaded,
        resident=new_resident,
        _buffers={},
    )
    info = SimpleNamespace(
        kernel_tensors=(
            {"offloaded": offloaded_param, "resident": resident_param},
            {},
        ),
        kernel_non_persistent_buffers=set(),
        loaded_weights=[],
    )

    offloader = MagicMock(spec=PrefetchOffloader)
    offloader.get_cpu_storage.side_effect = lambda p: (
        cpu_storage if p is offloaded_param else None
    )

    with (
        patch.object(layerwise, "get_offloader", return_value=offloader),
        patch.object(layerwise, "_place_kernel_tensors") as place_mock,
    ):
        layerwise._copy_and_restore_kernel_tensors(layer, info)

    cpu_storage.copy_.assert_called_once_with(new_offloaded)
    offloaded_param.data.copy_.assert_not_called()
    resident_param.data.copy_.assert_called_once_with(new_resident)
    place_mock.assert_called_once_with(layer, info)


def test_finalize_layerwise_reload_reprefetches_prefetch_offloader():
    model = object()
    model_config = object()
    offloader = MagicMock(spec=PrefetchOffloader)

    with (
        patch.object(layerwise, "finalize_layerwise_processing") as proc_mock,
        patch.object(layerwise, "finalize_model_weights") as weights_mock,
        patch.object(layerwise, "get_offloader", return_value=offloader),
    ):
        layerwise.finalize_layerwise_reload(model, model_config)

    proc_mock.assert_called_once_with(model, model_config)
    weights_mock.assert_called_once_with(model)
    offloader.prefetch_initial.assert_called_once()


def test_prefetch_initial_skips_before_buffer_pool_init():
    offloader = PrefetchOffloader.__new__(PrefetchOffloader)
    offloader.buffer_pool = None
    offloader.prefetch_step = 2
    module_offloader = MagicMock()
    offloader.module_offloaders = [module_offloader]

    offloader.prefetch_initial()

    module_offloader.start_onload_to_static.assert_not_called()
