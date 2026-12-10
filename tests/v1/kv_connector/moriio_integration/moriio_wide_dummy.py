# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Widen the dummy weight init for the MoRIIO dummy-weight P/D test.

The dummy loader fills float weights in +-1e-3, which keeps every activation so
small that outputs barely depend on the input, so a wrong KV prefix would go
unnoticed. The P/D test names ``WideDummyWeights`` as each server's
``--worker-extension-cls``. Workers import it before they load the model, which
re-registers the ``dummy`` load format in every worker process with a loader
that fills 16/32-bit float weights in +-``MORIIO_DUMMY_WEIGHT_RANGE``; 8-bit
weights and scales keep the default init. The format keeps the name ``dummy``
so every config path that special-cases dummy weights still applies.

The test process itself never imports this module.
"""

import os
import time
from pathlib import Path

import torch
from torch import nn

from vllm.config import ModelConfig
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
from vllm.model_executor.model_loader.reload.utils import get_layer_tensors
from vllm.model_executor.model_loader.weight_utils import (
    initialize_single_dummy_weight,
)

_RANGE = float(os.environ["MORIIO_DUMMY_WEIGHT_RANGE"])


@register_model_loader("dummy")
class WideDummyModelLoader(DummyModelLoader):
    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        # DummyModelLoader.load_weights with a wider init for 16/32-bit floats.
        for layer in model.modules():
            info = get_layerwise_info(layer)
            if info.can_load():
                self._process_online_quant_layer(layer, info)
                continue
            for name, tensor in get_layer_tensors(layer).items():
                if name in layer._non_persistent_buffers_set:
                    continue
                if tensor.is_floating_point() and torch.finfo(tensor.dtype).bits >= 16:
                    initialize_single_dummy_weight(
                        tensor, low=-_RANGE, high=_RANGE, name=name
                    )
                else:
                    initialize_single_dummy_weight(tensor, name=name)


class WideDummyWeights:
    """Worker extension that only exists to import this module in workers."""


def _install_write_fault(directory: Path, *, hold: bool = False) -> None:
    """Fail or pause the external MoRI call after it posted real RDMA work."""
    from mori.io import IOEngine

    create_session = IOEngine.create_session

    class Session:
        def __init__(self, session):
            self.session = session

        def __getattr__(self, name):
            return getattr(self.session, name)

        def batch_write(self, *args):
            status = self.session.batch_write(*args)
            if (directory / "armed").exists():
                (directory / "posted").write_text(str(args[-1]))
                if not hold:
                    raise RuntimeError(
                        "injected failure after native MoRI WRITE submission"
                    )
                # Delay publication, not native completion: real RDMA may have
                # completed, but no terminal notification can reach decode yet.
                deadline = time.monotonic() + 90
                while not (directory / "release").exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("test did not release posted WRITE")
                    time.sleep(0.01)
            return status

    def faulty_session(engine, *args, **kwargs):
        return Session(create_session(engine, *args, **kwargs))

    IOEngine.create_session = faulty_session


if fault_dir := os.environ.get("MORIIO_TEST_WRITE_FAULT_DIR"):
    _install_write_fault(Path(fault_dir))

if hold_dir := os.environ.get("MORIIO_TEST_WRITE_HOLD_DIR"):
    _install_write_fault(Path(hold_dir), hold=True)
