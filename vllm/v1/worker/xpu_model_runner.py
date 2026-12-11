# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import contextmanager
from functools import partial

import torch

from vllm.config import VllmConfig
from vllm.utils.torch_utils import (
    make_current_stream_tracking_context,
    make_current_stream_tracking_setter,
)
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.mm_encoder_model_runner import MMEncoderModelRunner


class XPUModelRunner(GPUModelRunner):
    """A model runner for XPU devices."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        with _torch_cuda_wrapper():
            super().__init__(vllm_config, device)


class XPUMMEncoderModelRunner(MMEncoderModelRunner):
    """An encoder-only model runner for XPU devices."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        with _torch_cuda_wrapper():
            super().__init__(vllm_config, device)


class _XpuEvent(torch.xpu.Event):
    """A class (not a function) so `torch.cuda.Event | None` annotations work.
    torch.xpu.Event does not accept the `blocking` or `external` kwargs that
    torch.cuda.Event supports, so drop them."""

    def __new__(cls, *args, blocking=None, external=None, **kwargs):
        return super().__new__(cls, *args, **kwargs)


@contextmanager
def _torch_cuda_wrapper():
    # Replace cuda APIs with xpu APIs. Each callable gets its own functools.partial
    # so it is not the same object as torch.xpu.* (Torch Dynamo _get_handlers()
    # asserts on duplicate registration when cuda aliases xpu directly).
    torch.cuda.Stream = torch.xpu.Stream
    torch.cuda.default_stream = partial(torch.xpu.current_stream)
    torch.cuda.current_stream = partial(torch.xpu.current_stream)
    torch.cuda.stream = make_current_stream_tracking_context(torch.xpu.set_stream)
    torch.cuda.set_stream = make_current_stream_tracking_setter(torch.xpu.set_stream)

    torch.cuda.Event = _XpuEvent
    torch.cuda.graph = partial(torch.xpu.graph)
    torch.cuda.CUDAGraph = torch.xpu.XPUGraph
    torch.cuda.graph_pool_handle = partial(torch.xpu.graph_pool_handle)
    torch.cuda.is_current_stream_capturing = torch.xpu.is_current_stream_capturing
    yield
