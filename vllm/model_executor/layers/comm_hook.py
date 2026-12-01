# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
from typing import Any

import torch
from torch import nn


class CommHook:
    """Wrap a linear forward and manage per-call communication state."""

    def __init__(self, module: nn.Module) -> None:
        self.module = module
        self.module_forward = module.forward
        self.__signature__ = inspect.signature(module.forward)
        self.reset()

    def reset(self) -> None:
        self.skip_gemm = False
        self._fused_gemm_output: torch.Tensor | None = None
        self.enable_sp = False
        self.run_fused = False
        self.fused_input: torch.Tensor | None = None
        self.num_tokens: int | None = None

    def set_fused_gemm_output(self, output: torch.Tensor) -> None:
        self._fused_gemm_output = output

    def consume_fused_gemm_output(self) -> torch.Tensor | None:
        output = self._fused_gemm_output
        self._fused_gemm_output = None
        return output

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.reset()
        try:
            args, kwargs = self.module.pre_comm_hook(self, args, kwargs)
            output = self.module_forward(*args, **kwargs)
            return self.module.post_comm_hook(self, output)
        finally:
            self.reset()
