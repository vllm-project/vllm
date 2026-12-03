# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass
class SPExecutionContext:
    """Execution state owned by one module forward call."""

    num_tokens: int | None = None
    sp_active: bool = False
    skip_gemm: bool = False
    skip_tp_reduce: bool = False
    skip_reduce_scatter: bool = False
    fused_input: torch.Tensor | None = None
    fused_output: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def set_fused_gemm_output(self, output: torch.Tensor) -> None:
        self.fused_output = output
        self.skip_gemm = True

    def consume_fused_gemm_output(self) -> torch.Tensor | None:
        output = self.fused_output
        self.fused_output = None
        return output


PreCommHook = Callable[
    [nn.Module, SPExecutionContext, tuple[Any, ...], dict[str, Any]],
    tuple[tuple[Any, ...], dict[str, Any]] | None,
]
PostCommHook = Callable[[nn.Module, SPExecutionContext, Any], Any]

_current_context: ContextVar[SPExecutionContext | None] = ContextVar(
    "sp_execution_context", default=None
)


class CommHook:
    """Wrap a module forward with per-call communication hooks."""

    def __init__(self, module: nn.Module) -> None:
        self.module = module
        self.module_forward = module.forward
        signature = inspect.signature(module.forward)
        self._forward_accepts_context = "_sp_execution_context" in signature.parameters
        self.__signature__ = signature.replace(
            parameters=[
                parameter
                for name, parameter in signature.parameters.items()
                if name != "_sp_execution_context"
            ]
        )
        self._pre_hook: PreCommHook | None = None
        self._post_hook: PostCommHook | None = None
        self._sp_num_tokens: Callable[[], int | None] | None = None
        self._configured = False

    @classmethod
    def install(cls, module: nn.Module) -> "CommHook":
        comm_hook = cls(module)
        object.__setattr__(module, "comm_hook", comm_hook)
        object.__setattr__(module, "forward", comm_hook)
        return comm_hook

    def configure(
        self,
        pre_hook: PreCommHook | None,
        post_hook: PostCommHook | None,
        sp_num_tokens: Callable[[], int | None],
    ) -> None:
        if self._configured:
            raise RuntimeError("SP communication hooks are already configured")
        self._pre_hook = pre_hook
        self._post_hook = post_hook
        self._sp_num_tokens = sp_num_tokens
        self._configured = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        parent = _current_context.get()
        num_tokens = self._sp_num_tokens() if self._sp_num_tokens else None
        if num_tokens is None and parent is not None:
            num_tokens = parent.num_tokens
        context = SPExecutionContext(
            num_tokens=num_tokens,
            sp_active=parent is not None and parent.sp_active,
        )
        token = _current_context.set(context)
        try:
            if self._pre_hook is not None:
                result = self._pre_hook(self.module, context, args, kwargs)
            else:
                result = None
            if result is not None:
                args, kwargs = result

            if self._forward_accepts_context:
                kwargs = {**kwargs, "_sp_execution_context": context}
            output = self.module_forward(*args, **kwargs)

            if self._post_hook is not None:
                result = self._post_hook(self.module, context, output)
                return output if result is None else result
            return output
        finally:
            _current_context.reset(token)
