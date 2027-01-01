# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture the C1 target vocabulary head as part of the target FULL graph."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.levers import context_cat, context_fc

logger = init_logger(__name__)


@dataclass
class TargetHead:
    model: Any
    linear: Any
    desc: Any
    hidden: torch.Tensor
    logits: torch.Tensor
    target_graph: torch.cuda.CUDAGraph
    token: object = field(default_factory=object)
    context: context_fc.LocalContext | None = None
    # Also retain the owning peer allocation, address table and shared bank.
    fan: Any = None
    # Optional native FC weights and FP32 partials outlive the capture hook.
    context_storage: Any = None
    # K31_CTX_EARLY: the external event recorded right after READY in
    # target_graph (None: the prep stream waits for the whole graph).
    ctx_event: Any = None

    def run(self, model, hidden: torch.Tensor) -> torch.Tensor:
        # The target graph already projected its own final hidden states.
        # Keep the eager health check before consuming this step's logits.
        if (
            model is not self.model
            or hidden.shape != self.hidden.shape
            or hidden.dtype != self.hidden.dtype
            or hidden.device != self.hidden.device
            or hidden.stride() != self.hidden.stride()
            or hidden.data_ptr() != self.hidden.data_ptr()
        ):
            raise RuntimeError("Kimi target replay lost its persistent input")
        self.linear.after_specialized_decode_step()
        return self.logits


def _linear(model):
    from vllm.models.kimi_k3.amd.linear import KimiLinearForCausalLM
    from vllm.models.kimi_k3.amd.model import KimiK3ForConditionalGeneration

    if type(model) is KimiK3ForConditionalGeneration:
        model = model.language_model
    if type(model) is KimiLinearForCausalLM:
        return model
    return None


def _head_with_pw() -> bool:
    """K31_HEAD_WITH_PW=1: keep the inline head next to breakable PW graphs."""
    import os

    return os.getenv("K31_HEAD_WITH_PW", "0") == "1"


def _full_target_forward(output) -> bool:
    """The FULL target warmup/capture: 8 rows, runtime mode not PIECEWISE."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    hidden = output[0]
    if hidden.ndim != 2 or hidden.shape[0] != 8:
        return False
    if not is_forward_context_available():
        return True
    return get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE


@contextmanager
def _append(manager, model, linear, desc, fan=None, group=None):
    split = None
    captured = None
    context = None
    fc = getattr(manager, "_sd_context_fc", None)

    def project(module, args, output):
        nonlocal captured, context
        if _head_with_pw() and not _full_target_forward(output):
            # Breakable PIECEWISE prefill warmups and captures run the same
            # module forward; only the 8-row FULL target forward is ours.
            return
        # Both the FULL warmup and capture use the same module forward.
        # Do not replace its outputs, which include the drafter's aux rows.
        hidden = output[0]
        assert hidden.shape == (8, 7168) and hidden.dtype == torch.bfloat16
        local = context_fc.project(fc, output) if fc is not None else None
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and fan is not None:
            from vllm.models.kimi_k3.amd import akr_final

            if fan.mx is not getattr(linear, "_k31_native_head", None):
                raise RuntimeError("Kimi target vocabulary owner changed")
            # Exactly _project_target_logits' RMS decision. The identity
            # processor and BF16 word parity were checked before capture.
            if not akr_final.applied(linear.model):
                hidden = linear.model.norm(hidden, None)
            if split is not None and local is not None and local.local is split.local:
                logits = fan.project(linear.lm_head, hidden, context=split)
                logger.info("K31_BF16_CONTEXT_FC captured DSA 91, 92 and target READY")
            else:
                logits = fan.project(linear.lm_head, hidden)
        else:
            logits = linear._project_target_logits(hidden)
        if capturing:
            assert captured is None and logits.shape == (8, 163840)
            captured = logits
            context = local

    # The hook also compiles the projection during warmup. It exists only
    # during the one target capture, never on dynamic, draft, or eager calls.
    with context_cat.capture(fc, model, linear), model.register_forward_hook(project):
        # FAN and NF12 have already been admitted unanimously. The
        # agreement below also covers ranks without a usable FC layout.
        if group is not None and fan is not None and fan.packed is not None:
            from . import bf16_context

            split = bf16_context.setup(linear, fan, group)
        from . import ready_fold

        ready = None
        if ready_fold.enabled():
            norm = getattr(linear.model, "output_attn_res_norm", None)
            eps = getattr(norm, "variance_epsilon", None)
            if isinstance(eps, float):
                ready = ready_fold.arm(fan, split, eps)
                context_cat.arm_ready(ready)
        yield
        if ready is not None and ready.folded:
            raise RuntimeError("K31_READY_FOLD published READY without its head")
        if ready is not None and ready.heads:
            logger.info("K31_READY_FOLD moved READY into the final AttnRes launch")
    # DSA 91 can be captured even when a later identity check takes
    # the BLAS fallback. Its descriptor still names both allocations.
    storage = (split.bank, split.parts) if split is not None and split.used else None
    ctx_event = getattr(split, "ready_event", None) if storage is not None else None
    if captured is None:
        if storage is not None:
            raise RuntimeError("BF16 context lost its graph owner")
        logger.info("Kimi target head hook did not capture a projection")
        return
    # Retain the output, so later graphs sharing the pool cannot reuse its
    # allocation. Sampling consumes it before the next target graph replay.
    manager._sd_target_head = TargetHead(
        model,
        linear,
        desc,
        manager.hidden_states[:8],
        captured,
        manager.graphs[desc],
        context=context,
        fan=fan,
        context_storage=storage,
        ctx_event=ctx_event if context is not None else None,
    )
    if context is not None:
        logger.info("K31_CONTEXT_FC captured the local DSpark projection")
    logger.info("Kimi target graph includes the TP8 vocabulary head")


@contextmanager
def capture(manager, model, has_lora: bool, has_aux: bool):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.models.kimi_k3.amd.specialized_decode.levers import LOGITSAG, lever_on
    from vllm.models.kimi_k3.amd.specialized_decode.levers.tpgather import (
        _tp_aiter_comm,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    linear = _linear(model)
    comm = _tp_aiter_comm()
    tp = get_tp_group()
    parallel = manager.vllm_config.parallel_config
    (desc,) = manager._capture_descs[CUDAGraphMode.FULL]
    eligible = (
        not has_lora
        and has_aux
        and (not manager._capture_descs.get(CUDAGraphMode.PIECEWISE) or _head_with_pw())
        and parallel.data_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and tp.world_size == 8
        and lever_on(LOGITSAG)
        and comm is not None
        and comm.registers_graph_buffers
        and linear is not None
        and "compute_logits" not in vars(model)
        and "compute_logits" not in vars(linear)
        and not getattr(linear, "_akr_lmhead", False)
        and linear.logits_processor.use_all_gather
        and linear.logits_processor.org_vocab_size == 163840
        and linear.lm_head.tp_size == 8
        and linear.lm_head.weight.shape == (20480, 7168)
        and linear.lm_head.weight.dtype == torch.bfloat16
    )
    if not tp_agree(eligible, tp.cpu_group):
        logger.info("Kimi target head graph skipped for unsupported layout")
        yield
        return
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import head_fan

    fan = head_fan.setup(linear, tp)
    with _append(manager, model, linear, desc, fan, tp.cpu_group):
        yield


def select(manager, batch, desc):
    head = getattr(manager, "_sd_target_head", None)
    if (
        head is not None
        and desc == head.desc
        and manager.graphs.get(desc) is head.target_graph
        and batch.num_tokens == 8
        and batch.num_reqs == 1
        and batch.num_draft_tokens == 7
        and batch.logits_indices.shape == (8,)
    ):
        # The batch can outlive manager.release_graphs(). Keep only a tag,
        # never a graph, its IPC registration or its model weights.
        return head.token
    return None


def for_batch(manager, batch):
    head = getattr(manager, "_sd_target_head", None)
    if (
        head is not None
        and getattr(batch, "_sd_head_token", None) is head.token
        and manager.graphs.get(head.desc) is head.target_graph
    ):
        return head
    return None
