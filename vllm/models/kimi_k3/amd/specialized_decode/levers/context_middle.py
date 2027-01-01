# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Overlap one local DSpark FC with the final C1 Pair4 publication."""

from contextlib import contextmanager

import torch

from vllm import envs
from vllm.triton_utils import tl, triton


def prepare(fc, linear):
    """Before FULL warmup. No allocation or stream creation at graph replay."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm
    from vllm.models.kimi_k3.amd.linear import KimiLinearModel
    from vllm.models.kimi_k3.amd.specialized_decode.levers.tpgather import (
        TPShardedFC,
    )

    model = getattr(linear, "model", None)
    if (
        type(model) is not KimiLinearModel
        or model.start_layer != 0
        or model.end_layer != 93
        or sorted(model.aux_hidden_state_layers) != [76, 80, 84, 88, 92]
        or type(fc) is not TPShardedFC
        or type(fc.quant_method) is not UnquantizedLinearMethod
        or getattr(fc.quant_method, "_gemm_impl", None) is not rocm_unquantized_gemm
        or "apply" in vars(fc.quant_method)
        or fc.weight.shape != (896, 35840)
        or fc.weight.dtype != torch.bfloat16
        or not fc.weight.is_cuda
        or fc.weight.device.index != torch.accelerator.current_device_index()
        or fc.weight.requires_grad
        or not fc.weight.is_contiguous()
        or fc.weight.is_neg()
        or fc.weight.data_ptr() % 16
        or envs.VLLM_BATCH_INVARIANT
        or torch.cuda.is_current_stream_capturing()
        or getattr(torch.nn.modules.module, "_global_forward_pre_hooks", None)
        or any(
            m._forward_hooks or m._forward_pre_hooks
            for m in (fc, *model.layers[92].modules())
        )
    ):
        return None
    return Projection(fc, model)


class Projection:
    """Owned only by context_cat.capture, never by a process-wide cache."""

    # Set on the one FULL capture only after the TP vote.
    bf16 = None

    def __init__(self, fc, model):
        self.fc = fc
        self.weight = fc.weight
        self.method = fc.quant_method
        self.gemm = self.method._gemm_impl
        self.address = fc.weight.data_ptr()
        self.model = model
        self.branch = torch.cuda.Stream(device=fc.weight.device)
        self.pending = None
        self.completed = None

        # Initialize the exact dispatch and stream's BLAS handle outside
        # capture. The dummy sources never alias persistent model buffers.
        rows = fc.weight.new_zeros((7, 8, 7168))
        aux = tuple(rows[:5].unbind())
        packed = self._pack(rows[5], rows[6], aux)
        with self._project(packed):
            pass

    def _same_fc(self):
        return (
            self.fc.weight is self.weight
            and self.weight.data_ptr() == self.address
            and self.fc.quant_method is self.method
            and self.method._gemm_impl is self.gemm
            and "apply" not in vars(self.method)
        )

    def _pack(self, prefix, delta, aux):
        packed = prefix.new_empty((8, 35840))
        _snapshot_pack[(80,)](
            *aux[:4], prefix, delta, aux[4], packed, num_warps=8, num_stages=2
        )
        return packed

    @contextmanager
    def _project(self, packed):
        # The main stream owns packed. Hold it until after the rejoin.
        # The output remains live through the target graph's LocalContext.
        main = torch.cuda.current_stream()
        self.branch.wait_stream(main)
        try:
            with torch.cuda.stream(self.branch):
                local = self.fc.quant_method.apply(self.fc, packed)
            yield local
        finally:
            main.wait_stream(self.branch)

    def arm(self, model, step, outputs, prefix, delta, bank, prior, *, packed=None):
        from vllm.models.kimi_k3.amd.specialized_decode.levers.context_cat import (
            _layout,
        )
        from vllm.models.kimi_k3.amd.specialized_decode.runtime import pull
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import DsaM1Layer

        out, aux = outputs
        last = step.kernels.get(92)
        if (
            model is not self.model
            or type(last) is not DsaM1Layer
            or last.layer is not model.layers[92]
            or last.next_run is not None
            or not last.score_ctas
            or not pull.supports(last, last.runner)
            or type(last.runner.pull) is not pull.PullRows
            or not last.runner.pull.fused
            or len(prior) != 4
            or len(aux) != 5
            or any(a is not b for a, b in zip(prior, aux[:4]))
            or not _layout(
                prefix,
                delta,
                bank,
                model.output_attn_res_norm.weight,
                model.output_attn_res_proj.weight.squeeze(0),
                out,
                aux,
            )
        ):
            return False
        dest = last.wrapper.indexer.topk_indices_buffer
        return self.pack(last.runner.pull, dest, out, aux, prefix, delta, packed=packed)

    def pack(self, state, dest, out, aux, prefix, delta, *, packed=None):
        main = torch.cuda.current_stream()
        if (
            self.pending is not None
            or self.completed is not None
            or not torch.cuda.is_current_stream_capturing()
            or self.branch == main
            or self.weight.device != main.device
            or self.weight.device != prefix.device
            or not self._same_fc()
            or any(
                x.data_ptr() < self.address + self.weight.numel() * 2
                and self.address < x.data_ptr() + x.numel() * 2
                for x in (prefix, delta, out, *aux)
            )
        ):
            return False
        # A final join writes both the snapshot and this private FC
        # operand before the next selector can start its stream branch.
        if packed is None:
            packed = self._pack(prefix, delta, aux)
        self.pending = (
            state,
            dest.data_ptr(),
            main.cuda_stream,
            out,
            tuple(aux),
            packed,
        )
        return True

    @contextmanager
    def publish(self, call, *, terminal=False):
        # try_publish already validated the stream, top-k buffers, score
        # shape and TP8 group. A terminal selector has transferred
        # the live row to its own K2 on this stream before branching.
        if self.pending is None:
            yield
            return
        (state, dest, stream, out, sources, packed), self.pending = self.pending, None
        if (
            call.state is not state
            or call.destination != dest
            or call.stream != stream
            or call.defer != terminal
            or (terminal and (call.pending is not None or call.published))
            or not state.fused
            or not self._same_fc()
        ):
            yield
            return
        if terminal and self.bf16 is not None and self.bf16.packed is packed:
            # Only the matching DSA 91 producer can supply the first two
            # parts. The target hook finishes the other two before replay
            # can expose local to the drafter.
            if not (
                torch.cuda.is_current_stream_capturing()
                and torch.cuda.current_stream().cuda_stream == stream
            ):
                raise RuntimeError("BF16 context lost its capture stream")
            yield self.bf16
            local = self.bf16.local
            self.bf16.packed = None
        else:
            with self._project(packed) as local:
                yield
        self.completed = (out, sources, local)

    def matches(self, out, aux):
        if self.completed is None:
            return False
        hidden, sources, _ = self.completed
        return (
            out is hidden
            and len(aux) == len(sources)
            and all(x is y for x, y in zip(aux, sources))
        )

    def take(self, fc, out, aux):
        valid = self.matches(out, aux) and fc is self.fc and self._same_fc()
        result, self.completed, self.pending = self.completed, None, None
        return result[2] if valid and result is not None else None


@triton.jit
def _snapshot_pack(a0, a1, a2, a3, src, delta, a4, packed):
    tile = tl.program_id(0)
    part = tile // 2
    col = part % 5
    row = part // 5
    x = (tile % 2) * 4096 + tl.arange(0, 4096)
    j = row * 7168 + x
    if col == 0:
        a = a0
    elif col == 1:
        a = a1
    elif col == 2:
        a = a2
    elif col == 3:
        a = a3
    else:
        a = src
    xs = tl.load(a + j, mask=x < 7168, other=0.0)
    if col == 4:
        ds = tl.load(delta + j, mask=x < 7168, other=0.0)
        xs = (xs.to(tl.float32) + ds.to(tl.float32)).to(tl.bfloat16)
        tl.store(a4 + j, xs, mask=x < 7168)
    tl.store(packed + part * 7168 + x, xs, mask=x < 7168)
