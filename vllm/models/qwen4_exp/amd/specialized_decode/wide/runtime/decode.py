# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Qwen3.8-Flash-Next specialized decode executor: `plan` decides once a step,
`run` runs the whole forward on the wide kernels (`wide.layer`).

`Qwen4ExpModelState` builds it once the weights are loaded: every kernel of every
width compiles before memory profiling and graph capture. Weight reloads are not
supported.

The embedding, the PLE layer, the QSA attention and the final mixer stay vLLM's. The
kernels keep the multi-stream state materialized, where stock defers each combine to
the next mix with the same bf16 rounding, so those read a plain state."""

from typing import Any, NamedTuple

import torch

from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import (
    get_forward_context,
    in_piecewise_cudagraph,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layer as K
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import NAME, DecodeConfig
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.guards import (
    FailStop,
    cache_reasons,
    model_reasons,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.layers import (
    Launcher,
    qsa_core,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.routing import (
    step_reason,
)

logger = init_logger(__name__)


class Step(NamedTuple):
    """A planned step: `width` rows, one decode token a request."""

    width: int
    attn_metadata: dict[str, Any]  # by layer name


def agree(reasons: list[str], group, what: str) -> None:
    """Raises on every TP rank if any rank has `reasons`: a rank that refused
    alone would leave the others spinning in-kernel."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.peer import tp_agree

    if not tp_agree(not reasons, group):
        why = "; ".join(reasons) if reasons else "another TP rank refused"
        raise ValueError(
            f"{NAME} does not support {what}: {why} (without --monokernel, "
            "vLLM's decode runs)"
        )


class SpecializedDecode:
    """The executor over one `Qwen4ExpModel`: builds the launch state, binds
    it to each KV cache and plans and runs every decode step."""

    name = NAME
    launch: Any

    def __init__(self, model, config: DecodeConfig):
        tp = get_tp_group()
        agree(model_reasons(model, tp.world_size), tp.cpu_group, "the loaded model")
        dev = model.embed_tokens.weight.device
        launch = Launcher(
            model, config, tp.world_size, tp.rank_in_group, tp.cpu_group, dev
        )
        self._start(model, config, launch)
        builds = self._compile(config.widths)
        logger.info(
            "%s: %d layers, widths %s, %d builds, %d launches a step; other "
            "steps run vLLM's decode",
            NAME,
            len(model.layers),
            ",".join(map(str, config.widths)),
            builds,
            launch.launches,
        )

    def _start(self, model, config: DecodeConfig, launch) -> None:
        """What every step reads and counts, for any launch state."""
        tp = get_tp_group()
        self.model, self.config, self.launch = model, config, launch
        self.gdn_prefix = next(
            ly.linear_attn.prefix
            for ly in model.layers
            if ly.layer_type == "linear_attention"
        )
        self.failstop = FailStop(
            self.name,
            launch.health,
            tp.rank_in_group,
            tp.world_size,
            tp.cpu_group,
        )
        self._kv: tuple[int, int] | None = None
        self.steps = 0
        # the epoch at the last LOG_EVERY step, copied without blocking
        self.counted = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.counted_event: torch.cuda.Event | None = None
        self.counted_at = 0

    def layer_launcher(self) -> Launcher:
        """The launcher of `wide.layer`'s kernels, which `run` and `_compile` use."""
        return self.launch

    def _compile(self, widths) -> int:
        """Compiles every build of `wide.layer` that steps of `widths` rows launch;
        their number."""
        builds, la = set(), self.layer_launcher()
        for rows in widths:
            stats = True
            for layer in self.model.layers:
                stats |= layer.ple is not None
                builds.update(la.keys(layer, rows, stats))
                stats = False
        for key in sorted(builds, key=repr):
            K.compile_only(key)
        return len(builds)

    def _kv_key(self) -> tuple[int, int] | None:
        """What the launches hold of the first GDN layer's recurrent state: its
        address and slot stride. None before a KV cache is bound."""
        layer = next(
            ly for ly in self.model.layers if ly.layer_type == "linear_attention"
        )
        state = layer.linear_attn.kv_cache
        if not isinstance(state, (list, tuple)) or len(state) != 2:
            return None
        if state[1].numel() == 0:
            return None
        return state[1].data_ptr(), state[1].stride(0)

    def bind_caches(self) -> None:
        """Checks the GDN states vLLM just bound (the CUDA-graph memory
        profiling cache, then the real one) and binds them."""
        self._kv = None
        if self._kv_key() is None:
            return
        tp = get_tp_group()
        agree(cache_reasons(self.model, tp.world_size), tp.cpu_group, "the KV caches")
        self.launch.bind_caches()
        self._kv = self._kv_key()

    def plan(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors,
    ) -> Step | None:
        """This step's plan, or None to run vLLM's forward: for stage inputs, before a
        KV cache is bound, for PIECEWISE steps (their graphs serve the prefills of that
        size), at a width without a build, and for anything but a pure decode step.

        Every predicate is the same on all TP ranks. Under FULL graphs this runs at
        capture only; a replay with fewer requests pads rows with NULL_BLOCK_ID state
        slots, which the kernels leave alone."""
        if intermediate_tensors is not None or self._kv is None or input_ids is None:
            return None
        # the kernels do not return the layers' (auxiliary) hidden states
        if self.model.aux_hidden_state_layers:
            return None
        if not is_forward_context_available() or in_piecewise_cudagraph():
            return None
        width = input_ids.size(0)
        if width not in self.config.widths:
            return None
        md = get_forward_context().attn_metadata
        if step_reason(md, self.gdn_prefix, width) is not None:
            return None
        assert isinstance(md, dict)  # by `step_reason`
        if self._kv_key() != self._kv:
            raise RuntimeError(
                f"{self.name}: the KV cache was re-bound without bind_caches "
                "(ModelState.initialize_kv_cache)"
            )
        logger.info_once("%s: first specialized step (%d rows)", self.name, width)
        return Step(width, md)

    @staticmethod
    def capture_warmup() -> bool:
        """Whether this eager step warms up a CUDA graph capture (every row is
        padding). A PIECEWISE graph of this size captures vLLM's forward, which
        then has to run in the warm-up as well."""
        ctx = get_forward_context()
        return (
            ctx.cudagraph_runtime_mode == CUDAGraphMode.NONE
            and ctx.is_padding is not None
            and bool(ctx.is_padding.all())
        )

    def run(
        self,
        step: Step,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> torch.Tensor:
        """`Qwen4ExpModel.forward` of a planned step -> the final mixer's
        hidden states [S, H]. `inputs_embeds`: the multimodal wrapper's
        embeddings of the step's tokens (decode rows are sampled text tokens,
        so the token embeddings), else None."""
        model, la, md = self.model, self.layer_launcher(), step.attn_metadata
        rows = step.width
        la.epoch.add_(1)
        if inputs_embeds is None:
            inputs_embeds = model.embed_input_ids(input_ids)
        state = inputs_embeds.repeat(1, L.HC)
        x = la.x[:rows]
        seq, stats = 0, True
        for i, layer in enumerate(model.layers):
            if layer.ple is not None:
                state = layer.ple(state, input_ids, query_start_loc, ngram_context)
                stats = True
            keys = la.keys(layer, rows, stats)
            dyn = {"state": state, "x": x}
            if layer.layer_type == "linear_attention":
                dyn["st_idx"] = md[
                    layer.linear_attn.prefix
                ].non_spec_state_indices_tensor
                seq = la.launch(keys[0], i, seq, dyn)
            else:
                seq = la.launch(keys[0], i, seq, dyn)
                attn, gate = qsa_core(
                    layer.self_attn, x, la.qkv[:rows], la.ixqk[:rows], positions
                )
                seq = la.launch(keys[1], i, seq, dyn | {"attn": attn, "gate": gate})
            stats = False
        _, h, _ = model.hyper_connection_mixer.mix(state)
        return h

    LOG_EVERY = 1024

    def after_step(self) -> None:
        """Once per sampled step, on every rank, also under graph replay
        (`Qwen4ExpModelState.postprocess_state`). Raises on every rank once a
        rank gave up an in-kernel wait. Every LOG_EVERY steps it logs how many
        steps ran on the kernels: the epoch, copied without a host sync, so the
        count is LOG_EVERY steps old."""
        self.failstop.after_step()
        self.steps += 1
        if self.steps % self.LOG_EVERY:
            return
        if self.counted_event is not None and self.counted_event.query():
            logger.info(
                "%s: %d specialized steps of %d",
                self.name,
                int(self.counted[0]),
                self.counted_at,
            )
        self.counted.copy_(self.launch.epoch[:1], non_blocking=True)
        self.counted_event = torch.cuda.Event()
        self.counted_event.record()
        self.counted_at = self.steps
