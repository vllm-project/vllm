# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DFlash2 draft layers of Muse Spark as one FlyDSL launch a step (`--monokernel`).

A draft step of 1 or 2 requests (8 query rows each) runs the 5 layers and the final
norm of `DFlash2Qwen3Model` as one launch of `kernels/dflash2.py`; any other step runs
the stock layers. The contract is the target monokernel's (README.md): weights read in
place, one IPC peer buffer a rank and build allocated at load time, fixed launch
arguments (FULL CUDA graphs capture the launch), the draft KV cache group's block table,
sequence lengths and slot mapping through one table a step shape, and health words that
the target's `compute_logits` checks. Every rank takes the same path: the decision
reads only the static deployment and the step's shape.
"""

from types import ModuleType
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

from .decoder import (
    BF16_KV_DTYPES,
    FP8_KV_DTYPES,
    KV_BLOCK_SIZE,
    NUM_CUS,
    WORLD_SIZE,
    HealthWords,
    register_health_check,
)
from .decoder import config_refusals as target_config_refusals
from .peer import PeerBuffer

logger = init_logger(__name__)

BLOCK_ROWS = 8  # query rows a request
BUILDS = (8, 16)  # rows of a build
LAYERS = 5
HIDDEN, INTERMEDIATE, HEAD_DIM, WINDOW = 8192, 28672, 128, 2048

# The draft shape kernels/dflash2.py is specialized for.
CONFIG: dict[str, float] = {
    "hidden_size": HIDDEN,
    "intermediate_size": INTERMEDIATE,
    "head_dim": HEAD_DIM,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "num_hidden_layers": LAYERS,
    "rms_norm_eps": 1e-5,
}
DFLASH_CONFIG = {"conv_kernel_size": 2, "conv_group_size": 16}


def config_refusals(config: Any) -> list[str]:
    reasons = []
    for name, want in CONFIG.items():
        got = getattr(config, name, None)
        if not isinstance(got, (int, float)) or abs(got - want) > 1e-12 * want:
            reasons.append(f"draft config.{name}={got} (kernel: {want})")
    draft = getattr(config, "dflash_config", None) or {}
    for name, value in DFLASH_CONFIG.items():
        if draft.get(name) != value:
            reasons.append(
                f"draft dflash_config.{name}={draft.get(name)} (kernel: {value})"
            )
    if getattr(config, "attention_bias", False):
        reasons.append("draft attention bias")
    if getattr(config, "hidden_act", None) != "silu":
        reasons.append(f"draft hidden_act={getattr(config, 'hidden_act', None)}")
    return reasons


def _weights(layer: nn.Module, tp: int) -> list[tuple[str, torch.Tensor, tuple]]:
    """A layer's row of the kernel's weight table: name, tensor, shape on this rank."""
    attn, mlp = layer.self_attn, layer.mlp
    q, kv, ff = HIDDEN // tp, 2 * HEAD_DIM, INTERMEDIATE // tp
    out = []
    for norm, conv, name in (
        (layer.input_layernorm, layer.attention_conv, "attention"),
        (layer.post_attention_layernorm, layer.mlp_conv, "mlp"),
    ):
        out += [
            (f"{name} norm", norm.weight, (HIDDEN,)),
            (
                f"{name}_conv.kernel_projection",
                conv.kernel_projection.weight,
                (2048, HIDDEN),
            ),
            (f"{name}_conv.base_kernel", conv.base_kernel, (2, 2, HIDDEN)),
        ]
    return out + [
        ("qkv_proj", attn.qkv_proj.weight, (q + kv, HIDDEN)),
        ("q_norm", attn.q_norm.weight, (HEAD_DIM,)),
        ("k_norm", attn.k_norm.weight, (HEAD_DIM,)),
        ("o_proj", attn.o_proj.weight, (HIDDEN, q)),
        ("gate_up_proj", mlp.gate_up_proj.weight, (2 * ff, HIDDEN)),
        ("down_proj", mlp.down_proj.weight, (HIDDEN, ff)),
    ]


def layer_refusals(model: nn.Module, tp: int) -> list[str]:
    """Module and tensor guards of the draft layers."""
    if len(model.layers) != LAYERS:
        return [f"{len(model.layers)} draft layers"]
    bad = []
    kv_dtypes = {layer.self_attn.attn.kv_cache_dtype for layer in model.layers}
    if not (kv_dtypes <= set(BF16_KV_DTYPES) or kv_dtypes <= set(FP8_KV_DTYPES)):
        bad.append(f"draft KV cache dtypes {sorted(kv_dtypes)} (kernel: bf16, fp8)")
    for i, layer in enumerate(model.layers):
        attn = layer.self_attn
        if attn.causal or attn.sliding_window != WINDOW:
            bad.append(
                f"draft layer {i}: causal={attn.causal} window={attn.sliding_window}"
            )
        if attn.v_scale is not None or attn.attention_sink_bias is not None:
            bad.append(f"draft layer {i}: value scale or attention sinks")
        rope = attn.rotary_emb
        if (
            type(rope) is not RotaryEmbedding
            or not rope.is_neox_style
            or rope.rotary_dim != HEAD_DIM
            or rope.cos_sin_cache.dtype != torch.bfloat16
        ):
            bad.append(f"draft layer {i}: RoPE")
        for name, w, shape in _weights(layer, tp):
            if (
                tuple(w.shape) != shape
                or w.dtype != torch.bfloat16
                or not w.is_contiguous()
            ):
                bad.append(
                    f"draft layer {i}: {name} {tuple(w.shape)} {w.dtype}, "
                    f"strides {w.stride()}"
                )
    w = model.norm.weight
    if tuple(w.shape) != (HIDDEN,) or w.dtype != torch.bfloat16:
        bad.append(f"draft final norm {tuple(w.shape)} {w.dtype}")
    return bad


def static_refusals(lm: nn.Module, vllm_config: Any, tp: int) -> list[str]:
    """Every reason this deployment cannot run the draft kernel; empty = supported."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return ["not ROCm"]
    from vllm.platforms.rocm import on_gfx950

    reasons = [] if on_gfx950() else ["not gfx950"]
    cus = torch.cuda.get_device_properties(
        torch.accelerator.current_device_index()
    ).multi_processor_count
    if cus != NUM_CUS:
        reasons.append(f"{cus} CUs (kernel: {NUM_CUS})")
    if tp != WORLD_SIZE:
        reasons.append(f"draft tensor_parallel_size={tp} (kernel: {WORLD_SIZE})")
    spec = vllm_config.speculative_config
    if spec is None or spec.num_speculative_tokens != BLOCK_ROWS - 1:
        reasons.append(f"needs {BLOCK_ROWS - 1} draft tokens")
    block_size = vllm_config.cache_config.block_size
    if block_size != KV_BLOCK_SIZE:
        reasons.append(f"kv_cache_block_size={block_size} (kernel: {KV_BLOCK_SIZE})")
    if target_config_refusals(vllm_config.model_config.hf_text_config):
        reasons.append("the target does not run the Muse Spark monokernel")
    return reasons + config_refusals(lm.config) or layer_refusals(lm.model, tp)


def kv_cache_refusal(kv: torch.Tensor, kv_fp8: bool) -> str | None:
    """Pages `[block][1][16 tokens][K 128 | V 128]`, bf16 or e4m3."""
    if kv.numel() == 0:
        return "kv:unbound"
    dtypes = (torch.uint8, torch.float8_e4m3fn) if kv_fp8 else (torch.bfloat16,)
    if kv.dtype not in dtypes:
        return f"kv:{kv.dtype}"
    if tuple(kv.shape[1:]) != (1, KV_BLOCK_SIZE, 2 * HEAD_DIM):
        return f"kv:shape{tuple(kv.shape)}"
    if tuple(kv.stride()[2:]) != (2 * HEAD_DIM, 1):
        return f"kv:stride{tuple(kv.stride())}"
    return None


class _Build:
    """The launcher and persistent buffers of one build (S rows)."""

    def __init__(
        self,
        kernel: ModuleType,
        S: int,
        kv_fp8: bool,
        device: torch.device,
        group: Any,
        health: torch.Tensor,
    ) -> None:
        self.launch = kernel.build(kernel.Build(S=S, kv_fp8=kv_fp8))
        self.peers = PeerBuffer(kernel.peer_layout(S)[1] + 256, group)
        self.scratch = torch.zeros(
            kernel.scratch_layout(S)[1] // 4, dtype=torch.int32, device=device
        )
        self.epoch = torch.zeros(4, dtype=torch.int32, device=device)
        self.health = health
        self.peer_table = torch.tensor(
            self.peers.pointers, dtype=torch.int64, device=device
        )


class DFlash2Drafter:
    """Runs the draft layers of eligible DFlash2 draft steps as one launch."""

    def __init__(
        self,
        model: nn.Module,
        kernel: ModuleType,
        rank: int,
        group: Any,
        device: torch.device,
        kv_fp8: bool,
    ) -> None:
        self.rank, self.device, self.kv_fp8 = rank, device, kv_fp8
        self.layer_names = [layer.self_attn.attn.layer_name for layer in model.layers]
        self.cos_sin = model.layers[0].self_attn.rotary_emb.cos_sin_cache
        self.weight_table = torch.zeros(
            LAYERS + 1, kernel.TAB_WORDS, dtype=torch.int64, device=device
        )
        self.refresh_weights(model)
        self.health = HealthWords(
            "Muse Spark DFlash2 drafter",
            rank,
            dict.fromkeys(BUILDS, kernel.HEALTH_WORDS),
            device,
        )
        self.builds = {
            S: _Build(kernel, S, kv_fp8, device, group, self.health.rows[S])
            for S in BUILDS
        }
        self._step_tables: dict[tuple[int, ...], torch.Tensor] = {}
        # No pinned allocation while a stream captures.
        self._pinned = [
            torch.zeros(LAYERS * kernel.D_WORDS, dtype=torch.int64, pin_memory=True)
            for _ in range(8)
        ]
        self._keep: list[torch.Tensor] = []
        self._logged: set[str] = set()
        self._compile()

    def refresh_weights(self, model: nn.Module) -> None:
        """Re-take the weight addresses, e.g. after a reload replaced parameters."""
        if reasons := layer_refusals(model, WORLD_SIZE):
            raise RuntimeError("DFlash2 drafter: " + "; ".join(reasons))
        table = torch.zeros(self.weight_table.shape, dtype=torch.int64)
        for i, layer in enumerate(model.layers):
            row = [w.data_ptr() for _, w, _ in _weights(layer, WORLD_SIZE)]
            table[i, : len(row)] = torch.tensor(row, dtype=torch.int64)
        table[LAYERS, 0] = model.norm.weight.data_ptr()
        self.weight_table.copy_(table)

    def _compile(self) -> None:
        """Compile the builds with a launch of no layers, which waits for no peer: in a
        first draft step a rank would time out on one that still compiles."""
        for S, b in self.builds.items():
            x = torch.zeros(S, HIDDEN, dtype=torch.bfloat16, device=self.device)
            unread = torch.zeros(64, dtype=torch.int64, device=self.device)
            self._launch(b, x, x, unread, unread, layers=0)
            b.epoch.fill_(1)  # its tags must not be taken for the first step's
        torch.accelerator.synchronize()

    def _launch(
        self,
        b: _Build,
        x: torch.Tensor,
        out: torch.Tensor,
        step_table: torch.Tensor,
        positions: torch.Tensor,
        layers: int = LAYERS,
    ) -> None:
        b.launch(
            x.data_ptr(),
            out.data_ptr(),
            self.weight_table.data_ptr(),
            step_table.data_ptr(),
            b.peer_table.data_ptr(),
            positions.data_ptr(),
            self.cos_sin.data_ptr(),
            b.scratch.data_ptr(),
            b.epoch.data_ptr(),
            b.health.data_ptr(),
            self.rank,
            layers,
            stream=torch.cuda.current_stream(),
        )

    def _step_refusal(self, positions: torch.Tensor) -> str | None:
        """Why this step runs stock (rank-invariant data only); None = the launch."""
        rows = positions.shape[0]
        if positions.dtype != torch.int64:
            return f"positions:{positions.dtype}"
        if not is_forward_context_available():
            return "no-forward-context"
        context = get_forward_context()
        mode = context.cudagraph_runtime_mode
        if mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
            return f"cudagraph:{mode.name}"
        metadata = context.attn_metadata
        if not isinstance(metadata, dict) or not metadata:
            return "attn-metadata"
        nreq = rows // BLOCK_ROWS
        for name in self.layer_names:
            md: Any = metadata.get(name)
            if md is None:
                return "attn-metadata"
            _, _, kv_cache, slots = get_attention_context(name)
            reason = kv_cache_refusal(kv_cache, self.kv_fp8)
            if reason is not None:
                return reason
            table, lens = md.block_table, md.seq_lens
            if (
                table.dtype != torch.int32
                or table.stride(-1) != 1
                or table.shape[0] < nreq
                or lens.dtype != torch.int32
                or not lens.is_contiguous()
                or lens.shape[0] < nreq
            ):
                return "block-table"
            if (
                slots is None
                or slots.dtype != torch.int64
                or slots.shape[0] < rows
                or slots.stride(-1) != 1
            ):
                return "slot-mapping"
        return None

    def _log_once(self, key: str, message: str, *args: Any) -> None:
        if key not in self._logged:
            self._logged.add(key)
            logger.info(message, *args)

    def try_forward(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """The draft step's final hidden states (bf16 [rows, hidden]); None = stock."""
        rows = positions.shape[0]
        if rows not in self.builds:
            return None
        reason = self._step_refusal(positions)
        if reason is not None:
            self._log_once(reason, "DFlash2 drafter: stock step (%s)", reason)
            return None
        self._log_once(f"on{rows}", "DFlash2 drafter engaged: %d rows", rows)
        if inputs_embeds is None:
            inputs_embeds = model.embed_input_ids(input_ids)
        x = inputs_embeds.to(torch.bfloat16).contiguous()
        out = torch.empty_like(x)
        self._launch(self.builds[rows], x, out, self._step_table(), positions)
        return out

    def _step_table(self) -> torch.Tensor:
        """The layers' KV caches and step tensors as a device table. Outside of a graph
        capture it is keyed by its contents and written once; a captured graph that
        finds none records the write of its own."""
        metadata = get_forward_context().attn_metadata
        words: list[int] = []
        for name in self.layer_names:
            _, layer, kv, slots = get_attention_context(name)
            md: Any = metadata[name]  # type: ignore[index,call-overload]
            words += [
                kv.data_ptr(),
                kv.stride(0),
                md.block_table.data_ptr(),
                md.block_table.stride(0),
                md.seq_lens.data_ptr(),
                layer._k_scale.data_ptr(),
                layer._v_scale.data_ptr(),
                slots.data_ptr(),
            ]
        key = tuple(words)
        table = self._step_tables.get(key)
        if table is None:
            host = torch.tensor(words, dtype=torch.int64)
            table = torch.empty_like(host, device=self.device)
            if torch.cuda.is_current_stream_capturing():
                pinned = self._pinned.pop()
                pinned.copy_(host)
                table.copy_(pinned, non_blocking=True)
                self._keep += [pinned, table]
            else:
                table.copy_(host)
                self._step_tables[key] = table
        return table

    def close(self) -> None:
        for b in self.builds.values():
            b.peers.close()


def attach_drafter(lm: nn.Module) -> None:
    """Attach the draft launch to `lm` (`DFlash2Qwen3ForCausalLM`), weights loaded.

    Collective over the TP group: every rank calls it. A deployment that any rank
    cannot run keeps the stock draft layers on every rank (logged).
    """
    from vllm.distributed import get_tp_group

    from . import _ensure_writable_flydsl_cache

    if lm.mono is not None:
        lm.mono.refresh_weights(lm.model)
        return
    group = get_tp_group()
    reasons = static_refusals(lm, lm.vllm_config, group.world_size)
    kernel = None
    if not reasons:
        _ensure_writable_flydsl_cache()
        try:
            from .kernels import dflash2 as kernel
        except ImportError as e:
            reasons.append(f"needs FlyDSL and AITER's FlyDSL helpers ({e})")
    verdict = torch.tensor([0 if reasons else 1], dtype=torch.int32)
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if int(verdict.item()) == 0:
        logger.info(
            "DFlash2 drafter off (stock draft layers): %s",
            "; ".join(reasons) or "a peer rank refused the deployment",
        )
        return
    assert kernel is not None
    lm.mono = DFlash2Drafter(
        lm.model,
        kernel,
        rank=group.rank_in_group,
        group=group.cpu_group,
        device=torch.device("cuda", torch.accelerator.current_device_index()),
        kv_fp8=lm.model.layers[0].self_attn.attn.kv_cache_dtype in FP8_KV_DTYPES,
    )
    register_health_check(id(lm), lm.mono.health.poll)
    logger.info(
        "DFlash2 drafter attached: draft steps of %s rows run the %d draft layers and "
        "the final norm as one FlyDSL launch (KV %s)",
        "/".join(map(str, BUILDS)),
        LAYERS,
        "fp8 e4m3" if lm.mono.kv_fp8 else "bf16",
    )


__all__ = ["DFlash2Drafter", "attach_drafter"]
