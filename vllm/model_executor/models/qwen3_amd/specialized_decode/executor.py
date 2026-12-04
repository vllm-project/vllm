# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3 RDNA dense specialized decode runtime."""

from __future__ import annotations

import contextlib

import torch

from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform

from . import backend
from .caches import gather_kv_bindings
from .planning import decide_step, layer_attn_metadata
from .weights import _head_dim, build_layer_bindings, final_norm, rope_cache

log = init_logger(__name__)


class Qwen3DenseSpecializedDecode:
    def __init__(self, owner, config):
        self.owner = owner
        self.config = config
        if not backend.available():
            raise ValueError(
                "Qwen3 RDNA dense specialized decode ops are missing for "
                f"{backend.arch()}"
            )
        self._check_lib_shape()
        self._handle = None
        self._keep: list[torch.Tensor] = []
        self._kv_binding = None
        self._kv_signature = None
        self._out = None
        self._off_reason = None
        self._warned = False
        self._steps = 0
        self._pending_output_check = False
        self._stock_decode_request = False

    def _check_lib_shape(self) -> None:
        shape = backend.shape()
        model_config = self.owner.config
        expected_qk_norm = bool(shape.pop("qk_norm"))
        if expected_qk_norm != self.config.qk_norm:
            raise ValueError("Qwen3 RDNA dense specialized decode qk_norm mismatch")
        checks = {
            "hidden_size": model_config.hidden_size,
            "intermediate_size": model_config.intermediate_size,
            "num_attention_heads": model_config.num_attention_heads,
            "num_key_value_heads": model_config.num_key_value_heads,
            "head_dim": _head_dim(model_config),
        }
        for key, expected in shape.items():
            got = checks[key]
            if got != expected:
                raise ValueError(
                    "Qwen3 RDNA dense specialized decode expects "
                    f"{key}={expected}, got {got}"
                )
        if abs(model_config.rms_norm_eps - self.config.rms_norm_eps) > 1e-12:
            raise ValueError(
                "Qwen3 RDNA dense specialized decode expects "
                f"rms_norm_eps={self.config.rms_norm_eps}, got "
                f"{model_config.rms_norm_eps}"
            )
        if self.owner.vllm_config.model_config.max_model_len > backend.max_ctx():
            raise ValueError(
                "Qwen3 RDNA dense specialized decode max_model_len exceeds "
                "kernel library support"
            )

    def _create(self) -> bool:
        model = self.owner.model
        config = self.owner.config
        layers = build_layer_bindings(self.owner, self.config.qk_norm, self._keep)
        norm = final_norm(self.owner, self._keep)
        rope = rope_cache(self.owner, self._keep)
        embed = model.embed_tokens.weight
        if embed.dtype != torch.bfloat16:
            self._off_reason = "embed_weight_dtype"
            return False
        if not embed.is_contiguous():
            embed = embed.contiguous()
            self._keep.append(embed)
        self._handle = backend.create(
            layers=layers,
            embed=embed,
            out_norm=norm,
            rope_cache=rope,
            max_pos=rope.shape[0],
        )
        self._out = torch.empty(
            1, config.hidden_size, dtype=torch.bfloat16, device=embed.device
        )
        log.info(
            "Qwen3 RDNA dense specialized decode backend ready (%s)",
            backend.arch(),
        )
        return True

    @staticmethod
    def _binding_signature(binding) -> tuple:
        return (
            binding.key_ptrs,
            binding.value_ptrs,
            binding.block_size,
            binding.num_blocks,
        )

    def _bind(self, bindings) -> bool:
        assert self._handle is not None
        rc = backend.bind(
            self._handle,
            bindings.key_ptrs,
            bindings.value_ptrs,
            bindings.block_size,
            bindings.num_blocks,
        )
        if rc:
            self._off_reason = f"bind_failed:{rc}"
            return False
        self._kv_binding = bindings
        self._kv_signature = self._binding_signature(bindings)
        return True

    def _setup(self) -> bool:
        kv0 = self.owner.model.layers[0].self_attn.attn.kv_cache
        if not isinstance(kv0, torch.Tensor) or kv0.numel() == 0:
            self._off_reason = "kv_cache_unallocated"
            return False
        bindings = gather_kv_bindings(
            self.owner.model,
            self.owner.config.num_key_value_heads,
            _head_dim(self.owner.config),
        )
        if bindings is None:
            self._off_reason = "kv_cache_layout"
            return False
        signature = self._binding_signature(bindings)
        if self._kv_signature is not None:
            if signature != self._kv_signature:
                raise RuntimeError(
                    "Qwen3 RDNA dense specialized decode does not support "
                    "KV cache rebinding"
                )
            return True
        if current_platform.is_current_stream_capturing():
            self._off_reason = "graph_capture_before_bind"
            return False
        if self._handle is None and not self._create():
            raise RuntimeError(
                "Qwen3 RDNA dense specialized decode initialization failed: "
                f"{self._off_reason}"
            )
        if not self._bind(bindings):
            raise RuntimeError(
                "Qwen3 RDNA dense specialized decode initialization failed: "
                f"{self._off_reason}"
            )
        return True

    def maybe_forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        metadata = get_forward_context().attn_metadata
        layer_name = self.owner.model.layers[0].self_attn.attn.layer_name
        layer_metadata = layer_attn_metadata(metadata, layer_name)
        num_prefills = getattr(layer_metadata, "num_prefills", 0)
        num_decodes = getattr(layer_metadata, "num_decodes", 0)
        if num_prefills:
            self._stock_decode_request = False
        if self._stock_decode_request:
            return None
        decision = decide_step(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            metadata=metadata,
            layer_name=layer_name,
        )
        if not decision.use_specialized:
            if num_decodes == 1 and num_prefills == 0:
                self._stock_decode_request = True
            return None
        if not self._setup():
            return None
        assert input_ids.dtype == torch.int32 and positions.dtype == torch.int64
        assert self._handle is not None and self._out is not None
        rc = backend.launch(
            self._handle,
            input_ids,
            positions,
            decision.block_table,
            decision.slot_mapping,
            decision.seq_lens,
            self._out,
        )
        if rc:
            raise RuntimeError("Qwen3 RDNA dense specialized decode launch failed")
        self._pending_output_check = True
        if self._steps == 0:
            log.info(
                "Qwen3 RDNA dense specialized decode engaged (graph capture: %s)",
                current_platform.is_current_stream_capturing(),
            )
        self._steps += 1
        return self._out

    def _check_status(self) -> None:
        if self._handle is not None and (status := backend.status(self._handle)):
            raise RuntimeError(
                "Qwen3 RDNA dense specialized decode reported native failure "
                f"(status={status})"
            )

    def take_output_check(self):
        if not self._pending_output_check:
            return None
        self._pending_output_check = False
        return self._check_status

    def close(self) -> None:
        if self._handle is not None:
            backend.free(self._handle)
            self._handle = None
        self._kv_binding = None
        self._kv_signature = None

    def __del__(self):
        with contextlib.suppress(Exception):
            self.close()
