# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3 ROCm dense specialized decode runtime."""

from __future__ import annotations

import contextlib

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.platforms import current_platform

from . import backend
from .cache import gather_kv_bindings
from .guards import decide_step, layer_attn_metadata
from .weights import _head_dim, build_layer_bindings, final_norm, rope_cache


class SpecializedDecode:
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
        self._steps = 0
        self._pending_output_check = False
        self._stock_decode_request = False
        self._create()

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

    def _create(self) -> None:
        model = self.owner.model
        model_config = self.owner.config
        decode_config = self.config
        layers = build_layer_bindings(self.owner, self.config.qk_norm, self._keep)
        norm = final_norm(self.owner, self._keep)
        rope = rope_cache(self.owner, self._keep)
        embed = model.embed_tokens.weight
        if embed.dtype != torch.bfloat16:
            raise ValueError("Qwen3 RDNA dense specialized decode requires BF16 embed")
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
            (decode_config.max_rows, model_config.hidden_size),
            dtype=torch.bfloat16,
            device=embed.device,
        )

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

    def release_cache_binding(self) -> None:
        self._kv_binding = None
        self._kv_signature = None

    def bind_caches(self) -> None:
        kv0 = self.owner.model.layers[0].self_attn.attn.kv_cache
        if not isinstance(kv0, torch.Tensor) or kv0.numel() == 0:
            raise RuntimeError(
                "Qwen3 RDNA dense specialized decode initialization failed: "
                "kv_cache_unallocated"
            )
        bindings = gather_kv_bindings(
            self.owner.model,
            self.owner.config.num_key_value_heads,
            _head_dim(self.owner.config),
        )
        if bindings is None:
            raise RuntimeError(
                "Qwen3 RDNA dense specialized decode initialization failed: "
                "kv_cache_layout"
            )
        signature = self._binding_signature(bindings)
        if self._kv_signature is not None:
            if signature != self._kv_signature:
                raise RuntimeError(
                    "Qwen3 RDNA dense specialized decode does not support "
                    "KV cache rebinding"
                )
            return
        if current_platform.is_current_stream_capturing():
            raise RuntimeError(
                "Qwen3 RDNA dense specialized decode initialization failed: "
                "graph_capture_before_bind"
            )
        if not self._bind(bindings):
            raise RuntimeError(
                "Qwen3 RDNA dense specialized decode initialization failed: bind_failed"
            )

    def maybe_forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        context = get_forward_context()
        metadata = context.attn_metadata
        layer_name = self.owner.model.layers[0].self_attn.attn.layer_name
        layer_metadata = layer_attn_metadata(metadata, layer_name)
        slot_mapping = layer_attn_metadata(context.slot_mapping, layer_name)
        if self.config.full_decode_graph:
            if context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
                return None
            assert self._kv_signature is not None and self._handle is not None
            assert self._out is not None and layer_metadata is not None
            assert context.is_padding is not None and slot_mapping is not None
            if backend.launch(
                self._handle,
                input_ids,
                positions,
                layer_metadata.block_table,
                slot_mapping,
                layer_metadata.seq_lens,
                self._out,
                is_padding=context.is_padding,
            ):
                raise RuntimeError("Qwen3 RDNA dense graph capture launch failed")
            return self._out
        num_prefills = getattr(layer_metadata, "num_prefills", 0)
        num_decodes = getattr(layer_metadata, "num_decodes", 0)
        if num_prefills:
            self._stock_decode_request = False
        if self._stock_decode_request:
            return None
        decision = decide_step(
            config=self.config,
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            metadata=metadata,
            layer_name=layer_name,
            slot_mapping=slot_mapping,
        )
        if not decision.use_specialized:
            if num_decodes == 1 and num_prefills == 0:
                self._stock_decode_request = True
            return None
        if self._kv_signature is None:
            self.bind_caches()
        assert input_ids.dtype == torch.int32 and positions.dtype == torch.int64
        assert self._handle is not None and self._out is not None
        assert decision.block_table is not None
        assert decision.slot_mapping is not None
        assert decision.seq_lens is not None
        out = self._out[: decision.num_rows]
        for row in range(decision.num_rows):
            rc = backend.launch(
                self._handle,
                input_ids[row : row + 1],
                positions[row : row + 1],
                decision.block_table[row : row + 1],
                decision.slot_mapping[row : row + 1],
                decision.seq_lens[row : row + 1],
                out[row : row + 1],
            )
            if rc:
                raise RuntimeError("Qwen3 RDNA dense specialized decode launch failed")
        self._pending_output_check = True
        self._steps += 1
        return out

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
        self.release_cache_binding()

    def __del__(self):
        with contextlib.suppress(Exception):
            self.close()
