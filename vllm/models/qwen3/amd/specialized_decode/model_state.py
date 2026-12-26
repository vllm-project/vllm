# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3 model-runner state and specialized-decode KV lifecycle."""

import weakref
from typing import TYPE_CHECKING, Any

import torch

from vllm import envs
from vllm.v1.outputs import AsyncModelRunnerOutput
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from .runtime.backend import PackedVocabulary

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import BatchReqState
    from vllm.v1.worker.gpu.states import RequestState

    from .runtime.decode import SpecializedDecode


_MAX_NATIVE_CONTEXT = 4352


def is_native_decode_batch(
    batch: "BatchReqState | InputBatch",
    req_states: "RequestState",
    min_seq_len: int,
) -> bool:
    if len(batch.req_ids) != 1 or batch.num_tokens != 1 or batch.has_prefill:
        return False
    idx = req_states.req_id_to_index.get(batch.req_ids[0])
    if idx is None or int(req_states.prompt_len.np[idx]) + 1 < min_seq_len:
        return False
    context = int(req_states.num_computed_tokens_np[idx]) + batch.num_tokens
    return context <= _MAX_NATIVE_CONTEXT


class _Qwen3DecodeOutput(AsyncModelRunnerOutput):
    def __init__(
        self, output: AsyncModelRunnerOutput, decode: "SpecializedDecode"
    ) -> None:
        self._output = output
        self._decode = decode
        self._valid = False

    def get_output(self) -> "ModelRunnerOutput":
        output = self._output.get_output()
        self._decode.check_status()
        self._valid = True
        return output

    def get_kv_connector_output(self) -> "KVConnectorOutput | None":
        return self._output.get_kv_connector_output() if self._valid else None


class Qwen3SpecializedDecodeModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.language_model = model
        model.build_specialized_decode()
        decode = model.specialized_decode
        assert decode is not None
        self.decode: SpecializedDecode = decode
        self._decode_finalizer = weakref.finalize(self, decode.close)
        finalizer: Any = self._decode_finalizer
        finalizer.atexit = False
        self._packed_vocab = self._build_packed_vocab()
        self._packed_vocab_batch: InputBatch | None = None
        self._packed_vocab_ready = False

    def _build_packed_vocab(self) -> PackedVocabulary | None:
        model = self.language_model
        head = model.lm_head
        logits = model.logits_processor
        weight = head.weight
        if (
            self.decode.config.int8_weights
            or head.tp_size != 1
            or weight is not model.model.embed_tokens.weight
            or logits.scale != 1.0
            or logits.soft_cap is not None
            or logits.head_dtype not in (None, torch.bfloat16)
            or logits.org_vocab_size != 151936
            or weight.shape != (151936, 2048)
        ):
            return None
        return PackedVocabulary(weight)

    def select_sample_hidden_states(
        self, hidden_states: torch.Tensor, input_batch: "InputBatch"
    ) -> torch.Tensor:
        self._packed_vocab_ready = self._packed_vocab_batch is input_batch
        self._packed_vocab_batch = None
        return super().select_sample_hidden_states(hidden_states, input_batch)

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        eligible = self._packed_vocab_ready
        self._packed_vocab_ready = False
        if eligible and self._packed_vocab and hidden_states.shape == (1, 2048):
            return self._packed_vocab(hidden_states)
        return super().compute_sample_logits(hidden_states)

    def allow_full_decode_cudagraph(
        self, batch: "BatchReqState", req_states: "RequestState"
    ) -> bool:
        config = self.decode.config
        return not config.full_decode_graph or is_native_decode_batch(
            batch, req_states, config.min_seq_len
        )

    def prepare_inputs(
        self, input_batch: "InputBatch", req_states: "RequestState"
    ) -> dict[str, "torch.Tensor | None"]:
        config = self.decode.config
        eligible = is_native_decode_batch(input_batch, req_states, config.min_seq_len)
        self._packed_vocab_batch = (
            input_batch if eligible and self._packed_vocab is not None else None
        )
        if not config.full_decode_graph:
            self.decode.prepare_eager_step(eligible)
        return super().prepare_inputs(input_batch, req_states)

    def preprocess_state(
        self,
        input_batch: "InputBatch",
        block_tables: "tuple[torch.Tensor, ...]",
        kv_cache_config: "KVCacheConfig",
        num_computed_tokens: "torch.Tensor",
    ) -> None:
        super().preprocess_state(
            input_batch, block_tables, kv_cache_config, num_computed_tokens
        )
        if self.decode.config.full_decode_graph and not envs.VLLM_MOE_SKIP_PADDING:
            input_batch.is_padding[: input_batch.num_tokens].fill_(False)
            input_batch.is_padding[input_batch.num_tokens :].fill_(True)

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        self.decode.bind_caches()

    def release_profiling_kv_cache(self) -> None:
        self.decode.release_cache_binding()

    def wrap_async_output(
        self, output: AsyncModelRunnerOutput
    ) -> AsyncModelRunnerOutput:
        return _Qwen3DecodeOutput(output, self.decode)

    def close(self) -> None:
        self._packed_vocab_batch = None
        self._packed_vocab = None
        self._decode_finalizer()
