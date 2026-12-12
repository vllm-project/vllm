# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS
from weakref import ref

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.models.minicpm5_moe.xpu.model_state import _filter_mono_cudagraph
from vllm.models.minicpm5_moe.xpu.specialized_decode import decode as runtime
from vllm.models.minicpm5_moe.xpu.specialized_decode.config import (
    MAX_VERIFY_ROWS,
    DecodeConfig,
)
from vllm.models.minicpm5_moe.xpu.specialized_decode.draft import DraftMono
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.model_runner import BatchReqState
from vllm.v1.worker.utils import clear_layer_kv_caches


@pytest.mark.parametrize(
    "has_prefill,real_rows,captured_rows,query_len,spec_tokens,bucket,expected_mode",
    [
        (True, 1, 1, 1, 0, CUDAGraphMode.FULL, CUDAGraphMode.NONE),
        (True, 3, 4, 1, 0, CUDAGraphMode.FULL, CUDAGraphMode.NONE),
        (True, 16, 16, 8, 7, CUDAGraphMode.FULL, CUDAGraphMode.FULL),
        (True, 1, 1, None, 0, CUDAGraphMode.FULL, CUDAGraphMode.NONE),
        (True, 9, 16, None, 0, CUDAGraphMode.FULL, CUDAGraphMode.FULL),
        (True, 3, 4, None, 0, CUDAGraphMode.PIECEWISE, CUDAGraphMode.PIECEWISE),
        (False, 3, 4, 1, 0, CUDAGraphMode.FULL, CUDAGraphMode.FULL),
        (False, 16, 16, 8, 7, CUDAGraphMode.FULL, CUDAGraphMode.FULL),
    ],
)
def test_xpu_prefill_does_not_replay_native_decode_graph(
    has_prefill,
    real_rows,
    captured_rows,
    query_len,
    spec_tokens,
    bucket,
    expected_mode,
):
    real_reqs = real_rows // (query_len or 1)
    batch = BatchReqState(
        req_ids=[str(i) for i in range(real_reqs)],
        num_scheduled_tokens=np.full(real_reqs, query_len or 1, dtype=np.int32),
        num_tokens=real_rows,
        num_draft_tokens_np=None,
        idx_mapping_np=np.arange(real_reqs, dtype=np.intp),
        prefill_len_np=np.ones(real_reqs, dtype=np.int32),
        num_computed_prefill_tokens_np=np.full(real_reqs, not has_prefill),
        is_prefilling_np=np.full(real_reqs, has_prefill),
        max_seq_len_np=None,
        has_prefill=has_prefill,
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=not has_prefill or query_len == 1,
    )
    graph = BatchExecutionDescriptor(
        cg_mode=bucket,
        num_tokens=captured_rows,
        num_reqs=captured_rows // (query_len or 1),
        uniform_token_count=query_len,
    )

    max_rows = MAX_VERIFY_ROWS if spec_tokens else 8
    desc = _filter_mono_cudagraph(batch, graph, max_rows)
    assert desc.cg_mode == expected_mode
    if expected_mode == CUDAGraphMode.NONE:
        assert desc.num_tokens == real_rows
        assert desc.num_reqs == real_reqs
    else:
        assert desc is graph

    pure_decode = batch._replace(
        has_prefill=False, is_prefilling_np=np.zeros(real_reqs, dtype=np.bool_)
    )
    assert _filter_mono_cudagraph(pure_decode, graph, max_rows) is graph


def test_target_does_not_own_profiled_kv_cache(monkeypatch):
    attention = NS(
        layer_name="layer.0",
        kv_cache=torch.zeros((1, 1, 64, 256), dtype=torch.bfloat16),
    )
    monkeypatch.setattr(runtime, "layer_weights", lambda layer: [torch.empty(1)])
    ops = NS(
        control_words=lambda: 1,
        validate=lambda *args: None,
        rotary_cache_version=lambda: 1,
    )
    layer = runtime.MonoLayer(
        NS(
            mlp=NS(),
            self_attn=NS(
                attn=attention,
                rotary_emb=NS(
                    _match_cos_sin_cache_dtype=lambda weight: torch.empty(
                        (32768, 128), dtype=weight.dtype, device=weight.device
                    )
                ),
            ),
        ),
        0,
        DecodeConfig(tp=1),
        None,
        None,
        ops,
    )
    lifetime = ref(attention.kv_cache)
    layer.bind()
    assert layer.cache is attention.kv_cache
    assert layer.key == layer.cache_key(attention.kv_cache)
    clear_layer_kv_caches([attention])
    assert lifetime() is None

    attention.kv_cache = torch.zeros((2, 1, 64, 256), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="cache moved"):
        layer.launch(None, None, None, None)
    layer.bind()
    assert layer.cache is attention.kv_cache
    assert layer.key == layer.cache_key(attention.kv_cache)


def test_native_draft_does_not_own_profiled_kv_cache(monkeypatch):
    attention = NS(kv_cache=torch.zeros((1, 1, 64, 256), dtype=torch.bfloat16))
    rotary = NS(
        _match_cos_sin_cache_dtype=lambda weight: weight.new_empty((64, 128)),
    )
    draft = DraftMono.__new__(DraftMono)
    draft.target = NS(ops=NS(draft_tensor_parallel_sizes=lambda: (2,)), draft_slots=1)
    draft.tp = 2
    draft.max_requests = 1
    draft.max_context = 64
    draft.layers = (NS(self_attn=NS(rotary_emb=rotary)),)
    draft.attentions = (attention,)
    draft.weights = ((torch.empty(1, dtype=torch.bfloat16),),)
    draft.controls = (torch.zeros(1, dtype=torch.int32),)
    monkeypatch.setattr(draft, "_all_ranks_support", bool)

    lifetime = ref(attention.kv_cache)
    draft.bind_caches()
    assert draft.caches[0]() is attention.kv_cache
    clear_layer_kv_caches([attention])
    assert lifetime() is None

    attention.kv_cache = torch.zeros((2, 1, 64, 256), dtype=torch.bfloat16)
    draft.bind_caches()
    assert draft.caches[0]() is attention.kv_cache
