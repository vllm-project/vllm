# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import Gemma3Config

from vllm.config import (
    CompilationConfig,
    CompilationMode,
    CUDAGraphMode,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.device_communicators import pynccl_allocator
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu import cudagraph_utils as gpu_cudagraph_utils
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.cudagraph_warmup import descs_to_warm
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.pcp_manager import PCPManager
from vllm.v1.worker.gpu.spec_decode.autoregressive import (
    cudagraph_utils as spec_cudagraph_utils,
)
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import (
    speculator as spec_module,
)

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _reset_graph_pool_id():
    pynccl_allocator._graph_pool_id = None
    yield
    pynccl_allocator._graph_pool_id = None


def _create_vllm_config() -> MagicMock:
    compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL,
        cudagraph_capture_sizes=[4],
    )
    compilation_config.max_cudagraph_capture_size = 4
    compilation_config.post_init_cudagraph_sizes()

    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.compilation_config = compilation_config
    vllm_config.model_config.max_model_len = 8192
    vllm_config.scheduler_config = SchedulerConfig.default_factory(max_num_seqs=4)
    vllm_config.parallel_config = ParallelConfig()
    vllm_config.speculative_config = None
    vllm_config.num_speculative_tokens = 0
    vllm_config.use_cumem_cudagraph_pool = False
    return vllm_config


def test_full_capture_sets_graph_pool_id_before_cuda_graph(monkeypatch):
    """FULL capture must set graph_pool_id before entering torch.cuda.graph().

    NCCL symmetric memory checks this global during graph capture; without
    it, capture fails with:
    AssertionError: graph_pool_id is not set under graph capture
    """
    graph_pool = object()
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: graph_pool,
    )

    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=_create_vllm_config(),
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL,
        decode_query_lens={1: 4},
    )

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=4,
        num_reqs=4,
        uniform_token_count=1,
    )
    manager._capture_descs[CUDAGraphMode.FULL] = [desc]

    def create_forward_fn(desc):
        return lambda _mode: None

    @contextmanager
    def fake_graph_capture(*args, **kwargs):
        yield SimpleNamespace(stream=MagicMock())

    fake_offloader = MagicMock()

    def cuda_graph_enter(*args, **kwargs):
        assert pynccl_allocator._graph_pool_id is graph_pool

    mock_cuda_graph_ctx = MagicMock()
    mock_cuda_graph_ctx.__enter__ = cuda_graph_enter
    mock_cuda_graph_ctx.__exit__ = MagicMock(return_value=False)

    with (
        patch.object(gpu_cudagraph_utils, "graph_capture", fake_graph_capture),
        patch.object(gpu_cudagraph_utils, "current_stream", return_value=MagicMock()),
        patch.object(gpu_cudagraph_utils, "get_offloader", lambda: fake_offloader),
        patch.object(gpu_cudagraph_utils.torch.cuda, "CUDAGraph"),
        patch.object(
            gpu_cudagraph_utils.torch.cuda,
            "graph",
            return_value=mock_cuda_graph_ctx,
        ) as mock_cuda_graph,
    ):
        manager.capture(create_forward_fn)

    mock_cuda_graph.assert_called_once()


@pytest.mark.parametrize("once", [False, True])
def test_descs_to_warm_preserves_each_regime(monkeypatch, once):
    monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", str(int(once)))
    config = CompilationConfig(mode=CompilationMode.NONE)
    full = CUDAGraphMode.FULL
    pw = CUDAGraphMode.PIECEWISE
    base = BatchExecutionDescriptor(full, 8, 8, uniform_token_count=1)
    largest = [
        replace(base, cg_mode=pw, num_reqs=None, uniform_token_count=None),
        base,
        replace(base, num_reqs=4, uniform_token_count=2),
        replace(base, num_active_loras=1),
        replace(base, num_ubatches=2),
        replace(base, uniform_token_count=None, max_query_len=2),
        spec_cudagraph_utils.SpeculatorBatchDescriptor(
            **vars(base), num_speculative_tokens=2
        ),
        spec_cudagraph_utils.SpeculatorBatchDescriptor(
            **vars(base), num_speculative_tokens=4
        ),
    ]
    smaller = [
        replace(d, num_tokens=4, num_reqs=d.num_reqs // 2 if d.num_reqs else None)
        for d in largest
    ]
    descs = largest + smaller

    selected = descs_to_warm(descs, config, max_num_reqs=8)
    assert selected == set(largest if once else descs)


def test_descs_to_warm_distinguishes_compiled_shapes_and_mixed_dummy_batches(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", "1")
    config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        compile_ranges_endpoints=[8, 16],
        compile_sizes=[12],
    )
    pw_descs = [
        BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, n, None)
        for n in (16, 12, 10, 8, 4, 2)
    ]
    # 16 covers range [9, 16] (skipping 10); 12 is an exact compile size;
    # 8 (> max_num_reqs) and 4 (one token per req) split range [1, 8] (skipping 2).
    assert descs_to_warm(pw_descs, config, max_num_reqs=4) == {
        pw_descs[0],
        pw_descs[1],
        pw_descs[3],
        pw_descs[4],
    }

    mixed = BatchExecutionDescriptor(CUDAGraphMode.FULL, 8, 4)
    mixed_descs = [mixed, replace(mixed, num_tokens=6)]
    assert descs_to_warm(mixed_descs, config, max_num_reqs=4) == set(mixed_descs)

    twin = replace(mixed, uniform_token_count=2, num_ubatches=2)
    dbo_descs = [twin, replace(twin, num_tokens=6, num_reqs=3)]
    assert descs_to_warm(dbo_descs, config, max_num_reqs=4) == set(dbo_descs)

    stock_config = CompilationConfig(mode=CompilationMode.STOCK_TORCH_COMPILE)
    stock_descs = [pw_descs[0], pw_descs[3]]
    assert descs_to_warm(stock_descs, stock_config, max_num_reqs=4) == set(stock_descs)


@pytest.mark.parametrize(
    ("cg_mode", "breakable", "expected_warmed", "expected_skipped"),
    [
        (
            CUDAGraphMode.PIECEWISE,
            False,
            ["prepare", CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE],
            ["prepare", CUDAGraphMode.PIECEWISE],
        ),
        (
            CUDAGraphMode.PIECEWISE,
            True,
            ["prepare", CUDAGraphMode.NONE, "prepare", CUDAGraphMode.PIECEWISE],
            ["prepare", CUDAGraphMode.PIECEWISE],
        ),
        (
            CUDAGraphMode.FULL,
            False,
            ["prepare", CUDAGraphMode.NONE, "prepare", CUDAGraphMode.FULL],
            ["prepare", CUDAGraphMode.FULL],
        ),
        (
            CUDAGraphMode.FULL,
            True,
            ["prepare", CUDAGraphMode.NONE, "prepare", CUDAGraphMode.FULL],
            ["prepare", CUDAGraphMode.FULL],
        ),
    ],
)
def test_capture_prepare_order_for_warmed_and_skipped_descs(
    monkeypatch, cg_mode, breakable, expected_warmed, expected_skipped
):
    manager = _make_spec_decode_manager(monkeypatch)
    manager.compilation_config.mode = CompilationMode.NONE
    manager.use_breakable_cg = breakable
    monkeypatch.setattr(manager.vllm_config, "use_cumem_cudagraph_pool", False)
    monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", "1")
    if cg_mode == CUDAGraphMode.FULL:
        warmed = BatchExecutionDescriptor(cg_mode, 8, 8, uniform_token_count=1)
        skipped = BatchExecutionDescriptor(cg_mode, 4, 4, uniform_token_count=1)
    else:
        warmed = BatchExecutionDescriptor(cg_mode, 8, None)
        skipped = BatchExecutionDescriptor(cg_mode, 4, None)
    manager._capture_descs = {cg_mode: [warmed, skipped]}
    calls = defaultdict(list)

    def prepare(desc):
        calls[desc].append("prepare")
        return calls[desc].append

    with (
        patch.object(
            gpu_cudagraph_utils, "graph_capture", return_value=nullcontext(MagicMock())
        ),
        patch.object(gpu_cudagraph_utils, "current_stream", MagicMock()),
        patch.object(gpu_cudagraph_utils, "get_offloader", MagicMock()),
        patch.object(torch.cuda, "CUDAGraph"),
        patch.object(torch.cuda, "graph", return_value=nullcontext()),
    ):
        manager.capture(prepare)

    assert calls[warmed] == expected_warmed
    assert calls[skipped] == expected_skipped


def test_piecewise_capture_uses_pcp_dummy_slot_mappings():
    num_reqs = 32
    num_tokens = 56
    pcp_world_size = 2
    input_buffers = InputBuffers(num_reqs, num_tokens, torch.device("cpu"))

    pcp_block_tables = SimpleNamespace(
        num_kv_cache_groups=1,
        input_block_tables=(torch.zeros(num_reqs * 2, 1, dtype=torch.int32),),
        cp_interleave=1,
    )
    pcp_manager = PCPManager(
        pcp_world_size=pcp_world_size,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=num_reqs,
        max_num_tokens=num_tokens,
        block_tables=pcp_block_tables,
    )

    block_tables = MagicMock()
    block_tables.cp_size = 1
    block_tables.get_dummy_block_tables.return_value = ()
    block_tables.get_dummy_slot_mappings.return_value = torch.zeros(
        1, num_tokens, dtype=torch.int64
    )
    model_state = MagicMock()
    model_state.prepare_attn.return_value = {}
    kv_cache_config = KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[],
    )

    gpu_cudagraph_utils.prepare_inputs_to_capture(
        num_reqs,
        num_tokens,
        model_state,
        input_buffers,
        block_tables,
        [],
        kv_cache_config,
        full_cudagraph=False,
        pcp_manager=pcp_manager,
    )

    slot_mappings = model_state.prepare_attn.call_args.args[3]
    assert slot_mappings.shape == (1, num_tokens * pcp_world_size)
    block_tables.get_dummy_slot_mappings.assert_not_called()


@pytest.mark.parametrize("full_cudagraph,expected_context_len", [(True, 2), (False, 0)])
def test_dcp_full_capture_has_kv_context(
    monkeypatch, full_cudagraph, expected_context_len
):
    """DCP skips context attention on the host when no request has context, so a
    FULL graph captured without context would ignore the KV cache on replay."""
    monkeypatch.setattr(
        gpu_cudagraph_utils, "prepare_dcp_local_seq_lens", lambda *a, **kw: None
    )
    num_tokens = num_reqs = 8
    buffers = InputBuffers(num_reqs, num_tokens, torch.device("cpu"))
    block_tables = MagicMock()
    block_tables.cp_size = 2
    block_tables.cp_interleave = 1
    block_tables.block_sizes = [16]
    block_tables.get_dummy_block_tables.return_value = (
        torch.zeros(num_reqs, 4, dtype=torch.int32),
    )
    block_tables.get_dummy_slot_mappings.return_value = torch.empty(
        1, num_tokens, dtype=torch.int64
    )
    model_state = MagicMock()
    model_state.max_model_len = 1024
    kv_cache_config = KVCacheConfig(
        num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[]
    )

    gpu_cudagraph_utils.prepare_inputs_to_capture(
        num_reqs,
        num_tokens,
        model_state,
        buffers,
        block_tables,
        [],
        kv_cache_config,
        full_cudagraph=full_cudagraph,
        max_query_len=1,
    )

    batch = model_state.prepare_attn.call_args.args[0]
    context_lens = batch.seq_lens_cpu_upper_bound[:num_reqs] - torch.from_numpy(
        batch.num_scheduled_tokens[:num_reqs]
    )
    assert (context_lens == expected_context_len).all()


@pytest.mark.parametrize(
    "full_cudagraph,max_query_len,expected_max_query_len",
    [(False, None, None), (True, None, 8), (True, 1, 1), (True, 3, 3)],
)
def test_capture_query_length_covers_replay_batches(
    full_cudagraph, max_query_len, expected_max_query_len
):
    """Mixed FULL graphs must capture prefill kernels as well as decode kernels."""
    num_tokens = num_reqs = 8
    buffers = InputBuffers(num_reqs, num_tokens, torch.device("cpu"))
    block_tables = MagicMock()
    block_tables.cp_size = 1
    block_tables.get_dummy_block_tables.return_value = ()
    block_tables.get_dummy_slot_mappings.return_value = torch.empty(
        0, num_tokens, dtype=torch.int64
    )
    model_state = MagicMock()
    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )

    gpu_cudagraph_utils.prepare_inputs_to_capture(
        num_reqs,
        num_tokens,
        model_state,
        buffers,
        block_tables,
        [],
        kv_cache_config,
        full_cudagraph=full_cudagraph,
        max_query_len=max_query_len,
    )

    batch = model_state.prepare_attn.call_args.args[0]
    assert batch.num_scheduled_tokens.max() == 1
    assert batch.max_query_len == expected_max_query_len


@pytest.mark.parametrize(
    "uniform_token_count,max_query_len,expected_max_query_len",
    [(1, None, 1), (None, 3, 3), (None, None, 8)],
)
def test_speculator_capture_preserves_decode_query_bounds(
    monkeypatch, uniform_token_count, max_query_len, expected_max_query_len
):
    """Draft decode graphs keep narrow queries while mixed graphs cover prefill."""
    num_tokens = num_reqs = 8
    desc = BatchExecutionDescriptor(
        CUDAGraphMode.FULL,
        num_tokens,
        num_reqs,
        uniform_token_count=uniform_token_count,
        max_query_len=max_query_len,
    )
    manager = SpeculatorCudaGraphManager.__new__(SpeculatorCudaGraphManager)
    manager.max_num_reqs = num_reqs
    manager.decode_query_len = uniform_token_count or max_query_len or num_tokens
    manager.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        num_speculative_tokens=3,
        num_spec_tokens_for_verification=3,
    )
    buffers = InputBuffers(num_reqs, num_tokens, torch.device("cpu"))
    block_tables = MagicMock()
    block_tables.cp_size = 1
    block_tables.get_dummy_block_tables.return_value = ()
    block_tables.get_dummy_slot_mappings.return_value = torch.empty(
        0, num_tokens, dtype=torch.int64
    )
    model_state = MagicMock()
    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )

    def capture(self, create_forward_fn, progress_bar_desc):
        for mode in (CUDAGraphMode.NONE, desc.cg_mode):
            create_forward_fn(desc)(mode)

    monkeypatch.setattr(gpu_cudagraph_utils.CudaGraphManager, "capture", capture)
    manager.capture(
        MagicMock(), model_state, buffers, block_tables, [], kv_cache_config
    )

    assert model_state.prepare_attn.call_count == 2
    for call in model_state.prepare_attn.call_args_list:
        assert call.args[0].max_query_len == expected_max_query_len


@pytest.mark.parametrize(
    (
        "supports_mm",
        "enable_prompt_embeds",
        "state_embeds",
        "self_supplies_embeds",
        "raw_tokens",
        "is_first_pp_rank",
        "expects_input_ids",
        "expects_inputs_embeds",
        "expects_dummy_embeds_calls",
    ),
    [
        (True, False, True, False, False, True, False, True, 1),
        (False, True, True, False, False, True, False, True, 1),
        (True, False, True, False, True, True, True, True, 1),
        (True, False, False, True, False, True, True, True, 1),
        (False, False, False, True, False, True, True, True, 0),
        (True, False, True, False, False, False, False, False, 0),
    ],
)
def test_capture_inputs_match_execute_model(
    monkeypatch,
    supports_mm,
    enable_prompt_embeds,
    state_embeds,
    self_supplies_embeds,
    raw_tokens,
    is_first_pp_rank,
    expects_input_ids,
    expects_inputs_embeds,
    expects_dummy_embeds_calls,
):
    """Capture must match execute_model's input_ids / inputs_embeds selection."""
    num_tokens = 4
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=is_first_pp_rank, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: object(),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils, "prepare_inputs_to_capture", lambda *a, **kw: ({}, {})
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils, "set_forward_context", lambda *a, **kw: nullcontext()
    )
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens, num_tokens)

    def capture(self, create_forward_fn, progress_bar_desc):
        create_forward_fn(desc)(CUDAGraphMode.NONE)

    monkeypatch.setattr(gpu_cudagraph_utils.CudaGraphManager, "capture", capture)

    embeds = torch.zeros(num_tokens, 8)

    class _RecordingModelState:
        def __init__(self):
            self.dummy_embeds_calls = 0

        def dummy_inputs_embeds(self, n: int) -> torch.Tensor | None:
            self.dummy_embeds_calls += 1
            return embeds[:n] if state_embeds else None

        def prepare_dummy_inputs(
            self, num_reqs: int, n: int
        ) -> dict[str, torch.Tensor]:
            if self_supplies_embeds:
                return {"inputs_embeds": embeds[:n]}
            return {}

    model_state = _RecordingModelState()
    calls = []

    class Model:
        requires_raw_input_tokens = raw_tokens

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros(num_tokens, 8)

    vllm_config = _create_vllm_config()
    vllm_config.model_config.supports_multimodal_inputs = supports_mm
    vllm_config.model_config.enable_prompt_embeds = enable_prompt_embeds
    intermediate = (
        None
        if is_first_pp_rank
        else IntermediateTensors({"hidden_states": torch.zeros(num_tokens, 8)})
    )

    manager = gpu_cudagraph_utils.ModelCudaGraphManager(
        vllm_config, torch.device("cpu"), CUDAGraphMode.FULL, {1: num_tokens}
    )
    manager.capture(
        Model(),
        model_state,
        InputBuffers(num_tokens, num_tokens, torch.device("cpu")),
        intermediate,
        MagicMock(),
        [],
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
        pp_handler=SimpleNamespace(intermediate_tensor_inputs=lambda t, n: t[:n]),
    )

    assert len(calls) == 1
    assert (calls[0]["input_ids"] is not None) == expects_input_ids
    assert (calls[0]["inputs_embeds"] is not None) == expects_inputs_embeds
    assert model_state.dummy_embeds_calls == expects_dummy_embeds_calls
    assert list(calls[0].keys())[:4] == [
        "input_ids",
        "positions",
        "inputs_embeds",
        "intermediate_tensors",
    ]


def test_capture_default_model_state_clears_input_ids(monkeypatch, tmp_path):
    """Real DefaultModelState + ModelCudaGraphManager clears input_ids at capture."""
    num_tokens = 4
    Gemma3Config(
        architectures=["Gemma3ForConditionalGeneration"],
        text_config={
            "model_type": "gemma3_text",
            "hidden_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "num_hidden_layers": 1,
            "intermediate_size": 256,
            "head_dim": 32,
        },
        vision_config={
            "model_type": "siglip_vision_model",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "image_size": 28,
            "patch_size": 14,
        },
    ).save_pretrained(tmp_path)

    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), max_model_len=32, dtype="float32"
        ),
        scheduler_config=SchedulerConfig(
            is_encoder_decoder=False,
            max_num_seqs=num_tokens,
            max_num_batched_tokens=16,
            max_model_len=32,
        ),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL,
            prefill_cudagraph_capture_token_sizes=[num_tokens],
            decode_cudagraph_capture_request_sizes=[num_tokens],
        ),
    )
    assert vllm_config.model_config.supports_multimodal_inputs

    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: object(),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils, "prepare_inputs_to_capture", lambda *a, **kw: ({}, {})
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils, "set_forward_context", lambda *a, **kw: nullcontext()
    )
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens, num_tokens)

    def capture(self, create_forward_fn, progress_bar_desc):
        create_forward_fn(desc)(CUDAGraphMode.NONE)

    monkeypatch.setattr(gpu_cudagraph_utils.CudaGraphManager, "capture", capture)

    calls = []

    class _Model(torch.nn.Module):
        def forward(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros(num_tokens, 128)

    model = _Model()
    model_state = DefaultModelState(
        vllm_config, model, EncoderCache(), torch.device("cpu")
    )
    assert model_state.rope_state is None
    manager = gpu_cudagraph_utils.ModelCudaGraphManager(
        vllm_config, torch.device("cpu"), CUDAGraphMode.FULL, {1: num_tokens}
    )
    manager.capture(
        model,
        model_state,
        InputBuffers(num_tokens, num_tokens, torch.device("cpu")),
        None,
        MagicMock(),
        [],
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
    )

    assert len(calls) == 1
    assert calls[0]["input_ids"] is None
    assert calls[0]["inputs_embeds"] is not None
    assert (
        calls[0]["inputs_embeds"].data_ptr()
        == model_state.encoder_runner.inputs_embeds[:num_tokens].data_ptr()
    )
    assert list(calls[0].keys())[:4] == [
        "input_ids",
        "positions",
        "inputs_embeds",
        "intermediate_tensors",
    ]


_DECODE_QUERY_LEN = 3


def _create_decode_vllm_config(
    capture_sizes: list[int],
    num_speculative_tokens: int = 0,
    dynamic_spec_schedule: list[tuple[int, int, int]] | None = None,
    max_num_seqs: int = 8,
    use_kda_recoverssm: bool = False,
    decode_sizes: list[int] | None = None,
    max_decode_tokens: int | None = None,
    max_model_len: int = 8192,
) -> MagicMock:
    if decode_sizes is None:
        # The deprecated shared sizes set both kinds of graphs.
        compilation_config = CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=capture_sizes,
        )
        compilation_config.max_cudagraph_capture_size = capture_sizes[-1]
    else:
        compilation_config = CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            prefill_cudagraph_capture_token_sizes=capture_sizes,
            decode_cudagraph_capture_request_sizes=decode_sizes,
            max_decode_cudagraph_capture_tokens=max_decode_tokens,
        )

    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.compilation_config = compilation_config
    vllm_config.model_config.max_model_len = max_model_len
    vllm_config.scheduler_config = SchedulerConfig.default_factory(
        max_num_seqs=max_num_seqs
    )
    vllm_config.parallel_config = ParallelConfig()
    vllm_config.cache_config = SimpleNamespace(use_kda_recoverssm=use_kda_recoverssm)
    vllm_config.num_speculative_tokens = num_speculative_tokens
    vllm_config.num_spec_tokens_for_verification = num_speculative_tokens
    if dynamic_spec_schedule is None:
        vllm_config.speculative_config = None
    else:
        speculative_config = MagicMock()
        speculative_config.uses_dynamic_speculative_decoding.return_value = True
        speculative_config.num_speculative_tokens_per_batch_size = dynamic_spec_schedule
        speculative_config.enable_adaptive_verification = False
        vllm_config.speculative_config = speculative_config
    _split_capture_sizes(vllm_config, legacy_sizes=decode_sizes is None)
    return vllm_config


def _split_capture_sizes(vllm_config: MagicMock, legacy_sizes: bool) -> None:
    """Resolve the prefill and decode sizes, as config resolution does."""
    vllm_config.uniform_decode_query_len = vllm_config.num_speculative_tokens + 1
    vllm_config.get_decode_cudagraph_query_lens = lambda decode_query_len: (
        VllmConfig.get_decode_cudagraph_query_lens(vllm_config, decode_query_len)
    )
    vllm_config.get_varlen_decode_cudagraph_token_sizes = lambda decode_query_len: (
        VllmConfig.get_varlen_decode_cudagraph_token_sizes(
            vllm_config, decode_query_len
        )
    )
    VllmConfig._split_cudagraph_capture_sizes(
        vllm_config,
        legacy_sizes,
        VllmConfig.get_decode_cudagraph_query_lens(
            vllm_config, vllm_config.uniform_decode_query_len
        ),
    )
    vllm_config.compilation_config.post_init_cudagraph_sizes()


def _make_spec_decode_manager(
    monkeypatch,
    decode_query_len: int = _DECODE_QUERY_LEN,
    capture_sizes: list[int] | None = None,
    num_speculative_tokens: int | None = None,
    dynamic_spec_schedule: list[tuple[int, int, int]] | None = None,
    max_num_seqs: int = 8,
    use_kda_recoverssm: bool = False,
    varlen_decode: bool = False,
    decode_sizes: list[int] | None = None,
) -> gpu_cudagraph_utils.CudaGraphManager:
    if num_speculative_tokens is None:
        num_speculative_tokens = decode_query_len - 1
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: object(),
    )
    vllm_config = _create_decode_vllm_config(
        capture_sizes or [1, 2, 4, 8, 16, 24],
        num_speculative_tokens=num_speculative_tokens,
        dynamic_spec_schedule=dynamic_spec_schedule,
        max_num_seqs=max_num_seqs,
        use_kda_recoverssm=use_kda_recoverssm,
        decode_sizes=decode_sizes,
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens=VllmConfig.get_decode_cudagraph_query_lens(
            vllm_config, decode_query_len
        ),
        varlen_decode=varlen_decode,
    )
    manager._graphs_captured = True
    return manager


@pytest.mark.parametrize("decode_query_len", [1, 3])
def test_decode_capture_sizes_are_request_counts(monkeypatch, decode_query_len):
    """Each runner captures the uniform decode sizes at its own query length,
    and the mixed sizes alone back other batches; `[]` captures none of a kind."""
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform, "get_global_graph_pool", lambda: None
    )

    def capture_plan(decode_sizes, mixed_sizes):
        vllm_config = _create_decode_vllm_config(
            [1, 2, 4, 8, 16, 24], num_speculative_tokens=2
        )
        compilation_config = vllm_config.compilation_config
        compilation_config.decode_cudagraph_capture_request_sizes = decode_sizes
        compilation_config.prefill_cudagraph_capture_token_sizes = mixed_sizes
        manager = gpu_cudagraph_utils.CudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            decode_query_lens={decode_query_len: 8},
        )
        descs = manager._capture_descs
        return (
            sorted(
                (d.num_reqs, d.num_tokens) for d in descs.get(CUDAGraphMode.FULL, [])
            ),
            sorted(d.num_tokens for d in descs.get(CUDAGraphMode.PIECEWISE, [])),
        )

    q = decode_query_len
    assert capture_plan([1, 2, 5], [8, 16]) == (
        [(1, q), (2, 2 * q), (5, 5 * q)],
        [8, 16],
    )
    assert capture_plan([], [8]) == ([], [8])
    assert capture_plan([2], []) == ([(2, 2 * q)], [])


def test_recoverssm_keeps_mixed_graphs_past_the_decode_token_cap(monkeypatch):
    """KDA RecoverSSM keeps the mixed graphs above max_num_seqs * (num_spec + 1)
    tokens."""

    def mixed_sizes(use_kda_recoverssm: bool) -> list[int]:
        manager = _make_spec_decode_manager(
            monkeypatch, max_num_seqs=2, use_kda_recoverssm=use_kda_recoverssm
        )
        return sorted(
            d.num_tokens for d in manager._capture_descs[CUDAGraphMode.PIECEWISE]
        )

    assert max(mixed_sizes(True)) > 2 * _DECODE_QUERY_LEN
    assert mixed_sizes(True) == mixed_sizes(False)


def test_varlen_decode_graphs_take_the_decode_cap_as_a_token_budget(monkeypatch):
    """Adaptive verification's decode graphs are token-keyed up to the decode
    request cap times the query length, whatever the prefill sizes are."""
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform, "get_global_graph_pool", lambda: None
    )

    def varlen_tokens(prefill_sizes, max_decode_tokens=None):
        vllm_config = _create_decode_vllm_config(
            prefill_sizes,
            num_speculative_tokens=3,
            decode_sizes=[1, 2, 4],
            max_decode_tokens=max_decode_tokens,
        )
        manager = gpu_cudagraph_utils.CudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            decode_query_lens={4: 8},
            varlen_decode=True,
        )
        return sorted(
            d.num_tokens
            for d in manager._capture_descs[CUDAGraphMode.FULL]
            if d.max_query_len is not None
        )

    assert varlen_tokens([8, 64]) == varlen_tokens([24]) == [1, 2, 4, 8, 10, 12, 14, 16]
    # The decode token budget bounds them like uniform decode graphs.
    assert varlen_tokens([24], max_decode_tokens=10) == [1, 2, 4, 8, 10]


def test_decode_graphs_stay_within_the_recorded_max(monkeypatch):
    """A drafter that runs a query length at more requests than the target does
    (DFlash's K + 1 under dynamic speculative decoding) captures no graph wider
    than the recorded max_cudagraph_capture_size, which backends size by."""
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform, "get_global_graph_pool", lambda: None
    )
    vllm_config = _create_decode_vllm_config(
        [1, 2, 4, 8, 16, 24],
        num_speculative_tokens=3,
        dynamic_spec_schedule=[(1, 2, 3), (3, 8, 1)],
        decode_sizes=[1, 2, 4, 8],
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens={4: 8},
    )
    widest = max(d.num_tokens for d in manager._capture_descs[CUDAGraphMode.FULL])
    assert widest <= vllm_config.compilation_config.max_cudagraph_capture_size


@pytest.mark.parametrize(
    "max_decode_tokens,dynamic_spec_schedule",
    [(None, None), (32, None), (40, None), (None, [(1, 2, 3), (3, 16, 1)])],
)
def test_deepseek_v41_metadata_graphs_match_the_forward_graphs(
    monkeypatch, max_decode_tokens, dynamic_spec_schedule
):
    """DeepSeek-V4.1's recorded metadata builds serve exactly the FULL decode
    graphs: a budget-truncated boundary graph has its key, and no key is
    recorded past the budget or the widest query length's reach."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.runtime import (
        metadata_graphs,
    )

    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform, "get_global_graph_pool", lambda: None
    )
    vllm_config = _create_decode_vllm_config(
        [8, 16, 32, 64],
        num_speculative_tokens=3,
        dynamic_spec_schedule=dynamic_spec_schedule,
        max_num_seqs=16,
        decode_sizes=[1, 2, 4, 8, 12, 16],
        max_decode_tokens=max_decode_tokens,
    )
    vllm_config.get_decode_cudagraph_query_lens = lambda q: (
        VllmConfig.get_decode_cudagraph_query_lens(vllm_config, q)
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens=vllm_config.get_decode_cudagraph_query_lens(4),
    )
    forward = {
        d.num_reqs
        for d in manager._capture_descs[CUDAGraphMode.FULL]
        if d.uniform_token_count == 4 and d.num_reqs is not None
    }

    keys = metadata_graphs.AttnMetadataCudaGraphs(vllm_config, 4).capture_keys()

    assert {padded for _, padded, _, _ in keys} == forward
    assert sorted(n for n, _, _, _ in keys) == list(range(1, max(forward) + 1))


def test_decode_graph_must_hold_every_request(monkeypatch):
    """A decode batch with more requests than its tokens imply (prefill context
    parallel shards the tokens) takes no decode graph too small for it, and
    falls back to a token-keyed graph."""
    manager = _make_spec_decode_manager(
        monkeypatch, decode_query_len=1, capture_sizes=[1, 2, 4, 8, 16], max_num_seqs=16
    )
    rank_a = manager.dispatch(
        num_reqs=10, num_tokens=5, uniform_token_count=1, num_active_loras=0
    )
    rank_b = manager.dispatch(
        num_reqs=4, num_tokens=5, uniform_token_count=1, num_active_loras=0
    )
    assert (rank_a.cg_mode, rank_a.num_tokens) == (CUDAGraphMode.PIECEWISE, 8)
    assert (rank_b.cg_mode, rank_b.num_tokens) == (CUDAGraphMode.FULL, 8)


def _dispatch_dp_pair(manager, batches, parallel_config=None):
    allow_ubatching = parallel_config is not None
    votes = []
    for num_reqs, num_tokens, query_len in batches:
        desc = manager.dispatch(num_reqs, num_tokens, query_len, num_active_loras=0)
        # Tokens, mode, uniform length, max query length, ubatching, requests, drafts.
        votes.append(
            torch.tensor(
                [
                    num_tokens,
                    desc.cg_mode.value,
                    query_len,
                    -1,
                    int(allow_ubatching),
                    num_reqs,
                    0,
                ],
                dtype=torch.int32,
            )
        )

    results = []
    with patch.object(dp_utils, "get_dp_group") as group:
        for rank, (num_reqs, num_tokens, query_len) in enumerate(batches):
            peer = 1 - rank

            def all_reduce(tensor, peer=peer):
                tensor[:, peer] += votes[peer]

            group.return_value.cpu_all_reduce_ = all_reduce
            results.append(
                dispatch_cg_and_sync_dp(
                    manager,
                    num_reqs,
                    num_tokens,
                    query_len,
                    dp_size=2,
                    dp_rank=rank,
                    parallel_config=parallel_config,
                    allow_ubatching=allow_ubatching,
                    uniform_decode=query_len == 1,
                )
            )
    return results


@pytest.mark.parametrize(
    ("batches", "expected_mode", "expected_tokens"),
    [
        pytest.param(
            [(2, 1, 1), (3, 2, 1)], CUDAGraphMode.FULL, 4, id="full-fits-after-padding"
        ),
        pytest.param(
            [(10, 5, 1), (4, 2, 1)], CUDAGraphMode.PIECEWISE, 16, id="full-too-small"
        ),
    ],
)
def test_dp_redispatch_agrees_on_a_graph_that_fits(
    monkeypatch, batches, expected_mode, expected_tokens
):
    manager = _make_spec_decode_manager(
        monkeypatch,
        decode_query_len=1,
        capture_sizes=[16],
        decode_sizes=[1, 4, 8],
        max_num_seqs=16,
    )
    results = _dispatch_dp_pair(manager, batches)
    desc = results[0][0]
    assert desc == results[1][0]
    assert (desc.cg_mode, desc.num_tokens) == (expected_mode, expected_tokens)
    max_num_reqs = max(num_reqs for num_reqs, _, _ in batches)
    assert desc.num_reqs is None or desc.num_reqs >= max_num_reqs
    for _, sync in results:
        assert sync is not None and not sync.eager
        assert sync.num_tokens_across_dp.tolist() == [expected_tokens, expected_tokens]


def test_dp_redispatch_without_a_shared_graph_keeps_local_eager_sizes(monkeypatch):
    manager = _make_spec_decode_manager(
        monkeypatch,
        capture_sizes=[1],
        decode_sizes=[1, 2],
        max_num_seqs=2,
        dynamic_spec_schedule=[(1, 1, 2), (2, 2, 0)],
    )
    # Both ranks have FULL graphs for their own query length, but no shared graph.
    batches = [(1, 3, 3), (2, 2, 1)]
    for (desc, sync), (num_reqs, num_tokens, _) in zip(
        _dispatch_dp_pair(manager, batches), batches, strict=True
    ):
        assert desc == BatchExecutionDescriptor(
            CUDAGraphMode.NONE, num_tokens, num_reqs
        )
        assert sync is not None and sync.eager
        assert sync.num_tokens_across_dp.tolist() == [3, 2]


def test_dp_eager_microbatches_keep_local_request_counts(monkeypatch):
    manager = _make_spec_decode_manager(monkeypatch, decode_query_len=1)
    parallel_config = ParallelConfig(enable_dbo=True, dbo_decode_token_threshold=2)
    batches = [(2, 2, 1), (3, 3, 1)]
    # Only whole-batch graphs are available, so both ranks microbatch eagerly.
    results = _dispatch_dp_pair(manager, batches, parallel_config=parallel_config)
    for (desc, sync), (num_reqs, _, _) in zip(results, batches, strict=True):
        assert desc == BatchExecutionDescriptor(
            CUDAGraphMode.NONE, 3, num_reqs, num_ubatches=2
        )
        assert sync is not None and sync.eager
        assert sync.num_reqs == 3
        assert sync.num_tokens_across_dp.tolist() == [3, 3]


def test_uniform_decode_pads_up_to_full_graph(monkeypatch):
    manager = _make_spec_decode_manager(monkeypatch)
    # A non-uniform batch of the same size takes the PIECEWISE graph.
    desc = manager.dispatch(
        num_reqs=5, num_tokens=15, uniform_token_count=None, num_active_loras=0
    )
    assert (desc.cg_mode, desc.num_tokens) == (CUDAGraphMode.PIECEWISE, 16)

    desc = manager.dispatch(
        num_reqs=5,
        num_tokens=15,
        uniform_token_count=_DECODE_QUERY_LEN,
        num_active_loras=0,
    )

    assert desc.cg_mode == CUDAGraphMode.FULL
    assert desc.uniform_token_count == _DECODE_QUERY_LEN
    assert desc.num_tokens == 18
    assert desc.num_reqs == 6


def test_uniform_decode_exact_match_is_not_over_padded(monkeypatch):
    manager = _make_spec_decode_manager(monkeypatch)

    desc = manager.dispatch(
        num_reqs=3,
        num_tokens=9,
        uniform_token_count=_DECODE_QUERY_LEN,
        num_active_loras=0,
    )

    assert desc.cg_mode == CUDAGraphMode.FULL
    assert desc.num_tokens == 9
    assert desc.num_reqs == 3


def test_mixed_batch_never_selects_a_uniform_decode_graph(monkeypatch):
    manager = _make_spec_decode_manager(monkeypatch)

    desc = manager.dispatch(
        num_reqs=2,
        num_tokens=12,
        uniform_token_count=None,
        num_active_loras=0,
    )

    assert desc.cg_mode == CUDAGraphMode.PIECEWISE
    assert desc.uniform_token_count is None
    assert desc.num_tokens == 16


def test_varlen_decode_graph_takes_bounded_decode_batches_only(monkeypatch):
    """A varlen decode graph replays any decode batch within its query-length
    bound. The runner passes no bound for a batch that is not decode-eligible,
    which must not replay one however short the prefill is."""
    manager = _make_spec_decode_manager(monkeypatch, varlen_decode=True)

    def dispatch(max_query_len):
        return manager.dispatch(
            num_reqs=3,
            num_tokens=6,
            uniform_token_count=None,
            num_active_loras=0,
            max_query_len=max_query_len,
        )

    desc = dispatch(_DECODE_QUERY_LEN)
    assert desc.cg_mode == CUDAGraphMode.FULL
    assert desc.max_query_len == _DECODE_QUERY_LEN
    assert dispatch(None).cg_mode == CUDAGraphMode.PIECEWISE
    assert dispatch(_DECODE_QUERY_LEN + 1).cg_mode == CUDAGraphMode.PIECEWISE


@pytest.mark.parametrize(
    "adaptive,num_tokens,has_prefill,decode_eligible,dp_size,peer_query_len",
    [
        (False, 16, False, True, 1, None),
        (True, 16, False, True, 1, None),
        (True, 8, False, True, 1, None),
        (True, 16, True, False, 1, None),
        pytest.param(True, 16, True, True, 1, None, id="decode-eligible-prefill-tail"),
        pytest.param(True, 16, False, True, 2, None, id="dp-peer-prefill"),
        pytest.param(True, 8, False, True, 2, 4, id="dp-peer-longer-decode"),
    ],
)
def test_draft_prefill_matches_shared_target_metadata_shape(
    monkeypatch,
    adaptive,
    num_tokens,
    has_prefill,
    decode_eligible,
    dp_size,
    peer_query_len,
):
    """Draft prefill must reuse the target's padded request layout, even after AV."""
    target = _make_spec_decode_manager(
        monkeypatch,
        decode_query_len=4,
        capture_sizes=[1, 2, 4, 8, 16, 32],
        varlen_decode=adaptive,
    )
    collective_calls = 0

    def all_reduce(tensor):
        nonlocal collective_calls
        collective_calls += 1
        assert collective_calls == 1, "Draft prefill must reuse the target's DP sync"
        tensor[:, 1] = torch.tensor(
            [
                16,
                CUDAGraphMode.PIECEWISE.value
                if peer_query_len is None
                else CUDAGraphMode.FULL.value,
                peer_query_len or 0,
                peer_query_len or -1,
                0,
                4,
                0,
            ]
        )

    monkeypatch.setattr(
        dp_utils, "get_dp_group", lambda: SimpleNamespace(cpu_all_reduce_=all_reduce)
    )
    max_query_len = num_tokens // 4
    target_desc, target_sync = dispatch_cg_and_sync_dp(
        target,
        4,
        num_tokens,
        max_query_len if decode_eligible else None,
        dp_size=dp_size,
        dp_rank=0,
        max_query_len=max_query_len if decode_eligible else None,
    )
    hidden_states = torch.zeros(target_desc.num_tokens, 1)

    class _Speculator(spec_module.TargetDependentARSpeculator):
        max_model_len = 4096

        def load_draft_model(self, target_model, target_attn_layer_names):
            raise NotImplementedError

    speculator = object.__new__(_Speculator)
    speculator.__dict__.update(
        vllm_config=target.vllm_config,
        device=torch.device("cpu"),
        num_speculative_steps=3,
        enable_adaptive_verification=adaptive,
        max_num_reqs=8,
        dp_size=dp_size,
        dp_rank=0,
        pcp_manager=None,
        hidden_states=torch.empty_like(hidden_states),
        last_token_indices=None,
        current_draft_step=None,
        input_buffers=None,
        _copy_request_inputs=lambda *a, **kw: None,
    )
    speculator.init_cudagraph_manager(CUDAGraphMode.FULL_AND_PIECEWISE)
    assert speculator.prefill_cudagraph_manager is not None
    speculator.prefill_cudagraph_manager._graphs_captured = True
    batch = SimpleNamespace(
        num_reqs=4,
        num_tokens=num_tokens,
        num_tokens_after_padding=target_desc.num_tokens,
        num_scheduled_tokens=torch.full((4,), max_query_len).numpy(),
        seq_lens_cpu_upper_bound=torch.full((8,), 128),
        idx_mapping=None,
        has_prefill=has_prefill,
        decode_graph_eligible=decode_eligible,
    )
    monkeypatch.setattr(spec_module, "prepare_prefill_inputs", lambda *a: None)
    dispatch = spec_module.dispatch_cg_and_sync_dp

    class Dispatched(Exception):
        pass

    def stop_after_dispatch(*args, **kwargs):
        raise Dispatched(dispatch(*args, **kwargs)[0])

    monkeypatch.setattr(spec_module, "dispatch_cg_and_sync_dp", stop_after_dispatch)
    with pytest.raises(Dispatched) as result:
        spec_module.TargetDependentARSpeculator.propose(
            speculator,
            batch,
            {},
            {},
            hidden_states,
            None,
            num_sampled=None,
            num_rejected=None,
            last_sampled=None,
            next_prefill_tokens=None,
            temperature=None,
            seeds=None,
            dp_sync_state=target_sync,
        )

    assert result.value.args[0] == target_desc
    if dp_size > 1:
        assert collective_calls == 1
        assert target_sync is not None
        assert target_sync.max_query_len == peer_query_len


def test_mixed_batch_at_decode_only_token_count_still_gets_a_graph(monkeypatch):
    """A mixed batch must not fall to eager where only decode graphs are staged.

    `round_up(size, decode_query_len)` lands FULL decode graphs on token counts
    the PIECEWISE ladder never uses -- with capture sizes [1, 2, 4, 8, 16, 24]
    and query length 3, FULL covers 3, 6, 9 and 18 while PIECEWISE has only
    1, 2, 4, 8, 16, 24. Building each mode's candidate ranges independently keeps
    a PIECEWISE graph reachable there. Deriving the ranges from the staged sizes
    instead offers a mixed batch nothing but decode descriptors, whose
    `uniform_token_count` it can never match, so it runs fully eager.
    """
    manager = _make_spec_decode_manager(monkeypatch)

    decode_only_token_counts = sorted(
        {desc.num_tokens for desc in manager._capture_descs[CUDAGraphMode.FULL]}
        - {desc.num_tokens for desc in manager._capture_descs[CUDAGraphMode.PIECEWISE]}
    )
    # Guard the premise: with no such token counts this test would cover nothing.
    assert decode_only_token_counts

    for num_tokens in decode_only_token_counts:
        desc = manager.dispatch(
            num_reqs=1,
            num_tokens=num_tokens,
            uniform_token_count=None,
            num_active_loras=0,
        )
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE, num_tokens
        assert desc.uniform_token_count is None, num_tokens
        assert desc.num_tokens >= num_tokens, num_tokens


def test_uniform_decode_beyond_capture_ladder_falls_back(monkeypatch):
    manager = _make_spec_decode_manager(monkeypatch)

    desc = manager.dispatch(
        num_reqs=9,
        num_tokens=27,
        uniform_token_count=_DECODE_QUERY_LEN,
        num_active_loras=0,
    )

    assert desc.cg_mode == CUDAGraphMode.NONE


def test_dynamic_spec_decode_shared_token_count_stays_reachable(monkeypatch):
    """Every captured decode graph must remain reachable from dispatch().

    Under dynamic speculative decoding `decode_query_lens` is a list, and the
    staging loop rounds each capture size up to *every* query length. Several
    decode graphs therefore land on the same `num_tokens` -- e.g. capture size
    2 stages both `round_up(2, 1) == 2` and `round_up(2, 2) == 2`. Building
    the candidate ranges one descriptor at a time would give all but the first
    of those an empty range, so they would never enter a candidate list and
    their batches would silently fall through to PIECEWISE.
    """
    manager = _make_spec_decode_manager(
        monkeypatch,
        decode_query_len=4,
        capture_sizes=[2, 4, 6, 8],
        num_speculative_tokens=3,
        # max_num_seqs is 8, and K narrows as the batch grows, so the schedule
        # covers K 3, 2, 1 and 0, giving decode_query_lens [1, 2, 3, 4].
        dynamic_spec_schedule=[(1, 2, 3), (3, 4, 2), (5, 6, 1), (7, 8, 0)],
    )

    full_descs = manager._capture_descs[CUDAGraphMode.FULL]
    by_num_tokens: dict[int, list] = defaultdict(list)
    for desc in full_descs:
        by_num_tokens[desc.num_tokens].append(desc)
    # Guard the premise: without collisions this test would not cover the bug.
    assert any(len(descs) > 1 for descs in by_num_tokens.values())

    for desc in full_descs:
        assert desc.num_reqs is not None
        assert (
            manager.dispatch(
                num_reqs=desc.num_reqs,
                num_tokens=desc.num_tokens,
                uniform_token_count=desc.uniform_token_count,
                num_active_loras=0,
            )
            == desc
        ), desc


@pytest.mark.parametrize("specialize", [False, True])
def test_speculator_replays_graph_for_runtime_width(monkeypatch, specialize):
    """Equal batch shapes must replay the graph captured for the selected K."""
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform, "get_global_graph_pool", lambda: object()
    )
    monkeypatch.setattr(gpu_cudagraph_utils, "get_offloader", MagicMock)
    monkeypatch.setattr(
        spec_cudagraph_utils, "prepare_inputs_to_capture", lambda *a, **kw: ({}, {})
    )
    forward = MagicMock()
    replayed_widths: list[int] = []

    def capture(manager, create_forward_fn, progress_bar_desc):
        for desc in manager._capture_descs[CUDAGraphMode.FULL]:
            create_forward_fn(desc)(CUDAGraphMode.FULL)
            k = forward.call_args.kwargs["num_speculative_steps"]
            graph = MagicMock()
            graph.replay.side_effect = lambda k=k: replayed_widths.append(k)
            manager.graphs[desc] = graph
        manager._graphs_captured = True

    monkeypatch.setattr(gpu_cudagraph_utils.CudaGraphManager, "capture", capture)
    manager = spec_cudagraph_utils.SpeculatorCudaGraphManager(
        _create_decode_vllm_config(
            capture_sizes=[4],
            num_speculative_tokens=4,
            dynamic_spec_schedule=[(1, 2, 4), (3, 4, 2), (5, 6, 1), (7, 8, 0)],
            decode_sizes=[4],
        ),
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_lens={1: 8},
    )
    manager.capture(
        forward,
        MagicMock(),
        MagicMock(),
        MagicMock(),
        [],
        MagicMock(),
        specialize_spec_tokens=specialize,
    )
    captured_widths = [4, 2] if specialize else [4]
    assert [c.kwargs["num_speculative_steps"] for c in forward.call_args_list] == (
        captured_widths
    )

    for k in (2, 4, 2, 3):
        desc, _ = dispatch_cg_and_sync_dp(
            manager,
            num_reqs=3,
            num_tokens=3,
            uniform_token_count=1,
            dp_size=1,
            dp_rank=0,
        )
        desc = manager.specialize_spec_tokens(desc, k)
        captured_k = k if specialize else 4
        if captured_k in captured_widths:
            assert desc.cg_mode == CUDAGraphMode.FULL
            assert desc.num_tokens == 4
            manager.run_fullgraph(desc)
            assert replayed_widths[-1] == captured_k
        else:
            assert desc.cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize(
    "decode_query_len,capture_sizes",
    [(1, [1, 2, 4, 8]), (2, [2, 4, 8, 16]), (8, [8, 16, 32, 64])],
)
def test_divisor_query_len_dispatch_is_unchanged(
    monkeypatch, decode_query_len, capture_sizes
):
    manager = _make_spec_decode_manager(
        monkeypatch,
        decode_query_len=decode_query_len,
        capture_sizes=capture_sizes,
    )

    max_reqs = capture_sizes[-1] // decode_query_len
    for num_reqs in range(1, max_reqs + 1):
        num_tokens = num_reqs * decode_query_len
        desc = manager.dispatch(
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            uniform_token_count=decode_query_len,
            num_active_loras=0,
        )
        expected = min(s for s in capture_sizes if s >= num_tokens)
        assert desc.cg_mode == CUDAGraphMode.FULL, num_tokens
        assert desc.num_tokens == expected, num_tokens
        assert desc.num_reqs == expected // decode_query_len, num_tokens


def test_cudagraph_candidates_skip_sizes_exceeding_max_model_len(monkeypatch):
    """Full/mixed CUDA graph candidates must not exceed max_num_reqs * max_model_len."""
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: object(),
    )
    vllm_config = _create_decode_vllm_config(
        [1, 8, 512],
        num_speculative_tokens=0,
        max_num_seqs=1,
        max_model_len=448,
    )

    with patch.object(gpu_cudagraph_utils.logger, "warning") as warning:
        manager = gpu_cudagraph_utils.CudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            decode_query_lens={1: 1},
        )
    warning.assert_called_once()
    assert warning.call_args.args[1:] == ([512], 448)

    all_descs = [desc for descs in manager._capture_descs.values() for desc in descs]
    assert all(desc.num_tokens <= 448 for desc in all_descs)
    assert any(desc.num_tokens == 8 for desc in all_descs)


def _configure_pcp_speculator_vllm_config(
    vllm_config: MagicMock,
    *,
    is_hybrid: bool,
    num_speculative_tokens: int = 3,
    max_num_batched_tokens: int = 32,
    hidden_size: int = 4,
) -> None:
    from tests.v1.spec_decode.utils import fake_speculative_config

    vllm_config.model_config.is_hybrid = is_hybrid
    vllm_config.model_config.dtype = torch.float32
    vllm_config.model_config.use_fp64_gumbel = False
    vllm_config.model_config.supports_multimodal_inputs = False
    vllm_config.scheduler_config.max_num_batched_tokens = max_num_batched_tokens
    vllm_config.cache_config.kv_sharing_fast_prefill = False
    vllm_config.watermark_config = None
    vllm_config.parallel_config = ParallelConfig(
        prefill_context_parallel_size=2,
        decode_context_parallel_size=1,
        distributed_executor_backend="mp",
    )
    vllm_config.get_draft_decode_cudagraph_request_sizes = lambda: (
        VllmConfig.get_draft_decode_cudagraph_request_sizes(vllm_config)
    )
    vllm_config.get_decode_cudagraph_query_lens = lambda q: (
        VllmConfig.get_decode_cudagraph_query_lens(vllm_config, q)
    )
    vllm_config.speculative_config = fake_speculative_config(
        method="mtp",
        num_speculative_tokens=num_speculative_tokens,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(),
            get_hidden_size=lambda: hidden_size,
            get_vocab_size=lambda: 16,
        ),
        draft_decode_context_parallel_size=1,
        use_local_argmax_reduction=False,
        draft_sample_method="greedy",
        enable_adaptive_verification=False,
        prefill_context_kv_only=False,
        uses_dynamic_speculative_decoding=lambda: False,
        use_multi_module_mtp=lambda: False,
        use_gemma4_mtp=lambda: False,
        draft_max_model_len=None,
        moe_backend=None,
        attention_backend=None,
        kv_cache_dtype=None,
    )


@pytest.mark.parametrize("is_hybrid", [False, True])
@pytest.mark.parametrize(
    "cudagraph_mode",
    [
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ],
)
@pytest.mark.parametrize("num_reqs", [1, 2, 3, 4])
def test_pcp_sharded_decode_target_and_draft_prefill_dispatch_agree(
    monkeypatch, is_hybrid, cudagraph_mode, num_reqs
):
    """Under PCP sharded decode, owner and empty/partial ranks must dispatch the
    exact same target and draft-prefill CUDA graph descriptor, including hybrid
    models and multi-request FULL decode graphs."""
    from dataclasses import replace

    from vllm.v1.worker.gpu import pcp_manager as pcp_manager_module
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.spec_decode import speculator as base_spec_module
    from vllm.v1.worker.utils import get_uniform_decode_token_count

    device = torch.device("cpu")
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: object(),
    )
    monkeypatch.setattr(base_spec_module, "_target_feeds_hc_residual", lambda _: False)
    monkeypatch.setattr(
        pcp_manager_module,
        "async_tensor_h2d",
        lambda val, device=None, dtype=None, out=None: (
            out.copy_(torch.as_tensor(val))
            if out is not None
            else torch.as_tensor(val, dtype=dtype)
        ),
    )

    vllm_config = _create_decode_vllm_config(
        [1, 2, 4, 8, 16, 32],
        num_speculative_tokens=3,
        max_num_seqs=8,
        decode_sizes=[1, 2, 4, 8],
    )
    _configure_pcp_speculator_vllm_config(
        vllm_config, is_hybrid=is_hybrid, max_num_batched_tokens=32
    )

    target_manager = gpu_cudagraph_utils.ModelCudaGraphManager(
        vllm_config=vllm_config,
        device=device,
        cudagraph_mode=cudagraph_mode,
        decode_query_lens=vllm_config.get_decode_cudagraph_query_lens(4),
    )
    target_manager._graphs_captured = True

    class _DraftModel(torch.nn.Module):
        pass

    class _Speculator(spec_module.TargetDependentARSpeculator):
        def load_draft_model(self, target_model, target_attn_layer_names):
            return _DraftModel()

    kv_cache_config = KVCacheConfig(
        num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[]
    )
    block_tables = MagicMock()
    block_tables.cp_size = 1

    query_len = 4
    total_tokens = num_reqs * query_len
    scheduled = torch.full((num_reqs,), query_len, dtype=torch.int32).numpy()
    is_prefilling = torch.zeros(num_reqs, dtype=torch.bool).numpy()
    uniform_tok = get_uniform_decode_token_count(
        num_reqs, total_tokens, query_len, decode_graph_eligible=True
    )

    orig_dispatch = spec_module.dispatch_cg_and_sync_dp
    rank_descs = []
    for pcp_rank in range(2):
        manager = PCPManager(
            pcp_world_size=2,
            pcp_rank=pcp_rank,
            device=device,
            shard_decode_requests=True,
            max_num_reqs=8,
            max_num_tokens=32,
        )
        dispatch_tokens = manager.get_num_tokens_for_dispatch(scheduled, is_prefilling)
        target_desc, _ = dispatch_cg_and_sync_dp(
            target_manager,
            num_reqs,
            dispatch_tokens,
            uniform_tok,
            dp_size=1,
            dp_rank=0,
            max_query_len=query_len,
            parallel_config=vllm_config.parallel_config,
        )
        global_buffers = InputBuffers(8, 32, device)
        global_batch = InputBatch.make_dummy(
            num_reqs, total_tokens, global_buffers, max_query_len=query_len
        )
        global_batch = replace(
            global_batch,
            is_prefilling_np=is_prefilling,
            has_prefill=False,
            decode_graph_eligible=True,
        )
        local_batch = manager.partition_batch(global_batch, target_desc)

        speculator = _Speculator(vllm_config, device)
        speculator.load_model(torch.nn.Module())
        speculator.pcp_manager = manager
        speculator.set_attn(
            MagicMock(),
            kv_cache_config,
            block_tables,
            global_buffers,
            [],
            [],
        )
        speculator.init_cudagraph_manager(cudagraph_mode)
        assert speculator.prefill_cudagraph_manager is not None
        assert speculator.prefill_cudagraph_manager.cudagraph_mode == cudagraph_mode
        speculator.prefill_cudagraph_manager._graphs_captured = True

        monkeypatch.setattr(spec_module, "prepare_prefill_inputs", lambda *a: None)
        captured_desc: list[BatchExecutionDescriptor] = []

        class _Stop(Exception):
            pass

        def intercept_dispatch(
            *args,
            _orig=orig_dispatch,
            _captured=captured_desc,
            **kwargs,
        ):
            desc, _ = _orig(*args, **kwargs)
            _captured.append(desc)
            raise _Stop

        monkeypatch.setattr(spec_module, "dispatch_cg_and_sync_dp", intercept_dispatch)
        with pytest.raises(_Stop):
            speculator.propose(
                global_batch,
                {},
                {},
                torch.zeros(local_batch.num_tokens_after_padding, 4),
                None,
                num_sampled=torch.ones(num_reqs, dtype=torch.int32),
                num_rejected=torch.zeros(num_reqs, dtype=torch.int32),
                last_sampled=torch.zeros(8, dtype=torch.int32),
                next_prefill_tokens=torch.zeros(8, dtype=torch.int32),
                temperature=torch.zeros(8, dtype=torch.float32),
                seeds=torch.zeros(8, dtype=torch.int64),
            )
        assert captured_desc == [target_desc]
        rank_descs.append(captured_desc[0])

    assert rank_descs[0] == rank_descs[1]
    expected_mode = (
        CUDAGraphMode.FULL
        if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        else CUDAGraphMode.PIECEWISE
    )
    assert rank_descs[0].cg_mode == expected_mode


def test_pcp_speculator_capture_wires_pcp_buffers_and_collectives(monkeypatch):
    """Speculator prefill capture must build PCP metadata, bind persistent local
    buffers across warmup + PIECEWISE/FULL capture, and clear draft_prefill_batch
    before decode capture."""
    from vllm.v1.worker.gpu import pcp_manager as pcp_manager_module
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.spec_decode import speculator as base_spec_module

    device = torch.device("cpu")
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: object(),
    )
    monkeypatch.setattr(base_spec_module, "_target_feeds_hc_residual", lambda _: False)
    all_gather_calls: list[int] = []

    def fake_all_gather(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        all_gather_calls.append(tensor.shape[0])
        return torch.cat([tensor, tensor], dim=dim)

    monkeypatch.setattr(
        pcp_manager_module,
        "get_pcp_group",
        lambda: SimpleNamespace(all_gather=fake_all_gather),
    )
    monkeypatch.setattr(
        spec_module, "set_forward_context", lambda *a, **kw: nullcontext()
    )
    monkeypatch.setattr(
        spec_module,
        "update_draft_inputs",
        lambda *a, **kw: None,
    )

    vllm_config = _create_decode_vllm_config(
        [4, 8],
        num_speculative_tokens=3,
        max_num_seqs=4,
        decode_sizes=[1, 2],
    )
    _configure_pcp_speculator_vllm_config(
        vllm_config, is_hybrid=True, max_num_batched_tokens=16
    )

    block_tables = SimpleNamespace(
        num_kv_cache_groups=1,
        input_block_tables=(torch.zeros((8, 2), dtype=torch.int32),),
        block_sizes=(16,),
        cp_size=1,
        cp_rank=0,
        cp_interleave=1,
        get_dummy_block_tables=lambda n: (torch.zeros((n, 2), dtype=torch.int32),),
        get_dummy_slot_mappings=lambda t: torch.full((1, t), -1, dtype=torch.int64),
        compute_slot_mappings=lambda idx, qsl, pos, n, out=None: torch.full(
            (1, n), -1, dtype=torch.int64
        ),
    )
    pcp_manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=device,
        shard_decode_requests=True,
        max_num_reqs=4,
        max_num_tokens=16,
        block_tables=block_tables,  # type: ignore[arg-type]
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[],
    )

    prefill_records: list[tuple[CUDAGraphMode, int, int, int, int]] = []
    decode_input_ptrs: list[int] = []

    class _DraftModel(torch.nn.Module):
        def forward(self, input_ids, positions, hidden_states, inputs_embeds=None):
            return torch.zeros_like(hidden_states)

    class _ModelState:
        max_model_len = 4096

        def prepare_attn(self, input_batch, cg_mode, bts, slots, groups, kv_cfg, **kw):
            return {"attn": SimpleNamespace(slots=slots)}

    class _Speculator(spec_module.TargetDependentARSpeculator):
        def load_draft_model(self, target_model, target_attn_layer_names):
            return _DraftModel()

        def sample_draft(self, hidden_states, *args, **kwargs):
            return torch.zeros(hidden_states.shape[0], dtype=torch.int64)

        def _prefill(self, num_reqs, num_tokens, attn_metadata, slot_mappings, *a, **k):
            cg_mode = a[1] if len(a) > 1 else k.get("cudagraph_runtime_mode")
            assert self.pcp_manager is not None
            assert self.pcp_manager.draft_prefill_batch is not None
            prefill_records.append(
                (
                    cg_mode,
                    num_reqs,
                    num_tokens,
                    self.pcp_manager.draft_prefill_batch.input_ids.data_ptr(),
                    attn_metadata["attn"].slots.shape[1],
                )
            )
            super()._prefill(
                num_reqs, num_tokens, attn_metadata, slot_mappings, *a, **k
            )

        def _fused_multi_step_decode(self, num_reqs, num_tokens_padded, *a, **k):
            assert self.pcp_manager is not None
            assert self.pcp_manager.draft_prefill_batch is None
            buf, _ = self.pcp_manager.get_draft_input_buffers(
                self.input_buffers, num_tokens_padded
            )
            decode_input_ptrs.append(buf.input_ids.data_ptr())
            super()._fused_multi_step_decode(num_reqs, num_tokens_padded, *a, **k)

        def _decode(self, num_reqs, num_tokens_padded, *a, **k):
            assert self.pcp_manager is not None
            assert self.pcp_manager.draft_prefill_batch is None
            buf, _ = self.pcp_manager.get_draft_input_buffers(
                self.input_buffers, num_tokens_padded
            )
            decode_input_ptrs.append(buf.input_ids.data_ptr())
            super()._decode(num_reqs, num_tokens_padded, *a, **k)

    speculator = _Speculator(vllm_config, device)
    speculator.load_model(torch.nn.Module())
    speculator.pcp_manager = pcp_manager
    speculator.set_attn(
        _ModelState(),  # type: ignore[arg-type]
        kv_cache_config,
        block_tables,  # type: ignore[arg-type]
        InputBuffers(4, 16, device),
        [],
        [],
    )
    speculator.init_cudagraph_manager(CUDAGraphMode.FULL_AND_PIECEWISE)

    @contextmanager
    def fake_graph_capture(_device, stream=None):
        yield SimpleNamespace(stream=object())

    with (
        patch.object(gpu_cudagraph_utils, "graph_capture", fake_graph_capture),
        patch.object(gpu_cudagraph_utils, "current_stream", return_value=object()),
        patch.object(
            gpu_cudagraph_utils,
            "get_offloader",
            return_value=SimpleNamespace(
                sync_prev_onload=lambda: None, join_after_forward=lambda: None
            ),
        ),
        patch.object(gpu_cudagraph_utils.torch.cuda, "CUDAGraph"),
        patch.object(
            gpu_cudagraph_utils.torch.cuda, "graph", lambda *a, **k: nullcontext()
        ),
        patch.object(
            gpu_cudagraph_utils, "capture_pool", lambda *a, **k: nullcontext()
        ),
    ):
        speculator.capture()

    pcp_input_ptr = pcp_manager.input_buffers.input_ids.data_ptr()
    # PIECEWISE and FULL capture passes saw persistent PCP input buffers,
    # expanded PCP slot mappings (2 * num_tokens), and global sample_num_reqs.
    assert any(mode == CUDAGraphMode.PIECEWISE for mode, *_ in prefill_records)
    for _mode, _sample_reqs, num_tokens, ptr, slot_len in prefill_records:
        assert ptr == pcp_input_ptr
        assert slot_len == num_tokens * 2
    full_records = [
        (sample_reqs, num_tokens)
        for mode, sample_reqs, num_tokens, *_ in prefill_records
        if mode == CUDAGraphMode.FULL
    ]
    assert (2, 4) in full_records
    assert (4, 8) in full_records
    assert len(all_gather_calls) == len(prefill_records)
    assert pcp_manager.draft_prefill_batch is None
    assert decode_input_ptrs and all(
        ptr == speculator.input_buffers.input_ids.data_ptr()
        for ptr in decode_input_ptrs
    )

    # Post-capture warmup dummy runs (skip_attn_for_dummy_run=False) must stage
    # draft_prefill_batch on pcp_manager.input_buffers before replaying graphs,
    # then clear it so subsequent draft decode steps read speculator buffers.
    dummy_batch = pcp_manager.prepare_inputs_for_capture_or_profile(
        InputBatch.make_dummy(1, 4, InputBuffers(4, 16, device), max_query_len=4)
    )
    monkeypatch.setattr(
        spec_module,
        "prepare_prefill_inputs",
        lambda *a: speculator.input_buffers.input_ids[:4].fill_(7),
    )
    replayed_batches: list[InputBatch | None] = []
    assert speculator.prefill_cudagraph_manager is not None
    monkeypatch.setattr(
        speculator.prefill_cudagraph_manager,
        "run_fullgraph",
        lambda _desc: replayed_batches.append(pcp_manager.draft_prefill_batch),
    )
    speculator.propose(
        dummy_batch,
        {},
        {},
        torch.zeros(4, 4),
        None,
        num_sampled=torch.ones(1, dtype=torch.int32),
        num_rejected=torch.zeros(1, dtype=torch.int32),
        last_sampled=torch.zeros(4, dtype=torch.int32),
        next_prefill_tokens=torch.zeros(4, dtype=torch.int32),
        temperature=torch.zeros(4, dtype=torch.float32),
        seeds=torch.zeros(4, dtype=torch.int64),
        dummy_run=True,
        skip_attn_for_dummy_run=False,
        num_speculative_tokens=1,
    )
    assert replayed_batches == [dummy_batch]
    assert torch.all(pcp_manager.input_buffers.input_ids[:4] == 7)
    assert pcp_manager.draft_prefill_batch is None
