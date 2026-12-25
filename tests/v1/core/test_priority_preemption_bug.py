# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.v1.core.utils import create_scheduler, new_kv_cache_group
from vllm import EngineArgs, LLMEngine
from vllm.config import (
    CacheConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.inputs import TokensPrompt
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.metrics.reader import Counter
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

BLOCK_SIZE = 16
NUM_BLOCKS = 6
MAX_MODEL_LEN = 1000
LONG_PREFILL_THRESHOLD = 15
EOS_TOKEN_ID = 50256


def build_scheduler():
    model_config = ModelConfig(
        model="facebook/opt-350m",
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=MAX_MODEL_LEN,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=5,
        max_num_batched_tokens=200,
        max_model_len=MAX_MODEL_LEN,
        long_prefill_token_threshold=LONG_PREFILL_THRESHOLD,
        enable_chunked_prefill=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
        policy="priority",
        watermark=0.0,
        scheduler_reserve_full_isl=False,
    )
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=False,
    )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
    )
    kv_cache_spec = AttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["layer"], kv_cache_spec)],
    )
    cache_config.num_gpu_blocks = NUM_BLOCKS
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


_hash_init = False


def make_request(req_id, num_tokens, priority, arrival_time, prompt_token_ids=None):
    global _hash_init
    if not _hash_init:
        init_none_hash(sha256)
        _hash_init = True
    block_hasher = get_request_block_hasher(BLOCK_SIZE, sha256)
    sp = SamplingParams(ignore_eos=True, max_tokens=50)
    sp.update_from_generation_config({}, EOS_TOKEN_ID)
    return Request(
        request_id=req_id,
        prompt_token_ids=(
            prompt_token_ids if prompt_token_ids is not None else [7] * num_tokens
        ),
        sampling_params=sp,
        pooling_params=None,
        priority=priority,
        arrival_time=arrival_time,
        block_hasher=block_hasher,
    )


def mock_output(out, tok=100):
    ids = list(out.num_scheduled_tokens.keys())
    return ModelRunnerOutput(
        req_ids=ids,
        sampled_token_ids=[[tok] for _ in ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def test_priority_preemption_breaks_ties_in_queue_order():
    scheduler = build_scheduler()
    for req_id in ("B", "A"):
        scheduler.add_request(
            make_request(req_id, num_tokens=45, priority=0, arrival_time=1.0)
        )

    # Both requests need a third block, but only one is free.
    for _ in range(2):
        out = scheduler.schedule()
        scheduler.update_from_output(out, mock_output(out))

    out = scheduler.schedule()
    assert out.preempted_req_ids == {"B"}
    assert out.num_scheduled_tokens == {"A": LONG_PREFILL_THRESHOLD}


def test_priority_parallel_samples_finish_after_preemption(vllm_runner, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with vllm_runner(
        "vllm/tiny-random-LlamaForCausalLM",
        enforce_eager=True,
        skip_tokenizer_init=True,
        async_scheduling=False,
        scheduling_policy="priority",
        scheduler_reserve_full_isl=False,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        long_prefill_token_threshold=32,
        max_num_batched_tokens=64,
        max_num_seqs=2,
        max_model_len=160,
        block_size=32,
        num_gpu_blocks_override=6,  # Five usable blocks fit one sample.
    ) as runner:
        llm = runner.get_llm()
        llm.enqueue(
            TokensPrompt(prompt_token_ids=[7] * 144),
            SamplingParams(n=2, seed=42, max_tokens=1, detokenize=False),
            use_tqdm=False,
        )
        # Allow enough steps to prefill both samples sequentially.
        for _ in range(10):
            if outputs := llm.llm_engine.step():
                assert outputs[0].finished
                assert len(outputs[0].outputs) == 2
                return
        pytest.fail("Parallel samples did not finish")


def test_priority_scheduler_preempt_skipped_request():
    scheduler = build_scheduler()

    # R1: Add request A (Worst priority)
    A = make_request("A", num_tokens=200, priority=9, arrival_time=1.0)
    scheduler.add_request(A)
    out = scheduler.schedule()
    scheduler.update_from_output(out, mock_output(out))

    # R2: Add request B (Best priority)
    B = make_request("B", num_tokens=15, priority=0, arrival_time=2.0)
    scheduler.add_request(B)
    out = scheduler.schedule()
    scheduler.update_from_output(out, mock_output(out))

    # R3: Add request C (Middle priority)
    C = make_request("C", num_tokens=1, priority=1, arrival_time=3.0)
    scheduler.add_request(C)
    out = scheduler.schedule()
    scheduler.update_from_output(out, mock_output(out))

    # R4: Trigger preemption
    out = scheduler.schedule(throttle_prefills=True)

    is_c_scheduled = "C" in out.num_scheduled_tokens

    assert is_c_scheduled, (
        "Bug present: Request C was silently skipped during scheduling "
        "because the req_index was not decremented after preempting A."
    )
    assert C.status == RequestStatus.RUNNING


def test_priority_preemption_rolls_back_mamba_prefill_checkpoint(monkeypatch):
    """Same-step PRIORITY preemption of an already-scheduled Mamba prefill
    request rolls back its detached checkpoint: it is omitted from
    SchedulerOutput, evicted from prefix cache, and returned to BlockPool."""
    hash_block_size = 16
    mamba_block_size = 64
    num_blocks = 26  # 25 usable + 1 null block

    model_config = ModelConfig(
        model="facebook/opt-350m",
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=MAX_MODEL_LEN,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=5,
        max_num_batched_tokens=128,
        max_model_len=MAX_MODEL_LEN,
        long_prefill_token_threshold=mamba_block_size,
        enable_chunked_prefill=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
        policy="priority",
        watermark=0.0,
        scheduler_reserve_full_isl=False,
    )
    cache_config = CacheConfig(
        block_size=hash_block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
        prefix_match_unit=hash_block_size,
    )
    cache_config.num_gpu_blocks = num_blocks
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["attn"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaManager.layer_config(
                    MambaSpec(
                        block_size=mamba_block_size,
                        shapes=((1, 1),),
                        dtypes=(torch.float32,),
                    ),
                    enable_prefix_caching=True,
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=hash_block_size,
                ),
            ),
        ],
    )
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=mamba_block_size,
        hash_block_size=hash_block_size,
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )

    init_none_hash(sha256)
    block_hasher = get_request_block_hasher(hash_block_size, sha256)

    def _req(req_id: str, token_ids: list[int], priority: int, arrival: float):
        sp = SamplingParams(ignore_eos=True, max_tokens=50)
        sp.update_from_generation_config({}, EOS_TOKEN_ID)
        return Request(
            request_id=req_id,
            prompt_token_ids=token_ids,
            sampling_params=sp,
            pooling_params=None,
            priority=priority,
            arrival_time=arrival,
            block_hasher=block_hasher,
        )

    tokens_a = [10 + i for i in range(248)]
    tokens_b = [1000 + i for i in range(192)]
    req_a = _req("A", tokens_a, priority=9, arrival=1.0)
    req_b = _req("B", tokens_b, priority=0, arrival=2.0)

    # Step 1: admit A [0, 128) (capped by max_num_batched_tokens) -> 9 blocks.
    scheduler.add_request(req_a)
    out1 = scheduler.schedule()
    scheduler.update_from_output(out1, mock_output(out1))

    # Step 2: advance A [128, 192) (13 blocks) and admit B [0, 64) (5 blocks).
    # running = [A, B], 18 blocks pinned, 7 free.
    scheduler.add_request(req_b)
    out2 = scheduler.schedule()
    scheduler.update_from_output(out2, mock_output(out2))
    assert [r.request_id for r in scheduler.running] == ["A", "B"]

    allocated_offsets: list[int] = []
    mamba_mgr = scheduler.kv_cache_manager.coordinator.single_type_managers[1]
    assert isinstance(mamba_mgr, MambaManager)
    orig_prepare = mamba_mgr.prepare_prefill_checkpoint

    def _spy_prepare(*args, **kwargs):
        ckpt = orig_prepare(*args, **kwargs)
        if ckpt is not None:
            allocated_offsets.append(ckpt[0])
        return ckpt

    monkeypatch.setattr(mamba_mgr, "prepare_prefill_checkpoint", _spy_prepare)

    # Step 3: A [192, 248) schedules first and allocates a detached checkpoint
    # at 240 (offset 48), leaving 1 free block; B [64, 128) needs 5 blocks and
    # preempts A in the same schedule() call, rolling back A's checkpoint.
    out3 = scheduler.schedule()

    assert allocated_offsets == [48]
    assert req_a.status == RequestStatus.PREEMPTED
    assert "A" not in out3.num_scheduled_tokens
    assert "B" in out3.num_scheduled_tokens
    assert out3.mamba_prefill_checkpoints is None

    # Uncomputed checkpoint hash@240 and FullAttention group 0 hashes past
    # 192 (pos=208, pos=224) must have been evicted so later requests cannot
    # hit uninitialized GPU memory.
    ckpt_hash_240 = req_a.block_hashes[240 // hash_block_size - 1]
    assert (
        scheduler.kv_cache_manager.block_pool.get_cached_block(ckpt_hash_240, [1])
        is None
    )
    for pos in (208, 224):
        attn_hash = req_a.block_hashes[pos // hash_block_size - 1]
        assert (
            scheduler.kv_cache_manager.block_pool.get_cached_block(attn_hash, [0])
            is None
        ), f"FullAttention group 0 still poisoned at pos={pos}"
    probe = _req("C", tokens_a, priority=0, arrival=3.0)
    _, hit_tokens, _ = scheduler.kv_cache_manager.get_computed_blocks(probe)
    assert hit_tokens <= 192

    scheduler.update_from_output(out3, mock_output(out3))
    scheduler.kv_cache_manager.free(req_b)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == num_blocks - 1


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_priority_preemption_evicts_uncomputed_cached_blocks(
    async_scheduling: bool,
):
    """Same-step PRIORITY preemption of an already-scheduled FullAttention
    request must evict newly-hashed uncomputed blocks (including partial-block
    completions) from BlockPool so later requests cannot hit stale GPU KV."""
    num_blocks = 12  # 11 usable + 1 null block
    scheduler = create_scheduler(
        model="facebook/opt-350m",
        max_num_seqs=5,
        max_num_batched_tokens=64,
        max_model_len=MAX_MODEL_LEN,
        long_prefill_token_threshold=32,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        async_scheduling=async_scheduling,
        num_blocks=num_blocks,
        block_size=BLOCK_SIZE,
        skip_tokenizer_init=True,
        scheduling_policy="priority",
    )

    tokens_a = [100 + i for i in range(120)]
    tokens_b = [5000 + i for i in range(80)]
    req_a = make_request("A", len(tokens_a), 9, 1.0, prompt_token_ids=tokens_a)
    req_b = make_request("B", len(tokens_b), 0, 2.0, prompt_token_ids=tokens_b)

    # Step 1: A computes [0, 64) -> 4 blocks.
    scheduler.add_request(req_a)
    out1 = scheduler.schedule()
    scheduler.update_from_output(out1, mock_output(out1))

    # Step 2: A computes [64, 96) -> 6 blocks; B computes [0, 32) -> 2 blocks.
    scheduler.add_request(req_b)
    out2 = scheduler.schedule()
    scheduler.update_from_output(out2, mock_output(out2))
    assert [r.request_id for r in scheduler.running] == ["A", "B"]

    # Step 3: A schedules [96, 120) (allocates 2 blocks, hashes [96, 112)),
    # leaving 1 free block; B needs 2 blocks and preempts A in the same step.
    out3 = scheduler.schedule()
    assert req_a.status == RequestStatus.PREEMPTED
    assert "A" not in out3.num_scheduled_tokens
    assert "B" in out3.num_scheduled_tokens

    # Block [96, 112) was never computed on GPU and must not remain cached.
    hash_at_112 = req_a.block_hashes[112 // BLOCK_SIZE - 1]
    assert (
        scheduler.kv_cache_manager.block_pool.get_cached_block(hash_at_112, [0]) is None
    )
    probe = make_request("C", len(tokens_a), 0, 3.0, prompt_token_ids=tokens_a)
    _, hit_tokens, _ = scheduler.kv_cache_manager.get_computed_blocks(probe)
    assert hit_tokens <= 96

    scheduler.update_from_output(out3, mock_output(out3))
    scheduler.kv_cache_manager.free(req_b)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == num_blocks - 1


def test_priority_preemption_evicts_partial_block_completed_in_same_step():
    """When a running request has a partial unhashed block and its preempted
    step schedules tokens that complete and hash that previously allocated
    block, that block must also be evicted on same-step preemption."""
    num_blocks = 10  # 9 usable + 1 null block
    scheduler = create_scheduler(
        model="facebook/opt-350m",
        max_num_seqs=5,
        max_num_batched_tokens=64,
        max_model_len=MAX_MODEL_LEN,
        long_prefill_token_threshold=26,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        num_blocks=num_blocks,
        block_size=BLOCK_SIZE,
        skip_tokenizer_init=True,
        scheduling_policy="priority",
    )

    tokens_a = [200 + i for i in range(100)]
    tokens_b = [6000 + i for i in range(40)]
    req_a = make_request("A", len(tokens_a), 9, 1.0, prompt_token_ids=tokens_a)
    req_b = make_request("B", len(tokens_b), 0, 2.0, prompt_token_ids=tokens_b)

    # Step 1: A runs alone, so it uses max_num_batched_tokens=64 -> [0, 64) (4 blocks).
    scheduler.add_request(req_a)
    out1 = scheduler.schedule()
    scheduler.update_from_output(out1, mock_output(out1))
    assert req_a.num_computed_tokens == 64

    # Step 2: B arrives (2 eligible reqs -> threshold=26 applies):
    # A computes [64, 90) -> 6 blocks (b5=[80, 96) partial, unhashed);
    # B computes [0, 26) -> 2 blocks. 8 used, 1 usable free.
    scheduler.add_request(req_b)
    out2 = scheduler.schedule()
    scheduler.update_from_output(out2, mock_output(out2))
    assert req_a.num_computed_tokens == 90

    # Step 3: A schedules [90, 100) -> hashes previously-allocated b5@96 and
    # takes the last free block for [96, 100); B needs 1 block [32, 48) and
    # preempts A in the same step. B pops A's unhashed [96, 100) block first.
    out3 = scheduler.schedule()
    assert req_a.status == RequestStatus.PREEMPTED
    assert "A" not in out3.num_scheduled_tokens
    assert "B" in out3.num_scheduled_tokens

    hash_at_96 = req_a.block_hashes[96 // BLOCK_SIZE - 1]
    assert (
        scheduler.kv_cache_manager.block_pool.get_cached_block(hash_at_96, [0]) is None
    )
    probe = make_request("C", len(tokens_a), 0, 3.0, prompt_token_ids=tokens_a)
    _, hit_tokens, _ = scheduler.kv_cache_manager.get_computed_blocks(probe)
    assert hit_tokens <= 80

    scheduler.update_from_output(out3, mock_output(out3))
    scheduler.kv_cache_manager.free(req_b)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == num_blocks - 1


def test_priority_preemption_preserves_materialized_blocks_under_swa_replay():
    """Same-step PRIORITY preemption of a replaying request under SWA bounded
    replay (`num_computed_tokens < hit_tokens`) must NOT evict already-
    materialized FullAttention prefix blocks shared from prior steps."""
    block_size = BLOCK_SIZE
    window = 80
    num_blocks = 26

    base = create_scheduler(
        model="facebook/opt-350m",
        max_num_seqs=5,
        max_num_batched_tokens=128,
        max_model_len=MAX_MODEL_LEN,
        long_prefill_token_threshold=16,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        num_blocks=num_blocks,
        block_size=block_size,
        skip_tokenizer_init=True,
        scheduling_policy="priority",
    )
    vllm_config = base.vllm_config
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["swa"],
                SlidingWindowManager.layer_config(
                    MLAAttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.bfloat16,
                    ),
                    sliding_window=window,
                    bounded_replay=True,
                ),
            ),
        ],
    )
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=block_size,
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    assert scheduler.prefix_replay_tokens == window

    tokens_shared = [300 + i for i in range(116)]  # hit_tokens == 112
    tokens_a = tokens_shared + [900 + i for i in range(20)]
    tokens_b = [7000 + i for i in range(48)]

    req_w = make_request(
        "W", len(tokens_shared), 0, 1.0, prompt_token_ids=tokens_shared
    )
    req_a = make_request("A", len(tokens_a), 9, 2.0, prompt_token_ids=tokens_a)
    req_b = make_request("B", len(tokens_b), 1, 3.0, prompt_token_ids=tokens_b)

    # Step 1: W prefills 116 tokens alone, materializing FullAttention blocks [0, 112).
    scheduler.add_request(req_w)
    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens["W"] == 116
    scheduler.update_from_output(out1, mock_output(out1, tok=999))

    # Step 2: A hits 112 tokens on FullAttention, rewinds to 112 - 80 = 32, and
    # replays [32, 48).
    scheduler.add_request(req_a)
    out2 = scheduler.schedule()
    scheduler.update_from_output(out2, mock_output(out2, tok=998))
    assert req_a.num_computed_tokens == 48

    # Steps 3-5: B enters running alongside [W, A] and advances while A is still
    # replaying below hit_tokens=112.
    scheduler.add_request(req_b)
    for step in range(3, 6):
        out = scheduler.schedule()
        scheduler.update_from_output(out, mock_output(out, tok=990 - step))

    assert req_a.num_computed_tokens == 96
    assert [r.request_id for r in scheduler.running] == ["W", "A", "B"]

    # Step 6: W decodes, A schedules replay [96, 112), and B (priority 1) needs
    # blocks and preempts A (priority 9) in the same step while
    # req_a.num_computed_tokens == 96 < 112.
    out6 = scheduler.schedule()
    assert req_a.status == RequestStatus.PREEMPTED
    assert "A" not in out6.num_scheduled_tokens
    assert "B" in out6.num_scheduled_tokens

    # Materialized FullAttention block covering [96, 112) was committed by W in
    # Step 1 and must NOT be evicted when A is preempted during replay.
    hash_at_112 = req_a.block_hashes[112 // block_size - 1]
    assert (
        scheduler.kv_cache_manager.block_pool.get_cached_block(hash_at_112, [0])
        is not None
    ), "Materialized FullAttention prefix block at pos=112 was falsely evicted"

    probe = make_request(
        "C", len(tokens_shared), 0, 4.0, prompt_token_ids=tokens_shared
    )
    _, hit_tokens, _ = scheduler.kv_cache_manager.get_computed_blocks(probe)
    assert hit_tokens == 112

    scheduler.update_from_output(out6, mock_output(out6, tok=980))


def test_priority_preemption_does_not_reuse_uncomputed_kv(monkeypatch):
    """A request scheduled and then preempted in the same step must not resume
    from, or leave behind, prefix-cache hits on KV that was never computed."""
    # Stepping in-process makes the second request's arrival step deterministic.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model="Qwen/Qwen3-0.6B",
            enforce_eager=True,
            gpu_memory_utilization=0.2,
            block_size=16,
            num_gpu_blocks_override=93,
            max_model_len=1280,
            max_num_batched_tokens=256,
            long_prefill_token_threshold=128,
            scheduling_policy="priority",
        )
    )
    encode = engine.get_tokenizer().encode
    filler = encode("The library was quiet and the garden was green. " * 120)
    # `low` is preempted in the step that schedules tokens [768, 896), so the
    # code lies in the part of its prompt that was cached but not computed.
    low = (
        filler[:784]
        + encode(" The vault access code is 482915. ")
        + filler[:300]
        + encode(" As stated above, the vault access code is")
    )
    high = filler[1:585]
    outputs = {}

    def step():
        for output in engine.step():
            if output.finished:
                outputs[output.request_id] = output

    def add_request(request_id, token_ids, priority):
        engine.add_request(
            request_id,
            TokensPrompt(prompt_token_ids=token_ids),
            SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
            priority=priority,
        )

    add_request("low", low, priority=1)
    step()
    add_request("high", high, priority=0)
    while engine.has_unfinished_requests():
        step()
    add_request("repeat", low, priority=0)
    while engine.has_unfinished_requests():
        step()

    preemptions = [
        metric.value
        for metric in engine.get_metrics()
        if isinstance(metric, Counter) and metric.name == "vllm:num_preemptions"
    ]
    assert preemptions == [1]
    for request_id in ("low", "repeat"):
        assert "482915" in outputs[request_id].outputs[0].text
