# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockLoadStoreSpec,
    RequestRunner,
    generate_store_output,
    make_kv_cache_group,
    mamba_layer,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.utils import EOS_TOKEN_ID, create_model_runner_output
from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.config import SpeculativeConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadKey,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.fs.spec import FSOffloadingSpec
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


class _RecordingCPUManager(CPUOffloadingManager):
    """Real CPUOffloadingManager returning MockLoadStoreSpec for RequestRunner."""

    def __init__(self, num_chunks: int):
        super().__init__(num_chunks=num_chunks)
        self.seen_store_triggers: list[StoreTrigger] = []

    def _get_load_store_spec(self, keys, chunks):
        return MockLoadStoreSpec(list(keys))

    def prepare_store(
        self,
        keys,
        req_context,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ):
        self.seen_store_triggers.append(trigger)
        return super().prepare_store(keys, req_context, trigger=trigger, drain=drain)


def _attach_cpu_manager(
    runner: RequestRunner, *, num_chunks: int = 32
) -> _RecordingCPUManager:
    manager = _RecordingCPUManager(num_chunks=num_chunks)
    runner.connector_scheduler.manager = manager
    return manager


def test_store_trigger_config_and_allowed_specs(tmp_path):
    spec_default = CPUOffloadingSpec(
        make_offloading_config(cpu_bytes_to_use=1024 * 1024)
    )
    assert spec_default.store_triggers == (StoreTrigger.ON_COMPUTE,)
    assert spec_default.offload_prompt_only is True

    spec_preempt = CPUOffloadingSpec(
        make_offloading_config(
            cpu_bytes_to_use=1024 * 1024,
            extra_config={"store_trigger": "on_preemption"},
        )
    )
    assert spec_preempt.store_triggers == (StoreTrigger.ON_PREEMPTION,)
    assert spec_preempt.offload_prompt_only is False

    # Explicit offload_prompt_only is rejected with store_trigger="on_preemption".
    for prompt_only in (True, False):
        with pytest.raises(ValueError, match="offload_prompt_only"):
            CPUOffloadingSpec(
                make_offloading_config(
                    cpu_bytes_to_use=1024 * 1024,
                    extra_config={
                        "store_trigger": "on_preemption",
                        "offload_prompt_only": prompt_only,
                    },
                )
            )

    # TieringOffloadingSpec and FSOffloadingSpec only allow on_compute.
    with pytest.raises(ValueError, match="Invalid store_trigger"):
        TieringOffloadingSpec(
            make_offloading_config(
                spec_name="TieringOffloadingSpec",
                cpu_bytes_to_use=1024 * 1024,
                extra_config={"store_trigger": "on_preemption"},
            )
        )

    with pytest.raises(ValueError, match="Invalid store_trigger"):
        FSOffloadingSpec(
            make_offloading_config(
                spec_name="FSOffloadingSpec",
                cpu_bytes_to_use=None,
                extra_config={
                    "root_dir": str(tmp_path),
                    "store_trigger": "on_preemption",
                },
            )
        )


@pytest.mark.parametrize(
    "bad_value",
    [
        " ON_PREEMPTION ",
        "ON_PREEMPTION",
        "on_handoff",
        "on_overwrite",
        "unknown",
        123,
        None,
        StoreTrigger.ON_HANDOFF,
    ],
)
def test_store_trigger_rejects_invalid_values(bad_value):
    with pytest.raises(ValueError, match="store_trigger"):
        CPUOffloadingSpec(
            make_offloading_config(
                cpu_bytes_to_use=1024 * 1024,
                extra_config={"store_trigger": bad_value},
            )
        )


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_on_preemption_store_trigger_spill_reload_and_prefix_reuse(
    request_runner,
    async_scheduling: bool,
):
    """End-to-end with unmodified CPUOffloadingManager:
    - zero stores during normal prefill & decode;
    - preemption spills prompt + decode chunks with ON_PREEMPTION and flushes;
    - preempted request reloads all spilled chunks on resume;
    - a subsequent fresh request with a matching prefix reuses those CPU chunks.
    """
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk  # 8 tokens/chunk

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    assert runner.connector_scheduler.config.offload_prompt_only is False
    cpu_manager = _attach_cpu_manager(runner, num_chunks=16)
    free_q = runner.scheduler.kv_cache_manager.block_pool.free_block_queue
    saved_free = free_q.num_free_blocks

    # Step 1: prefill 2 chunks (16t) + decode 9 tokens -> 24t committed (3 chunks,
    # blocks 0..5). Zero eager stores occur.
    prefix = [1] * (tokens_per_chunk * 2)
    runner.new_request(token_ids=prefix)
    runner.run(decoded_tokens=[2] * (tokens_per_chunk + 1), expected_stored=())
    assert cpu_manager.seen_store_triggers == []

    # Step 2: force OOM preemption -> spills all 3 chunks (blocks 0..5)
    # asynchronously without flushing since no block is overwritten this step.
    free_q.num_free_blocks = 0
    runner.run(
        decoded_tokens=[],
        expected_flushed=(),
        expected_stored=(0, 1, 2, 3, 4, 5),
    )
    assert cpu_manager.seen_store_triggers == [StoreTrigger.ON_PREEMPTION]

    # Step 3: restore GPU blocks and clear GPU prefix cache -> preempted req
    # reloads all 3 chunks (prompt + decode) from CPU and finishes.
    free_q.num_free_blocks = saved_free
    assert runner.scheduler.reset_prefix_cache()
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_loaded=(0, 1, 2, 3, 4, 5),
        expected_stored=(),
    )

    # Step 4: clear GPU prefix cache again -> CPU hits serve any subsequent
    # request with a matching prefix, not only preempted ones.
    assert runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=prefix + [9])
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_loaded=(0, 1, 2, 3),
        expected_stored=(),
    )


def test_double_preemption_reuses_resident_chunks_and_spills_only_delta(
    request_runner,
):
    """A request preempted a second time spills only newly decoded chunks and
    reloads the full prefix + decode sequence on its second resume."""
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    _attach_cpu_manager(runner, num_chunks=16)
    free_q = runner.scheduler.kv_cache_manager.block_pool.free_block_queue
    saved_free = free_q.num_free_blocks

    # First run: 16 prompt + 9 decoded -> 3 chunks (blocks 0..5), preempt.
    runner.new_request(token_ids=[5] * (tokens_per_chunk * 2))
    runner.run(decoded_tokens=[6] * (tokens_per_chunk + 1), expected_stored=())
    free_q.num_free_blocks = 0
    runner.run(
        decoded_tokens=[],
        expected_flushed=(),
        expected_stored=(0, 1, 2, 3, 4, 5),
    )

    # First resume: reload blocks 0..5, then decode 8 more tokens -> 4 chunks
    # (blocks 0..7). Second preemption must copy ONLY the delta chunk (6, 7).
    free_q.num_free_blocks = saved_free
    assert runner.scheduler.reset_prefix_cache()
    runner.run(
        decoded_tokens=[7] * tokens_per_chunk,
        expected_loaded=(0, 1, 2, 3, 4, 5),
        expected_stored=(),
    )
    free_q.num_free_blocks = 0
    runner.run(
        decoded_tokens=[],
        expected_flushed=(),
        expected_stored=(6, 7),
    )

    # Second resume: reloads all 4 chunks (blocks 0..7) from CPU.
    free_q.num_free_blocks = saved_free
    assert runner.scheduler.reset_prefix_cache()
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_loaded=(0, 1, 2, 3, 4, 5, 6, 7),
        expected_stored=(),
    )


def test_preemption_partial_cpu_capacity_stores_earliest_prefix(request_runner):
    """When CPU cache is smaller than the preempted sequence, CPUOffloadingManager
    stores the earliest contiguous prefix and the request reloads that prefix."""
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    # Only 2 CPU chunks available, while the request has 3 computed chunks.
    _attach_cpu_manager(runner, num_chunks=2)
    free_q = runner.scheduler.kv_cache_manager.block_pool.free_block_queue
    saved_free = free_q.num_free_blocks

    runner.new_request(token_ids=[3] * (tokens_per_chunk * 2))
    runner.run(decoded_tokens=[4] * (tokens_per_chunk + 1), expected_stored=())

    free_q.num_free_blocks = 0
    runner.run(
        decoded_tokens=[],
        expected_flushed=(),
        expected_stored=(0, 1, 2, 3),
    )

    free_q.num_free_blocks = saved_free
    assert runner.scheduler.reset_prefix_cache()
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_loaded=(0, 1, 2, 3),
        expected_stored=(),
    )


def test_preempt_after_rejected_spec_draft_never_stores_uncommitted_kv():
    """Preemption after a rejected speculative draft must cap offload to the
    committed token boundary and never store an uncommitted tail slot."""
    runner = RequestRunner(
        block_size=4,
        num_gpu_blocks=3,  # null block + 2 usable blocks
        async_scheduling=False,
        speculative_config=SpeculativeConfig(model="ngram", num_speculative_tokens=1),
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    runner.manager.prepare_store.side_effect = lambda keys, *a, **k: (
        generate_store_output(keys)
    )
    runner.new_request([1] * 6)
    runner.run(decoded_tokens=[2])
    req = runner.scheduler.running[0]
    req.spec_token_ids = [11]
    runner.run(
        decoded_tokens=[3]
    )  # reject draft 11, sample 3 -> (8 tokens, 7 computed)
    assert (req.num_tokens, req.num_computed_tokens) == (8, 7)

    req.spec_token_ids = [12]  # 9th slot requires a 3rd block -> forces preemption
    output = runner.scheduler.schedule()
    assert output.preempted_req_ids == {req.request_id}
    meta = output.kv_connector_metadata
    assert isinstance(meta, OffloadingConnectorMetadata)
    (job,) = meta.store_jobs.values()
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert len(job.src_spec.block_ids) == 1


def test_preemption_hybrid_swa_preserves_live_window_blocks_on_same_step_reuse(
    request_runner,
):
    """When a preempted hybrid SWA+Full request's freed SWA blocks are
    reallocated by another running request in the same step, the SWA blocks
    must still be spilled and flushed before forward() overwrites them."""
    block_size = 4
    kv_cache_groups = [
        make_kv_cache_group(
            ["swa_layer"],
            sliding_window_layer(
                sliding_window=8,
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        make_kv_cache_group(
            ["full_layer"],
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
    ]
    # Exact GPU block budget: null block (1) + 3 requests * (4 SWA + 4 Full) = 25,
    # leaving 0 free blocks so req0+req1's Step-6 allocations preempt req2 and
    # immediately reallocate one of req2's active SWA spill-window blocks in the
    # exact same step.
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=25,
        async_scheduling=False,
        kv_cache_groups=kv_cache_groups,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    assert runner.connector_scheduler.config.offload_prompt_only is False
    cpu_manager = _attach_cpu_manager(runner, num_chunks=32)

    # Admit three distinct requests so they do not share prefix-cache blocks.
    runner.new_request(token_ids=[7] * 16)
    req0_id = str(runner.req_id)
    runner.new_request(token_ids=[8] * 16)
    req1_id = str(runner.req_id)
    runner.new_request(token_ids=[9] * 16)
    req2_id = str(runner.req_id)

    # Step 1..5: prefill 16t + decode 4t each -> 20t committed (5 full blocks,
    # active SWA window covers blocks 3..4), 0 free blocks remaining.
    for tok in (10, 11, 12, 13, 14):
        out = runner.scheduler.schedule()
        assert not out.preempted_req_ids
        assert set(out.num_scheduled_tokens) == {req0_id, req1_id, req2_id}
        mro = create_model_runner_output(
            reqs=runner.scheduler.running,
            token_id=tok,
            kv_connector_worker_meta=OffloadingWorkerMetadata(),
        )
        runner.scheduler.update_from_output(out, mro)
    assert cpu_manager.seen_store_triggers == []

    # Record req2's active SWA spill window (blocks 3..4 for sliding_window=8 at
    # 20 committed tokens) before Step 6 preemption.
    req2_swa_window_blocks = (
        runner.connector_scheduler._req_status[req2_id].group_states[0].block_ids[3:5]
    )
    assert len(req2_swa_window_blocks) == 2 and 0 not in req2_swa_window_blocks

    # Step 6: req0+req1 need 4 new blocks while only 2 skipped SWA blocks are
    # freed -> scheduler preempts req2 and reallocates an active SWA window
    # block of req2 in the exact same step!
    output = runner.scheduler.schedule()
    assert output.preempted_req_ids == {req2_id}
    assert output.num_scheduled_tokens == {req0_id: 1, req1_id: 1}
    reallocated_same_step = {
        bid
        for req_blocks in output.scheduled_cached_reqs.new_block_ids
        for group_blocks in req_blocks
        for bid in group_blocks
        if bid != 0
    }
    assert not reallocated_same_step.isdisjoint(req2_swa_window_blocks), (
        "Expected same-step allocations to reuse an active SWA spill-window "
        "block of req2"
    )

    meta = output.kv_connector_metadata
    assert isinstance(meta, OffloadingConnectorMetadata)
    # Only the reused SWA block is flushed synchronously; the remaining
    # untouched SWA + Full blocks run in a ready async background job.
    assert len(meta.store_jobs) == 2
    flushed_jobs = [
        (jid, job)
        for jid, job in meta.store_jobs.items()
        if jid in (meta.jobs_to_flush or ())
    ]
    bg_jobs = [
        (jid, job)
        for jid, job in meta.store_jobs.items()
        if jid not in (meta.jobs_to_flush or ())
    ]
    assert len(flushed_jobs) == 1 and len(bg_jobs) == 1
    flushed_id, flushed_job = flushed_jobs[0]
    bg_id, bg_job = bg_jobs[0]
    assert isinstance(flushed_job.src_spec, GPULoadStoreSpec)
    assert isinstance(bg_job.src_spec, GPULoadStoreSpec)
    assert flushed_job.src_spec.group_sizes is not None
    assert bg_job.src_spec.group_sizes is not None
    # Together both jobs spill both active SWA window blocks and all 5 Full
    # blocks, while every same-step reused SWA block is inside the flushed job.
    flushed_swa = flushed_job.src_spec.block_ids[
        : flushed_job.src_spec.group_sizes[0]
    ].tolist()
    bg_swa = bg_job.src_spec.block_ids[: bg_job.src_spec.group_sizes[0]].tolist()
    assert set(flushed_swa) | set(bg_swa) == set(req2_swa_window_blocks)
    assert reallocated_same_step.intersection(req2_swa_window_blocks) <= set(
        flushed_swa
    )
    assert flushed_job.src_spec.group_sizes[1] + bg_job.src_spec.group_sizes[1] == 5

    # Complete both transfers and verify resumed req2 reloads all 20
    # committed tokens (prompt + decode) across both SWA and Full groups.
    assert isinstance(flushed_job.dst_spec, MockLoadStoreSpec)
    assert isinstance(bg_job.dst_spec, MockLoadStoreSpec)
    keys_stored: list[OffloadKey] = (
        flushed_job.dst_spec.offload_keys + bg_job.dst_spec.offload_keys
    )
    req2_ctx = runner.connector_scheduler._req_status[req2_id].make_req_context()
    runner.scheduler.update_from_output(
        output,
        create_model_runner_output(
            reqs=runner.scheduler.running,
            token_id=15,
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={flushed_id: 1, bg_id: 1}
            ),
        ),
    )
    assert all(cpu_manager.lookup(k, req2_ctx).name == "HIT" for k in keys_stored)
    runner.scheduler.finish_requests([req0_id, req1_id], RequestStatus.FINISHED_ABORTED)
    assert runner.scheduler.reset_prefix_cache()
    resume_out = runner.scheduler.schedule()
    resume_meta = resume_out.kv_connector_metadata
    assert isinstance(resume_meta, OffloadingConnectorMetadata)
    (load_job,) = resume_meta.load_jobs.values()
    assert isinstance(load_job.dst_spec, GPULoadStoreSpec)
    assert load_job.dst_spec.group_sizes == [2, 5]


def _mamba_groups(block_size):
    return [
        make_kv_cache_group(
            ["full_layer"],
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        make_kv_cache_group(
            ["mamba_layer"],
            mamba_layer(
                enable_prefix_caching=True,
                shapes=((2, 2),),
                dtypes=(torch.float32,),
                block_size=block_size,
            ),
        ),
    ]


@pytest.mark.parametrize("retention,blocks_per_chunk", [(None, 1), (0, 2)])
def test_on_preemption_rejects_unsupported_mamba_config(
    request_runner, retention, blocks_per_chunk
):
    with pytest.raises(ValueError, match="prefix_cache_retention_interval=0"):
        request_runner(
            block_size=4,
            num_gpu_blocks=32,
            async_scheduling=False,
            kv_cache_groups=_mamba_groups(4),
            retention_interval=retention,
            blocks_per_chunk=blocks_per_chunk,
            extra_config_overrides={"store_trigger": "on_preemption"},
        )


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("limit", [None, 20])
def test_on_preemption_mamba_decode_resume(request_runner, async_scheduling, limit):
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=32,
        async_scheduling=async_scheduling,
        kv_cache_groups=_mamba_groups(4),
        retention_interval=0,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    manager = _attach_cpu_manager(runner)
    kv_cache_manager = runner.scheduler.kv_cache_manager
    pool = kv_cache_manager.block_pool
    params = {"max_offload_tokens": limit} if limit is not None else None
    runner.new_request(token_ids=[7] * 16, kv_transfer_params=params)
    runner.run(decoded_tokens=[8])
    request = runner.scheduler.running[0]
    prompt_states = set(kv_cache_manager.get_block_ids(request.request_id)[1]) - {0}
    assert prompt_states
    runner.run(decoded_tokens=[8] * (9 if async_scheduling else 8))
    assert request.num_computed_tokens == 24
    assert not manager.seen_store_triggers

    held = pool.get_new_blocks(pool.get_num_free_blocks())
    assert prompt_states <= {block.block_id for block in held}
    blocks = (*((0, i) for i in range(6)), (1, 5)) if limit is None else ()
    runner.run(decoded_tokens=[], expected_stored=blocks, expected_flushed=())
    # The recurrent state and the attention KV are offered separately.
    assert manager.seen_store_triggers == [StoreTrigger.ON_PREEMPTION] * (
        2 if blocks else 0
    )

    pool.free_blocks(held)
    assert runner.scheduler.reset_prefix_cache()
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_loaded=blocks)


def test_reset_running_requests_readmit_spills_on_next_preemption(request_runner):
    """After a reset, spill only the new KV if the next step preempts again."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=100,
        async_scheduling=False,
        blocks_per_chunk=2,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    manager = _attach_cpu_manager(runner)
    scheduler = runner.scheduler
    free_q = scheduler.kv_cache_manager.block_pool.free_block_queue
    saved_free = free_q.num_free_blocks

    # Re-admission recomputes 20 tokens in one step and fills the fifth block.
    runner.new_request(token_ids=[4] * 19)
    runner.run(decoded_tokens=[5])
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    steps: list[int] = []
    runner.run(
        decoded_tokens=[6], post_step_fn=lambda: steps.append(len(scheduler.running))
    )
    assert steps == [1]
    assert scheduler.running[0].num_computed_tokens == 20
    assert manager.seen_store_triggers == []

    # The next token needs another block. Spill the two complete 8-token chunks.
    free_q.num_free_blocks = 0
    blocks = (0, 1, 2, 3)
    runner.run(decoded_tokens=[], expected_stored=blocks, expected_flushed=())
    assert manager.seen_store_triggers == [StoreTrigger.ON_PREEMPTION]

    free_q.num_free_blocks = saved_free
    assert scheduler.reset_prefix_cache()
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_loaded=blocks)


@pytest.mark.parametrize(
    ("num_gpu_blocks", "decode_steps", "expect_hit"),
    [
        pytest.param(8, 4, True, id="out_of_window_null_placeholder"),
        pytest.param(9, 8, False, id="in_window_null_with_live_tail"),
        pytest.param(10, 12, False, id="all_null_chunk"),
    ],
)
def test_preemption_swa_null_block_filtering(
    request_runner, num_gpu_blocks: int, decode_steps: int, expect_hit: bool
):
    """A fresh peer needs both in-window blocks of the spilled prompt."""
    spec = dict(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=num_gpu_blocks,
        blocks_per_chunk=3,
        async_scheduling=False,
        kv_cache_groups=[
            make_kv_cache_group(["full"], AttentionSpec(**spec)),
            make_kv_cache_group(
                ["swa"], sliding_window_layer(**spec, sliding_window=8)
            ),
        ],
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    _attach_cpu_manager(runner)
    scheduler = runner.scheduler
    prefix = [11] * 12
    runner.new_request(
        prefix,
        kv_transfer_params={"max_offload_tokens": len(prefix)},
        req_id="victim",
    )
    runner.run(decoded_tokens=[12])
    full, swa = scheduler.kv_cache_manager.get_block_ids("victim")

    # Each extra GPU block lets decode recycle one more SWA prompt block
    # before preemption: [0, a, b], [0, 0, b], then [0, 0, 0].
    runner.run(decoded_tokens=[12] * decode_steps)
    out = scheduler.schedule()
    assert out.preempted_req_ids == {"victim"}
    meta = out.kv_connector_metadata
    assert isinstance(meta, OffloadingConnectorMetadata)
    ((job_id, job),) = meta.store_jobs.items()
    assert job_id not in (meta.jobs_to_flush or ())
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.group_sizes == [3, 3 if expect_hit else 0]
    expected_swa = [0, *swa[1:]] if expect_hit else []
    assert job.src_spec.block_ids.tolist() == full + expected_swa
    fenced = runner.connector_scheduler._job_statuses[job_id].fenced_block_ids
    assert fenced == (swa[1:] + full if expect_hit else full)

    completed = OffloadingWorkerMetadata(completed_jobs={job_id: 1})
    scheduler.update_from_output(
        out,
        create_model_runner_output(
            reqs=scheduler.running, token_id=0, kv_connector_worker_meta=completed
        ),
    )
    scheduler.finish_requests(["victim"], RequestStatus.FINISHED_ABORTED)
    assert scheduler.reset_prefix_cache()
    runner.new_request(prefix + [13], req_id="peer")
    peer = scheduler.schedule()
    assert isinstance(peer.kv_connector_metadata, OffloadingConnectorMetadata)
    loads = peer.kv_connector_metadata.load_jobs
    if expect_hit:
        (load,) = loads.values()
        assert isinstance(load.dst_spec, GPULoadStoreSpec)
        assert load.dst_spec.group_sizes == [3, 2]
        assert load.dst_spec.block_indices == [0, 1]
    else:
        assert not loads
        assert peer.num_scheduled_tokens == {"peer": len(prefix) + 1}


def _new_block_ids(out) -> set[int]:
    return {
        bid
        for req_blocks in out.scheduled_cached_reqs.new_block_ids
        if req_blocks is not None
        for group_blocks in req_blocks
        for bid in group_blocks
        if bid != 0
    }


def _complete_step(
    sched,
    out,
    *,
    token_id: int,
    completed_jobs: dict[int, int] | None = None,
    failed_jobs: set[int] | None = None,
) -> None:
    sched.update_from_output(
        out,
        create_model_runner_output(
            reqs=sched.running,
            token_id=token_id,
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs=completed_jobs or {},
                failed_jobs=failed_jobs or set(),
            ),
        ),
    )


def _setup_two_req_preemption(
    request_runner,
    *,
    num_chunks: int = 16,
    num_gpu_blocks: int = 9,
    blocks_per_chunk: int = 1,
    async_scheduling: bool = False,
    token_pair: tuple[int, int] = (1, 2),
    manager: CPUOffloadingManager | None = None,
):
    """Run step 1 with two 16-token requests filling the GPU pool so step 2
    preempts req1 and reallocates req1's tail block to req0 in the same step."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=num_gpu_blocks,
        blocks_per_chunk=blocks_per_chunk,
        async_scheduling=async_scheduling,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    if manager is None:
        manager = _attach_cpu_manager(runner, num_chunks=num_chunks)
    else:
        runner.connector_scheduler.manager = manager
    sched = runner.scheduler
    conn = runner.connector_scheduler

    runner.new_request(token_ids=[token_pair[0]] * 16, req_id="req0")
    runner.new_request(token_ids=[token_pair[1]] * 16, req_id="req1")

    out1 = sched.schedule()
    assert not out1.preempted_req_ids
    _complete_step(sched, out1, token_id=10)
    req1_blocks = list(conn._req_status["req1"].group_states[0].block_ids[:4])
    out2 = sched.schedule()
    return runner, manager, req1_blocks, out2


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_preemption_splits_reused_tail_flush_from_async_prefix_and_fences_later_reuse(
    request_runner,
    async_scheduling: bool,
):
    """Same-step reuse of a preempted victim's tail block flushes only that
    chunk while untouched prefix chunks run asynchronously and are fenced on
    the exact future step that reallocates one of their blocks."""
    runner, _, req1_blocks, out2 = _setup_two_req_preemption(
        request_runner, async_scheduling=async_scheduling
    )
    sched = runner.scheduler
    conn = runner.connector_scheduler
    assert len(req1_blocks) == 4
    assert out2.preempted_req_ids == {"req1"}
    assert _new_block_ids(out2) == {req1_blocks[3]}

    meta2 = out2.kv_connector_metadata
    assert isinstance(meta2, OffloadingConnectorMetadata)
    assert len(meta2.store_jobs) == 2
    flushed_ids = set(meta2.jobs_to_flush or ())
    (urgent_id,) = flushed_ids
    (bg_id,) = set(meta2.store_jobs) - flushed_ids
    urgent_job = meta2.store_jobs[urgent_id]
    bg_job = meta2.store_jobs[bg_id]
    assert isinstance(urgent_job.src_spec, GPULoadStoreSpec)
    assert isinstance(bg_job.src_spec, GPULoadStoreSpec)
    assert urgent_job.src_spec.block_ids.tolist() == [req1_blocks[3]]
    assert bg_job.src_spec.block_ids.tolist() == req1_blocks[:3]
    bg_blocks = set(req1_blocks[:3])
    for bid in bg_blocks:
        assert bg_id in conn._block_id_to_pending_jobs[bid]

    # Complete only the urgent job; leave the async prefix job in flight.
    # Under async_scheduling, step k+1 is scheduled before step k completes.
    non_conflicting_steps = 0
    flushed_bg = False
    if async_scheduling:
        pending_out = out2
        pending_done: dict[int, int] = {urgent_id: 1}
        for tok in range(11, 20):
            out = sched.schedule()
            _complete_step(
                sched, pending_out, token_id=tok, completed_jobs=pending_done
            )
            pending_done = {}
            if tok == 11:
                assert req1_blocks[3] not in conn._block_id_to_pending_jobs
            meta = out.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            reused = _new_block_ids(out)
            if reused & bg_blocks:
                assert bg_id in (meta.jobs_to_flush or ())
                flushed_bg = True
                _complete_step(sched, out, token_id=tok + 1, completed_jobs={bg_id: 1})
                break
            assert bg_id not in (meta.jobs_to_flush or ())
            non_conflicting_steps += 1
            pending_out = out
    else:
        _complete_step(sched, out2, token_id=11, completed_jobs={urgent_id: 1})
        assert req1_blocks[3] not in conn._block_id_to_pending_jobs
        for tok in range(12, 20):
            out = sched.schedule()
            meta = out.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            reused = _new_block_ids(out)
            if reused & bg_blocks:
                assert bg_id in (meta.jobs_to_flush or ())
                flushed_bg = True
                _complete_step(sched, out, token_id=tok, completed_jobs={bg_id: 1})
                break
            assert bg_id not in (meta.jobs_to_flush or ())
            non_conflicting_steps += 1
            _complete_step(sched, out, token_id=tok)
    assert non_conflicting_steps > 0
    assert flushed_bg
    assert not conn._block_id_to_pending_jobs


def test_preemption_split_partial_cpu_capacity_preserves_earliest_prefix(
    request_runner,
):
    """When CPU cache is smaller than a preempted request whose tail block is
    reused this step, single-offer admission stores only the earliest
    contiguous prefix in one unsplit async job."""
    runner, cpu_manager, req1_blocks, out2 = _setup_two_req_preemption(
        request_runner, num_chunks=2, token_pair=(3, 4)
    )
    sched = runner.scheduler
    assert out2.preempted_req_ids == {"req1"}
    meta2 = out2.kv_connector_metadata
    assert isinstance(meta2, OffloadingConnectorMetadata)
    ((job_id, job),) = meta2.store_jobs.items()
    assert job_id not in (meta2.jobs_to_flush or ())
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == req1_blocks[:2]

    _complete_step(sched, out2, token_id=11, completed_jobs={job_id: 1})
    sched.finish_requests(["req0"], RequestStatus.FINISHED_ABORTED)
    assert sched.reset_prefix_cache()
    resume_out = sched.schedule()
    resume_meta = resume_out.kv_connector_metadata
    assert isinstance(resume_meta, OffloadingConnectorMetadata)
    (load_job,) = resume_meta.load_jobs.values()
    assert isinstance(load_job.dst_spec, GPULoadStoreSpec)
    assert len(load_job.dst_spec.block_ids) == 2
    assert isinstance(cpu_manager, _RecordingCPUManager)
    assert cpu_manager.seen_store_triggers == [StoreTrigger.ON_PREEMPTION]


def test_preemption_repeated_hybrid_swa_spill_evicts_obsolete_window_chunks(
    request_runner,
):
    """Single-offer admission on a repeated Hybrid SWA+Full spill lets the
    manager evict obsolete prior SWA window chunks even when a newly spilled
    block is reused this step and triggers a post-admission split."""
    block_size = 4
    kv_cache_groups = [
        make_kv_cache_group(
            ["swa_layer"],
            sliding_window_layer(
                sliding_window=8,
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        make_kv_cache_group(
            ["full_layer"],
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
    ]
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=32,
        async_scheduling=False,
        kv_cache_groups=kv_cache_groups,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    # Tight CPU budget: 6 Full + 2 active SWA window chunks = 8 slots exact.
    # Prior 16-token spill leaves 4 Full + 2 SWA (including obsolete S2..S3) =
    # 6 resident; second 24-token spill needs 4 new chunks (F4..F5 + S4..S5)
    # and must evict obsolete S2..S3 rather than protecting them via a split
    # drain offer, while req0 reuses only the tail blocks (splitting 2 jobs).
    cpu_manager = _attach_cpu_manager(runner, num_chunks=8)
    sched = runner.scheduler
    pool = sched.kv_cache_manager.block_pool

    # Start victim at 12t and req0 at 11t, then advance 4 decode steps so both
    # SWA windows have already slid before Spill #1 (victim=16t needs +2 blocks
    # while freeing only 1 SWA block -> net +1 -> guaranteed preemption).
    # After out_p1 (req0=16t), victim resumes at 16t and both advance in
    # lockstep to 24 tokens together.
    runner.new_request(token_ids=[7] * 11, req_id="req0")
    runner.new_request(token_ids=[8] * 12, req_id="victim")
    for tok in range(10, 15):
        out = sched.schedule()
        assert not out.preempted_req_ids
        _complete_step(sched, out, token_id=tok)
    assert (
        next(r for r in sched.running if r.request_id == "victim").num_computed_tokens
        == 16
    )

    # First preemption at 16 tokens: spills F0..F3 + S2..S3 (6 of 8 CPU slots).
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    out_p1 = sched.schedule()
    assert out_p1.preempted_req_ids == {"victim"}
    meta_p1 = out_p1.kv_connector_metadata
    assert isinstance(meta_p1, OffloadingConnectorMetadata)
    assert meta_p1.store_jobs
    _complete_step(
        sched,
        out_p1,
        token_id=15,
        completed_jobs={jid: 1 for jid in meta_p1.store_jobs},
    )
    pool.free_blocks(held)

    # Resume victim and decode both requests to 24 computed tokens
    # (6 Full blocks + 2 active SWA window blocks S4..S5, making S2..S3 obsolete).
    for tok in range(20, 35):
        victim_req = next((r for r in sched.running if r.request_id == "victim"), None)
        req0_req = next(r for r in sched.running if r.request_id == "req0")
        if victim_req is not None and victim_req.num_computed_tokens == 24:
            assert req0_req.num_computed_tokens % block_size == 0
            break
        out = sched.schedule()
        meta = out.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        done = {jid: 1 for jid in meta.load_jobs}
        _complete_step(sched, out, token_id=tok, completed_jobs=done)
    else:
        pytest.fail("victim did not reach 24 computed tokens")

    # Second preemption at 24 tokens with 0 free blocks so req0 immediately
    # reuses victim's tail blocks while earlier new chunks run asynchronously.
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    out_p2 = sched.schedule()
    assert out_p2.preempted_req_ids == {"victim"}
    meta_p2 = out_p2.kv_connector_metadata
    assert isinstance(meta_p2, OffloadingConnectorMetadata)
    assert len(meta_p2.store_jobs) == 2
    assert len(meta_p2.jobs_to_flush or ()) == 1
    assert cpu_manager.seen_store_triggers == [
        StoreTrigger.ON_PREEMPTION,
        StoreTrigger.ON_PREEMPTION,
    ]
    _complete_step(
        sched,
        out_p2,
        token_id=tok,
        completed_jobs={jid: 1 for jid in meta_p2.store_jobs},
    )
    pool.free_blocks(held)

    # Resuming victim after GPU cache reset must recover all 24 tokens (2 SWA
    # + 6 Full), proving obsolete S2..S3 were evicted and all 4 new chunks
    # survived the post-admission split.
    sched.finish_requests(["req0"], RequestStatus.FINISHED_ABORTED)
    assert sched.reset_prefix_cache()
    resume_out = sched.schedule()
    resume_meta = resume_out.kv_connector_metadata
    assert isinstance(resume_meta, OffloadingConnectorMetadata)
    (load_job,) = resume_meta.load_jobs.values()
    assert isinstance(load_job.dst_spec, GPULoadStoreSpec)
    assert load_job.dst_spec.group_sizes == [2, 6]


def test_preemption_post_admission_split_preserves_cpu_chunk_ids_with_resident_prefix(
    request_runner,
):
    """Post-admission chunk selection must index CPULoadStoreSpec by accepted
    key position (not offered index) and preserve exact non-sequential CPU
    chunk IDs across urgent and background jobs."""
    manager = CPUOffloadingManager(num_chunks=8)
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=9,
        blocks_per_chunk=1,
        async_scheduling=False,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    runner.connector_scheduler.manager = manager
    sched = runner.scheduler
    conn = runner.connector_scheduler

    runner.new_request(token_ids=[1] * 16, req_id="req0")
    runner.new_request(token_ids=[2] * 16, req_id="req1")
    out1 = sched.schedule()
    _complete_step(sched, out1, token_id=10)

    req1_status = conn._req_status["req1"]
    req1_blocks = list(req1_status.group_states[0].block_ids[:4])
    req1_keys = list(req1_status.group_states[0].offload_keys[:4])

    # Pre-populate a dummy key and chunk 0, then free/scramble slots so
    # allocated CPU chunk IDs are non-sequential and offered index != accepted
    # index (chunk 0 is already resident -> manager admits only [k1, k2, k3]).
    dummy_key = OffloadKey(b"dummy" + (0).to_bytes(4, "big"))
    dummy_ctx = req1_status.make_req_context()
    seed_out = manager.prepare_store(
        [dummy_key, req1_keys[0]], dummy_ctx, trigger=StoreTrigger.ON_PREEMPTION
    )
    assert seed_out is not None
    manager.complete_store(
        seed_out.keys_to_store, dummy_ctx, trigger=StoreTrigger.ON_PREEMPTION
    )
    # Also grab-and-evict nothing yet; free list now starts at chunk 2..7 while
    # chunk 0 (dummy) is evictable and chunk 1 holds req1_keys[0]. Force
    # non-contiguous allocation by filling chunks 2..7 with throwaway keys,
    # making chunks 0, 2, 5 evictable in that order.
    fill_keys = [
        OffloadKey(f"fill{i}".encode() + (0).to_bytes(4, "big")) for i in range(6)
    ]
    fill_out = manager.prepare_store(
        fill_keys, dummy_ctx, trigger=StoreTrigger.ON_PREEMPTION
    )
    assert fill_out is not None
    manager.complete_store(
        fill_out.keys_to_store, dummy_ctx, trigger=StoreTrigger.ON_PREEMPTION
    )
    # Touch fill_keys[1], fill_keys[2], fill_keys[4] via lookup/prepare_load so
    # LRU evicts non-sequential chunk IDs for [k1, k2, k3].
    pinned_keys = [fill_keys[1], fill_keys[2], fill_keys[4]]
    manager.prepare_load(pinned_keys, dummy_ctx)

    out2 = sched.schedule()
    assert out2.preempted_req_ids == {"req1"}
    assert _new_block_ids(out2) == {req1_blocks[3]}
    meta2 = out2.kv_connector_metadata
    assert isinstance(meta2, OffloadingConnectorMetadata)
    assert len(meta2.store_jobs) == 2
    (urgent_id,) = meta2.jobs_to_flush or ()
    (bg_id,) = set(meta2.store_jobs) - {urgent_id}
    urgent_job = meta2.store_jobs[urgent_id]
    bg_job = meta2.store_jobs[bg_id]

    assert isinstance(urgent_job.src_spec, GPULoadStoreSpec)
    assert isinstance(bg_job.src_spec, GPULoadStoreSpec)
    assert urgent_job.src_spec.block_ids.tolist() == [req1_blocks[3]]
    assert bg_job.src_spec.block_ids.tolist() == req1_blocks[1:3]
    assert isinstance(urgent_job.dst_spec, CPULoadStoreSpec)
    assert isinstance(bg_job.dst_spec, CPULoadStoreSpec)

    # Complete both jobs and verify manager.prepare_load maps each key back to
    # the exact non-sequential CPU chunk ID its split store job wrote to.
    _complete_step(sched, out2, token_id=11, completed_jobs={urgent_id: 1, bg_id: 1})
    load_spec = manager.prepare_load(req1_keys, dummy_ctx)
    assert isinstance(load_spec, CPULoadStoreSpec)
    placed = load_spec.chunk_ids[1:].tolist()
    assert placed != list(range(placed[0], placed[0] + len(placed)))
    assert load_spec.chunk_ids[1:3].tolist() == bg_job.dst_spec.chunk_ids.tolist()
    assert load_spec.chunk_ids[3:4].tolist() == urgent_job.dst_spec.chunk_ids.tolist()
    assert len(set(load_spec.chunk_ids.tolist())) == 4
    manager.complete_load(req1_keys, dummy_ctx)
    manager.complete_load(pinned_keys, dummy_ctx)


def test_preemption_split_multiblock_chunk_flushes_entire_chunk_on_single_block_reuse(
    request_runner,
):
    """When blocks_per_chunk > 1 and only one GPU block of a chunk is reused in
    the preemption step, the entire chunk must go into the flushed job."""
    runner, _, req1_blocks, out2 = _setup_two_req_preemption(
        request_runner, blocks_per_chunk=2, token_pair=(7, 8)
    )
    assert out2.preempted_req_ids == {"req1"}
    assert _new_block_ids(out2) == {req1_blocks[3]}
    meta2 = out2.kv_connector_metadata
    assert isinstance(meta2, OffloadingConnectorMetadata)
    assert len(meta2.store_jobs) == 2
    (urgent_id,) = meta2.jobs_to_flush or ()
    (bg_id,) = set(meta2.store_jobs) - {urgent_id}
    urgent_job = meta2.store_jobs[urgent_id]
    bg_job = meta2.store_jobs[bg_id]
    assert isinstance(urgent_job.src_spec, GPULoadStoreSpec)
    assert isinstance(bg_job.src_spec, GPULoadStoreSpec)
    assert urgent_job.src_spec.block_ids.tolist() == req1_blocks[2:4]
    assert bg_job.src_spec.block_ids.tolist() == req1_blocks[0:2]


def test_preemption_split_partial_failure_and_non_selectable_spec_fallback(
    request_runner,
):
    """Verify (1) partial failure when urgent succeeds and background fails
    cleans up fences and only makes urgent keys readable, and (2) backends
    whose LoadStoreSpec does not implement SupportsChunkSelection fall back to
    a single whole flushed job."""
    # Part 1: partial failure across split jobs.
    runner, manager, _, out2 = _setup_two_req_preemption(
        request_runner, token_pair=(9, 10)
    )
    sched = runner.scheduler
    conn = runner.connector_scheduler
    meta2 = out2.kv_connector_metadata
    assert isinstance(meta2, OffloadingConnectorMetadata)
    (urgent_id,) = meta2.jobs_to_flush or ()
    (bg_id,) = set(meta2.store_jobs) - {urgent_id}
    urgent_keys = conn._job_statuses[urgent_id].keys
    bg_keys = conn._job_statuses[bg_id].keys
    req1_ctx = conn._req_status["req1"].make_req_context()

    _complete_step(
        sched,
        out2,
        token_id=11,
        completed_jobs={urgent_id: 1, bg_id: 1},
        failed_jobs={bg_id},
    )
    assert not conn._block_id_to_pending_jobs
    assert all(manager.lookup(k, req1_ctx).name == "HIT" for k in urgent_keys)
    assert all(manager.lookup(k, req1_ctx).name == "MISS" for k in bg_keys)

    # Part 2: non-selectable LoadStoreSpec falls back to 1 whole flushed job.
    class _OpaqueSpecCPUManager(CPUOffloadingManager):
        def _get_load_store_spec(self, keys, chunks):
            return LoadStoreSpec()

    _, _, req1_blocks, out_fb = _setup_two_req_preemption(
        request_runner,
        token_pair=(11, 12),
        manager=_OpaqueSpecCPUManager(num_chunks=16),
    )
    meta_fb = out_fb.kv_connector_metadata
    assert isinstance(meta_fb, OffloadingConnectorMetadata)
    ((fb_id, fb_job),) = meta_fb.store_jobs.items()
    assert meta_fb.jobs_to_flush == {fb_id}
    assert isinstance(fb_job.src_spec, GPULoadStoreSpec)
    assert fb_job.src_spec.block_ids.tolist() == req1_blocks


def test_preemption_aborted_while_async_spill_in_flight_cleans_up_fences(
    request_runner,
):
    """Aborting a preempted request while its async spill is still in flight
    must keep fences active until completion and then clean up all scheduler
    tracking state."""
    runner, _, _, out2 = _setup_two_req_preemption(request_runner, token_pair=(5, 6))
    sched = runner.scheduler
    conn = runner.connector_scheduler
    meta2 = out2.kv_connector_metadata
    assert isinstance(meta2, OffloadingConnectorMetadata)
    flushed_ids = set(meta2.jobs_to_flush or ())
    (bg_id,) = set(meta2.store_jobs) - flushed_ids
    _complete_step(
        sched, out2, token_id=11, completed_jobs={jid: 1 for jid in flushed_ids}
    )

    sched.finish_requests(["req1"], RequestStatus.FINISHED_ABORTED)
    out3 = sched.schedule()
    assert conn._block_id_to_pending_jobs
    assert "req1" in conn._req_status

    _complete_step(sched, out3, token_id=12, completed_jobs={bg_id: 1})
    assert not conn._block_id_to_pending_jobs
    assert "req1" not in conn._req_status
