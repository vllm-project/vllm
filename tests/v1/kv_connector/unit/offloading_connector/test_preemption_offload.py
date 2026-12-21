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
from vllm.v1.kv_offload.base import GPULoadStoreSpec, OffloadKey, StoreTrigger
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
        self.store_positions: list[int] = []

    def _get_load_store_spec(self, keys, chunks):
        return MockLoadStoreSpec(list(keys))

    def prepare_store(
        self,
        keys,
        positions,
        req_context,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ):
        self.seen_store_triggers.append(trigger)
        assert positions is not None
        self.store_positions.extend(positions)
        return super().prepare_store(
            keys, positions, req_context, trigger=trigger, drain=drain
        )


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
        "on_hit",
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

    # Step 2: force OOM preemption -> spills all 3 chunks (blocks 0..5) and
    # flushes them in jobs_to_flush before forward() can overwrite them.
    free_q.num_free_blocks = 0
    runner.run(
        decoded_tokens=[],
        expected_flushed=(0, 1, 2, 3, 4, 5),
        expected_stored=(0, 1, 2, 3, 4, 5),
    )
    assert cpu_manager.seen_store_triggers == [StoreTrigger.ON_PREEMPTION]
    assert cpu_manager.store_positions == [8, 16, 24]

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
    assert cpu_manager.seen_store_triggers == [StoreTrigger.ON_PREEMPTION]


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
        expected_flushed=(0, 1, 2, 3, 4, 5),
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
        expected_flushed=(6, 7),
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
        expected_flushed=(0, 1, 2, 3),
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
    assert len(meta.store_jobs) == 1
    job_id, job = next(iter(meta.store_jobs.items()))
    assert job_id in meta.jobs_to_flush
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.group_sizes is not None
    # Group 0 (SWA): both active window blocks preserved despite same-step reuse;
    # Group 1 (Full): all 5 committed blocks.
    assert job.src_spec.group_sizes[0] == 2
    assert list(job.src_spec.block_ids[:2]) == req2_swa_window_blocks
    assert job.src_spec.group_sizes[1] == 5

    # Complete the flushed transfer and verify resumed req2 reloads all 20
    # committed tokens (prompt + decode) across both SWA and Full groups.
    assert isinstance(job.dst_spec, MockLoadStoreSpec)
    keys_stored: list[OffloadKey] = job.dst_spec.offload_keys
    req2_ctx = runner.connector_scheduler._req_status[req2_id].make_req_context()
    runner.scheduler.update_from_output(
        output,
        create_model_runner_output(
            reqs=runner.scheduler.running,
            token_id=15,
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 1}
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
    runner.run(decoded_tokens=[], expected_stored=blocks, expected_flushed=blocks)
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
    runner.run(decoded_tokens=[], expected_stored=blocks, expected_flushed=blocks)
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
    assert job_id in meta.jobs_to_flush
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.group_sizes == [3, 3 if expect_hit else 0]
    expected_swa = [0, *swa[1:]] if expect_hit else []
    assert job.src_spec.block_ids.tolist() == full + expected_swa
    fenced = runner.connector_scheduler._job_statuses[job_id].fenced_block_ids
    assert fenced == (swa[1:] if expect_hit else None)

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
