# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import MagicMock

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
from tests.v1.kv_connector.unit.utils import (
    EOS_TOKEN_ID,
    create_model_runner_output,
)
from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.config import SpeculativeConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
    _StoreJobSink,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.candidates import (  # noqa: E501
    KeyChunk,
    add_store_job,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.on_preemption import (  # noqa: E501
    OnPreemptionStoreHandler,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LoadStoreSpec,
    LookupResult,
    OffloadKey,
    PrepareStoreOutput,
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
    - preemption spills prompt + decode chunks with ON_PREEMPTION;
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


def _hybrid_swa_full_groups(block_size: int = 4):
    return [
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


def test_preemption_hybrid_swa_preserves_live_window_blocks_on_same_step_reuse(
    request_runner,
):
    """When a preempted hybrid SWA+Full request's freed SWA blocks are
    reallocated by another running request in the same step, the SWA blocks
    must still be spilled and flushed before forward() overwrites them."""
    block_size = 4
    # Exact GPU block budget: null block (1) + 3 requests * (4 SWA + 4 Full) = 25,
    # leaving 0 free blocks so req0+req1's Step-6 allocations preempt req2 and
    # immediately reallocate one of req2's active SWA spill-window blocks in the
    # exact same step.
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=25,
        async_scheduling=False,
        kv_cache_groups=_hybrid_swa_full_groups(block_size),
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
    reallocated_same_step = _new_block_ids(output)
    assert not reallocated_same_step.isdisjoint(req2_swa_window_blocks), (
        "Expected same-step allocations to reuse an active SWA spill-window "
        "block of req2"
    )

    meta = output.kv_connector_metadata
    assert isinstance(meta, OffloadingConnectorMetadata)
    # Only the reused SWA block is flushed synchronously; the remaining
    # untouched SWA + Full blocks run in an async background job.
    (flushed_id,) = meta.jobs_to_flush or ()
    (bg_id,) = set(meta.store_jobs) - {flushed_id}
    flushed_job = meta.store_jobs[flushed_id]
    bg_job = meta.store_jobs[bg_id]
    assert isinstance(flushed_job.src_spec, GPULoadStoreSpec)
    assert isinstance(bg_job.src_spec, GPULoadStoreSpec)
    # Together both jobs spill both active SWA window blocks and all 5 Full
    # blocks, while only the same-step reused SWA block is flushed immediately.
    flushed_swa = flushed_job.src_spec.block_ids[
        : flushed_job.src_spec.group_sizes[0]
    ].tolist()
    bg_swa = bg_job.src_spec.block_ids[: bg_job.src_spec.group_sizes[0]].tolist()
    window = set(req2_swa_window_blocks)
    assert set(flushed_swa) == window & reallocated_same_step
    assert set(bg_swa) == window - reallocated_same_step
    assert flushed_job.src_spec.group_sizes[1] == 0
    assert bg_job.src_spec.group_sizes[1] == 5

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
    assert fenced is not None
    assert 0 not in fenced
    assert set(fenced) == set(swa[1:] + full if expect_hit else full)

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
    blocks_per_chunk: int = 1,
    async_scheduling: bool = False,
    manager: CPUOffloadingManager | None = None,
):
    """Run step 1 with two 16-token requests filling the GPU pool so step 2
    preempts req1 and reallocates req1's tail block to req0 in the same step."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=9,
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

    runner.new_request(token_ids=[1] * 16, req_id="req0")
    runner.new_request(token_ids=[2] * 16, req_id="req1")

    out1 = sched.schedule()
    assert not out1.preempted_req_ids
    _complete_step(sched, out1, token_id=10)
    req1_blocks = list(conn._req_status["req1"].group_states[0].block_ids[:4])
    out2 = sched.schedule()
    return runner, manager, req1_blocks, out2


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_preemption_fences_background_store_on_reuse(
    request_runner,
    async_scheduling: bool,
):
    """Reused tail block flushes on preemption step; untouched prefix runs
    asynchronously, fences on the exact later step that reallocates it, and
    reloads all chunks via real CPULoadStoreSpec."""
    runner, _, req1_blocks, out2 = _setup_two_req_preemption(
        request_runner,
        async_scheduling=async_scheduling,
        manager=CPUOffloadingManager(num_chunks=16),
    )
    sched = runner.scheduler
    conn = runner.connector_scheduler
    assert out2.preempted_req_ids == {"req1"}
    assert _new_block_ids(out2) == {req1_blocks[3]}

    meta2 = out2.kv_connector_metadata
    assert isinstance(meta2, OffloadingConnectorMetadata)
    (urgent_id,) = meta2.jobs_to_flush or ()
    (bg_id,) = set(meta2.store_jobs) - {urgent_id}
    urgent_job = meta2.store_jobs[urgent_id]
    bg_job = meta2.store_jobs[bg_id]
    assert isinstance(urgent_job.src_spec, GPULoadStoreSpec)
    assert isinstance(bg_job.src_spec, GPULoadStoreSpec)
    assert isinstance(urgent_job.dst_spec, CPULoadStoreSpec)
    assert isinstance(bg_job.dst_spec, CPULoadStoreSpec)
    assert urgent_job.src_spec.block_ids.tolist() == [req1_blocks[3]]
    assert bg_job.src_spec.block_ids.tolist() == req1_blocks[:3]
    bg_blocks = set(req1_blocks[:3])

    # Complete only urgent_id; keep bg_id in flight until a step reuses bg_blocks.
    if not async_scheduling:
        _complete_step(sched, out2, token_id=11, completed_jobs={urgent_id: 1})
        assert req1_blocks[3] not in conn._block_id_to_pending_jobs

    pending_out = out2
    pending_done: dict[int, int] = {urgent_id: 1}
    non_conflicting_steps = 0
    flushed_bg = False
    for tok in range(12, 21):
        out = sched.schedule()
        if async_scheduling:
            _complete_step(
                sched, pending_out, token_id=tok - 1, completed_jobs=pending_done
            )
            if pending_done:
                assert req1_blocks[3] not in conn._block_id_to_pending_jobs
                pending_done = {}
        meta = out.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        if _new_block_ids(out) & bg_blocks:
            assert bg_id in (meta.jobs_to_flush or ())
            flushed_bg = True
            _complete_step(sched, out, token_id=tok, completed_jobs={bg_id: 1})
            break
        assert bg_id not in (meta.jobs_to_flush or ())
        non_conflicting_steps += 1
        if async_scheduling:
            pending_out = out
        else:
            _complete_step(sched, out, token_id=tok)

    assert non_conflicting_steps > 0
    assert flushed_bg
    assert not conn._block_id_to_pending_jobs

    # Reload req1 after GPU cache reset and verify CPU chunk IDs match both jobs.
    sched.finish_requests(["req0"], RequestStatus.FINISHED_ABORTED)
    assert sched.reset_prefix_cache()
    resume_out = sched.schedule()
    resume_meta = resume_out.kv_connector_metadata
    assert isinstance(resume_meta, OffloadingConnectorMetadata)
    (load_job,) = resume_meta.load_jobs.values()
    assert isinstance(load_job.src_spec, CPULoadStoreSpec)
    assert load_job.src_spec.chunk_ids.tolist() == (
        bg_job.dst_spec.chunk_ids.tolist() + urgent_job.dst_spec.chunk_ids.tolist()
    )


def test_preemption_partial_capacity_keeps_earliest_prefix(request_runner):
    """Under tight CPU capacity with tail reuse, single-offer admission stores
    only the earliest contiguous prefix as one unsplit async job."""
    runner, cpu_manager, req1_blocks, out2 = _setup_two_req_preemption(
        request_runner, num_chunks=2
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
    assert cpu_manager.seen_store_triggers == [StoreTrigger.ON_PREEMPTION]


def test_preemption_hybrid_swa_evicts_obsolete_window_chunks(request_runner):
    """Single-offer admission lets a repeated Hybrid SWA+Full spill evict
    obsolete prior SWA window chunks even when tail reuse splits the store."""
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=32,
        async_scheduling=False,
        kv_cache_groups=_hybrid_swa_full_groups(block_size),
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    # Tight CPU budget: 6 Full + 2 active SWA chunks = 8 slots exact.
    # Second spill needs 4 new chunks and must evict obsolete S2..S3.
    cpu_manager = _attach_cpu_manager(runner, num_chunks=8)
    sched = runner.scheduler
    pool = sched.kv_cache_manager.block_pool

    # Advance 4 decode steps so both SWA windows have slid before Spill #1.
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


def test_preemption_split_keeps_multiblock_chunk_atomic(request_runner):
    """Reusing one block of a multi-block chunk flushes the whole chunk."""
    _, _, req1_blocks, out2 = _setup_two_req_preemption(
        request_runner, blocks_per_chunk=2
    )
    assert out2.preempted_req_ids == {"req1"}
    assert _new_block_ids(out2) == {req1_blocks[3]}
    meta2 = out2.kv_connector_metadata
    assert isinstance(meta2, OffloadingConnectorMetadata)
    (urgent_id,) = meta2.jobs_to_flush or ()
    (bg_id,) = set(meta2.store_jobs) - {urgent_id}
    urgent_src = meta2.store_jobs[urgent_id].src_spec
    bg_src = meta2.store_jobs[bg_id].src_spec
    assert isinstance(urgent_src, GPULoadStoreSpec)
    assert isinstance(bg_src, GPULoadStoreSpec)
    assert urgent_src.block_ids.tolist() == req1_blocks[2:4]
    assert bg_src.block_ids.tolist() == req1_blocks[0:2]


def test_preemption_split_interleaved_chunks(request_runner):
    """Interleaved urgent [1, 3] and background [0, 2] accepted chunks with a
    resident hole slice CPULoadStoreSpec by accepted index and keep positions."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=16,
        blocks_per_chunk=1,
        async_scheduling=False,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    runner.new_request(token_ids=[3] * 20, req_id="req0")
    out1 = runner.scheduler.schedule()
    _complete_step(runner.scheduler, out1, token_id=10)
    conn = runner.connector_scheduler
    req_status = conn._req_status["req0"]
    blocks = list(req_status.group_states[0].block_ids[:5])
    keys = list(req_status.group_states[0].offload_keys[:5])
    offered_positions = [(i + 1) * 4 for i in range(len(keys))]

    emitted: list[tuple[list[tuple[OffloadKey, int]], list[int], list[int]]] = []

    class _RecordingSink:
        # Step 4 buckets chunks written at step 2 as cold at the
        # configured lag (any lag up to two).
        bucketing_step = 4

        def add_job(self, req_id, positions, src_spec, dst_spec, **_):
            assert isinstance(src_spec, GPULoadStoreSpec)
            assert isinstance(dst_spec, CPULoadStoreSpec)
            emitted.append(
                (
                    list(positions.items()),
                    src_spec.block_ids.tolist(),
                    dst_spec.chunk_ids.tolist(),
                )
            )

    # Offered [k0..k4] with k0 already resident -> accepted [k1..k4] at CPU
    # slots [7, 2, 9, 4]; blocks[2], blocks[4] are urgent (accepted idx 1, 3).
    store_output = PrepareStoreOutput(
        keys_to_store=keys[1:],
        store_spec=CPULoadStoreSpec([7, 2, 9, 4]),
        evicted_keys=[],
    )
    add_store_job(
        conn.config,
        conn._events_tracker,
        req_status,
        keys,
        offered_positions,
        [KeyChunk(0, i) for i in range(len(keys))],
        [2] * len(keys),
        store_output,
        _RecordingSink(),
        write_candidate_block_ids={blocks[2], blocks[4]},
    )
    assert emitted == [
        ([(keys[2], 12), (keys[4], 20)], [blocks[2], blocks[4]], [2, 4]),
        ([(keys[1], 8), (keys[3], 16)], [blocks[1], blocks[3]], [7, 9]),
    ]


def test_preemption_split_partial_failure_cleans_up_fences(request_runner):
    """Urgent job success + background job failure cleans up fences and exposes
    only urgent keys."""
    runner, manager, _, out2 = _setup_two_req_preemption(request_runner)
    conn = runner.connector_scheduler
    meta2 = out2.kv_connector_metadata
    assert isinstance(meta2, OffloadingConnectorMetadata)
    (urgent_id,) = meta2.jobs_to_flush or ()
    (bg_id,) = set(meta2.store_jobs) - {urgent_id}
    req_status = conn._req_status["req1"]
    keys = list(req_status.group_states[0].offload_keys[:4])
    req1_ctx = req_status.make_req_context()

    _complete_step(
        runner.scheduler,
        out2,
        token_id=11,
        completed_jobs={urgent_id: 1, bg_id: 1},
        failed_jobs={bg_id},
    )
    assert not conn._block_id_to_pending_jobs
    assert manager.lookup(keys[3], req1_ctx) is LookupResult.HIT
    assert all(manager.lookup(k, req1_ctx) is LookupResult.MISS for k in keys[:3])


def test_preemption_unsupported_split_falls_back_to_whole_job(
    request_runner,
):
    """When dst_spec does not implement SupportsChunkSelection, one whole job
    is emitted and fenced on conflict."""

    class _OpaqueSpecCPUManager(CPUOffloadingManager):
        def _get_load_store_spec(self, keys, chunks):
            return LoadStoreSpec()

    manager = _OpaqueSpecCPUManager(num_chunks=16)
    _, _, req1_blocks, out_fb = _setup_two_req_preemption(
        request_runner, manager=manager
    )
    meta_fb = out_fb.kv_connector_metadata
    assert isinstance(meta_fb, OffloadingConnectorMetadata)
    ((fb_id, fb_job),) = meta_fb.store_jobs.items()
    assert meta_fb.jobs_to_flush == {fb_id}
    assert isinstance(fb_job.src_spec, GPULoadStoreSpec)
    assert fb_job.src_spec.block_ids.tolist() == req1_blocks


def test_preemption_abort_in_flight_cleans_up_fences(request_runner):
    """Aborting a preempted request keeps fences active until transfer finish."""
    runner, _, _, out2 = _setup_two_req_preemption(request_runner)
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


def test_preemption_stamps_bulk_and_tail_chunks(request_runner):
    """The spill splits at the previous step's horizon: chunks scheduled
    through the step before the last one are bulk (stamp K-2, cold at the
    same-step submission); chunks past it were written by the last forward,
    still in flight (stamp K-1)."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=16,
        blocks_per_chunk=1,
        async_scheduling=True,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=[1] * 16, req_id="req0")
    out1 = runner.scheduler.schedule()
    _complete_step(runner.scheduler, out1, token_id=10)
    conn = runner.connector_scheduler
    req_status = conn._req_status["req0"]
    (group_state,) = req_status.group_states
    handler = conn._store_handlers[StoreTrigger.ON_PREEMPTION]
    # Two steps of tracking: chunks 0-1 (ends 4, 8) were scheduled through
    # the step before the last one; chunks 2-3 (ends 12, 16) by the last.
    handler._horizons["req0"] = (8, 16)

    output = SchedulerOutput.make_empty()
    output.preempted_req_ids = ["req0"]
    sink = _StoreJobSink(conn, StoreTrigger.ON_PREEMPTION, 0)
    handler.build_store_jobs(output, conn._req_status, sink)

    step = conn._current_step
    (cold, warm) = list(sink.jobs.values())
    assert isinstance(cold.src_spec, GPULoadStoreSpec)
    assert isinstance(warm.src_spec, GPULoadStoreSpec)
    assert cold.src_spec.block_ids.tolist() == [1, 2]
    assert warm.src_spec.block_ids.tolist() == [3, 4]
    assert (cold.record_step, warm.record_step) == (step - 2, step - 1)


def test_preemption_without_previous_horizon_keeps_every_chunk_warm(
    request_runner,
):
    """A request first tracked in the step before its preemption has no
    previous horizon: every chunk is the tail, stamped K-1, never cold."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=16,
        blocks_per_chunk=1,
        async_scheduling=True,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=[1] * 16, req_id="req0")
    out1 = runner.scheduler.schedule()
    _complete_step(runner.scheduler, out1, token_id=10)
    conn = runner.connector_scheduler
    handler = conn._store_handlers[StoreTrigger.ON_PREEMPTION]
    # Tracked for exactly one step from admission: nothing was scheduled
    # through the step before the last one, so every chunk is the tail.
    handler._horizons["req0"] = (0, 16)

    output = SchedulerOutput.make_empty()
    output.preempted_req_ids = ["req0"]
    sink = _StoreJobSink(conn, StoreTrigger.ON_PREEMPTION, 0)
    handler.build_store_jobs(output, conn._req_status, sink)

    step = conn._current_step
    [job] = sink.jobs.values()
    assert job.record_step == step - 1


def test_preemption_tracking_captures_the_horizon_pair(request_runner):
    """Each scheduled step records (pre-advance horizon, scheduled-through
    horizon): the previous-step and last-step horizons a later preemption
    splits its spill on."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=16,
        blocks_per_chunk=1,
        async_scheduling=True,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    runner.new_request(token_ids=[1] * 16, req_id="req0")
    conn = runner.connector_scheduler
    handler = conn._store_handlers[StoreTrigger.ON_PREEMPTION]

    out1 = runner.scheduler.schedule()
    assert handler._horizons["req0"] == (0, 16)
    _complete_step(runner.scheduler, out1, token_id=10)

    out2 = runner.scheduler.schedule()
    assert handler._horizons["req0"] == (16, 17)
    _complete_step(runner.scheduler, out2, token_id=11)


def test_preemption_load_merge_raises_only_the_last_horizon():
    """A load-scheduled merge raises the last horizon and leaves the
    previous one untouched."""
    handler = OnPreemptionStoreHandler(MagicMock(), MagicMock())
    req_status = SimpleNamespace(req=SimpleNamespace(request_id="req"))
    handler._horizons["req"] = (8, 16)
    handler.on_load_scheduled(req_status, 20)
    assert handler._horizons["req"] == (8, 20)
    handler.on_load_scheduled(req_status, 12)
    assert handler._horizons["req"] == (8, 20)


def test_preemption_reload_refreshes_the_tracked_horizons(request_runner):
    """A same-step cache-reset reload is re-tracked with the reloaded
    incarnation's own horizon, so a later preemption never reads the
    pre-reset pair."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=16,
        blocks_per_chunk=1,
        async_scheduling=True,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=[1] * 16, req_id="req0")
    conn = runner.connector_scheduler
    handler = conn._store_handlers[StoreTrigger.ON_PREEMPTION]
    req = runner.scheduler.requests["req0"]

    out1 = runner.scheduler.schedule()
    assert handler._horizons["req0"] == (0, 16)
    _complete_step(runner.scheduler, out1, token_id=10)

    # Preempted and re-admitted in the same step: the spill is skipped but
    # the tracking loop refreshes the entry from the reloaded request.
    reload_output = SchedulerOutput.make_empty()
    reload_output.preempted_req_ids = ["req0"]
    reload_output.scheduled_new_reqs = [SimpleNamespace(req_id="req0")]
    reload_output.num_scheduled_tokens["req0"] = 8
    req.num_computed_tokens = 0
    handler.build_store_jobs(
        reload_output, conn._req_status, _StoreJobSink(conn, StoreTrigger.ON_PREEMPTION)
    )
    assert handler._horizons["req0"] == (0, 8)

    # The next preemption splits on the refreshed pair, not the stale one.
    output = SchedulerOutput.make_empty()
    output.preempted_req_ids = ["req0"]
    output.num_scheduled_tokens["req0"] = 8
    sink = _StoreJobSink(conn, StoreTrigger.ON_PREEMPTION)
    handler.build_store_jobs(output, conn._req_status, sink)
    step = conn._current_step
    [job] = sink.jobs.values()
    # prev == 0: every chunk is the tail, stamped K-1, never cold.
    assert job.record_step == step - 1
