# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time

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
    occupy_free_blocks,
)
from tests.v1.kv_offload.conftest import make_offloading_config
from tests.v1.kv_offload.test_factory import SingleArgExternalOffloadingSpec
from vllm.config import SpeculativeConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.candidates import (  # noqa: E501
    KeyChunk,
    add_store_job,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    DFlashSlidingWindowManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LoadStoreSpec,
    LookupResult,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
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

    # Explicit offload_prompt_only is rejected when on_compute is not enabled.
    for trigger in ("on_preemption", ["on_preemption"]):
        for prompt_only in (True, False):
            with pytest.raises(ValueError, match="offload_prompt_only"):
                CPUOffloadingSpec(
                    make_offloading_config(
                        cpu_bytes_to_use=1024 * 1024,
                        extra_config={
                            "store_trigger": trigger,
                            "offload_prompt_only": prompt_only,
                        },
                    )
                )

    # TieringOffloadingSpec and FSOffloadingSpec allow on_preemption alone and
    # combined with on_compute.
    for raw_trigger, expected_triggers, expected_prompt_only in (
        ("on_preemption", (StoreTrigger.ON_PREEMPTION,), False),
        (
            ["on_preemption", "on_compute"],
            (StoreTrigger.ON_COMPUTE, StoreTrigger.ON_PREEMPTION),
            True,
        ),
    ):
        tiering_spec = TieringOffloadingSpec(
            make_offloading_config(
                spec_name="TieringOffloadingSpec",
                cpu_bytes_to_use=1024 * 1024,
                extra_config={"store_trigger": raw_trigger},
            )
        )
        assert tiering_spec.store_triggers == expected_triggers
        assert tiering_spec.offload_prompt_only is expected_prompt_only

        fs_spec = FSOffloadingSpec(
            make_offloading_config(
                spec_name="FSOffloadingSpec",
                cpu_bytes_to_use=None,
                extra_config={
                    "root_dir": str(tmp_path),
                    "store_trigger": raw_trigger,
                },
            )
        )
        assert fs_spec.store_triggers == expected_triggers
        assert fs_spec.offload_prompt_only is expected_prompt_only

    # Specs inheriting OffloadingSpec's default STORE_TRIGGERS_ALLOWED still
    # reject on_preemption alone and in combination.
    for trigger in ("on_preemption", ["on_compute", "on_preemption"]):
        with pytest.raises(ValueError, match="Invalid store_trigger"):
            SingleArgExternalOffloadingSpec(
                make_offloading_config(extra_config={"store_trigger": trigger})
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
        [],
        ["on_compute", "on_compute"],
        ["on_compute", "unknown"],
        ["on_compute", 123],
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
    kv_cache_manager = runner.scheduler.kv_cache_manager

    # Step 1: prefill 2 chunks (16t) + decode 9 tokens -> 24t committed (3 chunks,
    # blocks 0..5). Zero eager stores occur.
    prefix = [1] * (tokens_per_chunk * 2)
    runner.new_request(token_ids=prefix)
    runner.run(decoded_tokens=[2] * (tokens_per_chunk + 1), expected_stored=())
    assert cpu_manager.seen_store_triggers == []

    # Step 2: force OOM preemption -> spills all 3 chunks (blocks 0..5)
    # asynchronously without flushing since no block is overwritten this step.
    held = occupy_free_blocks(kv_cache_manager)
    runner.run(
        decoded_tokens=[],
        expected_flushed=(),
        expected_stored=(0, 1, 2, 3, 4, 5),
    )
    assert cpu_manager.seen_store_triggers == [StoreTrigger.ON_PREEMPTION]
    assert cpu_manager.store_positions == [8, 16, 24]

    # Step 3: restore GPU blocks and clear GPU prefix cache -> preempted req
    # reloads all 3 chunks (prompt + decode) from CPU and finishes.
    kv_cache_manager.free_block_ids(held)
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


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize(
    ("extra_config", "eager_blocks", "first_spill", "expected_triggers"),
    [
        (
            {"store_trigger": "on_preemption"},
            (),
            (0, 1, 2, 3, 4, 5),
            [StoreTrigger.ON_PREEMPTION, StoreTrigger.ON_PREEMPTION],
        ),
        (
            {
                "store_trigger": ["on_compute", "on_preemption"],
                "offload_prompt_only": True,
            },
            (0, 1, 2, 3),
            (4, 5),
            [
                StoreTrigger.ON_COMPUTE,
                StoreTrigger.ON_PREEMPTION,
                StoreTrigger.ON_HIT,
                StoreTrigger.ON_PREEMPTION,
                StoreTrigger.ON_HIT,
            ],
        ),
    ],
    ids=["preemption", "combined"],
)
def test_double_preemption_reuses_resident_chunks_and_spills_only_delta(
    request_runner,
    async_scheduling: bool,
    extra_config: dict,
    eager_blocks: tuple[int, ...],
    first_spill: tuple[int, ...],
    expected_triggers: list[StoreTrigger],
):
    """A request preempted a second time spills only newly decoded chunks and
    reloads the full prefix + decode sequence on its second resume."""
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
        extra_config_overrides=extra_config,
    )
    cpu_manager = _attach_cpu_manager(runner, num_chunks=16)
    kv_cache_manager = runner.scheduler.kv_cache_manager

    # First run: 16 prompt + 9 decoded -> 3 chunks (blocks 0..5), preempt.
    runner.new_request(token_ids=[5] * (tokens_per_chunk * 2))
    runner.run(
        decoded_tokens=[6] * (tokens_per_chunk + 1),
        expected_stored=eager_blocks,
    )
    held = occupy_free_blocks(kv_cache_manager)
    runner.run(
        decoded_tokens=[],
        expected_flushed=(),
        expected_stored=first_spill,
    )

    # First resume: reload blocks 0..5, then decode 8 more tokens -> 4 chunks
    # (blocks 0..7). Second preemption must copy ONLY the delta chunk (6, 7).
    kv_cache_manager.free_block_ids(held)
    assert runner.scheduler.reset_prefix_cache()
    runner.run(
        decoded_tokens=[7] * tokens_per_chunk,
        expected_loaded=(0, 1, 2, 3, 4, 5),
        expected_stored=(),
    )
    held = occupy_free_blocks(kv_cache_manager)
    runner.run(
        decoded_tokens=[],
        expected_flushed=(),
        expected_stored=(6, 7),
    )

    # Second resume: reloads all 4 chunks (blocks 0..7) from CPU.
    kv_cache_manager.free_block_ids(held)
    assert runner.scheduler.reset_prefix_cache()
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_loaded=(0, 1, 2, 3, 4, 5, 6, 7),
        expected_stored=(),
    )
    assert cpu_manager.seen_store_triggers == expected_triggers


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
    kv_cache_manager = runner.scheduler.kv_cache_manager

    runner.new_request(token_ids=[3] * (tokens_per_chunk * 2))
    runner.run(decoded_tokens=[4] * (tokens_per_chunk + 1), expected_stored=())

    held = occupy_free_blocks(kv_cache_manager)
    runner.run(
        decoded_tokens=[],
        expected_flushed=(),
        expected_stored=(0, 1, 2, 3),
    )

    kv_cache_manager.free_block_ids(held)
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
    assert all(
        result.name == "HIT" for result in cpu_manager.lookup(keys_stored, req2_ctx)
    )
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


@pytest.mark.parametrize(
    ("retention", "blocks_per_chunk", "store_trigger", "match"),
    [
        (None, 1, "on_preemption", "prefix_cache_retention_interval=0"),
        (0, 2, "on_preemption", "prefix_cache_retention_interval=0"),
        (
            0,
            1,
            ["on_compute", "on_preemption"],
            "Combining multiple store_triggers with Mamba",
        ),
    ],
)
def test_on_preemption_rejects_unsupported_mamba_config(
    request_runner, retention, blocks_per_chunk, store_trigger, match
):
    with pytest.raises(ValueError, match=match):
        request_runner(
            block_size=4,
            num_gpu_blocks=32,
            async_scheduling=False,
            kv_cache_groups=_mamba_groups(4),
            retention_interval=retention,
            blocks_per_chunk=blocks_per_chunk,
            extra_config_overrides={"store_trigger": store_trigger},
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
    params = {"max_offload_tokens": limit} if limit is not None else None
    runner.new_request(token_ids=[7] * 16, kv_transfer_params=params)
    runner.run(decoded_tokens=[8])
    request = runner.scheduler.running[0]
    prompt_states = set(kv_cache_manager.get_block_ids(request.request_id)[1]) - {0}
    assert prompt_states
    runner.run(decoded_tokens=[8] * (9 if async_scheduling else 8))
    assert request.num_computed_tokens == 24
    assert not manager.seen_store_triggers

    held = occupy_free_blocks(kv_cache_manager)
    assert prompt_states <= set(held)
    blocks = (*((0, i) for i in range(6)), (1, 5)) if limit is None else ()
    runner.run(decoded_tokens=[], expected_stored=blocks, expected_flushed=())
    # The recurrent state and the attention KV are offered separately.
    assert manager.seen_store_triggers == [StoreTrigger.ON_PREEMPTION] * (
        2 if blocks else 0
    )

    kv_cache_manager.free_block_ids(held)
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
    kv_cache_manager = scheduler.kv_cache_manager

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
    held = occupy_free_blocks(kv_cache_manager)
    blocks = (0, 1, 2, 3)
    runner.run(decoded_tokens=[], expected_stored=blocks, expected_flushed=())
    assert manager.seen_store_triggers == [StoreTrigger.ON_PREEMPTION]

    kv_cache_manager.free_block_ids(held)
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


def test_preemption_spills_the_attention_chunk_of_the_last_stored_chunk(
    request_runner,
):
    """With 12-token chunks over 16-token attention chunks, a request preempted
    after 32 tokens can resume at 24. That hit reads its attention chunk from
    token 16 on, which starts in the second chunk."""
    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    local = ChunkedLocalAttentionManager.layer_config(spec, attention_chunk_size=16)
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=64,
        blocks_per_chunk=3,
        async_scheduling=False,
        kv_cache_groups=[
            make_kv_cache_group(["full"], spec),
            make_kv_cache_group(["local"], local),
        ],
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    _attach_cpu_manager(runner)
    sched = runner.scheduler
    pool = sched.kv_cache_manager.block_pool
    runner.new_request(token_ids=[7] * 35, req_id="req0")
    runner.new_request(token_ids=[8] * 31, req_id="victim")
    for _ in range(2):
        _complete_step(sched, sched.schedule(), token_id=9)

    # req0 needs a block for its next token.
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    out = sched.schedule()
    assert out.preempted_req_ids == {"victim"}
    (store_job,) = out.kv_connector_metadata.store_jobs.items()
    assert store_job[1].src_spec.group_sizes == [6, 3]
    _complete_step(sched, out, token_id=9, completed_jobs={store_job[0]: 1})
    pool.free_blocks(held)

    sched.finish_requests(["req0"], RequestStatus.FINISHED_ABORTED)
    assert sched.reset_prefix_cache()
    (load_job,) = sched.schedule().kv_connector_metadata.load_jobs.values()
    assert load_job.dst_spec.group_sizes == [6, 2]


@pytest.mark.parametrize("retention_interval", [None, 0])
def test_preemption_behind_a_partial_chunk_keeps_a_resend_hit(
    request_runner, retention_interval
):
    """A 12-token prompt is preempted after 20 tokens, so two chunks of 8 tokens
    are full. A resend can reuse the first one, with its sliding window."""
    spec = dict(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=64,
        blocks_per_chunk=2,
        async_scheduling=False,
        kv_cache_groups=[
            make_kv_cache_group(["full"], AttentionSpec(**spec)),
            make_kv_cache_group(
                ["swa"], sliding_window_layer(**spec, sliding_window=6)
            ),
        ],
        extra_config_overrides={"store_trigger": "on_preemption"},
        retention_interval=retention_interval,
    )
    _attach_cpu_manager(runner)
    sched = runner.scheduler
    pool = sched.kv_cache_manager.block_pool
    runner.new_request(token_ids=[7] * 32, req_id="req0")
    runner.new_request(token_ids=[8] * 12, req_id="victim")
    for _ in range(9):
        _complete_step(sched, sched.schedule(), token_id=9)

    # Both requests need a block for their next token.
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    out = sched.schedule()
    assert out.preempted_req_ids == {"victim"}
    jobs = out.kv_connector_metadata.store_jobs
    group_sizes = zip(*(job.src_spec.group_sizes for job in jobs.values()))
    assert [sum(sizes) for sizes in group_sizes] == [4, 4]
    _complete_step(sched, out, token_id=9, completed_jobs=dict.fromkeys(jobs, 1))
    pool.free_blocks(held)

    sched.finish_requests(["req0", "victim"], RequestStatus.FINISHED_ABORTED)
    assert sched.reset_prefix_cache()
    runner.new_request(token_ids=[8] * 12, req_id="resend")
    out = sched.schedule()
    (load_job,) = out.kv_connector_metadata.load_jobs.values()
    assert load_job.dst_spec.group_sizes == [2, 2]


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
    finished_recving: set[str] | None = None,
) -> None:
    sched.update_from_output(
        out,
        create_model_runner_output(
            reqs=sched.running,
            token_id=token_id,
            finished_recving=finished_recving,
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
    manager: OffloadingManager | None = None,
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
    if not out1.scheduled_new_reqs:
        # Drain async initial lookups until every waiting request settles so
        # both enter prefill together instead of racing group publication.
        deadline = time.monotonic() + 10.0
        while True:
            with manager.lock:
                pending = any(
                    LookupResult.RETRY
                    in manager.lookup(
                        list(
                            conn._req_status[req.request_id]
                            .group_states[0]
                            .offload_keys
                        ),
                        conn._req_status[req.request_id].make_req_context(),
                    )
                    for req in sched.waiting
                )
                if not pending:
                    break
                manager.on_schedule_end(ScheduleEndContext((), (), ()))
            assert time.monotonic() < deadline, "async lookup did not resolve"
            time.sleep(0.005)
        out1 = sched.schedule()
    assert len(out1.scheduled_new_reqs) == 2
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
    kv_cache_manager = sched.kv_cache_manager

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
    held = occupy_free_blocks(kv_cache_manager)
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
    kv_cache_manager.free_block_ids(held)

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
    held = occupy_free_blocks(kv_cache_manager)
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
    kv_cache_manager.free_block_ids(held)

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


def _attention(block_size: int) -> AttentionSpec:
    return AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )


def _sliding(block_size: int, window: int) -> KVCacheLayerConfig:
    return SlidingWindowManager.layer_config(
        _attention(block_size), sliding_window=window
    )


def _preempt_victim(sched, num_computed_tokens: int) -> None:
    """Preempt "victim" once it has computed `num_computed_tokens`, and finish its
    spill."""
    victim = sched.requests["victim"]
    kv_cache_manager = sched.kv_cache_manager
    held = []
    for _ in range(100):
        if (
            victim.status == RequestStatus.RUNNING
            and victim.num_computed_tokens >= num_computed_tokens
        ):
            held += occupy_free_blocks(kv_cache_manager)
        out = sched.schedule()
        meta = out.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        _complete_step(
            sched,
            out,
            token_id=3,
            completed_jobs=dict.fromkeys([*meta.store_jobs, *meta.load_jobs], 1),
            finished_recving={job.req_id for job in meta.load_jobs.values()},
        )
        if out.preempted_req_ids:
            assert out.preempted_req_ids == {"victim"}
            kv_cache_manager.free_block_ids(held)
            return
    pytest.fail("victim was not preempted")


@pytest.mark.parametrize("retention_interval", [0, None])
@pytest.mark.parametrize(
    (
        "layers",
        "blocks_per_chunk",
        "prompt_len",
        "preempt_at",
        "cpu_chunks",
        "sparse_hit",
        "dense_hit",
        "store_trigger",
    ),
    [
        pytest.param(
            [_attention(16), _sliding(4, 8)],
            1,
            28,
            (28,),
            32,
            16,
            16,
            "on_preemption",
            id="larger_full_block",
        ),
        pytest.param(
            [_attention(8), _sliding(16, 32), _sliding(4, 8)],
            1,
            60,
            (60,),
            32,
            48,
            48,
            "on_preemption",
            id="larger_sliding_block",
        ),
        # The groups can store 40, 36 and 44 tokens. The 4-token group
        # needs the tail ending at 32, not the unaligned minimum of 36.
        pytest.param(
            [_attention(8), _sliding(12, 12), _sliding(4, 4)],
            1,
            44,
            (44,),
            32,
            32,
            32,
            "on_preemption",
            id="non_nested_chunks",
        ),
        # When the unaligned window is reachable, an extra earlier chunk
        # would displace a full-attention block from the CPU cache.
        pytest.param(
            [_attention(20), _sliding(8, 4)],
            1,
            20,
            (20,),
            2,
            16,
            16,
            "on_preemption",
            id="zero_floor",
        ),
        pytest.param(
            [_attention(12), _sliding(16, 12)],
            1,
            44,
            (44,),
            4,
            32,
            32,
            "on_preemption",
            id="unaligned_without_mask",
        ),
        pytest.param(
            [_attention(20), _sliding(8, 4), _sliding(4, 20)],
            1,
            20,
            (20,),
            6,
            16,
            16,
            "on_preemption",
            id="wide_window",
        ),
        # The 4-token group's block size divides alignment_tokens (28), so it
        # masks the anchor at 24 and rounds it down to 0. An empty anchor must
        # not scan from chunk 0 and crowd out the hit at 28 on the second spill.
        pytest.param(
            [_attention(28), _sliding(8, 4), _sliding(4, 4)],
            1,
            28,
            (28, 33),
            5,
            28,
            28,
            "on_preemption",
            id="masked_below_alignment",
        ),
        pytest.param(
            [
                _attention(4),
                ChunkedLocalAttentionManager.layer_config(
                    _attention(4), attention_chunk_size=16
                ),
            ],
            3,
            34,
            (34,),
            32,
            24,
            24,
            "on_preemption",
            id="chunked_local",
        ),
        # A 24-token hit reads no chunks of the DFlash group (its window starts
        # at chunk 7 for a 33-token request), so the anchor must not pull the
        # DFlash spill back to chunk 6 and displace the full-attention block.
        pytest.param(
            [
                _attention(32),
                _sliding(24, 4),
                DFlashSlidingWindowManager.layer_config(
                    _attention(4), sliding_window=5
                ),
            ],
            1,
            32,
            (32,),
            2,
            24,
            24,
            "on_preemption",
            id="empty_anchor_window",
        ),
        # The first spill has no full-attention chunk. If it also stored the
        # block ending at 8, the second spill would evict the one ending at 16.
        pytest.param(
            [_attention(20), _sliding(8, 4), _sliding(4, 20)],
            1,
            16,
            (16, 22),
            7,
            16,
            16,
            "on_preemption",
            id="no_full_chunk_yet",
        ),
        # The second spill completes the first spill's window at 24.
        # Dense retention also keeps the window ending at 32 live at 40.
        pytest.param(
            [_attention(8), _sliding(16, 32), _sliding(4, 8)],
            1,
            20,
            (24, 40),
            32,
            24,
            32,
            "on_preemption",
            id="two_preemptions",
        ),
        # Combined triggers: eager prompt + decode spill on unaligned hybrids.
        pytest.param(
            [_attention(16), _sliding(4, 8)],
            1,
            28,
            (36,),
            32,
            32,
            32,
            ["on_compute", "on_preemption"],
            id="combined_unaligned_prompt_decode_spill",
        ),
        pytest.param(
            [_attention(12), _sliding(16, 12)],
            1,
            22,
            (44,),
            32,
            32,
            32,
            ["on_compute", "on_preemption"],
            id="combined_unaligned_without_mask_decode_spill",
        ),
        pytest.param(
            [_attention(8), _sliding(16, 32), _sliding(4, 8)],
            1,
            20,
            (24, 40),
            64,
            24,
            32,
            ["on_compute", "on_preemption"],
            id="combined_two_preemptions",
        ),
    ],
)
def test_preemption_spills_the_window_a_resume_reads(
    request_runner,
    retention_interval: int | None,
    layers: list[AttentionSpec | KVCacheLayerConfig],
    blocks_per_chunk: int,
    prompt_len: int,
    preempt_at: tuple[int, ...],
    cpu_chunks: int,
    sparse_hit: int,
    dense_hit: int,
    store_trigger: str | list[str],
):
    """A resume can load the window at the last hit covered by the spills."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=64,
        blocks_per_chunk=blocks_per_chunk,
        async_scheduling=False,
        retention_interval=retention_interval,
        kv_cache_groups=[
            make_kv_cache_group([f"layer{i}"], layer) for i, layer in enumerate(layers)
        ],
        extra_config_overrides={"store_trigger": store_trigger},
    )
    _attach_cpu_manager(runner, num_chunks=cpu_chunks)
    sched = runner.scheduler
    # Make req0 need a new block on the first decode step in every layout.
    first_block = min(sched.kv_cache_manager.group_block_sizes)
    runner.new_request([1] * first_block, req_id="req0")
    runner.new_request([2] * prompt_len, req_id="victim")
    for num_computed_tokens in preempt_at:
        _preempt_victim(sched, num_computed_tokens)

    sched.finish_requests(["req0"], RequestStatus.FINISHED_ABORTED)
    assert sched.reset_prefix_cache()
    hit = sched.connector.get_num_new_matched_tokens(sched.requests["victim"], 0)
    expected_hit = dense_hit if retention_interval is None else sparse_hit
    assert hit == (expected_hit, True)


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


@pytest.mark.parametrize("spec_kind", ["cpu", "fs"])
def test_preemption_split_interleaved_chunks(request_runner, spec_kind: str):
    """Interleaved urgent [1, 3] and background [0, 2] accepted chunks with a
    resident hole slice CPU/FS load-store specs by accepted index and keep positions."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=16,
        blocks_per_chunk=1,
        async_scheduling=False,
        extra_config_overrides={"store_trigger": "on_preemption"},
    )
    runner.new_request(token_ids=[3] * 20, req_id="req0")
    out1 = runner.scheduler.schedule()
    runner.scheduler.update_from_output(
        out1, create_model_runner_output(reqs=runner.scheduler.running, token_id=10)
    )
    conn = runner.connector_scheduler
    req_status = conn._req_status["req0"]
    blocks = list(req_status.group_states[0].block_ids[:5])
    keys = list(req_status.group_states[0].offload_keys[:5])
    offered_positions = [(i + 1) * 4 for i in range(len(keys))]

    emitted: list[tuple[list[tuple[OffloadKey, int]], list[int], list[object]]] = []

    class _RecordingSink:
        def add_job(self, req_id, positions, src_spec, dst_spec, **_):
            assert isinstance(src_spec, GPULoadStoreSpec)
            if spec_kind == "cpu":
                assert isinstance(dst_spec, CPULoadStoreSpec)
                dst_items: list[object] = dst_spec.chunk_ids.tolist()
            else:
                assert isinstance(dst_spec, FSLoadStoreSpec)
                dst_items = list(dst_spec.keys)
            emitted.append(
                (list(positions.items()), src_spec.block_ids.tolist(), dst_items)
            )

    # Offered [k0..k4] with k0 already resident -> accepted [k1..k4];
    # blocks[2], blocks[4] are urgent (accepted idx 1, 3).
    if spec_kind == "cpu":
        store_spec: LoadStoreSpec = CPULoadStoreSpec([7, 2, 9, 4])
        urgent_dst: list[object] = [2, 4]
        bg_dst: list[object] = [7, 9]
    else:
        store_spec = FSLoadStoreSpec(keys[1:])
        urgent_dst = [keys[2], keys[4]]
        bg_dst = [keys[1], keys[3]]
    store_output = PrepareStoreOutput(
        keys_to_store=keys[1:],
        store_spec=store_spec,
        evicted_keys=[],
    )
    add_store_job(
        conn.config,
        conn._events_tracker,
        req_status,
        keys,
        offered_positions,
        [KeyChunk(0, i) for i in range(len(keys))],
        store_output,
        _RecordingSink(),
        write_candidate_block_ids={blocks[2], blocks[4]},
    )
    assert emitted == [
        ([(keys[2], 12), (keys[4], 20)], [blocks[2], blocks[4]], urgent_dst),
        ([(keys[1], 8), (keys[3], 16)], [blocks[1], blocks[3]], bg_dst),
    ]


def test_preemption_fs_manager_spill_and_reload(request_runner, tmp_path):
    """Real FSOffloadingManager drives a preemption spill, urgent/background
    chunk split, and prefix reload after a GPU cache reset."""
    fs_spec = FSOffloadingSpec(
        make_offloading_config(
            spec_name="FSOffloadingSpec",
            cpu_bytes_to_use=None,
            extra_config={"root_dir": str(tmp_path), "store_trigger": "on_preemption"},
        )
    )
    fs_manager = fs_spec.get_manager(None)
    try:
        runner, _, req1_blocks, out2 = _setup_two_req_preemption(
            request_runner, manager=fs_manager
        )
        sched = runner.scheduler
        req1_keys = list(
            runner.connector_scheduler._req_status["req1"]
            .group_states[0]
            .offload_keys[:4]
        )
        assert out2.preempted_req_ids == {"req1"}
        assert _new_block_ids(out2) == {req1_blocks[3]}
        meta2 = out2.kv_connector_metadata
        assert isinstance(meta2, OffloadingConnectorMetadata)
        (urgent_id,) = meta2.jobs_to_flush or ()
        (bg_id,) = set(meta2.store_jobs) - {urgent_id}
        urgent_job, bg_job = meta2.store_jobs[urgent_id], meta2.store_jobs[bg_id]
        assert isinstance(urgent_job.src_spec, GPULoadStoreSpec)
        assert isinstance(bg_job.src_spec, GPULoadStoreSpec)
        assert isinstance(urgent_job.dst_spec, FSLoadStoreSpec)
        assert isinstance(bg_job.dst_spec, FSLoadStoreSpec)
        assert urgent_job.src_spec.block_ids.tolist() == [req1_blocks[3]]
        assert bg_job.src_spec.block_ids.tolist() == req1_blocks[:3]
        assert urgent_job.dst_spec.keys == [req1_keys[3]]
        assert bg_job.dst_spec.keys == req1_keys[:3]

        _complete_step(
            sched, out2, token_id=11, completed_jobs={urgent_id: 1, bg_id: 1}
        )
        sched.finish_requests(["req0"], RequestStatus.FINISHED_ABORTED)
        assert sched.reset_prefix_cache()
        resume_meta = sched.schedule().kv_connector_metadata
        assert isinstance(resume_meta, OffloadingConnectorMetadata)
        (load_job,) = resume_meta.load_jobs.values()
        assert isinstance(load_job.src_spec, FSLoadStoreSpec)
        assert load_job.src_spec.keys == req1_keys
    finally:
        fs_manager.shutdown()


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
    assert manager.lookup([keys[3]], req1_ctx) == [LookupResult.HIT]
    assert all(
        result is LookupResult.MISS for result in manager.lookup(keys[:3], req1_ctx)
    )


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


def _combined_runner(
    request_runner,
    *,
    num_gpu_blocks: int = 100,
    blocks_per_chunk: int = 2,
    num_chunks: int = 16,
    extra: dict | None = None,
    **kwargs,
) -> tuple[RequestRunner, _RecordingCPUManager]:
    extra_config = {
        "store_trigger": ["on_compute", "on_preemption"],
        "offload_prompt_only": True,
        **(extra or {}),
    }
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
        extra_config_overrides=extra_config,
        **kwargs,
    )
    return runner, _attach_cpu_manager(runner, num_chunks=num_chunks)


@pytest.mark.parametrize(
    "prompt_store_fails", [False, True], ids=["both_succeed", "prompt_store_fails"]
)
def test_dual_trigger_preemption_with_in_flight_on_compute_store(
    request_runner, prompt_store_fails: bool
):
    """Preempting while an ON_COMPUTE prompt store is in flight flushes it,
    spills only unstored decode chunks, blocks readmission until both jobs
    finish (in either order), and reloads all chunks or falls back to
    recompute if the prompt store failed."""
    blocks_per_chunk = 2
    tokens_per_chunk = 4 * blocks_per_chunk  # 8
    runner, cpu_manager = _combined_runner(
        request_runner, blocks_per_chunk=blocks_per_chunk
    )
    sched = runner.scheduler
    conn = runner.connector_scheduler
    kv_cache_manager = sched.kv_cache_manager

    runner.new_request(token_ids=[1] * (tokens_per_chunk * 2), req_id="req0")
    out1 = sched.schedule()
    ((compute_jid, compute_job),) = out1.kv_connector_metadata.store_jobs.items()
    assert compute_job.submit_before_forward is False
    _complete_step(sched, out1, token_id=2)  # compute_jid stays in flight

    for _ in range(tokens_per_chunk):
        out = sched.schedule()
        assert not out.kv_connector_metadata.store_jobs
        _complete_step(sched, out, token_id=2)

    held = occupy_free_blocks(kv_cache_manager)
    out_p = sched.schedule()
    assert out_p.preempted_req_ids == {"req0"}
    meta_p = out_p.kv_connector_metadata
    assert compute_jid in (meta_p.jobs_to_flush or ())
    ((preempt_jid, preempt_job),) = meta_p.store_jobs.items()
    assert preempt_job.submit_before_forward is True
    assert len(preempt_job.src_spec.block_ids) == blocks_per_chunk
    assert conn._req_status["req0"].transfer_jobs == {compute_jid, preempt_jid}
    assert cpu_manager.seen_store_triggers == [
        StoreTrigger.ON_COMPUTE,
        StoreTrigger.ON_PREEMPTION,
    ]

    first_jid, second_jid = (
        (preempt_jid, compute_jid) if prompt_store_fails else (compute_jid, preempt_jid)
    )
    _complete_step(sched, out_p, token_id=0, completed_jobs={first_jid: 1})
    kv_cache_manager.free_block_ids(held)
    assert sched.reset_prefix_cache()
    out_wait = sched.schedule()
    assert not out_wait.num_scheduled_tokens
    assert not out_wait.kv_connector_metadata.load_jobs

    _complete_step(
        sched,
        out_wait,
        token_id=0,
        completed_jobs={second_jid: 1},
        failed_jobs={compute_jid} if prompt_store_fails else None,
    )
    req_status = conn._req_status["req0"]
    assert not req_status.transfer_jobs
    assert not conn._block_id_to_pending_jobs
    if prompt_store_fails:
        keys = list(req_status.group_states[0].offload_keys[:3])
        assert cpu_manager.lookup(keys, req_status.make_req_context()) == [
            LookupResult.MISS,
            LookupResult.MISS,
            LookupResult.HIT,
        ]

    out_resume = sched.schedule()
    loads = out_resume.kv_connector_metadata.load_jobs
    if prompt_store_fails:
        assert "req0" in out_resume.num_scheduled_tokens
        assert not loads
    else:
        (load_job,) = loads.values()
        assert len(load_job.dst_spec.block_ids) == 6


def test_dual_trigger_skips_preemption_spill_when_load_in_flight(request_runner):
    """OnPreemptionStoreHandler still skips spilling if the preempted request
    has an in-flight load job (e.g. a sync load in transfer_jobs)."""
    runner, cpu_manager = _combined_runner(
        request_runner,
        num_gpu_blocks=32,
        blocks_per_chunk=1,
        extra={"sync_load_budget_bytes": 1 << 20},
    )
    sched = runner.scheduler
    conn = runner.connector_scheduler

    # Populate CPU cache with a 2-block prompt via req0.
    prompt = [7] * 8
    runner.new_request(token_ids=prompt, req_id="req0")
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(0, 1))
    assert sched.reset_prefix_cache()

    # req1 hits CPU via sync load; leave the sync load job uncompleted.
    runner.new_request(token_ids=prompt + [8] * 4, req_id="req1")
    out1 = sched.schedule()
    ((load_jid, load_job),) = out1.kv_connector_metadata.load_jobs.items()
    assert load_job.sync is True
    _complete_step(sched, out1, token_id=9)  # load_jid intentionally still in flight
    assert load_jid in conn._req_status["req1"].transfer_jobs
    triggers_before = list(cpu_manager.seen_store_triggers)

    # Preempt req1 while load_jid is still in flight -> load is flushed,
    # and ON_PREEMPTION skips spilling.
    occupy_free_blocks(sched.kv_cache_manager)
    out_p = sched.schedule()
    assert out_p.preempted_req_ids == {"req1"}
    meta_p = out_p.kv_connector_metadata
    assert load_jid in (meta_p.jobs_to_flush or ())
    assert not meta_p.store_jobs
    assert cpu_manager.seen_store_triggers == triggers_before


@pytest.mark.parametrize(
    ("max_offload_tokens", "expected_compute_blocks", "expected_preempt_blocks"),
    [
        (None, (0, 1, 2, 3), (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)),
        (0, (), ()),
        (24, (0, 1, 2, 3), ()),
        (40, (0, 1, 2, 3), (4, 5, 6, 7)),
    ],
)
def test_dual_trigger_respects_max_offload_tokens_with_unaligned_prompt(
    request_runner,
    max_offload_tokens: int | None,
    expected_compute_blocks: tuple[int, ...],
    expected_preempt_blocks: tuple[int, ...],
):
    """Unaligned prompt (25t with 16t chunks: block=4, bpc=4) + computed 64t:
    ON_COMPUTE caps at min(prompt, max_offload_tokens), while ON_PREEMPTION
    caps at max_offload_tokens and deduplicates prompt chunks."""
    runner, _ = _combined_runner(request_runner, blocks_per_chunk=4)

    params = (
        {"max_offload_tokens": max_offload_tokens}
        if max_offload_tokens is not None
        else None
    )
    # 25 prompt tokens + 40 decoded tokens -> 64 committed tokens (4 chunks).
    runner.new_request(token_ids=[3] * 25, kv_transfer_params=params)
    runner.run(decoded_tokens=[4] * 40, expected_stored=expected_compute_blocks)

    occupy_free_blocks(runner.scheduler.kv_cache_manager)
    runner.run(
        decoded_tokens=[],
        expected_flushed=(),
        expected_stored=expected_preempt_blocks,
    )


def test_dual_trigger_hybrid_swa_zeroes_reused_decode_blocks(request_runner):
    """Under ['on_compute', 'on_preemption'] + offload_prompt_only=True,
    stale-block zeroing for running SWA groups still covers decode positions
    past num_prompt_tokens so freed SWA decode blocks are zeroed on reuse and
    never read by a subsequent preemption spill."""
    block_size = 4
    runner, _ = _combined_runner(
        request_runner,
        num_gpu_blocks=21,
        blocks_per_chunk=1,
        num_chunks=32,
        kv_cache_groups=_hybrid_swa_full_groups(block_size),
    )
    sched = runner.scheduler
    conn = runner.connector_scheduler

    # Prompt = 8t (2 blocks), sliding_window = 8t (2 blocks).
    # Enqueue peer first so FCFS preempts req0 (running[-1]) under memory pressure.
    runner.new_request(token_ids=[2] * 8, req_id="peer")
    runner.new_request(token_ids=[1] * 8, req_id="req0")
    req0_status = conn._req_status["req0"]

    old_swa_decode_bid: int | None = None
    reused_decode_swa = False
    for next_tok in range(10, 40):
        out = sched.schedule()
        assert not out.preempted_req_ids
        _complete_step(
            sched,
            out,
            token_id=next_tok,
            completed_jobs=dict.fromkeys(out.kv_connector_metadata.store_jobs, 1),
        )
        swa_ids = req0_status.group_states[0].block_ids
        if len(swa_ids) > 2 and old_swa_decode_bid is None and swa_ids[2] != 0:
            old_swa_decode_bid = swa_ids[2]
        if len(swa_ids) > 3 and swa_ids[2] == 0:
            reused_decode_swa = True
        if reused_decode_swa and req0_status.req.num_computed_tokens % block_size == 0:
            break

    assert old_swa_decode_bid is not None and reused_decode_swa

    active_swa_ids = set(req0_status.group_states[0].block_ids[-2:]) - {0}
    occupy_free_blocks(sched.kv_cache_manager)
    out_p = sched.schedule()
    assert out_p.preempted_req_ids == {"req0"}
    req0_jobs = [
        job
        for job in out_p.kv_connector_metadata.store_jobs.values()
        if job.req_id == "req0"
    ]
    assert req0_jobs and all(job.submit_before_forward for job in req0_jobs)
    swa_stored_ids = [
        bid
        for job in req0_jobs
        for bid in job.src_spec.block_ids[: job.src_spec.group_sizes[0]].tolist()
    ]
    assert set(swa_stored_ids) == active_swa_ids
    assert old_swa_decode_bid not in swa_stored_ids


def test_dual_trigger_preemption_reoffers_manager_declined_compute_keys(
    request_runner,
):
    """When the manager declines ON_COMPUTE offers, ON_PREEMPTION still
    re-offers those prompt chunks together with committed decode chunks."""
    runner, cpu_manager = _combined_runner(request_runner, blocks_per_chunk=2)
    orig_prepare = cpu_manager.prepare_store

    def decline_compute(keys, positions, req_context, *, trigger, drain=False):
        if trigger is StoreTrigger.ON_COMPUTE:
            return generate_store_output(())
        return orig_prepare(keys, positions, req_context, trigger=trigger, drain=drain)

    cpu_manager.prepare_store = decline_compute

    # Prefill 16t (declined on ON_COMPUTE) + decode 8t (24t committed).
    runner.new_request(token_ids=[1] * 16, req_id="req0")
    runner.run(decoded_tokens=[2] * 9, expected_stored=())

    occupy_free_blocks(runner.scheduler.kv_cache_manager)
    runner.run(
        decoded_tokens=[],
        expected_flushed=(),
        expected_stored=(0, 1, 2, 3, 4, 5),
    )
    assert cpu_manager.seen_store_triggers == [StoreTrigger.ON_PREEMPTION]
