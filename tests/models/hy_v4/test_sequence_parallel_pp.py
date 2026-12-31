# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""4-GPU (TP=2, PP=2) tests for HY4 iHC sequence parallelism with PP."""

from functools import partial

import pytest

from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_marks
from vllm import SamplingParams
from vllm.outputs import CompletionOutput
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.hy_v4 import HYV4Config

pytestmark = multi_gpu_marks(num_gpus=4)


def _check_ihc_pp_state(worker, min_tokens: int, register_hooks: bool):
    from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadata,
    )
    from vllm.model_executor.models.utils import PPMissingLayer
    from vllm.sequence import IntermediateTensors

    model = worker.model_runner.model.model
    assert model.ihc_sequence_parallel, "iHC SP must stay enabled with PP=2"

    pp_group = get_pp_group()
    if not pp_group.is_first_rank:
        pp_handler = worker.model_runner.pp_handler
        assert pp_handler is not None
        assert pp_handler.sequence_parallel == frozenset({"hidden_states"})

    worker.ihc_is_first_pp = pp_group.is_first_rank
    worker.ihc_is_last_pp = pp_group.is_last_rank
    worker.ihc_pp_rows = []
    worker.pp_wire_rows = []
    if not register_hooks:
        return

    world = get_tensor_model_parallel_world_size()
    current_rows = 0

    def begin_step(module, args, kwargs):
        nonlocal current_rows
        positions = kwargs["positions"] if "positions" in kwargs else args[1]
        current_rows = positions.shape[-1]

    def check_pp_output(module, args, output):
        if isinstance(output, IntermediateTensors):
            expected_wire = (current_rows + world - 1) // world
            assert output["hidden_states"].shape[0] == expected_wire, (
                "PP wire hidden_states rows",
                current_rows,
                expected_wire,
                output["hidden_states"].shape[0],
            )
            if "topk_indices" in output.tensors:
                assert output["topk_indices"].shape[0] == current_rows
            worker.pp_wire_rows.append(current_rows)

    def check_rows(layer, module, args):
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)
        layer_metadata = metadata[layer.self_attn.mla_attn.layer_name]
        assert isinstance(layer_metadata, SparseMLACommonMetadata)
        sp_active = current_rows >= max(world, min_tokens)
        expected = (current_rows + world - 1) // world if sp_active else current_rows
        assert args[0].shape[0] == expected, (
            "iHC token rows",
            pp_group.rank_in_group,
            current_rows,
            expected,
            args[0].shape[0],
        )
        worker.ihc_pp_rows.append((current_rows, expected, sp_active))

    model.register_forward_pre_hook(begin_step, with_kwargs=True)
    model.register_forward_hook(check_pp_output)
    for layer in model.layers:
        if isinstance(layer, PPMissingLayer):
            continue
        # The fused boundaries replace the pre layers when the op is built.
        # The ROCm decoder layer has no fused boundaries.
        for boundary, hc_layer in (
            (getattr(layer, "ihc_attn_boundary", None), layer.hc_attn_layer),
            (getattr(layer, "ihc_mlp_boundary", None), layer.hc_mlp_layer),
        ):
            (boundary or hc_layer.hc_pre).register_forward_pre_hook(
                partial(check_rows, layer)
            )


@pytest.mark.parametrize(
    "hidden_size",
    [
        pytest.param(256, id="fused"),
        pytest.param(288, id="unfused"),
    ],
)
@pytest.mark.parametrize("enforce_eager", [True, False])
def test_ihc_sp_pp_preserves_generation_and_shard_contract(
    vllm_runner,
    tmp_path,
    monkeypatch,
    hidden_size: int,
    enforce_eager: bool,
):
    """Verify TP=2, PP=2 iHC SP shards across stages and falls back cleanly."""
    if not current_platform.is_cuda_alike():
        pytest.skip("HY4 SP+PP requires CUDA or ROCm")
    if current_platform.is_cuda() and not current_platform.has_device_capability(90):
        pytest.skip("fp8_ds_mla sparse MLA requires SM90+")

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    backend = "FLASHMLA_SPARSE"
    num_heads = 32
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            pytest.skip("fp8_ds_mla sparse MLA requires gfx950")
        monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
        backend = "ROCM_AITER_MLA_SPARSE"
        # ROCm ShardQ/MLA expects <= 16 heads per rank.
        num_heads = 16

    config = HYV4Config(
        vocab_size=1024,
        hidden_size=hidden_size,
        intermediate_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        q_lora_rank=128,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        index_n_heads=32,
        indexer_types=["full", "shared"],
        layer_types=["indexed_attention"] * 2,
        max_position_embeddings=4096,
        num_nextn_predict_layers=0,
    )
    config.architectures = ["HYV4ForCausalLM"]
    config.save_pretrained(tmp_path)

    prompts = [
        {"prompt_token_ids": [2 + i % 997 for i in range(n)]} for n in (3073, 17, 3)
    ]
    sampling = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, logprobs=16)
    outputs: list[list[CompletionOutput]] = []
    # High min_tokens runs every step replicated while keeping PP wire shards;
    # 1024 exercises both sharded prefill chunks and replicated small-batch steps.
    modes = [(4096, "replicated"), (1024, "sequence-parallel")]

    for min_tokens, _ in modes:
        monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", str(min_tokens))
        with vllm_runner(
            str(tmp_path),
            load_format="dummy",
            skip_tokenizer_init=True,
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            enable_expert_parallel=True,
            dtype="bfloat16",
            enforce_eager=enforce_eager,
            max_model_len=4096,
            max_num_batched_tokens=1025,
            max_num_seqs=4,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            block_size=64,
            kv_cache_dtype="fp8_ds_mla",
            attention_config={
                "backend": backend,
                "sparse_mla_shard_q": False,
            },
            gpu_memory_utilization=0.1,
            kv_cache_memory_bytes=1 << 30,
        ) as runner:
            runner.llm.collective_rpc(
                partial(
                    _check_ihc_pp_state,
                    min_tokens=min_tokens,
                    register_hooks=enforce_eager,
                )
            )
            runs: list[CompletionOutput] = []
            for batch in (prompts, prompts[:1]):
                result = runner.llm.generate(batch, sampling, use_tqdm=False)
                runs.extend(r.outputs[0] for r in result)
            outputs.append(runs)

            if enforce_eager:
                observed = runner.llm.collective_rpc(
                    lambda w: {
                        "is_first_pp": w.ihc_is_first_pp,
                        "is_last_pp": w.ihc_is_last_pp,
                        "ihc_rows": w.ihc_pp_rows,
                        "wire_rows": w.pp_wire_rows,
                    }
                )
                assert len(observed) == 4
                for worker_obs in observed:
                    ihc_rows = worker_obs["ihc_rows"]
                    wire_rows = worker_obs["wire_rows"]
                    if min_tokens == 1024:
                        assert any(
                            rows >= 1024 and sp_active
                            for rows, _, sp_active in ihc_rows
                        )
                        assert any(
                            rows < 1024 and not sp_active
                            for rows, _, sp_active in ihc_rows
                        )
                    else:
                        assert any(rows >= 1024 for rows, _, _ in ihc_rows)
                        assert all(not sp_active for _, _, sp_active in ihc_rows)
                    if worker_obs["is_last_pp"]:
                        assert wire_rows == []
                    else:
                        assert any(rows >= 1024 for rows in wire_rows)
                        assert any(rows < 1024 for rows in wire_rows)

    check_logprobs_close(
        outputs_0_lst=[(list(r.token_ids), r.text, r.logprobs) for r in outputs[0]],
        outputs_1_lst=[(list(r.token_ids), r.text, r.logprobs) for r in outputs[1]],
        name_0=modes[0][1],
        name_1=modes[1][1],
    )
