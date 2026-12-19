# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import Qwen3Config

from tests.utils import multi_gpu_test
from vllm import SamplingParams
from vllm.distributed import get_tp_group
from vllm.v1.worker.gpu_worker import Worker


class DFlash2TPWorker(Worker):
    @torch.inference_mode()
    def load_opposing_scores(self):
        target, draft = self.get_model(), self.get_draft_model()
        assert draft is not None
        for model in (target, draft):
            for weight in model.parameters():
                weight.zero_()
            model.model.norm.weight.fill_(1)

        # At the mask, tokens 11 and 75 tie. For real inputs the target
        # prefers 75. A mismatched pair of drafts can miss both vocab shards.
        rank = get_tp_group().rank_in_group
        embed = target.model.embed_tokens.weight
        embed[:, 0] = 1
        if rank == 0:
            embed[31, :2] = embed.new_tensor([0, 1])
        # Local row 11 maps to global 11 on rank 0 and global 75 on rank 1.
        target.lm_head.weight[11, :2] = embed.new_tensor([1 + rank, 1])
        selector = draft.model.candidate_selector
        selector.hidden_projection.weight[0, 1] = 1
        selector.predecessor_codebook[:, 0] = 1
        selector.predecessor_codebook[11, 0] = 2
        # Rank 0 adds 8 to token 75, rank 1 adds 16 to token 11.
        token, correction = (75, 0.5) if rank == 0 else (11, 1)
        selector.successor_codebook[token, 0] = correction
        self.kv_lengths = []
        self.first_draft = None
        self.first_logits = None

    def sample_tokens(self, grammar_output):
        result = super().sample_tokens(grammar_output)
        runner = self.model_runner
        if hasattr(self, "kv_lengths") and runner.req_states.req_id_to_index:
            if not self.kv_lengths:
                assert runner.speculator is not None
                self.first_draft = runner.speculator.draft_tokens[0].tolist()
                cache = runner.speculator.draft_logits
                if cache is not None:
                    self.first_logits = cache.values[0][:, [75, 11]].tolist()
            self.kv_lengths.append(runner.req_states.num_computed_tokens.gpu[0].item())
        return result

    def verification_state(self):
        return self.kv_lengths, self.first_draft, self.first_logits


@pytest.mark.parametrize("method", ["greedy", "probabilistic"])
@multi_gpu_test(num_gpus=2)
def test_dflash2_tp_samples_from_reduced_scores(
    tmp_path, vllm_runner, method, monkeypatch
):
    """DFlash2 must walk and verify the same reduced scores on every TP rank."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    target, draft = tmp_path / "target", tmp_path / "draft"
    config = Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        num_hidden_layers=1,
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=32,
    )
    config.save_pretrained(target)
    config.architectures = ["DFlash2DraftModel"]
    config.dflash_config = dict(
        block_size=3,
        mask_token_id=31,
        target_layer_ids=[0],
        conv_kernel_size=2,
        conv_group_size=16,
        selector_top_k=2,
        selector_rank=8,
    )
    config.save_pretrained(draft)
    with vllm_runner(
        str(target),
        tensor_parallel_size=2,
        load_format="dummy",
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=32,
        max_num_seqs=1,
        max_num_batched_tokens=32,
        kv_cache_memory_bytes=16 << 20,
        attention_backend="TRITON_ATTN",
        enforce_eager=method == "probabilistic",
        worker_cls=f"{__name__}.DFlash2TPWorker",
        speculative_config=dict(
            method="dflash",
            model=str(draft),
            attention_backend="TRITON_ATTN",
            num_speculative_tokens=2,
            draft_sample_method=method,
        ),
    ) as runner:
        llm = runner.llm
        llm.collective_rpc("load_opposing_scores")
        # top_k=1 fixes the target. At positive temperature the drafter still
        # samples both candidates, exercising probabilistic rejection.
        output = llm.generate(
            [{"prompt_token_ids": [7, 7, 7]}],
            SamplingParams(
                temperature=0.7 if method == "probabilistic" else 0,
                top_k=1,
                seed=2,
                max_tokens=8,
                detokenize=False,
            ),
        )
        assert list(output[0].outputs[0].token_ids) == [75] * 8
        rank0, rank1 = llm.collective_rpc("verification_state")
        assert rank0 == rank1
        kv_lengths, draft, logits = rank0
        assert len(kv_lengths) > 1
        assert draft == [11, 11]
        if method == "probabilistic":
            # Following 11 doubles both corrections in the second row.
            assert logits == [[40, 48], [48, 64]]
