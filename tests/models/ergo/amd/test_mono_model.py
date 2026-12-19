# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Ergo mono decode through the whole engine: the four-layer Ergo of
`mono_reference` (the dense layer 0, MoE layers 1-3) on random real-shape
weights at TP8 on CDNA4, served by `vllm_runner` without `--monokernel`, with
it, and (with expert parallelism) with it on the ring placement
(`ring_expert_copies`), there also on w2 in the row layout
(`ergo_relu2_row_skip`), FULL decode CUDA graphs, the recipe's KV cache (fp8,
the sliding-window layers bf16), with and without expert parallelism. Greedy
decodes of the same prompts must agree.

`test_mono_layers.py` checks one step of `ErgoModel.forward` against the stock
layers; this runs what the engine runs around it: the model state, the
captured graphs and their replays, the KV cache the launch writes and the
attention backend reads at later steps, and the sampler.
"""

import json
import statistics

import pytest
import torch

from tests.models.ergo.amd import mono_reference as M
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

TP = 8
LOAD_FORMAT = "ergo_mono_random"
STEPS = 8  # decode tokens a request
NUM_LOGPROBS = 20
# the decodes' agreement where they saw the same tokens: the median |logprob|
# difference of the tokens both rank in their top NUM_LOGPROBS, and the mean
# share of those tokens. The two decodes on these near-flat logits sit well
# inside both bounds; one wrongly scaled layer in either falls outside.
MAX_MEDIAN_DLOGP = 0.12
MIN_TOP_OVERLAP = 0.85


@register_model_loader(LOAD_FORMAT)
class RandomWeightLoader(DummyModelLoader):
    """Dummy loading with every weight in the checkpoint's ranges
    (`mono_reference._fill`), before post-load processing: plain dummy weights
    leave the MXFP4 scales at random E8M0 codes."""

    def load_weights(self, model, model_config) -> None:
        from vllm.config import get_current_vllm_config
        from vllm.distributed import get_tensor_model_parallel_rank

        super().load_weights(model, model_config)
        rank = get_tensor_model_parallel_rank()
        ep = get_current_vllm_config().parallel_config.enable_expert_parallel
        for name, p in model.named_parameters():
            M._fill(name, p.data, rank, ep)


class MonoProbe:
    """Worker extension: the mono state of this rank's model."""

    def mono_state(self):
        model = self.model_runner.model  # ty: ignore[missing-attribute]
        mono = model.model.mono
        if mono is None:
            return None
        return {"widths": list(mono.widths), "epoch": int(mono.epoch[0])}

    def ring_copied_runs(self):
        """How often this rank ran one of its copies (the previous rank's
        experts), over the layers; None without the ring placement."""
        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm.models.ergo.amd import ring_policy as RP

        ring = self.model_runner.model.model.ring  # ty: ignore[missing-attribute]
        if ring is None:
            return None
        block = RP.EXPERTS // TP
        prev = (get_tensor_model_parallel_rank() - 1) % TP
        runs = ring.tables[RP.T_COUNT : RP.T_WORDS].view(RP.LAYERS, RP.EXPERTS)
        return int(runs[:, prev * block : (prev + 1) * block].sum())


def _agreement(stock, mono):
    """|logprob| differences of the tokens both decodes rank in their top
    NUM_LOGPROBS, and each position's share of such tokens, at the positions
    where both decodes saw the same tokens (each request up to and including
    its first differing token)."""
    diffs, overlaps = [], []
    for (ids_s, _, lps_s), (ids_m, _, lps_m) in zip(stock, mono, strict=True):
        for i, (a, b) in enumerate(zip(ids_s, ids_m)):
            s = {t: lp.logprob for t, lp in lps_s[i].items()}
            m = {t: lp.logprob for t, lp in lps_m[i].items()}
            common = s.keys() & m.keys()
            overlaps.append(len(common) / NUM_LOGPROBS)
            diffs += [abs(s[t] - m[t]) for t in common]
            if a != b:
                break
    return diffs, overlaps


def _decode(
    vllm_runner, model_dir, mono: bool, batches, ep: bool, ring: int = 0,
    row_skip: bool = False,
):  # fmt: skip
    """Greedy decodes of each batch of prompts on one engine, with `ring`
    copies a block (`ring_expert_copies`) and `row_skip`
    (`ergo_relu2_row_skip`) -> (each batch's outputs, each rank's launch epoch
    moved by each batch: None without the launch, each rank's runs of its
    copies: None without the ring)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    with vllm_runner(
        str(model_dir),
        tensor_parallel_size=TP,
        enable_expert_parallel=ep,
        load_format=LOAD_FORMAT,
        skip_tokenizer_init=True,
        worker_extension_cls=f"{__name__}.MonoProbe",
        moe_backend="aiter",
        monokernel=mono,
        kernel_config={
            "ring_expert_copies": ring,
            "amd_kernels": {"ergo_relu2_row_skip": row_skip},
        },
        kv_cache_dtype="fp8",
        kv_cache_dtype_skip_layers=["sliding_window"],
        block_size=M.KV_BLOCK,
        max_model_len=M.CONFIG["max_position_embeddings"],
        max_num_seqs=8,
        enable_prefix_caching=False,
        compilation_config={
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "decode_cudagraph_capture_request_sizes": [1, 2, 8],
        },
        gpu_memory_utilization=0.5,
    ) as runner:
        params = SamplingParams(
            temperature=0.0,
            max_tokens=STEPS,
            ignore_eos=True,
            logprobs=NUM_LOGPROBS,
            detokenize=False,
        )
        outs, moved = [], []
        for prompts in batches:
            before = runner.llm.collective_rpc("mono_state")
            got = runner.llm.generate(
                [TokensPrompt(prompt_token_ids=p) for p in prompts], params
            )
            after = runner.llm.collective_rpc("mono_state")
            outs.append(
                [(list(o.outputs[0].token_ids), "", o.outputs[0].logprobs) for o in got]
            )
            moved.append(
                [
                    None if a is None else (a["widths"], a["epoch"] - b["epoch"])
                    for a, b in zip(after, before)
                ]
            )
        copied = runner.llm.collective_rpc("ring_copied_runs")
        if mono:
            # the launch keeps weights it derived at load: a reload is refused
            with pytest.raises(Exception, match="reloading or updating"):
                runner.llm.collective_rpc("reload_weights")
    return outs, moved, copied


@pytest.mark.skipif(not M.on_gfx950(), reason="the launch targets gfx950")
@pytest.mark.parametrize(
    "ep, row_skip",
    [(True, False), (False, False), (True, True)],
    ids=["ep", "tp", "ep-row-skip"],
)
def test_mono_decode_matches_the_model(
    vllm_runner, monkeypatch, tmp_path, ep, row_skip
):
    """One request whose prompt fits a served width (its prefill is not a FULL
    capture and must run the stock layers), then a batch of 8. With
    `row_skip` the launch runs on the ring only: w2 is re-laid at load and
    re-wrapped as it is when the ring moves the storage."""
    if torch.accelerator.device_count() < TP:
        pytest.skip(f"needs {TP} GPUs")
    pytest.importorskip("flydsl")
    if row_skip and not M.w2_rows_ready():
        pytest.skip("needs amd_kernels with w2 rows")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    (tmp_path / "config.json").write_text(json.dumps(M.CONFIG))
    g = torch.Generator().manual_seed(0)
    vocab = M.CONFIG["vocab_size"]
    batches = [
        [torch.randint(3, vocab, (12,), generator=g).tolist()],
        [
            torch.randint(3, vocab, (n,), generator=g).tolist()
            for n in torch.randint(100, 600, (8,), generator=g).tolist()
        ],
    ]
    on, moved_on = [], []
    if not row_skip:
        on, moved_on, _ = _decode(vllm_runner, tmp_path, True, batches, ep)
    off, moved_off, _ = _decode(vllm_runner, tmp_path, False, batches, ep)
    ring, moved_ring = [], []
    if ep:
        # the ring placement (one pool for the launch and the moe_experts
        # route, its step counter and table half set in the captured graphs)
        ring, moved_ring, copied = _decode(
            vllm_runner, tmp_path, True, batches, ep, ring=8, row_skip=row_skip
        )
        # the ring moved work: some rank ran picks on its copies
        assert any(c for c in copied), copied

    # every rank built the launch for the captured decode widths and ran it at
    # each decode step of each batch (the epoch moves once a step, in the graph)
    assert all(m is None for ranks in moved_off for m in ranks), moved_off
    for ranks in moved_on + moved_ring:
        for widths, delta in ranks:
            assert widths == [1, 2, 8], widths
            assert delta >= STEPS - 1, delta

    # vLLM is not batch invariant, and the launch runs the routed experts on
    # MXFP8 activations where vLLM's run them on bf16 ones: greedy tokens part
    # at near-ties, run to run, so the decodes are compared by their top
    # tokens' logprobs where they saw the same tokens, not token by token.
    for name, decodes in (("mono", on), ("ring", ring)):
        if not decodes:
            continue
        diffs, overlaps = [], []
        for a, b in zip(off, decodes, strict=True):
            d, o = _agreement(a, b)
            diffs += d
            overlaps += o
        dlogp, share = statistics.median(diffs), statistics.mean(overlaps)
        assert dlogp <= MAX_MEDIAN_DLOGP and share >= MIN_TOP_OVERLAP, (
            name,
            dlogp,
            share,
        )
