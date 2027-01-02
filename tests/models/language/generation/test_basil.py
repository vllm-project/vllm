# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Basil block diffusion: block-causal prompts, the stepwise, lossless and
entropy-bounded samplers, and generation with the released weights."""

import numpy as np
import pytest
import torch
from torch import nn

from vllm import SamplingParams
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.models.basil import (
    BasilBackbone,
    BasilDecodeStates,
    BasilNoise,
    BasilSampler,
    block_ranges,
)
from vllm.model_executor.models.config import BasilDiffusionOptions
from vllm.platforms import current_platform
from vllm.transformers_utils.configs import BasilConfig
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import build_doc_range_segments

MODEL = "Rhine-AI/basil-1b"

pytestmark = pytest.mark.core_model


def test_prompt_blocks_end_where_the_prompt_ends():
    """A 70-token prompt is prefilled as blocks [0, 6), [6, 38), [38, 70),
    each attending to itself and all earlier tokens, beside a decoding canvas
    that attends bidirectionally to itself and its context."""
    ranges = block_ranges(np.array([70, 40]), np.array([True, False]), 32, 1024)
    qsl = torch.tensor([0, 70, 102], dtype=torch.int32)
    seq_lens = torch.tensor([70, 72], dtype=torch.int32)
    seg = build_doc_range_segments(
        CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
            seq_lens=seq_lens,
            num_reqs=2,
            num_actual_tokens=102,
            max_query_len=70,
            max_seq_len=72,
            block_table_tensor=torch.arange(2, dtype=torch.int32)[:, None],
            slot_mapping=torch.empty(0, dtype=torch.int64),
            seq_lens_cpu_upper_bound=seq_lens,
            mm_req_doc_ranges=ranges,
        )
    )
    assert seg is not None
    assert seg.query_start_loc.tolist() == [0, 6, 38, 70, 102]
    assert seg.seq_lens.tolist() == [6, 38, 70, 72]
    assert seg.block_table_tensor[:, 0].tolist() == [0, 0, 0, 1]
    assert seg.causal is False
    # A prompt of at most one block attends like a canvas: no ranges needed.
    assert block_ranges(np.array([32, 40]), np.array([True, False]), 32, 1024) is None


@pytest.fixture
def eager_sampler():
    """Test the sampler apart from Inductor; generation covers compilation."""
    with torch.compiler.set_stance("force_eager"):
        yield


def canvas_noise(states, slots, width, dim):
    """The loop noise of a pass over the slots' `width`-token canvases."""
    n = len(slots) * width
    rows, noise = torch.arange(n), torch.zeros(n, dim)
    states.add_canvas_inputs(
        rows,
        torch.as_tensor(slots).repeat_interleave(width),
        rows % width,
        torch.zeros(n, dim),
        torch.zeros(n),
        torch.zeros(n, dtype=torch.int64),
        noise,
    )
    return noise


@pytest.mark.parametrize(
    "num_logits,max_tokens",
    [(4, 60), (3, 60), (4, 3)],
    ids=["full", "cut_by_max_model_len", "cut_by_max_tokens"],
)
def test_stepwise_sampler_freezes_one_token_per_pass(
    eager_sampler, num_logits, max_tokens
):
    """Each denoising pass freezes the open position whose top token is most
    likely, keeping noise elsewhere and handing its latent to the next pass;
    the clean pass, drawing the loop noise a prefill of the block would after
    preemption, then emits the block and the next block starts as noise. As in
    the reference, the request's last block holds pads past max_tokens."""
    cl, dim, valid = 4, 8, min(num_logits, max_tokens)
    config = BasilConfig(vocab_size=16, dim=dim, block_size=cl)
    states = BasilDecodeStates(2, config, 1, 64, torch.float32, torch.device("cpu"))
    states.noise.add_request(1, 0, [1, 1, 1, 5], 0)
    states.end_np[1] = 4 + max_tokens
    draft_tokens = torch.zeros(2, cl, dtype=torch.int64)
    sigmas = []

    def compute_logits(latents, sigma):
        # Position j predicts token 10 + j, more confidently for larger j.
        sigmas.append(sigma[0].item())
        rows = torch.arange(latents.shape[0])
        logits = torch.zeros(latents.shape[0], 16)
        logits[rows, 10 + rows % cl] = 1.0 + rows % cl
        return logits

    norm = nn.LayerNorm(dim, bias=False)
    sampler = BasilSampler(compute_logits, norm, states, draft_tokens)
    # The request in slot 1 is prefilled alone, then decodes in row 0 while
    # slot 0 is prefilled in row 1.
    states.noise.add_seeds(np.array([1]))
    sampler.step(torch.empty(0, dim), np.array([1]), np.array([0]))
    noise = states.canvas[1].clone()
    assert torch.equal(draft_tokens[1], noise)
    assert noise[max_tokens:].eq(config.pad_token_id).all()
    latents = torch.randn(num_logits, dim)
    expected = noise.clone()
    for k in range(valid):
        slots = np.array([1, 0])
        states.noise.add_seeds(slots)
        sampled, num_sampled = sampler.step(latents, slots, np.array([num_logits, 0]))
        assert num_sampled.tolist() == [0, 0]
        expected[valid - 1 - k] = 10 + valid - 1 - k
        assert torch.equal(states.canvas[1], expected)
        assert torch.equal(draft_tokens[1], expected)
        latent_kept = k < valid - 1
        kept = states.loophole[1, :num_logits]
        assert torch.allclose(kept, norm(latents) * latent_kept)
    clean = states.noise.clean_noise(
        torch.tensor([1] * valid), cl + torch.arange(valid)
    )
    assert torch.equal(canvas_noise(states, [1], valid, dim), clean)
    sampled, num_sampled = sampler.step(latents, np.array([1]), np.array([num_logits]))
    assert num_sampled.tolist() == [valid]
    assert sampled[0, :valid].tolist() == list(range(10, 10 + valid))
    assert sigmas == [*states.sigma_table[:valid].tolist(), 0.0]
    assert not states.frozen[1].any()
    assert not states.loophole[1].any()
    assert torch.equal(draft_tokens[1], states.canvas[1])


def test_large_batches_project_few_rows_at_once(eager_sampler):
    """A pass over many requests projects at most 2048 rows to the vocabulary
    at once, whose logits fit beside a KV cache that fills the GPU, and
    advances each request as it does alone."""
    cl, dim, num_reqs = 32, 16, 129
    config = BasilConfig(vocab_size=dim, dim=dim, block_size=cl)
    latents = torch.randn(num_reqs, cl, dim, generator=torch.Generator().manual_seed(0))
    num_rows = []

    def compute_logits(latents, sigma):
        num_rows.append(latents.shape[0])
        return latents + sigma[:, None]

    def decode(batches):
        states = BasilDecodeStates(
            num_reqs, config, 1, 64, torch.float32, torch.device("cpu")
        )
        draft_tokens = torch.zeros(num_reqs, cl, dtype=torch.int64)
        norm = nn.LayerNorm(dim, bias=False)
        sampler = BasilSampler(compute_logits, norm, states, draft_tokens)
        slots = np.arange(num_reqs)
        for slot in slots:
            states.noise.add_request(slot, int(slot), [int(slot)], 0)
        states.noise.add_seeds(slots)
        sampler.step(torch.empty(0, dim), slots, np.zeros(num_reqs))
        for _ in range(2):
            for batch in batches:
                sampler.step(
                    latents[batch].flatten(0, 1), batch, np.full(len(batch), cl)
                )
        return draft_tokens, states.loophole

    tokens, loophole = decode([np.arange(num_reqs)])
    assert sum(num_rows) == 2 * num_reqs * cl
    assert max(num_rows) <= 2048
    alone_tokens, alone_loophole = decode(np.arange(num_reqs)[:, None])
    assert torch.equal(tokens, alone_tokens)
    assert torch.equal(loophole, alone_loophole)


def test_seeded_noise_follows_the_request_not_the_batch(eager_sampler):
    """A request's starting tokens and loop noise come from its seed and
    prompt, whatever slot it takes and whatever else decodes beside it;
    another prompt or no seed draws other noise."""
    cl, dim = 4, 8
    config = BasilConfig(vocab_size=1000, dim=dim, block_size=cl)

    def first_pass(requests):
        states = BasilDecodeStates(4, config, 1, 64, torch.float32, torch.device("cpu"))
        draft_tokens = torch.zeros(4, cl, dtype=torch.int64)
        sampler = BasilSampler(None, None, states, draft_tokens)
        for slot, (seed, prompt) in requests.items():
            states.noise.add_request(slot, seed, prompt, 0)
        slots = np.array(list(requests))
        states.noise.add_seeds(slots)
        sampler.step(torch.empty(0, dim), slots, np.zeros(len(slots)))
        noise = canvas_noise(states, slots, cl, dim).view(len(slots), cl, dim)
        return {s: (draft_tokens[s].clone(), noise[i]) for i, s in enumerate(slots)}

    (alone,) = first_pass({0: (7, [1, 2, 3])}).values()
    batched = first_pass({0: (7, [9]), 1: (None, [1, 2, 3]), 2: (7, [1, 2, 3])})
    assert torch.equal(batched[2][0], alone[0])
    assert torch.equal(batched[2][1], alone[1])
    for other in (batched[0], batched[1]):
        assert not torch.equal(other[0], alone[0])
        assert not torch.equal(other[1], alone[1])


def test_seeds_draw_the_reference_noise(eager_sampler):
    """A seed draws what it draws in Basil's reference engine. Expected values:
    its `derive_block_seed` for this padded prompt in cuRAND's Philox generator,
    which a CUDA `torch.Generator` runs."""
    config = BasilConfig()
    noise = BasilNoise(1, config, 33, 128, torch.float32, torch.device("cpu"))
    prompt = BasilDiffusionOptions().prompt_pads(70, config) + list(range(100, 170))
    noise.add_request(0, 42, prompt, 0)
    noise.add_seeds(np.array([0]))
    start = noise.start_tokens(torch.tensor([0]), torch.tensor([3]))[0, :6]
    assert start.tolist() == [20212, 33523, 59905, 18076, 64626, 21062]
    # Denoising step 17 and the clean pass of block 3, and prompt block 1's.
    block = torch.tensor([3, 3, 3, 3, 1, 1])
    step = torch.tensor([17, 17, 32, 32, 32, 32])
    pos = torch.tensor([0, 31] * 3)
    rows = noise.loop_noise(torch.zeros_like(pos), block, step, pos)
    corners = torch.cat([rows[::2, :2], rows[1::2, -2:]], dim=1) * config.dim**0.5
    expected = [
        [0.74140263, 0.27730560, 1.34688151, 0.62373459],
        [0.92921698, -1.13529086, -0.81497216, -1.73024893],
        [-0.58170599, -0.91292888, 0.19258998, 0.79214960],
    ]
    torch.testing.assert_close(corners, torch.tensor(expected))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Compares CUDA's generator")
def test_noise_matches_a_cuda_generator():
    """The compiled noise of a batch of blocks is what the reference draws from
    one CUDA `torch.Generator` per block, up to a rare last-bit rounding."""
    cuda, config = torch.device("cuda"), BasilConfig()
    cl, dim, num_blocks = config.block_size, config.dim, 64
    noise = BasilNoise(1, config, 33, num_blocks * cl, torch.bfloat16, cuda)
    noise.seeds.random_(0, 2**63 - 1)
    pos = torch.arange(num_blocks * cl, device=cuda)
    rows = noise.clean_noise(torch.zeros_like(pos), pos).view(num_blocks, cl, dim)
    blocks = torch.arange(num_blocks, device=cuda)
    start = noise.start_tokens(torch.zeros_like(blocks), blocks)
    generator = torch.Generator(cuda)
    for block in range(num_blocks):
        generator.manual_seed(int(noise.seeds[0, block, -1]))
        expected = torch.randint(
            0, config.vocab_size, (1, cl), generator=generator, device=cuda
        )
        assert torch.equal(start[block], expected[0])
        generator.manual_seed(int(noise.seeds[0, block, cl]))
        expected = torch.empty_like(rows[block]).normal_(
            0, dim**-0.5, generator=generator
        )
        assert (rows[block] != expected).float().mean() < 1e-3
        # One bf16 step, and float32 rounding of the angle where its sine is near 0.
        torch.testing.assert_close(rows[block], expected, rtol=2**-7, atol=2**-24)


@pytest.mark.parametrize("num_canvases,entropy_bound", [(1, None), (8, None), (1, 0.3)])
def test_seeds_are_ready_for_the_fastest_decode(
    eager_sampler, num_canvases, entropy_bound
):
    """A block's seeds are on the device before a pass reads them, even when
    every guess is right or every position confident and blocks finish in as
    few passes as they can."""
    config = BasilConfig(vocab_size=64, dim=8)
    cl, width = config.block_size, num_canvases * config.block_size
    cpu = torch.device("cpu")
    states = BasilDecodeStates(
        1, config, num_canvases, 256, torch.float32, cpu, entropy_bound
    )
    draft_tokens = torch.zeros(1, width, dtype=torch.int64)
    logits = torch.diag(8 + 0.2 * torch.arange(64))[:cl].repeat(num_canvases, 1)
    norm = nn.LayerNorm(8, bias=False)
    sampler = BasilSampler(lambda *_: logits, norm, states, draft_tokens)
    states.noise.add_request(0, 0, [5] * cl, 0)
    slot, num_passes = np.array([0]), 0
    states.noise.add_seeds(slot)
    sampler.step(torch.empty(0, 8), slot, np.array([0]))
    while states.block[0] < 6:
        assert states.noise.seeds[0, states.block[0]].all()
        states.noise.add_seeds(slot)
        sampler.step(torch.zeros(width, 8), slot, np.array([width]))
        num_passes += 1
    assert num_passes == 5 * states.noise.min_passes


@pytest.mark.parametrize(
    "num_logits,max_tokens",
    [(64, 60), (64, 5), (8, 60), (5, 60)],
    ids=["full", "cut_by_max_tokens", "one_canvas", "cut_canvas"],
)
def test_lossless_sampler_matches_stepwise(eager_sampler, num_logits, max_tokens):
    """Lossless decoding keeps a guess only when the canvas holding the
    guesses before it picks it, and draws each canvas the loop noise of the
    stepwise pass that fixed as many positions, so with a model that reads
    only each canvas, its noise level and its loop noise it emits the
    stepwise blocks in fewer passes. Near max_model_len, where a pass fits
    one canvas or less, it guesses nothing."""
    cl, vocab, num_reqs = 8, 16, 3
    gen = torch.Generator().manual_seed(0)
    base = 3 * torch.randn(cl, vocab, generator=gen)
    sigma_bias = torch.randn(vocab, generator=gen)

    def model(canvas):
        noise = torch.Generator().manual_seed(hash(tuple(canvas.tolist())))
        return base + torch.randn(cl, vocab, generator=noise)

    def compute_logits(latents, sigma):
        return latents + sigma[:, None] * sigma_bias

    def decode(num_canvases, num_logits):
        config = BasilConfig(vocab_size=vocab, dim=vocab, block_size=cl)
        cpu = torch.device("cpu")
        states = BasilDecodeStates(
            num_reqs, config, num_canvases, 64, torch.float32, cpu
        )
        width = num_canvases * cl
        draft_tokens = torch.zeros(num_reqs, width, dtype=torch.int64)
        norm = nn.LayerNorm(vocab, bias=False)
        sampler = BasilSampler(compute_logits, norm, states, draft_tokens)
        for slot in range(num_reqs):
            states.noise.add_request(slot, slot, [slot], 0)
            states.end_np[slot] = max_tokens
        states.noise.add_seeds(np.arange(num_reqs))
        sampler.step(torch.empty(0, vocab), np.arange(num_reqs), np.zeros(num_reqs))
        blocks: dict[int, list[int]] = {}
        num_passes = 0
        while len(blocks) < num_reqs:
            slots = np.array([s for s in range(num_reqs) if s not in blocks])
            states.noise.add_seeds(slots)
            canvases = draft_tokens[slots].view(len(slots), num_canvases, cl)
            latents = torch.cat(
                [torch.cat([model(c) for c in cs])[:num_logits] for cs in canvases]
            )
            # Large enough that the loop noise changes picks.
            latents += 4 * canvas_noise(states, slots, num_logits, vocab)
            sampled, num_sampled = sampler.step(
                latents, slots, np.full(len(slots), num_logits)
            )
            num_passes += 1
            for i, slot in enumerate(slots.tolist()):
                if num_sampled[i]:
                    blocks[slot] = sampled[i, : num_sampled[i]].tolist()
        return blocks, num_passes

    stepwise, stepwise_passes = decode(1, min(num_logits, cl))
    lossless, lossless_passes = decode(8, num_logits)
    assert lossless == stepwise
    block_len = min(num_logits, cl, max_tokens)
    assert all(len(block) == block_len for block in stepwise.values())
    if num_logits == 8 * cl:
        assert lossless_passes < stepwise_passes
    else:
        assert lossless_passes == stepwise_passes


def test_entropy_bound_freezes_confident_positions(eager_sampler):
    """Each pass freezes its most likely open position and, among the eight most
    likely, every other whose entropy is within the bound, as the reference's
    eb_t030 does; the next pass runs at the noise level of what is frozen."""
    cl = 12
    config = BasilConfig(vocab_size=2, dim=2, block_size=cl)
    states = BasilDecodeStates(
        1, config, 1, 64, torch.float32, torch.device("cpu"), 0.3
    )
    # Two-token entropies: 0.325 at 0.90, 0.279 at 0.92, at most 0.11 at 0.98.
    prob = torch.tensor(
        [0.6, 0.999, 0.90, 0.998, 0.997, 0.92, 0.996, 0.995, 0.994, 0.99, 0.98, 0.985]
    )
    logits = torch.stack([(1 - prob).log(), prob.log()], dim=1)
    norm = nn.LayerNorm(2, bias=False)
    draft_tokens = torch.zeros(1, cl, dtype=torch.int64)
    sampler = BasilSampler(lambda *_: logits, norm, states, draft_tokens)
    states.noise.add_request(0, 0, [0] * cl, 0)
    slot = np.array([0])
    states.noise.add_seeds(slot)
    sampler.step(torch.empty(0, 2), slot, np.array([0]))
    frozen: list[int] = []
    for newly_frozen in ([1, 3, 4, 6, 7, 8, 9, 11], [5, 10], [2], [0]):
        assert states.canvas_step[0].item() == len(frozen)
        _, num_sampled = sampler.step(torch.zeros(cl, 2), slot, np.array([cl]))
        frozen += newly_frozen
        assert states.frozen[0].nonzero().flatten().tolist() == sorted(frozen)
        assert num_sampled.tolist() == [0]
    sampled, num_sampled = sampler.step(torch.zeros(cl, 2), slot, np.array([cl]))
    assert num_sampled.tolist() == [cl] and sampled[0].tolist() == [1] * cl


@pytest.mark.parametrize(
    "mode,backend,max_num_seqs",
    [
        ("stepwise", "TRITON_ATTN", None),
        ("eb_t030", "TRITON_ATTN", None),
        ("lossless", None, None),
        ("lossless", "FLASH_ATTN", 8),
        ("lossless", "FLASHINFER", 16),
    ],
)
def test_lossless_mode_config(mode, backend, max_num_seqs):
    """Lossless runs eight 32-token canvases per pass on TRITON_ATTN, whatever
    backend was asked for, and runs at most the requests whose canvases fit in
    one step: fewer by default, an error if more were asked for. The one-canvas
    modes also compile for exactly one request's pass."""
    from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
    from vllm.config.attention import AttentionConfig
    from vllm.config.diffusion import DiffusionConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    scheduler_kwargs = {"max_num_batched_tokens": 2048}
    if max_num_seqs is not None:
        scheduler_kwargs["max_num_seqs"] = max_num_seqs

    def make() -> VllmConfig:
        return VllmConfig(
            model_config=ModelConfig(MODEL, max_model_len=1024),
            attention_config=AttentionConfig(
                backend=backend and AttentionBackendEnum[backend]
            ),
            diffusion_config=DiffusionConfig(model_options={"mode": mode}),
            scheduler_config=SchedulerConfig.default_factory(**scheduler_kwargs),
        )

    width = 32 * (8 if mode == "lossless" else 1)
    if max_num_seqs is not None and max_num_seqs > 2048 // width:
        with pytest.raises(ValueError, match="needs --max-num-batched-tokens 4096"):
            make()
        return
    config = make()
    assert config.diffusion_config.canvas_length == width
    options = config.diffusion_config.model_options
    assert isinstance(options, BasilDiffusionOptions) and options.mode == mode
    assert config.attention_config.backend == AttentionBackendEnum.TRITON_ATTN
    assert config.scheduler_config.max_num_seqs == (max_num_seqs or 2048 // width)
    compile_sizes = config.compilation_config.compile_sizes or []
    assert compile_sizes == ([] if mode == "lossless" else [32])


@pytest.mark.parametrize(
    "mode,compilation,covered",
    [
        ("stepwise", {}, True),
        ("eb_t030", {}, True),
        ("lossless", {}, False),
        ("stepwise", {"max_cudagraph_capture_size": 256}, False),
    ],
)
def test_cuda_graphs_cover_64_requests(mode, compilation, covered):
    """The one-canvas modes capture decode graphs for batches of at least 64
    requests (SM100 GPUs default to more), unless the user sized the graphs."""
    from vllm.config import CompilationConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.config.diffusion import DiffusionConfig

    config = VllmConfig(
        model_config=ModelConfig(MODEL, max_model_len=1024),
        diffusion_config=DiffusionConfig(model_options={"mode": mode}),
        scheduler_config=SchedulerConfig.default_factory(max_num_batched_tokens=4096),
        compilation_config=CompilationConfig(**compilation),
    )
    max_requests = config.compilation_config.max_decode_cudagraph_capture_requests
    assert (max_requests or 0) >= 64 if covered else max_requests != 64


def _preprocess(prompt_token_ids, **params):
    """A request as the engine prepares it, whichever frontend sent it."""
    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.core import EngineCore

    core = object.__new__(EngineCore)
    core.vllm_config = VllmConfig(model_config=ModelConfig(MODEL, max_model_len=1000))
    core.mm_receiver_cache = None
    core.request_block_hasher = None
    core.prefix_hash_config = None
    request = EngineCoreRequest(
        request_id="0",
        prompt_token_ids=prompt_token_ids,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8, **params),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    return core.preprocess_add_request(request)[0]


@pytest.mark.parametrize("from_wire", [False, True])
@pytest.mark.parametrize(
    "prompt_len,padded_len", [(1, 32), (32, 32), (70, 96), (995, None)]
)
def test_prompts_are_padded_to_whole_blocks(prompt_len, padded_len, from_wire):
    """Prompts are served left-padded to whole blocks, as Basil was trained,
    without changing the caller's; one that then leaves no room is rejected."""
    token_ids = list(range(100, 100 + prompt_len))
    prompt = np.array(token_ids, dtype=np.int32) if from_wire else token_ids.copy()
    if padded_len is None:
        with pytest.raises(VLLMValidationError, match="1024 tokens"):
            _preprocess(prompt)
        return
    request = _preprocess(prompt)
    assert request.prompt_token_ids == [1] * (padded_len - prompt_len) + token_ids
    assert request.num_prompt_tokens == padded_len
    assert list(prompt) == token_ids


def test_engine_rejects_unsupported_options():
    """The Rust frontend does not run the Python frontend's checks."""
    with pytest.raises(VLLMValidationError, match="does not support logprobs"):
        _preprocess([5], logprobs=1)


@pytest.mark.parametrize(
    "name,value",
    [("causal_x0", True), ("causal_xt", True), ("align_prompt_to_block", False)],
)
def test_unsupported_checkpoints_are_rejected(name, value):
    """Basil's pretraining checkpoints may use another attention mask or prompt
    layout, which would be served with silently wrong outputs."""
    from vllm.config import ModelConfig, VllmConfig

    config = VllmConfig(
        model_config=ModelConfig(MODEL, max_model_len=1024, hf_overrides={name: value})
    )
    with pytest.raises(ValueError, match=f"Basil needs {name}="):
        BasilBackbone(vllm_config=config)


def test_prompt_embeds_are_rejected():
    """Basil prefills from token ids and hashes them into its noise seed, so
    a server that took prompt embeds would crash on the first one."""
    from vllm.config import ModelConfig, VllmConfig

    with pytest.raises(ValueError, match="does not support prompt embeds"):
        VllmConfig(
            model_config=ModelConfig(
                MODEL, max_model_len=1024, enable_prompt_embeds=True
            )
        )


@pytest.mark.parametrize(
    "backend,fa_version",
    [
        (None, None),
        (None, 3),
        ("TRITON_ATTN", None),
        ("FLASH_ATTN", None),
        ("FLASH_ATTN", 3),
        ("FLASHINFER", None),
        ("FLEX_ATTENTION", None),
    ],
)
def test_attention_backend_choice(backend, fa_version):
    """FA4 by default where available, else Triton; FlashAttention runs FA4 and
    FlashInfer its TRTLLM-Gen context kernel, the kernels with block-causal
    prompt segments."""
    from vllm.config import ModelConfig, VllmConfig
    from vllm.config.attention import AttentionConfig
    from vllm.utils.flashinfer import has_flashinfer, supports_trtllm_attention
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    attention = AttentionConfig(
        backend=backend and AttentionBackendEnum[backend],
        flash_attn_version=fa_version,
    )

    def make() -> VllmConfig:
        return VllmConfig(
            model_config=ModelConfig(MODEL, max_model_len=1024),
            attention_config=attention,
        )

    if backend is None:
        fa4 = fa_version is None and is_fa_version_supported(4)
        backend = "FLASH_ATTN" if fa4 else "TRITON_ATTN"
    if backend == "FLASH_ATTN" and fa_version == 3:
        error = "requires FA4"
    elif backend == "FLASHINFER" and not (
        has_flashinfer() and supports_trtllm_attention(is_prefill=True)
    ):
        error = "requires the TRTLLM-Gen context kernel"
    elif backend == "FLEX_ATTENTION":
        error = "not FLEX_ATTENTION"
    else:
        attention = make().attention_config
        assert attention.backend == AttentionBackendEnum[backend]
        assert attention.flash_attn_version == (
            4 if backend == "FLASH_ATTN" else fa_version
        )
        assert attention.use_trtllm_attention is (backend == "FLASHINFER" or None)
        return
    with pytest.raises(ValueError, match=error):
        make()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Basil runs on CUDA")
@pytest.mark.parametrize(
    "backend,mode",
    [
        ("TRITON_ATTN", "stepwise"),
        ("FLASH_ATTN", "stepwise"),
        ("FLASHINFER", "stepwise"),
        ("TRITON_ATTN", "lossless"),
        ("TRITON_ATTN", "eb_t030"),
    ],
)
def test_generation(vllm_runner, monkeypatch, backend, mode):
    """Answers come through the diffusion runtime on each attention backend
    and in each mode, from a prompt within one block and one spanning
    several; a seeded request gives the same answer again, and logprob
    requests are rejected."""
    from vllm.utils.flashinfer import has_flashinfer, supports_trtllm_attention
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported

    if backend == "FLASH_ATTN" and not is_fa_version_supported(4):
        pytest.skip("FA4 is not available on this GPU")
    if backend == "FLASHINFER" and not (
        has_flashinfer() and supports_trtllm_attention(is_prefill=True)
    ):
        pytest.skip("TRTLLM-Gen attention is not available on this GPU")
    # In-process engine: earlier tests here may have initialized CUDA.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    questions = {
        "What is 7 times 8? Answer with just the number.": "56",
        "Here is a list of fruits: apple, banana, cherry, grape, mango, "
        "orange, pear and plum. Which fruit in the list starts with the "
        "letter c? Answer with one word.": "cherry",
    }
    with vllm_runner(
        MODEL,
        max_model_len=1024,
        max_num_seqs=4,
        attention_backend=backend,
        diffusion_config={"model_options": {"mode": mode}},
    ) as vllm_model:
        llm = vllm_model.llm
        outputs = llm.chat(
            [[{"role": "user", "content": q}] for q in questions],
            SamplingParams(temperature=0, max_tokens=64),
            chat_template_kwargs={"enable_thinking": False},
        )
        for answer, output in zip(questions.values(), outputs):
            assert answer in output.outputs[0].text.lower(), output.outputs[0].text
        seeded = SamplingParams(temperature=0, max_tokens=64, seed=0)
        first, again = (llm.generate("Once upon a time", seeded) for _ in range(2))
        assert first[0].outputs[0].text == again[0].outputs[0].text
        with pytest.raises(VLLMValidationError, match="Basil does not support"):
            llm.generate("Hello", SamplingParams(logprobs=1))
