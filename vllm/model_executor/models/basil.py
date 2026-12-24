# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Basil: a uniform-state block-diffusion LM.

A DiT backbone conditioned on the noise level, whose middle layers loop from a
fresh noise state. Each 32-token block starts as uniform noise and is decoded
over denoising passes that each freeze one token or more, every pass feeding
its latent into the next.
"""

import hashlib
import math
from collections import OrderedDict
from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.config import BasilDiffusionOptions
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.penalties import use_penalty
from vllm.v1.worker.gpu.states import RequestState

from .utils import AutoWeightsLoader, WeightsMapper, maybe_prefix

logger = init_logger(__name__)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


class BasilMLP(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.fc1 = ColumnParallelLinear(
            dim, hidden_dim, quant_config=quant_config, prefix=f"{prefix}.fc1"
        )
        self.act = get_act_fn("gelu_pytorch_tanh")
        self.fc2 = RowParallelLinear(
            hidden_dim, dim, quant_config=quant_config, prefix=f"{prefix}.fc2"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.fc1(x)
        x, _ = self.fc2(self.act(x))
        return x


class BasilBlock(nn.Module):
    def __init__(
        self,
        config: Any,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        dim = config.dim
        tp_size = get_tensor_model_parallel_world_size()
        self.q_size = config.n_heads // tp_size * config.head_dim
        self.norm1 = nn.LayerNorm(dim, bias=False)
        self.attn_qkv = QKVParallelLinear(
            dim,
            config.head_dim,
            config.n_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.attn_qkv",
        )
        self.attn_out = RowParallelLinear(
            dim,
            dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.attn_out",
        )
        self.norm2 = nn.LayerNorm(dim, bias=False)
        self.mlp = BasilMLP(
            dim, config.intermediate_size, quant_config, prefix=f"{prefix}.mlp"
        )
        self.adaLN_modulation = nn.Linear(config.cond_dim, 6 * dim)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb: nn.Module,
        attn: Attention,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        qkv, _ = self.attn_qkv(_modulate(self.norm1(x), shift_msa, scale_msa))
        q, k, v = qkv.split(self.q_size, dim=-1)
        q, k = rotary_emb(positions, q, k)
        out, _ = self.attn_out(attn(q, k, v))
        x = x + gate_msa * out
        return x + gate_mlp * self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp))


class BasilTimestepEmbedder(nn.Module):
    """Sinusoidal features of the noise level, cos first, through an MLP."""

    def __init__(self, cond_dim: int, num_freqs: int = 128) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            OrderedDict(
                fc1=nn.Linear(2 * num_freqs, cond_dim),
                act=nn.SiLU(),
                fc2=nn.Linear(cond_dim, cond_dim),
            )
        )
        freqs = torch.arange(num_freqs, dtype=torch.float32) / num_freqs
        self.register_buffer(
            "freqs", torch.exp(-math.log(10000) * freqs), persistent=False
        )

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        args = sigma[:, None] * self.freqs
        features = torch.cat([args.cos(), args.sin()], dim=-1)
        return self.mlp(features.to(self.mlp.fc1.weight.dtype))


class BasilFinalNorm(nn.Module):
    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, bias=False)
        self.adaLN_modulation = nn.Linear(cond_dim, 2 * dim)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return _modulate(self.norm_final(x), shift, scale)


class BasilDiagonalWrite(nn.Module):
    """Gated per-channel write of the prelude state into the looped stream."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.log_rate = nn.Parameter(torch.empty(dim))
        self.gate = nn.Parameter(torch.empty(dim))

    def forward(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        delta = F.softplus(self.gate)
        return torch.exp(-delta * self.log_rate.exp()) * z + delta * self.proj(v)


@support_torch_compile
class BasilBackbone(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        loop = config.loop_layers
        supported = {
            "loophole": True,
            "loop_state_init": "noise",
            "loop_input_injection": "prelude",
            "loop_iter_conditioning": False,
            "causal_x0": False,
            "causal_xt": False,
            "align_prompt_to_block": True,
        }
        for name, value in supported.items():
            if (actual := getattr(config, name, value)) != value:
                raise ValueError(f"Basil needs {name}={value!r}, not {actual!r}.")
        if not loop:
            raise ValueError("Basil needs loop_layers.")
        self.loop_start = loop[0]
        self.schedule = [
            *range(loop[0]),
            *list(range(loop[0], loop[-1] + 1)) * config.loop_inference_loops,
            *range(loop[-1] + 1, config.n_layers),
        ]

        self.tok_embeddings = VocabParallelEmbedding(
            config.vocab_size, config.dim, prefix=f"{prefix}.tok_embeddings"
        )
        self.sigma_map = BasilTimestepEmbedder(config.cond_dim)
        self.rotary_emb = get_rope(
            config.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
        )
        self.layers = nn.ModuleList(
            BasilBlock(config, quant_config, prefix=f"{prefix}.layers.{i}")
            for i in range(config.n_layers)
        )
        # A looped layer has one KV cache per loop.
        num_heads = config.n_heads // get_tensor_model_parallel_world_size()
        self.attn = nn.ModuleList(
            Attention(
                num_heads,
                config.head_dim,
                config.head_dim**-0.5,
                cache_config=vllm_config.cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.attn.{i}",
            )
            for i in range(len(self.schedule))
        )
        assert vllm_config.diffusion_config is not None
        width = vllm_config.diffusion_config.canvas_length
        canvas = torch.arange(width) // config.block_size
        qq_bias = torch.zeros(width, width, dtype=torch.float32).masked_fill(
            canvas[:, None] != canvas, float("-inf")
        )
        for attn in self.attn:
            attn.doc_range_segments = True
            if width > config.block_size:
                attn.qq_bias = qq_bias
        self.loop_write = BasilDiagonalWrite(config.dim)
        self.loophole_norm = nn.LayerNorm(config.dim, bias=False)
        self.norm = BasilFinalNorm(config.dim, config.cond_dim)
        self.output = ParallelLMHead(
            config.vocab_size,
            config.dim,
            quant_config=quant_config,
            prefix=f"{prefix}.output",
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.tok_embeddings(input_ids)

    def conditioning(self, sigma: torch.Tensor) -> torch.Tensor:
        return F.silu(self.sigma_map(sigma))

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        sigma: torch.Tensor,
        loop_noise: torch.Tensor,
    ) -> torch.Tensor:
        """Return the latent: the hidden state before the final norm."""
        x = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        c = self.conditioning(sigma)
        prelude = None
        for attn, i in zip(self.attn, self.schedule):
            if i == self.loop_start:
                if prelude is None:
                    prelude, x = x, loop_noise
                x = self.loop_write(x, prelude)
            x = self.layers[i](x, c, positions, self.rotary_emb, attn)
        return x


class BasilForBlockDiffusion(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            "tok_embeddings.embedding": "tok_embeddings.weight",
            "mlp.0.": "mlp.fc1.",
            "mlp.2.": "mlp.fc2.",
            "rotary_emb.inv_freq": None,
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self.backbone = BasilBackbone(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "backbone")
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    def get_model_state_cls(self) -> type[ModelState]:
        return BasilModelState

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.backbone.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        *,
        sigma: torch.Tensor,
        loop_noise: torch.Tensor,
    ) -> torch.Tensor:
        return self.backbone(input_ids, positions, inputs_embeds, sigma, loop_noise)

    def compute_logits(
        self, hidden_states: torch.Tensor, sigma: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Logits of latents at noise level `sigma`, clean (0) by default."""
        if sigma is None:
            sigma = hidden_states.new_zeros(hidden_states.shape[0], dtype=torch.float32)
        normed = self.backbone.norm(hidden_states, self.backbone.conditioning(sigma))
        return self.logits_processor(self.backbone.output, normed)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


_UINT32 = 0xFFFFFFFF
_CLEAN_KEY = 0x3C3C3C3C


def _philox(
    seed: torch.Tensor, index: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The two 32-bit words a CUDA `torch.Generator` seeded with `seed` draws for
    element `index` of a tensor: Philox4x32-10 with one counter per element."""
    k0, k1 = seed & _UINT32, seed >> 32
    c0, c1, c2, c3 = 0, 0, index, 0
    for _ in range(10):
        # The products wrap in int64, which keeps their 64 bits.
        p0, p1 = c0 * 0xD2511F53, c2 * 0xCD9E8D57
        c0, c1 = ((p1 >> 32) & _UINT32) ^ c1 ^ k0, p1 & _UINT32
        c2, c3 = ((p0 >> 32) & _UINT32) ^ c3 ^ k1, p0 & _UINT32
        k0, k1 = (k0 + 0x9E3779B9) & _UINT32, (k1 + 0xBB67AE85) & _UINT32
    return c0, c1


class BasilNoise:
    """The reference's noise, whatever the batch.

    Each block's starting tokens, clean pass and denoising steps (a canvas's
    number of fixed positions) draw from their own generator, seeded by a hash
    of the request's seed, a key and the prompt, which BasilDiffusionOptions
    pads to whole blocks. `min_passes` is the fewest passes that decode a block.
    """

    def __init__(
        self,
        max_num_reqs: int,
        config: Any,
        min_passes: int,
        max_model_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        cl = config.block_size
        self.block_size = cl
        # Stored: Inductor would fold a fresh arange into int32, too small for _philox.
        self.block_pos = torch.arange(cl, device=device)
        self.vocab_size = config.vocab_size
        self.dim = config.dim
        self.dtype = dtype
        self.min_passes = min_passes
        self.hash_inputs = [(b"", b"")] * max_num_reqs
        self.first_block = np.zeros(max_num_reqs, dtype=np.int64)
        self.num_passes = np.zeros(max_num_reqs, dtype=np.int64)
        self.num_seeded = np.zeros(max_num_reqs, dtype=np.int64)
        # Each block's seeds: its denoising steps, clean pass and starting tokens.
        # A request may start the block after its last.
        self.seeds = torch.zeros(
            max_num_reqs,
            max_model_len // cl + 2,
            cl + 2,
            dtype=torch.int64,
            device=device,
        )

    def add_request(
        self,
        slot: int,
        seed: int | None,
        prompt_token_ids: list[int],
        num_output_tokens: int,
    ) -> None:
        if seed is None:
            seed = int(np.random.randint(2**63 - 1, dtype=np.int64))
        self.hash_inputs[slot] = (
            (seed % 2**64).to_bytes(8, "little"),
            np.asarray(prompt_token_ids, dtype="<u4").tobytes(),
        )
        num_tokens = len(prompt_token_ids) + num_output_tokens
        self.first_block[slot] = num_tokens // self.block_size
        self.num_passes[slot] = self.num_seeded[slot] = 0

    def add_seeds(self, slots_np: np.ndarray) -> None:
        """Hash the seeds of every block the slots' next pass may read or start."""
        cl = self.block_size
        stops = (
            self.first_block[slots_np] + self.num_passes[slots_np] // self.min_passes
        )
        stops = np.minimum(stops + 2, self.seeds.shape[1])
        self.num_passes[slots_np] += 1
        new = stops > self.num_seeded[slots_np]
        entries = []
        for slot, stop in zip(slots_np[new].tolist(), stops[new].tolist()):
            seed, prompt = self.hash_inputs[slot]
            for block in range(self.num_seeded[slot], stop):
                keys = {cl: block ^ _CLEAN_KEY}
                if block >= self.first_block[slot]:
                    keys |= {step: (block << 12) | step for step in range(cl)}
                    keys[cl + 1] = block
                for column, key in keys.items():
                    h = hashlib.blake2b(seed + key.to_bytes(8, "little"), digest_size=8)
                    h.update(prompt)
                    value = int.from_bytes(h.digest(), "little") & (2**63 - 1)
                    entries.append((slot, block, column, value))
            self.num_seeded[slot] = stop
        if entries:
            slot, block, column, value = async_tensor_h2d(
                np.array(entries, dtype=np.int64).T, device=self.seeds.device
            )
            self.seeds[slot, block, column] = value

    def start_tokens(self, slots: torch.Tensor, block: torch.Tensor) -> torch.Tensor:
        """`torch.randint(vocab_size, (block_size,))` of the blocks' seeds."""
        x, _ = _philox(self.seeds[slots, block, -1, None], self.block_pos)
        return x % self.vocab_size

    def loop_noise(
        self,
        slots: torch.Tensor,
        block: torch.Tensor,
        step: torch.Tensor | int,
        pos: torch.Tensor,
    ) -> torch.Tensor:
        """Rows `pos` of `torch.normal(0, dim**-0.5, (block_size, dim))` of the
        blocks' seeds at denoising step `step`, or `block_size` for the clean
        pass, by cuRAND's Box-Muller transform."""
        seed = self.seeds[slots, block, step]
        index = pos[:, None] * self.dim + torch.arange(self.dim, device=pos.device)
        x, y = _philox(seed[:, None], index)
        u = x.float() * 2.0**-32 + 2.0**-33
        v = y.float() * (math.pi * 2.0**-31) + math.pi * 2.0**-32
        noise = (-2 * u.log()).sqrt() * v.sin()
        return (noise * self.dim**-0.5).to(self.dtype)

    @torch.compile(dynamic=True)
    def clean_noise(self, slots: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Loop noise of clean rows at `pos` in their sequences."""
        cl = self.block_size
        # Warmup rows may lie past max_model_len.
        block = (pos // cl).clamp_max(self.seeds.shape[1] - 1)
        return self.loop_noise(slots, block, cl, pos % cl)


class BasilDecodeStates:
    """Per-slot state of the block being decoded.

    A pass runs `num_canvases` copies of the block side by side, each with
    some of the slot's guesses at its next frozen positions filled in: canvas
    j fills the first j, and canvas guesses + 1 + j fills the first j and
    guess j + 1 in place of guess j. Stepwise decoding guesses nothing and
    runs one canvas; with an `entropy_bound` it also freezes, in each pass, the
    positions within the bound among the `MAX_FROZEN` most likely.
    """

    MAX_FROZEN = 8

    def __init__(
        self,
        max_num_reqs: int,
        config: Any,
        num_canvases: int,
        max_model_len: int,
        dtype: torch.dtype,
        device: torch.device,
        entropy_bound: float | None = None,
    ) -> None:
        cl = config.block_size
        k = num_canvases // 2
        assert num_canvases in (1, 2 * k) and k < cl
        self.entropy_bound = entropy_bound
        self.canvas_length = cl
        self.num_canvases = num_canvases
        self.num_guesses = k
        self.canvas = torch.zeros(max_num_reqs, cl, dtype=torch.int64, device=device)
        self.frozen = torch.zeros(max_num_reqs, cl, dtype=torch.bool, device=device)
        self.is_commit = torch.zeros(max_num_reqs, dtype=torch.bool, device=device)
        self.guess_pos = torch.zeros(max_num_reqs, k, dtype=torch.int64, device=device)
        self.guess_token = torch.zeros_like(self.guess_pos)
        self.num_guessed = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)
        self.canvas_step = torch.zeros(
            max_num_reqs, num_canvases, dtype=torch.int64, device=device
        )
        self.loophole = torch.zeros(
            max_num_reqs, cl, config.dim, dtype=dtype, device=device
        )
        # Step s denoises at t = 1 - s / cl; the reference feeds sigma as bf16.
        t = torch.linspace(1.0, 0.0, cl + 1, dtype=torch.float32, device=device)
        alpha = config.noise_eps + (1 - config.noise_eps) * (1 - t)
        self.sigma_table = (-alpha.log()).to(torch.bfloat16).float()
        self.sigma_table[cl] = 0.0
        self.block = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)
        # Where a request's output ends: its last block may not be a whole one.
        self.end_np = np.full(max_num_reqs, max_model_len, dtype=np.int64)
        self.end = torch.zeros_like(self.block)
        self.pad_token_id = config.pad_token_id
        # A block freezes at most `first` positions in its first pass, then at
        # most `most` in each, and ends with a clean pass.
        first, most = (1, k + 1) if entropy_bound is None else (self.MAX_FROZEN,) * 2
        min_passes = 2 + -(-(cl - first) // most)
        self.noise = BasilNoise(
            max_num_reqs, config, min_passes, max_model_len, dtype, device
        )
        guess = torch.arange(k, device=device)
        chain = torch.arange(k + 1, device=device)[:, None]
        swap = chain[: max(k - 1, 0)]
        self.fills = torch.cat([guess < chain, (guess < swap) | (guess == swap + 1)])

    def start_tokens(self, slots: torch.Tensor, block: torch.Tensor) -> torch.Tensor:
        """The blocks' first canvases: noise, then pads past the output's end."""
        pos = block[:, None] * self.canvas_length + self.noise.block_pos
        tokens = self.noise.start_tokens(slots, block)
        return tokens.masked_fill(pos >= self.end[slots, None], self.pad_token_id)

    def canvases(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The slots' canvases and the positions their guesses fill."""
        k = self.num_guesses
        made = torch.arange(k, device=slots.device) < self.num_guessed[slots, None]
        fills = self.fills & made[:, None]
        at = F.one_hot(self.guess_pos[slots], self.canvas_length).bool()
        at = fills[..., None] & at[:, None]
        token = (at * self.guess_token[slots, None, :, None]).sum(2)
        filled = at.any(2)
        return torch.where(filled, token, self.canvas[slots, None]), filled

    def publish(self, slots: torch.Tensor, draft_tokens: torch.Tensor) -> None:
        """Set the slots' next pass: its canvases, as draft tokens, and their
        noise levels, from how many positions each has fixed."""
        canvases, filled = self.canvases(slots)
        draft_tokens[slots, : self.num_canvases * self.canvas_length] = (
            canvases.flatten(1)
        )
        num_fixed = (self.frozen[slots, None] | filled).sum(-1)
        self.canvas_step[slots] = torch.where(
            self.is_commit[slots, None], self.canvas_length, num_fixed
        )

    @torch.compile(dynamic=True)
    def add_canvas_inputs(
        self,
        rows: torch.Tensor,
        slots: torch.Tensor,
        local_pos: torch.Tensor,
        embeds: torch.Tensor,
        sigma: torch.Tensor,
        positions: torch.Tensor,
        noise: torch.Tensor,
    ) -> None:
        """Feed each canvas row of a pass its slot's loophole latent, noise
        level and loop noise. Every canvas holds the block at the block's
        positions; only its KV slots differ."""
        cl = self.canvas_length
        canvas, pos = local_pos // cl, local_pos % cl
        embeds[rows] += self.loophole[slots, pos]
        step = self.canvas_step[slots, canvas]
        sigma[rows] = self.sigma_table[step]
        positions[rows] -= canvas * cl
        noise[rows] = self.noise.loop_noise(slots, self.block[slots], step, pos)

    def reset(self, slots_np: np.ndarray) -> torch.Tensor:
        """Start the slots' first blocks with no position frozen."""
        slots, block, end = async_tensor_h2d(
            np.stack(
                [slots_np, self.noise.first_block[slots_np], self.end_np[slots_np]]
            ),
            device=self.canvas.device,
            dtype=torch.int64,
        )
        self.block[slots] = block
        self.end[slots] = end
        self.canvas[slots] = self.start_tokens(slots, block)
        for state in (self.frozen, self.is_commit, self.num_guessed, self.loophole):
            state.index_fill_(0, slots, 0)
        return slots


class BasilModelState(ModelState):
    """Block decoding of Basil.

    The prefill writes the prompt's KV and seeds a canvas of uniform noise.
    Each denoising pass reruns the canvas at its noise level and freezes its
    most confident open position to the argmax token, in eb_t030 mode along with
    other confident ones, and in lossless mode checks guesses at the next ones
    on more canvases (BasilDecodeStates); once every position is frozen, a clean
    pass writes the block's KV and emits it.
    """

    num_new_sampled_tokens_per_step: int = 0

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: Any,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        config = self.model_config.hf_config
        self.canvas_length = config.block_size
        assert vllm_config.diffusion_config is not None
        num_canvases = vllm_config.diffusion_config.canvas_length // config.block_size
        options = vllm_config.diffusion_config.model_options
        assert isinstance(options, BasilDiffusionOptions)
        self.states = BasilDecodeStates(
            self.max_num_reqs,
            config,
            num_canvases,
            self.max_model_len,
            self.dtype,
            device,
            entropy_bound=0.3 if options.mode == "eb_t030" else None,
        )
        # Persistent so that CUDA graphs read each step's values.
        shape = (self.max_num_tokens, config.dim)
        self.inputs_embeds = torch.zeros(shape, dtype=self.dtype, device=device)
        self.loop_noise = torch.zeros(shape, dtype=self.dtype, device=device)
        self.sigma = torch.zeros(
            self.max_num_tokens, dtype=torch.float32, device=device
        )
        self.positions = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )
        # FlashInfer runs bidirectional canvases on its TRTLLM-Gen kernel only
        # when given per-request causal flags.
        self.causal: torch.Tensor | None = None
        if vllm_config.attention_config.backend == AttentionBackendEnum.FLASHINFER:
            self.causal = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=device
            )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        prompt, params = new_req_data.prompt_token_ids, new_req_data.sampling_params
        assert prompt is not None and params is not None
        assert params.max_tokens is not None
        self.states.end_np[req_index] = len(prompt) + params.max_tokens
        self.states.noise.add_request(
            req_index,
            params.seed,
            prompt,
            len(new_req_data.prefill_token_ids) - len(prompt),
        )

    def get_additional_cg_support(self) -> tuple[AttentionCGSupport, str | None]:
        # A FULL graph applies no block ranges; uniform batches need none.
        return AttentionCGSupport.UNIFORM_BATCH, type(self).__name__

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        model = cast(BasilForBlockDiffusion, self.model)
        return BasilSampler(
            model.compute_logits,
            model.backbone.loophole_norm,
            self.states,
            sampler.req_states.draft_tokens,
        ), None

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The sampler needs the latents and projects them at their own sigma.
        return hidden_states

    def dummy_sampler_run(self, sampler: Any, hidden_states: torch.Tensor) -> bool:
        sampler.profile_run(hidden_states)
        return True

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor | None:
        return None

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        num_tokens = input_batch.num_tokens
        inputs = self.prepare_dummy_inputs(
            input_batch.num_reqs, input_batch.num_tokens_after_padding
        )
        embeds, sigma = inputs["inputs_embeds"], inputs["sigma"]
        embeds[:num_tokens] = self.model.embed_input_ids(
            input_batch.input_ids[:num_tokens]
        )
        sigma.zero_()
        positions = inputs["positions"]
        positions.copy_(input_batch.positions)
        noise = inputs["loop_noise"]
        # The canvas tokens are exactly the logits rows; the others prefill.
        num_reqs = input_batch.num_reqs
        n = int(input_batch.cu_num_logits_np[num_reqs])
        slots_np = input_batch.idx_mapping_np[:num_reqs]
        self.states.noise.add_seeds(slots_np)
        if n < num_tokens:
            slot = np.repeat(slots_np, input_batch.num_scheduled_tokens[:num_reqs])
            slots = async_tensor_h2d(slot, device=self.device, dtype=torch.int64)
            noise[:num_tokens] = self.states.noise.clean_noise(
                slots, positions[:num_tokens]
            )
        if input_batch.num_draft_tokens:
            self.states.add_canvas_inputs(
                input_batch.logits_indices[:n],
                input_batch.expanded_idx_mapping[:n],
                input_batch.expanded_local_pos[:n],
                embeds,
                sigma,
                positions,
                noise,
            )
        return inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        return {
            "inputs_embeds": self.inputs_embeds[:num_tokens],
            "sigma": self.sigma[:num_tokens],
            "loop_noise": self.loop_noise[:num_tokens],
            "positions": self.positions[:num_tokens],
        }

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[Any]],
        kv_cache_config: Any,
        for_capture: bool = False,
        ubatch_idx: int = 0,
    ) -> dict[str, Any]:
        assert ubatch_idx == 0, "DBO is not supported"
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            num_reqs = input_batch.num_reqs
            num_tokens = input_batch.num_tokens
        return build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=torch.from_numpy(input_batch.query_start_loc_np),
            max_query_len=int(input_batch.num_scheduled_tokens.max()),
            seq_lens=input_batch.seq_lens,
            max_seq_len=self.max_model_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
            mm_req_doc_ranges=block_ranges(
                input_batch.prefill_len_np[: input_batch.num_reqs],
                input_batch.is_prefilling_np[: input_batch.num_reqs],
                self.canvas_length,
                self.max_model_len,
            ),
            causal=False if self.causal is None else self.causal[:num_reqs],
        )


def block_ranges(
    prefill_lens: np.ndarray,
    is_prefilling: np.ndarray,
    block_size: int,
    max_model_len: int,
) -> dict[int, list[tuple[int, int]]] | None:
    """Bidirectional blocks of a step that prefills a multi-block prompt.

    A prompt attends block-causally on a grid of `block_size` blocks that ends
    where the prompt ends, as if left-padded to whole blocks; a canvas is one
    block. A step without a multi-block prompt needs no ranges.
    """
    if not (is_prefilling & (prefill_lens > block_size)).any():
        return None
    return {
        i: [
            (max(0, start), start + block_size - 1)
            for start in range(-(-n % block_size), n, block_size)
        ]
        if prefilling
        else [(0, max_model_len - 1)]
        for i, (n, prefilling) in enumerate(zip(prefill_lens.tolist(), is_prefilling))
    }


_NO_PENALTIES_STATE = SimpleNamespace(output_bin_counts=None)

# Rows projected to the vocabulary at once. The logits of a large batch take GiBs
# and change size with it, which fragments the memory left beside the KV cache.
_MAX_LOGITS_ROWS = 2048


class BasilSampler:
    """Freezes the most likely open canvas position each denoising pass, as
    Basil's reference stepwise sampler does, in eb_t030 mode along with other
    confident ones, as its batched sampler does, and in lossless mode also keeps
    the guesses at the next ones that the pass confirms, as its self-speculative
    sampler does. Emits the block after its clean pass."""

    def __init__(
        self,
        compute_logits: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        loophole_norm: nn.Module,
        states: BasilDecodeStates,
        draft_tokens: torch.Tensor,
    ) -> None:
        self.compute_logits = compute_logits
        self.loophole_norm = loophole_norm
        self.states = states
        self.draft_tokens = draft_tokens
        max_num_reqs, cl = states.canvas.shape
        device = states.canvas.device
        self._sampled = torch.zeros(max_num_reqs, cl, dtype=torch.int32, device=device)
        self._num_sampled = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)

    def add_request(self, req_idx: int, sampling_params: Any) -> None:
        if (
            use_penalty(sampling_params)
            or sampling_params.temperature not in (0.0, 1.0)
            or sampling_params.top_p < 1.0
            or sampling_params.top_k > 0
        ):
            logger.warning_once(
                "Basil decodes greedily; ignoring the request's temperature, "
                "top-k, top-p and penalties."
            )

    def apply_staged_writes(self) -> None:
        pass

    @property
    def penalties_state(self) -> SimpleNamespace:
        return _NO_PENALTIES_STATE

    def __call__(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: torch.Tensor | None = None,
    ) -> SamplerOutput:
        num_reqs = input_batch.num_reqs
        sampled, num_sampled = self.step(
            hidden_states,
            input_batch.idx_mapping_np[:num_reqs],
            np.diff(input_batch.cu_num_logits_np[: num_reqs + 1]),
        )
        num_logits = input_batch.cu_num_logits[: num_reqs + 1].diff()
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_logits - num_sampled,
        )

    def step(
        self, latents: torch.Tensor, slots_np: np.ndarray, num_logits_np: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance each request in slot `slots_np` by one pass.

        `latents` holds the canvas rows of the requests with logits, in order;
        a request without logits has just been prefilled. Returns the tokens
        each request emits and how many.
        """
        states = self.states
        cl = states.canvas_length
        width = states.num_canvases * cl
        device = latents.device
        sampled = self._sampled[: len(slots_np)]
        num_sampled = self._num_sampled[: len(slots_np)]
        sampled.zero_()
        num_sampled.zero_()

        prefill_np = slots_np[num_logits_np == 0]
        if prefill_np.size:
            slots = states.reset(prefill_np)
            states.publish(slots, self.draft_tokens)
        rows_np = np.flatnonzero(num_logits_np)
        if not rows_np.size:
            return sampled, num_sampled

        num_logits_np = num_logits_np[rows_np]
        rows, slots, num_logits = async_tensor_h2d(
            np.stack([rows_np, slots_np[rows_np], num_logits_np]),
            device=device,
            dtype=torch.int64,
        )
        if num_logits_np.min() < width:
            # A pass cut short by max_model_len: pad its rows to the full width.
            starts = num_logits.cumsum(0) - num_logits
            index = starts[:, None] + torch.arange(width, device=device)
            latents = latents[index.clamp_max(latents.shape[0] - 1).flatten()]
        latents = latents.view(len(rows_np), states.num_canvases, cl, -1)
        num_chunks = cdiv(len(rows_np) * width, _MAX_LOGITS_ROWS)
        batch = (latents, rows, slots, num_logits)
        for latents, rows, slots, num_logits in zip(
            *(t.tensor_split(num_chunks) for t in batch)
        ):
            step = states.canvas_step[slots]
            sigma = states.sigma_table[step].repeat_interleave(cl, 1)
            logits = self.compute_logits(latents.flatten(0, 2), sigma.flatten())
            self._advance(
                logits, latents, rows, slots, num_logits, sampled, num_sampled
            )
            del logits  # Before the next chunk's are allocated.
        return sampled, num_sampled

    @torch.compile(dynamic=True)
    def _advance(
        self,
        logits: torch.Tensor,
        latents: torch.Tensor,
        rows: torch.Tensor,
        slots: torch.Tensor,
        num_logits: torch.Tensor,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
    ) -> None:
        """Pick from the pass's logits and update the slots' state."""
        states = self.states
        cl, k = states.canvas_length, states.num_guesses
        width = states.num_canvases * cl
        device = latents.device
        output_left = states.end[slots] - states.block[slots] * cl
        valid_len = torch.minimum(num_logits, output_left).clamp(0, cl)
        pos = torch.arange(cl, device=device)
        valid = pos < valid_len[:, None]
        is_commit = states.is_commit[slots]
        logits = logits.float()
        top, token = logits.max(dim=-1)
        log_z = logits.logsumexp(dim=-1)
        score = top - log_z
        token = token.view(-1, states.num_canvases, cl)
        canvases, filled = states.canvases(slots)
        frozen = states.frozen[slots, None] | filled
        is_open = valid[:, None] & ~frozen
        score = score.view_as(token).masked_fill(~is_open, float("-inf"))
        pick = score.argmax(dim=-1)
        pick_token = token.gather(2, pick[..., None]).squeeze(2)
        # Keep each guess the canvas before it picks, in order, and one more
        # when a swap canvas shows the next two picks came out swapped.
        guess_pos, guess_token = states.guess_pos[slots], states.guess_token[slots]
        num_guessed = states.num_guessed[slots]
        hit = (pick[:, :k] == guess_pos) & (pick_token[:, :k] == guess_token)
        hit &= torch.arange(k, device=device) < num_guessed[:, None]
        kept = hit.long().cumprod(dim=1).sum(dim=1)
        cont = kept
        if k > 1:
            at, then = kept[:, None], (kept + 1).clamp_max(k - 1)[:, None]
            swapped = (
                (kept + 1 < num_guessed)
                & (pick.gather(1, at) == guess_pos.gather(1, then)).squeeze(1)
                & (pick_token.gather(1, at) == guess_token.gather(1, then)).squeeze(1)
            )
            cont = torch.where(swapped, kept + k + 1, kept)

        # Go on from the canvas that holds exactly the kept guesses: freeze its
        # most likely open position and guess the next ones in order.
        r = torch.arange(slots.shape[0], device=device)
        canvas, frozen, is_open = canvases[r, cont], frozen[r, cont], is_open[r, cont]
        token, latents = token[r, cont], latents[r, cont]
        order = score[r, cont].argsort(dim=-1, descending=True, stable=True)
        num_open = is_open.sum(dim=-1)
        picked = pos == order[:, :1]
        if states.entropy_bound is not None:
            entropy = log_z - (logits.softmax(dim=-1) * logits).sum(dim=-1)
            confident = entropy.view_as(picked) <= states.entropy_bound
            picked |= confident & (order.argsort(dim=-1) < states.MAX_FROZEN)
        picked &= is_open
        canvas = torch.where(picked, token, canvas)
        frozen |= picked
        converged = ~is_commit & (num_open == picked.sum(dim=-1))
        states.guess_pos[slots] = order[:, 1 : k + 1]
        states.guess_token[slots] = token.gather(1, order[:, 1 : k + 1])
        # Near max_model_len a pass has room for one canvas only.
        states.num_guessed[slots] = (num_open - 1).clamp(0, k) * (num_logits == width)

        sampled[rows] = (canvas * is_commit[:, None]).to(sampled.dtype)
        num_sampled[rows] = (valid_len * is_commit).to(num_sampled.dtype)

        commit = is_commit[:, None]
        block = states.block[slots] + is_commit
        fresh = states.start_tokens(slots, block)
        states.canvas[slots] = torch.where(commit, fresh, canvas)
        states.block[slots] = block
        states.frozen[slots] = frozen & ~commit
        states.is_commit[slots] = converged
        keep_latent = ~is_commit & ~converged
        states.loophole[slots] = (
            self.loophole_norm(latents) * keep_latent[:, None, None]
        )
        states.publish(slots, self.draft_tokens)

    def profile_run(self, hidden_states: torch.Tensor) -> None:
        """Run a denoising pass over every slot to profile its peak memory, then
        one over a few: torch.compile ties a batch size to any equal dimension,
        and 3 equals none, so this compiles `_advance` for every size."""
        max_num_reqs = self.states.canvas.shape[0]
        width = self.states.num_canvases * self.states.canvas_length
        latents = hidden_states.new_zeros(max_num_reqs * width, hidden_states.shape[-1])
        for n in (max_num_reqs, min(3, max_num_reqs)):
            self.step(latents[: n * width], np.arange(n), np.full(n, width))
