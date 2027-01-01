# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The release DSpark draft's forward on ``kernel.draft_post`` launches
(``VLLM_K31_DRAFT_MONO=1``, under ``latency_specialized``).

A draft forward of S <= ``kernel.MAX_S`` rows (the c1 / c2 draft block) runs
each layer's attention as vLLM's ops (qkv_proj, the q / k norms, RoPE, the
draft's attention backend with its cache write), then one launch from the
attention output to the next layer's normed input: o_proj, its all-reduce,
the residual add + post_attention_layernorm, the MLP, its all-reduce and the
residual add + the next norm (the final norm after the last layer). Wider
forwards (prefill chunks, the profile run) run the stock forward: no module is
changed, the launches read vLLM's weights in place.

Its own launch state (scratch, epoch, health words, a TP peer buffer): the
draft's launches never share mailboxes with the target's kernels. The epoch is
bumped once a forward (inside the draft's CUDA graph).
"""

from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.models.kimi_k3.amd.specialized_decode.draft.markov import MarkovState
    from vllm.models.kimi_k3.amd.specialized_decode.draft.markov_table import Table

logger = init_logger(__name__)

ENV = "VLLM_K31_DRAFT_MONO"
# the persistent Markov launch (``markov``), default off: a served GSM8K run
# stalled in it (a rank's exchange never completing); the tests do not show it
MARKOV_ENV = "VLLM_K31_DRAFT_MONO_MARKOV"
# the persistent Markov launch's peer region (``markov.region_bytes``: the
# rank maxima, the gathered logits of 7 steps x 163840 tokens)
MARKOV_BYTES = 8 << 20


def enabled() -> bool:
    """``VLLM_K31_DRAFT_MONO`` under an active gate. Unset: ``levers.switch``
    (on in the measured conc 1 deployment, else off)."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import is_active, switch

    return is_active() and switch(ENV) == "1"


# the launches cannot sit behind a torch-compiled forward (``unsupported_reason``):
# with the monokernels asked for, the DFlash Qwen3 backbone is left out of
# vLLM's torch.compile (0: stock, the backbone compiles and the launches refuse)
NOCOMPILE_ENV = "VLLM_K31_DRAFT_MONO_NOCOMPILE"


def keep_backbone_uncompiled() -> bool:
    """Before the drafter is built (the DSpark speculator's ``load_model``):
    marks the draft backbone class as ignored by ``support_torch_compile``, so
    compilation mode 3 without breakable CUDA graphs keeps it eager and the
    launches can take its forward. Nothing else's compilation changes."""
    import os

    if os.environ.get(NOCOMPILE_ENV, "1") != "1":
        return False
    from vllm.compilation.decorators import IGNORE_COMPILE_KEY
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model

    setattr(DFlashQwen3Model, IGNORE_COMPILE_KEY, True)
    logger.info_once(
        "DSpark draft monokernels: the draft backbone stays out of torch.compile (%s)",
        NOCOMPILE_ENV,
    )
    return True


def platform_reason(device=None) -> str | None:
    """The checks of ``unsupported_reason`` that need no drafter (None: they
    pass): made before the backbone is kept out of torch.compile, so a
    platform the launches refuse anyway keeps the compiled backbone."""
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return "not ROCm"
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return "not gfx950"
    if device is None:
        device = torch.accelerator.current_device_index()
    props = torch.cuda.get_device_properties(device)
    if props.multi_processor_count != dk.BLOCKS:
        return f"{props.multi_processor_count} CUs (the launches need {dk.BLOCKS})"
    if get_tp_group().world_size != dk.TP:
        return f"TP {get_tp_group().world_size} (the launches take TP {dk.TP})"
    return None


def unsupported_reason(spec, model) -> str | None:
    """Why the draft cannot run on the launches (None: it can). Local checks;
    the TP ranks agree on the verdict before anything collective."""
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import (
        RowParallelLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.models.qwen3_dflash import (
        DFlashQwen3Attention,
        DFlashQwen3DecoderLayer,
        DFlashQwen3Model,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    why = platform_reason(getattr(spec, "device", None))
    if why is not None:
        return why
    m = getattr(model, "model", None)
    if not isinstance(m, DFlashQwen3Model) or type(m).forward is not (
        DFlashQwen3Model.forward
    ):
        return f"{type(m).__name__} is not the DFlash Qwen3 backbone"
    if not getattr(m, "do_not_compile", True):
        return "the draft backbone is compiled"
    if getattr(m, "has_separate_mask_embedding", False):
        return "a separate mask embedding"
    norms = [m.norm]
    for layer in m.layers:
        if type(layer) is not DFlashQwen3DecoderLayer:
            return f"{type(layer).__name__} is not a DFlash Qwen3 decoder layer"
        a = layer.self_attn
        if type(a) is not DFlashQwen3Attention:
            return f"{type(a).__name__} is not DFlash Qwen3 attention"
        if (a.num_heads, a.num_kv_heads, a.head_dim) != (
            dk.Q_HEADS,
            dk.KV_HEADS,
            dk.HEAD_DIM,
        ):
            return f"attention {a.num_heads} / {a.num_kv_heads} heads x {a.head_dim}"
        o = a.o_proj
        if not isinstance(o, RowParallelLinear) or not o.reduce_results:
            return "o_proj is not an all-reducing RowParallelLinear"
        mlp = layer.mlp
        if not all(hasattr(mlp, n) for n in ("gate_up_proj", "down_proj", "act_fn")):
            return f"{type(mlp).__name__} is not a gate_up / act / down MLP"
        if not isinstance(mlp.act_fn, SiluAndMul):
            return f"activation {type(mlp.act_fn).__name__}"
        if not mlp.down_proj.reduce_results:
            return "down_proj does not all-reduce"
        for lin in (o, mlp.gate_up_proj, mlp.down_proj):
            if not isinstance(lin.quant_method, UnquantizedLinearMethod):
                return f"{lin.prefix} is quantized"
            if getattr(lin, "bias", None) is not None:
                return f"{lin.prefix} has a bias"
            if lin.weight.dtype != torch.bfloat16 or not lin.weight.is_contiguous():
                return f"{lin.prefix} is not a contiguous bf16 weight"
        inter = mlp.down_proj.weight.shape[1]
        if (
            tuple(o.weight.shape) != (dk.HIDDEN, dk.OK)
            or tuple(mlp.gate_up_proj.weight.shape) != (2 * inter, dk.HIDDEN)
            or tuple(mlp.down_proj.weight.shape) != (dk.HIDDEN, inter)
        ):
            return "o_proj / gate_up / down shapes"
        if inter % 128 or dk.gu_tasks(inter) > dk.THREADS:
            return f"MLP intermediate {inter} a rank"
        norms += [layer.input_layernorm, layer.post_attention_layernorm]
    for n in norms:
        if (
            type(n) is not RMSNorm
            or not n.has_weight
            or n.variance_size_override is not None
            or n.weight.dtype != torch.bfloat16
            or tuple(n.weight.shape) != (dk.HIDDEN,)
        ):
            return f"{n} is not a plain bf16 RMSNorm of {dk.HIDDEN}"
    return None


def _markov_exchange_words(*, chain: bool, cache_read: bool, fan: bool) -> int:
    """Size of the agreed Markov protocol within the existing peer buffer."""
    if (cache_read and not chain) or (fan and not cache_read):
        raise ValueError("Invalid Markov exchange protocol")
    if cache_read:
        from vllm.models.kimi_k3.amd.specialized_decode.draft.cache_read import (
            FAN_WORDS,
            WORDS,
        )

        return FAN_WORDS if fan else WORDS
    # The chain reserves a separate pitch for each intermediate step.
    return 6 * 256 if chain else 64


class DraftRunner:
    """The launches' per-rank state: scratch, the draft's step epoch, the health
    words and the TP group's peer buffer (its first ``PEER_HEAD`` bytes the
    output rank's flags, as the target runner's). Collective on the TP group."""

    def __init__(self, device: torch.device, inter: int) -> None:
        from vllm.distributed import get_tp_group
        from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk
        from vllm.models.kimi_k3.amd.specialized_decode.mono.abi import PEER_HEAD
        from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
            HEALTH_WORDS,
        )
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import (
            PeerBuffer,
        )

        tp = get_tp_group()
        self.rank = tp.rank_in_group
        self.scratch = torch.zeros(
            dk.max_scratch_bytes(inter), dtype=torch.uint8, device=device
        )
        from vllm.models.kimi_k3.amd.specialized_decode.levers import release_epoch

        # K31_RELEASE_EPOCH=1: uncached, so the stack's start-of-launch bump is
        # visible to the prep stream's release relay at once.
        self.uncached_epoch = release_epoch.enabled()
        if self.uncached_epoch:
            self.epoch = release_epoch.epoch_tensor(device)
        else:
            self.epoch = torch.zeros(1, dtype=torch.int32, device=device)
        self.health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device=device)
        # the AR regions, then the Markov launch's words (``markov``)
        self.markov_off = PEER_HEAD + dk.peer_bytes()
        self.peers = PeerBuffer(
            self.markov_off + MARKOV_BYTES,
            tp.cpu_group,
            self.rank,
            tp.world_size,
            device,
        )
        self.peers.bytes.zero_()
        # the AR regions hold the sentinel (all ones) wherever unwritten
        self.peers.bytes[PEER_HEAD:].fill_(0xFF)
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=tp.cpu_group)
        self.peer_table = self.peers.addresses + PEER_HEAD
        self.alarm = int(self.peers.addresses[0].item()) + 4 * self.rank
        self.flags = self.peers.bytes[: 4 * tp.world_size].view(torch.int32)

    def markov_mbox(self, nbytes: int):
        """(this rank's Markov words as uint64, every rank's address)."""
        assert nbytes <= MARKOV_BYTES
        own = self.peers.bytes[self.markov_off : self.markov_off + nbytes]
        return own.view(torch.uint64), self.peers.addresses + self.markov_off

    def make_key_exchange(
        self, *, chain: bool = False, cache_read: bool = False, fan: bool = False
    ) -> tuple[torch.Tensor, ...]:
        """Call once before capture, with the persistent Markov option off.

        The constructor already initialized the uncached peer region to
        all ones and synchronized every device before the TP barrier.
        Allocate this state once per runner so every captured graph uses
        the same counter. Its final collective orders successive calls.
        """
        words = _markov_exchange_words(chain=chain, cache_read=cache_read, fan=fan)
        inbox, peers = self.markov_mbox(words * 8)
        assert inbox.numel() == words and inbox.data_ptr() % 8 == 0
        assert peers.numel() == 8 and peers.dtype == torch.int64
        owner = torch.full((8,), -1, dtype=torch.int32, device=inbox.device)
        epoch = torch.zeros(1, dtype=torch.int32, device=inbox.device)
        return inbox, peers, owner, epoch

    def step_begin(self) -> None:
        """Once a draft forward, before its first launch (a graph captures it)."""
        self.epoch.add_(1)

    def args(self) -> dict:
        return {
            "scratch": self.scratch,
            "peers": self.peer_table,
            "rank": self.rank,
            "epoch": self.epoch,
            "health": self.health,
            "alarm": self.alarm,
        }


def head_reason(model) -> str | None:
    """Why the layers' heads (qkv_proj, the q / k norms, RoPE, the cache
    write) stay vLLM's ops (None: the launches run them). Local checks."""
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.kimi_k3.amd.flydsl_swa_gqa_attn import KimiK3FlyDSLSwaGqaImpl
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    if os_flag(HEAD_ENV, "1") != "1":
        return f"{HEAD_ENV}=0"
    eps = None
    for layer in model.model.layers:
        a = layer.self_attn
        impl = a.attn.impl
        if type(impl) is not KimiK3FlyDSLSwaGqaImpl or impl._off_reason is not None:
            return (
                f"the attention backend is {type(impl).__name__}"
                f" ({getattr(impl, '_off_reason', None)})"
            )
        if a.attn.kv_cache_dtype not in ("auto", "bfloat16"):
            return f"KV cache dtype {a.attn.kv_cache_dtype}"
        if a.v_scale is not None:
            return "attention_value_scale"
        qkv = a.qkv_proj
        if (
            not isinstance(qkv.quant_method, UnquantizedLinearMethod)
            or getattr(qkv, "bias", None) is not None
            or qkv.weight.dtype != torch.bfloat16
            or tuple(qkv.weight.shape) != (dk.QKV_ROWS, dk.HIDDEN)
            or not qkv.weight.is_contiguous()
        ):
            return "qkv_proj is not a contiguous bf16 [1024, 7168] weight"
        for n in (a.q_norm, a.k_norm):
            if (
                type(n) is not RMSNorm
                or n.weight.dtype != torch.bfloat16
                or tuple(n.weight.shape) != (dk.HEAD_DIM,)
            ):
                return "q / k norm is not a bf16 RMSNorm of 64"
            eps = n.variance_epsilon if eps is None else eps
            if n.variance_epsilon != eps:
                return "q / k norms of different eps"
        rope = a.rotary_emb
        cache = getattr(rope, "cos_sin_cache", None)
        if (
            not getattr(rope, "is_neox_style", False)
            or getattr(rope, "rotary_dim", None) != dk.HEAD_DIM
            or getattr(rope, "head_size", None) != dk.HEAD_DIM
            or cache is None
            or cache.dim() != 2
            or cache.shape[1] != dk.HEAD_DIM
            or type(rope).forward_cuda is not _plain_rope_forward()
        ):
            return f"RoPE {type(rope).__name__} is not the neox rotary of 64"
    return None


def _plain_rope_forward():
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    return RotaryEmbedding.forward_cuda


def os_flag(name: str, default: str) -> str:
    import os

    return os.environ.get(name, default)


HEAD_ENV = "VLLM_K31_DRAFT_MONO_HEAD"
EMBED_ENV = "VLLM_K31_DRAFT_MONO_EMBED"


def embed_table(m):
    """The draft's replicated input embedding table [V, 7168] bf16, or None
    (the first launch then takes vLLM's embeddings)."""
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk
    from vllm.models.kimi_k3.amd.specialized_decode.levers import switch

    # (unset: vLLM's embeddings in the measured conc 1 deployment, else the launch's)
    if switch(EMBED_ENV) != "1" or getattr(m, "has_separate_mask_embedding", False):
        return None
    full = getattr(m.embed_tokens, "_sd_full_weight", None)
    if (
        full is None
        or "forward" not in vars(m.embed_tokens)
        or full.dtype != torch.bfloat16
        or full.dim() != 2
        or full.shape[1] != dk.HIDDEN
        or not full.is_contiguous()
        or full.numel() * 2 >= 2**32
    ):
        return None
    return full


def swa_supported(s, layer, md, kv):
    """Check the actual dtype and local offsets of the 2048-key draft window."""
    impl = layer.impl
    return (
        s == 7
        and md.max_query_len == 7
        and impl._window == 2048
        and impl.scale == 0.125
        and md.query_start_loc.shape == (2,)
        and md.query_start_loc.is_contiguous()
        and md.seq_lens.numel() >= 1
        and md.block_table.ndim == 2
        and md.block_table.shape[0] >= 1
        and md.block_table.stride(1) == 1
        and all(
            t.device == kv.device and t.dtype == torch.int32
            for t in (md.query_start_loc, md.seq_lens, md.block_table)
        )
        and kv.dtype == torch.bfloat16
        and kv.ndim == 4
        and kv.shape[1] == 2
        and kv.shape[3] == 128
        and kv.stride(3) == 1
        and kv.data_ptr() % 16 == 0
        and kv.shape[2] > 0
        and kv.shape[2] % 16 == 0
        and all(0 < st < 2**31 and st % 16 == 0 for st in kv.stride()[:3])
        and kv.stride(2) * kv.shape[2] * kv.element_size() < 2**31
    )


class DraftMono:
    """Collective on the TP group: every rank builds it at the same point."""

    def __init__(
        self,
        model,
        device: torch.device,
        heads: bool,
        *,
        advance: bool = False,
        tagged_qkv: bool = False,
    ) -> None:
        from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

        self.dk = dk
        self.m = model.model
        self.inter = self.m.layers[0].mlp.down_proj.weight.shape[1]
        self.runner = DraftRunner(device, self.inter)
        shape = (dk.MAX_S, dk.HIDDEN)
        bf = torch.bfloat16
        self.res = [torch.zeros(shape, dtype=bf, device=device) for _ in "ab"]
        self.out = [torch.zeros(shape, dtype=bf, device=device) for _ in "ab"]
        self.heads = heads
        self.q = torch.zeros(dk.MAX_S, dk.Q_HEADS, dk.HEAD_DIM, dtype=bf, device=device)
        self.ao = torch.zeros_like(self.q)
        # the replicated embedding table (VLLM_K31_BEAT_EMBEDREP's): the first
        # launch gathers the rows itself (``EMBED_ENV``)
        self.table = embed_table(self.m) if heads else None
        self.emb = torch.zeros(shape, dtype=bf, device=device)
        layers = self.m.layers
        self.qk_eps = float(layers[0].self_attn.q_norm.variance_epsilon)
        self.weights = []
        for i, layer in enumerate(layers):
            nxt = layers[i + 1].input_layernorm if i + 1 < len(layers) else self.m.norm
            mlp = layer.mlp
            a = layer.self_attn
            self.weights.append(
                {
                    "w_o": a.o_proj.weight,
                    "w_pn": layer.post_attention_layernorm.weight,
                    "w_gu": mlp.gate_up_proj.weight,
                    "w_d": mlp.down_proj.weight,
                    "w_nn": nxt.weight,
                    "eps": float(layer.post_attention_layernorm.variance_epsilon),
                    "out_eps": float(nxt.variance_epsilon),
                    "in_w": layer.input_layernorm.weight,
                    "in_eps": float(layer.input_layernorm.variance_epsilon),
                    "w_qkv": a.qkv_proj.weight,
                    "w_qn": a.q_norm.weight,
                    "w_kn": a.k_norm.weight,
                }
            )
            if heads and a.rotary_emb.cos_sin_cache.dtype != bf:
                # as RotaryEmbedding's first call on a bf16 query
                a.rotary_emb.cos_sin_cache = a.rotary_emb.cos_sin_cache.to(bf)
        self.stack = None
        if (
            heads
            and advance
            and tagged_qkv
            and os_flag("K31_DRAFT_STACK", "0") == "1"
            and self.inter == 1792
            and len(layers) == 5
            and os_flag("K31_DRAFT_BF16_STACK", "0") == "1"
            and all(
                w["eps"] == self.weights[0]["eps"]
                and w["out_eps"] == self.weights[0]["in_eps"]
                for w in self.weights
            )
        ):
            from vllm.models.kimi_k3.amd.specialized_decode.draft.stack import (
                DraftStack,
            )

            self.stack = DraftStack(
                self.runner,
                self.key(7, 0, True),
                self.weights,
                gather=self.table is not None,
                advance=advance,
                tagged_qkv=tagged_qkv,
            )
        self.served = 0
        self._why_ops: str | None = None
        # the last forward ran on the launches (its epoch was bumped): the
        # Markov launch's tags are this forward's
        self.mono_fwd = False
        self.markov: MarkovState | None = None
        self.markov_table: Table | None = None
        self.key_exchange: tuple[torch.Tensor, ...] | None = None

    def setup_markov(self, spec) -> str | None:
        """The persistent Markov launch's state, or why the stock lever keeps
        the sampling. Local; the caller agrees over TP."""
        if os_flag(MARKOV_ENV, "0") != "1":
            return f"{MARKOV_ENV} not 1"
        try:
            from vllm.models.kimi_k3.amd.specialized_decode.draft import markov
        except ImportError as e:
            return f"no persistent Markov launch here ({e})"
        model = spec.model
        if "compute_draft_logits" in vars(model):
            return "the draft logits are another route's"
        lm = getattr(model, "lm_head", None)
        lp = getattr(model, "logits_processor", None)
        if lm is None or lp is None or lm.tp_size != markov.TP:
            return "no TP-sharded lm_head"
        vocab = lp.org_vocab_size
        if lm.num_embeddings_padded != vocab or vocab % markov.TP:
            return f"a padded vocabulary ({lm.num_embeddings_padded} / {vocab})"
        why = markov.why_not(spec, 1, vocab, self.runner.rank, markov.TP)
        if why is not None:
            return why
        n_spec = spec.num_speculative_steps
        nbytes = markov.region_bytes(n_spec, vocab)
        if nbytes > MARKOV_BYTES:
            return f"{n_spec} steps x {vocab} tokens"
        region, peers = self.runner.markov_mbox(nbytes)
        self.markov = markov.MarkovState(
            spec.device, n_spec, vocab // markov.TP, region, peers
        )
        return None

    def sample(self, spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
        """``_sample_sequential`` on the persistent Markov launch, after a
        forward on the launches; False (nothing done): the stock lever's."""
        if self.markov is None or not self.mono_fwd or num_reqs != 1:
            return False
        from vllm.models.kimi_k3.amd.specialized_decode.draft import markov

        model = spec.model
        vocab = self.markov.vocab
        why = markov.why_not(spec, num_reqs, vocab, self.runner.rank, markov.TP)
        if why is not None:
            logger.info_once("DSpark persistent Markov sampling off: %s", why)
            return False
        n_spec = spec.num_speculative_steps
        sample_hidden = head_hidden[spec.sample_indices[:n_spec]]
        # this rank's shard: the vocabulary slice it samples (no all-gather)
        base = model.logits_processor._get_logits(
            sample_hidden, model.lm_head, None, skip_gather=True
        )
        markov.run(spec, self.markov, base, self.runner.epoch, self.runner.rank)
        return True

    def key(self, s: int, i: int, pre: bool = False, embed: bool = False):
        """Layer ``i``'s tail launch (``pre``: with layer i + 1's head); i = -1:
        the first launch (layer 0's head from the embeddings; ``embed``: it
        gathers them)."""
        if i < 0:
            w = self.weights[0]
            return self.dk.DraftPostBuild(
                tokens=s,
                inter=self.inter,
                out_eps=w["in_eps"],
                post=False,
                pre=True,
                qk_eps=self.qk_eps,
                embed=embed,
            )
        w = self.weights[i]
        return self.dk.DraftPostBuild(
            tokens=s,
            inter=self.inter,
            eps=w["eps"],
            out_eps=w["out_eps"],
            pre=pre,
            qk_eps=self.qk_eps,
        )

    def keys(self, s: int) -> set:
        n = len(self.weights)
        out = {self.key(s, i) for i in range(n)}
        if self.heads:
            out |= {self.key(s, -1)} | {self.key(s, i, True) for i in range(n - 1)}
        if self.table is not None:
            out.add(self.key(s, -1, embed=True))
        return out

    def compile(self, widths) -> None:
        """Every build of ``widths`` (rows a forward), compile-only."""
        import os

        dk = self.dk
        if self.stack is not None:
            self.stack.compile()
        keys = set().union(*(self.keys(s) for s in widths))
        old = os.environ.get("COMPILE_ONLY")
        os.environ["COMPILE_ONLY"] = "1"
        try:
            for key in sorted(keys, key=str):
                dk.build(key)(
                    *[0] * len(dk.ABI.names), stream=torch.cuda.current_stream()
                )
        finally:
            if old is None:
                del os.environ["COMPILE_ONLY"]
            else:
                os.environ["COMPILE_ONLY"] = old

    def serves(self, s: int) -> bool:
        return 1 <= s <= self.dk.MAX_S

    def launch(self, key, i: int, **kw) -> None:
        self.dk.draft_post_launch(key, slot=i + 1, **kw, **self.runner.args())

    def tail(self, i: int, attn: torch.Tensor, res_in: torch.Tensor, pre=None):
        """Layer ``i``'s tail launch: -> (its output residual, the next norm's
        output, or None with ``pre``, layer i + 1's head)."""
        s = attn.shape[0]
        w = self.weights[i]
        res_out = self.res[i % 2][:s]
        out = None if pre is not None else self.out[i % 2][:s]
        self.launch(
            self.key(s, i, pre is not None),
            i,
            attn=attn,
            res_in=res_in,
            w_o=w["w_o"],
            w_pn=w["w_pn"],
            w_gu=w["w_gu"],
            w_d=w["w_d"],
            w_nn=w["w_nn"],
            res_out=res_out,
            out=out,
            pre=pre,
        )
        return res_out, out

    def head_args(self, i: int, positions, ctx) -> dict:
        _, _, kv, slots = ctx
        w = self.weights[i]
        s = positions.shape[0]
        return {
            "w_qkv": w["w_qkv"],
            "w_qn": w["w_qn"],
            "w_kn": w["w_kn"],
            "cos_sin": self.m.layers[i].self_attn.rotary_emb.cos_sin_cache,
            "positions": positions,
            "slots": slots[:s],
            "kv": kv,
            "q_out": self.q[:s],
        }

    def contexts(self, s: int):
        """Each layer's (metadata, layer, cache, slots), or why its attention
        call leaves the FlyDSL kernel (then the forward runs vLLM's heads)."""
        from vllm.model_executor.layers.attention.attention import (
            get_attention_context,
        )

        out = []
        for layer in self.m.layers:
            a = layer.self_attn.attn
            ctx = get_attention_context(a.layer_name)
            md, _, kv, slots = ctx
            if md is None:
                return None, "no attention metadata"
            why = a.impl._call_reason(self.q[:s], kv, md, None, None)
            if why is None and (slots is None or slots.shape[0] < s):
                why = "no slot mapping"
            if why is not None:
                return None, why
            out.append(ctx)
        return out, None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``DFlashQwen3Model.forward`` on the launches."""
        m = self.m
        s = positions.shape[0]
        if not self.serves(s):
            self.mono_fwd = False
            return type(m).forward(m, input_ids, positions, input_embeds)
        self.mono_fwd = True
        ctxs, why = self.contexts(s) if self.heads else (None, "off")
        if ctxs is None:
            if self.heads and why != self._why_ops:
                logger.info("DSpark draft monokernels: vLLM's layer heads (%s)", why)
                self._why_ops = why
            if input_embeds is None:
                input_embeds = m.embed_input_ids(input_ids)
            self.runner.step_begin()
            x = self._forward_ops(positions, input_embeds)
        else:
            if input_embeds is None and (
                self.table is None
                or input_ids is None
                or input_ids.dtype != torch.int32
                or input_ids.shape != (s,)
                or not input_ids.is_contiguous()
                or input_ids.device != self.table.device
                or self.table.device != self.emb.device
            ):
                input_embeds = m.embed_input_ids(input_ids)
            x = self._forward_heads(positions, input_ids, input_embeds, ctxs)
        if not self.served:
            logger.info(
                "DSpark draft: %d layers on the draft monokernels (%d rows, %s)",
                len(m.layers),
                s,
                "heads in the launches" if ctxs is not None else "vLLM's heads",
            )
        self.served += 1
        return x

    def _forward_ops(self, positions, input_embeds) -> torch.Tensor:
        """The heads and attention through vLLM's ops, a tail launch a layer."""
        m = self.m
        residual = input_embeds
        x = m.layers[0].input_layernorm(input_embeds)
        for i, layer in enumerate(m.layers):
            attn = attention_core(layer.self_attn, positions, x)
            residual, x = self.tail(i, attn, residual)
        return x

    def _forward_heads(self, positions, input_ids, input_embeds, ctxs) -> torch.Tensor:
        """The first launch (layer 0's head; without ``input_embeds`` it
        gathers the embeddings from the replicated table), then a layer: the
        FlyDSL SWA attention (split + combine), its tail launch with the next
        layer's head (the last: with the final norm)."""
        from vllm.models.kimi_k3.amd.ops.flydsl_swa_gqa import flydsl_swa_gqa_fwd

        s = positions.shape[0]
        n = len(self.m.layers)
        w0 = self.weights[0]
        # An explicit input embedding always takes precedence over lookup.
        gather = input_embeds is None
        rows = self.emb[:s] if gather else input_embeds
        if (
            self.stack is not None
            and (not gather or self.stack.embed_fn is not None)
            and rows.shape == (7, self.dk.HIDDEN)
            and rows.dtype == torch.bfloat16
            and rows.is_contiguous()
            and positions.dtype == torch.int64
            and positions.is_contiguous()
            and all(
                swa_supported(s, layer, md, kv)
                and slots.dtype == torch.int64
                and slots.is_contiguous()
                for md, layer, kv, slots in ctxs
            )
        ):
            heads = [self.head_args(i, positions, ctx) for i, ctx in enumerate(ctxs)]
            for i, head in enumerate(heads):
                head["q_out"] = self.stack.queries[i]
            metadata = [
                (md.block_table, md.seq_lens, md.query_start_loc)
                for md, _, _, _ in ctxs
            ]
            logger.info_once(
                "DSpark TP8 BF16 draft stack active, five layers per launch"
            )
            lookup = (self.table, input_ids) if gather else None
            if gather:
                logger.info_once("DSpark draft stack gathers replicated embeddings")
            return self.stack.forward(rows, w0["in_w"], heads, metadata, lookup=lookup)
        self.runner.step_begin()
        head0 = self.head_args(0, positions, ctxs[0])
        if input_embeds is None:
            residual = self.emb[:s]
            self.launch(
                self.key(s, -1, embed=True),
                -1,
                res_in=self.table,
                ids=input_ids,
                res_out=residual,
                w_nn=w0["in_w"],
                pre=head0,
            )
        else:
            self.launch(
                self.key(s, -1),
                -1,
                res_in=input_embeds,
                w_nn=w0["in_w"],
                pre=head0,
            )
            residual = input_embeds
        q, ao = self.q[:s], self.ao[:s]
        x = None
        for i in range(n):
            md, layer, kv, _ = ctxs[i]
            impl = layer.impl
            flydsl_swa_gqa_fwd(
                q,
                kv,
                md.block_table,
                md.seq_lens,
                md.query_start_loc,
                md.max_query_len,
                ao,
                impl.scale,
                impl._window,
            )
            nxt = self.head_args(i + 1, positions, ctxs[i + 1]) if i + 1 < n else None
            residual, x = self.tail(i, ao.view(s, -1), residual, nxt)
        return x


def attention_core(attn, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``DFlashQwen3Attention.forward`` up to o_proj's input."""
    qkv, _ = attn.qkv_proj(x)
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q_shape, k_shape = q.shape, k.shape
    q = attn.q_norm(
        q.view(*q_shape[:-1], q_shape[-1] // attn.head_dim, attn.head_dim)
    ).view(q_shape)
    k = attn.k_norm(
        k.view(*k_shape[:-1], k_shape[-1] // attn.head_dim, attn.head_dim)
    ).view(k_shape)
    q, k = attn.rotary_emb(positions, q, k)
    if attn.v_scale is not None:
        v = v * attn.v_scale
    return attn.attn(q, k, v)


def widths(spec) -> list[int]:
    """The draft forwards' row counts the decode graphs replay: whole requests
    of the query block, up to MAX_S rows."""
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    q = getattr(spec, "num_query_per_req", spec.num_speculative_steps)
    return [q * n for n in range(1, spec.max_num_reqs + 1) if q * n <= dk.MAX_S]


def _markov_exchange_level(spec, device: torch.device) -> int:
    """Nested protocols for the graph exchange, from compact keys to cache reads."""
    if os_flag("K31_MARKOV_CHAIN", "0") != "1" or os_flag("K31_PACK_LAST", "0") != "1":
        return 0
    if os_flag("K31_MARKOV_CACHE_READ", "0") != "1":
        return 1

    from vllm.models.kimi_k3.amd.specialized_decode.draft import cache_read

    cache = spec.draft_logits
    head = getattr(spec.model.model, "markov_head", None)
    if (
        spec.max_num_reqs != 1
        or spec.num_speculative_steps != 7
        or cache is None
        or cache.values.device != device
        or not cache_read.supports_cache(cache.values, cache.row_mapping)
    ):
        return 1
    for name in ("markov_w1", "markov_w2"):
        weight = getattr(getattr(head, name, None), "weight", None)
        if not cache_read.supports_weight(weight, device):
            return 1
    if os_flag("K31_MARKOV_FAN", "0") != "1":
        return 2
    return 4 if os_flag("K31_MARKOV_TABLE", "0") == "1" else 3


def _install_swa_pair(spec, mono, group, agree) -> None:
    """Replace only the gathered BF16 signature, before graph capture."""
    from copy import copy

    if not agree(os_flag("K31_DRAFT_SWA_PAIR", "0") == "1", group):
        return

    current = mono.stack
    staged = None
    try:
        if (
            current is not None
            and current.embed_fn is not None
            and len(current.weights) == 5
            and not current.tables
            and not current.captured_hosts
            and spec.max_num_reqs == 1
            and spec.num_speculative_steps == spec.num_query_per_req == 7
            and spec.dp_size == spec.dcp_size == 1
            and spec.pcp_manager is None
            and group is not None
            and group.size() == 8
            and group.rank() == mono.runner.rank
        ):
            from vllm.models.kimi_k3.amd.specialized_decode.draft.stack import (
                build_stack,
            )

            # Both signatures share the existing descriptor, scratch and epoch.
            # The original remains callable if any rank cannot build the pair.
            candidate = copy(current)
            candidate.embed_fn = build_stack(
                current.key, gather=True, advance=True, tagged_qkv=True, swa_pair=True
            )
            candidate.compile()
            staged = candidate
    except Exception as exc:
        logger.warning("DSpark paired SWA setup failed locally (%s)", exc)
    if agree(staged is not None, group):
        mono.stack = staged
        logger.info("K31_DRAFT_SWA_PAIR=1 ready for five BF16 DSpark layers")
        _install_stack_nf12(mono, group, agree)
    else:
        logger.warning("DSpark paired SWA disabled on all ranks")


def _install_stack_nf12(mono, group, agree) -> None:
    """``K31_STACK_NF12=1``: the paired stack's gate/up GEMVs read lossless
    NF12 copies (runtime/nf12_stack.py), on all ranks or none. Each rank packs its
    own shards on the CPU and checks every value bit-exact. The BF16 copies stay
    (the non-gathered signature reads them): +185 MiB a rank."""
    from copy import copy

    if not agree(os_flag("K31_STACK_NF12", "0") == "1", group):
        return
    current = mono.stack
    staged = None
    nbytes = 0
    try:
        from vllm.models.kimi_k3.amd.specialized_decode.draft.stack import (
            build_stack,
        )

        candidate = copy(current)
        candidate.tables = {}
        nbytes = candidate.pack_nf12()
        candidate.embed_fn = build_stack(
            current.key,
            gather=True,
            advance=True,
            tagged_qkv=True,
            swa_pair=True,
            nf12=True,
        )
        candidate.compile()
        staged = candidate
    except Exception as exc:
        logger.warning("K31_STACK_NF12 setup failed locally (%s)", exc)
    if agree(staged is not None, group):
        mono.stack = staged
        logger.info(
            "K31_STACK_NF12=1: NF12 gate/up in the paired DSpark stack, %.1f MiB/rank",
            nbytes / 2**20,
        )
    else:
        logger.warning("K31_STACK_NF12 disabled on all ranks, BF16 gate/up")


def setup(spec) -> None:
    """From the DSpark speculator's ``load_model`` (collective on the TP group,
    after the weights load and the drafter routes, before any capture)."""
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    model = spec.model
    group = get_tp_group().cpu_group
    reason = unsupported_reason(spec, model)
    if reason is None and not widths(spec):
        reason = f"no draft forward of at most {dk.MAX_S} rows"
    if not tp_agree(reason is None, group):
        logger.warning(
            "DSpark draft monokernels off: %s",
            reason or "another TP rank cannot run them",
        )
        return
    why_heads = head_reason(model)
    heads = tp_agree(why_heads is None, group)
    advance = tp_agree(os_flag("K31_DRAFT_EPOCH", "0") == "1", group)
    tagged_qkv = (
        heads and advance and tp_agree(os_flag("K31_DRAFT_QKV", "0") == "1", group)
    )
    mono = DraftMono(model, spec.device, heads, advance=advance, tagged_qkv=tagged_qkv)
    if not tp_agree(mono.table is not None, group):
        mono.table = None
        if mono.stack is not None:
            mono.stack.embed_fn = None
    err = None
    try:
        mono.compile(widths(spec))
    except Exception as e:  # a build this rank cannot make: the stock forward
        err = e
    if not tp_agree(err is None, group):
        logger.warning(
            "DSpark draft monokernels off: %s",
            f"build failed: {type(err).__name__}: {err}"
            if err is not None
            else "another TP rank's build failed",
        )
        return
    why_markov = mono.setup_markov(spec)
    if not tp_agree(mono.stack is not None, group):
        mono.stack = None
    if not tp_agree(why_markov is None, group):
        mono.markov = None
    # Both Markov variants would use the same private peer allocation.
    # Agree before enabling any inter-rank communication in a graph.
    direct = (
        mono.markov is None
        and os_flag(MARKOV_ENV, "0") == "0"
        and os_flag("K31_LOCAL_MARKOV", "0") == "1"
        and os_flag("K31_LOCAL_MARKOV_EXCHANGE", "0") == "1"
    )
    level = 0
    if tp_agree(direct, group):
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_min

        level = tp_min(_markov_exchange_level(spec, mono.runner.epoch.device), group)
        mono.key_exchange = mono.runner.make_key_exchange(
            chain=level >= 1, cache_read=level >= 2, fan=level >= 3
        )
        logger.info("DSpark compact TP8 Markov graph exchange initialized")
    if tagged_qkv:
        _install_swa_pair(spec, mono, group, tp_agree)
    if level == 4:
        # The original FAN exchange remains ready if any table build declines.
        from vllm.models.kimi_k3.amd.specialized_decode.draft import markov_table

        markov_table.install(spec, mono, group, tp_agree, logger)
        # K31_DIST_VERIFY: collective admission of the shard verification; a
        # decline on any rank leaves every rank on the stock protocol.
        from vllm.models.kimi_k3.amd.specialized_decode.levers import dist_verify

        dist_verify.install(spec, mono, group, tp_agree, logger)
    spec._draft_mono = mono
    model.model.forward = mono.forward
    logger.info(
        "DSpark draft monokernels on: %d layers, intermediate %d a rank, widths %s,"
        " heads %s, embeddings %s, Markov sampling %s",
        len(mono.weights),
        mono.inter,
        widths(spec),
        "in the launches" if heads else f"vLLM's ({why_heads or 'another rank'})",
        "gathered in the first launch" if mono.table is not None else "vLLM's",
        "in one persistent launch"
        if mono.markov is not None
        else f"the stock lever's ({why_markov or 'another rank'})",
    )
