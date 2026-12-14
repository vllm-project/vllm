# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM side of the Qwen4-35B monokernel (`--monokernel`): the refusals, the
weight views, the launch plan and the forward of a planned step.

A step takes the kernels when it is a pure uniform MTP verify (R requests x
num_speculative_tokens + 1 rows) or a pure decode step (R x 1) of at most
`MAX_ROWS` rows, eager or captured as a FULL CUDA graph. Its decoder layers then
run as persistent launches (`mono`), one per run of consecutive GDN layers. A
launch also takes the halves of the QSA layers around its run that need no KV
cache: it opens with the previous QSA layer's output gate, o_proj, combine, MLP
mix, router and MoE, and closes with the next QSA layer's attention mix
(`[0] [1, 2 | 3] [3 | 4, 5, 6 | 7] ... [35 | 36, 37, 38 | 39] [39]`). vLLM's own
modules run the embedding, the PLE block (on the input of the launch that starts
with its layer), the QSA attention up to its output gate and the final mixer,
eagerly (a FULL graph captures them). Every other step (prefill, mixed, wider,
PIECEWISE) runs the stock forward.

The full mode (whenever the loaded model fits it; else the split plan above) runs
the QSA layers whole in the launches too (`att`: projections, QK norms, RoPE,
cache writes, the indexer's top-k selection, sparse attention, output gate), the
PLE block (n-gram embedding gathered by the previous launch) and the final mixer:
`[0] [1, 2, 3] [4 .. 7] ... [36 .. 39] + final mixer`, vLLM running only the
embedding. `MonoDraft` runs the MTP drafter's steps as launches of its own.

The launches read vLLM's weights in place where the layout fits (the MXFP4
routed experts, the AITER-shuffled bf16 experts) and pack bf16 copies of the
rest at load (projections, mixers, router, shared expert: ~90 MB a GDN layer).
They update vLLM's GDN states in place: the request's state is read from
`spec_state_indices[r, num_accepted - 1]`, the state after token j is written
to `spec_state_indices[r, j]` and the conv window rolls in slot
`spec_state_indices[r, 0]` (as `causal_conv1d_update` /
`fused_sigmoid_gating_delta_rule_update` do).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

logger = init_logger(__name__)


def _mono():
    from vllm.models.qwen4_exp.amd.specialized_decode import mono
    from vllm.models.qwen4_exp.amd.specialized_decode.mono import (  # noqa: F401
        config,
        layout,
        packing,
        runner,
    )

    return mono


def gdn_groups(layer_types: list[str], ple_layers: set[int]) -> list[list[int]]:
    """Runs of consecutive GDN layers (one launch each); a layer with a PLE block
    starts a run (vLLM applies the block to the launch's input)."""
    groups: list[list[int]] = []
    run: list[int] = []
    for i, kind in enumerate(layer_types):
        if kind == "linear_attention":
            if run and i in ple_layers:
                groups.append(run)
                run = []
            run.append(i)
            continue
        if run:
            groups.append(run)
        run = []
    if run:
        groups.append(run)
    return groups


def unsupported(vllm_config: VllmConfig) -> list[str]:
    """Why `--monokernel` cannot serve this deployment (empty: it can)."""
    from vllm.platforms import current_platform

    from .mono import config as C
    from .mono.common.plan import BLOCKS

    reasons = []
    pc, mc, cc = (
        vllm_config.parallel_config,
        vllm_config.model_config,
        vllm_config.cache_config,
    )
    if not current_platform.is_rocm():
        reasons.append("not ROCm")
    else:
        arch = torch.cuda.get_device_properties(0).gcnArchName
        if "gfx950" not in arch:
            reasons.append(f"GPU {arch} (gfx950 only)")
        cus = torch.cuda.get_device_properties(0).multi_processor_count
        if cus < BLOCKS:
            reasons.append(f"{cus} CUs (a launch needs {BLOCKS}, a whole GPU)")
    try:
        import flydsl  # noqa: F401
    except ImportError:
        reasons.append("FlyDSL is not installed")
    for what, size in (
        ("tensor", pc.tensor_parallel_size),
        ("pipeline", pc.pipeline_parallel_size),
        ("data", pc.data_parallel_size),
    ):
        if size != 1:
            reasons.append(f"{what} parallel size {size}")
    if pc.enable_expert_parallel:
        reasons.append("expert parallelism")
    if getattr(pc, "use_sequence_parallel_moe", False):
        reasons.append("sequence-parallel MoE / HC")
    if getattr(cc, "use_replayssm", False):
        reasons.append("ReplaySSM")
    spec = vllm_config.speculative_config
    if spec is not None:
        if spec.method != "mtp":
            reasons.append(f"speculative method {spec.method}")
        elif spec.num_speculative_tokens + 1 > C.MAX_L:
            reasons.append(
                f"{spec.num_speculative_tokens} speculative tokens (at most "
                f"{C.MAX_L - 1})"
            )
    t = mc.hf_text_config
    shapes = {
        "hidden_size": C.HIDDEN,
        "hc_count": C.HC,
        "hc_lowrank": C.HC_LOWRANK,
        "linear_num_value_heads": C.GDN_HV,
        "linear_num_key_heads": C.GDN_HK,
        "linear_key_head_dim": C.GDN_DK,
        "linear_value_head_dim": C.GDN_DV,
        "linear_conv_kernel_dim": C.GDN_CONV_K,
        "num_experts": C.N_EXPERTS,
        "num_experts_per_tok": C.TOPK,
        "moe_intermediate_size": C.MOE_INTER,
        "shared_expert_intermediate_size": C.MOE_INTER,
    }
    for name, want in shapes.items():
        got = getattr(t, name, None)
        if got != want:
            reasons.append(f"{name} {got} (the kernel is built for {want})")
    if getattr(t, "output_gate_type", "silu") != "sigmoid":
        reasons.append(f"GDN output gate {getattr(t, 'output_gate_type', None)}")
    if mc.dtype != torch.bfloat16:
        reasons.append(f"model dtype {mc.dtype}")
    return reasons


@dataclass
class Step:
    """A planned step: R requests x L rows (full mode: and its pointer tables)."""

    nreq: int
    ntok: int
    tables: list | None = None


class _Views:
    """The kernel's views of one GDN decoder layer (packed copies + vLLM params)."""

    @staticmethod
    def dense(linear) -> torch.Tensor:
        """A linear's bf16 [N, K] weight, row-major (unpacked if AITER-shuffled)."""
        mono = _mono()
        w = linear.weight
        if w.dtype != torch.bfloat16:
            raise ValueError(f"{type(linear).__name__} weight is {w.dtype}, not bf16")
        if getattr(w, "is_shuffled", False):
            return mono.packing.unpack_bf16(w.data, *w.shape)
        return w.data

    @classmethod
    def build(
        cls, layer, moe_fmt: str, moe_only: bool = False, o_proj: bool = False
    ) -> dict:
        """moe_only: a QSA layer's MLP half (MLP mixer, router, experts; o_proj: and
        its attention's output projection)."""
        mono = _mono()
        P = mono.packing
        mlp = layer.mlp

        def hc(mod):
            w = mod.input_mix_weight_down_block_inject.weight.data
            r = mod.hc_lowrank
            return P.pack_hc(
                mod.hc_norm.weight.data,
                w[:r],
                mod.input_mix_weight_up.weight.data,
                w[r : r + mod.hc_count],
            )

        experts = routed_experts(mlp.experts)
        w13, w2 = experts.w13_weight.data, experts.w2_weight.data
        E = mono.config.N_EXPERTS
        if moe_fmt == "mxfp4":
            moe = {
                "fmt": "mxfp4",
                "gu": w13[:E].view(torch.uint8),
                "dn": w2[:E].view(torch.uint8),
                "gu_s": experts.w13_weight_scale.data[:E].view(torch.uint8),
                "dn_s": experts.w2_weight_scale.data[:E].view(torch.uint8),
            }
        else:
            moe = {"fmt": "bf16", "gu": w13[:E], "dn": w2[:E]}
        if mlp.shared_expert is not None:
            gate_up = cls.dense(mlp.shared_expert.gate_up_proj)
            inter = gate_up.shape[0] // 2
            shared = P.pack_shared(
                gate_up[:inter], gate_up[inter:], cls.dense(mlp.shared_expert.down_proj)
            )
        else:  # fused into the experts at index E (FSE): bf16 only
            if moe_fmt != "bf16":
                raise ValueError("a fused shared expert in MXFP4")
            shared = {"gu": w13[E], "dn": w2[E]}
        if moe_only:
            w = {
                "hca": hc(layer.attn_hyper_connection),
                "hcm": hc(layer.mlp_hyper_connection),
                "gate": cls.dense(mlp.gate),
                "shared_gate": cls.dense(mlp.shared_expert_gate),
                "o_proj": cls.dense(layer.self_attn.o_proj) if o_proj else None,
            }
            return P.pack_moe_layer(w, moe, shared) | {"hca": w["hca"]}
        att = layer.linear_attn
        w = {
            "hca": hc(layer.attn_hyper_connection),
            "hcm": hc(layer.mlp_hyper_connection),
            "in_proj_qkvz": cls.dense(att.in_proj_qkvz),
            "in_proj_ba": cls.dense(att.in_proj_ba),
            "out_proj": cls.dense(att.out_proj),
            "conv1d": att.conv1d.weight.data,
            "A_log": att.A_log.data,
            "dt_bias": att.dt_bias.data,
            "norm": att.norm.weight.data,
            "gate": cls.dense(mlp.gate),
            "shared_gate": cls.dense(mlp.shared_expert_gate),
        }
        return P.pack_gdn_layer(w, moe, shared)


def routed_experts(experts):
    """The module holding the routed experts' params (MoERunner.routed_experts)."""
    return getattr(experts, "routed_experts", experts)


def moe_format(experts) -> tuple[str | None, str | None]:
    """(format, None) of a layer's routed experts the kernel reads, or (None, why).
    `experts`: the MoE block's FusedMoE / MoERunner."""
    from .mono import config as C

    re_ = routed_experts(experts)
    router = getattr(experts, "router", experts)
    w13 = re_.w13_weight
    if not getattr(w13, "is_shuffled", False):
        return None, "experts not in AITER's shuffled layout"
    top_k = getattr(router, "top_k", C.TOPK)
    if top_k != C.TOPK:
        return None, f"top-{top_k}"
    kind = type(router).__name__
    if (
        "Grouped" in kind
        or "Bias" in kind
        or getattr(router, "use_grouped_topk", False)
    ):
        return None, f"router {kind}"
    if getattr(router, "scoring_func", "softmax") != "softmax":
        return None, f"scoring {router.scoring_func}"
    if not getattr(router, "renormalize", True):
        return None, "top-k weights not renormalized"
    if getattr(router, "e_score_correction_bias", None) is not None:
        return None, "a score correction bias"
    if getattr(experts, "routed_scaling_factor", 1.0) != 1.0:
        return None, f"routed scaling {experts.routed_scaling_factor}"
    if w13.dtype == torch.bfloat16:
        return "bf16", None
    if w13.element_size() == 1 and getattr(re_, "w13_weight_scale", None) is not None:
        return "mxfp4", None
    return None, f"expert weights {w13.dtype}"


# The widest step the launches serve, in rows (requests x verify tokens): at 32 rows
# (8 requests under MTP3) the stock path measured faster, at 16 the launches. The
# full mode's launches also beat it at 20 (5 requests under MTP3).
MAX_ROWS = 16
MAX_ROWS_FULL = 20


class MonoDecode:
    """The specialized decode of one Qwen4ExpModel."""

    def __init__(self, model, vllm_config: VllmConfig):
        from .mono import config as C

        self.model = model
        t = vllm_config.model_config.hf_text_config
        spec = vllm_config.speculative_config
        self.L = 1 if spec is None else spec.num_speculative_tokens + 1
        self.max_reqs = min(C.MAX_R, C.MAX_T // self.L)
        ple = {i - 1 for i in (t.ple_layer_ids or [])}  # 1-based ids
        self.groups = gdn_groups(list(t.layer_types), ple)
        self.in_group = {i for g in self.groups for i in g}
        # launches: (head, GDN layers). head: the QSA layer right before the run,
        # whose MLP half (after its attention) opens the launch; a QSA layer
        # with no GDN run after it is a launch of its own
        kinds = list(t.layer_types)
        heads = {
            i
            for i, k in enumerate(kinds)
            if k != "linear_attention"
            and i - 1 in self.in_group
            and not {i, i + 1} & ple
        }
        self.launches: list[tuple[int | None, list[int]]] = []
        for g in self.groups:
            self.launches.append((g[0] - 1 if g[0] - 1 in heads else None, g))
        firsts = {g[0] for g in self.groups}
        self.launches += [(i, []) for i in sorted(heads) if i + 1 not in firsts]
        self.launches.sort(key=lambda hg: hg[1][0] if hg[1] else cast(int, hg[0]))
        self.heads = {h: li for li, (h, _) in enumerate(self.launches) if h is not None}
        self.launch_of = {g[0]: li for li, (_, g) in enumerate(self.launches) if g}
        self.head_kind: dict[int, str] = {}
        self.runner: Any = None
        self.views: dict[int, dict] = {}
        self.moe_fmt = ""
        self._tables: list[torch.Tensor] = []
        self._cache_key: tuple | None = None
        self._group_layer: dict[int, int] = {}
        # full mode (decided at build): layers, kinds and launches
        self.full = False
        self._precompiled = False
        self.vllm_config = vllm_config
        self.ple_layers = ple

    # ---- load
    def build(self) -> None:
        """Pack the GDN layers' views (after every module's post-load processing,
        before vLLM sizes the KV cache)."""
        reasons = self._full_reasons()
        if not reasons:
            self._build_full()
            return
        logger.warning(
            "Qwen4 monokernel: the split plan (vLLM runs the QSA attention, the "
            "PLE block, the final mixer and the drafter): %s",
            "; ".join(reasons),
        )
        mono = _mono()
        layers = self.model.layers
        fmts, reasons = set(), []
        for i in sorted(self.in_group | set(self.heads)):
            fmt, why = moe_format(layers[i].mlp.experts)
            if why:
                reasons.append(f"layer {i}: {why}")
            fmts.add(fmt)
        if reasons or len(fmts) != 1:
            raise ValueError(
                "Qwen4 monokernel: unsupported MoE: "
                + "; ".join(reasons or [str(fmts)])
            )
        self.moe_fmt = cast(str, fmts.pop())
        self.max_reqs = min(self.max_reqs, MAX_ROWS // self.L)
        for i in sorted(self.in_group):
            self.views[i] = _Views.build(layers[i], self.moe_fmt)
        C = mono.config
        for i in self.heads:
            # qsa: the output gate and o_proj run in the launch too
            att = layers[i].self_attn
            w = att.o_proj.weight
            fold = (
                getattr(att, "use_fused_qsa_prepare", False)
                and w.dtype == torch.bfloat16
                and tuple(w.shape) == (C.HIDDEN, C.GDN_VAL_DIM)
            )
            self.head_kind[i] = "qsa" if fold else "moe"
            self.views[i] = _Views.build(
                layers[i], self.moe_fmt, moe_only=True, o_proj=fold
            )
        dev = next(self.model.parameters()).device
        C, LY = mono.config, mono.layout
        self.runner = mono.runner.MonoRunner(
            dev, max(len(self._plan(h, g)) for h, g in self.launches)
        )
        # spec state indices of each KV cache group of the GDN layers (the hybrid KV
        # cache gives every group its own state slots); kv_group: layer -> group
        n_gdn = len(self.in_group)
        self.sidx = torch.zeros(n_gdn, C.MAX_R, self.L, dtype=torch.int32, device=dev)
        self.kv_group: dict[int, int] = {}
        self.nacc = torch.ones(C.MAX_R, dtype=torch.int32, device=dev)
        self.hin_ssq = torch.zeros(
            C.MAX_T, 4, LY.NPART, dtype=torch.float32, device=dev
        )
        self.hout_ssq = torch.zeros_like(self.hin_ssq)
        nbytes = sum(
            sum(t.numel() * t.element_size() for t in _tensors(v | {"moe": None}))
            for v in self.views.values()
        )
        logger.info(
            "Qwen4 monokernel: %d launches (QSA layer's MLP half, GDN layers) %s, %s "
            "experts, steps of 1-%d requests x %d rows, %.2f GB of packed views",
            len(self.launches),
            self.launches,
            self.moe_fmt,
            self.max_reqs,
            self.L,
            nbytes / 2**30,
        )

    def _tail(self, g: list[int]) -> int | None:
        """The QSA layer after GDN run g whose attention mix closes g's launch."""
        return g[-1] + 1 if g and g[-1] + 1 in self.heads else None

    def _plan(self, h: int | None, g: list[int]) -> list[str]:
        head = [] if h is None else [self.head_kind[h]]
        return head + ["gdn"] * len(g) + ["mix"] * (self._tail(g) is not None)

    # ---- caches and tables
    def _caches(self):
        """Per layer: (conv state view [slots, dim, len], ssm state [slots, HV, V,
        K])."""
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        out = {}
        for i in sorted(self.in_group):
            kv = self.model.layers[i].linear_attn.kv_cache
            conv = kv[0] if is_conv_state_dim_first() else kv[0].transpose(-1, -2)
            out[i] = (conv, kv[1])
        return out

    def _kv_groups(self, md) -> dict[int, int]:
        """GDN layer -> its KV cache group (layers of a group share a metadata
        object; groups numbered in layer order)."""
        ids: dict[int, int] = {}
        out = {}
        for i in sorted(self.in_group):
            m = md[self.model.layers[i].linear_attn.prefix]
            out[i] = ids.setdefault(id(m), len(ids))
        return out

    def _keys(self, R: int, caches) -> list:
        C = _mono().config
        conv, ssm = caches[self.groups[0][0]]
        meta = dict(
            moe=self.moe_fmt,
            conv_slot=conv.stride(0),
            conv_ch=conv.stride(1),
            conv_win=conv.stride(2),
            conv_len=conv.shape[2],
            ssm_slot=ssm.stride(0),
            sidx_row=self.sidx.stride(1),
            ssm_bf16=ssm.dtype == torch.bfloat16,
        )
        return [
            C.MonoBuild(
                plan=",".join(self._plan(h, g)),
                nreq=R,
                ntok=self.L,
                **meta,
            )
            for h, g in self.launches
        ]

    def _bind(self, md) -> None:
        """The pointer tables (built once the KV caches are bound; rebuilt if they
        move, eagerly)."""
        mono = _mono()
        caches = self._caches()
        kv_group = self._kv_groups(md)
        key = (
            tuple((c.data_ptr(), s.data_ptr()) for c, s in caches.values()),
            tuple(kv_group.items()),
        )
        if key == self._cache_key:
            return
        mono.runner.no_capture("binding the GDN caches")
        conv0, ssm0 = next(iter(caches.values()))
        for i, (conv, ssm) in caches.items():
            if conv.stride() != conv0.stride() or ssm.stride() != ssm0.stride():
                raise ValueError(f"Qwen4 monokernel: layer {i}'s GDN caches differ")
            if (
                ssm.dtype not in (torch.float32, torch.bfloat16)
                or conv.dtype != torch.bfloat16
            ):
                raise ValueError(
                    f"Qwen4 monokernel: GDN caches {conv.dtype} {ssm.dtype}"
                )
            if ssm.stride()[1:] != (ssm.shape[2] * ssm.shape[3], ssm.shape[3], 1):
                raise ValueError(f"Qwen4 monokernel: SSM state strides {ssm.stride()}")
        P = mono.packing
        tables = []
        for h, g in self.launches:
            rows = [] if h is None else [P.moe_ptr_row(self.views[h])]
            rows += [
                P.gdn_ptr_row(self.views[i], *caches[i], self.sidx[kv_group[i]])
                for i in g
            ]
            if (tail := self._tail(g)) is not None:
                rows.append(P.mix_ptr_row(self.views[tail]["hca"]))
            rows.append(P.global_ptr_row(self.nacc, self.hin_ssq, self.hout_ssq))
            tables.append(
                torch.tensor(rows, dtype=torch.int64, device=self.sidx.device)
            )
        self._tables = tables
        self._cache_key = key
        self.kv_group = kv_group
        self._group_layer = {}
        for layer, grp in kv_group.items():
            self._group_layer.setdefault(grp, layer)
        self._caches_now = caches
        # every width's launches, compiled in parallel processes (FlyDSL's disk
        # cache); the eager warmup of each graph then only loads them
        precompile(
            k for R in range(1, self.max_reqs + 1) for k in self._keys(R, caches)
        )

    # ---- steps
    def plan(
        self,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
    ) -> Step | None:
        """This step's plan, or None for the stock forward (see the module doc)."""
        if self.full:
            return self._plan_full(positions, input_ids, ngram_context)
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if self.runner is None or not is_forward_context_available():
            return None
        ctx = get_forward_context()
        if ctx.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None
        md = ctx.attn_metadata
        if not isinstance(md, dict):
            return None
        m = cast(
            "GDNAttentionMetadata | None",
            md.get(self.model.layers[self.groups[0][0]].linear_attn.prefix),
        )
        if m is None or m.num_prefills:
            return None
        rows = positions.shape[-1]
        if rows % self.L:
            return None
        # R: the requests of the step, with a FULL graph's pad requests (their state
        # indices NULL_BLOCK_ID: the kernels skip their states)
        R = rows // self.L
        if not 1 <= R <= self.max_reqs:
            return None
        if self.L > 1:
            si, acc = m.spec_state_indices_tensor, m.num_accepted_tokens
            if (
                m.num_decodes
                or not 1 <= m.num_spec_decodes <= R
                or m.num_spec_decode_tokens != m.num_spec_decodes * self.L
                or si is None
                or tuple(si.shape) != (R, self.L)
                or acc is None
                or acc.shape[0] != R
            ):
                return None
        else:
            si = m.non_spec_state_indices_tensor
            if (
                m.num_spec_decodes
                or not 1 <= m.num_decodes <= R
                or si is None
                or tuple(si.shape) != (R,)
            ):
                return None
        if self.layer_caches_unbound():
            return None
        return Step(R, self.L)

    def capture_warmup(self) -> bool:
        """Whether this eager step is a CUDA graph capture's warm-up (every row is
        padding). The PIECEWISE graph of its size captures the stock forward, so
        the stock forward has to run in the warm-up as well: a compiled kernel
        that tunes itself at its first call cannot do so inside a capture."""
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        ctx = get_forward_context()
        return (
            ctx.cudagraph_runtime_mode == CUDAGraphMode.NONE
            and ctx.is_padding is not None
            and bool(ctx.is_padding.all())
        )

    def layer_caches_unbound(self) -> bool:
        kv = self.model.layers[self.groups[0][0]].linear_attn.kv_cache
        return not kv or kv[0].numel() == 0

    def forward(self, step: Step, input_ids, positions, query_start_loc, ngram_context):
        """The model's forward of a planned step (Qwen4ExpModel.forward without
        pipeline / sequence parallelism or deepstack inputs)."""
        if self.full:
            return self._forward_full(step, input_ids)
        from vllm.forward_context import get_forward_context

        from .mono import packing as P

        model = self.model
        md = get_forward_context().attn_metadata
        self._bind(md)
        R, S = step.nreq, step.nreq * step.ntok
        for g, i in self._group_layer.items():
            m = cast("GDNAttentionMetadata", md[model.layers[i].linear_attn.prefix])
            if self.L > 1:
                self.sidx[g, :R].copy_(m.spec_state_indices_tensor)
            else:
                self.sidx[g, :R, 0].copy_(m.non_spec_state_indices_tensor)
        if self.L > 1:
            self.nacc[:R].copy_(m.num_accepted_tokens)
        keys = self._keys(R, self._caches_now)
        h = model.embed_input_ids(input_ids).repeat(1, model.config.hc_count)
        block_output = injection = None
        prev = None
        # a head QSA layer's (attention output, gate logits or None, injection logits)
        head = None

        mixed = None  # the next head layer's (block input, injection logits)

        def launch(li, h):
            nonlocal mixed
            out = torch.empty_like(h)
            mixed = None
            if self._tail(self.launches[li][1]) is not None:
                mixed = (
                    h.new_empty(S, model.config.hidden_size),
                    torch.empty(S, 4, dtype=torch.float32, device=h.device),
                )
            self.runner.launch(
                keys[li],
                h,
                out,
                self._tables[li],
                li,
                *(head or (None, None, None)),
                *(mixed or (None, None)),
            )
            return out

        for i, layer in enumerate(model.layers):
            if i in self.in_group:
                li = self.launch_of.get(i)
                if li is None:
                    continue
                if head is None:
                    if block_output is not None:
                        assert prev is not None
                        h = prev.mlp_hyper_connection.combine(
                            h, block_output, injection
                        )
                        block_output = injection = None
                    if layer.ple is not None:
                        h = layer.ple(h, input_ids, query_start_loc, ngram_context)
                    P.residual_ssq(h, out=self.hin_ssq[:S])
                h = launch(li, h)
                head = None
                prev = model.layers[self.launches[li][1][-1]]
                continue
            if i in self.heads:
                # the layer up to its attention; the launch combines its output
                hc = layer.attn_hyper_connection
                if mixed is not None:
                    x, inj = mixed
                    mixed = None
                elif block_output is not None:
                    h, x, inj = hc.combine_and_mix(h, block_output, injection)
                    block_output = injection = None
                else:
                    h, x, inj = hc.mix(h)
                inj = inj.float().contiguous()
                if self.head_kind[i] == "qsa":
                    attn, gate = layer.self_attn.attend_gated(positions, x)
                    head = (attn.contiguous(), gate.contiguous(), inj)
                else:
                    attn = layer.self_attn(hidden_states=x, positions=positions)
                    head = (attn.contiguous(), None, inj)
                li = self.heads[i]
                if not self.launches[li][1]:
                    h = launch(li, h)
                    head = None
                prev = layer
                continue
            h, block_output, injection = layer(
                hidden_states=h,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            prev = layer
        self.runner.end_step()
        mixer = model.hyper_connection_mixer
        if block_output is None:
            multi_hidden, sample_hidden, _ = mixer.mix(h)
        else:
            multi_hidden, sample_hidden, _ = mixer.combine_and_mix(
                h, block_output, injection
            )
        if model._mtp_hidden_buffer is not None:
            model._mtp_hidden_buffer[: multi_hidden.shape[0]].copy_(multi_hidden)
        return sample_hidden

    # ---- full mode
    def _full_reasons(self) -> list[str]:
        """Why the full plan cannot serve this model (empty: it can)."""
        layers = self.model.layers
        mlen = self.vllm_config.model_config.max_model_len
        reasons = []
        for i, layer in enumerate(layers):
            if layer.layer_type != "linear_attention":
                reasons += _qsa_reasons(i, layer.self_attn, mlen)
            if layer.ple is not None:
                reasons += _ple_reasons(i, layer.ple)
                if i == 0 or layers[i].layer_type != "linear_attention":
                    reasons.append(f"layer {i}: a PLE block the kernel cannot open")
        if self.model.hyper_connection_mixer is None:
            reasons.append("no model-level mixer (pipeline parallelism)")
        if self.L == 1 and self.ple_layers:
            reasons.append("the PLE block without MTP (spec state layout only)")
        return reasons

    def _build_full(self) -> None:
        mono = _mono()
        P = mono.packing
        layers = self.model.layers
        t = self.vllm_config.model_config.hf_text_config
        kinds = ["gdn" if k == "linear_attention" else "att" for k in t.layer_types]
        fmts, reasons = set(), []
        for i in range(len(layers)):
            fmt, why = moe_format(layers[i].mlp.experts)
            if why:
                reasons.append(f"layer {i}: {why}")
            fmts.add(fmt)
        if reasons or len(fmts) != 1:
            raise ValueError(
                "Qwen4 monokernel: unsupported MoE: "
                + "; ".join(reasons or [str(fmts)])
            )
        self.moe_fmt = cast(str, fmts.pop())
        self.max_reqs = min(self.max_reqs, MAX_ROWS_FULL // self.L)
        self.kinds = kinds
        self.flaunches = full_plan(list(t.layer_types), self.ple_layers)
        self.fronts = {
            n: "ple"
            for n, ids in enumerate(self.flaunches)
            if ids[0] in self.ple_layers
        }
        self.preludes = {n - 1 for n in self.fronts}
        for i, k in enumerate(kinds):
            self.views[i] = (
                _Views.build(layers[i], self.moe_fmt)
                if k == "gdn"
                else _att_views(layers[i], self.moe_fmt)
            )
        self.ple_views = {i: P.pack_ple(layers[i].ple) for i in sorted(self.ple_layers)}
        self.final_views = _mixer_views(self.model.hyper_connection_mixer)
        dev = next(self.model.parameters()).device
        C, LY = mono.config, mono.layout
        nseg = LY.nseg_for(self.vllm_config.model_config.max_model_len)
        self.runner = mono.runner.MonoRunner(
            dev, max(len(ids) for ids in self.flaunches), nseg=nseg
        )
        n_gdn = sum(k == "gdn" for k in kinds)
        self.sidx = torch.zeros(n_gdn, C.MAX_R, self.L, dtype=torch.int32, device=dev)
        self.nacc = torch.ones(C.MAX_R, dtype=torch.int32, device=dev)
        # the streams' sum-of-squares partials: [2] the embedding's, [n % 2] launch
        # n's output's (back-to-back launches read the previous launch's)
        self.ssq = torch.zeros(3, C.MAX_T, 4, LY.NPART, dtype=torch.float32, device=dev)
        self.hin_ssq = self.ssq[2]
        # launch n's output streams by parity, the final mixer's output, the PLE
        # n-gram rows
        self.h_out = torch.empty(2, C.MAX_T, C.HC_DIM, dtype=torch.bfloat16, device=dev)
        self.x_out = torch.empty(C.MAX_T, C.HIDDEN, dtype=torch.bfloat16, device=dev)
        self.ple_emb = torch.empty(
            C.MAX_T, LY.PLE_DIM, dtype=torch.bfloat16, device=dev
        )
        self.qsa = _QsaGeometry(self.L, nseg)
        self.tcache = _TableCache()
        self.full = True
        nbytes = sum(
            sum(t.numel() * t.element_size() for t in _tensors(v | {"moe": None}))
            for v in self.views.values()
        )
        logger.info(
            "Qwen4 monokernel: %d launches %s (QSA layers, PLE block and final mixer "
            "in the launches), %s experts, steps of 1-%d requests x %d rows, %.2f GB "
            "of packed views",
            len(self.flaunches),
            self.flaunches,
            self.moe_fmt,
            self.max_reqs,
            self.L,
            nbytes / 2**30,
        )

    def repack(self) -> int:
        """A weight reload: re-pack every view into the tensors packed at build, so
        the pointer tables and captured CUDA graphs keep their addresses. Returns the
        bytes written."""
        P = _mono().packing
        layers = self.model.layers
        n = 0
        with torch.inference_mode():
            if self.full:
                for i, k in enumerate(self.kinds):
                    new = (
                        _Views.build(layers[i], self.moe_fmt)
                        if k == "gdn"
                        else _att_views(layers[i], self.moe_fmt)
                    )
                    n += _refill(self.views[i], new, f"views[{i}]")
                for i in self.ple_views:
                    n += _refill(
                        self.ple_views[i], P.pack_ple(layers[i].ple), f"ple_views[{i}]"
                    )
                n += _refill(
                    self.final_views,
                    _mixer_views(self.model.hyper_connection_mixer),
                    "final_views",
                )
            else:
                for i in sorted(self.in_group):
                    new = _Views.build(layers[i], self.moe_fmt)
                    n += _refill(self.views[i], new, f"views[{i}]")
                for i in self.heads:
                    new = _Views.build(
                        layers[i],
                        self.moe_fmt,
                        moe_only=True,
                        o_proj=self.head_kind[i] == "qsa",
                    )
                    n += _refill(self.views[i], new, f"views[{i}]")
        torch.accelerator.synchronize()
        logger.info("Qwen4 monokernel: re-packed %.2f GB of views", n / 2**30)
        return n

    def _full_keys(self, R: int, caches) -> list:
        C = _mono().config
        conv, ssm = caches
        geom = self.qsa.geom or {}
        meta = dict(
            moe=self.moe_fmt,
            conv_slot=conv.stride(0),
            conv_ch=conv.stride(1),
            conv_win=conv.stride(2),
            conv_len=conv.shape[2],
            ssm_slot=ssm.stride(0),
            sidx_row=self.sidx.stride(1),
            ssm_bf16=ssm.dtype == torch.bfloat16,
            **geom,
        )
        n = len(self.flaunches)
        return [
            C.MonoBuild(
                plan=",".join(self.kinds[i] for i in ids),
                nreq=R,
                ntok=self.L,
                final_mix=li == n - 1,
                front=self.fronts.get(li, ""),
                prelude=li in self.preludes,
                **meta,
            )
            for li, ids in enumerate(self.flaunches)
        ]

    def _plan_full(self, positions, input_ids, ngram_context) -> Step | None:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if self.runner is None or not is_forward_context_available():
            return None
        ctx = get_forward_context()
        if ctx.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None
        md = ctx.attn_metadata
        if not isinstance(md, dict):
            return None
        layers = self.model.layers
        g0 = next(i for i, k in enumerate(self.kinds) if k == "gdn")
        m = cast("GDNAttentionMetadata | None", md.get(layers[g0].linear_attn.prefix))
        if m is None or m.num_prefills:
            return None
        rows = positions.shape[-1]
        if rows % self.L:
            return None
        R = rows // self.L
        if not 1 <= R <= self.max_reqs:
            return None
        if self.L > 1:
            si, acc = m.spec_state_indices_tensor, m.num_accepted_tokens
            if (
                m.num_decodes
                or not 1 <= m.num_spec_decodes <= R
                or m.num_spec_decode_tokens != m.num_spec_decodes * self.L
                or si is None
                or tuple(si.shape) != (R, self.L)
                or acc is None
                or acc.shape[0] != R
            ):
                return None
        else:
            si = m.non_spec_state_indices_tensor
            if (
                m.num_spec_decodes
                or not 1 <= m.num_decodes <= R
                or si is None
                or tuple(si.shape) != (R,)
            ):
                return None
        if self.layer_caches_unbound():
            return None
        if (
            input_ids is None
            or input_ids.dtype != torch.int32
            or not input_ids.is_contiguous()
        ):
            return None
        # per QSA layer: caches + metadata
        att = {}
        seq = None
        for i, k in enumerate(self.kinds):
            if k != "att":
                continue
            got = self.qsa.caches(layers[i].self_attn, md, R)
            if got is None:
                return None
            att[i], seq = got
        pos = (
            positions if positions.dim() == 2 else positions.unsqueeze(0).expand(3, -1)
        )
        if pos.dtype != torch.int64 or pos.stride(-1) != 1:
            return None
        cos = layers[next(iter(att))].self_attn.rotary_emb.cos_sin_cache
        C, LY = _mono().config, _mono().layout
        ple = {}
        for i in self.ple_layers:
            pm: Any = md.get(layers[i].ple.prefix)
            if (
                pm is None
                or getattr(pm, "num_prefills", True)
                or getattr(pm, "num_decodes", True)
                or not getattr(pm, "num_spec_decodes", 0)
                or pm.spec_state_indices_tensor is None
                or getattr(pm, "num_accepted_tokens", None) is None
                or pm.spec_query_len != self.L
            ):
                return None
            slots, nacc = pm.spec_state_indices_tensor, pm.num_accepted_tokens
            st = layers[i].ple.kv_cache[0]
            if (
                slots.dtype != torch.int32
                or slots.shape[0] < R
                or nacc.dtype != torch.int32
                or nacc.shape[0] < R
                or st.dtype != torch.bfloat16
                or tuple(st.shape[1:]) != (LY.PLE_STATE_LEN + self.L - 1, C.HC_DIM)
                or st.stride()[1:] != (C.HC_DIM, 1)
                or ngram_context is None
                or ngram_context.dtype != torch.int32
                or ngram_context.stride() != (LY.NGRAM_CTX, 1)
            ):
                return None
            ple[i] = {"state": st, "slots": slots, "nacc": nacc}
        glob = {"pos": pos, "seq": seq, "cos": cos, "ids": input_ids}
        if ngram_context is not None and ple:
            glob["ngram_ctx"] = ngram_context
        self._bind_full(md)
        key = (R, _ptrs({"att": att, "ple": ple, "glob": glob}), self._cache_key)
        tables = self.tcache.get(key, lambda: self._tables_full(R, att, ple, glob))
        return Step(R, self.L, tables)

    def _bind_full(self, md) -> None:
        """The GDN caches and their KV cache groups (rebuilt when they move)."""
        caches = self._caches_full()
        kv_group = {}
        ids: dict[int, int] = {}
        for i in caches:
            kv_group[i] = ids.setdefault(
                id(md[self.model.layers[i].linear_attn.prefix]), len(ids)
            )
        key = (
            tuple((c.data_ptr(), s.data_ptr()) for c, s in caches.values()),
            tuple(kv_group.items()),
        )
        if key == self._cache_key:
            return
        _mono().runner.no_capture("binding the GDN caches")
        self._caches_now = caches
        self.kv_group = kv_group
        self._group_layer = {}
        for layer, grp in kv_group.items():
            self._group_layer.setdefault(grp, layer)
        self._cache_key = key

    def _caches_full(self):
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        out = {}
        for i, k in enumerate(self.kinds):
            if k != "gdn":
                continue
            kv = self.model.layers[i].linear_attn.kv_cache
            conv = kv[0] if is_conv_state_dim_first() else kv[0].transpose(-1, -2)
            out[i] = (conv, kv[1])
        return out

    def _tables_full(self, R, att, ple, glob) -> list:
        mono = _mono()
        P, LY = mono.packing, mono.layout
        caches = self._caches_now
        tables = []
        n = len(self.flaunches)
        for li, ids in enumerate(self.flaunches):
            rows = []
            for i in ids:
                if self.kinds[i] == "gdn":
                    conv, ssm = caches[i]
                    row = P.gdn_ptr_row(
                        self.views[i], conv, ssm, self.sidx[self.kv_group[i]]
                    )
                    if i in ple and li in self.fronts:
                        P.ple_ptr_row(row, self.ple_views[i], ple[i])
                    rows.append(row)
                else:
                    rows.append(P.att_ptr_row(self.views[i], att[i]))
            extra = {
                LY.G_POS: glob["pos"],
                LY.G_POS_STRIDE: glob["pos"].stride(0),
                LY.G_SEQ: glob["seq"],
                LY.G_COS: glob["cos"],
                LY.G_FIN_OUT: self.x_out,
                LY.G_INPUT_IDS: glob["ids"],
                LY.G_PLE_EMB: self.ple_emb,
            }
            if li in self.preludes:
                pv = self.ple_views[self.flaunches[li + 1][0]]
                extra |= {
                    LY.G_NGRAM_CTX: glob["ngram_ctx"],
                    LY.G_NGRAM_META: pv["meta"],
                    LY.G_NGRAM_W: pv["table"],
                }
            hin = self.ssq[2 if li == 0 else (li - 1) % 2]
            rows.append(P.global_ptr_row(self.nacc, hin, self.ssq[li % 2], extra))
            if li == n - 1:
                rows.append(P.mix_ptr_row(self.final_views))
            tables.append(
                torch.tensor(rows, dtype=torch.int64, device=self.sidx.device)
            )
        if not self._precompiled:
            mono.runner.no_capture("compiling the launches")
            # every width's launches, compiled in parallel processes (FlyDSL's disk
            # cache); the eager warmup of each graph then only loads them
            conv0 = next(iter(caches.values()))
            precompile(
                k
                for r in range(1, self.max_reqs + 1)
                for k in self._full_keys(r, conv0)
            )
            self._precompiled = True
        return tables

    def _forward_full(self, step: Step, input_ids) -> torch.Tensor:
        from vllm.forward_context import get_forward_context

        model = self.model
        md = get_forward_context().attn_metadata
        R, S = step.nreq, step.nreq * step.ntok
        for g, i in self._group_layer.items():
            m = cast("GDNAttentionMetadata", md[model.layers[i].linear_attn.prefix])
            if self.L > 1:
                self.sidx[g, :R].copy_(m.spec_state_indices_tensor)
            else:
                self.sidx[g, :R, 0].copy_(m.non_spec_state_indices_tensor)
        if self.L > 1:
            self.nacc[:R].copy_(m.num_accepted_tokens)
        keys = self._full_keys(R, next(iter(self._caches_now.values())))
        h = model.embed_input_ids(input_ids).repeat(1, model.config.hc_count)
        _mono().packing.residual_ssq(h, out=self.hin_ssq[:S])
        assert step.tables is not None
        for li in range(len(self.flaunches)):
            out = self.h_out[li % 2, :S]
            self.runner.launch(keys[li], h, out, step.tables[li], li)
            h = out
        self.runner.end_step()
        if model._mtp_hidden_buffer is not None:
            model._mtp_hidden_buffer[:S].copy_(h)
        return self.x_out[:S]


# ---------------------------------------------------------------------------
# Full mode: the QSA layers run whole in the launches (``att``), the PLE block and
# the model-level mixer too, and the MTP drafter's steps are launches of their own
# (``MonoDraft``). A launch ends at each QSA layer and starts at the PLE layer
# (``[0] [1, 2, 3] [4 .. 7] ... [36 .. 39] + final mixer``); vLLM's modules run the
# embedding only.

# eager steps' tables kept besides the captured ones
_EAGER_TABLES = 64


def full_plan(layer_types: list[str], ple_layers: set[int]) -> list[list[int]]:
    """The full-mode launches: every decoder layer, a launch ending at each QSA layer
    and one starting at each PLE layer."""
    runs: list[list[int]] = []
    cur: list[int] = []
    for i, kind in enumerate(layer_types):
        if i in ple_layers and cur:
            runs.append(cur)
            cur = []
        cur.append(i)
        if kind != "linear_attention":
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


def _qsa_reasons(i: int, attn, max_model_len: int) -> list[str]:
    """What the full mode assumes of a loaded QSA layer."""
    from .mono import layout as LY

    idx = attn.indexer
    checks = (
        (not getattr(attn, "use_fused_qsa_prepare", False), "no fused QSA prepare"),
        (attn.kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"),
         f"a {attn.kv_cache_dtype} main KV cache"),
        (getattr(idx, "indexer_dtype", None)
         not in (torch.float8_e4m3fn, torch.bfloat16),
         "the compressed index keys' dtype"),
        ((idx.index_n_heads, idx.index_head_dim, idx.compress_ratio, idx.token_topk)
         != (LY.IDX_HQ, LY.IDX_D, 4, 2048), "the index geometry"),
        ((attn.num_heads, attn.num_kv_heads, attn.head_dim)
         != (LY.QSA_HQ, LY.QSA_HKV, LY.QSA_D), "the attention heads"),
        (attn.rotary_emb.rotary_dim != LY.QSA_ROT, "the rotary dims"),
        (not attn.rotary_emb.is_neox_style, "non-neox RoPE"),
        (max_model_len > LY.MAX_CTX_LIMIT, f"max_model_len past {LY.MAX_CTX_LIMIT}"),
    )  # fmt: skip
    return [f"layer {i}: {why}" for bad, why in checks if bad]


def _ple_reasons(i: int, ple) -> list[str]:
    """What the full mode assumes of a loaded PLE block."""
    from .mono import config as C
    from .mono import layout as LY
    from .mono.packing import ple_table

    emb = ple.ple_embedding
    w = ple_table(emb.ngram_embedding)
    table = f"{emb.ngram_embedding.weight.dtype} {emb.ngram_embedding.weight.device}"
    checks = (
        (getattr(ple, "use_sequence_parallel", False), "sequence parallelism"),
        (emb.ngram_heads != LY.NGRAM_HEADS or emb.head_dim != LY.NGRAM_DIM,
         "the n-gram heads"),
        (emb.heads_per_ngram != LY.HEADS_PER_NGRAM
         or emb.ngram_size != LY.NGRAM_CTX + 1, "the n-gram geometry"),
        (w is None or w.dtype != torch.bfloat16, f"a {table} n-gram table"),
        (ple.conv_kernel_size != LY.PLE_KS or ple.short_conv_dilation != LY.PLE_DIL,
         "the short-conv geometry"),
        (ple.norm_key.eps != C.EPS or ple.norm_key.group_size != C.HIDDEN,
         "the PLE norms"),
        (ple.kv_proj.weight.dtype != torch.bfloat16
         or tuple(ple.kv_proj.weight.shape) != (LY.PLE_ROWS, LY.PLE_DIM),
         "kv_proj"),
    )  # fmt: skip
    return [f"layer {i} PLE: {why}" for bad, why in checks if bad]


def _att_views(layer, moe_fmt: str) -> dict:
    """A QSA layer's views (run whole in a launch)."""
    half = _Views.build(layer, moe_fmt, moe_only=True)
    a = layer.self_attn
    return _mono().packing.pack_att_layer(
        {
            "hca": half["hca"],
            "hcm": half["hcm"],
            "qkv_proj": _Views.dense(a.qkv_proj),
            "index_qk_proj": _Views.dense(a.indexer.index_qk_proj),
            "o_proj": _Views.dense(a.o_proj),
            "q_norm": a.q_norm.weight.data,
            "k_norm": a.k_norm.weight.data,
            "index_q_norm": a.indexer.q_layernorm.weight.data,
            "index_k_norm": a.indexer.k_layernorm.weight.data,
            "gate": _Views.dense(layer.mlp.gate),
            "shared_gate": _Views.dense(layer.mlp.shared_expert_gate),
        },
        half["moe"],
        half["shared"],
    )


def _mixer_views(mixer) -> dict:
    """The model-level (or a drafter's) hyper-connection mixer, no combine."""
    return _mono().packing.pack_hc(
        mixer.hc_norm.weight.data,
        _Views.dense(mixer.input_mix_weight_down),
        _Views.dense(mixer.input_mix_weight_up),
        None,
    )


class _QsaGeometry:
    """The QSA cache geometry the full-mode launches are built for, fixed at the
    first bound step; and the step's QSA caches / metadata of a layer."""

    def __init__(self, L: int, nseg: int):
        self.L = L
        self.nseg = nseg
        self.geom: dict | None = None

    def caches(self, attn, md: dict, R: int):
        """(cache row, seq_lens) of QSA layer `attn` this step, or None."""
        from .mono import layout as LY

        idx = attn.indexer
        main = md.get(attn.layer_name)
        raw = md.get(idx.raw_key_cache.prefix)
        comp = md.get(idx.compressed_key_cache.prefix)
        if main is None or raw is None or comp is None:
            return None
        if raw.num_prefills or comp.num_prefills or comp.decode_query_len != self.L:
            return None
        kv = attn.kv_cache
        rk, ck = idx.raw_key_cache.kv_cache, idx.compressed_key_cache.kv_cache
        if kv is None or kv.dim() != 4 or rk.dim() != 4 or ck.dim() != 4:
            return None
        geom = {
            "kv_page": kv.shape[2],
            "comp_page": ck.shape[1],
            "raw_row": rk.shape[-1],
            "rope_in_ring": bool(idx.raw_key_cache.cache_rope_positions),
            "kv_bf16": kv.dtype == torch.bfloat16,
            "idx_bf16": ck.dtype == torch.bfloat16,
            "nseg": self.nseg,
        }
        if self.geom is None:
            ok = (
                kv.dtype in (torch.uint8, torch.bfloat16)
                and ck.dtype in (torch.uint8, torch.float8_e4m3fn, torch.bfloat16)
                and kv.shape[1] == LY.QSA_HKV
                and kv.shape[3] == 2 * LY.QSA_D
                and kv.stride()[1:] == (2 * LY.QSA_D, LY.QSA_HKV * 2 * LY.QSA_D, 1)
                and rk.shape[1] == LY.RING
                and rk.stride()[1:] == (rk.shape[-1], rk.shape[-1], 1)
                and ck.stride()[1:] == (LY.IDX_D, LY.IDX_D, 1)
                and getattr(attn, "_k_scale_float", 1.0) == 1.0
                and getattr(attn, "_v_scale_float", 1.0) == 1.0
            )
            if not ok:
                raise ValueError(
                    "Qwen4 monokernel: unexpected QSA cache layouts "
                    f"{kv.dtype} {tuple(kv.shape)} {kv.stride()}, {tuple(rk.shape)} "
                    f"{rk.stride()}, {tuple(ck.shape)} {ck.stride()}"
                )
            self.geom = geom
            logger.info("Qwen4 monokernel: QSA caches %s", geom)
        elif geom != self.geom:
            return None
        T = R * self.L
        for t in (main.slot_mapping, raw.slot_mapping, comp.slot_mapping):
            if t.dtype != torch.int64 or t.shape[0] < T:
                return None
        for t in (main.block_table, raw.block_table, comp.block_table):
            if t.dtype != torch.int32 or t.shape[0] < R or t.stride(1) != 1:
                return None
        seq = comp.seq_lens
        if seq.dtype != torch.int32 or seq.shape[0] < R:
            return None
        row = {
            "kv": kv,
            "raw": rk,
            "comp": ck,
            "bt": main.block_table,
            "cbt": comp.block_table,
            "rbt": raw.block_table,
            "slot": main.slot_mapping,
            "rslot": raw.slot_mapping,
            "cslot": comp.slot_mapping,
        }
        return row, seq


class _TableCache:
    """Pointer tables built at a step's first eager forward and kept by the addresses
    they hold, so a CUDA graph replays them."""

    def __init__(self):
        self.tables: dict = {}
        self.captured: set = set()

    def get(self, key, build):
        from .mono import runner

        got = self.tables.get(key)
        if torch.cuda.is_current_stream_capturing():
            if got is None:
                runner.no_capture("building the pointer tables of a new batch")
            self.captured.add(key)
        if got is not None:
            return got
        runner.no_capture("building the pointer tables")
        got = build()
        if len(self.tables) >= _EAGER_TABLES + len(self.captured):
            for k in [k for k in self.tables if k not in self.captured]:
                del self.tables[k]
        self.tables[key] = got
        return got


def _ptrs(d: dict):
    return tuple(
        (k, v.data_ptr()) if isinstance(v, torch.Tensor) else (k, _ptrs(v))
        for k, v in sorted(d.items())
    )


class MonoDraft:
    """The MTP drafter's steps as launches of its QSA layer, input fusion and final
    mixer (full mode): the draft prefill of R requests x L (the target's verify
    batch) and the decode steps of R x 1. The launches select their own top-k at
    every draft step (no index sharing across the steps)."""

    def __init__(self, mtp, vllm_config: VllmConfig):
        mono = _mono()
        C, LY, P = mono.config, mono.layout, mono.packing
        self.model = mtp
        spec = vllm_config.speculative_config
        assert spec is not None
        L = spec.num_speculative_tokens + 1
        self.max_reqs = min(C.MAX_R, MAX_ROWS_FULL // L)
        layer = mtp.layers[0]
        reasons = []
        if len(mtp.layers) != 1 or layer.layer_type == "linear_attention":
            reasons.append("an MTP drafter other than one QSA layer")
        else:
            reasons += _qsa_reasons(
                0, layer.self_attn, vllm_config.model_config.max_model_len
            )
        if mtp.use_hc_sequence_parallel:
            reasons.append("HC sequence parallelism")
        for n in (mtp.pre_fc_norm_embedding, mtp.pre_fc_norm_hidden):
            if n.variance_epsilon != C.EPS:
                reasons.append("the input norms' eps")
        for fc in (mtp.fc_embedding, mtp.fc_hidden):
            if tuple(fc.weight.shape) != (C.HIDDEN, C.HIDDEN):
                reasons.append(f"fc weight {tuple(fc.weight.shape)}")
        fmt, why = moe_format(layer.mlp.experts)
        if why:
            reasons.append(why)
        if reasons:
            raise ValueError("Qwen4 monokernel drafter: " + "; ".join(reasons))
        assert fmt is not None
        self.moe_fmt = fmt
        self.views = _att_views(layer, fmt)
        self.final_views = _mixer_views(mtp.hyper_connection_mixer)
        self.fusion = P.pack_mtp_fusion(mtp)
        dev = layer.mlp.gate.weight.device
        nseg = LY.nseg_for(vllm_config.model_config.max_model_len)
        self.runner = mono.runner.MonoRunner(dev, 1, nseg=nseg)
        self.geoms = {n: _QsaGeometry(n, nseg) for n in sorted({L, 1})}
        self.tcache = _TableCache()
        self.nacc = torch.ones(C.MAX_R, dtype=torch.int32, device=dev)
        self.ssq = torch.zeros(2, C.MAX_T, 4, LY.NPART, dtype=torch.float32, device=dev)
        # the multi-stream outputs by parity (a step's input is the last's output)
        self.h_out = torch.empty(2, C.MAX_T, C.HC_DIM, dtype=torch.bfloat16, device=dev)
        self.x_out = torch.empty(C.MAX_T, C.HIDDEN, dtype=torch.bfloat16, device=dev)
        self._precompiled = False
        logger.info("Qwen4 monokernel: the MTP drafter's steps as launches")

    def repack(self) -> int:
        """A weight reload: re-pack the QSA layer, final mixer and input fusion in
        place (see `MonoDecode.repack`). Returns the bytes written."""
        P = _mono().packing
        n = 0
        with torch.inference_mode():
            n += _refill(
                self.views, _att_views(self.model.layers[0], self.moe_fmt), "views"
            )
            n += _refill(
                self.final_views,
                _mixer_views(self.model.hyper_connection_mixer),
                "final_views",
            )
            n += _refill(self.fusion, P.pack_mtp_fusion(self.model), "fusion")
        torch.accelerator.synchronize()
        logger.info("Qwen4 monokernel drafter: re-packed %.2f GB", n / 2**30)
        return n

    def _key(self, R: int, n: int):
        C = _mono().config
        return C.MonoBuild(
            plan="att",
            nreq=R,
            ntok=n,
            moe=self.moe_fmt,
            conv_len=C.GDN_CONV_K - 1 + n - 1,
            final_mix=True,
            front="mtp",
            **(self.geoms[n].geom or {}),
        )

    def plan(self, positions, input_ids, hidden_states) -> Step | None:
        """This draft step's launch, or None for vLLM's drafter forward: a uniform
        decode (the draft prefill of a verify, or a decode step) of at most
        `max_reqs` requests, eager or a FULL graph."""
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        C = _mono().config
        if not is_forward_context_available():
            return None
        ctx = get_forward_context()
        if ctx.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None
        md = ctx.attn_metadata
        if not isinstance(md, dict):
            return None
        attn = self.model.layers[0].self_attn
        comp = md.get(attn.indexer.compressed_key_cache.prefix)
        n = getattr(comp, "decode_query_len", 0)
        if n not in self.geoms:
            return None
        T = positions.shape[-1]
        if T % n or not 1 <= T // n <= self.max_reqs:
            return None
        R = T // n
        got = self.geoms[n].caches(attn, md, R)
        if got is None:
            return None
        cache, seq = got
        for g in self.geoms.values():
            g.geom = g.geom or self.geoms[n].geom
        pos = (
            positions if positions.dim() == 2 else positions.unsqueeze(0).expand(3, -1)
        )
        if (
            pos.dtype != torch.int64
            or pos.stride(-1) != 1
            or input_ids is None
            or input_ids.dtype != torch.int32
            or not input_ids.is_contiguous()
            or hidden_states is None
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.shape[0] < T
            or hidden_states.stride() != (C.HC_DIM, 1)
        ):
            return None
        # the output stream not aliasing the input
        par = int(hidden_states.data_ptr() == self.h_out[0].data_ptr())
        glob = {
            "pos": pos,
            "seq": seq,
            "ids": input_ids,
            "hin": hidden_states,
            "out": self.h_out[par],
        }
        key = (R, n, _ptrs({"att": cache, "glob": glob}))
        tables = self.tcache.get(key, lambda: self._tables(R, n, cache, glob))
        return Step(R, n, tables + [glob["out"]])

    def _tables(self, R, n, cache, glob) -> list:
        mono = _mono()
        P, LY = mono.packing, mono.layout
        f = self.fusion
        extra = {
            LY.G_POS: glob["pos"],
            LY.G_POS_STRIDE: glob["pos"].stride(0),
            LY.G_SEQ: glob["seq"],
            LY.G_COS: self.model.layers[0].self_attn.rotary_emb.cos_sin_cache,
            LY.G_FIN_OUT: self.x_out,
            LY.G_INPUT_IDS: glob["ids"],
            LY.G_MTP_HIN: glob["hin"],
            LY.G_EMBED_W: f["embed"],
            LY.G_MTP_FE: f["fe"],
            LY.G_MTP_FH: f["fh"],
            LY.G_MTP_NE: f["ne"],
            LY.G_MTP_NH: f["nh"],
        }
        rows = [
            P.att_ptr_row(self.views, cache),
            P.global_ptr_row(self.nacc, self.ssq[0], self.ssq[1], extra),
            P.mix_ptr_row(self.final_views),
        ]
        if not self._precompiled:
            mono.runner.no_capture("compiling the drafter's launches")
            precompile(
                self._key(r, m) for m in self.geoms for r in range(1, self.max_reqs + 1)
            )
            self._precompiled = True
        return [torch.tensor(rows, dtype=torch.int64, device=self.nacc.device)]

    def forward(self, step: Step, hidden_states) -> tuple[torch.Tensor, torch.Tensor]:
        """`Qwen4ExpMultiTokenPredictor.forward` of a planned step: (the sampled
        stream, the multi-stream state)."""
        assert step.tables is not None
        table, out = step.tables
        S = step.nreq * step.ntok
        out = out[:S]
        self.runner.launch(
            self._key(step.nreq, step.ntok), hidden_states[:S], out, table, 0
        )
        self.runner.end_step()
        return self.x_out[:S], out


def _compile_key(key) -> None:
    from vllm.models.qwen4_exp.amd.specialized_decode.mono import kernel, runner

    runner.ensure_writable_flydsl_cache()
    runner.compile_only(kernel.build_qwen4_mono_kernel(key))


def precompile(keys) -> None:
    """Compile `keys` in up to 16 processes (FlyDSL's compile-only mode, to its
    disk cache); in this process when it is daemonic (e.g. an engine worker
    started by a Ray actor), as a daemonic process cannot have children."""
    import multiprocessing
    import time
    from concurrent.futures import ProcessPoolExecutor

    keys = list(dict.fromkeys(keys))
    t0 = time.perf_counter()
    if multiprocessing.current_process().daemon:
        for key in keys:
            _compile_key(key)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(min(16, len(keys)), mp_context=ctx) as ex:
            list(ex.map(_compile_key, keys))
    logger.info(
        "Qwen4 monokernel: compiled %d launches in %.0f s",
        len(keys),
        time.perf_counter() - t0,
    )


def _refill(old, new, path: str) -> int:
    """Copy the freshly packed views `new` into the views `old` packed at build,
    leaf by leaf; returns the bytes written. A leaf that aliases a vLLM param
    whose storage a reload replaced still gets its new values, as the copy lands
    in the storage the launches read."""
    if isinstance(old, torch.Tensor):
        if not isinstance(new, torch.Tensor) or (old.shape, old.dtype) != (
            new.shape,
            new.dtype,
        ):
            raise ValueError(f"Qwen4 monokernel reload: {path} changed layout")
        if old.data_ptr() == new.data_ptr():
            return 0
        old.copy_(new)
        return old.numel() * old.element_size()
    if isinstance(old, dict):
        if not isinstance(new, dict) or old.keys() != new.keys():
            raise ValueError(f"Qwen4 monokernel reload: {path} keys changed")
        return sum(_refill(old[k], new[k], f"{path}.{k}") for k in old)
    if isinstance(old, (list, tuple)):
        if not isinstance(new, (list, tuple)) or len(old) != len(new):
            raise ValueError(f"Qwen4 monokernel reload: {path} length changed")
        return sum(
            _refill(o, x, f"{path}[{i}]") for i, (o, x) in enumerate(zip(old, new))
        )
    if old != new:
        raise ValueError(
            f"Qwen4 monokernel reload: {path} changed ({old!r} -> {new!r})"
        )
    return 0


def _tensors(v):
    if isinstance(v, torch.Tensor):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from _tensors(x)


def build_specialized_decode(model, vllm_config: VllmConfig) -> MonoDecode | None:
    """The model's MonoDecode under `--monokernel` (None without it); raises with
    every reason the deployment is unsupported."""
    kc = getattr(vllm_config, "kernel_config", None)
    if kc is None or not getattr(kc, "monokernel", False):
        return None
    reasons = unsupported(vllm_config)
    if reasons:
        raise ValueError(
            "--monokernel (Qwen4-35B specialized decode) does not support: "
            + "; ".join(reasons)
        )
    return MonoDecode(model, vllm_config)
