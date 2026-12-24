# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA runs (``VLLM_KIMI_SD_RUN``): consecutive KDA layers of a step as ONE
persistent launch, the KDA run kernel (``mono/run.py``), instead of a K1 and a
K2 launch a layer (``layers.WholeLayer``).

- Grouping (``run_groups``): the model's kernel layers in order; consecutive
  KDA layers form a run of 2 .. ``VLLM_KIMI_SD_RUN`` layers that share one
  build. A block-write layer starts a run (or, while the run kernel has no
  prefix restart, keeps its own launches); a layer the stock loop reads the
  stream after (an aux hidden state) ends its run.
- Launch: the run's first layer (``KdaRun``) issues the whole run and returns
  what its last layer would; the others (``RunMember``) pass their inputs on.
  Nothing between the layers of a run exists outside the kernel.
- Descriptor tables (``RunTables``): a row a layer (``run.row_words``). A row
  holds addresses of the step's tensors (the prefix, the block bank, the delta
  in, the out), which a CUDA graph fixes at capture: a table belongs to one
  launch of one graph. It is taken at capture and written once, when the
  capture is over (a host-to-device copy cannot run in a capture), before the
  graph's first replay (``SpecializedDecode.before_step``). An eager launch
  writes its run's own table when a row changed.
- Fallbacks, each one log line: a deployment the run kernel does not serve, a
  build that does not compile on every TP rank (its runs keep the separate
  launches), a step without a pending delta.
"""

from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.runtime import WHOLE

if TYPE_CHECKING:
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import Step
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import WholeLayer

logger = init_logger(__name__)

ON = "Kimi-K3 specialized decode: KDA run kernel on"
STUB = "Kimi-K3 specialized decode: KDA run stub on"
OFF = "Kimi-K3 specialized decode: KDA run kernel off"


def run_limit() -> int:
    """``VLLM_KIMI_SD_RUN``: the most KDA layers a launch; under 2: no runs.
    Unset: ``levers.switch`` (3 in the measured conc 1 deployment, else 0)."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import switch

    n = int(switch("VLLM_KIMI_SD_RUN"))
    return n if n >= 2 else 0


_NOT_OVERRIDABLE = frozenset(
    ("tokens", "qlen", "nblocks", "state_len", "bw", "dbg", "timeline", "tiled")
)


def build_overrides(names) -> dict[str, int]:
    """``VLLM_KIMI_SD_RUN_BUILD`` ("late=2,tail=1"): fields of the served
    ``RunBuild`` (``names``: the fields it has)."""
    import vllm.envs as envs

    # the served step's shape (the layers' rows, blocks, conv state, which
    # layer writes a block) and the checks-only stores / timeline are not
    # build knobs: their buffers are sized and laid out by the runner
    names = set(names) - _NOT_OVERRIDABLE
    out: dict[str, int] = {}
    for item in filter(None, envs.VLLM_KIMI_SD_RUN_BUILD.replace(" ", "").split(",")):
        name, _, value = item.partition("=")
        if name not in names or not value.lstrip("-").isdigit():
            raise ValueError(
                f"VLLM_KIMI_SD_RUN_BUILD: {item!r} (name=int of {sorted(names)})"
            )
        out[name] = int(value)
    return out


def run_groups(
    kinds: dict[int, str],
    limit: int,
    writes=(),
    breaks=(),
    same=None,
    write_first: bool = False,
) -> list[tuple[int, ...]]:
    """The runs of a step: tuples of consecutive KDA layers, 2 .. ``limit`` each.

    ``kinds``: ``runtime.layer_kinds`` (kernel layer -> kind). ``writes``: the
    block-write layers; one starts a run when ``write_first`` (the kernel
    restarts the prefix on a run's first layer), else it is in no run.
    ``breaks``: layers that end their run (the stock loop reads the stream
    after them). ``same(i, j)``: layers i and j run one build. Layers left over
    (a run of one) keep their own launches."""
    runs: list[tuple[int, ...]] = []
    cur: list[int] = []

    def close():
        if len(cur) >= 2:
            runs.append(tuple(cur))
        cur.clear()

    for i in sorted(kinds):
        if kinds[i] != WHOLE:
            close()
            continue
        if i in writes:
            close()
            if write_first and limit >= 2:
                cur.append(i)
        elif (
            cur
            and cur[-1] == i - 1
            and len(cur) < limit
            and (same is None or same(cur[0], i))
        ):
            cur.append(i)
        else:
            close()
            if limit >= 2:
                cur.append(i)
        if i in breaks:
            close()
    close()
    return runs


class RunTables:
    """The runs' device descriptor tables ([rows, words] int64 each, from an
    arena allocated outside any capture) and the rows still to be written."""

    CHUNK = 128

    def __init__(self, device, rows: int, words: int):
        self.device, self.rows, self.words = device, rows, words
        self.free: list[torch.Tensor] = []
        # every allocation, for good: a captured launch holds a table's
        # address, not the tensor
        self.keep: list[torch.Tensor] = []
        self.pending: list[tuple[torch.Tensor, list[list[int]]]] = []
        self.taken = 0
        self._grow()

    def _grow(self) -> None:
        chunk = torch.zeros(
            self.CHUNK, self.rows, self.words, dtype=torch.int64, device=self.device
        )
        self.keep.append(chunk)
        self.free.extend(chunk.unbind(0))

    def take(self) -> torch.Tensor:
        """A table of its own for a launch site."""
        if not self.free:
            if torch.cuda.is_current_stream_capturing():
                # no kernel may run here (it would be captured): uninitialized
                # memory, written by ``flush`` before any replay
                table = torch.empty(
                    self.rows, self.words, dtype=torch.int64, device=self.device
                )
                self.keep.append(table)
                self.free.append(table)
            else:
                self._grow()
        self.taken += 1
        return self.free.pop()

    @staticmethod
    def write(table: torch.Tensor, rows: list[list[int]]) -> None:
        table[: len(rows)].copy_(torch.tensor(rows, dtype=torch.int64))

    def defer(self, table: torch.Tensor, rows: list[list[int]]) -> None:
        """A launch being captured: its rows are written after the capture."""
        self.pending.append((table, rows))

    def flush(self) -> int:
        """Writes the captured launches' rows; outside a capture only. Returns
        how many tables it wrote."""
        if not self.pending or torch.cuda.is_current_stream_capturing():
            return 0
        pending, self.pending = self.pending, []
        for table, rows in pending:
            self.write(table, rows)
        if len(self.free) < self.CHUNK // 2:
            self._grow()
        return len(pending)


class _Ptr:
    """A row's address (and strides) where a host launcher takes a tensor."""

    def __init__(self, ptr: int, strides: tuple[int, ...] = ()):
        self.ptr, self.strides = ptr, strides

    def data_ptr(self) -> int:
        return self.ptr

    def stride(self, i: int) -> int:
        return self.strides[i]


class PendingFinal(NamedTuple):
    """A single consumer must drain this adjacent layer's sentinel region."""

    slot: int
    consumer: "KdaRun"

    def validate(self, consumer):
        if self.consumer is not consumer or self.slot + 1 != consumer.layer.layer_idx:
            raise RuntimeError("Kimi FINAL consumer changed after the producer ran")


class KdaRun:
    """A run's first layer: the launch of all its layers. ``key`` its
    ``RunBuild``; ``layers`` the layers' own kernels (the separate launches: a
    step the run does not serve, the stub)."""

    def __init__(self, owner: "Runs", layers: "list[WholeLayer]", key):
        self.owner, self.layers, self.key = owner, layers, key
        self.runner, self.width = layers[0].runner, layers[0].width
        self.layer = layers[0].layer
        self.first = layers[0].first
        # this step's launch covered the run's other layers
        self.issued = False
        self.table = owner.tables.take()
        self.table_rows: list[list[int]] | None = None

    def builds(self) -> list:
        # the separate launches' builds (the run's own is compiled by ``Runs``)
        return [b for k in self.layers for b in k.builds()]

    def caches(self):
        return self.layers[0].caches()

    def step_reason(self, prefix_sum, prefix_delta) -> str | None:
        """Why this step's run keeps the separate launches (None: it runs)."""
        if prefix_delta is None:
            return "no pending delta"
        conv_state, _ = self.layers[0].caches()
        if conv_state.size(-1) != self.key.state_len:
            return (
                f"conv state of {conv_state.size(-1)} entries (the build: "
                f"{self.key.state_len})"
            )
        return None

    def rows(self, step: "Step", prefix, blocks, delta, out, every=None):
        """The run's descriptor rows. ``every`` (the stub): [(core, out)] a
        layer, each layer's delta the out before it; else the first layer's
        delta and the last layer's out alone."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda
        from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe

        rows = []
        last = len(self.layers) - 1
        for n, kernel in enumerate(self.layers):
            layer = kernel.layer
            attn, m = layer.self_attn, layer.mlp
            md: Any = step.attn_metadata[attn.prefix]
            conv_state, rstate = kernel.caches()
            ex = getattr(m.experts, "routed_experts", m.experts)
            w_up = m.routed_expert_up_proj.weight
            if not getattr(m.routed_output_transform, "row_sharded", False):
                w_up = w_up.narrow(0, self.runner.rank * moe.UP_N, moe.UP_N)
            if every is not None:
                core, o = every[n]
                d = delta if n == 0 else every[n - 1][1]
            else:
                core = None
                o = out if n == last else None
                d = delta if n == 0 else None
            rows.append(
                run.row_words(
                    prefix=prefix,
                    delta=d,
                    blocks=blocks,
                    ares_nw=layer.self_attention_res_norm.weight,
                    ares_qk=layer.self_attention_res_proj.weight.view(kda.HIDDEN),
                    in_nw=layer.input_layernorm.weight,
                    w_in=kernel.input_weight(),
                    w_fb=attn.f_b_proj.weight,
                    conv_w=attn.conv1d.weight.view(kda.QKV, 4),
                    conv_state=conv_state,
                    a_log=attn.A_log,
                    dt_bias=attn.dt_bias,
                    on_w=attn.o_norm.weight,
                    rstate=rstate,
                    st_idx=md.spec_state_indices_tensor,
                    num_acc=md.num_accepted_tokens,
                    core=core,
                    w_o=attn.o_proj.weight,
                    m_ares_nw=layer.mlp_res_norm.weight,
                    m_ares_qk=layer.mlp_res_proj.weight.view(kda.HIDDEN),
                    m_in_nw=layer.post_attention_layernorm.weight,
                    w_gate=m.gate.weight,
                    bias=m.gate.e_score_correction_bias,
                    w_ld=m.routed_expert_down_proj.weight,
                    w_sgu=m.shared_experts.gate_up_proj.weight,
                    w_sd=m.shared_experts.down_proj.weight,
                    w13=ex.w13_weight,
                    w13s=ex.w13_weight_scale,
                    w2=ex.w2_weight,
                    w2s=ex.w2_weight_scale,
                    ln_w=m.routed_expert_norm.weight,
                    w_up=w_up,
                    out=o,
                    slot=layer.layer_idx,
                    # a block-write layer (the run's first): ``RunBuild.bw``
                    **({"bw": 1} if n == 0 and getattr(self.key, "bw", 0) else {}),
                )
            )
        return rows

    def launch(self, step: "Step", positions, prefix_sum, block_residual, prefix_delta):
        owner, runner = self.owner, self.runner
        why = self.step_reason(prefix_sum, prefix_delta)
        pending = isinstance(prefix_delta, PendingFinal)
        if pending:
            prefix_delta.validate(self)
            if why or not self.key.handoff or owner.stub:
                raise RuntimeError("Kimi FINAL cannot fall back after the producer ran")
        if why is not None:
            # every rank reads the same metadata: the same branch on all
            self.issued = False
            logger.info_once(
                "%s for a step of layers %d .. %d (%s): their own launches",
                OFF,
                self.layers[0].layer.layer_idx,
                self.layers[-1].layer.layer_idx,
                why,
                scope="process",
            )
            return self.layers[0].launch(
                step, positions, prefix_sum, block_residual, prefix_delta
            )
        self.issued = True
        owner.engaged(self.width)
        if owner.stub:
            return self._stub(step, prefix_sum, block_residual, prefix_delta)
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        if self.first:
            runner.step_begin()
        out = torch.empty_like(prefix_sum)
        rows = self.rows(
            step, prefix_sum, block_residual, None if pending else prefix_delta, out
        )
        if torch.cuda.is_current_stream_capturing():
            table = owner.tables.take()
            owner.tables.defer(table, rows)
        else:
            table = self.table
            if rows != self.table_rows:
                owner.tables.write(table, rows)
                self.table_rows = rows
        run.run_launch(
            self.key,
            table=table,
            nlayers=len(rows),
            k1s=owner.k1s,
            **runner.launch_args(),
            **runner.peer_args(),
        )
        return prefix_sum, block_residual, out

    def _stub(self, step: "Step", prefix_sum, block_residual, prefix_delta):
        """The run as its layers' separate K1 and K2 launches, every argument
        read back from the run's descriptor rows."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2_key

        runner = self.runner
        if self.first:
            runner.step_begin()
        s = prefix_sum.size(0)
        every = [
            (prefix_sum.new_empty(s, kda.PROJ), torch.empty_like(prefix_sum))
            for _ in self.layers
        ]
        rows = self.rows(step, prefix_sum, block_residual, prefix_delta, None, every)
        for kernel, words in zip(self.layers, rows):
            f = dict(zip(run.ROW_FIELDS, words))
            p = {name: _Ptr(f[name]) for name in run.ROW_PTRS}
            blocks = _Ptr(f["blocks"], (f["blk_sm"], f["blk_sr"]))
            kda.kda_pre(
                kernel._k1_key(self.key.qlen, self.key.state_len, True),
                prefix=p["prefix"],
                delta=p["delta"],
                blocks=blocks,
                ares_nw=p["ares_nw"],
                ares_qk=p["ares_qk"],
                in_nw=p["in_nw"],
                w_in=p["w_in"],
                w_fb=p["w_fb"],
                conv_w=p["conv_w"],
                conv_state=_Ptr(f["conv_st"], (f["cs_seq"], f["cs_dim"], f["cs_tok"])),
                a_log=p["a_log"],
                dt_bias=p["dt_bias"],
                on_w=p["on_w"],
                rstate=_Ptr(f["rstate"], (f["rs_seq"],)),
                st_idx=_Ptr(f["st_idx"], (f["st_stride"],)),
                num_acc=p["num_acc"],
                core_out=p["core"],
                layer=f["slot"],
                **runner.launch_args(),
            )
            k2.k2_launch(
                # (a block-write layer: the prefix restarts in place)
                _k2_key(
                    kernel.layer, runner, self.width, kernel.layer.is_block_write_layer
                ),
                core=p["core"],
                w_o=p["w_o"],
                prefix=p["prefix"],
                blocks=blocks,
                ares_nw=p["m_ares_nw"],
                ares_qk=p["m_ares_qk"],
                in_nw=p["m_in_nw"],
                w_gate=p["w_gate"],
                bias=p["bias"],
                w_ld=p["w_ld"],
                w_sgu=p["w_sgu"],
                w_sd=p["w_sd"],
                w13=p["w13"],
                w13s=p["w13s"],
                w2=p["w2"],
                w2s=p["w2s"],
                ln_w=p["ln_w"],
                w_up=p["w_up"],
                out=p["out"],
                layer=128 + f["slot"],
                **runner.launch_args(),
                **runner.peer_args(),
            )
        return prefix_sum, block_residual, every[-1][1]


class RunMember:
    """A layer of a run past its first: the run's launch covered it."""

    def __init__(self, head: KdaRun, kernel: "WholeLayer"):
        self.head, self.kernel = head, kernel
        self.layer = kernel.layer

    def builds(self) -> list:
        return []

    def caches(self):
        return self.kernel.caches()

    def launch(self, step: "Step", positions, prefix_sum, block_residual, prefix_delta):
        if self.head.issued:
            return prefix_sum, block_residual, prefix_delta
        return self.kernel.launch(
            step, positions, prefix_sum, block_residual, prefix_delta
        )


def deployment_reasons(runner, kernels: "list[WholeLayer]") -> list[str]:
    """Why the run kernel does not serve this deployment (empty: it does). Each
    is the same on every TP rank (config and env only)."""
    checks = (
        (
            getattr(runner, "akr_k1", None) is not None
            or getattr(runner, "akr_k2", None) is not None,
            "amd_kernels K1 / K2 (VLLM_KIMI_AKR_K1 / _K2)",
        ),
        (
            any(k.layer.self_attn.use_kda_replayssm for k in kernels),
            "the ReplaySSM ring",
        ),
        (
            getattr(runner, "k2_tl", None) is not None,
            "the K2 timeline (VLLM_KIMI_SD_K2_TIMELINE)",
        ),
        (bool(runner.fault), "the fault hook"),
    )
    return [why for bad, why in checks if bad]


def run_key(run, kernel: "WholeLayer", width: int, over: dict, bw: bool = False):
    """The ``RunBuild`` of a run whose layers are as ``kernel``'s, at ``width``
    rows: K1's and K2's constants as the separate launches' builds. ``bw``:
    ``kernel`` is a block-write layer that starts the run (``RunBuild.bw``: the
    build's nblocks is the layers' behind it)."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import KDAK1, lever_on
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import k2_opt

    layer, runner = kernel.layer, kernel.runner
    attn = layer.self_attn
    base = dict(
        tokens=width,
        qlen=runner.num_spec + 1,
        nblocks=layer.prev_valid_blocks + (1 if bw else 0),
        # the conv state keeps CONV_W - 1 + num_spec entries
        state_len=kda.CONV_W - 1 + runner.num_spec,
        eps=layer.self_attention_res_norm.variance_epsilon,
        out_eps=layer.input_layernorm.variance_epsilon,
        onorm_eps=attn.o_norm.eps,
        lower_bound=attn.gate_lower_bound,
        stream_states=lever_on(KDAK1),
        tiled=kernel.tiled_w_in is not None,
        m_eps=layer.mlp_res_norm.variance_epsilon,
        m_out_eps=layer.post_attention_layernorm.variance_epsilon,
        ln_eps=layer.mlp.routed_expert_norm.variance_epsilon,
        opt=k2_opt(),
        **({"bw": 1} if bw else {}),
    )
    if over.get("handoff") and (width != 8 or runner.num_spec != 7 or runner.dcp != 1):
        over = dict(over, handoff=0)
    # built with the overrides (not ``replace``d after): the fields derived in
    # ``__post_init__`` (lean, dbt, waits, xpad, xbn, inproj) follow an
    # overridden ``opt`` / ``tokens``-dependent knob as the served build does
    return run.RunBuild(**{**base, **over})


def compile_run(run, key) -> None:
    """Compiles a run build without launching it (``layers.compile_build``)."""
    import os

    launch = run.build(key)
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        launch(*[0] * len(run.ABI.names), stream=torch.cuda.current_stream())
    finally:
        if old is None:
            del os.environ["COMPILE_ONLY"]
        else:
            os.environ["COMPILE_ONLY"] = old


class Runs:
    """The executor's runs: built once the layer kernels of every width exist
    (``install``), it replaces the kernels of the layers in a run."""

    def __init__(self, device, limit: int, stub: bool, over: dict):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        self.limit, self.stub, self.over = limit, stub, over
        self.tables = RunTables(device, run.MAX_LAYERS, run.ROW_WORDS)
        self.k1s: torch.Tensor | None = None
        # width -> (runs, layers in runs, KDA layers, layers left out)
        self.stats: dict[int, tuple[int, int, int, tuple[int, ...]]] = {}
        self.heads: dict[int, list[KdaRun]] = {}
        self.said: set[int] = set()  # widths whose engagement line is out

    def engaged(self, width: int) -> None:
        """One line a worker (every TP rank's), at the first run launch."""
        if width in self.said:
            return
        self.said.add(width)
        runs, layers, kda, left = self.stats[width]
        logger.info_once(
            "%s: %d runs, %d layers of %d KDA layers at width %d, %d in their "
            "own launches %s (VLLM_KIMI_SD_RUN=%d, build %s)",
            STUB if self.stub else ON,
            runs,
            layers,
            kda,
            width,
            len(left),
            str(list(left)),
            self.limit,
            str(self.heads[width][0].key),
            scope="process",
        )


def _link_handoffs(by, heads, aux, cpu):
    """Defer fused DSA K2's last reduce to the adjacent run's first K1."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import DsaM1Layer
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import (
        _k2_key,
        compile_build,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    built = {}
    linked = []
    for head in heads:
        first = head.layer.layer_idx
        if not head.key.handoff or first in aux:
            continue
        dsa = by.get(first - 1)
        eligible = (
            type(dsa) is DsaM1Layer
            and dsa.width == dsa.q == 8
            and dsa.runner.dcp == 1
            and dsa.key is not None
            and not dsa.key.standalone
            and dsa.pre
            and dsa.front is None
            and len(dsa.chunks) == 1
        )
        if not tp_agree(eligible, cpu):
            continue
        key = _k2_key(dsa.layer, dsa.runner, 8, False, True, dsa.key, uv_bf16=True)
        key = replace(key, reduce=False)
        if key not in built:
            ready = False
            if (
                key.dsa == 2
                and key.experts
                and k2.k2_sent(key)
                and key.opt & k2.OPT_SENT_FINAL
                and key.opt & k2.OPT_FIN_ONE
            ):
                try:
                    compile_build(key)
                    ready = True
                except Exception as err:  # noqa: BLE001 - default to ordinary K2
                    logger.warning(
                        "Kimi FINAL build failed at layer %d (%s)", first - 1, err
                    )
            built[key] = ready
        if tp_agree(built[key], cpu):
            dsa.next_run = head
            linked.append(first - 1)
    logger.info("Kimi FINAL handoff from DSA layers %s", linked)


def install(decode, kinds: dict[int, str]) -> Runs | None:
    """``VLLM_KIMI_SD_RUN``: groups the KDA layers of every narrow width into
    runs, compiles the runs' builds and puts ``KdaRun`` / ``RunMember`` in
    place of their ``WholeLayer`` kernels (``decode.kernels``). None: no runs
    (the switch is off, or the fallback line says why). Collective: every TP
    rank calls it at the same point and takes the same decisions."""
    import vllm.envs as envs
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import WholeLayer
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    limit = run_limit()
    if not limit:
        return None
    runner, backbone = decode.runner, decode.backbone
    cpu = get_tp_group().cpu_group
    widths = [
        w
        for w in decode.config.widths
        if any(isinstance(k, WholeLayer) for k in decode.kernels[w].values())
    ]
    if not widths:
        logger.info("%s: no width runs K1 / K2 launches; separate launches", OFF)
        return None
    ref = {
        i: k for i, k in decode.kernels[widths[0]].items() if isinstance(k, WholeLayer)
    }
    why = deployment_reasons(runner, list(ref.values()))
    run: Any = None
    over: dict = {}
    if not why:
        try:
            from vllm.models.kimi_k3.amd.specialized_decode.mono import run

            over = build_overrides({f.name for f in fields(run.RunBuild)})
        except Exception as err:  # no run kernel in this tree, a bad override
            why = [f"{type(err).__name__}: {err}"]
    if not tp_agree(not why, cpu):
        logger.info(
            "%s: %s; separate launches",
            OFF,
            "; ".join(why) if why else "another TP rank refused",
        )
        return None
    stub = envs.VLLM_KIMI_SD_RUN_STUB
    # the layers the stock loop reads the stream after (DSpark's captures)
    aux = set(getattr(backbone, "aux_hidden_state_layers", ()))
    breaks = {i for i in ref if i + 1 in aux}
    writes = {i for i, k in ref.items() if k.layer.is_block_write_layer}
    # the kernel takes a block-write layer as a run's first (``RunBuild.bw``)
    write_first = bool(getattr(run, "BLOCK_WRITE", False))
    first = writes if write_first else set()
    keys0 = {i: run_key(run, k, widths[0], over, i in first) for i, k in ref.items()}
    groups = run_groups(
        kinds,
        min(limit, run.MAX_LAYERS),
        writes,
        breaks,
        # (i: the run's first layer)
        lambda i, j: (replace(keys0[i], bw=0) if i in first else keys0[i]) == keys0[j],
        write_first=write_first,
    )
    runs = Runs(runner.scratch.device, limit, stub, over)
    k1s = 0
    for w in widths:
        by = decode.kernels[w]
        keys = {g: run_key(run, by[g[0]], w, over, g[0] in first) for g in groups}
        ok: dict = {}
        # a build a key, compiled before memory profiling as the layers' are;
        # in one order on every rank (``tp_agree`` is collective)
        for key in sorted(set(keys.values()), key=repr):
            err = None
            if not stub:
                try:
                    compile_run(run, key)
                except Exception as e:  # noqa: BLE001 - any build error falls back
                    err = e
            ok[key] = tp_agree(err is None, cpu)
            if not ok[key]:
                what = "another TP rank's build"
                if err is not None:
                    what = f"{type(err).__name__}: {err}"
                logger.info(
                    "%s at width %d, nblocks %d (%s); separate launches there",
                    OFF,
                    w,
                    key.nblocks,
                    what,
                )
        heads = []
        for g in groups:
            if not ok[keys[g]]:
                continue
            head = KdaRun(runs, [by[i] for i in g], keys[g])
            by[g[0]] = head
            for i in g[1:]:
                by[i] = RunMember(head, by[i])
            heads.append(head)
            k1s = max(k1s, run.k1s_bytes(keys[g]))
        if not heads:
            continue
        inrun = sum(len(h.layers) for h in heads)
        left = tuple(sorted(i for i, k in by.items() if isinstance(k, WholeLayer)))
        runs.heads[w] = heads
        if over.get("handoff") and not stub and w == 8:
            _link_handoffs(by, heads, aux, cpu)
        runs.stats[w] = (len(heads), inrun, len(ref), left)
    if not runs.heads:
        logger.info("%s: no run of 2 .. %d KDA layers; separate launches", OFF, limit)
        return None
    # K1's regions of the runs (``run.k1s_layout``): K1 of a layer starts
    # while CTAs still poll the layer before's K2 regions in the runner's
    runs.k1s = torch.zeros(k1s, dtype=torch.uint8, device=runner.scratch.device)
    return runs
