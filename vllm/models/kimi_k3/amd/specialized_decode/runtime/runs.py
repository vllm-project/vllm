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

import os
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.runtime import WHOLE, ucmem

if TYPE_CHECKING:
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.bf16_pack import PackedInput
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import Step
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dense_nf12 import (
        DenseNF12,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.k1_palette import (
        PaletteInput,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.k1_signs import SignedInput
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import WholeLayer
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import K2Tiles
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.w2_scale import W2Scales
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.w13_scale import W13Scales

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
    (
        "tokens",
        "qlen",
        "nblocks",
        "state_len",
        "bw",
        "dbg",
        "timeline",
        "tiled",
        "join",
        "snapshot",
        "exit_pre",
        "k2tile",
        "k2_regs",
        "o_panel",
        "up_tiled",
        "kda_overlap",
        "ug_scale",
        "w2_scale",
        "final_sync",
        "route_grid",
        "w2_group",
        "premix_at",
        "ar_ahead",
        "final_join",
        "terminal",
        "bf16_fc",
        "dense_first",
        "dense_nf12",
        "terminal_regs",
        "share_off",
        "inline_top",
        "packed_input",
        "pack_column",
        "k1_signs",
        "k1_relay",
        "k1_palette",
        "k1_nf12",
        "ln_owner",
        "router_x",
        "ln_go",
        "bf16_lse",
        "moment_pace",
    )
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
    # Reject bad values while install() can still agree on fallback.
    if out.get("lat_pair", 0) not in (0, 1, 2):
        raise ValueError("KDA lat_pair must be 0, 1 or 2")
    if out.get("ug_issue", 0) not in (0, 1, 2):
        raise ValueError("KDA ug_issue must be 0, 1 or 2")
    if out.get("ug_first_row", 0) not in (0, 1):
        raise ValueError("KDA ug_first_row must be 0 or 1")
    if out.get("early_union", 0) not in (0, 1):
        raise ValueError("KDA early_union must be 0 or 1")
    if out.get("ug_epi", 0) not in (0, 1):
        raise ValueError("KDA ug_epi must be 0 or 1")
    if out.get("w2_five", 0) not in (0, 1):
        raise ValueError("KDA w2_five must be 0 or 1")
    if out.get("w2_fold", 0) not in (0, 1):
        raise ValueError("KDA w2_fold must be 0 or 1")
    if out.get("exit_regs", 0) not in (0, 1):
        raise ValueError("KDA exit_regs must be 0 or 1")
    if out.get("route_vote", 0) not in (0, 1):
        raise ValueError("KDA route_vote must be 0 or 1")
    if out.get("route_radix", 0) not in (0, 1):
        raise ValueError("KDA route_radix must be 0 or 1")
    if out.get("ar_coalesce", 0) not in (0, 1):
        raise ValueError("KDA ar_coalesce must be 0 or 1")
    if out.get("k1_stream", 0) not in (0, 1):
        raise ValueError("KDA k1_stream must be 0 or 1")
    if out.get("k1_perm", 0) not in (0, 1):
        raise ValueError("KDA k1_perm must be 0 or 1")
    if out.get("tag_tree", 0) not in (0, 1):
        raise ValueError("KDA tag_tree must be 0 or 1")
    if out.get("sd_pair", 0) not in (0, 1):
        raise ValueError("KDA sd_pair must be 0 or 1")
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


class DsaEntry(NamedTuple):
    """Keep all dynamic tensor owners alive until the adjacent run launches."""

    key: Any
    row: list[int]
    m1b_in: dict
    dsa_in: dict

    @classmethod
    def prepare(cls, key, entry, params):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        if replace(entry, m1b_off=0) != run.entry_key(key):
            raise RuntimeError("Kimi folded DSA build changed after compilation")
        row = run.dsa_row(key, **params)
        return cls(key, row, params["m1b_in"], params["dsa_in"])

    def prepend(self, rows):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        # The same thread in consecutive rows must own each prefix word.
        slot = run.ROW_FIELDS.index("slot")
        if (
            len(rows) not in (2, 3)
            or rows[0][slot] != self.row[slot] + 1
            or rows[0][run.ROW_FIELDS.index("bw")] != self.key.bw
            or any(
                self.row[run.ROW_FIELDS.index(name)]
                != rows[0][run.ROW_FIELDS.index(name)]
                for name in ("prefix", "blocks", "blk_sm", "blk_sr")
            )
        ):
            raise RuntimeError("Kimi joined DSA consumer changed before launch")
        return [self.row, *rows]


class PendingFinal(NamedTuple):
    """A single consumer must drain this adjacent layer's sentinel region."""

    slot: int
    consumer: "KdaRun"
    entry: DsaEntry | None = None
    snapshot: torch.Tensor | None = None

    def with_snapshot(self, prefix, out):
        if self.entry is None or not self.entry.key.snapshot:
            raise RuntimeError("Unexpected auxiliary boundary at Kimi FINAL")
        if (
            out.shape != prefix.shape
            or out.shape != (8, 7168)
            or out.dtype != torch.bfloat16
            or out.device != prefix.device
            or not out.is_contiguous()
            or out.data_ptr() == prefix.data_ptr()
        ):
            raise RuntimeError("Invalid Kimi auxiliary snapshot layout")
        return self._replace(snapshot=out)

    def validate(self, consumer):
        if self.consumer is not consumer or self.slot + 1 != consumer.layer.layer_idx:
            raise RuntimeError("Kimi FINAL consumer changed after the producer ran")


class DenseEntry(NamedTuple):
    """Keep the embedding and the original pair launch alive through DSA 3."""

    consumer: "KdaRun"
    params: dict
    panel: torch.Tensor | None = None

    def materialize(self):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import dense_pair

        dense_pair.launch(**self.params)
        return self.params["tail_out"]

    def prepend(self, rows, exit_row):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

        p = self.params
        w = p["weights"]
        # Preserve the ordinary first-exit rows for the no-score fallback.
        zero = _Ptr(0)
        first = run.row_words(
            slot=0,
            prefix=p["tail_prefix"],
            delta=p["prefix"],
            blocks=p["blocks"],
            ares_nw=zero,
            ares_qk=zero,
            in_nw=p["in_nw"],
            w_in=p["w_in"],
            w_fb=p["w_fb"],
            conv_w=p["conv_w"],
            conv_state=p["conv_state"],
            a_log=p["a_log"],
            dt_bias=p["dt_bias"],
            on_w=p["on_w"],
            rstate=p["rstate"],
            st_idx=p["st_idx"],
            num_acc=p["num_acc"],
            w_o=w["w_o"],
            m_ares_nw=w["ares_nw"],
            m_ares_qk=w["ares_qk"],
            m_in_nw=w["in_nw"],
            w_sgu=w["w_gu"],
            w_sd=w["w_down"],
            w_gate=zero,
            bias=zero,
            w_ld=zero,
            w13=zero,
            w13s=zero,
            w2=zero,
            w2s=zero,
            ln_w=zero,
            w_up=zero,
            core=None,
            out=None,
        )
        at = run.ROW_FIELDS.index
        if (
            [row[at("slot")] for row in rows] != [1, 2]
            or rows[0][at("delta")] != p["tail_out"].data_ptr()
            or any(
                row[at(name)] != first[at(name)]
                for row in rows
                for name in ("prefix", "blocks", "blk_sm", "blk_sr")
            )
        ):
            raise RuntimeError("Kimi dense join changed during capture")

        # Block zero is the sole block in all three readers. Use its immutable
        # source to avoid racing the plain bank stores of K1's eight token CTAs.
        def reader(row, fields):
            out = row.copy()
            out[fields.index("blocks")] = p["prefix"].data_ptr()
            out[fields.index("blk_sm")] = out[fields.index("blk_sr")] = 7168
            return out

        kda = [reader(row, run.ROW_FIELDS) for row in rows]
        kda[0][at("delta")] = 0
        return [first, *kda, reader(exit_row, dsa_pre.EXIT_FIELDS)]


def _check_released(head, rows) -> None:
    """No K1 row of a launch may point into a signed copy that
    K31_K1_RELEASE freed. ``rows``: the launch's layer rows (an entry row,
    skip_k1, carries DSA arguments in the w_in slot)."""
    spans = getattr(head, "released", ())
    if not spans:
        return
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    w_in, skip = run.ROW_FIELDS.index("w_in"), run.ROW_FIELDS.index("skip_k1")
    for row in rows:
        if not row[skip] and any(a <= row[w_in] < a + n for a, n in spans):
            raise RuntimeError("Kimi K1 descriptor points into a released signed copy")


def _check_ar_rows(rows, at, write=0):
    common = [at(name) for name in ("prefix", "blocks", "blk_sm", "blk_sr")]
    if len(rows) != 4 or any(
        row[at("bw")] != int(write and i == 1)
        or any(row[j] != rows[0][j] for j in common)
        or (write and row[at("slot")] != rows[0][at("slot")] + i)
        for i, row in enumerate(rows)
    ):
        if write:
            raise RuntimeError("Kimi early AttnRes requires a single first KDA write")
        raise RuntimeError(
            "Kimi early AttnRes requires one fixed nonwriting block bank"
        )


class PendingExit(NamedTuple):
    """Delay a captured KDA run until the following DSA allocates its outputs.

    Keep the incoming DSA buffers and snapshot, or the dense delta, alive
    across allocation. A step with no sharded score row launches the original
    KDA build and materializes its delta before the DSA starts.
    """

    head: Any
    consumer: Any
    key: Any
    rows: list[list[int]]
    out: torch.Tensor
    incoming: PendingFinal | DenseEntry | torch.Tensor

    def issue(self, key, rows, *, dense_lookup=False):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        owner = self.head.owner
        runner = self.head.runner
        # The exit row past the layer rows has the DSA projection's layout.
        _check_released(self.head, rows[: len(self.rows) + int(key.dense_first)])
        table = owner.tables.take()
        owner.tables.defer(table, rows)
        run.run_launch(
            key,
            table=table,
            nlayers=len(self.rows) + int(key.dense_first),
            dense_lookup=dense_lookup,
            k1s=owner.k1s,
            **runner.launch_args(),
            **runner.peer_args(),
        )

    def materialize(self):
        if isinstance(self.incoming, DenseEntry):
            # The unmodified first KDA row reads the pair output.
            self.incoming.materialize()
        self.issue(self.key, self.rows)
        return self.out

    def emit(self, pre, fields):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

        key = self.head.exit_key
        params = dict(zip(dsa_pre.EXIT_FIELDS, fields, strict=True))
        last = dict(
            zip(run.ROW_FIELDS, self.rows[-1][: len(run.ROW_FIELDS)], strict=True)
        )
        if (
            key is None
            or run.exit_build(key) != pre
            or (
                key.share_off
                and (
                    params["layer"] not in dsa_pre.SHARE_LAYERS
                    or params["score_row"] != self.head.runner.rank
                    or key.share_off != self.head.runner.share_off
                    or params["w_qkv"] != self.consumer.tiled_pre["w_qkv"].data_ptr()
                )
            )
            or params["layer"] != last["slot"] + 1
            or params["scratch"] != self.head.exit_scratch.data_ptr()
            or any(
                params[name] != last[name]
                for name in ("prefix", "blocks", "blk_sm", "blk_sr")
            )
        ):
            raise RuntimeError("Kimi DSA projection changed during capture")
        row = fields + [0] * (run.ROW_WORDS - len(fields))
        if isinstance(self.incoming, DenseEntry):
            joined = self.head.dense_exit
            expected = replace(key, dense_first=True)
            if joined is not None and run.use_dense_grid(joined):
                grid = run.dense_grid_key(expected)
                if grid is None:
                    raise RuntimeError(
                        "Kimi dense router schedule changed during capture"
                    )
                expected = grid
            if joined is None or joined != expected:
                raise RuntimeError("Kimi dense exit changed during capture")
            rows = self.incoming.prepend(self.rows, row)
            panel = self.incoming.panel
            if panel is not None:
                # Only this private descriptor sees the short panel. Both
                # materialize() paths retain the packed weight and ordinary key.
                if not run.use_dense_grid(joined) or not (
                    panel.shape == (8, 6288)
                    and panel.dtype == torch.bfloat16
                    and panel.device == self.incoming.params["prefix"].device
                    and panel.is_contiguous()
                ):
                    raise RuntimeError("Kimi dense lookup changed during capture")
                rows[0][run.ROW_FIELDS.index("w_in")] = panel.data_ptr()
                # K31_DENSE_NF12: the private row 0 reads the NF12 gate/up.
                nf = getattr(self.head, "dense_nf12", None)
                if nf is not None:
                    joined = nf.redirect(joined, rows)
            self.issue(joined, rows, dense_lookup=panel is not None)
        else:
            rows = self.rows
            if key.k2tile:
                if self.head.k2_tiles is None:
                    raise RuntimeError("Missing K2 tiles for the joined exit")
                rows = self.head.k2_tiles.rows(rows, up_tiled=bool(key.up_tiled))
                if key.k1_signs:
                    from .k1_signs import redirect

                    descriptors = self.head.signed_inputs
                    if key.k1_nf12:
                        # NF12 K1 packets in the palette's place.
                        from .k1_nf12 import for_capture as nf12_for_capture

                        descriptors = nf12_for_capture(self.head)
                    elif key.k1_palette:
                        from .k1_palette import for_capture

                        descriptors = for_capture(self.head)
                    redirect(
                        rows,
                        self.head.packed_inputs,
                        descriptors,
                        self.head.k2_tiles.first,
                        run.ROW_FIELDS.index,
                    )
                if getattr(key, "sq9009", 0):
                    # Private NF12 SD / UP payloads, after the tiled UP.
                    nf12 = getattr(self.head, "nf12_moe", None)
                    if nf12 is None or not key.up_tiled:
                        raise RuntimeError(
                            "Missing NF12 SD/UP weights for the joined exit"
                        )
                    nf12.redirect(
                        rows,
                        key.sq9009,
                        run.ROW_FIELDS.index,
                        self.head.k2_tiles.up_addresses[1::2],
                    )
                if key.ug_scale:
                    scales = self.head.w13_scales
                    if scales is None:
                        raise RuntimeError("Missing W13 scales for the joined exit")
                    scales.redirect(rows, key.ug_scale, run.ROW_FIELDS.index)
                    if key.w2_scale:
                        down = self.head.w2_scales
                        if down is None:
                            raise RuntimeError("Missing W2 scales for the joined exit")
                        down.redirect(rows, run.ROW_FIELDS.index)
                if getattr(key, "nf_o", 0):
                    # Private NF12 O payloads of the four scored rows.
                    nf12o = getattr(self.head, "nf12_o", None)
                    if nf12o is None:
                        raise RuntimeError("Missing NF12 O weights for the joined exit")
                    nf12o.redirect(rows, run.ROW_FIELDS.index)
                if key.ar_ahead:
                    # The helper may read the last row at kernel entry.
                    # Recheck the write schedule before capturing any descriptor.
                    _check_ar_rows(rows, run.ROW_FIELDS.index, key.bw)
            self.issue(key, [*rows, row])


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
        self.packed_inputs: list[PackedInput] | None = None
        self.signed_inputs: list[SignedInput] | None = None
        self.palette_inputs: list[PaletteInput] | None = None
        # K31_K1_NF12: the three NF12 K1 descriptors (no palette)
        self.nf12_k1_inputs: list | None = None
        # K31_K1_RELEASE: (address, bytes) of the freed signed copies
        self.released: tuple[tuple[int, int], ...] = ()
        self.join_key = None
        self.k2_tiles: K2Tiles | None = None
        # K31_NF12_MOE: the four K2 modules and their packed SD / UP payloads
        self.k2_modules: list | None = None
        self.nf12_moe: Any = None
        # K31_NF12_O: the four layers' packed o_proj (nf12moe.NF12O)
        self.nf12_o: Any = None
        self.w13_scales: W13Scales | None = None
        self.w2_scales: W2Scales | None = None
        self.exit_key = None
        self.dense_exit = None
        self.dense_nf12: DenseNF12 | None = None
        self.exit_layer = None
        self.exit_scratch = None
        self.table = owner.tables.take()
        self.table_rows: list[list[int]] | None = None

    def builds(self) -> list:
        # the separate launches' builds (the run's own is compiled by ``Runs``)
        return [b for k in self.layers for b in k.builds()]

    def caches(self):
        return self.layers[0].caches()

    def takes_dense(self, step) -> bool:
        return (
            self.dense_exit is not None
            and torch.cuda.is_current_stream_capturing()
            and step.kernels.get(1) is self
            and getattr(step.kernels.get(2), "head", None) is self
            and step.kernels.get(3) is self.exit_layer
        )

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
            w_in = kernel.input_weight()
            if self.packed_inputs is not None:
                w_in = self.packed_inputs[n].for_weight(w_in, self.key.pack_column)
            rows.append(
                run.row_words(
                    prefix=prefix,
                    delta=d,
                    blocks=blocks,
                    ares_nw=layer.self_attention_res_norm.weight,
                    ares_qk=layer.self_attention_res_proj.weight.view(kda.HIDDEN),
                    in_nw=layer.input_layernorm.weight,
                    w_in=w_in,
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
                    **({"bw": 1} if n == 0 and getattr(self.key, "bw", False) else {}),
                )
            )
        return rows

    def launch(self, step: "Step", positions, prefix_sum, block_residual, prefix_delta):
        owner, runner = self.owner, self.runner
        why = self.step_reason(prefix_sum, prefix_delta)
        if isinstance(prefix_delta, DenseEntry):
            if prefix_delta.consumer is not self:
                raise RuntimeError("Kimi dense join changed consumer")
            if why or owner.stub or not self.takes_dense(step):
                prefix_delta = prefix_delta.materialize()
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
        incoming = None if pending else prefix_delta
        if isinstance(incoming, DenseEntry):
            incoming = incoming.params["tail_out"]
        rows = self.rows(step, prefix_sum, block_residual, incoming, out)
        key = self.key
        if pending and prefix_delta.entry is not None:
            entry = prefix_delta.entry
            if entry.key != self.join_key:
                raise RuntimeError("Kimi DSA join was not compiled for this run")
            if entry.key.snapshot:
                if prefix_delta.snapshot is None:
                    raise RuntimeError("Missing Kimi auxiliary snapshot destination")
                rows[0][run.ROW_FIELDS.index("delta")] = (
                    prefix_delta.snapshot.data_ptr()
                )
            rows = entry.prepend(rows)
            key = entry.key
            if self.exit_key is not None and torch.cuda.is_current_stream_capturing():
                following = self.layers[-1].layer.layer_idx + 1
                if step.kernels.get(following) is self.exit_layer:
                    return (
                        prefix_sum,
                        block_residual,
                        PendingExit(
                            self, self.exit_layer, key, rows, out, prefix_delta
                        ),
                    )
        elif (
            self.exit_key is not None
            and not self.exit_key.join
            and isinstance(prefix_delta, (torch.Tensor, DenseEntry))
            and torch.cuda.is_current_stream_capturing()
            and step.kernels.get(3) is self.exit_layer
            and getattr(step.kernels.get(2), "head", None) is self
        ):
            # Row zero still points at the dense layer's materialized
            # delta. Keep it alive until emit or materialize has launched.
            return (
                prefix_sum,
                block_residual,
                PendingExit(self, self.exit_layer, key, rows, out, prefix_delta),
            )
        _check_released(self, rows)
        if torch.cuda.is_current_stream_capturing():
            table = owner.tables.take()
            owner.tables.defer(table, rows)
        else:
            table = self.table
            if rows != self.table_rows:
                owner.tables.write(table, rows)
                self.table_rows = rows
        run.run_launch(
            key,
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


def compile_run(run, key, *, dense_lookup=False) -> None:
    """Compiles a run build without launching it (``layers.compile_build``)."""
    import os

    launch = run.build(key, dense_lookup=True) if dense_lookup else run.build(key)
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        launch(*[0] * len(run.ABI.names), stream=torch.cuda.current_stream())
    finally:
        if old is None:
            del os.environ["COMPILE_ONLY"]
        else:
            os.environ["COMPILE_ONLY"] = old
    if key.code_prewarm and not run.prewarm_guard(
        key, launch, dense_lookup
    ):  # every variant's sweep fits its own code object
        raise RuntimeError("code_prewarm: the compiled code object cannot be read")


class Runs:
    """The executor's runs: built once the layer kernels of every width exist
    (``install``), it replaces the kernels of the layers in a run."""

    def __init__(self, device, limit: int, stub: bool, over: dict):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        self.limit, self.stub, self.over = limit, stub, over
        self.tables = RunTables(device, run.MAX_LAYERS, run.ROW_WORDS)
        self.k1s: torch.Tensor | None = None
        self.premix_at = 0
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


def configure_input_packing(heads: list[KdaRun], cpu) -> None:
    """Publish packed descriptors only for groups admitted on every rank."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    enabled = (
        os.getenv("K31_KDA_BF16_PACK") == "1" and cpu is not None and cpu.size() == 8
    )
    if not tp_agree(enabled, cpu):
        return
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.bf16_pack import pack_group

    compiled = {}
    layers: list[int] = []
    for head in heads:
        key = head.key
        eligible = (
            run.can_pack_input(key)
            and head.runner.dcp == 1
            and len(head.layers) in (2, 3)
        )
        if not tp_agree(bool(eligible), cpu):
            continue
        first = head.layer.layer_idx
        candidate = replace(key, packed_input=True)
        if candidate not in compiled:
            try:
                compile_run(run, candidate)
                compiled[candidate] = True
            except Exception as exc:
                logger.warning(
                    "KDA BF16 pack build failed at layer %d (%s)", first, exc
                )
                compiled[candidate] = False
        packed = None
        if compiled[candidate]:
            try:
                packed = pack_group([k.input_weight() for k in head.layers])
                if packed[0].column >= 0:
                    candidate = replace(candidate, pack_column=packed[0].column)
                    compile_run(run, candidate)
            except Exception as exc:
                packed = None
                logger.warning("KDA BF16 pack failed at layer %d (%s)", first, exc)
        # The decoder is rank-local. No peer observes packed data. Every
        # rank must agree on success before any descriptor is published.
        if tp_agree(packed is not None, cpu):
            head.packed_inputs = packed
            head.key = candidate
            layers.extend(k.layer.layer_idx for k in head.layers)
        else:
            logger.info("KDA BF16 pack disabled for run starting at layer %d", first)
        del packed
    logger.info("K31_KDA_BF16_PACK enabled on layers %s", layers)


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
    join_aux = tp_agree(
        os.getenv("K31_JOIN") == "1" and os.getenv("K31_JOIN_AUX") == "1", cpu
    )
    for head in heads:
        first = head.layer.layer_idx
        if not head.key.handoff or (first in aux and not join_aux):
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
            dsa.next_snapshot = first in aux
            linked.append(first - 1)
    logger.info("Kimi FINAL handoff from DSA layers %s", linked)


def joined_key(base, entry, count: int):
    """Build only when the exact DSA K2 can share the following KDA run."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    if (
        count not in (2, 3)
        or not base.handoff
        or not base.dma_in
        or not base.tab
        or not base.omap
        or base.cflag
        or base.ent
        or base.dbg
        or base.timeline
        or base.join
        or base.snapshot
        or base.nblocks <= base.bw
    ):
        return None
    candidate = replace(base, join=2 if entry.dsa_pull else 1)
    # The DCP1 combine does not use the CMB peer offset.
    if replace(entry, m1b_off=0) != run.entry_key(candidate):
        return None
    return candidate


def _can_share(layer, weight, device, *, final=False):
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre

    return (
        (layer == 92 if final else layer in dsa_pre.SHARE_LAYERS)
        and weight is not None
        and weight.device == device
        and weight.dtype == torch.bfloat16
        and weight.shape == (2112, 7168)
        and weight.is_contiguous()
    )


def _first_exit_ready(runner, by, aux, run):
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import WholeLayer

    dense, head, member = by.get(0), by.get(1), by.get(2)
    return (
        os.getenv("K31_FIRST_EXIT") == "1"
        and runner.world == 8
        and runner.dcp == 1
        and runner.num_spec == 7
        and runner.first_layer == 0
        and 2 not in aux
        and 3 not in aux
        and isinstance(dense, WholeLayer)
        and dense.dense_tail is not None
        and isinstance(head, KdaRun)
        and not head.owner.stub
        and not head.first
        and head.width == 8
        and head.join_key is None
        and head.packed_inputs is not None
        and [k.layer.layer_idx for k in head.layers] == [1, 2]
        and isinstance(member, RunMember)
        and member.head is head
        and run.can_start_exit(head.key)
    )


def _dense_tail_probe(run, candidate, grid, cpu):
    """K31_TAIL_HINTS / K31_TAIL_FASTSIG reach the checked dense grid key
    through ``run.dense_grid_key`` (every comparison of that key sees them). If any rank
    cannot compile it, all ranks switch the options off again and rebuild the plain grid
    key.
    """
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    ok = True
    try:
        compile_run(run, grid)
    except Exception as exc:
        logger.warning(
            "K31_TAIL_HINTS / K31_TAIL_FASTSIG unavailable on the dense entry (%s)", exc
        )
        ok = False
    if tp_agree(ok, cpu):
        logger.info(
            "K31_TAIL_HINTS / K31_TAIL_FASTSIG enabled on the dense first launch: %s",
            run.dense_tail(),
        )
        return grid
    run.disable_dense_tail()
    plain = run.dense_grid_key(candidate)
    assert plain is not None
    return plain


def _dense_prewarm_variants(grid):
    """The compiled variants of the dense grid key this environment launches:
    the grid itself, its dense-lookup build and the
    NF12 gate/up build on the lookup (K31_DENSE_LOOKUP / K31_DENSE_NF12):
    [(key, dense_lookup)]. The L0 sweep is sized from the smallest, so every one of them
    passes ``run.prewarm_guard``."""
    variants = [(grid, False)]
    if os.getenv("K31_DENSE_LOOKUP") == "1":
        variants.append((grid, True))
        if os.getenv("K31_DENSE_NF12") == "1":
            variants.append((replace(grid, dense_nf12=1), True))
    return variants


def _dense_prewarm_probe(run, candidate, grid, cpu):
    """K31_CODE_PREWARM_L0=1: the dense first launch L0 (dense layer 0 + the two
    KDA layers, a 213 KB text: the only mono launch
    without the code-object sweep) sweeps its own code object into L2 like the groups
    do. N
    windows = ``run.prewarm_windows`` of the SMALLEST
    compiled variant this environment launches (16 KB margin: no variant is derived
    later), carried by ``run.dense_grid_key`` (``run.set_dense_prewarm``: every
    comparison of the dense key sees it); every variant of the swept key is compiled
    here under ``run.prewarm_guard``. If any rank fails
    all ranks keep the plain grid key."""
    from .peer import tp_agree

    trial, windows = None, 0
    try:
        ends = []
        for key, lookup in _dense_prewarm_variants(grid):
            compile_run(run, key, dense_lookup=lookup)
            end = run.code_text_end(run.build(key, dense_lookup=lookup))
            if not end:
                raise ValueError("the code object of a dense variant cannot be read")
            ends.append(end)
        windows = run.prewarm_windows(
            min(ends)
            # the group margin: every variant is compiled and guarded below, the sizing
            # needs no extra slack
        )
        if windows:
            run.set_dense_prewarm(windows)
            trial = run.dense_grid_key(candidate)
            for key, lookup in _dense_prewarm_variants(trial):
                compile_run(run, key, dense_lookup=lookup)
    except Exception as exc:
        logger.warning(
            "K31_CODE_PREWARM_L0 unavailable on the dense first launch (%s)", exc
        )
        trial = None
    if tp_agree(trial is not None, cpu):
        assert trial is not None
        logger.info(
            "K31_CODE_PREWARM_L0: %d windows on the dense first launch", windows
        )
        return trial
    run.set_dense_prewarm(0)
    plain = run.dense_grid_key(candidate)
    assert plain is not None
    return plain


def _dense_join(first, head, aux, cpu):
    """After ordinary first-exit admission, try adding the dense pair."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    candidate = None
    if (
        os.getenv("K31_DENSE_JOIN") == "1"
        and first.paired_dense is not None
        and 1 not in aux
    ):
        pair = first.paired_dense[0]
        key = head.exit_key
        if (
            key.pack_column == -1
            and key.gate_norm
            and key.stream_states
            and key.xpad == 15
            and key.pre == 1
            and pair.out_eps == key.out_eps
            and pair.onorm_eps == key.onorm_eps
            and pair.mlp_eps == key.m_eps
            and pair.mlp_out_eps == key.m_out_eps
            and key.lower_bound == -5.0
        ):
            candidate = replace(key, dense_first=True)
    if not tp_agree(candidate is not None, cpu):
        return
    assert candidate is not None
    grid = run.dense_grid_key(candidate) if os.getenv("K31_ROUTE_GRID") == "1" else None
    options = [candidate]
    # The grid changes the number of peer router partials. Every rank
    # must compile the same variant before any rank captures it.
    if tp_agree(grid is not None, cpu):
        assert grid is not None
        if any(run.dense_tail().values()):
            grid = _dense_tail_probe(run, candidate, grid, cpu)
        if (
            os.getenv("K31_CODE_PREWARM_L0") == "1"
        ):  # after the tail options: the sweep is sized from THAT grid key
            grid = _dense_prewarm_probe(run, candidate, grid, cpu)
        options.insert(0, grid)
    for option in options:
        try:
            compile_run(run, option)
            ready = True
        except Exception as exc:
            logger.warning("K31_DENSE_JOIN compilation failed (%s)", exc)
            ready = False
        if tp_agree(ready, cpu):
            first.dense_head = head
            head.dense_exit = option
            logger.info("K31_DENSE_JOIN enabled through DSA 3 projection")
            return


def _w2_mode(w13_mode, cpu):
    """Agree once on W2 scales (1) or scales with grouped issue (2)."""
    from .peer import tp_min

    level = int(os.getenv("K31_W2_SCALE") == "1")
    if level and w13_mode == 1 and os.getenv("K31_W2_GROUP") == "1":
        level = 2
    return tp_min(level, cpu)


def _w2_options(key, ready, cpu, *, grid=False, group=False):
    """Agree on W2 options first. A grid compile failure keeps that ordering."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree, tp_min

    wc = replace(key, w2_scale=1)
    # A shifted column can be local to a single rank. All ranks must
    # enter the same sequence of compilation checks, including fallback.
    level = int(ready)
    # TP8 replay only improved on these block counts. Six blocks
    # regressed even though the receive layout was compatible.
    if (
        ready
        and os.getenv("K31_FINAL_SYNC") == "1"
        and wc.nblocks in (4, 7, 8)
        and run.can_overlap_final(wc)
    ):
        level = 2
    agreed = tp_min(level, cpu)
    if not agreed:
        return []
    options = [wc]
    if agreed == 2:
        options.insert(0, replace(wc, final_sync=1))
    # This branch depends on the common startup decision. Check per-group
    # eligibility separately, including rank-local shifted input columns.
    if grid and tp_agree(run.can_route_grid(wc), cpu):
        options.insert(0, replace(options[0], route_grid=1))
    # Add only the best agreed schedule with grouped issue. A failure
    # on any rank resumes the original grid, FINAL and WC1 fallback list.
    # Four-block non-writing joins only improved consistently when
    # combined with both scheduling options. Use the agreed options
    # here since a shifted column may be present on just one rank.
    use_group = (
        wc.nblocks != 4 or wc.bw or (options[0].route_grid and options[0].final_sync)
    )
    # At DSA 43 only one rank has a shifted column. All ranks got
    # the same negative grid vote above. Recheck the full schedule
    # together and leave WC1 as the fallback if any worker declines.
    if (
        grid
        and group
        and wc.ug_scale == 1
        and not use_group
        and not options[0].route_grid
    ):
        joint = replace(wc, w2_group=1, route_grid=1, final_sync=1)
        if tp_agree(
            os.getenv("K31_FINAL_SYNC") == "1" and run.can_route_grid(joint), cpu
        ):
            options.insert(0, joint)
    if group and wc.ug_scale == 1 and use_group:
        options.insert(0, replace(options[0], w2_group=1))
    # Retest after grouping when the first agreement failed. A shifted
    # column may be local to one rank, so branch on the agreed grid
    # decision. Keep grouped W2 as a fallback on a grid compile failure.
    if (
        grid
        and group
        and use_group
        and not options[0].route_grid
        and tp_agree(run.can_route_grid(options[0]), cpu)
    ):
        options.insert(0, replace(options[0], route_grid=1))
    return options


def _reserved_at(run, head, key, device) -> int:
    """Start of the rank-local eight-slot reservation, zero if unavailable."""
    owner = getattr(head, "owner", None)
    at = getattr(owner, "premix_at", 0)
    buf = getattr(owner, "k1s", None)
    if (
        type(at) is int
        and at > 0
        and at % 256 == 0
        and not getattr(owner, "stub", False)
        and len(head.layers) == 3
        and key.join == 2
        and isinstance(buf, torch.Tensor)
        and buf.dtype == torch.uint8
        and buf.device == device
        and buf.is_contiguous()
        and buf.data_ptr() != 0
        and buf.data_ptr() % 256 == 0
        and at + run.PREMIX_BYTES <= buf.nbytes
        and at >= run.k1s_bytes(key)
    ):
        return at
    return 0


def _selected_blocks(name: str, allowed) -> frozenset[int]:
    """An invalid or empty list disables the whole option."""
    value = os.getenv(name, "")
    if value in ("", "0"):
        return frozenset()
    blocks = value.split(",")
    if not set(blocks).issubset(map(str, allowed)):
        logger.warning("Ignoring unsupported %s=%r", name, value)
        return frozenset()
    return frozenset(map(int, blocks))


def _k1_sign_starts(run) -> frozenset[int]:
    blocks = _selected_blocks("K31_K1_SIGNS", run.K1_SIGN_GROUPS)
    starts = _selected_blocks("K31_K1_SIGN_GROUPS", range(3, 88, 4))
    return starts.union(first for nb in blocks for first in run.K1_SIGN_GROUPS[nb])


# Start -> (rank with an adjusted column, column, early router X).
# Every rank must use the same release protocol, including ranks with
# ordinary packed weights in a group with one shifted shard.
_BF16_JOINS = {
    11: (-1, -1, 0),
    23: (-1, -1, 0),
    35: (2, 106, 1),
    # the unshifted NB5 / NB6 block writers: relay (no router X)
    47: (-1, -1, 0),
    55: (7, 117, 0),
    59: (-1, -1, 0),
    71: (3, 96, 1),
    83: (2, 122, 1),
}


def _bf16_join_starts() -> frozenset[int]:
    if not _bf16_ln_owner():
        return frozenset()
    return _selected_blocks("K31_BF16_JOIN_GROUPS", _BF16_JOINS)


def _bf16_join_trial(run, head, first):
    runner, key = head.runner, head.exit_key
    shifted, column, router_x = _BF16_JOINS[first]
    packed, signed = head.packed_inputs, head.signed_inputs
    if not (
        runner.world == 8
        and runner.dcp == 1
        and 0 <= runner.rank < 8
        and head.table_rows is None
        and head.k2_tiles is not None
        and head.k2_tiles.first == first
        and packed is not None
        and signed is not None
        and len(packed) == len(signed) == 3
        and key is not None
        and key.k1_signs == 1
        and key.ln_owner == 96
        and not (key.premix_at or key.router_x or key.k1_relay)
        and key.pack_column == (column if runner.rank == shifted else -1)
        and run.can_k1_signs(key, first=first)
        and _reserved_at(run, head, key, runner.scratch.device) == run.BF16_PREMIX_AT
    ):
        return None, None
    for source, alt in zip(packed, signed, strict=True):
        if source.column != key.pack_column:
            return None, None
        alt.check(source, source.data.data_ptr())
    trial = replace(key, premix_at=run.BF16_PREMIX_AT, k1_relay=1, router_x=router_x)
    buf = head.owner.k1s
    if not (
        run.use_bf16_premix(trial)
        and run.can_k1_signs(trial, first=first)
        and buf.ndim == 1
        and buf.nbytes >= run.k1s_bytes(trial)
    ):
        return None, None
    words = None
    if router_x:
        words = buf.narrow(0, run.X_START_AT, run.X_START_BYTES).view(torch.int32)
        prev = runner.early_lse_words
        if prev is not None and not (
            prev.device == words.device
            and prev.dtype == words.dtype
            and prev.shape == words.shape
            and prev.is_contiguous()
            and prev.data_ptr() == words.data_ptr()
        ):
            return None, None
    return trial, words


def _configure_bf16_joins(by, cpu, compile_run, signed):
    """Promote the complete schedule or retain the signed key after LN admission."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    starts = _bf16_join_starts()
    if not tp_agree(bool(starts), cpu):
        return
    admitted = []
    # The signed list is common to all ranks. Local selections can differ.
    for first in signed:
        if first not in _BF16_JOINS:
            continue
        head = by[first + 1]
        candidate = words = None
        if first in starts:
            try:
                trial, tail = _bf16_join_trial(run, head, first)
                if trial is not None:
                    compile_run(run, trial)
                    candidate, words = trial, tail
            except Exception as exc:
                logger.warning("BF16 join unavailable at DSA %d (%s)", first, exc)
        if tp_agree(candidate is not None, cpu):
            assert candidate is not None
            if words is not None:
                head.runner.early_lse_words = words
            head.exit_key = candidate
            admitted.append(first)
    logger.info("K31_BF16_JOIN_GROUPS enabled on DSA groups %s", admitted)


def _bf16_premix_starts() -> frozenset[int]:
    return (
        _selected_blocks(
            "K31_BF16_PREMIX_GROUPS",
            (i for i in range(3, 88, 4) if i % 12 != 11 or i in (47, 59)),
        )
        - _bf16_join_starts()
    )


def _configure_bf16_premix(by, cpu, compile_run, signed):
    """Upgrade only already agreed signed keys before any descriptor capture."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    starts = _bf16_premix_starts()
    if not tp_agree(bool(starts), cpu):
        return
    compiled = set()
    admitted = []
    # All ranks have the same signed list, even if their environment differs.
    for first in signed:
        head = by[first + 1]
        key = head.exit_key
        candidate = None
        try:
            if (
                first in starts
                and head.runner.world == 8
                and head.table_rows is None
                and key is not None
                and not key.premix_at
                and _reserved_at(run, head, key, head.runner.scratch.device)
                == run.BF16_PREMIX_AT
            ):
                trial = replace(key, premix_at=run.BF16_PREMIX_AT)
                if run.use_bf16_premix(trial) and run.can_k1_signs(trial, first=first):
                    if trial not in compiled:
                        compile_run(run, trial)
                        compiled.add(trial)
                    candidate = trial
        except Exception as exc:
            logger.warning("BF16 premix unavailable at DSA %d (%s)", first, exc)
        if tp_agree(candidate is not None, cpu):
            assert candidate is not None
            head.exit_key = candidate
            admitted.append(first)
    logger.info("K31_BF16_PREMIX_GROUPS enabled on DSA groups %s", admitted)


def _bf16_ln_owner() -> int:
    return 96 if os.getenv("K31_BF16_LN_OWNER") == "96" else 0


def _configure_bf16_ln_owner(by, cpu, compile_run, signed):
    """Keep the admitted signed or premixed key if any rank declines."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    owner = _bf16_ln_owner()
    if not tp_agree(bool(owner), cpu):
        return
    compiled = set()
    admitted = []
    for first in signed:
        head = by[first + 1]
        key = head.exit_key
        candidate = None
        try:
            if (
                head.runner.world == 8
                and head.table_rows is None
                and head.signed_inputs is not None
                and key is not None
                and not key.ln_owner
                and run.can_bf16_ln_owner(key)
                and run.can_k1_signs(key, first=first)
            ):
                trial = replace(key, ln_owner=owner)
                if trial not in compiled:
                    compile_run(run, trial)
                    compiled.add(trial)
                candidate = trial
        except Exception as exc:
            logger.warning("BF16 LN owner unavailable at DSA %d (%s)", first, exc)
        if tp_agree(candidate is not None, cpu):
            assert candidate is not None
            head.exit_key = candidate
            admitted.append(first)
    logger.info("K31_BF16_LN_OWNER=%d enabled on DSA groups %s", owner, admitted)


def _bf16_x_starts() -> frozenset[int]:
    """Only explicit native non-writing groups with validated layouts."""
    return _selected_blocks(
        "K31_BF16_X_GROUPS",
        (i for i in range(3, 88, 4) if i % 12 != 11 and i != 55),
    )


def _configure_bf16_x(by, cpu, compile_run, signed):
    """Attach the start receipts only after all peers admit the full join."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    starts = _bf16_x_starts()
    if not tp_agree(bool(starts), cpu):
        return
    compiled = set()
    admitted = []
    for first in signed:
        head = by[first + 1]
        key = head.exit_key
        runner = head.runner
        words = None
        try:
            if (
                first in starts
                and runner.world == 8
                and head.table_rows is None
                and head.signed_inputs is not None
                and key is not None
                and run.can_router_x(key)
                and run.can_k1_signs(key, first=first)
                and _reserved_at(
                    run, head, replace(key, premix_at=0), runner.scratch.device
                )
                == run.BF16_PREMIX_AT
            ):
                trial = replace(key, router_x=1)
                buf = head.owner.k1s
                if buf.ndim == 1 and buf.nbytes >= run.k1s_bytes(trial):
                    tail = buf.narrow(0, run.X_START_AT, run.X_START_BYTES).view(
                        torch.int32
                    )
                    # One clear per step (eager and both embedding paths).
                    # Never replace another buffer's clear or an LSE region.
                    existing = runner.early_lse_words
                    if existing is None or (
                        existing.data_ptr() == tail.data_ptr()
                        and existing.numel() == tail.numel()
                    ):
                        if trial not in compiled:
                            compile_run(run, trial)
                            compiled.add(trial)
                        words = tail
        except Exception as exc:
            logger.warning("BF16 router X unavailable at DSA %d (%s)", first, exc)
        if tp_agree(words is not None, cpu):
            assert words is not None
            runner.early_lse_words = words
            head.exit_key = trial
            admitted.append(first)
    logger.info("K31_BF16_X_GROUPS enabled on DSA groups %s", admitted)


def _k1_relay_starts() -> frozenset[int]:
    return _selected_blocks(
        "K31_K1_RELAY_GROUPS", (i for i in range(3, 88, 4) if i % 12 != 11 and i != 55)
    )


def _configure_k1_relay(by, cpu, compile_run, signed):
    """Keep the prior signed key if any rank declines the new DMA schedule."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    starts = _k1_relay_starts()
    if not tp_agree(bool(starts), cpu):
        return
    compiled = set()
    admitted = []
    for first in signed:
        head = by[first + 1]
        key = head.exit_key
        candidate = None
        try:
            if (
                first in starts
                and head.runner.world == 8
                and head.table_rows is None
                and head.signed_inputs is not None
                and key is not None
                and run.can_k1_relay(key)
                and run.can_k1_signs(key, first=first)
            ):
                trial = replace(key, k1_relay=1)
                if trial not in compiled:
                    compile_run(run, trial)
                    compiled.add(trial)
                candidate = trial
        except Exception as exc:
            logger.warning("K1 relay unavailable at DSA %d (%s)", first, exc)
        if tp_agree(candidate is not None, cpu):
            assert candidate is not None
            head.exit_key = candidate
            admitted.append(first)
    logger.info("K31_K1_RELAY_GROUPS enabled on DSA groups %s", admitted)


def _configure_k1_palette(by, cpu, compile_run, signed):
    """Publish a complete layout and key together after the vote on each join.

    ``K31_K1_NF12=1`` [``K31_K1_NF12_GROUPS=39,...``]: a palette group
    first tries lossless NF12 K1 packets (runtime/k1_nf12, 12.036 instead of
    12.571 bits a value) on the same schedule, all ranks or none; it then never
    makes the palette copy. A group that does not fit keeps the palette."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .k1_nf12 import NF12K1Input
    from .k1_palette import PaletteInput
    from .peer import tp_agree

    # The relay block writers 11 23 35 71 83 use WRITER_ROT,
    # NB1 (3, 7) NB1_ROT, the NB4 join without LN GO (43) NB4_ROT and the NB5
    # BF16 join without router X (55) NB5J_ROT.
    allowed = (
        *(3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43),
        *(47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87),
    )
    starts = _selected_blocks("K31_K1_PALETTE_GROUPS", allowed)
    if not tp_agree(bool(starts), cpu):
        return
    nf12_starts = _exact_lever_starts("K31_K1_NF12")
    nf12_on = tp_agree(bool(nf12_starts), cpu)
    admitted = []
    nf12_admitted = []
    nf12_bytes = 0
    for first in signed:
        if first not in allowed:
            continue
        head = by[first + 1]
        key = head.exit_key
        prepared = None
        eligible = False
        try:
            eligible = bool(
                first in starts
                and key is not None
                and not key.k1_palette
                and head.runner.world == 8
                and head.runner.dcp == 1
                and 0 <= head.runner.rank < 8
                and head.table_rows is None
                and head.palette_inputs is None
                and head.k2_tiles is not None
                and head.k2_tiles.first == first
                and head.packed_inputs is not None
                and head.signed_inputs is not None
                and len(head.packed_inputs) == len(head.signed_inputs) == 3
                and run.can_k1_signs(key, first=first)
                and run.can_k1_palette(key)
            )
            if eligible:
                for source, signed_input in zip(
                    head.packed_inputs, head.signed_inputs, strict=True
                ):
                    signed_input.check(source, source.data.data_ptr())
        except Exception as exc:
            eligible = False
            logger.warning("K1 palette unavailable at DSA %d (%s)", first, exc)
        if nf12_on:
            # NF12 K1 in the palette's place, packed and verified on the
            # CPU from the original BF16 shards (as K31_NF12_O).
            nf12 = None
            candidate = None
            try:
                if eligible and first in nf12_starts:
                    candidate = replace(key, k1_palette=1, k1_nf12=1)
                    if run.can_k1_nf12(candidate):
                        compile_run(run, candidate)
                        nf12 = [
                            NF12K1Input.prepare(p, work_device=torch.device("cpu"))
                            for p in head.signed_inputs
                        ]
            except Exception as exc:
                logger.warning("K31_K1_NF12 unavailable at DSA %d (%s)", first, exc)
                nf12 = None
            if tp_agree(nf12 is not None, cpu):
                assert nf12 is not None and candidate is not None
                head.nf12_k1_inputs = nf12
                head.owner.tables.keep.extend(p.data for p in nf12)
                nf12_bytes += sum(p.data.nbytes for p in nf12)
                head.exit_key = candidate
                nf12_admitted.append(first)
                admitted.append(first)
                continue
            del nf12
        try:
            if eligible:
                trial = replace(key, k1_palette=1)
                compile_run(run, trial)
                # a block writer packs with WRITER_ROT
                writer = (
                    {"bw": 1}
                    if key.bw
                    else {"ln_go": key.ln_go, "router_x": key.router_x}
                )
                # DSA 43 (no LN GO) with NB4_ROT, 55 (no router X) NB5J_ROT
                prepared = [
                    PaletteInput.prepare(p, nblocks=key.nblocks, **writer)
                    for p in head.signed_inputs
                ]
        except Exception as exc:
            logger.warning("K1 palette unavailable at DSA %d (%s)", first, exc)
        if tp_agree(prepared is not None, cpu):
            assert prepared is not None
            head.palette_inputs = prepared
            head.owner.tables.keep.extend(p.data for p in prepared)
            head.exit_key = trial
            admitted.append(first)
        del prepared
    logger.info("K31_K1_PALETTE_GROUPS enabled on DSA groups %s", admitted)
    if nf12_on:
        logger.info(
            "K31_K1_NF12 enabled on DSA groups %s (%.1f MiB per rank, the "
            "palette copy %.1f MiB larger)",
            nf12_admitted,
            nf12_bytes / 2**20,
            len(nf12_admitted) * 3 * 3018240 / 2**20,
        )


# K31_MOMENT_PACE_GROUPS: DSA 87 (a190329) and the NB7 non-writers 75 / 79
# (run.MOMENT_PACE_SHAPES); "87" alone keeps the original selection.
_MOMENT_PACE = (75, 79, 87)


def _configure_moment_pace(by, cpu, compile_run, signed):
    """A schedule-only upgrade of the existing X and relay key per selected
    group (K31_MOMENT_PACE_GROUPS, a subset of _MOMENT_PACE), all ranks or none."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    starts = _selected_blocks("K31_MOMENT_PACE_GROUPS", _MOMENT_PACE)
    admitted = []
    for first in signed:
        if first not in starts:
            continue
        head = by[first + 1]
        key = head.exit_key
        candidate = None
        try:
            if (
                head.runner.world == 8
                and head.table_rows is None
                and head.signed_inputs is not None
                and key is not None
                and run.can_moment_pace(key)
            ):
                trial = replace(key, moment_pace=1)
                compile_run(run, trial)
                candidate = trial
        except Exception as exc:
            logger.warning("Moment pacing unavailable at DSA %d (%s)", first, exc)
        if tp_agree(candidate is not None, cpu):
            assert candidate is not None
            head.exit_key = candidate
            admitted.append(first)
    if admitted:
        logger.info("K31_MOMENT_PACE_GROUPS enabled on DSA groups %s", admitted)


def _configure_ln_go(by, cpu, compile_run, signed):
    """Use the X receipt bank only where every rank clears it each step."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    if 39 not in signed:
        return
    head = by[40]
    key = head.exit_key
    candidate = None
    try:
        if (
            os.getenv("K31_LN_GO_GROUPS") == "39"
            and head.runner.world == 8
            and head.table_rows is None
            and head.signed_inputs is not None
            and key is not None
            and run.can_ln_go(key)
            and run.can_k1_signs(key, first=39)
        ):
            buf = head.owner.k1s
            words = head.runner.early_lse_words
            if (
                buf is not None
                and buf.dtype == torch.uint8
                and buf.device == head.runner.scratch.device
                and buf.ndim == 1
                and buf.is_contiguous()
                and buf.data_ptr() % 256 == 0
                and buf.nbytes >= run.k1s_bytes(key)
                and words is not None
                and words.device == buf.device
                and words.dtype == torch.int32
                and words.is_contiguous()
                and words.nbytes == run.X_START_BYTES
                and words.data_ptr() == buf.data_ptr() + run.X_START_AT
            ):
                trial = replace(key, ln_go=1)
                compile_run(run, trial)
                candidate = trial
    except Exception as exc:
        logger.warning("Early LN reads unavailable at DSA 39 (%s)", exc)
    if tp_agree(candidate is not None, cpu):
        assert candidate is not None
        head.exit_key = candidate
        logger.info("K31_LN_GO_GROUPS enabled on DSA groups [39]")


def _bf16_lse_starts() -> frozenset[int]:
    return _selected_blocks(
        "K31_BF16_LSE_GROUPS",
        (i for i in range(3, 88, 4) if i % 12 != 11 and i != 55),
    )


def _configure_bf16_lse(by, cpu, compile_run, signed):
    """Widen the existing X clear only after all ranks commit a native LSE key."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    starts = _bf16_lse_starts()
    if not tp_agree(bool(starts), cpu):
        return
    compiled = set()
    admitted = []
    for first in signed:
        head = by[first + 1]
        runner = head.runner
        key = head.exit_key
        words = None
        try:
            if (
                first in starts
                and runner.world == 8
                and head.table_rows is None
                and head.signed_inputs is not None
                and key is not None
                and run.can_bf16_lse(key)
                and run.can_k1_signs(key, first=first)
            ):
                buf = head.owner.k1s
                prev = runner.early_lse_words
                size = run.X_START_BYTES + run.EARLY_LSE_BYTES
                if (
                    buf is not None
                    and buf.dtype == torch.uint8
                    and buf.device == runner.scratch.device
                    and buf.ndim == 1
                    and buf.is_contiguous()
                    and buf.data_ptr() % 256 == 0
                    and buf.nbytes >= run.X_START_AT + size
                    and prev is not None
                    and prev.dtype == torch.int32
                    and prev.device == buf.device
                    and prev.ndim == 1
                    and prev.is_contiguous()
                    and prev.nbytes in (run.X_START_BYTES, size)
                    and prev.data_ptr() == buf.data_ptr() + run.X_START_AT
                ):
                    trial = replace(key, bf16_lse=1)
                    if trial not in compiled:
                        compile_run(run, trial)
                        compiled.add(trial)
                    words = buf.narrow(0, run.X_START_AT, size).view(torch.int32)
        except Exception as exc:
            logger.warning("BF16 early LSE unavailable at DSA %d (%s)", first, exc)
        if tp_agree(words is not None, cpu):
            assert words is not None
            runner.early_lse_words = words
            head.exit_key = trial
            admitted.append(first)
    logger.info("K31_BF16_LSE_GROUPS enabled on DSA groups %s", admitted)


def _configure_k1_signs(by, cpu, compile_run):
    """Admit only complete local groups with a decoder on every TP rank."""
    from vllm.models.kimi_k3.amd.specialized_decode import levers
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .bf16_pack import PackedInput
    from .k1_signs import SignedInput
    from .peer import tp_agree

    starts = _k1_sign_starts(run)
    active = bool(starts and levers.is_conc1() and cpu is not None and cpu.size() == 8)
    if not tp_agree(active, cpu):
        return
    admitted: list[int] = []
    compiled = set()
    # Iterate in common order even if ranks have different environment values.
    for first in range(3, 88, 4):
        head = by.get(first + 1) if first in starts else None
        key = head.exit_key if isinstance(head, KdaRun) else None
        eligible = (
            key is not None
            and run.can_k1_signs(key, first=first)
            and head.runner.dcp == 1
            and head.table_rows is None
            and head.k2_tiles is not None
            and head.k2_tiles.first == first
            and head.signed_inputs is None
            and head.packed_inputs is not None
            and len(head.packed_inputs) == len(head.layers) == 3
            and all(
                isinstance(p, PackedInput) and p.column == key.pack_column
                for p in head.packed_inputs
            )
        )
        if not tp_agree(eligible, cpu):
            continue
        prepared = None
        try:
            assert key is not None
            signed = replace(key, k1_signs=1)
            if signed not in compiled:
                compile_run(run, signed)
                compiled.add(signed)
            prepared = [SignedInput.prepare(p) for p in head.packed_inputs]
        except Exception as exc:
            logger.warning("K1 signs unavailable at DSA %d (%s)", first, exc)
        if tp_agree(prepared is not None, cpu):
            assert prepared is not None
            head.signed_inputs = prepared
            head.owner.tables.keep.extend(p.data for p in prepared)
            head.exit_key = signed
            admitted.append(first)
        del prepared
    logger.info("K31_K1_SIGNS enabled on DSA groups %s", admitted)
    if admitted:
        _configure_bf16_premix(by, cpu, compile_run, admitted)
        _configure_bf16_ln_owner(by, cpu, compile_run, admitted)
        _configure_bf16_joins(by, cpu, compile_run, admitted)
        _configure_bf16_x(by, cpu, compile_run, admitted)
        _configure_k1_relay(by, cpu, compile_run, admitted)
        _configure_ln_go(by, cpu, compile_run, admitted)
        _configure_moment_pace(by, cpu, compile_run, admitted)
        # Last, since earlier X and LN checks expect a one-tile reset.
        _configure_bf16_lse(by, cpu, compile_run, admitted)
        _configure_k1_palette(by, cpu, compile_run, admitted)
        _configure_nf12_moe(by, cpu, compile_run, admitted)
        _configure_nf12_o(by, cpu, compile_run, admitted)
        # Private trial fields last: every earlier lever has settled the key.
        _configure_ar_gram(by, cpu, compile_run, admitted)
        _configure_seam9031(by, cpu, compile_run, admitted)
        _configure_route_fast(by, cpu, compile_run, admitted)
        _configure_kda_fast(by, cpu, compile_run, admitted)
        _configure_kda_fastsig(by, cpu, compile_run, admitted)
        _configure_dsa_merge(by, cpu, compile_run, admitted)
        _configure_dsa_early_l(by, cpu, compile_run, admitted)
        _configure_exit_score_fast(by, cpu, compile_run, admitted)
        _configure_index_nt(by, cpu, compile_run, admitted)
        _configure_writer_feats(by, cpu, compile_run, admitted)
        _configure_writer_move(by, cpu, compile_run, admitted)
        _configure_writer_gh(by, cpu, compile_run, admitted)
        # LAST: the sweep is sized from the compiled code object of the SETTLED
        # key (exit_score_fast / index_nt add ~40 KB: sized before them the smaller
        # groups would sweep 59-63 windows instead of 66; the settled images are
        # 305-325 KB)
        _configure_code_prewarm(by, cpu, compile_run, admitted)


def _rebind(inputs, old, new):
    """Palette / NF12 K1 descriptors bound to ``new`` in place of ``old``."""
    if inputs is None:
        return None
    out = []
    for p in inputs:
        i = next((i for i, s in enumerate(old) if getattr(p, "signed", None) is s), -1)
        out.append(p if i < 0 else p._replace(signed=new[i]))
    return out


def _device_memory(device):
    """(allocated, device free) bytes once the cached free blocks are returned."""
    if device is None or device.type != "cuda":
        return None
    torch.accelerator.synchronize(device)
    torch.accelerator.empty_cache()
    free, _ = torch.accelerator.get_memory_info(device)
    return torch.accelerator.memory_allocated(device), free


def _release_k1_signs(by, cpu) -> None:
    """K31_K1_RELEASE=1 [K31_K1_RELEASE_GROUPS=3,...]: free the signed K1
    copy (k1_signs.SignedInput.data, 3 x 93.6 MB a group and rank) of every
    group whose settled exit key decodes K1 from its palette or NF12 copy, all
    ranks or none per group.

    Only a captured joined exit whose key has k1_signs without k1_palette reads
    the signed words (k1_signs.redirect). Eager steps (also every FULL capture's
    warmup pass), materialize() and the non-joined launches read
    PackedInput.data under head.key / join_key, prefill the BF16 weight: both
    stay. Runs once every key is settled (after configure_final) and before
    vLLM's memory profiling, so the KV cache gets the memory. A released input
    keeps its addresses: SignedInput.check refuses it and every launch of the
    group checks that no K1 row points into it (_check_released)."""
    from types import SimpleNamespace

    from .k1_nf12 import for_capture as nf12_capture
    from .k1_palette import for_capture as palette_capture
    from .k1_signs import SignedInput
    from .peer import tp_agree

    starts = _exact_lever_starts("K31_K1_RELEASE")
    if not tp_agree(bool(starts), cpu):
        return
    released: list[int] = []
    freed = 0
    device = before = None
    # One vote a group, in the same order on every rank.
    for first in range(3, 88, 4):
        head = by.get(first + 1)
        plan = None
        try:
            key = head.exit_key if isinstance(head, KdaRun) else None
            old = head.signed_inputs if key is not None else None
            if (
                first in starts
                and key is not None
                and key.k1_signs == 1
                and key.k1_palette == 1
                and head.packed_inputs is not None
                and old is not None
                and len(head.packed_inputs) == len(old) == 3
                and all(type(s) is SignedInput and not s.released for s in old)
            ):
                new = [s.release() for s in old]
                view = SimpleNamespace(
                    exit_key=key,
                    signed_inputs=new,
                    palette_inputs=_rebind(head.palette_inputs, old, new),
                    nf12_k1_inputs=_rebind(head.nf12_k1_inputs, old, new),
                )
                # The capture's own selection and checks (PendingExit.emit).
                capture = nf12_capture if key.k1_nf12 else palette_capture
                for source, desc in zip(head.packed_inputs, capture(view), strict=True):
                    desc.check(source, source.data.data_ptr())
                plan = view
        except Exception as exc:
            logger.warning(
                "K31_K1_RELEASE keeps the signed K1 copy of DSA %d (%s)", first, exc
            )
            plan = None
        if not tp_agree(plan is not None, cpu):
            continue
        assert plan is not None
        old = head.signed_inputs
        if before is None:
            device = old[0].data.device
            before = _device_memory(device)
        data = [s.data for s in old]
        keep = head.owner.tables.keep
        keep[:] = [t for t in keep if all(t is not d for d in data)]
        head.released = tuple((s.address, s.data.nbytes) for s in old)
        freed += sum(d.nbytes for d in data)
        head.signed_inputs = plan.signed_inputs
        head.palette_inputs = plan.palette_inputs
        head.nf12_k1_inputs = plan.nf12_k1_inputs
        released.append(first)
        del old, data
    if not released:
        return
    after = _device_memory(device)
    measured = ""
    if before is not None and after is not None:
        dropped, gained = before[0] - after[0], after[1] - before[1]
        measured = (
            f", allocated -{dropped / 2**20:.1f} MiB, "
            f"device free +{gained / 2**20:.1f} MiB"
        )
        if dropped < freed:
            logger.warning(
                "K31_K1_RELEASE: %.1f MiB of the released copies are still referenced",
                (freed - dropped) / 2**20,
            )
    logger.info(
        "K31_K1_RELEASE freed the signed K1 copies of DSA groups %s (%.1f MiB per "
        "rank%s)",
        released,
        freed / 2**20,
        measured,
    )


def configure_exits(runner, by, cpu, aux):
    """Append one scored DSA projection to each compatible group."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_pre
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import DsaM1Layer
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree, tp_min
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import K2Tiles

    from .w2_scale import W2Scales
    from .w13_scale import W13Scales, agreed_mode

    if not tp_agree(os.getenv("K31_JOIN_EXIT") == "1" and runner.pull is not None, cpu):
        return
    scratch = ucmem.hand_off_zeros(
        dsa_pre.scratch_bytes(
            dsa_pre.DsaPreBuild(
                tokens=8, nblocks=8, delta=True, idx=True, score_ctas=256
            )
        ),
        runner.scratch.device,
    )
    compiled = {}
    linked: list[int] = []
    shared: list[int] = []
    # All ranks choose the same layout before any descriptor can reference it.
    tile = tp_agree(os.getenv("K31_K2_TILE") == "2", cpu)
    ahead = tile and tp_agree(os.getenv("K31_AR_AHEAD") == "1", cpu)
    write = ahead and tp_agree(os.getenv("K31_AR_WRITE") == "1", cpu)
    mode = agreed_mode(cpu, logger) if ahead else 0
    down_mode = mode and _w2_mode(mode, cpu)
    grid = bool(down_mode) and tp_agree(
        os.getenv("K31_ROUTE_GRID") == "1" and cpu is not None and cpu.size() == 8, cpu
    )
    registers = grid and tp_agree(os.getenv("K31_K2_REGS") == "1", cpu)
    panel_starts = _selected_blocks("K31_O_PANEL_GROUPS", range(3, 88, 4))
    up_starts = _selected_blocks("K31_BF16_UP_GROUPS", range(3, 88, 4))
    kda_starts = _selected_blocks("K31_KDA_OVERLAP_GROUPS", range(3, 88, 4))
    gridded: list[int] = []
    register_groups: list[tuple[int, int]] = []
    panel_groups: list[int] = []
    tiled_up_groups: list[int] = []
    kda_groups: list[int] = []
    down_packed: list[int] = []
    overlapped: list[int] = []
    grouped: list[int] = []
    down_bytes = 0
    packed: list[int] = []
    scale_bytes = 0
    early: list[int] = []
    retained = 0
    first_ready = tp_agree(_first_exit_ready(runner, by, aux, run), cpu)
    for i in sorted(by):
        head = by[i]
        if not isinstance(head, KdaRun):
            continue
        first = i == 1 and first_ready
        front = head.key if first else head.join_key
        if front is None:
            continue
        j = head.layers[-1].layer.layer_idx + 1
        dsa = by.get(j)
        candidate = None
        if (
            j not in aux
            and type(dsa) is DsaM1Layer
            and dsa.pre
            and dsa.front is None
            and dsa.pair_iq
            and dsa.width == dsa.q == 8
            and len(dsa.chunks) == 1
            and not dsa.layer.is_block_write_layer
            and (first or front.join == 2)
            and front.reorder == 1
        ):
            pre = dsa._pre_key(True, score=True)
            key = replace(front, exit_pre=pre.iw_scale)
            if pre.iw_scale > 0 and run.exit_build(key) == pre:
                candidate = key
        # One CPU collective, including when sharing is disabled. A
        # missing reservation or unsuitable matrix keeps the ordinary exit.
        offset = getattr(runner, "share_off", 0)
        level = int(candidate is not None)
        if (
            candidate is not None
            and candidate.inline_top
            and offset
            and runner.world == 8
            and runner.dcp == 1
            and dsa.tiled_pre is not None
            and _can_share(j, dsa.tiled_pre.get("w_qkv"), runner.scratch.device)
        ):
            level = 2
        level = tp_min(level, cpu)
        if not level:
            continue
        assert candidate is not None  # A nonzero minimum requires local support.
        options = [candidate]
        layers: list[Any] = []
        tiles = None
        scales = None
        down = None
        if level == 2:
            shared_key = replace(candidate, share_off=offset)
            options.insert(0, shared_key)
            if tile:
                producer = by.get(i - 1)
                if (
                    run.use_exit_regs(shared_key)
                    and shared_key.omap
                    and type(producer) is DsaM1Layer
                    and producer.next_run is head
                    and len(head.layers) == 3
                ):
                    try:
                        layers = [producer.layer, *(k.layer for k in head.layers)]
                        tiles = K2Tiles.prepare(
                            layers, runner.rank, runner.scratch.device
                        )
                    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
                        logger.warning("K2 tile setup failed at layer %d (%s)", i, exc)
                if tp_agree(tiles is not None, cpu):
                    tiled = replace(shared_key, k2tile=2)
                    options.insert(0, tiled)
                    if ahead and tp_agree(run.can_ar_ahead(tiled, write=write), cpu):
                        options.insert(0, replace(tiled, ar_ahead=1))
        if mode and level == 2:
            if tiles is not None and run.can_pack_w13(options[0]):
                try:
                    scales = W13Scales.prepare(layers, mode, runner.scratch.device)
                except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
                    logger.warning("W13 scale setup failed at layer %d (%s)", i, exc)
            if tp_agree(scales is not None, cpu):
                options.insert(0, replace(options[0], ug_scale=mode))
                if down_mode:
                    if run.can_pack_w2(options[0]):
                        try:
                            down = W2Scales.prepare(
                                layers, scales, runner.scratch.device
                            )
                        except (
                            AttributeError,
                            TypeError,
                            ValueError,
                            RuntimeError,
                        ) as exc:
                            logger.warning(
                                "W2 scale setup failed at layer %d (%s)", i, exc
                            )
                    extra = _w2_options(
                        options[0],
                        down is not None,
                        cpu,
                        grid=grid,
                        group=down_mode == 2,
                    )
                    if extra:
                        options[:0] = extra
                    else:
                        down = None
            else:
                scales = None
        # A failed compile on any rank leaves the original tiled option
        # and its fallback order intact.
        if registers and tp_agree(
            tiles is not None and run.can_k2_regs(options[0]), cpu
        ):
            layout = 2 if options[0].nblocks == 8 else 1
            options.insert(0, replace(options[0], k2_regs=layout))
            # A compile miss on any rank falls back to the register path.
            if tp_agree(i - 1 in panel_starts and run.can_o_panel(options[0]), cpu):
                options.insert(0, replace(options[0], o_panel=1))
            if tp_agree(i - 1 in up_starts and run.can_tile_up(options[0]), cpu):
                options.insert(0, replace(options[0], up_tiled=1))
            if tp_agree(i - 1 in kda_starts and run.can_overlap_kda(options[0]), cpu):
                options.insert(0, replace(options[0], kda_overlap=1))
        for option in options:
            if option not in compiled:
                try:
                    compile_run(run, option)
                    compiled[option] = True
                except Exception as err:
                    logger.warning(
                        "Kimi projection join failed at layer %d (%s)", j, err
                    )
                    compiled[option] = False
            if tp_agree(compiled[option], cpu):
                candidate_tiles = tiles
                if option.up_tiled:
                    candidate_tiles = None
                    try:
                        assert tiles is not None
                        candidate_tiles = tiles.with_up(layers, runner.rank)
                    except Exception as exc:
                        logger.warning(
                            "K2 BF16 up tiling failed at layer %d (%s)", i, exc
                        )
                    if not tp_agree(candidate_tiles is not None, cpu):
                        del candidate_tiles
                        continue
                head.w13_scales = scales if option.ug_scale else None
                if head.w13_scales is not None:
                    # A graph can retain descriptor addresses after recapture.
                    head.owner.tables.keep.append(head.w13_scales.data)
                    scale_bytes += head.w13_scales.data.nbytes
                    packed.append(i - 1)
                head.w2_scales = down if option.w2_scale else None
                if head.w2_scales is not None:
                    head.owner.tables.keep.append(head.w2_scales.data)
                    down_bytes += head.w2_scales.data.nbytes
                    down_packed.append(i - 1)
                if option.final_sync:
                    overlapped.append(i - 1)
                if option.w2_group:
                    grouped.append(i - 1)
                if option.route_grid:
                    gridded.append(i - 1)
                if option.k2_regs:
                    register_groups.append((i - 1, option.k2_regs))
                if option.o_panel:
                    panel_groups.append(i - 1)
                if option.up_tiled:
                    tiled_up_groups.append(i - 1)
                if option.kda_overlap:
                    kda_groups.append(i - 1)
                head.k2_tiles = candidate_tiles if option.k2tile else None
                head.k2_modules = list(layers)
                if head.k2_tiles is not None:
                    retained += head.k2_tiles.nbytes
                if option.ar_ahead:
                    early.append(i - 1)
                head.exit_key = option
                head.exit_layer = dsa
                head.exit_scratch = scratch
                if first:
                    _dense_join(by[0], head, aux, cpu)
                linked.append(j)
                if option.share_off:
                    shared.append(j)
                break
    _configure_k1_signs(by, cpu, compile_run)
    from .final import configure_final

    configure_final(runner, by, cpu, aux)
    # Every exit key is settled: free the signed K1 copies no launch reads.
    _release_k1_signs(by, cpu)
    if mode:
        logger.info(
            "K31_W13_SCALE=%d retained %.3f GiB per rank for DSA groups %s",
            mode,
            scale_bytes / 2**30,
            packed,
        )
    if os.getenv("K31_FINAL_SYNC") == "1":
        logger.info("K31_FINAL_SYNC=1 overlapped FINAL on DSA groups %s", overlapped)
    if os.getenv("K31_W2_GROUP") == "1":
        logger.info("K31_W2_GROUP=1 grouped W2 issue on DSA groups %s", grouped)
    if registers:
        logger.info("K31_K2_REGS=1 using BF16 X registers on %s", register_groups)
        if panel_starts:
            logger.info("K31_O_PANEL_GROUPS using BF16 panels on %s", panel_groups)
        if up_starts:
            logger.info("K31_BF16_UP_GROUPS tiled BF16 up rows on %s", tiled_up_groups)
        if kda_starts:
            logger.info("K31_KDA_OVERLAP_GROUPS staged state on %s", kda_groups)
    if os.getenv("K31_ROUTE_GRID") == "1":
        logger.info(
            "K31_ROUTE_GRID=1 using eight router waves on DSA groups %s", gridded
        )
    if down_mode:
        logger.info(
            "K31_W2_SCALE=1 retained %.3f GiB per rank for DSA groups %s",
            down_bytes / 2**30,
            down_packed,
        )
    if ahead:
        logger.info("K31_AR_AHEAD precomputed AttnRes for DSA groups %s", early)
    if tile:
        logger.info("K31_K2_TILE=2 retained %.3f GiB per rank", retained / 2**30)
    logger.info("K31_JOIN_EXIT compiled DSA projection layers %s", linked)
    if shared:
        logger.info("K31_SHARE_EXIT shared DSA projection layers %s", shared)


def configure_joins(runner, by, cpu, aux=()):
    """After pull setup, compile one variant for each eligible FINAL edge."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import (
        DsaM1Layer,
        verify_on,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k2_key
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    enabled = (
        os.getenv("K31_JOIN") == "1"
        and runner.akr_k2 is None
        and runner.k2_tl is None
        and not runner.fault
        and not verify_on()
    )
    if not tp_agree(enabled, cpu):
        return
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    digest = ""
    if (
        os.getenv("K31_INLINE_PAIR4") == "1"
        and runner.pull is not None
        and runner.pull.fused
    ):
        try:
            digest = run.inline_digest()
        except (OSError, ValueError) as exc:
            logger.warning("Inline Pair4 bitcode unavailable (%s)", exc)
    if not tp_agree(bool(digest), cpu):
        digest = ""

    compiled = {}
    linked: list[int] = []
    inline: list[int] = []
    # _link_handoffs excluded unsupported shapes and stubs and obtained
    # rank agreement on every next_run, including snapshot boundaries.
    for i in sorted(by):
        dsa = by[i]
        if type(dsa) is not DsaM1Layer or dsa.next_run is None:
            continue
        head = dsa.next_run
        entry = _k2_key(dsa.layer, runner, 8, False, True, dsa.key, uv_bf16=True)
        entry = replace(entry, reduce=False, dsa_pull=runner.pull is not None)
        key = joined_key(head.key, entry, len(head.layers))
        if not tp_agree(key is not None, cpu):
            continue
        if dsa.next_snapshot:
            key = replace(key, snapshot=1)
        # Compile before capture. Any failed rank keeps this edge on
        # the ordinary publisher and attempts the original joined build.
        candidates = [key]
        if digest and tp_agree(key.join == 2 and bool(dsa.score_ctas), cpu):
            candidates.insert(0, replace(key, inline_top=digest))
        for candidate in candidates:
            if candidate not in compiled:
                try:
                    compile_run(run, candidate)
                    compiled[candidate] = True
                except Exception as err:
                    logger.warning(
                        "Kimi joined DSA build failed at layer %d (%s)", i, err
                    )
                    compiled[candidate] = False
            if tp_agree(compiled[candidate], cpu):
                head.join_key = candidate
                linked.append(i)
                if candidate.inline_top:
                    inline.append(i)
                break
    if digest:
        logger.info("K31_INLINE_PAIR4 compiled DSA layers %s", inline)
    logger.info(
        "K31_JOIN compiled DSA layers %s (pull=%s)", linked, runner.pull is not None
    )
    configure_exits(runner, by, cpu, aux)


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
        i: k
        for i, k in decode.kernels[widths[0]].items()
        if i in kinds and isinstance(k, WholeLayer)
    }
    why = deployment_reasons(runner, list(ref.values()))
    run: Any = None
    over: dict = {}
    if not why:
        try:
            from vllm.models.kimi_k3.amd.specialized_decode.mono import run

            over = build_overrides({f.name for f in fields(run.RunBuild)})
        except Exception as exc:  # no run kernel in this tree, a bad ovexcide
            why = [f"{type(exc).__name__}: {exc}"]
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
        # Compare both builds under the first layer's write policy.
        # Clearing bw on the leader cannot recover options (group_heads)
        # already disabled by RunBuild for the entire write-first run.
        lambda i, j: keys0[i] == (replace(keys0[j], bw=1) if i in first else keys0[j]),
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
        if not stub and w == 8:
            configure_input_packing(heads, cpu)
        if over.get("handoff") and not stub and w == 8:
            _link_handoffs(by, heads, aux, cpu)
        runs.stats[w] = (len(heads), inrun, len(ref), left)
    if not runs.heads:
        logger.info("%s: no run of 2 .. %d KDA layers; separate launches", OFF, limit)
        return None
    # K1 can start while CTAs still poll K2 in the runner's scratch.
    # Reserve a separate tail once after the maximum across all widths.
    # This tensor stays owned by Runs through capture and graph replay.
    joins = _bf16_join_starts()
    if not stub and 8 in runs.heads and (_bf16_premix_starts() or joins):
        at = (k1s + 255) // 256 * 256
        # An unavailable NB8 suffix must not disable the other premix groups.
        extra: tuple[int, ...] = (0,)
        if (
            at == run.BF16_PREMIX_AT
            and _bf16_ln_owner()
            and (_bf16_x_starts() or any(_BF16_JOINS[i][2] for i in joins))
        ):
            # Only native premix uses this extension. On OOM retry the
            # unchanged native reservation before falling back to plain K1.
            extra = (run.X_START_AT + run.X_START_BYTES - at - run.PREMIX_BYTES, *extra)
            if _bf16_lse_starts() & _bf16_x_starts():
                # Revert to X alone if this rank cannot hold both.
                extra = (extra[0] + run.EARLY_LSE_BYTES, *extra)
        for size in extra:
            try:
                runs.k1s = ucmem.hand_off_zeros(
                    at + run.PREMIX_BYTES + size, runner.scratch.device
                )
                runs.premix_at = at
                break
            except torch.OutOfMemoryError as exc:
                logger.warning("Kimi premix reservation failed (%s)", exc)
    if runs.k1s is None:
        runs.k1s = ucmem.hand_off_zeros(k1s, runner.scratch.device)
    return runs


def _configure_nf12_moe(by, cpu, compile_run, signed):
    """``K31_NF12_MOE=mode`` (bit 0 SD, bit 1 UP): lossless NF12 shared-down
    and latent-up payloads for the joined groups, all ranks or none per group.

    Each rank packs its own BF16 shards of the group's four layers, checks that
    every lane operand decodes bit-exactly, and keeps the BF16 originals for
    every other path. A group whose SD shards do not fit falls back to UP only.

    ``K31_NF13_SD=1``: a group whose SD shards do not fit NF12 (DSA
    groups 11, 19, 23) packs SD in NF13 (4-bit offsets, 13 bits a value, no
    unfit shard) with BF16 UP (mode 4; the UP codec is neutral next to the SD
    codec and negative alone: replay g39 -1.4, g87 -0.6 us) instead of the
    UP-only fallback; ``=3``: SD13 with the UP mode (mode 6); ``=2``: NF13 SD
    (+ the UP mode) on every group (A/B against NF12).
    """
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .nf12moe import NF12Moe
    from .peer import tp_agree

    mode = int(os.getenv("K31_NF12_MOE", "0") or 0)
    if not tp_agree(mode in (1, 2, 3), cpu):
        return
    wide = int(os.getenv("K31_NF13_SD", "0") or 0)
    if not tp_agree(wide in (0, 1, 2, 3), cpu):
        wide = 0
    tries = [mode, mode & 2]
    if mode & 1 and wide:
        sd13 = 4 if wide == 1 else 4 | (mode & 2)
        tries = [sd13, mode & 2] if wide == 2 else [mode, sd13, mode & 2]
    admitted: list[tuple[int, int]] = []
    total = 0
    for first in signed:
        head = by.get(first + 1)
        key = getattr(head, "exit_key", None)
        packed = None
        trial = None
        try:
            if (
                isinstance(head, KdaRun)
                and key is not None
                and not key.sq9009
                and head.k2_modules is not None
                and len(head.k2_modules) == 4
                and head.k2_tiles is not None
                and head.k2_tiles.first == first
                and len(head.k2_tiles.up_addresses) == 8
            ):
                sources = [
                    (m.mlp.shared_experts.down_proj.weight, row["w_up"][0].tensor)
                    for m, row in zip(
                        head.k2_modules, head.k2_tiles.layers, strict=True
                    )
                ]
                for want in tries:
                    if not want:
                        break
                    candidate = replace(key, sq9009=want)
                    if not run.can_sq9009(candidate):
                        break
                    nf12, unfit = NF12Moe.pack(
                        first, sources, want, work_device=torch.device("cpu")
                    )
                    if nf12 is not None:
                        compile_run(run, candidate)
                        packed, trial = nf12, candidate
                        break
                    logger.info(
                        "K31_NF12_MOE mode %d does not fit DSA %d (%s)",
                        want,
                        first,
                        unfit,
                    )
        except Exception as exc:
            logger.warning("K31_NF12_MOE unavailable at DSA %d (%s)", first, exc)
            packed = trial = None
        mode_here = trial.sq9009 if trial is not None else 0
        # All ranks or none, and every rank with the same mode. tp_agree
        # returns the same value everywhere, so ranks make the same calls.
        ok = tp_agree(packed is not None, cpu) and any(
            tp_agree(mode_here == m, cpu) for m in (1, 2, 3, 4, 6)
        )
        if ok and packed is not None and trial is not None:
            head.nf12_moe = packed
            head.owner.tables.keep.extend(
                t for row in packed.data for t in row if t is not None
            )
            total += sum(t.nbytes for row in packed.data for t in row if t is not None)
            head.exit_key = trial
            admitted.append((first, trial.sq9009))
        del packed
    logger.info(
        "K31_NF12_MOE enabled on DSA groups %s (%.1f MiB per rank)",
        admitted,
        total / 2**20,
    )


def _configure_nf12_o(by, cpu, compile_run, signed):
    """``K31_NF12_O=1``: the staggered O of each joined group reads
    lossless NF12 copies of its four o_proj rank shards (RunBuild.nf_o), all
    ranks or none per group; ``K31_NF12_O_GROUPS=39,...`` restricts it.

    Each rank packs its own BF16 shards on the CPU and checks that every lane
    operand decodes bit-exactly. The BF16 originals stay (prefill and every
    other path read them): +16.0 MiB a layer and rank, taken from the KV cache
    budget (packed before the memory profile, as K31_NF12_MOE). A group with a
    task over 31 escapes (Kimi K3.1 layer 12) keeps the BF16 O.

    ``K31_NF13_O=1``: such a group tries NF13 (4-bit offsets, 13 bits a
    value, RunBuild.nf_o = 2, +1.4 MiB a layer over NF12) before keeping the
    BF16 O; ``=2``: NF13 on every group (A/B against NF12)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .nf12moe import NF12O
    from .peer import tp_agree

    starts = _exact_lever_starts("K31_NF12_O")
    if not tp_agree(bool(starts), cpu):
        return
    wide = int(os.getenv("K31_NF13_O", "0") or 0)
    if not tp_agree(wide in (0, 1, 2), cpu):
        wide = 0
    tries = (1, 2) if wide == 1 else (2,) if wide == 2 else (1,)
    admitted: list[int] = []
    total = 0
    for first in signed:
        head = by.get(first + 1)
        key = getattr(head, "exit_key", None)
        packed = None
        trial = None
        try:
            if (
                first in starts
                and isinstance(head, KdaRun)
                and key is not None
                and not key.nf_o
                and head.k2_modules is not None
                and len(head.k2_modules) == 4
                and run.can_nf_o(replace(key, nf_o=tries[0]))
            ):
                sources = [m.self_attn.o_proj.weight for m in head.k2_modules]
                for want in tries:
                    candidate = replace(key, nf_o=want)
                    nf12, unfit = NF12O.pack(
                        first,
                        sources,
                        work_device=torch.device("cpu"),
                        wide=want == 2,
                    )
                    if nf12 is not None:
                        compile_run(run, candidate)
                        packed, trial = nf12, candidate
                        break
                    logger.info(
                        "K31_NF12_O (nf_o %d) does not fit DSA %d (%s)",
                        want,
                        first,
                        unfit,
                    )
        except Exception as exc:
            logger.warning("K31_NF12_O unavailable at DSA %d (%s)", first, exc)
            packed = trial = None
        # All ranks or none; tp_agree returns the same value everywhere.
        if (
            tp_agree(packed is not None, cpu)
            and packed is not None
            and trial is not None
        ):
            head.nf12_o = packed
            head.owner.tables.keep.extend(packed.data)
            total += sum(t.nbytes for t in packed.data)
            head.exit_key = trial
            admitted.append(first)
        del packed
    logger.info(
        "K31_NF12_O enabled on DSA groups %s (%.1f MiB per rank)",
        admitted,
        total / 2**20,
    )


def _ar_gram_starts() -> frozenset[int]:
    """K31_AR_GRAM=1: every regular DSA group; K31_AR_GRAM_GROUPS=39,... a subset."""
    if os.getenv("K31_AR_GRAM") != "1":
        return frozenset()
    if not os.getenv("K31_AR_GRAM_GROUPS"):
        return frozenset(range(3, 88, 4))
    return _selected_blocks("K31_AR_GRAM_GROUPS", range(3, 88, 4))


def _configure_ar_gram(by, cpu, compile_run, signed):
    """K31_AR_GRAM=1: the scored exit's AttnRes seam without the MSQ round trip
    (premix arithmetic on in-register static blocks). Per group, all ranks or none."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    starts = _ar_gram_starts()
    if not tp_agree(bool(starts), cpu):
        return
    compiled = set()
    admitted = []
    for first in signed:
        head = by[first + 1]
        key = head.exit_key
        candidate = None
        try:
            if (
                first in starts
                and key is not None
                and not key.ar_gram
                and run.can_ar_gram(replace(key, ar_gram=0))
            ):
                trial = replace(key, ar_gram=1)
                if trial not in compiled:
                    compile_run(run, trial)
                    compiled.add(trial)
                candidate = trial
        except Exception as exc:
            logger.warning("K31_AR_GRAM unavailable at DSA %d (%s)", first, exc)
        if tp_agree(candidate is not None, cpu):
            assert candidate is not None
            head.exit_key = candidate
            admitted.append(first)
    logger.info("K31_AR_GRAM enabled on DSA groups %s", admitted)


def _configure_seam9031(by, cpu, compile_run, signed):
    """K31_LAYOUT_HINTS=1: layout hints (RunBuild.seam9031 bits 4 and 8: unlikely MSQ
    fallback and unlikely spin timeout record). Per group, all ranks or none.
    Bit-exact.
    """
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    hints = 4 | 8 if os.getenv("K31_LAYOUT_HINTS") == "1" else 0
    if not tp_agree(bool(hints), cpu):
        return
    compiled = set()
    admitted = []
    for first in signed:
        head = by[first + 1]
        key = head.exit_key
        candidate = None
        try:
            mask = hints
            if key is not None and not run.can_seam9031(replace(key, seam9031=0)):
                mask &= 8
            if key is not None and mask and not key.seam9031:
                trial = replace(key, seam9031=mask)
                if trial not in compiled:
                    compile_run(run, trial)
                    compiled.add(trial)
                candidate = trial
        except Exception as exc:
            logger.warning("seam9031 unavailable at DSA %d (%s)", first, exc)
        if tp_agree(candidate is not None, cpu):
            assert candidate is not None
            head.exit_key = candidate
            admitted.append((first, candidate.seam9031))
    logger.info("seam9031 (K31_LAYOUT_HINTS) on DSA groups %s", admitted)


def _exact_lever_starts(name: str) -> frozenset[int]:
    """``name=1``: every regular DSA group; ``name_GROUPS=39,...`` restricts it."""
    if os.getenv(name) != "1":
        return frozenset()
    if not os.getenv(f"{name}_GROUPS"):
        return frozenset(range(3, 88, 4))
    return _selected_blocks(f"{name}_GROUPS", range(3, 88, 4))


def _configure_exact_lever(by, cpu, compile_run, signed, name, field, admit):
    """A bit-exact RunBuild lever ``field = 1`` behind the env flag ``name``
    (``_exact_lever_starts``) on each settled group key that ``admit`` accepts:
    compiled first, then per group, all ranks or none."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    starts = _exact_lever_starts(name)
    if not tp_agree(bool(starts), cpu):
        return
    compiled = set()
    admitted = []
    for first in signed:
        head = by[first + 1]
        key = head.exit_key
        candidate = None
        try:
            if (
                first in starts
                and key is not None
                and not getattr(key, field)
                and admit(key)
            ):
                trial = replace(key, **{field: 1})
                if trial not in compiled:
                    compile_run(run, trial)
                    compiled.add(trial)
                candidate = trial
        except Exception as exc:
            logger.warning("%s unavailable at DSA %d (%s)", name, first, exc)
        if tp_agree(candidate is not None, cpu):
            assert candidate is not None
            head.exit_key = candidate
            admitted.append(first)
    logger.info("%s enabled on DSA groups %s", name, admitted)


def _configure_route_fast(by, cpu, compile_run, signed):
    """K31_ROUTE_FAST=1: route_grid's exact top-16 without the count and
    compaction barriers and wave 0's serial vote (RunBuild.route_fast); the
    same picks, order and weight bits. K31_ROUTE_FAST_GROUPS=39,... restricts it."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    _configure_exact_lever(
        by,
        cpu,
        compile_run,
        signed,
        "K31_ROUTE_FAST",
        "route_fast",
        run.can_route_fast,
    )


def _configure_kda_fast(by, cpu, compile_run, signed):
    """K31_KDA_FAST=1: the KDA recurrence on waves 0..3, 16 lanes a
    state row, plus the post-KDA alignment pad (RunBuild.kda_fast) on the K1
    palette NB4/NB8 joins (DSA 39, 87); bit-exact. K31_KDA_FAST_GROUPS=39
    restricts it."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    _configure_exact_lever(
        by,
        cpu,
        compile_run,
        signed,
        "K31_KDA_FAST",
        "kda_fast",
        run.can_kda_fast,
    )


def _configure_kda_fastsig(by, cpu, compile_run, signed):
    """K31_KDA_FASTSIG=1: the KDA sigmoids (decay / beta / output gates, conv
    SiLU) via v_rcp instead of the IEEE division (RunBuild.kda_fastsig); FP32 1-ulp
    differences, NOT bit-exact (replay P90 +0.92 / +1.04 us per group at DSA 39 / 87).
    K31_KDA_FASTSIG_GROUPS=39,... restricts it."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    _configure_exact_lever(
        by,
        cpu,
        compile_run,
        signed,
        "K31_KDA_FASTSIG",
        "kda_fastsig",
        run.can_kda_fastsig,
    )


def _configure_dsa_merge(by, cpu, compile_run, signed):
    """K31_DSA_MERGE=1: the DSA entry's merge (combine + W_UV + gate) with every
    partial / LSE load behind the flag barrier, register
    weights, the splits summed by one lane in the stock tree and the gate words loaded
    at the task start (RunBuild.dsa_merge); bit-exact.
    K31_DSA_MERGE_GROUPS=39,... restricts it."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    _configure_exact_lever(
        by,
        cpu,
        compile_run,
        signed,
        "K31_DSA_MERGE",
        "dsa_merge",
        run.can_dsa_merge,
    )


def _configure_dsa_early_l(by, cpu, compile_run, signed):
    """K31_DSA_EARLY_L=1: the DSA split exchanges its softmax denominators
    before PV (the early-LSE LDS protocol, no tagged LSE mailbox):
    no end barrier after PV, the LSE stored while PV runs (RunBuild.dsa_early_l);
    bit-exact. K31_DSA_EARLY_L_GROUPS=39,... restricts it."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    _configure_exact_lever(
        by,
        cpu,
        compile_run,
        signed,
        "K31_DSA_EARLY_L",
        "dsa_early_l",
        run.can_dsa_merge,
    )


def prewarmed_key(run, key, compile_run, margin=None):
    """``key`` (compiled) with ``code_prewarm`` = the windows its own compiled
    code object admits (``run.prewarm_windows``, ``margin``
    bytes short of its .text end), the trial compiled and its reach asserted; ``key``
    itself when it cannot sweep (already sweeping, not a
    joined 8-token run, code object unreadable or too small)."""
    margin = run.CODE_PREWARM_MARGIN if margin is None else margin
    if key.code_prewarm or not run.can_code_prewarm(key):
        return key
    end = run.code_text_end(run.build(key))
    windows = run.prewarm_windows(end, margin) if end else 0
    if not windows:
        return key
    trial = replace(key, code_prewarm=windows)
    compile_run(run, trial)  # the guard inside: the trial's own size is checked
    trial_end = run.code_text_end(run.build(trial))
    assert trial_end and run.prewarm_reach_ok(windows, trial_end, margin), (
        windows,
        trial_end,
    )
    return trial


def _configure_code_prewarm(by, cpu, compile_run, signed):
    """K31_CODE_PREWARM=1: wave 7 of every CTA pulls the first N pages of the
    kernel's own code object into
    L2 with LDS-DMA loads at the kernel start and at every layer top
    (RunBuild.code_prewarm = N windows of 4 KB);
    bit-exact (replay P90 +2.1 / +2.8 us per group at DSA 39 / 87 net of a same-code
    control). N is derived per key
    from the size of its compiled code object (``run.prewarm_windows``) and asserted
    again on the compiled trial
    (``run.prewarm_reach_ok``: no read beyond .text - 16 KB); a key whose size cannot be
    read is left alone.
    K31_CODE_PREWARM_GROUPS=39,... restricts it."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    starts = _exact_lever_starts("K31_CODE_PREWARM")
    if not tp_agree(bool(starts), cpu):
        return
    admitted = []
    for first in signed:
        head = by[first + 1]
        key = head.exit_key
        candidate = None
        try:
            if first in starts and key is not None:
                trial = prewarmed_key(run, key, compile_run)
                candidate = trial if trial.code_prewarm else None
        except Exception as exc:
            logger.warning("K31_CODE_PREWARM unavailable at DSA %d (%s)", first, exc)
        if tp_agree(candidate is not None, cpu):
            assert candidate is not None
            head.exit_key = candidate
            admitted.append(first)
    logger.info("K31_CODE_PREWARM enabled on DSA groups %s", admitted)


def _configure_exit_score_fast(by, cpu, compile_run, signed):
    """K31_EXIT_SCORE_FAST=1: the shared exit's index scoring with the
    prologue loads before the projections, two eager key pages a wave at its
    role's key point and the fifth page fetched with q (RunBuild.exit_score_fast);
    bit-exact. K31_EXIT_SCORE_FAST_GROUPS=39,... restricts it."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    _configure_exact_lever(
        by,
        cpu,
        compile_run,
        signed,
        "K31_EXIT_SCORE_FAST",
        "exit_score_fast",
        run.can_exit_score_fast,
    )


def _configure_index_nt(by, cpu, compile_run, signed):
    """K31_INDEX_NT=1 (after K31_EXIT_SCORE_FAST): the exit's index-K
    pages not written this launch load with the streaming hint at device scope
    (RunBuild.index_nt); bit-exact. K31_INDEX_NT_GROUPS=39,... restricts it."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    _configure_exact_lever(
        by,
        cpu,
        compile_run,
        signed,
        "K31_INDEX_NT",
        "index_nt",
        run.can_index_nt,
    )


def _configure_writer_feats(by, cpu, compile_run, signed):
    """K31_WRITER_FEATS=1: the seven AttnRes block writers keep the
    non-writer K1 unpack (k1_perm) and live-token W13 epilogue (ug_epi), and by
    cascade the moment / latent polls, ug_stream and paired PV stores where
    their final_sync=0 schedule admits them (RunBuild.writer_feats); bit-exact.
    K31_WRITER_FEATS_GROUPS=11,... restricts it."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    _configure_exact_lever(
        by,
        cpu,
        compile_run,
        signed,
        "K31_WRITER_FEATS",
        "writer_feats",
        run.can_writer_feats,
    )


def _configure_writer_gh(by, cpu, compile_run, signed):
    """K31_WRITER_GH=1: the NB5 AttnRes block writer (DSA 47) keeps the
    non-writer group_heads schedule (RunBuild.writer_gh; needs the K1 relay and
    K31_WRITER_FEATS, so it runs after them); K31_WRITER_GH_GROUPS=47 restricts it."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    from .peer import tp_agree

    starts = _exact_lever_starts("K31_WRITER_GH")
    if not tp_agree(bool(starts), cpu):
        return
    compiled = set()
    admitted = []
    for first in signed:
        head = by[first + 1]
        key = head.exit_key
        candidate = None
        try:
            if (
                first in starts
                and key is not None
                and not key.writer_gh
                and key.bw == 1
                and key.nblocks == 5
                and key.writer_feats
                and key.k1_relay
            ):
                trial = replace(key, writer_gh=1)
                if trial not in compiled:
                    compile_run(run, trial)
                    compiled.add(trial)
                candidate = trial
        except Exception as exc:
            logger.warning("K31_WRITER_GH unavailable at DSA %d (%s)", first, exc)
        if tp_agree(candidate is not None, cpu):
            assert candidate is not None
            head.exit_key = candidate
            admitted.append(first)
    logger.info("K31_WRITER_GH enabled on DSA groups %s", admitted)


def _configure_writer_move(by, cpu, compile_run, signed):
    """K31_WRITER_MOVE=1: on the NB5..8 AttnRes block writers (DSA 47,
    59, 71, 83) the appended basis work of the block-write layer runs on the
    KDA CTAs 56..95 after their KDA task instead of delaying the O CTAs 96..143
    (RunBuild.writer_move); bit-exact. K31_WRITER_MOVE_GROUPS=47,... restricts it."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import run

    _configure_exact_lever(
        by,
        cpu,
        compile_run,
        signed,
        "K31_WRITER_MOVE",
        "writer_move",
        run.can_writer_move,
    )
