# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's per-rank state: one scratch buffer every launch shares
(their mailbox tags differ), the device step epoch, the health words and the TP
group's peer memory.

Mailbox tags carry the epoch the model bumps once a forward (``step_begin``,
which a CUDA graph captures). Optional early LSE uses a dedicated tail
cleared at step start so even a skipped join cannot alias a wrapped epoch.

The peer buffer's first ``PEER_HEAD`` bytes hold the output rank's flags, a
word a rank (``alarm``): a rank whose wait gives up sets its word there before it
stores anything else. The kernels see the buffer past the head.
"""

import os
from typing import Any

import torch

from vllm.distributed import get_dcp_group, get_tp_group
from vllm.models.kimi_k3.amd.specialized_decode.mono.abi import PEER_HEAD
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import HEALTH_WORDS
from vllm.models.kimi_k3.amd.specialized_decode.runtime import M1C_QLENS, MAX_TOKENS
from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import PeerBuffer


class MonoRunner:
    """Collective: every TP rank builds it at the same point."""

    # amd_kernels K1 workspace / K2 runner (set by akr_k1k2.make_runner_state)
    akr_k1: Any
    akr_k2: Any

    def __init__(self, device: torch.device, dcp: int | None = None, m1: bool = True):
        """``dcp``: M1's ranks, 1 or the TP group (default: the DCP group's).
        ``m1``: the MLA layers run M1 (else vLLM's attention ops)."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono import layer
        from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import (
            dsa_front,
            dsa_pre,
            kda,
            mla,
            mla_back,
        )
        from vllm.models.kimi_k3.amd.specialized_decode.runtime import ucmem

        self.scratch = ucmem.hand_off_zeros(
            max(
                kda.scratch_bytes(
                    kda.KdaPreBuild(
                        tokens=MAX_TOKENS,
                        qlen=MAX_TOKENS,
                        nblocks=8,
                        delta=True,
                        state_len=3 + MAX_TOKENS,
                    )
                ),
                layer.scratch_bytes(layer.K2Build(tokens=MAX_TOKENS, nblocks=8)),
                mla.scratch_bytes(
                    mla.MlaPreBuild(tokens=MAX_TOKENS, nblocks=8, delta=True)
                ),
                dsa_pre.scratch_bytes(dsa_pre.max_build()),
                # K2's tagged x rows (layer.OPT_TAG_X), past every layout
                layer.tag_end(),
            ),
            device,
        )
        layer.TAG_READY = True
        self.epoch = torch.zeros(1, dtype=torch.int32, device=device)
        self.early_lse_words: torch.Tensor | None = None
        self.health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device=device)

        tp = get_tp_group()
        self.rank = tp.rank_in_group
        self.world = tp.world_size
        self.dcp = get_dcp_group().world_size if dcp is None else dcp
        # K2's regions, M1a's gathered query (QG), M1b's partials (CMB); no M1
        # peer memory at DCP1. At DCP8 the DSA layers' K2 combines in CMB too
        # (M1 or not), and without M1 dsa_front's bf16 QG takes M1a's place.
        self.m1 = m1
        dcp = self.dcp > 1
        self.mla_peer_off = layer.peer_bytes(MAX_TOKENS)
        self.dsa_qg_off = self.mla_peer_off if dcp and not m1 else None
        qg = mla.peer_bytes(MAX_TOKENS, self.dcp) if m1 else 0
        if self.dsa_qg_off is not None:
            qg = dsa_front.peer_bytes(dsa_front.QG_MAX_ROWS)
            # the sentinel regions sit past M1a's QG at its largest
            assert qg <= mla.peer_bytes(MAX_TOKENS, dsa_front.QG_RANKS)
        self.mla_post_off = self.mla_peer_off + (qg if dcp else 0)
        nbytes = (
            PEER_HEAD
            + self.mla_post_off
            + (mla_back.peer_bytes(MAX_TOKENS, self.dcp) if dcp else 0)
        )
        # K2's sentinel regions (layer.OPT_SENTS, all ones, both layer
        # parities) and RLOGP (layer.OPT_RLOG_PARTS), past every other region
        sent_lo = PEER_HEAD + layer.sent_offset()
        nbytes = max(nbytes, PEER_HEAD + layer.extra_peer_end())
        # dsa_front's gathered scores (SG), past those
        self.dsa_sg_off = None
        if self.dsa_qg_off is not None:
            self.dsa_sg_off = -(-layer.extra_peer_end() // 4096) * 4096
            sg = dsa_front.sg_peer_bytes(dsa_front.QG_MAX_ROWS)
            nbytes = max(nbytes, PEER_HEAD + self.dsa_sg_off + sg)
        # Reserve distinct uncached rows for folded TP8 graph replay. They
        # inherit the runner's zeroing, startup barrier and mapping lifetime.
        self.pull = None
        self.pull_offset = None
        self.share_off = 0
        if self.world == 8 and self.dcp == 1:
            from .pull import ROW_BYTES

            self.pull_offset = (nbytes + 255) // 256 * 256
            nbytes = self.pull_offset + ROW_BYTES
            # Reservation is local. configure_exits agrees on a common
            # offset and variant before any launch can access this suffix.
            if (
                os.getenv("K31_SHARE_EXIT") == "1"
                and os.getenv("K31_JOIN_EXIT") == "1"
                and os.getenv("K31_INLINE_PAIR4") == "1"
                and ROW_BYTES == 16384
                and nbytes - PEER_HEAD
                == (layer.extra_peer_end() + 255) // 256 * 256 + ROW_BYTES
            ):
                self.share_off = nbytes - PEER_HEAD
                nbytes += len(dsa_pre.SHARE_LAYERS) * dsa_pre.SHARE_BYTES
                # A separate shared projection for the adjacent DSA at 92.
                if os.getenv("K31_FINAL_JOIN") == "1":
                    nbytes += dsa_pre.SHARE_BYTES
        # Reserve private target logits after *all* attention peer regions.
        # This local reservation never changes the addresses of other users.
        self.head_offset = 0
        if (
            self.world == 8
            and self.dcp == 1
            and os.getenv("K31_HEAD_FAN") == "2"
            and os.getenv("K31_DRAFT_BF16_STACK") == "1"
            and os.getenv("K31_TARGET_HEAD_INLINE") == "1"
        ):
            from .head_fan import WORDS

            self.head_offset = (nbytes + 255) // 256 * 256
            nbytes = self.head_offset + WORDS * 4
        self.peers = PeerBuffer(nbytes, tp.cpu_group, self.rank, tp.world_size, device)
        self.peers.bytes.zero_()
        self.peers.bytes[sent_lo : sent_lo + layer.sent_bytes()].fill_(0xFF)
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=tp.cpu_group)
        layer.SENT_READY = True
        self.peer_table = self.peers.addresses + PEER_HEAD
        # The graph stores raw addresses. Keep their table for the entire
        # lifetime of the runner, including graph release and recapture.
        self.head_peers = (
            self.peers.addresses + self.head_offset if self.head_offset else None
        )
        self.alarm = int(self.peers.addresses[0].item()) + 4 * self.rank
        self.flags = self.peers.bytes[: 4 * tp.world_size].view(torch.int32)
        self.fault: dict = {}  # K2Build's fault_* fields (tests only)
        self.fuse_m1b = True  # an MLA layer's M1b runs in its K2's launch
        self.first_layer = -1  # the step's first kernel layer: bumps the epoch
        self.kda_prefix = ""  # a KDA layer's name: the step's metadata
        self.mla_prefix = ""  # an M1 layer's name: its decode metadata
        self.interleave = 1  # the DCP KV cache interleave
        self.num_spec = 0  # speculative tokens a request
        self.dsa_front: dict | None = None  # ``dsa.DsaFront``'s step buffers
        self.dsa_layers: tuple[int, ...] = ()  # the DSA layers (``dsa.pre_slots``)
        # ``dsa.WideDsaLayer``'s K2 outputs up to the MoE front, by width
        self.moe_front: dict = {}
        # amd_kernels K1 / K2 (VLLM_KIMI_AKR_K1 / _K2, default off): their own
        # workspaces
        from vllm.models.kimi_k3.amd import akr_k1k2

        akr_k1k2.make_runner_state(self, device, tp.cpu_group, self.rank)
        # VLLM_KIMI_SD_K2_TIMELINE=<dir> (debug): every K2 a timeline build (our
        # K2 on every layer, amd_kernels' not), its stamps a layer here
        self.k2_tl = K2Timeline.from_env(device, self.rank)

    @property
    def m1c(self) -> bool:
        """DCP1 at qlen 4 / 8 (M1b in K2): M1a writes a bf16 query, K2's launch
        runs the decode attention (M1c) first, its M1b merging the KV splits."""
        return self.dcp == 1 and self.num_spec + 1 in M1C_QLENS and self.fuse_m1b

    def step_begin(self) -> None:
        """Once a forward, before its first mono launch (a graph captures it)."""
        self.epoch.add_(1)
        # Discard stale headers even if this graph skipped an entry for a
        # whole tag period. The view includes the full native X prefix if
        # present. Both fused epoch starters clear this same view in-kernel.
        if self.early_lse_words is not None:
            self.early_lse_words.zero_()
        if self.akr_k1 is not None or self.akr_k2 is not None:
            from vllm.models.kimi_k3.amd import akr_k1k2

            akr_k1k2.step_begin(self)

    def launch_args(self) -> dict:
        return {
            "scratch": self.scratch,
            "epoch": self.epoch,
            "health": self.health,
            "alarm": self.alarm,
        }

    def peer_args(self) -> dict:
        return {"peers": self.peer_table, "rank": self.rank}


class K2Timeline:
    """``VLLM_KIMI_SD_K2_TIMELINE=<dir>``: K2's per-CTA stamps (``layer.TL_POINTS``
    s_memrealtime words a CTA) of every layer, one [BLOCKS, TL_POINTS] int64 record
    a layer index. While ``<dir>/go`` exists (create it once the graphs are
    captured: a copy from this thread during a capture would break it) a thread
    snapshots the records every ``VLLM_KIMI_SD_K2_TIMELINE_EVERY`` seconds, at
    most ``VLLM_KIMI_SD_K2_TIMELINE_N``, into ``<dir>/k2tl_rank<r>.pt``. A
    snapshot races the running step: a record can be one layer of a later step
    than the next (each record is whole once its launch ended)."""

    LAYERS = 128

    def __init__(self, device: torch.device, rank: int, path: str):
        from vllm.models.kimi_k3.amd.specialized_decode.mono import layer
        from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import BLOCKS

        self.buf = torch.zeros(
            self.LAYERS, BLOCKS, layer.TL_POINTS, dtype=torch.int64, device=device
        )
        self.device, self.rank, self.path = device, rank, path
        import threading

        self.thread: threading.Thread | None = None

    @classmethod
    def from_env(cls, device: torch.device, rank: int) -> "K2Timeline | None":
        import os

        path = os.environ.get("VLLM_KIMI_SD_K2_TIMELINE", "")
        if not path:
            return None
        os.makedirs(path, exist_ok=True)
        tl = cls(device, rank, path)
        tl.start()
        return tl

    def record(self, layer_idx: int) -> torch.Tensor:
        return self.buf[layer_idx]

    def start(self) -> None:
        import threading

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        import os
        import time

        every = float(os.environ.get("VLLM_KIMI_SD_K2_TIMELINE_EVERY", "1.0"))
        n = int(os.environ.get("VLLM_KIMI_SD_K2_TIMELINE_N", "60"))
        go = os.path.join(self.path, "go")
        out = os.path.join(self.path, f"k2tl_rank{self.rank}.pt")
        torch.accelerator.set_device_index(self.device)
        stream = torch.cuda.Stream(self.device)
        snaps: list = []
        while len(snaps) < n:
            time.sleep(every)
            if not os.path.exists(go):
                continue
            with torch.cuda.stream(stream):
                host = self.buf.to("cpu", non_blocking=True)
            stream.synchronize()
            snaps.append((time.time(), host.clone()))
            if len(snaps) % 10 == 0 or len(snaps) == n:
                torch.save(snaps, out)
