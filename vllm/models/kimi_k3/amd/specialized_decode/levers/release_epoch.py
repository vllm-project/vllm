# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``K31_RELEASE_EPOCH=1``: the C1 output release without a marker on main.

AsyncOutput's release event (the output-copy stream and the next step's prep
stream wait on it) was a marker on the main queue between post_verify and the
DSpark stack: ~6 us of main time (7.6 us traced). Both waiters only need
post_verify complete, and the DSpark stack is the next main-queue operation:
its CTA 0 bumps the draft runner's epoch before any other work, so a bumped
epoch proves, by main stream order, that post_verify retired with its
release. Here:

* the draft runner's epoch lives in uncached memory (the bump is visible to
  every XCD right away);
* the acquire post_verify's idle plane-0 CTA records ``(ticket generation <<
  32) | epoch`` in an uncached word: the epoch value before this step's stack;
* a one-wave relay on the prep stream (after this step's DSpark context work)
  waits for that word, then for the epoch to move on, and the prep stream
  records the release event that the copy stream and the next prep wait for.

The relay can delay at most the one stack CTA that would share its CU: CTA 0
is placed on another CU and bumps the epoch before any inter-CTA wait, so it
cannot deadlock. If no stack follows (never on this path), the relay gives up
after ~1 s. Default off."""

import os

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.ops.ll_allreduce import _opaque0
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

# s_sleep 2 (~128 cycles) plus one uncached load round trip a poll: ~1 s.
_LIMIT = 1 << 20
_EVERY = 16384


def _due(n: int) -> bool:
    """Sample at 1024, 2048, 4096, 8192, then every _EVERY: short runs log too."""
    return n % _EVERY == 0 or (n >= 1024 and n & (n - 1) == 0)


def enabled() -> bool:
    return os.getenv("K31_RELEASE_EPOCH", "0") == "1"


@triton.jit
def _sleep():
    tl.inline_asm_elementwise(
        "s_sleep 2", "=v", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit(do_not_specialize=["generation"])
def _release_relay(word, epoch, timeouts, generation, LIMIT: tl.constexpr):
    """Wait until post_verify(generation) recorded the epoch it saw, then until
    the epoch moved on (the next stack started), on one wave."""
    # Triton's loads are not volatile: an opaque zero re-issues each poll.
    w = tl.load(word + _opaque0(), cache_modifier=".cv")
    spins = 0
    while ((w >> 32) != generation) & (spins < LIMIT):
        _sleep()
        w = tl.load(word + _opaque0(), cache_modifier=".cv")
        spins += 1
    seen = (w & 0xFFFFFFFF).to(tl.int32)
    e = tl.load(epoch + _opaque0(), cache_modifier=".cv")
    while (e == seen) & (spins < LIMIT):
        _sleep()
        e = tl.load(epoch + _opaque0(), cache_modifier=".cv")
        spins += 1
    if spins >= LIMIT:
        # Diagnostic only: the release then rests on elapsed time. An explicit
        # address selects a flat global atomic.
        address = timeouts.to(tl.int64) + 0 * spins.to(tl.int64)  # type: ignore[attr-defined]
        tl.atomic_add(address.to(tl.pointer_type(tl.int32)), 1, sem="relaxed")


class Relay:
    """One device's release word, its timeout counter and the epoch."""

    def __init__(self, epoch: torch.Tensor):
        from vllm.models.kimi_k3.amd.specialized_decode.runtime import ucmem

        device = epoch.device
        raw = ucmem.zeros(4096, device)
        self.word = raw[:8].view(torch.int64)
        self.timeouts = raw[64:68].view(torch.int32)
        self.epoch = epoch
        # Diagnostics: a non-blocking copy every _EVERY launches, read at the next.
        self.host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.launches = 0

    def warmup(self) -> None:
        _release_relay.warmup(
            self.word, self.epoch, self.timeouts, 17, LIMIT=_LIMIT, grid=(1,)
        )

    def launch(self, generation: int, stream: torch.cuda.Stream) -> None:
        with torch.cuda.stream(stream):
            _release_relay[(1,)](
                self.word, self.epoch, self.timeouts, generation, LIMIT=_LIMIT,
                num_warps=1,
            )  # fmt: skip
            self.launches += 1
            if _due(self.launches):
                # The previous sample completed long ago (same stream order).
                logger.info(
                    "K31_RELEASE_EPOCH: %d relays, timeouts %d (previous sample)",
                    self.launches, int(self.host[0]),
                )  # fmt: skip
                self.host.copy_(self.timeouts, non_blocking=True)


_relays: dict = {}


def epoch_tensor(device: torch.device):
    """The draft runner's epoch: uncached under this lever."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import ucmem

    return ucmem.zeros(4, device).view(torch.int32)


def relay_for(runner):
    """The relay of this runner's DSpark draft, or None: the drafter must be
    the draft monokernels with an uncached epoch (bumped at the start of every
    draft forward on main)."""
    if not enabled():
        return None
    spec = getattr(runner, "speculator", None)
    mono = getattr(spec, "_draft_mono", None)
    draft = getattr(mono, "runner", None)
    epoch = getattr(draft, "epoch", None)
    if (
        epoch is None
        or not getattr(draft, "uncached_epoch", False)
        or getattr(mono, "stack", None) is None
        or epoch.dtype != torch.int32
        or epoch.numel() != 1
    ):
        return None
    relay = _relays.get(epoch.device)
    if relay is None or relay.epoch is not epoch:
        relay = _relays[epoch.device] = Relay(epoch)
        relay.warmup()
        logger.info("K31_RELEASE_EPOCH: release relay on the prep stream ready")
    return relay
