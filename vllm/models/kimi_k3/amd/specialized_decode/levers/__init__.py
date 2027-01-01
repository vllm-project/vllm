# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's extra levers (c1 / c4 latency): each an env flag,
on by default, that takes effect only once ``decode_backend=latency_specialized``
activates the gate (``SpecializedDecodeMixin.init_specialized_decode``, in every
worker before the weights load). Without it every lever is off and nothing
below is installed, so the stock decode runs exactly as before; a later stock
model in the same process turns the gate back off (installed patches then run
stock).

The levers that change vLLM's v1 engine code run as patches installed here on
activation (``install``): ``dspark`` (Markov sampling, the draft-only attention
groups), ``mla`` (the bs1 MLA planner, the sparse MLA indptr), ``runner``
(the logits rows slice, the target step's mark for the draft-only groups),
``tpgather`` (the draft's TP-split fc, the logits all-gather, the Markov
launches' TP split) and ``ctxkv`` (the draft's context K/V store). The
Kimi-K3 model state (``model_state``) and the model's own paths read
``lever_on`` directly.

The measured conc 1 deployment (``CONC1_SWITCHES``): six switches of the
kernels and the drafter take the measured stack's value where they are unset;
any other deployment, and a switch that is set, is as before."""

import os

import vllm.envs as envs

# DSpark's sequential Markov draft steps as one launch each (ops/markov_sample),
# for the preview's MLA draft and the release's GQA sliding-window draft.
MARKOV = "VLLM_K31_BEAT_MARKOV"
# The target step skips draft-only attention groups; the bs1 MLA planner (AITER
# MLA groups only: the preview's MLA draft; a GQA draft plans no schedule).
DRAFTMETA = "VLLM_K31_BEAT_DRAFTMETA"
# The mono kernels' cheap spin waits and bounded router ranking.
K2SYNC = "VLLM_K31_BEAT_K2SYNC"
# One launch each for the eager per-step prep; the logits rows slice.
EAGERPREP = "VLLM_K31_BEAT_EAGERPREP"
# K1's non-temporal per-token state snapshots.
KDAK1 = "VLLM_K31_BEAT_KDAK1"
# AITER's sampled top-k for the indexer's decode rows.
SAMPLED_TOPK = "VLLM_K3_INDEXER_SAMPLED_TOPK"
# The MXFP4 indexer's decode logits as ops/fp4_indexer_logits (AITER's scores).
INDEXER_LOGITS = "VLLM_K3_INDEXER_LOGITS"
# D1a also runs the MXFP4 indexer's prep.
PROLOGUE_INDEXER = "VLLM_KIMI_SD_DSA_PROLOGUE_INDEXER"
# A DFlash-family draft's replicated aux-hidden fc split over TP by output
# columns, then all-gathered (``tpgather``).
DRAFTFC = "VLLM_K31_BEAT_DRAFTFC"
# The lm_head logits all-gather over the TP group's AITER IPC all-gather
# (``tpgather``).
LOGITSAG = "VLLM_K31_BEAT_LOGITSAG"
# The fused Markov launches split the vocabulary over TP (``tpgather``).
MARKOVTP = "VLLM_K31_BEAT_MARKOVTP"
# A DFlash-family draft's context K norm, RoPE and cache writes as one launch
# (``ctxkv``).
CTXKV = "VLLM_K31_BEAT_CTXKV"
# The vocab-parallel input embedding as a replicated lookup (no all-reduce).
EMBEDREP = "VLLM_K31_BEAT_EMBEDREP"
# AITER's (fused) all-reduce of a few 7168 rows as one low-latency launch.
DRAFTAR = "VLLM_K31_BEAT_DRAFTAR"
# The draft levers' AITER IPC all-gathers as one low-latency launch.
LLAG = "VLLM_K31_BEAT_LLAG"
# The drafter's fc + context K/V on a side stream during the target's sampling.
SIDECTX = "VLLM_K31_BEAT_SIDECTX"
# The next target step's input prep on a side stream, overlapping the drafter.
SIDEPREP = "VLLM_K31_BEAT_SIDEPREP"

LEVERS = (
    MARKOV,
    DRAFTMETA,
    K2SYNC,
    EAGERPREP,
    KDAK1,
    SAMPLED_TOPK,
    INDEXER_LOGITS,
    PROLOGUE_INDEXER,
    DRAFTFC,
    LOGITSAG,
    MARKOVTP,
    CTXKV,
    EMBEDREP,
    DRAFTAR,
    LLAG,
    SIDECTX,
    SIDEPREP,
)

# The conc 1 deployment the whole stack was measured at: one request a step
# (max_num_seqs 1) of CONC1_ROWS rows (7 speculative tokens), the one width its
# kernels then run, no wide steps. There an UNSET switch below takes the first
# value: the stack that was screened, served for an hour and scored as one. In
# any other deployment an unset switch takes the second value, its default
# before, so nothing changes there; a switch that is set is its value
# everywhere (the second value turns a piece off for an A/B).
CONC1_ROWS = 8
CONC1_SWITCHES = {
    # K2's option bits: the six of layer.K2_OPT_NEW + no-drain + bits 27 / 28
    "VLLM_KIMI_SD_K2_OPT_BITS": ("403274752", "-1"),
    # K1's AttnRes build options
    "VLLM_KIMI_SD_K1_AR": ("1", "0"),
    # the K2 DSA stage's index loads
    "VLLM_KIMI_SD_DSA_IBATCH": ("3", "0"),
    # KDA runs of up to 3 layers a launch
    "VLLM_KIMI_SD_RUN": ("3", "0"),
    # the DSpark draft monokernels, the embeddings vLLM's
    "VLLM_K31_DRAFT_MONO": ("1", "0"),
    "VLLM_K31_DRAFT_MONO_EMBED": ("0", "1"),
}

_active = False
_preparation_active = False
_conc1 = False
_installed = False
# Set on the functions ``wrap`` installs.
_MARK = "__sd_lever__"


def is_active() -> bool:
    return _active


def lever_on(name: str) -> bool:
    """The lever's flag, under an active gate only."""
    return _active and bool(getattr(envs, name))


def preparation_on(name: str) -> bool:
    """Ordinary Kimi PD may reuse preparation without enabling C1 levers."""
    return lever_on(name) or (
        _preparation_active
        and name in (EAGERPREP, DRAFTMETA)
        and bool(getattr(envs, name))
    )


def activate_preparation(install_patches: bool = True) -> None:
    global _preparation_active
    if install_patches:
        install()
    _preparation_active = True


def is_conc1() -> bool:
    """One active request with a single eight-row decode width."""
    return _active and _conc1


def conc1_deployment(max_num_seqs: int, rows: int, wide=()) -> bool:
    """The deployment ``CONC1_SWITCHES``' first values are measured at: one
    request a step of ``CONC1_ROWS`` rows, no wide steps."""
    return max_num_seqs == 1 and rows == CONC1_ROWS and not wide


def switch(name: str) -> str:
    """A ``CONC1_SWITCHES`` switch as the environment's string: its value when
    set; unset, the measured conc 1 stack's in that deployment (under an
    active gate), else its default before."""
    value = os.environ.get(name)
    if value is not None:
        return value
    return CONC1_SWITCHES[name][0 if _active and _conc1 else 1]


def switch_line() -> str:
    """What the unset switches take, for the one log line a worker."""
    unset = [n for n in CONC1_SWITCHES if n not in os.environ]
    given = [n for n in CONC1_SWITCHES if n in os.environ]
    state = "on" if _active and _conc1 else "off"
    line = f"conc 1 stack defaults {state}: "
    line += " ".join(f"{n}={switch(n)}" for n in unset) or "every switch is set"
    if given:
        line += " (set: " + " ".join(f"{n}={switch(n)}" for n in given) + ")"
    return line


def activate(install_patches: bool = True, conc1: bool = False) -> None:
    """Turns the gate on for this process (the patches first: an install that
    raises leaves the gate as it was). ``install_patches``: False for tests that
    call the levers directly. ``conc1``: the deployment is the measured conc 1
    one (``conc1_deployment``), whose unset ``CONC1_SWITCHES`` take the
    measured stack's values."""
    global _active, _conc1, _preparation_active
    if install_patches:
        install()
    _preparation_active = False
    _active = True
    _conc1 = conc1


def deactivate() -> None:
    """The gate off: a stock model's build. Installed patches stay; off, they
    run stock."""
    global _active, _conc1, _preparation_active
    _active = False
    _preparation_active = False
    _conc1 = False


def install() -> None:
    """Installs the v1 patches, once (``wrap`` skips a method already wrapped,
    so a retry after a failed install does not wrap twice)."""
    global _installed
    if _installed:
        return
    from vllm.models.kimi_k3.amd.specialized_decode.levers import (
        ctxkv,
        device_event,
        draftio,
        dspark,
        mla,
        prep_const,
        runner,
        sidectx,
        sideprep,
        tpgather,
    )

    dspark.install()
    mla.install()
    runner.install()
    tpgather.install()
    ctxkv.install()
    draftio.install()
    sideprep.install()
    sidectx.install()
    sideprep.install_late()
    prep_const.install()
    device_event.install()
    _installed = True


def installed() -> bool:
    return _installed


def wrap(owner, name: str, make) -> None:
    """``owner.name = make(owner.name)``, unless it is already ours."""
    stock = getattr(owner, name)
    if getattr(stock, _MARK, False):
        return
    wrapped = make(stock)
    setattr(wrapped, _MARK, True)
    setattr(owner, name, wrapped)


def is_wrapped(fn) -> bool:
    return bool(getattr(fn, _MARK, False))
