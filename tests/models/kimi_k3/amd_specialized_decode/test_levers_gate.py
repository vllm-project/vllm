# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The levers' gate (``specialized_decode.levers``): each lever flag reads as
off until ``decode_backend=latency_specialized`` activates
the gate (``SpecializedDecodeMixin.init_specialized_decode``); the stock decode
neither turns it on nor installs the v1 patches, and turns it back off. The
measured conc 1 deployment's switch defaults (``levers.CONC1_SWITCHES``)."""

import pytest

from vllm import envs
from vllm.models.kimi_k3.amd.specialized_decode import levers
from vllm.models.kimi_k3.amd.specialized_decode.hooks import SpecializedDecodeMixin
from vllm.models.kimi_k3.amd.specialized_decode.runtime import DecodeConfig


@pytest.fixture
def gate(monkeypatch):
    """The gate off and nothing installed, restored after the test."""
    monkeypatch.setattr(levers, "_active", False)
    monkeypatch.setattr(levers, "_preparation_active", False)

    monkeypatch.setattr(levers, "_conc1", False)
    monkeypatch.setattr(levers, "_installed", False)
    for name in (*levers.LEVERS, *levers.CONC1_SWITCHES):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_levers_off_without_the_gate(gate):
    assert not levers.is_active()
    assert not any(levers.lever_on(name) for name in levers.LEVERS)
    for name in levers.LEVERS:
        gate.setenv(name, "1")
    assert not any(levers.lever_on(name) for name in levers.LEVERS)


def test_levers_follow_flags_under_the_gate(gate):
    levers.activate(install_patches=False)
    assert levers.is_active() and not levers.installed()
    assert all(
        levers.lever_on(name) == bool(getattr(envs, name)) for name in levers.LEVERS
    )
    for name in levers.LEVERS:
        gate.setenv(name, "1")
        assert levers.lever_on(name), name
        gate.setenv(name, "0")
        assert not levers.lever_on(name), name
        gate.delenv(name)
    levers.deactivate()
    assert not any(levers.lever_on(name) for name in levers.LEVERS)


def test_stock_decode_leaves_the_gate_off(gate):
    installs = []
    gate.setattr(levers, "install", lambda: installs.append(True))
    model = object.__new__(SpecializedDecodeMixin)
    model.init_specialized_decode(None)
    assert not levers.is_active() and installs == []
    # Any DecodeConfig (only latency_specialized makes one) turns it on.
    model.init_specialized_decode(DecodeConfig(q=4, max_num_seqs=2))
    assert levers.is_active() and installs == [True]
    # A stock model built afterwards in the same process turns it back off.
    model.init_specialized_decode(None)
    assert not levers.is_active()
    assert not any(levers.lever_on(name) for name in levers.LEVERS)


# what each switch reads as when it is not set: (the measured conc 1
# deployment, any other deployment = its default before)
CONC1 = {
    "VLLM_KIMI_SD_K2_OPT_BITS": ("403274752", "-1"),
    "VLLM_KIMI_SD_K1_AR": ("1", "0"),
    "VLLM_KIMI_SD_DSA_IBATCH": ("3", "0"),
    "VLLM_KIMI_SD_RUN": ("3", "0"),
    "VLLM_K31_DRAFT_MONO": ("1", "0"),
    "VLLM_K31_DRAFT_MONO_EMBED": ("0", "1"),
}


def _values():
    return {name: levers.switch(name) for name in levers.CONC1_SWITCHES}


def test_conc1_switch_table():
    assert levers.CONC1_SWITCHES == CONC1 and levers.CONC1_ROWS == 8


def test_conc1_defaults_need_the_gate(gate):
    gate.setattr(levers, "_conc1", True)
    assert _values() == {name: off for name, (_, off) in CONC1.items()}


@pytest.mark.parametrize(
    "seqs,q,wide,conc1",
    [
        (1, 8, (), True),
        # more requests a step, with and without wide steps; other k
        (2, 8, (), False),
        (4, 8, (), False),
        (4, 8, (24, 32), False),
        (8, 8, (24, 32, 40), False),
        (4, 5, (20,), False),
        (8, 5, (20, 40), False),
        (1, 8, (24,), False),
        (1, 2, (), False),
        (1, 4, (), False),
        (1, 16, (), False),
        (2, 4, (), False),
    ],
)
def test_conc1_defaults_only_in_the_measured_deployment(gate, seqs, q, wide, conc1):
    gate.setattr(levers, "install", lambda: None)
    model = object.__new__(SpecializedDecodeMixin)
    model.init_specialized_decode(DecodeConfig(q=q, max_num_seqs=seqs, wide=wide))
    assert levers.is_active()
    assert _values() == {name: v[0 if conc1 else 1] for name, v in CONC1.items()}
    assert levers.switch_line().startswith(
        "conc 1 stack defaults " + ("on: " if conc1 else "off: ")
    )
    # a stock model afterwards: every switch its default before
    model.init_specialized_decode(None)
    assert _values() == {name: off for name, (_, off) in CONC1.items()}


@pytest.mark.parametrize("conc1", [True, False])
def test_a_set_switch_is_its_value_everywhere(gate, conc1):
    levers.activate(install_patches=False, conc1=conc1)
    for name, (on, off) in CONC1.items():
        for value in (off, on, "2"):
            gate.setenv(name, value)
            assert levers.switch(name) == value
        gate.delenv(name)
    line = levers.switch_line()
    assert "(set:" not in line
    gate.setenv("VLLM_KIMI_SD_RUN", "0")
    assert levers.switch_line().endswith("(set: VLLM_KIMI_SD_RUN=0)")


@pytest.mark.parametrize("conc1", [True, False])
def test_the_readers_take_the_deployment_default(gate, conc1):
    from vllm.models.kimi_k3.amd.specialized_decode.draft import runtime as draft
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import layers, runs

    levers.activate(install_patches=False, conc1=conc1)
    assert runs.run_limit() == (3 if conc1 else 0)
    assert layers.k1_ar() == (dict(ar_tok=3, ar_pre=True, g1_early=1) if conc1 else {})
    assert draft.enabled() is conc1
    # set: the value, whatever the deployment
    gate.setenv("VLLM_KIMI_SD_RUN", "0" if conc1 else "3")
    gate.setenv("VLLM_KIMI_SD_K1_AR", "0" if conc1 else "1")
    gate.setenv("VLLM_K31_DRAFT_MONO", "0" if conc1 else "1")
    assert runs.run_limit() == (0 if conc1 else 3)
    assert bool(layers.k1_ar()) is not conc1
    assert draft.enabled() is not conc1


@pytest.mark.parametrize("conc1", [True, False])
def test_k2_opt_takes_the_deployment_default(gate, conc1):
    pytest.importorskip("flydsl")
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import layers

    levers.activate(install_patches=False, conc1=conc1)
    every = k2.K2_OPT_NEW | k2.K2_OPT_MORE
    assert every == 403274752
    assert layers.k2_opt() == ((k2.K2_OPT | every) if conc1 else k2.K2_OPT)
    # the same word as the explicit switch, and the values that turn bits off
    gate.setenv("VLLM_KIMI_SD_K2_OPT_BITS", "403274752")
    assert layers.k2_opt() == k2.K2_OPT | every
    gate.setenv("VLLM_KIMI_SD_K2_OPT_BITS", "-1")
    assert layers.k2_opt() == k2.K2_OPT
    gate.setenv("VLLM_KIMI_SD_K2_OPT_BITS", "0")
    assert layers.k2_opt() == k2.K2_OPT & ~k2.K2_OPT_NEW


def test_failed_install_leaves_the_gate_off(gate):
    def install():
        raise RuntimeError("renamed v1 method")

    gate.setattr(levers, "install", install)
    with pytest.raises(RuntimeError):
        levers.activate()
    assert not levers.is_active()


def test_wrap_once():
    class Owner:
        def f(self):
            return 0

    def make(stock):
        return lambda self: stock(self) + 1

    levers.wrap(Owner, "f", make)
    levers.wrap(Owner, "f", make)
    assert levers.is_wrapped(Owner.f) and Owner().f() == 1


# Run in a fresh interpreter: another test in the session may have built a
# latency_specialized model.
_UNPATCHED = """
import importlib

import vllm.models.kimi_k3.amd.kda_metadata  # noqa: F401
import vllm.models.kimi_k3.amd.specialized_decode.hooks  # noqa: F401
import vllm.models.kimi_k3.amd.specialized_decode.model_state  # noqa: F401
from vllm.models.kimi_k3.amd.specialized_decode import levers

assert not levers.is_active() and not levers.installed()
assert not any(levers.lever_on(name) for name in levers.LEVERS)
for module, owner, name in (
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner", "execute_model"),
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner", "prepare_inputs"),
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner", "sample"),
    ("vllm.v1.worker.gpu.spec_decode.dspark.speculator", "DSparkSpeculator",
     "_sample_sequential"),
    ("vllm.v1.worker.gpu.spec_decode.dflash.speculator", "DFlashSpeculator",
     "set_attn"),
    ("vllm.v1.worker.gpu.spec_decode.dflash.speculator", "DFlashSpeculator",
     "load_draft_model"),
    ("vllm.model_executor.layers.logits_processor", "LogitsProcessor",
     "_gather_logits"),
    ("vllm.model_executor.models.qwen3_dflash", "DFlashQwen3Model",
     "precompute_and_store_context_kv"),
    ("vllm.v1.attention.backends.mla.rocm_aiter_mla", "AiterMLAMetadataBuilder",
     "_build_decode"),
    ("vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse",
     "ROCMAiterMLASparseMetadataBuilder", "build"),
):
    cls = getattr(importlib.import_module(module), owner)
    assert not levers.is_wrapped(getattr(cls, name)), (owner, name)
try:
    import aiter
except ImportError:
    aiter = None
if aiter is not None and hasattr(aiter, "get_mla_metadata_v1"):
    assert not hasattr(aiter.get_mla_metadata_v1, "aiter_planner")
"""


def test_nothing_patched_without_the_gate():
    """The Kimi-K3 modules import (as a stock c16 / c48 deployment does) with
    every lever flag at its default 1, and no v1 method is patched."""
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in levers.LEVERS}
    subprocess.run([sys.executable, "-c", _UNPATCHED], env=env, check=True)


def test_pd_preparation_does_not_enable_specialized_algorithms(gate):
    levers.activate_preparation(install_patches=False)
    assert not levers.is_active()
    assert not any(levers.lever_on(name) for name in levers.LEVERS)
    for name in levers.LEVERS:
        assert levers.preparation_on(name) == (
            name in (levers.EAGERPREP, levers.DRAFTMETA)
        )
    gate.setenv(levers.EAGERPREP, "0")
    assert not levers.preparation_on(levers.EAGERPREP)
    assert levers.preparation_on(levers.DRAFTMETA)
    levers.deactivate()
    assert not any(levers.preparation_on(name) for name in levers.LEVERS)
