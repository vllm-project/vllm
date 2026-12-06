"""Tests for the two API-level probes of the llama.cpp vs vLLM bench."""

import importlib.util
from pathlib import Path

import pytest

TESTING = Path(__file__).resolve().parents[1] / "testing"


def _load(name):
    spec = importlib.util.spec_from_file_location(name[:-3], TESTING / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def stream():
    return _load("vllm_c1_stream.py")


@pytest.fixture(scope="module")
def prefill():
    return _load("vllm_c1_prefill.py")


def test_load_env_keeps_names_strips_quotes_skips_the_rest(stream, tmp_path):
    env = tmp_path / "seat.env"
    env.write_text('# comment\nA=1\nB = "two"\nC=\'three\'\nBROKEN\n', encoding="utf-8")

    assert stream.load_env(str(env)) == {"A": "1", "B": "two", "C": "three"}


def test_prompt_repeats_for_a_seed_and_changes_with_it(prefill):
    assert prefill.prompt_for(7, 40) == prefill.prompt_for(7, 40)
    assert prefill.prompt_for(7, 40) != prefill.prompt_for(8, 40)
    assert len(prefill.prompt_for(7, 40).split()) == 40
