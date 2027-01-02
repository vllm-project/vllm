# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config.scheduler import SchedulerConfig


def _make_config(**kwargs) -> SchedulerConfig:
    return SchedulerConfig(
        max_num_batched_tokens=32768,
        max_model_len=4096,
        is_encoder_decoder=False,
        **kwargs,
    )


def test_clamp_lowers_max_num_seqs_and_active_seqs():
    cfg = _make_config(max_num_seqs=1024, max_num_active_seqs=1024)
    assert cfg.clamp_max_num_seqs(961) == 1024
    assert cfg.max_num_seqs == 961
    assert cfg.max_num_active_seqs == 961


def test_clamp_keeps_active_seqs_when_already_lower():
    cfg = _make_config(max_num_seqs=1024, max_num_active_seqs=256)
    assert cfg.clamp_max_num_seqs(512) == 1024
    assert cfg.max_num_seqs == 512
    assert cfg.max_num_active_seqs == 256


def test_clamp_leaves_unset_active_seqs_none():
    cfg = _make_config(max_num_seqs=1024)
    assert cfg.clamp_max_num_seqs(961) == 1024
    assert cfg.max_num_seqs == 961
    assert cfg.max_num_active_seqs is None


def test_clamp_is_noop_when_limit_not_smaller():
    cfg = _make_config(max_num_seqs=961)
    assert cfg.clamp_max_num_seqs(961) is None
    assert cfg.clamp_max_num_seqs(2048) is None
    assert cfg.clamp_max_num_seqs(0) is None
    assert cfg.max_num_seqs == 961
