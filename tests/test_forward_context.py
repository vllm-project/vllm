# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import defaultdict
from unittest.mock import MagicMock

import pytest

import vllm.forward_context as forward_context
from vllm.forward_context import set_forward_context


def _vllm_config():
    vllm_config = MagicMock()
    vllm_config.parallel_config.data_parallel_size = 1
    vllm_config.parallel_config.use_sequence_parallel_moe = False
    return vllm_config


@pytest.fixture
def tracking_platform(monkeypatch):
    """Enable batchsize tracking and stub the platform hooks it uses."""
    monkeypatch.setattr(forward_context, "track_batchsize", True)
    monkeypatch.setattr(forward_context, "batchsize_logging_interval", 1e9)
    monkeypatch.setattr(forward_context, "batchsize_forward_time", defaultdict(list))
    platform = forward_context.current_platform
    synchronize = MagicMock()
    monkeypatch.setattr(platform, "synchronize", synchronize, raising=False)
    monkeypatch.setattr(platform, "set_additional_forward_context", lambda **kwargs: {})
    return platform, synchronize


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("capturing", [False, True])
def test_batchsize_tracking_skips_sync_during_graph_capture(
    monkeypatch, tracking_platform, capturing
):
    platform, synchronize = tracking_platform
    monkeypatch.setattr(platform, "is_current_stream_capturing", lambda: capturing)

    with set_forward_context(
        attn_metadata=MagicMock(), vllm_config=_vllm_config(), num_tokens=8
    ):
        pass

    if capturing:
        # Synchronizing a capturing stream raises
        # cudaErrorStreamCaptureUnsupported, and capture timings are not
        # real forward times, so tracking must be skipped entirely.
        synchronize.assert_not_called()
        assert not forward_context.batchsize_forward_time
    else:
        synchronize.assert_called_once()
        assert len(forward_context.batchsize_forward_time[8]) == 1
