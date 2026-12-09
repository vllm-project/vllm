# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which files download_weights_from_hf() asks the Hub for."""

import json
from unittest.mock import MagicMock, patch

import pytest
from huggingface_hub.utils import filter_repo_objects

from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader import weight_utils

REPO = "org/model"
REVISION = "0123456789abcdef0123456789abcdef01234567"
SHARDS = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
# A repository that keeps another copy of its weights in original/, as
# openai/gpt-oss-120b does.
FILES = [
    "config.json",
    "model.safetensors.index.json",
    *SHARDS,
    "original/config.json",
    "original/model--00001-of-00002.safetensors",
    "original/model--00002-of-00002.safetensors",
]


@pytest.mark.parametrize("revision", [None, REVISION])
def test_index_is_found_with_and_without_a_revision(tmp_path, revision):
    # HfFileSystem lists "<repo>@<revision>/<file>" when given a revision.
    prefix = REPO if revision is None else f"{REPO}@{revision}"
    fs = MagicMock()
    fs.ls.return_value = [f"{prefix}/{name}" for name in FILES]
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": SHARDS[0], "b": SHARDS[1]}}))
    api = MagicMock()
    api.hf_hub_download.return_value = str(index)
    api.snapshot_download.return_value = str(tmp_path)
    with (
        patch.object(weight_utils, "hf_fs", return_value=fs),
        patch.object(weight_utils, "hf_api", return_value=api),
    ):
        weight_utils.download_weights_from_hf(
            REPO,
            str(tmp_path),
            ["*.safetensors", "*.bin"],
            revision,
            ignore_patterns=LoadConfig().ignore_patterns,
        )
    api.snapshot_download.assert_called_once()
    assert sorted(api.snapshot_download.call_args.kwargs["allow_patterns"]) == SHARDS


def test_default_ignore_patterns_leave_out_files_directly_in_original():
    # huggingface_hub matches with fnmatch, whose "*" also matches "/".
    kept = filter_repo_objects(
        FILES,
        allow_patterns="*.safetensors",
        ignore_patterns=LoadConfig().ignore_patterns,
    )
    assert list(kept) == SHARDS
