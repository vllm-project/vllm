# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from fnmatch import fnmatch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from vllm import LLM
from vllm.transformers_utils.repo_utils import hf_api


def test_encoder_only_downloads_no_language_shard(tmp_path, monkeypatch):
    """Load a real vision encoder through LLM without fetching the LM shard."""
    repo = "Qwen/Qwen3.5-0.8B"
    revision = "2fc06364715b967f1860aea9cf38778875588b17"
    checkpoint = hf_api().hf_hub_download(
        repo, "model.safetensors-00001-of-00001.safetensors", revision=revision
    )

    # The small checkpoint ships as one file. Serve the same tensors in two
    # shards, materializing only what the loader asks the Hub to download.
    with safe_open(checkpoint, framework="pt") as f:
        weight_map = {
            key: "lm.safetensors"
            if key.startswith("model.language_model.")
            else "mixed.safetensors"
            for key in sorted(f.keys())
        }
        bias = f.get_tensor("model.visual.patch_embed.proj.bias")

    api = hf_api()
    download = api.hf_hub_download
    snapshot = api.snapshot_download

    def get_file(repo_id, filename, **kwargs):
        if filename != SAFE_WEIGHTS_INDEX_NAME or kwargs.get("cache_dir") != str(
            tmp_path
        ):
            return download(repo_id, filename, **kwargs)
        index = tmp_path / filename
        index.write_text(json.dumps({"weight_map": weight_map}))
        return str(index)

    def get_snapshot(repo_id, **kwargs):
        if kwargs.get("cache_dir") != str(tmp_path):
            return snapshot(repo_id, **kwargs)
        patterns = kwargs["allow_patterns"]
        if isinstance(patterns, str):
            patterns = [patterns]
        with safe_open(checkpoint, framework="pt") as f:
            for name in set(weight_map.values()):
                if any(fnmatch(name, p) for p in patterns):
                    tensors = {
                        k: f.get_tensor(k) for k, v in weight_map.items() if v == name
                    }
                    save_file(tensors, tmp_path / name)
        return str(tmp_path)

    monkeypatch.setattr(api, "hf_hub_download", get_file)
    monkeypatch.setattr(api, "snapshot_download", get_snapshot)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    llm = LLM(
        model=repo,
        revision=revision,
        download_dir=str(tmp_path),
        mm_encoder_only=True,
        enforce_eager=True,
        max_model_len=2048,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": 1, "video": 0},
        kernel_config={"enable_jit_warmup": False},
    )

    def project_zero(model):
        patch = model.visual.patch_embed
        zeros = patch.proj.weight.new_zeros(1, patch.proj.weight[0].numel())
        return patch(zeros)[0].detach().cpu()

    # For a zero patch the projection returns exactly the checkpoint bias.
    (output,) = llm.apply_model(project_zero)
    torch.testing.assert_close(output, bias, rtol=0, atol=0)
    assert sorted(p.name for p in tmp_path.glob("*.safetensors")) == [
        "mixed.safetensors"
    ]
