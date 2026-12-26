# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import sys
from unittest.mock import Mock, patch

import pytest
import torch
from transformers import BertConfig

from tests.conftest import VllmRunner
from tests.utils import create_new_process_for_each_test
from vllm.config import ModelConfig, VllmConfig

requires_terratorch = pytest.mark.skipif(
    importlib.util.find_spec("terratorch") is None,
    reason="terratorch unavailable while PyPI has `lightning` quarantined; see #41376",
)


@pytest.mark.skip_global_cleanup
@create_new_process_for_each_test()
@pytest.mark.parametrize("entrypoint", ["model", "runner"])
@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_model_factory_requires_trust(tmp_path, trust_remote_code, entrypoint):
    pretrained_cfg = {"model": {"init_args": {"num_classes": 2}}}
    BertConfig(
        architectures=["BertModel"], pretrained_cfg=pretrained_cfg
    ).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            trust_remote_code=trust_remote_code,
        )
    )
    backend = Mock()
    with patch.dict(sys.modules, {"terratorch.vllm": backend}):
        sys.modules.pop("vllm.model_executor.models.terratorch", None)
        from vllm.model_executor.models.terratorch import Terratorch

        backend.InferenceRunner.return_value.model = torch.nn.Identity()

        def load_runner():
            if entrypoint == "runner":
                from vllm.model_executor.models.terratorch import load_inference_runner

                return load_inference_runner(config.model_config)
            model = Terratorch(config)  # ty: ignore[abstract-class-instantiation]
            assert model.model is backend.InferenceRunner.return_value.model
            return model.inference_runner

        if trust_remote_code:
            assert load_runner() is backend.InferenceRunner.return_value
            backend.InferenceRunner.assert_called_once_with(pretrained_cfg)
        else:
            with pytest.raises(ValueError, match="trust_remote_code=True"):
                load_runner()
            backend.InferenceRunner.assert_not_called()


@requires_terratorch
@create_new_process_for_each_test()  # Hangs otherwise
@pytest.mark.parametrize(
    "model",
    [
        "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11",
        "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars",
    ],
)
def test_inference(
    vllm_runner: type[VllmRunner],
    model: str,
) -> None:
    pixel_values = torch.full((6, 512, 512), 1.0, dtype=torch.float16)
    location_coords = torch.full((1, 2), 1.0, dtype=torch.float16)
    prompt = dict(
        prompt_token_ids=[1],
        multi_modal_data={
            "image": {
                "pixel_values": pixel_values,
                "location_coords": location_coords,
            }
        },
    )

    with vllm_runner(
        model,
        runner="pooling",
        dtype="half",
        enforce_eager=True,
        skip_tokenizer_init=True,
        trust_remote_code=True,
        enable_mm_embeds=True,
        # Limit the maximum number of sequences to avoid the
        # test going OOM during the warmup run
        max_num_seqs=32,
        default_torch_num_threads=1,
    ) as vllm_model:
        vllm_output = vllm_model.llm.encode(prompt, pooling_task="plugin")
        assert torch.equal(
            torch.isnan(vllm_output[0].outputs.data).any(), torch.tensor(False)
        )
