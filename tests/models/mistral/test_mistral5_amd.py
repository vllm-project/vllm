# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend isolation and wide residual behavior for Mistral 5."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.models.mistral.mistral5.amd import verify_device
from vllm.models.mistral.mistral5.amd.model import map_mistral5_weight_name
from vllm.models.mistral.mistral5.amd.mtp import (
    Mistral5MTP,
    _shard_eagle_inputs,
    map_mistral5_mtp_weight_name,
)
from vllm.models.mistral.mistral5.amd.sparse_mqa import (
    MistralSparseMQABackend,
    SparseMQAImpl,
)
from vllm.models.mistral.mistral5.amd.wide_residual import WideResidualConnection
from vllm.platforms import current_platform


@pytest.fixture
def rocm_mistral5_config(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm.platforms.rocm", SimpleNamespace(on_gfx950=lambda: True)
    )
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, decode_context_parallel_size=1
        ),
        kv_transfer_config=None,
        cache_config=SimpleNamespace(kv_offloading_size=None),
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                num_hidden_layers=3,
                hybrid_layer_pattern="M**",
                index_topk=128,
                index_topk_pattern=["D", "F", "S"],
            )
        ),
    )


def test_amd_config_accepts_gdp_full_and_shared_sparse_attention(rocm_mistral5_config):
    verify_device(rocm_mistral5_config)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("pipeline_parallel_size", "pipeline parallelism"),
        ("decode_context_parallel_size", "decode context parallelism"),
    ],
)
@pytest.mark.parametrize(
    "architecture_suffix",
    ["CausalLM", "ConditionalGeneration"],
)
def test_amd_config_rejects_unvalidated_parallelism(
    rocm_mistral5_config, monkeypatch, field, message, architecture_suffix
):
    from vllm.model_executor.models import config as models_config

    monkeypatch.setattr(
        models_config, "current_platform", SimpleNamespace(is_rocm=lambda: True)
    )
    monkeypatch.setattr(
        models_config.HybridAttentionMambaModelConfig,
        "verify_and_update_config",
        lambda _: None,
    )
    setattr(rocm_mistral5_config.parallel_config, field, 2)
    architecture = f"Mistral5For{architecture_suffix}"
    with pytest.raises(NotImplementedError, match=message):
        models_config.MODELS_CONFIG_MAP[architecture].verify_and_update_config(
            rocm_mistral5_config
        )


@pytest.mark.parametrize("connector", ["explicit", "offloading", "hisparse"])
def test_amd_config_rejects_kv_connectors(rocm_mistral5_config, connector):
    if connector == "offloading":
        rocm_mistral5_config.cache_config.kv_offloading_size = 1.0
    elif connector == "hisparse":
        rocm_mistral5_config.attention_config.hisparse_config = SimpleNamespace(
            auto_total_host_mem_gib=1.0
        )
    else:
        rocm_mistral5_config.kv_transfer_config = SimpleNamespace(
            is_kv_transfer_instance=True
        )
    with pytest.raises(NotImplementedError, match="KV connectors"):
        verify_device(rocm_mistral5_config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"index_topk": None},
        {"index_topk_pattern": ["D", "D", "F"]},
        {"index_topk_pattern": None, "index_sharing": ["full", "off", "full"]},
    ],
)
def test_amd_config_rejects_dense_or_off_attention(rocm_mistral5_config, overrides):
    text_config = rocm_mistral5_config.model_config.hf_text_config
    for field, value in overrides.items():
        setattr(text_config, field, value)
    with pytest.raises(NotImplementedError, match="dense/off attention in layer 1"):
        verify_device(rocm_mistral5_config)


def test_amd_sparse_backend_does_not_advertise_dcp_or_kv_connectors():
    assert not SparseMQAImpl.supports_dcp
    assert not MistralSparseMQABackend.supports_kv_connector()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
def test_rocm_entry_points_do_not_import_nvidia():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.models.mistral import mistral5 as ml5
from vllm.models.mistral.mistral5.quant_config import Mistral5QuantConfig
from vllm.platforms import current_platform

for name in ml5.__all__:
    assert ".amd." in getattr(ml5, name).__module__, name
method = "mistral5"
current_platform.verify_quantization(method)
assert get_quantization_config(method) is Mistral5QuantConfig
assert not any("mistral5.nvidia" in name for name in sys.modules)
""",
        ],
        check=True,
        timeout=120,
    )


def test_amd_checkpoint_weight_mapping():
    trunk_weight = "layers.5.attention.indexer.wq_b.qscale_weight"
    draft_weight = "mtp_layers.0.shortcut_moe_pre_norm.weight"
    assert (
        map_mistral5_weight_name(trunk_weight, [0, 0, 1, 1, 2, 3])
        == "model.layers.3.self_attn.indexer.wq_b.qscale_weight"
    )
    assert map_mistral5_weight_name(draft_weight, [0]) is None
    assert (
        map_mistral5_mtp_weight_name(trunk_weight, 52, latent_moe_shortcut=True) is None
    )
    assert (
        map_mistral5_mtp_weight_name(draft_weight, 52, latent_moe_shortcut=True)
        == "model.layers.52.mlp.shortcut_norm.weight"
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_wide_residual_writes_each_stream(dtype):
    connection = WideResidualConnection(num_residuals=3, max_forget=0.1)
    with torch.no_grad():
        connection.read_logit.copy_(torch.tensor([-1.0, 0.0, 1.0]))
        connection.write_logit.copy_(torch.tensor([0.5, 1.0, -0.5]))
        connection.retention_logit.copy_(torch.tensor([2.0, -1.0, 0.0]))
    streams = torch.arange(24, dtype=dtype).reshape(2, 3, 4)
    update = torch.tensor([[2, -3, 4, -5], [6, 7, -8, 9]], dtype=dtype)

    retention = (1 - 0.1 * torch.sigmoid(-connection.retention_logit)).to(dtype)
    write = (2 * torch.sigmoid(connection.write_logit)).to(dtype)
    written = connection.write(streams.flatten(-2), update)
    expected = torch.addcmul(
        streams * retention[None, :, None], update[:, None, :], write[None, :, None]
    )
    torch.testing.assert_close(written, expected.flatten(-2))
    expected_read = torch.einsum(
        "r,brd->bd", torch.sigmoid(connection.read_logit).to(dtype), expected
    )
    torch.testing.assert_close(connection.read(written), expected_read)


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("precomputed", [False, True])
def test_mtp_embeddings_are_resolved_before_rank_local_projection(tp_size, precomputed):
    input_ids = torch.tensor([2, 3])
    embeds = torch.arange(16).reshape(2, 8)
    hidden = torch.arange(16, 32).reshape(2, 8)
    events = []

    class RankLocalModel(torch.nn.Module):
        def embed_input_ids(self, ids):
            events.append("embedding collective")
            torch.testing.assert_close(ids, input_ids)
            return embeds

        def forward(self, hidden_states, inputs_embeds):
            events.append("compiled projection")
            # The last rank never reads the embedding, but must still join
            # the vocabulary all-reduce when the caller provides token IDs.
            return _shard_eagle_inputs(
                inputs_embeds, hidden_states, tp_size - 1, tp_size
            )

    draft = Mistral5MTP.__new__(Mistral5MTP)
    torch.nn.Module.__init__(draft)
    draft.model = RankLocalModel()
    draft._draft_embeds = torch.empty_like(embeds)
    result = draft(input_ids, torch.arange(2), hidden, embeds if precomputed else None)
    expected_events = [] if precomputed else ["embedding collective"]
    assert events == [*expected_events, "compiled projection"]
    torch.testing.assert_close(result, hidden[:, -(16 // tp_size) :])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU graph")
def test_text_only_mtp_graph_replay_reads_updated_embeddings():
    class GraphModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.graph = torch.cuda.CUDAGraph()
            self.output = None

        def embed_input_ids(self, ids):
            return ids.float().unsqueeze(1).expand(-1, 8).contiguous()

        def forward(self, hidden_states, inputs_embeds):
            if self.output is None:
                with torch.cuda.graph(self.graph):
                    self.output = hidden_states + inputs_embeds
            self.graph.replay()
            return self.output

    draft = Mistral5MTP.__new__(Mistral5MTP)
    torch.nn.Module.__init__(draft)
    draft.model = GraphModel()
    draft._draft_embeds = torch.empty((4, 8), device="cuda")
    hidden = torch.ones((2, 8), device="cuda")
    positions = torch.arange(2, device="cuda")
    for ids in ([2, 3], [7, 11]):
        input_ids = torch.tensor(ids, device="cuda")
        out = draft(input_ids, positions, hidden)
        expected = hidden + input_ids[:, None]
        torch.testing.assert_close(out, expected)
