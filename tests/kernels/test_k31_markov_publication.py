# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 direct TP8 draft publication eligibility and fallback."""

from types import SimpleNamespace as NS

import pytest
import torch


@pytest.mark.parametrize(
    "mode",
    [
        "eligible",
        "no_multicast",
        "mapped",
        "unsupported_k",
        "ep64",
        "wrong_dtype",
        "wrong_vocab",
        "tp4",
        "non_nvfp4",
        "no_comm",
        "no_cache",
        "pp",
        "no_dcp",
    ],
)
@pytest.mark.parametrize("k", [5, 7])
@pytest.mark.parametrize("arch", ["mla", "gqa", "specialized_gqa"])
def test_markov_publication(monkeypatch, mode, arch, k):
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
    from vllm.models.kimi_k3.nvidia import model
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import publication

    allocations = []
    widths = publication.Publisher.widths
    assert widths == (8, 11, 12, 13, 14, 15, 16)

    class Writer:
        def __init__(self, group, device, k, capacity):
            allocations.append((group, k, capacity))
            self.mc = mode != "no_multicast"
            self.values = torch.empty_like(old)

    Writer.widths = widths

    monkeypatch.setattr(publication, "Publisher", Writer)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(
        model, "kimi_k3_mega_moe_load_flags", lambda m: (mode != "non_nvfp4", True)
    )
    pc = NS(
        tensor_parallel_size=4 if mode == "tp4" else 8,
        decode_context_parallel_size=1 if mode == "no_dcp" else 8,
        data_parallel_size=8 if mode == "ep64" else 6,
        pipeline_parallel_size=2 if mode == "pp" else 1,
        enable_expert_parallel=True,
    )
    if mode == "unsupported_k":
        k = 6
    old = torch.ones(
        (2, k, 4096 if mode == "wrong_vocab" else 163840),
        dtype=torch.float32 if mode == "wrong_dtype" else torch.bfloat16,
    )
    cache = NS(values=old, row_mapping=[] if mode == "mapped" else None)
    spec = NS(
        vllm_config=NS(speculative_config=NS(target_parallel_config=pc)),
        num_speculative_steps=k,
        draft_logits=None if mode == "no_cache" else cache,
    )
    draft = NS(_drafter_comm=None if mode == "no_comm" else NS(tp=8, group="tp"))
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.gqa import (
        SpecializedQwen3DSparkForCausalLM,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.model import (
        SpecializedK3DSparkForCausalLM,
    )

    cls = {
        "mla": SpecializedK3DSparkForCausalLM,
        "gqa": Qwen3DSparkForCausalLM,
        "specialized_gqa": SpecializedQwen3DSparkForCausalLM,
    }[arch]
    if arch == "gqa":
        cls.prepare_markov_cache(draft, spec, object())
        assert allocations == [] and cache.values is old
    draft.sample_sequential = lambda *args: True
    cls.prepare_markov_cache(draft, spec, object())
    assert allocations == (
        [("tp", k, 2)] if mode in ("eligible", "no_multicast") else []
    )
    if mode == "eligible":
        assert spec._markov_publisher.values is cache.values
        assert cache.values is not old
        assert torch.equal(cache.values, old)
    else:
        assert getattr(spec, "_markov_publisher", None) is None
        assert cache.values is old


@pytest.mark.parametrize("mode", ["eligible", "no_multicast", "mapped", "no_mailbox"])
def test_standalone_k5_cache(monkeypatch, mode):
    from vllm import envs
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import (
        gqa,
        markov,
        publication,
    )

    monkeypatch.setattr(envs, "VLLM_KIMI_K3_LOW_LATENCY_DECODE", True)
    monkeypatch.delenv("VLLM_K3_SHARDED_MARKOV", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "NVIDIA GB300")
    monkeypatch.setattr(markov, "_small_dcp8", lambda spec, w2: True)
    monkeypatch.setattr(markov, "why_not", lambda spec, model, batch: None)
    old = torch.ones((5, 5, 163840), dtype=torch.bfloat16, device="cpu")
    cache = NS(values=old, row_mapping=[] if mode == "mapped" else None)
    pc = NS(
        tensor_parallel_size=8,
        decode_context_parallel_size=8,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
    )
    spec = NS(
        vllm_config=NS(speculative_config=NS(target_parallel_config=pc)),
        num_speculative_steps=5,
        max_num_reqs=5,
        draft_logits=cache,
        use_fp64_gumbel=False,
        _sharded_sequential_comm=None,
        _draft_topk=None,
    )
    comm = NS(
        tp=8,
        group="tp",
        logits=None if mode == "no_mailbox" else object(),
        logits_cap=64,
        vocab_shard=20480,
    )
    draft = NS(
        _drafter_comm=comm,
        model=NS(markov_head=NS(markov_w2=NS(weight=object()))),
    )
    allocations = []

    def allocate(group, device, k, capacity):
        allocations.append((group, device, k, capacity))
        return NS(mc=mode != "no_multicast", rank=0, values=torch.zeros_like(old))

    monkeypatch.setattr(publication, "Publisher", allocate)
    gqa.SpecializedQwen3DSparkForCausalLM.prepare_markov_cache(draft, spec, object())
    assert getattr(spec, "_markov_publisher", None) is None
    if mode in ("eligible", "no_multicast"):
        assert allocations == [("tp", old.device, 5, len(old))]
    else:
        assert not allocations
    if mode == "eligible":
        assert cache.values is spec._standalone_markov_writer.values
        assert cache.values is not old and torch.equal(cache.values, old)
    else:
        assert spec._standalone_markov_writer is None
        assert cache.values is old


@pytest.mark.parametrize("dp", [4, 6, 8])
@pytest.mark.parametrize("k", [5, 7])
@pytest.mark.parametrize("cap", [15, 16, 24, 32, 40, 48, 50, 64])
def test_publication_widths(monkeypatch, dp, k, cap):
    from vllm.models.kimi_k3.nvidia import model
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import publication

    narrow = publication.Publisher.widths

    class Writer:
        def __init__(self, group, device, k, capacity):
            self.mc, self.values = 1, torch.empty_like(old)
            self.widths = () if k == 5 else narrow

    Writer.widths = narrow
    monkeypatch.setattr(publication, "Publisher", Writer)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(model, "kimi_k3_mega_moe_load_flags", lambda m: (True, True))
    pc = NS(
        tensor_parallel_size=8,
        decode_context_parallel_size=8,
        data_parallel_size=dp,
        pipeline_parallel_size=1,
        enable_expert_parallel=True,
    )
    old = torch.empty((cap, k, 163840), dtype=torch.bfloat16, device="meta")
    spec = NS(
        vllm_config=NS(speculative_config=NS(target_parallel_config=pc)),
        num_speculative_steps=k,
        draft_logits=NS(values=old, row_mapping=None),
    )
    publication.prepare(spec, object(), NS(_drafter_comm=NS(tp=8, group="tp")))
    writer = spec._markov_publisher
    if dp == 4 and cap in ((24, 32, 40, 48, 64) if k == 5 else (24, 32)):
        assert writer.widths == tuple(range(8, cap + 1))
    elif dp == 6 or (k == 7 and cap == 16):
        assert writer.widths == (() if k == 5 else narrow)
    else:
        assert writer is None
