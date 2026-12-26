# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace

import numpy as np
import pytest
import torch

from tests.v1.attention import utils
from vllm import SamplingParams, envs
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.forward_context import set_forward_context
from vllm.model_executor.determinism import batch_invariant as bi
from vllm.models.kimi_k3.nvidia import kda, kda_metadata, model
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils import flashinfer as fi
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.mamba_hybrid import bi_request_slots

PREFIX = "model.layers.0.self_attn"
BF16 = torch.bfloat16
sm100 = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="SM10x"
)


@pytest.fixture
def cfg(tmp_path):
    KimiLinearConfig(
        architectures=["KimiLinearForCausalLM"],
        hidden_size=512,
        vocab_size=1024,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=8,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        kv_lora_rank=512,
        mla_use_nope=True,
        linear_attn_config=dict(
            num_heads=12,
            head_dim=128,
            short_conv_kernel_size=4,
            gate_lower_bound=-5.0,
            use_full_rank_gate=True,
            kda_layers=[1],
            full_attn_layers=[2],
        ),
    ).save_pretrained(tmp_path)
    config = utils.create_vllm_config(str(tmp_path), dtype=BF16, max_num_seqs=32)
    config.cache_config.enable_prefix_caching = False
    config.cache_config.mamba_block_size = 128
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    return config


def test_kda_budget(cfg, monkeypatch, caplog_vllm):
    def resolve(n=None):
        args = EngineArgs(model=cfg.model_config.model, max_num_seqs=n)
        args._set_default_max_num_seqs_and_batched_tokens_args(
            None, cfg.model_config, cfg.parallel_config
        )
        return args.max_num_seqs

    monkeypatch.setattr(fi, "has_flashinfer_batch_invariant_kda", lambda: False)
    assert resolve(64) == 64
    monkeypatch.setattr(fi, "has_flashinfer_batch_invariant_kda", lambda: True)
    monkeypatch.setattr(current_platform, "get_device_total_memory", lambda: 2**31)
    assert resolve() == 74 and "Reducing default max_num_seqs" in caplog_vllm.text
    assert resolve(74) == 74
    for n in (75, 128, 1024):
        with pytest.raises(ValueError, match=f"max_num_seqs={n}.*bytes.*74"):
            resolve(n)
    monkeypatch.setattr(current_platform, "get_device_total_memory", lambda: 0)
    with pytest.raises(RuntimeError, match="GPU memory"):
        resolve()


def test_kimi_guards(cfg, monkeypatch):
    from tests.models.kimi_k3.test_latent_moe_tail import build_runner

    runner, _, _ = build_runner(monkeypatch)
    assert not runner._use_fused_path()
    monkeypatch.setattr(envs, "VLLM_KIMI_K3_GEMM_AR", True)
    assert not model.maybe_init_gemm_rs_ar(cfg, False)
    dummy = InputBatch.make_dummy(2, 2, InputBuffers(2, 2, torch.device("cpu")))
    batch = replace(dummy, is_dummy=False)
    assert (bi_request_slots(dummy, False) == -1).all()
    assert bi_request_slots(batch, False) is batch.idx_mapping_np
    assert (bi_request_slots(batch, True) == -1).all()
    batch.num_scheduled_tokens[0] += 1
    with pytest.raises(AssertionError):
        bi_request_slots(batch, False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    assert bi_request_slots(batch, False) is None and runner._use_fused_path()


@sm100
def test_kda_hybrid_llm_greedy_batch_invariance(cfg, vllm_runner):
    params = SamplingParams(temperature=0, max_tokens=16, logprobs=1, ignore_eos=True)
    with vllm_runner(
        cfg.model_config.model,
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enable_prefix_caching=False,
        attention_backend="TRITON_MLA",
        max_model_len=256,
        max_num_seqs=16,
        gpu_memory_utilization=0.25,
        compilation_config={"cudagraph_mode": "FULL"},
    ) as runner:
        lengths = (41, 7, 18, 29, 40, 51, 62, 13)
        prompts = [dict(prompt_token_ids=list(range(n, 2 * n))) for n in lengths]
        single = runner.llm.generate(prompts[:1], params)[0].outputs[0]
        batch = runner.llm.generate(prompts, params)[0].outputs[0]
        assert len(single.token_ids) == len(single.logprobs) == 16
        assert single.token_ids == batch.token_ids and single.logprobs == batch.logprobs


@sm100
def test_kda_layer(cfg, default_vllm_config, dist_init, monkeypatch, request):
    if not bi._batch_invariant_MODE:
        monkeypatch.setattr(bi, "_batch_invariant_MODE", False)
        monkeypatch.setattr(bi, "_batch_invariant_LIB", None)
        bi.enable_batch_invariant_mode()
        request.addfinalizer(bi._batch_invariant_LIB._destroy)
    device = torch.device("cuda")
    with set_current_vllm_config(cfg), torch.inference_mode():
        with device, set_default_torch_dtype(BF16):
            layer = kda.KimiK3DeltaAttention(cfg.model_config.hf_config, cfg, PREFIX)
        torch.manual_seed(7)
        for p in layer.parameters():
            p.normal_(0, 0.02)
        spec = layer.get_kv_cache_spec(cfg)
        assert len(spec.shapes) == len(spec.dtypes) == 1
        assert layer.get_prefill_chunk_alignment() == 16
        shape = (33, 1, 1, spec.page_size_bytes)
        layer.bind_kv_cache(torch.zeros(shape, device=device, dtype=torch.uint8))
        builder = kda_metadata.KimiK3KDAMetadataBuilder(spec, [PREFIX], cfg, device)
        pos = torch.arange(1024, device=device)

        def metadata(lens, prior, slots):
            batch = utils.BatchSpec((np.array(lens) + prior).tolist(), lens)
            m = utils.create_common_attn_metadata(batch, 128, device)
            ids = torch.tensor(slots, device=device, dtype=torch.int32)
            return m.replace(
                req_idx=np.array(slots),
                block_table_tensor=ids[:, None] + 1,
                is_prefilling=torch.tensor(prior) == 0,
            )

        def forward(x, meta):
            with set_forward_context({PREFIX: meta}, cfg):
                return layer(x, pos[: len(x)])

        def step(x, slot=0, prior=0):
            return forward(x, builder.build(0, metadata([len(x)], [prior], [slot])))

        x = torch.randn(137, 512, dtype=BF16, device=device)
        ref = torch.cat([step(t, 1, i) for i, t in enumerate(x.split(1))])
        for n in (1, 15, 16, 17, 48, 137):
            assert torch.equal(step(x[:n]), ref[:n]), n
        for a, b in ((5, 11), (5, 12), (5, 25), (3, 47)):
            step(x[:a])
            assert torch.equal(step(x[a : a + b], 0, a), ref[a : a + b])
        assert step(x[:4], -1).eq(0).all() and torch.equal(step(x[:1]), ref[:1])
        for slots in ([2, 3], [5, 6]):
            forward(x[:22], builder.build(0, metadata([7, 15], [0, 0], slots)))
        start = 0
        for t, n in enumerate((5, 17, 33)):
            dec_meta = metadata([1, 1], [7 + t, 15 + t], [5, 6])
            dec = forward(x[:2], builder.build(0, dec_meta))
            m = metadata([1, 1, n], [7 + t, 15 + t, start], [2, 3, 4])
            y = forward(torch.cat((x[:2], x[start : start + n])), builder.build(0, m))
            assert torch.equal(y, torch.cat((dec, ref[start : start + n])))
            start += n
        step(x[:19])
        buf = x[19:27].clone()
        capture = metadata([1] * 8, [0] * 8, [-1] * 8).replace(is_prefilling=None)
        meta = builder.build_for_cudagraph_capture(capture)
        forward(buf, meta)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = forward(buf, meta)
        builder.build(0, metadata([1] + [0] * 7, [19] + [0] * 7, [0] + [-1] * 7))
        graph.replay()
        assert torch.equal(out[:1], ref[19:20]) and out[1:].eq(0).all()
