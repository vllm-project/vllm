# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import pytest
import torch

from tests.v1.attention import utils
from vllm import SamplingParams
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.forward_context import set_forward_context
from vllm.model_executor.determinism import batch_invariant as bi
from vllm.models.kimi_k3.nvidia import kda, kda_metadata
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils import flashinfer as fi
from vllm.utils.torch_utils import set_default_torch_dtype

PREFIX, BF16 = "model.layers.0.self_attn", torch.bfloat16
sm100 = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="needs SM10x"
)


@pytest.fixture
def cfg(tmp_path):
    KimiLinearConfig(
        architectures=["KimiLinearForCausalLM"],
        hidden_size=512,
        vocab_size=1024,
        intermediate_size=1024,
        num_hidden_layers=1,
        linear_attn_config=dict(
            num_heads=12,
            head_dim=128,
            short_conv_kernel_size=4,
            gate_lower_bound=-5.0,
            use_full_rank_gate=True,
            kda_layers=[1],
            full_attn_layers=[],
        ),
    ).save_pretrained(tmp_path)
    cfg = utils.create_vllm_config(str(tmp_path), dtype=BF16, max_num_seqs=32)
    cfg.cache_config.enable_prefix_caching = False
    cfg.cache_config.mamba_block_size = 128
    cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    return cfg


def test_kda_budget(cfg, monkeypatch, caplog_vllm):
    def resolve(n=None):
        args = EngineArgs(model=cfg.model_config.model, max_num_seqs=n)
        args._set_default_max_num_seqs_and_batched_tokens_args(
            None, cfg.model_config, cfg.parallel_config
        )
        return args.max_num_seqs

    pytest.importorskip("flashinfer.batch_invariant.kda.spec")
    monkeypatch.setattr(fi, "has_flashinfer_batch_invariant_kda", lambda: True)
    monkeypatch.setattr(current_platform, "get_device_total_memory", lambda: 2**31)
    assert resolve() == resolve(74) == 74 and "Reducing default" in caplog_vllm.text
    for n in (75, 128, 1024):
        with pytest.raises(ValueError, match=f"max_num_seqs={n}.*bytes.*74"):
            resolve(n)
    monkeypatch.setattr(current_platform, "get_device_total_memory", lambda: 0)
    with pytest.raises(RuntimeError, match="GPU memory"):
        resolve()


@sm100
def test_kda_llm_greedy_batch_invariance(cfg, vllm_runner, monkeypatch):
    pytest.importorskip("flashinfer.batch_invariant.kda.api")
    monkeypatch.setenv("VLLM_GPU_SYNC_CHECK", "error")
    params = SamplingParams(temperature=0, max_tokens=16, logprobs=1, ignore_eos=True)
    with vllm_runner(
        cfg.model_config.model,
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=40,
        max_model_len=256,
        max_num_seqs=8,
        gpu_memory_utilization=0.25,
        compilation_config={"cudagraph_mode": "FULL"},
    ) as runner:
        lens = (41, 7, 150, 23, 18, 51)
        prompts = [{"prompt_token_ids": [*range(n, 2 * n)]} for n in lens]
        solos = [runner.llm.generate([p], params)[0].outputs[0] for p in prompts[:3]]
        batched = [o.outputs[0] for o in runner.llm.generate(prompts, params)[:3]]
        for s, b in zip(solos, batched, strict=True):
            assert len(s.token_ids) == len(s.logprobs) == 16
            assert s.token_ids == b.token_ids and s.logprobs == b.logprobs


@sm100
def test_kda_layer(cfg, default_vllm_config, dist_init, monkeypatch, request):
    pytest.importorskip("flashinfer.batch_invariant.kda.api")
    if not bi._batch_invariant_MODE:
        monkeypatch.setattr(bi, "_batch_invariant_MODE", False)
        monkeypatch.setattr(bi, "_batch_invariant_LIB", None)
        bi.enable_batch_invariant_mode()
        request.addfinalizer(bi._batch_invariant_LIB._destroy)
    dev = torch.device("cuda")
    with set_current_vllm_config(cfg), torch.inference_mode():
        with dev, set_default_torch_dtype(BF16):
            layer = kda.KimiK3DeltaAttention(cfg.model_config.hf_config, cfg, PREFIX)
        torch.manual_seed(7)
        for p in layer.parameters():
            p.normal_(0, 0.02)
        spec = layer.get_kv_cache_spec(cfg)
        assert len(spec.shapes) == len(spec.dtypes) == 1
        assert layer.get_prefill_chunk_alignment() == 16
        layer.bind_kv_cache(
            torch.zeros((33, 1, 1, spec.page_size_bytes), device=dev, dtype=torch.uint8)
        )
        builder = kda_metadata.KimiK3KDAMetadataBuilder(spec, [PREFIX], cfg, dev)
        pos = torch.arange(48, device=dev)

        def meta(lens, prior, slots):
            batch = utils.BatchSpec((np.array(lens) + prior).tolist(), lens)
            ids = torch.tensor(slots, device=dev, dtype=torch.int32)
            return utils.create_common_attn_metadata(batch, 128, dev).replace(
                req_idx=np.array(slots),
                block_table_tensor=ids[:, None] + 1,
                is_prefilling=torch.zeros(len(lens), dtype=torch.bool),
            )

        def fwd(x, m):
            with set_forward_context({PREFIX: m}, cfg):
                return layer(x, pos[: len(x)])

        def step(x, slot=0, prior=0):
            return fwd(x, builder.build(0, meta([len(x)], [prior], [slot])))

        x = torch.randn(48, 512, dtype=BF16, device=dev)
        ref = torch.cat([step(t, 1, i) for i, t in enumerate(x.split(1))])
        # A recycled slot must reset even on a one-token first chunk.
        step(x[:5])
        assert torch.equal(step(x[:1]), ref[:1])
        for n in (5, 16, 17):
            step(x[:n])
            assert torch.equal(step(x[n:48], 0, n), ref[n:48])
        with pytest.raises(ValueError, match="trailing"):
            builder.build(0, meta([2, 0, 2], [0] * 3, [0, 1, 2]))

        # Replay one live row in an eight-row graph. The padded slot must
        # keep its partially filled chunk, as must the live one on capture.
        step(x[:19])
        step(x[:12], 9)
        for n, p in ((4, 0), (1, 19)):
            dm = builder.build(0, meta([n], [p], [0]).replace(is_dummy=True))
            assert fwd(x[p : p + n], dm).eq(0).all()
        buf = x[19:27].clone()
        cap = meta([1] * 8, [0] * 8, [0] * 8).replace(is_prefilling=None)
        m = builder.build_for_cudagraph_capture(cap)
        fwd(buf, m)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fwd(buf, m)
        rep = meta([1] + [0] * 7, [19, 12] + [0] * 6, [0, 9] + [-1] * 6)
        builder.build(0, rep)
        graph.replay()
        assert torch.equal(out[:1], ref[19:20]) and out[1:].eq(0).all()
        assert torch.equal(step(x[20:21], 0, 20), ref[20:21])
        assert torch.equal(step(x[12:15], 9, 12), ref[12:15])
