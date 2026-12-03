"""Process-local registration of the scratch overlay; no installed files changed."""
import importlib
import importlib.util
from pathlib import Path
import sys

ROOT = Path('/overlay/vllm')


def register():
    paths = (
        'transformers_utils/configs/sensenova_loop.py',
        'model_executor/kernels/mhc/sensenova_loop.py',
        'model_executor/layers/sensenova_loop_mhc.py',
        'model_executor/layers/sensenova_awq_embedding.py',
        'model_executor/models/sensenova_loop.py',
    )
    for path in paths:
        name = 'vllm.' + path.removesuffix('.py').replace('/', '.')
        importlib.import_module(name.rpartition('.')[0])
        spec = importlib.util.spec_from_file_location(name, ROOT / path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    from vllm.transformers_utils.config import _CONFIG_REGISTRY
    from vllm.model_executor.models import ModelRegistry
    config = sys.modules['vllm.transformers_utils.configs.sensenova_loop'].SenseNovaLoopConfig
    _CONFIG_REGISTRY['sensenova_loop'] = config
    model = sys.modules['vllm.model_executor.models.sensenova_loop'].SenseNovaLoopForConditionalGeneration
    for name in ('Qwen3_5LoopForConditionalGeneration', 'SenseNovaLoopForConditionalGeneration'):
        ModelRegistry.register_model(name, model)


def main():
    register()
    from vllm.config import ModelConfig
    config = ModelConfig(model='/checkpoint', max_model_len=2048, enforce_eager=True)
    text = config.hf_text_config
    assert text.loop_physical_indices == list(range(28)) + list(range(4, 32))
    assert len(text.layer_types) == 56 and text.layer_types.count('full_attention') == 14
    assert config.quantization == 'auto_awq', config.quantization
    from vllm.model_executor.layers.sensenova_awq_embedding import self_test
    self_test()
    print('PASS: checkpoint config, logical layer expansion, and AWQ method selection')
    # Exercise the alias helper independently of cache allocation and GPU kernels.
    from types import SimpleNamespace
    import torch
    from torch import nn
    from vllm.model_executor.models.sensenova_loop import share_stateless_weights
    for kind, owner_name, names in (
        ('full_attention', 'self_attn', ('qkv_proj', 'o_proj', 'q_norm', 'k_norm')),
        ('linear_attention', 'linear_attn', ('conv1d', 'in_proj_qkvz', 'in_proj_ba', 'norm', 'out_proj', 'A_log', 'dt_bias')),
    ):
        def make_layer():
            owner = SimpleNamespace(prefix=object(), cache=object())
            for name in names:
                setattr(owner, name, nn.Linear(2, 2))
            if kind == 'full_attention':
                owner.rotary_emb = nn.Identity()
                owner.attn = SimpleNamespace(**{f'_{n}_scale': torch.tensor(1.) for n in ('q', 'k', 'v', 'prob')})
            layer = SimpleNamespace(layer_type=kind, mlp=nn.Linear(2, 2))
            setattr(layer, owner_name, owner)
            return layer
        source, dest = make_layer(), make_layer()
        a, b = getattr(source, owner_name), getattr(dest, owner_name)
        cache, prefix = b.cache, b.prefix
        if kind == 'full_attention':
            attention = b.attn
            scale_names = ('_q_scale', '_k_scale', '_v_scale', '_prob_scale')
            for name in scale_names:
                setattr(attention, name, torch.empty((), device='meta'))
                getattr(attention, name).fill_(1.0)
                assert getattr(attention, name).is_meta
        share_stateless_weights(source, dest)
        assert dest.mlp is source.mlp and all(getattr(a, n) is getattr(b, n) for n in names)
        assert a is not b and b.cache is cache and b.prefix is prefix and a.cache is not b.cache
        if kind == 'full_attention':
            assert b.attn is attention and b.attn is not a.attn
            for name in scale_names:
                scale = getattr(attention, name)
                source_scale = getattr(a.attn, name)
                assert not scale.is_meta and scale.item() == 1.0
                assert scale.data_ptr() != source_scale.data_ptr()
                scale.fill_(2.0)
                assert source_scale.item() == 1.0
            print('PASS: repeated attention replaces meta scales with private materialized buffers')
    print('PASS: alias helper shares projection modules but not cache owner objects (unit test)')

    from safetensors import safe_open
    from vllm.model_executor.layers.sensenova_awq_embedding import lookup
    # Slice only three rows from the real checkpoint; do not allocate the table.
    prefix = 'model.language_model.embed_tokens.'
    with safe_open('/checkpoint/model-00001.safetensors', framework='pt', device='cpu') as shard:
        rows = [torch.stack([shard.get_slice(prefix + key)[i] for i in (42, 1337, 24000)])
                for key in ('qweight', 'qzeros', 'scales')]
    actual = lookup(torch.arange(3), *rows, dtype=torch.float32)
    # Independent scalar decoder uses division/remainder rather than tensor shifts.
    w, z, s = (x.tolist() for x in rows)
    expected = torch.tensor([[( (w[r][i//8] // (16**(i%8))) % 16
                         - (z[r][i//1024] // (16**((i//128)%8))) % 16 ) * s[r][i//128]
                         for i in range(4096)] for r in range(3)])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print('PASS: packed lookup exactly matches scalar decoding on 12,288 real checkpoint values')


if __name__ == '__main__':
    main()
