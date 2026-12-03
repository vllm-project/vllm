"""Reference packed lookup for the official SenseNova AWQ release (TP=1)."""
import torch


def lookup(ids, qweight, qzeros, scales, *, group_size=128, dtype=torch.bfloat16):
    """Dequantize selected rows only; packed nibbles run low to high."""
    vocab, packed_dim = qweight.shape
    dim = packed_dim * 8
    if dim % (group_size * 8):
        raise ValueError('Embedding requires whole words of group zero points')
    groups = dim // group_size
    if (qweight.dtype != torch.int32 or qzeros.dtype != torch.int32
            or qzeros.shape != (vocab, groups // 8)
            or scales.dtype != torch.float16 or scales.shape != (vocab, groups)):
        raise ValueError('Unexpected official embedding tensor layout')
    if ids.dtype not in (torch.int32, torch.int64):
        raise TypeError('Token IDs must be int32 or int64')
    flat = ids.reshape(-1)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=qweight.device)
    def unpack(words):
        return ((words.index_select(0, flat).unsqueeze(-1) >> shifts) & 15).flatten(1)
    quantized = unpack(qweight).reshape(-1, groups, group_size)
    zeros = unpack(qzeros).unsqueeze(-1)
    selected_scales = scales.index_select(0, flat).float().unsqueeze(-1)
    return ((quantized - zeros).float() * selected_scales).to(dtype).reshape(*ids.shape, dim)


def self_test():
    # Signed int32 words deliberately exercise masking after arithmetic shift.
    words = torch.tensor([[-19088744] * 128, [0x11111111] * 128], dtype=torch.int32)
    zeros = torch.tensor([[0x76543210], [0x22222222]], dtype=torch.int32)
    scales = torch.tensor([[.5] * 8, [.25] * 8], dtype=torch.float16)
    ids = torch.tensor([[1, 0, 1]], dtype=torch.int32)
    output = lookup(ids, words, zeros, scales, dtype=torch.float32)
    pattern = torch.tensor([8, 9, 10, 11, 12, 13, 14, 15], dtype=torch.float32)
    correct = torch.cat([(pattern - group).repeat(16) * .5 for group in range(8)])
    torch.testing.assert_close(output[0, 0], torch.full((1024,), -.25), rtol=0, atol=0)
    torch.testing.assert_close(output[0, 1], correct, rtol=0, atol=0)
    torch.testing.assert_close(output[0, 2], output[0, 0], rtol=0, atol=0)
    assert lookup(ids[:, :0], words, zeros, scales).shape == (1, 0, 1024)
    try:
        lookup(torch.tensor([-1]), words, zeros, scales)
    except IndexError:
        pass
    else:
        raise AssertionError('Negative token ID accepted on CPU')
    print('PASS: packed lookup, exact expected rows, repeats, empty input, invalid ID')


if __name__ == '__main__':
    self_test()
