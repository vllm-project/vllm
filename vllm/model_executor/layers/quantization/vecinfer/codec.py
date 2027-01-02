# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference VecInfer KV-cache codec (https://arxiv.org/abs/2510.06175).

Keys are smoothed per channel and Hadamard-rotated before vector
quantization; queries get the inverse smoothing and the same rotation, so
`q_t . k_t == q . k`. Values are quantized as-is. Each head vector is split
into `head_dim // sub_vector_dim` sub-vectors, each stored as the index of
its nearest codebook centroid.

These are plain PyTorch implementations used for offline calibration and as
the ground truth for the fused kernels.
"""

import torch

from vllm.model_executor.layers.quantization.input_hadamard import hadamard_matrix

_SMOOTH_EPS = 1e-4


def compute_smooth_factors(keys: torch.Tensor) -> torch.Tensor:
    """Per-channel smoothing factors `sqrt(max |K|)`.

    Args:
        keys: Post-RoPE keys, shape `[num_tokens, num_kv_heads, head_dim]`.

    Returns:
        fp32 tensor of shape `[num_kv_heads, head_dim]`.

    """
    return keys.float().abs().amax(dim=0).clamp_min(_SMOOTH_EPS).sqrt()


def transform_keys(keys: torch.Tensor, smooth: torch.Tensor) -> torch.Tensor:
    """`K diag(smooth)^-1 H` for keys `[..., num_kv_heads, head_dim]`, in fp32."""
    hadamard = hadamard_matrix(keys.shape[-1], keys.device)
    return (keys.float() / smooth) @ hadamard


def inverse_transform_keys(keys_t: torch.Tensor, smooth: torch.Tensor) -> torch.Tensor:
    """Undo `transform_keys`, returning keys in the model's original space."""
    hadamard = hadamard_matrix(keys_t.shape[-1], keys_t.device)
    return (keys_t.float() @ hadamard.T) * smooth


def transform_queries(query: torch.Tensor, smooth: torch.Tensor) -> torch.Tensor:
    """`q diag(smooth) H` for queries `[..., num_heads, head_dim]`, in fp32.

    Query heads are grouped onto KV heads in order, as in GQA.
    """
    num_heads, head_dim = query.shape[-2:]
    num_kv_heads = smooth.shape[0]
    q = query.float().unflatten(-2, (num_kv_heads, num_heads // num_kv_heads))
    q = q * smooth.unsqueeze(1)
    return (q @ hadamard_matrix(head_dim, query.device)).flatten(-3, -2)


def vq_encode(x: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Nearest-centroid indices for each sub-vector of the last dimension.

    Args:
        x: `[..., head_dim]`.
        codebook: `[num_centroids, sub_vector_dim]` with `num_centroids <= 256`.

    Returns:
        uint8 codes of shape `[..., head_dim // sub_vector_dim]`.

    """
    num_centroids, sub_dim = codebook.shape
    assert num_centroids <= 256
    sub = x.float().unflatten(-1, (-1, sub_dim))
    dists = torch.cdist(sub.flatten(0, -2), codebook.float())
    return dists.argmin(dim=-1).to(torch.uint8).view(sub.shape[:-1])


def vq_decode(codes: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Inverse of `vq_encode`: `[..., n_sub]` codes to `[..., n_sub * sub_dim]`."""
    return codebook[codes.long()].flatten(-2)


def kmeans(
    x: torch.Tensor,
    num_centroids: int,
    num_iters: int = 30,
    seed: int = 0,
) -> torch.Tensor:
    """Lloyd's k-means with k-means++ initialization.

    Args:
        x: Samples `[num_samples, dim]`.
        num_centroids: Number of centroids `k`.
        num_iters: Lloyd iterations after initialization.
        seed: RNG seed, for reproducible codebooks.

    Returns:
        fp32 centroids `[num_centroids, dim]`.

    """
    x = x.float()
    gen = torch.Generator(device=x.device).manual_seed(seed)
    centroids = x[torch.randint(len(x), (1,), generator=gen, device=x.device)]
    min_dist = torch.cdist(x, centroids).squeeze(1).square()
    for _ in range(1, num_centroids):
        idx = torch.multinomial(min_dist + 1e-12, 1, generator=gen)
        centroids = torch.cat([centroids, x[idx]])
        min_dist = torch.minimum(min_dist, (x - x[idx]).square().sum(-1))

    for _ in range(num_iters):
        assign = torch.cdist(x, centroids).argmin(dim=-1)
        sums = torch.zeros_like(centroids).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=num_centroids).unsqueeze(-1)
        empty = counts.squeeze(-1) == 0
        centroids = torch.where(empty.unsqueeze(-1), centroids, sums / counts)
    return centroids
