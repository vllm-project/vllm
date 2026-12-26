# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage for sampled-token dedup in top-k logprobs.

`compute_topk_scores` launches Triton kernels for log-softmax and ranks.
This module patches those with torch equivalents so the production fast path
(topk + `_drop_sampled_token_from_topk` + concat) can run on CPU tensors.
"""

from __future__ import annotations

import importlib
import importlib.util
import itertools
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import torch

from vllm.logprobs import append_logprobs_for_next_position, create_sample_logprobs

_MISSING = object()
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _try_import_logprob_module():
    try:
        return importlib.import_module("vllm.v1.worker.gpu.sample.logprob")
    except Exception:
        return None


def _stub_module(name: str, **attrs: object) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _load_logprob_module_isolated():
    saved: dict[str, object] = {}

    def _install(name: str, module: types.ModuleType) -> None:
        saved[name] = sys.modules.get(name, _MISSING)
        sys.modules[name] = module

    _install(
        "vllm.sampling_params",
        _stub_module(
            "vllm.sampling_params",
            MAX_LOGPROB_TOKEN_IDS=128,
            SamplingParams=type("SamplingParams", (), {}),
        ),
    )

    class LogprobsTensors(NamedTuple):
        logprob_token_ids: torch.Tensor
        logprobs: torch.Tensor
        selected_token_ranks: torch.Tensor
        cu_num_generated_tokens: list[int] | None = None
        cu_num_generated_tokens_tensor: torch.Tensor | None = None

    _install(
        "vllm.v1.outputs",
        _stub_module("vllm.v1.outputs", LogprobsTensors=LogprobsTensors),
    )
    _install(
        "vllm.v1.worker.gpu.buffer_utils",
        _stub_module(
            "vllm.v1.worker.gpu.buffer_utils",
            StagedWriteTensor=object,
            UvaBackedTensor=object,
        ),
    )

    path = _REPO_ROOT / "vllm" / "v1" / "worker" / "gpu" / "sample" / "logprob.py"
    spec = importlib.util.spec_from_file_location("_vllm_logprob_cpu_dedup_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous  # type: ignore[assignment]
    return module


def _install_cpu_kernels(module) -> None:
    def compute_token_logprobs(
        logits: torch.Tensor, token_ids: torch.Tensor
    ) -> torch.Tensor:
        token_ids = token_ids.to(torch.int64)
        return torch.log_softmax(logits.float(), dim=-1).gather(-1, token_ids)

    def _ranks_launch(
        output: torch.Tensor,
        logits: torch.Tensor,
        logits_stride: int,
        token_ids: torch.Tensor,
        vocab_size: int,
        BLOCK_SIZE: int,
    ) -> None:
        sampled_logits = logits.gather(-1, token_ids.view(-1, 1))
        output.copy_((logits >= sampled_logits).sum(dim=-1).to(output.dtype))

    class _CpuKernel:
        def __getitem__(self, grid: Any) -> Callable[..., None]:
            return _ranks_launch

    module.compute_token_logprobs = compute_token_logprobs
    module._ranks_kernel = _CpuKernel()


_LOGPROB_MOD = _try_import_logprob_module() or _load_logprob_module_isolated()
_install_cpu_kernels(_LOGPROB_MOD)
_drop_sampled_token_from_topk = _LOGPROB_MOD._drop_sampled_token_from_topk
compute_topk_scores = _LOGPROB_MOD.compute_topk_scores


def _expected_fast_path_ranks(
    logits: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    num_logprobs: int,
) -> torch.Tensor:
    sampled_rank = (logits >= logits.gather(-1, sampled_token_ids.view(-1, 1))).sum(
        dim=-1
    )
    if num_logprobs <= 0:
        return sampled_rank.unsqueeze(-1).to(torch.int64)
    k = min(num_logprobs + 1, logits.shape[1])
    topk_ids = torch.topk(logits, k, dim=-1).indices
    _, topk_ranks = _drop_sampled_token_from_topk(
        topk_ids, sampled_token_ids, num_logprobs
    )
    return torch.cat((sampled_rank.unsqueeze(-1), topk_ranks), dim=1).to(torch.int64)


def _reconstruct_row(result, row_idx: int, num_logprobs: int):
    request_logprobs = create_sample_logprobs(flat_logprobs=False)
    append_logprobs_for_next_position(
        request_logprobs,
        result.logprob_token_ids[row_idx].tolist(),
        result.logprobs[row_idx].tolist(),
        itertools.repeat(None),
        result.selected_token_ranks[row_idx].tolist(),
        num_logprobs,
    )
    return request_logprobs[0]


def _assert_cpu_topk_result(
    logits: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    num_logprobs: int,
) -> None:
    result = compute_topk_scores(logits, num_logprobs, sampled_token_ids)
    token_ids = result.logprob_token_ids
    vocab_size = logits.shape[1]
    expected_width = 1 + min(num_logprobs, max(vocab_size - 1, 0))
    assert token_ids.shape[1] == expected_width
    assert result.selected_token_ranks.ndim == 2
    assert result.selected_token_ranks.shape == token_ids.shape
    expected_ranks = _expected_fast_path_ranks(logits, sampled_token_ids, num_logprobs)
    assert torch.equal(result.selected_token_ranks, expected_ranks)
    for row_idx in range(token_ids.shape[0]):
        row = token_ids[row_idx].tolist()
        assert row[0] == int(sampled_token_ids[row_idx].item())
        assert len(row) == len(set(row))
        reconstructed = _reconstruct_row(result, row_idx, num_logprobs)
        expected = dict(zip(row, result.selected_token_ranks[row_idx].tolist()))
        actual = {token_id: logprob.rank for token_id, logprob in reconstructed.items()}
        assert actual == expected


@pytest.mark.cpu_test
def test_drop_sampled_token_inside_topk_each_position() -> None:
    topk_token_ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.int64)
    for sampled_id in (10, 20, 30, 40):
        token_ids, ranks = _drop_sampled_token_from_topk(
            topk_token_ids, torch.tensor([sampled_id], dtype=torch.int64), 3
        )
        kept = [token for token in [10, 20, 30, 40] if token != sampled_id]
        kept_ranks = [
            rank
            for rank, token in enumerate([10, 20, 30, 40], start=1)
            if token != sampled_id
        ]
        assert token_ids[0].tolist() == kept
        assert ranks[0].tolist() == kept_ranks
        assert sampled_id not in token_ids[0].tolist()
        assert token_ids.shape[1] == 3


@pytest.mark.cpu_test
def test_drop_sampled_token_outside_topk() -> None:
    topk_token_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    token_ids, ranks = _drop_sampled_token_from_topk(
        topk_token_ids, torch.tensor([9], dtype=torch.int64), 3
    )
    assert torch.equal(token_ids, torch.tensor([[0, 1, 2]], dtype=torch.int64))
    assert torch.equal(ranks, torch.tensor([[1, 2, 3]], dtype=torch.int64))


@pytest.mark.cpu_test
def test_drop_sampled_token_when_k_exceeds_vocab() -> None:
    topk_token_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    token_ids, ranks = _drop_sampled_token_from_topk(
        topk_token_ids, torch.tensor([0], dtype=torch.int64), 5
    )
    assert torch.equal(token_ids, torch.tensor([[1, 2, 3]], dtype=torch.int64))
    assert torch.equal(ranks, torch.tensor([[2, 3, 4]], dtype=torch.int64))
    assert token_ids.shape[1] == 3


@pytest.mark.cpu_test
def test_drop_sampled_token_mixed_batch() -> None:
    topk_token_ids = torch.tensor([[1, 2, 3], [0, 1, 2], [4, 5, 6]], dtype=torch.int64)
    sampled_token_ids = torch.tensor([1, 9, 6], dtype=torch.int64)
    token_ids, ranks = _drop_sampled_token_from_topk(
        topk_token_ids, sampled_token_ids, 2
    )
    assert torch.equal(
        token_ids, torch.tensor([[2, 3], [0, 1], [4, 5]], dtype=torch.int64)
    )
    assert torch.equal(ranks, torch.tensor([[2, 3], [1, 2], [1, 2]], dtype=torch.int64))
    for row, sampled in zip(token_ids.tolist(), sampled_token_ids.tolist()):
        assert sampled not in row
        assert len(row) == len(set(row))
        assert len(row) == 2


@pytest.mark.cpu_test
def test_drop_sampled_token_ties_keep_first_match_only() -> None:
    topk_token_ids = torch.tensor([[7, 7, 8]], dtype=torch.int64)
    token_ids, ranks = _drop_sampled_token_from_topk(
        topk_token_ids, torch.tensor([7], dtype=torch.int64), 2
    )
    assert token_ids[0].tolist() == [7, 8]
    assert ranks[0].tolist() == [2, 3]


@pytest.mark.cpu_test
def test_compute_topk_scores_sampled_inside_topk_each_position() -> None:
    logits = torch.tensor(
        [
            [9.0, 8.0, 7.0, 6.0, 5.0],
            [8.0, 9.0, 7.0, 6.0, 5.0],
            [8.0, 7.0, 6.0, 9.0, 5.0],
        ],
        dtype=torch.float32,
    )
    sampled_token_ids = torch.tensor([0, 1, 3], dtype=torch.int64)
    _assert_cpu_topk_result(logits, sampled_token_ids, 2)


@pytest.mark.cpu_test
def test_compute_topk_scores_sampled_outside_topk() -> None:
    logits = torch.tensor([[9.0, 8.0, 7.0, 6.0, 5.0]], dtype=torch.float32)
    sampled_token_ids = torch.tensor([4], dtype=torch.int64)
    _assert_cpu_topk_result(logits, sampled_token_ids, 3)
    result = compute_topk_scores(logits, 3, sampled_token_ids)
    assert torch.equal(
        result.logprob_token_ids, torch.tensor([[4, 0, 1, 2]], dtype=torch.int64)
    )
    assert torch.equal(
        result.selected_token_ranks, torch.tensor([[5, 1, 2, 3]], dtype=torch.int64)
    )


@pytest.mark.cpu_test
def test_compute_topk_scores_ties_in_logits() -> None:
    logits = torch.tensor(
        [
            [5.0, 5.0, 5.0, 1.0, 0.0],
            [9.0, 5.0, 5.0, 5.0, 0.0],
        ],
        dtype=torch.float32,
    )
    sampled_token_ids = torch.tensor([1, 4], dtype=torch.int64)
    _assert_cpu_topk_result(logits, sampled_token_ids, 2)


@pytest.mark.cpu_test
def test_compute_topk_scores_when_k_plus_one_exceeds_vocab() -> None:
    logits = torch.tensor([[9.0, 8.0, 7.0, 6.0]], dtype=torch.float32)
    sampled_in = torch.tensor([0], dtype=torch.int64)
    sampled_last = torch.tensor([3], dtype=torch.int64)
    _assert_cpu_topk_result(logits, sampled_in, 5)
    _assert_cpu_topk_result(logits, sampled_in, 4)
    _assert_cpu_topk_result(logits, sampled_last, 5)
    result = compute_topk_scores(logits, 5, sampled_in)
    assert result.logprob_token_ids.shape == (1, 4)
    assert result.logprob_token_ids[0].tolist() == [0, 1, 2, 3]
    assert result.selected_token_ranks[0].tolist() == [1, 2, 3, 4]


@pytest.mark.cpu_test
def test_compute_topk_scores_mixed_batch() -> None:
    logits = torch.tensor(
        [
            [0.0, 9.0, 8.0, 7.0, 6.0],
            [9.0, 8.0, 7.0, 6.0, 5.0],
            [9.0, 8.0, 7.0, 6.0, 5.0],
        ],
        dtype=torch.float32,
    )
    sampled_token_ids = torch.tensor([1, 2, 4], dtype=torch.int64)
    _assert_cpu_topk_result(logits, sampled_token_ids, 2)
    result = compute_topk_scores(logits, 2, sampled_token_ids)
    assert torch.equal(
        result.logprob_token_ids,
        torch.tensor([[1, 2, 3], [2, 0, 1], [4, 0, 1]], dtype=torch.int64),
    )
    assert torch.equal(
        result.selected_token_ranks,
        torch.tensor([[1, 2, 3], [3, 1, 2], [5, 1, 2]], dtype=torch.int64),
    )


@pytest.mark.cpu_test
def test_compute_topk_scores_vocab_size_one() -> None:
    logits = torch.tensor([[3.0]], dtype=torch.float32)
    sampled_token_ids = torch.tensor([0], dtype=torch.int64)
    _assert_cpu_topk_result(logits, sampled_token_ids, 2)
    result = compute_topk_scores(logits, 2, sampled_token_ids)
    assert torch.equal(result.logprob_token_ids, torch.tensor([[0]], dtype=torch.int64))
    assert torch.equal(
        result.selected_token_ranks, torch.tensor([[1]], dtype=torch.int64)
    )


@pytest.mark.cpu_test
def test_compute_topk_scores_keeps_sampled_for_diffusion_stashes() -> None:
    # The diffusion models' per-slot stashes hold the plain top-k and one rank
    # per row.
    logits = torch.tensor(
        [[9.0, 8.0, 7.0, 6.0, 5.0], [9.0, 8.0, 7.0, 6.0, 5.0]],
        dtype=torch.float32,
    )
    sampled_token_ids = torch.tensor([0, 4], dtype=torch.int64)
    result = compute_topk_scores(
        logits, 2, sampled_token_ids, drop_sampled_from_topk=False
    )
    assert torch.equal(
        result.logprob_token_ids,
        torch.tensor([[0, 0, 1], [4, 0, 1]], dtype=torch.int64),
    )
    assert torch.equal(
        result.selected_token_ranks, torch.tensor([1, 5], dtype=torch.int64)
    )


@pytest.mark.cpu_test
def test_flat_logprobs_append_rows_keeps_per_slot_ranks() -> None:
    import numpy as np

    from vllm.logprobs import FlatLogprobs

    container = FlatLogprobs()
    # Row 0: sampled token was rank 2, so the deduped top-k holds ranks 1, 3.
    # Row 1: sampled token was outside the top-k, so ranks stay canonical.
    container.append_rows(
        np.array([[7, 5, 9], [4, 1, 2]], dtype=np.int32),
        np.array([[-1.0, -0.5, -2.0], [-6.0, -0.1, -0.2]], dtype=np.float32),
        np.array([[2, 1, 3, 4], [9, 1, 2, 3]], dtype=np.int64),
    )
    assert {t: lp.rank for t, lp in container[0].items()} == {7: 2, 5: 1, 9: 3}
    assert {t: lp.rank for t, lp in container[1].items()} == {4: 9, 1: 1, 2: 2}
    assert container.rows() is None

    canonical = FlatLogprobs()
    canonical.append_rows(
        np.array([[4, 1, 2]], dtype=np.int32),
        np.array([[-6.0, -0.1, -0.2]], dtype=np.float32),
        np.array([[9, 1, 2]], dtype=np.int64),
    )
    rows = canonical.rows()
    assert rows is not None
    assert rows[2].tolist() == [9]


def _load_prompt_logprob_module_isolated():
    saved: dict[str, object] = {}

    def _install(name: str, module: types.ModuleType) -> None:
        saved[name] = sys.modules.get(name, _MISSING)
        sys.modules[name] = module

    _install("vllm.config.model", _stub_module("vllm.config.model", LogprobsMode=str))
    _install(
        "vllm.sampling_params",
        _stub_module("vllm.sampling_params", SamplingParams=object),
    )
    _install(
        "vllm.utils.torch_utils",
        _stub_module("vllm.utils.torch_utils", async_tensor_h2d=lambda x, *a, **kw: x),
    )
    _install(
        "vllm.v1.outputs",
        _stub_module("vllm.v1.outputs", LogprobsTensors=_LOGPROB_MOD.LogprobsTensors),
    )
    _install(
        "vllm.v1.worker.gpu.input_batch",
        _stub_module("vllm.v1.worker.gpu.input_batch", InputBatch=object),
    )
    _install("vllm.v1.worker.gpu.sample.logprob", _LOGPROB_MOD)

    path = (
        _REPO_ROOT / "vllm" / "v1" / "worker" / "gpu" / "sample" / "prompt_logprob.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_vllm_prompt_logprob_cpu_dedup_test", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous  # type: ignore[assignment]
    return module


@pytest.mark.cpu_test
@pytest.mark.parametrize("logprobs_mode", ["raw_logprobs", "raw_logits"])
@pytest.mark.parametrize("num_prompt_logprobs", [0, 3, -1])
def test_prompt_logprobs_out_of_vocab_cpu(
    logprobs_mode: str, num_prompt_logprobs: int
) -> None:
    prompt_mod = _load_prompt_logprob_module_isolated()
    chunk_size = prompt_mod.CHUNK_SIZE
    vocab_size = 32
    backing = torch.full((chunk_size + 3, vocab_size + 1), 7.0)
    logits = backing[:, :vocab_size]
    logits[:] = torch.arange(vocab_size, dtype=torch.float32) / vocab_size
    prompt_token_ids = torch.arange(len(logits), dtype=torch.int64) % vocab_size
    prompt_token_ids[[0, chunk_size - 1, chunk_size]] = vocab_size
    prompt_token_ids[chunk_size + 2] = -1
    oov_mask = (prompt_token_ids < 0) | (prompt_token_ids >= vocab_size)

    token_ids, scores, ranks = prompt_mod.compute_prompt_logprobs_with_chunking(
        prompt_token_ids,
        logits,
        lambda hidden_states: hidden_states,
        num_prompt_logprobs,
        logprobs_mode,
    )

    assert torch.equal(token_ids[:, 0].long(), prompt_token_ids)
    assert torch.isneginf(scores[oov_mask, 0]).all()
    assert (ranks[oov_mask, 0] == vocab_size + 1).all()
    reference = logits if logprobs_mode == "raw_logits" else logits.log_softmax(-1)
    expected_sel = (
        reference[~oov_mask].gather(1, prompt_token_ids[~oov_mask, None]).squeeze(1)
    )
    torch.testing.assert_close(scores[~oov_mask, 0], expected_sel)
    assert (ranks[~oov_mask, 0] == vocab_size - prompt_token_ids[~oov_mask]).all()
    if num_prompt_logprobs == 0:
        assert token_ids.shape[1] == 1
        assert scores.shape[1] == 1
        assert ranks.shape[1] == 1
        return
    num_logprobs = vocab_size if num_prompt_logprobs == -1 else num_prompt_logprobs
    k = min(num_logprobs + 1, vocab_size)
    expected_ids, expected_ranks = _drop_sampled_token_from_topk(
        reference.topk(k, dim=-1).indices, prompt_token_ids, num_logprobs
    )
    expected_scores = reference.gather(1, expected_ids)
    assert torch.equal(token_ids[:, 1:].long(), expected_ids)
    torch.testing.assert_close(scores[:, 1:], expected_scores)
    assert torch.equal(ranks[:, 1:], expected_ranks)
    # Clamping OOV tokens to [0, vocab_size - 1] must not drop token 0 or
    # vocab_size - 1 from the top-k candidates of OOV rows.
    oov_top = reference[oov_mask].topk(expected_ids.shape[1], dim=-1).indices
    assert torch.equal(token_ids[oov_mask, 1:].long(), oov_top)
    assert torch.equal(
        ranks[oov_mask, 1:],
        torch.arange(1, expected_ids.shape[1] + 1).expand(int(oov_mask.sum()), -1),
    )


@pytest.mark.cpu_test
def test_prompt_logprobs_worker_slices_2d_ranks_to_request_width() -> None:
    import numpy as np

    prompt_mod = _load_prompt_logprob_module_isolated()
    worker = prompt_mod.PromptLogprobsWorker(max_num_reqs=2, device=torch.device("cpu"))
    worker.uses_prompt_logprobs[:] = True
    worker.num_prompt_logprobs[:] = [1, 3]
    worker.in_progress_prompt_logprobs = {"r0": [], "r1": []}

    prompt_mod.get_prompt_logprobs_token_ids = lambda *a, **kw: torch.tensor(
        [0, 1, 2, 3, 4, 5], dtype=torch.int64
    )
    batch = types.SimpleNamespace(
        req_ids=["r0", "r1"],
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        num_tokens=6,
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
        query_start_loc_np=np.array([0, 3, 6], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([0, 0], dtype=np.int32),
        num_scheduled_tokens=np.array([3, 3], dtype=np.int32),
        prefill_len_np=np.array([3, 3], dtype=np.int32),
    )
    hidden = torch.arange(6 * 8, dtype=torch.float32).view(6, 8)
    out = worker.compute_prompt_logprobs(
        lambda h: h,
        hidden,
        batch,
        torch.zeros((2, 4), dtype=torch.int64),
        torch.zeros(2, dtype=torch.int32),
        np.array([3, 3], dtype=np.int32),
    )
    assert out["r0"].logprob_token_ids.shape == (2, 2)
    assert out["r0"].selected_token_ranks.shape == (2, 2)
    assert out["r1"].logprob_token_ids.shape == (2, 4)
    assert out["r1"].selected_token_ranks.shape == (2, 4)
