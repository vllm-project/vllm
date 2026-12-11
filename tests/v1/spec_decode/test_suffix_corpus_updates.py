# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.engine.suffix_corpus import SuffixCorpusUpdates


def test_suffix_corpus_pending_updates_keep_newest_within_budget():
    updates = SuffixCorpusUpdates(capacity=5, max_model_len=3, max_num_seqs=2)
    updates.append([[1, 2]])
    updates.append([[3, 4, 5, 6], [7]])

    assert updates.take() == [[4, 5, 6], [7]]
    assert updates.take() is None


def test_suffix_corpus_pending_updates_skip_invalid_documents():
    updates = SuffixCorpusUpdates(capacity=16, max_model_len=8, max_num_seqs=5)
    updates.append(None)
    updates.append([[1, -1], [], [True], [2**31], [2, 3]])

    assert updates.take() == [[2, 3]]
