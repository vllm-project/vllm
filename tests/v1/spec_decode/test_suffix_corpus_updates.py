# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import msgspec

from vllm.v1.engine.suffix_corpus import SuffixCorpusUpdates

_UNKEYED = (None, None, None)


def test_suffix_corpus_pending_updates_keep_newest_within_budget():
    updates = SuffixCorpusUpdates(capacity=5, max_model_len=3, max_num_seqs=2)
    updates.append([([1, 2], _UNKEYED)])
    docs = [([3, 4, 5, 6], ("other", "adapter", "/a")), ([7], _UNKEYED)]
    updates.append(msgspec.msgpack.decode(msgspec.msgpack.encode(docs)))

    # The signed BLAKE2b namespace stays with the truncated document.
    assert updates.take() == [([4, 5, 6], -1519457104728417738), ([7], 0)]
    assert updates.take() is None


def test_suffix_corpus_pending_updates_skip_invalid_documents():
    updates = SuffixCorpusUpdates(capacity=16, max_model_len=8, max_num_seqs=5)
    updates.append(None)
    updates.append([([2, 3], (42, None, None)), ([4], ("a", "adapter", None))])
    updates.append([(ids, _UNKEYED) for ids in ([1, -1], [], [True], [2**31], [2, 3])])

    assert updates.take() == [([2, 3], 0)]
