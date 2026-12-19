# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import itertools
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass

import numpy as np

from vllm.logprobs import (
    FlatLogprobs,
    Logprob,
    PromptLogprobs,
    SampleLogprobs,
    append_logprobs_for_next_position,
    create_prompt_logprobs,
    create_sample_logprobs,
)
from vllm.tokenizers.detokenizer_utils import (
    TokenizerLike,
    convert_ids_list_to_tokens,
)
from vllm.utils.gc_utils import gc_untrack
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest
from vllm.v1.outputs import LogprobsLists, LogprobsTensors

NONES = itertools.repeat(None)
DEDUP_TOKEN_IDS_MIN_ELEMENTS = 256
DEFER_PROMPT_LOGPROBS_MIN_ELEMENTS = 16_384
PROMPT_LOGPROBS_CHUNK_ELEMENTS = 2_048


def _logprobs_width(tensor_width: int, num_logprobs: int) -> int:
    return tensor_width if num_logprobs == -1 else min(tensor_width, num_logprobs + 1)


def _append_untracked_position(
    container: list[dict[int, Logprob] | None] | list[dict[int, Logprob]],
    row_ids: list[int],
    row_logprobs: list[float],
    decoded_tokens: Iterable[str | None],
    rank: int,
    num_logprobs: int,
) -> None:
    if num_logprobs == -1:
        num_logprobs = len(row_logprobs)
    ranks = itertools.chain((rank,), range(1, num_logprobs + 1))
    pos = {
        token_id: gc_untrack(Logprob(logprob=logprob, rank=r, decoded_token=token))
        for token_id, logprob, r, token in zip(
            row_ids, row_logprobs, ranks, decoded_tokens
        )
    }
    container.append(gc_untrack(pos))


@dataclass(slots=True)
class LogprobsProcessor:
    # Tokenizer for this request,
    # None if detokenization is disabled.
    tokenizer: TokenizerLike | None

    # Logprobs for this request
    logprobs: SampleLogprobs | None
    prompt_logprobs: PromptLogprobs | None
    cumulative_logprob: float | None
    num_logprobs: int | None
    num_prompt_logprobs: int | None
    # [num_scored_rows, num_token_ids], set once on the final prefill chunk.
    prompt_token_id_logprobs: np.ndarray | None = None
    # False keeps sample logprobs without decoded token strings.
    detokenize_sample_logprobs: bool = True
    # Deferred large prompt_logprobs tensors materialized cooperatively by
    # RequestOutputCollector.get().
    _pending_prompt_logprobs: list[LogprobsTensors] | None = None
    _prompt_logprobs_deferred: bool = False

    @classmethod
    def from_new_request(
        cls,
        tokenizer: TokenizerLike | None,
        request: EngineCoreRequest,
    ) -> "LogprobsProcessor":
        sampling_params = request.sampling_params
        assert sampling_params is not None
        num_logprobs = sampling_params.num_logprobs
        num_prompt_logprobs = sampling_params.prompt_logprobs
        prompt_logprobs = None
        if num_prompt_logprobs is not None:
            prompt_logprobs = create_prompt_logprobs(sampling_params.flat_logprobs)
            # Positions up to prompt_logprob_start are not scored.
            for _ in range(sampling_params.prompt_logprob_start or 0):
                prompt_logprobs.append(None)
        return cls(
            tokenizer=tokenizer,
            cumulative_logprob=(None if num_logprobs is None else 0.0),
            logprobs=(
                None
                if num_logprobs is None
                else create_sample_logprobs(sampling_params.flat_logprobs)
            ),
            prompt_logprobs=prompt_logprobs,
            num_prompt_logprobs=num_prompt_logprobs,
            num_logprobs=num_logprobs,
            detokenize_sample_logprobs=sampling_params._detokenize_logprobs,
        )

    def _update_sample_logprobs(self, logprobs_lists: LogprobsLists) -> None:
        """Update with sample logprobs from EngineCore.

        Outer lists are only of len > 1 if EngineCore made
        >1 tokens in prior step (e.g. in spec decoding).

        Args:
          logprobs_lists: the lists of logprob tokens, logprobs, and ranks.

        """
        assert self.num_logprobs is not None
        assert self.logprobs is not None
        assert self.cumulative_logprob is not None

        token_ids, logprobs, ranks, _ = logprobs_lists
        # Sampler puts the sampled logprob in first.
        for sampled_token_logprob in logprobs[:, 0].tolist():
            self.cumulative_logprob += sampled_token_logprob
        self._append_rows(
            self.logprobs,
            self.num_logprobs,
            token_ids,
            logprobs,
            ranks,
            self.detokenize_sample_logprobs,
        )

    def _update_prompt_logprobs(
        self,
        prompt_logprobs_tensors: LogprobsTensors,
    ) -> None:
        """Update with prompt logprobs from EngineCore.

        Args:
          prompt_logprobs_tensors: tuple containing the prompt logprobs
                                   tensors.

        """
        # Prompt logprobs are enabled.
        assert self.num_prompt_logprobs is not None
        assert self.prompt_logprobs is not None

        token_ids, logprobs, ranks, *_ = prompt_logprobs_tensors
        self._append_rows(
            self.prompt_logprobs,
            self.num_prompt_logprobs,
            token_ids.numpy(),
            logprobs.numpy(),
            ranks.numpy(),
            detokenize=True,
        )

    def _append_rows(
        self,
        container: SampleLogprobs | PromptLogprobs,
        num_logprobs: int,
        token_ids: np.ndarray,
        logprobs: np.ndarray,
        ranks: np.ndarray,
        detokenize: bool,
        token_cache: dict[int, str] | None = None,
        replacement_ids: set[int] | None = None,
        *,
        untrack_objects: bool = False,
    ) -> None:
        """Appends `[n, S]` engine rows, cut to the requested width, with the
        `[n]` ranks of their sampled tokens."""
        width = _logprobs_width(token_ids.shape[1], num_logprobs)
        token_ids, logprobs = token_ids[:, :width], logprobs[:, :width]
        decoded = (
            self._decode_rows(
                token_ids,
                container,
                token_cache=token_cache,
                replacement_ids=replacement_ids,
            )
            if detokenize and self.tokenizer is not None
            else None
        )
        if isinstance(container, FlatLogprobs):
            container.append_rows(token_ids, logprobs, ranks, decoded)
            return
        append_fn = (
            _append_untracked_position
            if untrack_objects
            else append_logprobs_for_next_position
        )
        for i, (row_ids, row_logprobs, rank) in enumerate(
            zip(token_ids.tolist(), logprobs.tolist(), ranks.tolist())
        ):
            append_fn(
                container,
                row_ids,
                row_logprobs,
                NONES if decoded is None else decoded[i * width : (i + 1) * width],
                rank,
                num_logprobs,
            )

    def _fill_token_cache(
        self,
        unique_ids: Iterable[int],
        token_cache: dict[int, str],
        replacement_ids: set[int] | None,
    ) -> None:
        assert self.tokenizer is not None
        missing = [tid for tid in unique_ids if tid not in token_cache]
        if missing:
            for tid, tok in zip(
                missing, convert_ids_list_to_tokens(self.tokenizer, missing)
            ):
                token_cache[tid] = tok
                if replacement_ids is not None and tok.endswith("\ufffd"):
                    replacement_ids.add(tid)

    def _decode_rows(
        self,
        token_ids: np.ndarray,
        logprobs_source: SampleLogprobs | PromptLogprobs,
        token_cache: dict[int, str] | None = None,
        replacement_ids: set[int] | None = None,
    ) -> list[str]:
        """The decoded tokens of `[n, S]` rows about to be appended to
        `logprobs_source`, flattened. Rows with a byte-fallback piece are
        corrected using the tokens of the positions before them: the
        source's last positions and this batch's earlier rows."""
        assert self.tokenizer is not None
        width = token_ids.shape[1]
        flat_ids = token_ids.ravel().tolist()
        if token_cache is not None or len(flat_ids) > DEDUP_TOKEN_IDS_MIN_ELEMENTS:
            if token_cache is None:
                token_cache = {}
                replacement_ids = set()
            chunk_unique = dict.fromkeys(flat_ids)
            self._fill_token_cache(chunk_unique, token_cache, replacement_ids)
            decoded = [token_cache[tid] for tid in flat_ids]
            if replacement_ids is not None and replacement_ids.isdisjoint(chunk_unique):
                return decoded
        else:
            decoded = convert_ids_list_to_tokens(self.tokenizer, flat_ids)
        for row in sorted(
            {i // width for i, t in enumerate(decoded) if t.endswith("�")}
        ):
            in_batch = token_ids[max(0, row - 4) : row, 0].tolist()
            context = (
                self._get_sampled_context_ids(logprobs_source, 4 - len(in_batch))
                + in_batch
            )
            begin, end = row * width, (row + 1) * width
            decoded[begin:end] = self._verify_tokens(
                decoded_tokens_list=decoded[begin:end],
                tokens=token_ids[row].tolist(),
                context_token_ids=context,
            )
        return decoded

    def pop_prompt_logprobs(self) -> PromptLogprobs | None:
        """Pop and return all request prompt logprobs.

        The logprobs processor aggregates prompt chunk logprobs
        over one or more prefill chunks. This method returns
        all prompt logprobs at once and then forgets them.
        Ensures correct RequestOutputKind.DELTA semantics
        wherein all prompt logprobs are returned at once at
        the end of prefill.

        Returns:
          None if prompt logprobs are disabled for this request.
          List of all prompt logprobs, otherwise.

        """
        plp = self.prompt_logprobs
        if plp or self._pending_prompt_logprobs:
            self.prompt_logprobs = (
                FlatLogprobs() if isinstance(plp, FlatLogprobs) else []
            )
        self._prompt_logprobs_deferred = False
        return plp

    def take_pending_prompt_logprobs(
        self,
        container: PromptLogprobs | None,
    ) -> Callable[[], Awaitable[None]] | None:
        """Take deferred prompt_logprobs tensors and return an async
        materializer that appends them to `container` cooperatively."""
        pending = self._pending_prompt_logprobs
        if not pending:
            return None
        self._pending_prompt_logprobs = None
        if container is None:
            return None

        pending.reverse()

        async def _materialize() -> None:
            assert self.num_prompt_logprobs is not None
            token_cache: dict[int, str] | None = (
                {} if self.tokenizer is not None else None
            )
            replacement_ids: set[int] | None = (
                set() if token_cache is not None else None
            )
            yielded = False

            async def _yield() -> None:
                nonlocal yielded
                if yielded:
                    await asyncio.sleep(0)
                yielded = True

            while pending:
                token_ids, logprobs, ranks, *_ = pending.pop()
                width = _logprobs_width(token_ids.shape[1], self.num_prompt_logprobs)
                token_ids_np = token_ids.numpy()[:, :width]
                logprobs_np = logprobs.numpy()[:, :width]
                ranks_np = ranks.numpy()
                chunk = PROMPT_LOGPROBS_CHUNK_ELEMENTS

                if width > chunk:
                    await self._materialize_wide_rows(
                        container,
                        token_ids_np,
                        logprobs_np,
                        ranks_np,
                        width,
                        chunk,
                        token_cache,
                        replacement_ids,
                        _yield,
                    )
                else:
                    chunk_rows = max(1, chunk // max(width, 1))
                    for start in range(0, token_ids_np.shape[0], chunk_rows):
                        await _yield()
                        end = start + chunk_rows
                        self._append_rows(
                            container,
                            self.num_prompt_logprobs,
                            token_ids_np[start:end],
                            logprobs_np[start:end],
                            ranks_np[start:end],
                            detokenize=True,
                            token_cache=token_cache,
                            replacement_ids=replacement_ids,
                            untrack_objects=True,
                        )

        return _materialize

    async def _materialize_wide_rows(
        self,
        container: PromptLogprobs,
        token_ids_np: np.ndarray,
        logprobs_np: np.ndarray,
        ranks_np: np.ndarray,
        width: int,
        chunk: int,
        token_cache: dict[int, str] | None,
        replacement_ids: set[int] | None,
        yield_fn: Callable[[], Awaitable[None]],
    ) -> None:
        is_flat = isinstance(container, FlatLogprobs)
        for row in range(token_ids_np.shape[0]):
            row_tids = token_ids_np[row]
            row_lps = logprobs_np[row]
            row_rank = int(ranks_np[row])
            context: list[int] | None = None

            def _decode_slice(sub_ids: list[int]) -> list[str]:
                nonlocal context
                assert token_cache is not None
                sub_unique = dict.fromkeys(sub_ids)
                self._fill_token_cache(sub_unique, token_cache, replacement_ids)
                decoded = [token_cache[tid] for tid in sub_ids]
                if replacement_ids and not replacement_ids.isdisjoint(sub_unique):
                    if context is None:
                        context = self._get_sampled_context_ids(container, 4)
                    decoded = self._verify_tokens(decoded, sub_ids, context)
                return decoded

            if is_flat:
                if token_cache is None:
                    await yield_fn()
                    row_decoded: list[str] | None = None
                else:
                    row_decoded = []
                    for col_start in range(0, width, chunk):
                        await yield_fn()
                        col_end = min(col_start + chunk, width)
                        row_decoded.extend(
                            _decode_slice(row_tids[col_start:col_end].tolist())
                        )
                assert isinstance(container, FlatLogprobs)
                container.append_rows(
                    token_ids_np[row : row + 1],
                    logprobs_np[row : row + 1],
                    ranks_np[row : row + 1],
                    row_decoded,
                )
            else:
                pos: dict[int, Logprob] = {}
                for col_start in range(0, width, chunk):
                    await yield_fn()
                    col_end = min(col_start + chunk, width)
                    sub_ids = row_tids[col_start:col_end].tolist()
                    sub_lps = row_lps[col_start:col_end].tolist()
                    sub_decoded: Iterable[str | None] = (
                        _decode_slice(sub_ids) if token_cache is not None else NONES
                    )
                    ranks_iter: Iterable[int] = (
                        itertools.chain((row_rank,), range(1, col_end))
                        if col_start == 0
                        else range(col_start, col_end)
                    )
                    for tid, lp, r, tok in zip(
                        sub_ids, sub_lps, ranks_iter, sub_decoded
                    ):
                        pos[tid] = gc_untrack(
                            Logprob(logprob=lp, rank=r, decoded_token=tok)
                        )
                assert isinstance(container, list)
                container.append(gc_untrack(pos))

    def pop_prompt_token_id_logprobs(self) -> np.ndarray | None:
        """Pop and return the fixed-ID prompt scores."""
        scores = self.prompt_token_id_logprobs
        self.prompt_token_id_logprobs = None
        return scores

    @staticmethod
    def _get_sampled_context_ids(
        logprobs_source: SampleLogprobs | PromptLogprobs | None,
        max_context: int = 4,
    ) -> list[int]:
        """Extract recent sampled token IDs from a logprobs source.

        The sampled (or prompt) token at each position is the first
        entry, since it is always inserted first by
        append_logprobs_for_next_position.

        Args:
            logprobs_source: The logprobs container to extract from.
            max_context: Maximum number of preceding tokens to return.
                4 is sufficient for any UTF-8 multi-byte sequence.

        Returns:
            List of sampled token IDs, oldest first, most recent last.

        """
        if not logprobs_source:
            return []

        n = len(logprobs_source)
        start = max(0, n - max_context)

        # Efficient path for FlatLogprobs: access token_ids directly.
        if isinstance(logprobs_source, FlatLogprobs):
            return logprobs_source.first_token_ids(start, n)

        # list[dict] path
        result: list[int] = []
        for i in range(start, n):
            entry = logprobs_source[i]
            if entry is not None:
                result.append(next(iter(entry)))
        return result

    def _correct_decoded_token(
        self, token_id: int, context_token_ids: list[int]
    ) -> str:
        """Correct a decoded token that contains the replacement character.

        When byte-fallback tokenization splits multi-byte UTF-8
        characters across tokens, individual token decoding produces
        the replacement character U+FFFD. This method uses preceding
        sampled tokens as context to reconstruct the correct text.

        Args:
            token_id: The single token ID to correct.
            context_token_ids: Preceding sampled token IDs in sequential
                order (oldest first). These are the actual tokens in
                the generated sequence, NOT top-k alternatives.

        Returns:
            The corrected decoded string, or empty string if the byte
            sequence is genuinely incomplete at this point.

        """
        assert self.tokenizer is not None

        max_ctx = min(len(context_token_ids), 4)

        for num_ctx in range(1, max_ctx + 1):
            context = context_token_ids[-num_ctx:]
            full_decoded = self.tokenizer.decode(context + [token_id])

            if full_decoded.endswith("�"):
                continue

            # Find the boundary between "clean" context tokens and
            # byte-fallback tokens that are part of the same incomplete
            # sequence. Byte-fallback context tokens returned "" when
            # they were processed, so their text must be attributed to
            # this completing token.
            clean_end = len(context)
            for j in range(len(context) - 1, -1, -1):
                if self.tokenizer.decode([context[j]]).endswith("�"):
                    clean_end = j
                else:
                    break

            # Decode only the clean (non-byte-fallback) prefix.
            if clean_end > 0:
                clean_prefix = self.tokenizer.decode(context[:clean_end])
            else:
                clean_prefix = ""

            if full_decoded.startswith(clean_prefix):
                return full_decoded[len(clean_prefix) :]

            # Tokenizer normalization may cause prefix mismatch.
            # Find the longest common prefix between them.
            common_len = 0
            for a, b in zip(clean_prefix, full_decoded):
                if a != b:
                    break
                common_len += 1
            return full_decoded[common_len:]

        return ""

    def _verify_tokens(
        self,
        decoded_tokens_list: list[str],
        tokens: list[int],
        context_token_ids: list[int] | None = None,
    ) -> list[str]:
        """Verify and correct decoded tokens with replacement characters.

        Args:
            decoded_tokens_list: Decoded token strings to verify.
            tokens: Token IDs corresponding to decoded_tokens_list.
                These are alternatives at the SAME position (e.g.
                [sampled, top1, top2]), NOT sequential tokens.
            context_token_ids: Preceding sampled token IDs providing
                sequential context. If None, extracted from
                self.logprobs.

        """
        if context_token_ids is None:
            context_token_ids = self._get_sampled_context_ids(self.logprobs)

        corrected_decoded_token_map = dict()
        for idx, text in enumerate(decoded_tokens_list):
            if text.endswith("�"):
                # Replacement char at the end means a potential
                # unfinished byte sequence from byte-fallback
                # tokenization. Correct each token independently
                # using only the sequential context.
                corrected_decoded_token_map[idx] = self._correct_decoded_token(
                    tokens[idx], context_token_ids
                )

        for idx, text in corrected_decoded_token_map.items():
            decoded_tokens_list[idx] = text

        return decoded_tokens_list

    def update_sample_from_output(
        self,
        output: EngineCoreOutput,
        packed_logprobs: LogprobsLists | None = None,
        output_idx: int = 0,
    ) -> None:
        if packed_logprobs is not None and self.num_logprobs is not None:
            sample_logprobs = packed_logprobs.slice_request(output_idx)
            num_tokens = len(output.new_token_ids)
            if len(sample_logprobs.logprobs) > num_tokens:
                # Drop the rows of tokens trimmed at a stop string.
                sample_logprobs = sample_logprobs.slice_request(0, num_tokens)
            self._update_sample_logprobs(sample_logprobs)

    def update_prompt_logprobs(
        self,
        tensors: LogprobsTensors,
        *,
        defer_prompt_logprobs: bool = False,
    ) -> None:
        assert self.num_prompt_logprobs is not None
        rows, cols = tensors.logprob_token_ids.shape
        num_elements = rows * _logprobs_width(cols, self.num_prompt_logprobs)
        if defer_prompt_logprobs and (
            self._prompt_logprobs_deferred
            or self._pending_prompt_logprobs
            or num_elements >= DEFER_PROMPT_LOGPROBS_MIN_ELEMENTS
        ):
            if self._pending_prompt_logprobs is None:
                self._pending_prompt_logprobs = []
            self._pending_prompt_logprobs.append(tensors)
            self._prompt_logprobs_deferred = True
        else:
            self._update_prompt_logprobs(tensors)

    def update_prompt_from_output(
        self,
        output: EngineCoreOutput,
        *,
        defer_prompt_logprobs: bool = False,
    ) -> None:
        if output.new_prompt_logprobs_tensors is not None:
            self.update_prompt_logprobs(
                output.new_prompt_logprobs_tensors,
                defer_prompt_logprobs=defer_prompt_logprobs,
            )
        if output.prompt_token_id_logprobs is not None:
            self.prompt_token_id_logprobs = output.prompt_token_id_logprobs.numpy()

    def update_from_output(
        self,
        output: EngineCoreOutput,
        packed_logprobs: LogprobsLists | None = None,
        output_idx: int = 0,
        *,
        defer_prompt_logprobs: bool = False,
    ) -> None:
        self.update_sample_from_output(output, packed_logprobs, output_idx)
        self.update_prompt_from_output(
            output, defer_prompt_logprobs=defer_prompt_logprobs
        )
