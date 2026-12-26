# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from vllm.logprobs import (
    FlatLogprobs,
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
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest
from vllm.v1.outputs import LogprobsLists, LogprobsTensors

NONES = itertools.repeat(None)


class SingleTokenDecodeCache:
    """Caches strings by token ID.

    When a UTF-8 character takes more than one token, decoding a piece by
    itself gives `U+FFFD`. `replacement_token_ids` remembers those IDs so the
    caller knows when to re-decode a row with the tokens before it.
    """

    __slots__ = ("tokenizer", "max_size", "cache", "replacement_token_ids")

    def __init__(self, tokenizer: TokenizerLike, max_size: int = 524_288) -> None:
        self.tokenizer = tokenizer
        self.max_size = max_size
        self.cache: dict[int, str] = {}
        self.replacement_token_ids: set[int] = set()

    def decode_rows(self, rows: list[list[int]]) -> tuple[list[str], bool]:
        """Return flattened strings and whether any row contains a `U+FFFD` token."""
        cache = self.cache
        replacement_ids = self.replacement_token_ids
        try:
            decoded = [cache[token_id] for row in rows for token_id in row]
        except KeyError:
            missing_ids = list(
                dict.fromkeys(
                    token_id
                    for row in rows
                    for token_id in row
                    if token_id not in cache
                )
            )
            if len(cache) + len(missing_ids) > self.max_size:
                cache.clear()
                replacement_ids.clear()
                missing_ids = list(
                    dict.fromkeys(token_id for row in rows for token_id in row)
                )

            decoded_missing = convert_ids_list_to_tokens(self.tokenizer, missing_ids)
            for token_id, token_str in zip(missing_ids, decoded_missing):
                cache[token_id] = token_str
                if token_str.endswith("\ufffd"):
                    replacement_ids.add(token_id)

            decoded = [cache[token_id] for row in rows for token_id in row]

        has_replacement = bool(replacement_ids) and any(
            not replacement_ids.isdisjoint(row) for row in rows
        )
        return decoded, has_replacement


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
    token_cache: SingleTokenDecodeCache | None = None
    # Outlives pop_sample_logprobs, which clears self.logprobs.
    _sampled_context_ids: deque[int] = field(default_factory=lambda: deque(maxlen=4))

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
    ) -> None:
        """Appends `[n, S]` engine rows, cut to the requested width, with the
        `[n]` ranks of their sampled tokens."""
        width = token_ids.shape[1] if num_logprobs == -1 else num_logprobs + 1
        token_ids, logprobs = token_ids[:, :width], logprobs[:, :width]
        is_flat = isinstance(container, FlatLogprobs)
        should_detokenize = detokenize and self.tokenizer is not None
        token_id_rows = (
            token_ids.tolist() if (should_detokenize or not is_flat) else None
        )
        decoded = (
            self._decode_rows(token_id_rows, container)
            if token_id_rows and should_detokenize
            else None
        )

        if container is self.logprobs and width > 0:
            self._sampled_context_ids.extend(
                row[0] for row in (token_id_rows or token_ids[:, :1].tolist())
            )

        if is_flat:
            py_rows = (
                (token_id_rows, logprobs.tolist())
                if token_id_rows is not None
                else None
            )
            container.append_rows(token_ids, logprobs, ranks, decoded, py_rows)
            return

        assert token_id_rows is not None
        for i, (row_ids, row_logprobs, rank) in enumerate(
            zip(token_id_rows, logprobs.tolist(), ranks.tolist())
        ):
            append_logprobs_for_next_position(
                container,
                row_ids,
                row_logprobs,
                NONES if decoded is None else decoded[i * width : (i + 1) * width],
                rank,
                num_logprobs,
            )

    def _decode_rows(
        self,
        token_id_rows: list[list[int]],
        logprobs_source: SampleLogprobs | PromptLogprobs,
    ) -> list[str]:
        """The decoded tokens of `[n, S]` rows about to be appended to
        `logprobs_source`, flattened. Rows with a byte-fallback piece are
        corrected using the tokens of the positions before them: the
        source's last positions and this batch's earlier rows."""
        assert self.tokenizer is not None
        if not (token_id_rows and (width := len(token_id_rows[0]))):
            return []

        cache = self.token_cache
        if cache is not None and cache.tokenizer is self.tokenizer:
            decoded, has_replacement = cache.decode_rows(token_id_rows)
            if not has_replacement:
                return decoded
        else:
            flat_ids = [token_id for row in token_id_rows for token_id in row]
            decoded = convert_ids_list_to_tokens(self.tokenizer, flat_ids)

        for row in sorted(
            {i // width for i, t in enumerate(decoded) if t.endswith("�")}
        ):
            in_batch = [row[0] for row in token_id_rows[max(0, row - 4) : row]]
            context = (
                self._get_sampled_context_ids(logprobs_source, 4 - len(in_batch))
                + in_batch
            )
            begin, end = row * width, (row + 1) * width
            decoded[begin:end] = self._verify_tokens(
                decoded_tokens_list=decoded[begin:end],
                tokens=token_id_rows[row],
                context_token_ids=context,
            )
        return decoded

    def pop_sample_logprobs(self, num_new_tokens: int) -> SampleLogprobs | None:
        """Pop and return the last `num_new_tokens` sample logprobs."""
        current = self.logprobs
        if current is None:
            return None

        empty: SampleLogprobs = (
            FlatLogprobs() if isinstance(current, FlatLogprobs) else []
        )
        if num_new_tokens <= 0:
            return empty

        self.logprobs = empty
        return current if len(current) <= num_new_tokens else current[-num_new_tokens:]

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
        if plp:
            self.prompt_logprobs = []
        return plp

    def pop_prompt_token_id_logprobs(self) -> np.ndarray | None:
        """Pop and return the fixed-ID prompt scores."""
        scores = self.prompt_token_id_logprobs
        self.prompt_token_id_logprobs = None
        return scores

    def _get_sampled_context_ids(
        self,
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
        if max_context <= 0:
            return []
        if logprobs_source is self.logprobs and len(self._sampled_context_ids) > len(
            logprobs_source or ()
        ):
            return list(self._sampled_context_ids)[-max_context:]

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

    def update_from_output(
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
        if output.new_prompt_logprobs_tensors is not None:
            self._update_prompt_logprobs(output.new_prompt_logprobs_tensors)
        if output.prompt_token_id_logprobs is not None:
            self.prompt_token_id_logprobs = output.prompt_token_id_logprobs.numpy()
