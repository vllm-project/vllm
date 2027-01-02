# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
from dataclasses import dataclass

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
    INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET,
    TokenizerLike,
    convert_ids_list_to_tokens,
    get_leading_space_marker,
)
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest
from vllm.v1.outputs import LogprobsLists, LogprobsTensors

NONES = itertools.repeat(None)
# UTF-8 is at most 4 bytes, so 4 preceding token IDs suffice as
# byte-fallback reconstruction context.
_UTF8_CONTEXT_WINDOW = 4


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
    # Last `_UTF8_CONTEXT_WINDOW` unscored prompt token IDs, used as UTF-8
    # byte-fallback context for the first scored prompt rows.
    unscored_prompt_token_ids: tuple[int, ...] = ()
    # The ids before the output text starts, all decoding to no text, or None
    # once it has started. decode() drops the leading space of the token that
    # starts the text, so that token's restored space is not in the text.
    text_start_ids: list[int] | None = None
    skip_special_tokens: bool = True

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
        unscored_prompt_token_ids: tuple[int, ...] = ()
        if num_prompt_logprobs is not None:
            prompt_logprobs = create_prompt_logprobs(sampling_params.flat_logprobs)
            # Positions up to prompt_logprob_start are not scored.
            prompt_logprob_start = sampling_params.prompt_logprob_start or 0
            for _ in range(prompt_logprob_start):
                prompt_logprobs.append(None)
            prompt_token_ids = request.prompt_token_ids
            if prompt_token_ids is not None:
                end = min(len(prompt_token_ids), prompt_logprob_start + 1)
                start = max(0, end - _UTF8_CONTEXT_WINDOW)
                unscored_prompt_token_ids = tuple(prompt_token_ids[start:end])
        text_start_ids = None
        skip = sampling_params.skip_special_tokens
        if (
            num_logprobs is not None
            and sampling_params._detokenize_logprobs
            and tokenizer is not None
            and get_leading_space_marker(tokenizer) is not None
        ):
            text_start_ids = cls._prompt_ids_without_text(
                tokenizer, request.prompt_token_ids, skip
            )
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
            unscored_prompt_token_ids=unscored_prompt_token_ids,
            text_start_ids=text_start_ids,
            skip_special_tokens=skip,
        )

    @staticmethod
    def _prompt_ids_without_text(
        tokenizer: TokenizerLike,
        prompt_token_ids: list[int] | None,
        skip_special_tokens: bool,
    ) -> list[int] | None:
        """The prompt's ids if they decode to no text, so that the output text
        starts at the first sampled token, else None."""
        # Prompt embeds have no ids, and their output text starts from scratch.
        ids = [] if prompt_token_ids is None else prompt_token_ids
        # The last few ids settle almost every prompt. Lone "▁" ids decode to
        # no text alone but to spaces together, so the whole prompt decides.
        if any(
            tokenizer.decode([token_id], skip_special_tokens=skip_special_tokens)
            for token_id in reversed(ids[-INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET:])
        ) or tokenizer.decode(ids, skip_special_tokens=skip_special_tokens):
            return None
        return list(ids)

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
        decoded = (
            self._decode_rows(token_ids, container)
            if detokenize and self.tokenizer is not None
            else None
        )
        if isinstance(container, FlatLogprobs):
            container.append_rows(token_ids, logprobs, ranks, decoded)
            return
        for i, (row_ids, row_logprobs, rank) in enumerate(
            zip(token_ids.tolist(), logprobs.tolist(), ranks.tolist())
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
        token_ids: np.ndarray,
        logprobs_source: SampleLogprobs | PromptLogprobs,
    ) -> list[str]:
        """The decoded tokens of `[n, S]` rows about to be appended to
        `logprobs_source`, flattened. Rows with a byte-fallback piece are
        corrected using the tokens of the positions before them: the
        source's last positions and this batch's earlier rows."""
        assert self.tokenizer is not None
        width = token_ids.shape[1]
        decoded = convert_ids_list_to_tokens(self.tokenizer, token_ids.ravel().tolist())
        for row in sorted(
            {i // width for i, t in enumerate(decoded) if t.endswith("�")}
        ):
            in_batch = token_ids[max(0, row - _UTF8_CONTEXT_WINDOW) : row, 0].tolist()
            unscored_prefix = (
                self.unscored_prompt_token_ids
                if logprobs_source is self.prompt_logprobs
                else ()
            )
            context = (
                self._get_sampled_context_ids(
                    logprobs_source,
                    _UTF8_CONTEXT_WINDOW - len(in_batch),
                    unscored_prefix,
                )
                + in_batch
            )
            begin, end = row * width, (row + 1) * width
            decoded[begin:end] = self._verify_tokens(
                decoded_tokens_list=decoded[begin:end],
                tokens=token_ids[row].tolist(),
                context_token_ids=context,
            )
        if self.text_start_ids is not None and logprobs_source is self.logprobs:
            self._decode_text_start(token_ids, decoded)
        return decoded

    def _decode_text_start(self, token_ids: np.ndarray, decoded: list[str]) -> None:
        """Replace each sampled token's string with the text it adds, until the
        output text starts. Every slot of the row that holds the sampled id
        changes, because the top-k can repeat it."""
        assert self.tokenizer is not None and self.text_start_ids is not None
        width = token_ids.shape[1]
        for row, row_ids in enumerate(token_ids.tolist()):
            sampled = row_ids[0]
            text = self.tokenizer.decode(
                self.text_start_ids + [sampled],
                skip_special_tokens=self.skip_special_tokens,
            )
            if not text and not decoded[row * width].isspace():
                # A skipped special token adds no text and keeps its spelling.
                # decode() drops it, so it is not kept as context either.
                continue
            # A byte-fallback piece was already corrected from its context.
            if not text.endswith("�"):
                for col, token_id in enumerate(row_ids):
                    if token_id == sampled:
                        decoded[row * width + col] = text
            if text:
                self.text_start_ids = None
                return
            # A lone "▁" adds no text either: decode() strips its space here.
            self.text_start_ids.append(sampled)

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

    @staticmethod
    def _get_sampled_context_ids(
        logprobs_source: SampleLogprobs | PromptLogprobs | None,
        max_context: int = _UTF8_CONTEXT_WINDOW,
        unscored_prefix: tuple[int, ...] = (),
    ) -> list[int]:
        """Extract recent sampled token IDs from a logprobs source.

        The sampled (or prompt) token at each position is the first
        entry, since it is always inserted first by
        append_logprobs_for_next_position.

        Args:
            logprobs_source: The logprobs container to extract from.
            max_context: Maximum number of preceding tokens to return.
                `_UTF8_CONTEXT_WINDOW` covers any UTF-8 multi-byte sequence.
            unscored_prefix: Unscored prompt token IDs right-aligned to the
                leading `None` entries in `prompt_logprobs`.

        Returns:
            List of sampled token IDs, oldest first, most recent last.

        """
        if not logprobs_source or max_context <= 0:
            return []

        n = len(logprobs_source)
        start = max(0, n - max_context)

        if isinstance(logprobs_source, FlatLogprobs):
            scored = logprobs_source.first_token_ids(start, n)
            none_count = n - start - len(scored)
        else:
            scored = []
            none_count = 0
            for i in range(start, n):
                entry = logprobs_source[i]
                if entry is not None:
                    scored.append(next(iter(entry)))
                else:
                    none_count += 1
        prefix = list(unscored_prefix[-none_count:]) if none_count else []
        return prefix + scored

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

        max_ctx = min(len(context_token_ids), _UTF8_CONTEXT_WINDOW)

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
