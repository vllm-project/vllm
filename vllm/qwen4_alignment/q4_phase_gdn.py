from .state import scheduler_spans as scheduler_spans


def prefix_length(prompt_tokens):
    # Leave the final prompt row on the recurrent path, including one-row prompts.
    return max(0, (prompt_tokens - 1) // 32 * 32)
