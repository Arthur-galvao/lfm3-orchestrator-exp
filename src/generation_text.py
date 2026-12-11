"""Reconstruct a prefilled thinking tag when scoring generated continuations."""


def restore_prefilled_think(prompt_text: str, generated_text: str) -> str:
    """Include the open tag only when it is actually part of the prompt.

    This also preserves an unclosed thinking block, so the parser rejects a
    truncated continuation rather than interpreting its contents as an answer.
    """
    if prompt_text.rstrip().lower().endswith("<think>"):
        return "<think>" + generated_text
    return generated_text
