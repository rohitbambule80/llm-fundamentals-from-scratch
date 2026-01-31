from tokenization.simple_tokenizer import simple_tokenize


def apply_context_window(text: str, max_tokens: int) -> list[str]:
    """
    Simulate an LLM context window by keeping only the last max_tokens tokens.
    Models drop oldest context when limit exceeded.
    """
    tokens = simple_tokenize(text)
    return tokens[-max_tokens:]  # Keep only last N tokens


if __name__ == "__main__":
    long_text = (
        "User says hello. "
        "Assistant responds politely. "
        "User asks a complex question about AI. "
        "Assistant explains in detail. "
        "User asks a follow-up question."
    )

    tokens = simple_tokenize(long_text)
    truncated = apply_context_window(long_text, max_tokens=10)

    print("All tokens:", tokens)
    print("Context window (last 10):", truncated)
    print(f"Dropped {len(tokens) - len(truncated)} tokens from start")
