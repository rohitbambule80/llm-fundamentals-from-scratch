from tokenization.simple_tokenizer import simple_tokenize
from context_window.context_simulation import apply_context_window


def summarize_context(tokens: list[str], max_tokens: int) -> list[str]:
    """
    Very naive summarization:
    preserve critical early context and recent conversation.
    """

    if len(tokens) <= max_tokens:
        return tokens

    start_tokens = min(3, max_tokens)
    end_tokens = max_tokens - start_tokens

    summary = tokens[:start_tokens] + tokens[-end_tokens:]
    return summary


if __name__ == "__main__":
    conversation = (
        "System: You are a healthcare intake assistant. "
        "User: My name is John and I am 65 years old. "
        "Assistant: Thanks John. "
        "User: I have chest pain and shortness of breath. "
        "Assistant: That sounds serious. "
        "User: What should I do?"
    )

    tokens = simple_tokenize(conversation)

    print("Original tokens:", tokens)

    truncated = apply_context_window(conversation, max_tokens=15)
    print("\nTruncated tokens:", truncated)

    summarized = summarize_context(tokens, max_tokens=15)
    print("\nSummarized tokens:", summarized)
