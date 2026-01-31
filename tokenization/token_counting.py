from tokenization.simple_tokenizer import simple_tokenize


def estimate_token_cost(text: str, cost_per_1k_tokens: float) -> float:
    """
    Estimate the cost of a prompt based on token count.
    """

    if cost_per_1k_tokens < 0:
        raise ValueError("Cost per 1k tokens must be non-negative")

    tokens = simple_tokenize(text)
    token_count = len(tokens)

    return (token_count / 1000) * cost_per_1k_tokens


if __name__ == "__main__":
    text = "Explain how large language models work in simple terms."
    cost = estimate_token_cost(text, cost_per_1k_tokens=0.002)

    print(f"Text: {text}")
    print(f"Characters: {len(text)}")
    print(f"Tokens: {len(simple_tokenize(text))}")
    print(f"Estimated cost: ${cost:.6f}")
