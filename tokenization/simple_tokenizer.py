import re


def simple_tokenize(text: str, lowercase: bool = True) -> list[str]:
    """
    A very naive tokenizer that splits text into tokens.

    This is NOT how real LLM tokenizers work.
    It exists to illustrate why token counts,
    punctuation, and normalization matter.
    """

    if lowercase:
        text = text.lower()

    # Split words and keep punctuation as separate tokens
    tokens = re.findall(r"\w+|[^\w\s]", text)

    return tokens


if __name__ == "__main__":
    sample_text = "Hello, world! LLMs don't see words like humans."
    tokens = simple_tokenize(sample_text)

    print(tokens)
    print(f"Token count: {len(tokens)}")
