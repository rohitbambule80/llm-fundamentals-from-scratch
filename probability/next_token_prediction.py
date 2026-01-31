def next_token_probabilities(context: list[str]) -> dict[str, float]:
    """
    Return fake probabilities for next token prediction.
    Used to illustrate probabilistic generation.
    """
    last_word = context[-1].lower()

    # Simple heuristic based on last word
    if 'weather' in last_word or 'is' in last_word:
        return {
            'nice': 0.30,
            'great': 0.25,
            'sunny': 0.20,
            'good': 0.15,
            'bad': 0.05,
            'rainy': 0.03,
            '.': 0.02
        }
    else:
        # Generic fallback
        return {
            'the': 0.40,
            'a': 0.25,
            'and': 0.15,
            '.': 0.10,
            'to': 0.10
        }


if __name__ == "__main__":
    context = ["The", "weather", "is"]
    probs = next_token_probabilities(context)

    print("Context:", " ".join(context))
    print("Next token probabilities:")
    for token, p in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        print(f"  {token}: {p:.3f}")
