import random
import math


def sample_next_token(
    token_probs: dict[str, float],
    temperature: float = 1.0,
    top_p: float = 1.0
) -> str:
    """
    Sample a token using temperature scaling and nucleus (top-p) sampling.

    NOTE: This uses probabilities as pseudo-logits for illustration purposes.
    """

    if not token_probs:
        return ""

    # Step 1: Temperature scaling (illustrative)
    scaled_logits = {
        token: prob / temperature for token, prob in token_probs.items()
    }

    # Step 2: Softmax normalization
    exp_logits = {token: math.exp(logit)
                  for token, logit in scaled_logits.items()}
    total = sum(exp_logits.values())
    probabilities = {token: val / total for token, val in exp_logits.items()}

    # Step 3: Top-p (nucleus) sampling
    if top_p < 1.0:
        sorted_tokens = sorted(probabilities.items(),
                               key=lambda x: x[1], reverse=True)
        cumulative = 0.0
        nucleus = []

        for token, prob in sorted_tokens:
            nucleus.append((token, prob))
            cumulative += prob
            if cumulative >= top_p:
                break

        nucleus_total = sum(prob for _, prob in nucleus)
        probabilities = {token: prob /
                         nucleus_total for token, prob in nucleus}

    # Step 4: Sample
    return random.choices(
        list(probabilities.keys()),
        weights=list(probabilities.values()),
        k=1
    )[0]


if __name__ == "__main__":
    probs = {
        "nice": 0.30,
        "great": 0.25,
        "sunny": 0.20,
        "good": 0.15,
        "bad": 0.05,
        "rainy": 0.03,
        ".": 0.02
    }

    for t in [0.2, 0.7, 1.5]:
        print(f"\nTemperature={t}")
        for _ in range(5):
            token = sample_next_token(probs, temperature=t, top_p=0.9)
            print(token)
