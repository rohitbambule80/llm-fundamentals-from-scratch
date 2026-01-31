def text_to_embedding(text: str) -> list[float]:
    """
    Convert text into a simple numeric vector.

    This is NOT a real embedding model.
    It exists only to demonstrate how text
    can be represented numerically so that
    similarity math becomes possible.
    """

    if not text:
        return [0.0] * 26

    vec = [0.0] * 26
    text_lower = text.lower()

    for char in text_lower:
        if char.isalpha():
            idx = ord(char) - ord('a')
            vec[idx] += 1.0 / len(text_lower)

    return vec


if __name__ == "__main__":
    print("cat:", text_to_embedding("cat"))
    print("dog:", text_to_embedding("dog"))
    print("car:", text_to_embedding("car"))
