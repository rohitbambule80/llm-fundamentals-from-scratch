from embeddings.embedding_math import text_to_embedding
import math


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.
    Formula: dot(a,b) / (||a|| * ||b||)
    Returns value between -1 (opposite) and 1 (identical).
    """
    # Dot product
    dot_product = sum(x * y for x, y in zip(a, b))

    # Magnitudes
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot_product / (mag_a * mag_b)


if __name__ == "__main__":
    words = ["cat", "dog", "car", "kitten"]

    embeddings = {w: text_to_embedding(w) for w in words}

    base = "cat"
    similarities = []
    for w in words:
        score = cosine_similarity(embeddings[base], embeddings[w])
        similarities.append((w, score))
        print(f"{base} vs {w}: {score:.3f}")

    # Show ranked results (semantic search preview)
    print("\nTop matches for 'cat':")
    similarities.sort(key=lambda x: x[1], reverse=True)
    for word, score in similarities:
        print(f"  {word}: {score:.3f}")
