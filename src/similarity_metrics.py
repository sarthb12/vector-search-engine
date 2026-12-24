
import numpy as np


def _validate_vectors(vector_a, vector_b):
    #To Convert inputs to NumPy arrays and validate dimensions

    vector_a = np.asarray(vector_a, dtype=float)
    vector_b = np.asarray(vector_b, dtype=float)

    if vector_a.ndim != 1 or vector_b.ndim != 1:
        raise ValueError("Vectors must be one-dimensional")

    if vector_a.shape != vector_b.shape:
        raise ValueError("Vectors must have the same dimensions")

    return vector_a, vector_b


def euclidean_distance(vector_a, vector_b):
    # To Calculate straight line distance between two vectors.

    vector_a, vector_b = _validate_vectors(vector_a, vector_b)

    return np.sqrt(np.sum((vector_a - vector_b) ** 2))


def cosine_similarity(vector_a, vector_b):
    # To calculate cosine similarity between two vectors.

    vector_a, vector_b = _validate_vectors(vector_a, vector_b)

    magnitude_a = np.sqrt(np.sum(vector_a ** 2))
    magnitude_b = np.sqrt(np.sum(vector_b ** 2))

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors")

    dot_product = np.sum(vector_a * vector_b)

    return dot_product / (magnitude_a * magnitude_b)


def dot_product(vector_a, vector_b):
    # To calculate the dot product of two vectors.

    vector_a, vector_b = _validate_vectors(vector_a, vector_b)

    return np.sum(vector_a * vector_b)
