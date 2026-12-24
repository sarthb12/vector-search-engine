import numpy as np
import pytest

from src.similarity_metrics import (
    euclidean_distance,
    cosine_similarity,
    dot_product,
    euclidean_distances,
    cosine_similarities,
    dot_products
)


def test_euclidean_distance():
    result = euclidean_distance([1, 2, 3], [1, 2, 4])
    assert result == pytest.approx(1.0)


def test_cosine_similarity():
    result = cosine_similarity([1, 2, 3], [1, 2, 4])
    assert result == pytest.approx(0.99146, abs=0.0001)


def test_dot_product():
    result = dot_product([1, 2, 3], [1, 2, 4])
    assert result == 17


def test_different_dimensions():
    with pytest.raises(ValueError):
        euclidean_distance([1, 2], [1, 2, 3])

    with pytest.raises(ValueError):
        cosine_similarity([1, 2], [1, 2, 3])

    with pytest.raises(ValueError):
        dot_product([1, 2], [1, 2, 3])


def test_cosine_zero_vector():
    with pytest.raises(ValueError):
        cosine_similarity([0, 0, 0], [1, 2, 3])


def test_multidimensional_input():
    with pytest.raises(ValueError):
        euclidean_distance([[1, 2]], [[3, 4]])

def test_euclidean_distances():
    query = np.array([1, 2])
    matrix = np.array([
        [1, 2],
        [4, 6],
        [2, 2]
    ])

    result = euclidean_distances(query, matrix)

    assert np.allclose(result, [0, 5, 1])


def test_cosine_similarities():
    query = np.array([1, 0])
    matrix = np.array([
        [1, 0],
        [0, 1],
        [-1, 0]
    ])

    result = cosine_similarities(query, matrix)

    assert np.allclose(result, [1, 0, -1])


def test_dot_products():
    query = np.array([1, 2])
    matrix = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ])

    result = dot_products(query, matrix)

    assert np.allclose(result, [5, 11, 17])