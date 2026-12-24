
import pytest

from src.similarity_metrics import (
    euclidean_distance,
    cosine_similarity,
    dot_product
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
