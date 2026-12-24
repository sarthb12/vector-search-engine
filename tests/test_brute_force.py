import numpy as np
import pytest

from src.vector_store import VectorStore
from src.brute_force import BruteForceIndex ,top_k


def test_top_k_higher_is_better():
    scores = np.array([0.91, 0.45, 0.99, 0.72, 0.83])

    indices, best_scores = top_k(scores, 2, True)

    assert best_scores.tolist() == [0.99, 0.91]
    assert indices.tolist() == [2, 0]


def test_top_k_lower_is_better():
    scores = np.array([5.0, 2.0, 8.0, 1.0, 4.0])

    indices, best_scores = top_k(scores, 2, False)

    assert best_scores.tolist() == [1.0, 2.0]
    assert indices.tolist() == [3, 1]


def test_top_k_greater_than_available_results():
    scores = np.array([0.8, 0.9])

    indices, best_scores = top_k(scores, 5, True)

    assert len(indices) == 2
    assert best_scores.tolist() == [0.9, 0.8]


def test_top_k_empty_scores():
    scores = np.array([])

    indices, best_scores = top_k(scores, 3, True)

    assert len(indices) == 0
    assert len(best_scores) == 0


def test_top_k_invalid_k():
    scores = np.array([0.5, 0.8])

    with pytest.raises(ValueError):
        top_k(scores, 0, True)


# BruteForceIndex Tests

def test_brute_force_index_build():
    store = VectorStore(dimension=2)

    store.add_vector("A", [1, 2])
    store.add_vector("B", [3, 4])

    index = BruteForceIndex(store)
    index.build()

    assert len(index.ids) == 2
    assert index.matrix.shape == (2, 2)
    assert index.ids == ["A", "B"]


def test_cosine_search():
    store = VectorStore(dimension=2)

    store.add_vector("A", [1, 0])
    store.add_vector("B", [0.8, 0.2])
    store.add_vector("C", [0, 1])
    store.add_vector("D", [-1, 0])

    index = BruteForceIndex(store, metric="cosine")
    index.build()

    results = index.search([1, 0], k=2)

    assert len(results) == 2
    assert results[0]["id"] == "A"
    assert results[1]["id"] == "B"


def test_euclidean_search():
    store = VectorStore(dimension=2)

    store.add_vector("A", [1, 0])
    store.add_vector("B", [2, 0])
    store.add_vector("C", [0, 3])

    index = BruteForceIndex(store, metric="euclidean")
    index.build()

    results = index.search([0, 0], k=2)

    assert len(results) == 2
    assert results[0]["id"] == "A"
    assert results[1]["id"] == "B"


def test_dot_product_search():
    store = VectorStore(dimension=2)

    store.add_vector("A", [3, 0])
    store.add_vector("B", [2, 2])
    store.add_vector("C", [1, 0])

    index = BruteForceIndex(store, metric="dot")
    index.build()

    results = index.search([1, 0], k=2)

    assert len(results) == 2
    assert results[0]["id"] == "A"
    assert results[1]["id"] == "B"


def test_search_returns_only_requested_top_k():
    store = VectorStore(dimension=2)

    store.add_vector("A", [1, 0])
    store.add_vector("B", [2, 0])
    store.add_vector("C", [3, 0])

    index = BruteForceIndex(store, metric="euclidean")
    index.build()

    results = index.search([0, 0], k=1)

    assert len(results) == 1
    assert results[0]["id"] == "A"


def test_search_empty_store():
    store = VectorStore(dimension=2)

    index = BruteForceIndex(store)
    index.build()

    results = index.search([1, 2], k=5)

    assert results == []


def test_search_before_build():
    store = VectorStore(dimension=2)

    store.add_vector("A", [1, 2])

    index = BruteForceIndex(store)

    with pytest.raises(RuntimeError):
        index.search([1, 2])


def test_search_invalid_query_dimension():
    store = VectorStore(dimension=2)

    store.add_vector("A", [1, 2])

    index = BruteForceIndex(store)
    index.build()

    with pytest.raises(ValueError):
        index.search([1, 2, 3])


