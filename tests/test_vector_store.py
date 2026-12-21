import pytest
from src.vector_store import VectorStore


def test_add_and_get_vector():
    store = VectorStore(3)
    store.add_vector(101, [1, 2, 3])

    result = store.get_vector(101)

    assert result.tolist() == [1.0, 2.0, 3.0]


def test_duplicate_id():
    store = VectorStore(3)
    store.add_vector(101, [1, 2, 3])

    with pytest.raises(ValueError):
        store.add_vector(101, [4, 5, 6])


def test_dimension_mismatch():
    store = VectorStore(3)

    with pytest.raises(ValueError):
        store.add_vector(101, [1, 2])


def test_delete_vector():
    store = VectorStore(3)
    store.add_vector(101, [1, 2, 3])
    store.delete_vector(101)

    with pytest.raises(KeyError):
        store.get_vector(101)

def test_invalid_dimension():
    with pytest.raises(ValueError):
        VectorStore(0)

    with pytest.raises(ValueError):
        VectorStore(-3)


def test_missing_vector():
    store = VectorStore(3)

    with pytest.raises(KeyError):
        store.get_vector(999)

    with pytest.raises(KeyError):
        store.delete_vector(999)