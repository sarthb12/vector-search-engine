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

def test_bulk_insertion_atomicity():
    store = VectorStore(3)

    batch = {
        101: [1, 2, 3],
        102: [4, 5, 6],
        103: [7, 8]      
    }

    with pytest.raises(ValueError):
        store.add_vectors(batch)

    # Nothing should have been inserted
    assert len(store.vectors) == 0

def test_bulk_insertion_duplicate_id_atomicity():
    store = VectorStore(3)
    store.add_vector(101, [1, 2, 3])

    batch = {
        102: [4, 5, 6],
        101: [7, 8, 9]  # Duplicate ID
    }

    with pytest.raises(ValueError):
        store.add_vectors(batch)

    # The original vector remains unchanged
    assert store.get_vector(101).tolist() == [1.0, 2.0, 3.0]

    # The new vector must not be inserted
    assert 102 not in store.vectors


def test_get_all_vectors():
    store = VectorStore(3)

    store.add_vector(101, [1, 2, 3])
    store.add_vector(102, [4, 5, 6])

    ids, matrix = store.get_all_vectors()

    assert ids == [101, 102]
    assert matrix.shape == (2, 3)
    assert matrix.tolist() == [[1, 2, 3], [4, 5, 6]]


def test_get_all_vectors_empty_store():
    store = VectorStore(3)

    ids, matrix = store.get_all_vectors()

    assert ids == []
    assert matrix.shape == (0, 3)
