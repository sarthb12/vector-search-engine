import numpy as np
class VectorStore:

    def __init__(self, dimension):
        if dimension <= 0:
            raise ValueError("Dimension should be positive")

        self.dimension = dimension
        self.vectors = {}

    def add_vector(self, vector_id, vector):

        if vector_id in self.vectors:
            raise ValueError("Vector ID already exists")

        vector = np.asarray(vector, dtype=float)

        if vector.ndim != 1:
            raise ValueError("Vector must be one-dimensional")

        if len(vector) != self.dimension:
            raise ValueError("Vector dimension mismatch")

        self.vectors[vector_id] = vector

    def get_vector(self, vector_id):

        if vector_id not in self.vectors:
            raise KeyError("Vector ID not found")

        return self.vectors[vector_id]
    
    def delete_vector(self, vector_id):

        if vector_id not in self.vectors:
            raise KeyError("Vector ID not found")

        del self.vectors[vector_id]

    # Bulk insertion of vectors (either all or nothing)
    def add_vectors(self, vectors):

        # First loop to validate every vector
        for vector_id, vector in vectors.items():

            if vector_id in self.vectors:
                raise ValueError(f"Vector ID {vector_id} already exists")

            vector = np.asarray(vector, dtype=float)

            if vector.ndim != 1:
                raise ValueError(f"Vector {vector_id} must be one-dimensional")

            if len(vector) != self.dimension:
                raise ValueError(f"Vector {vector_id} has incorrect dimensions")

        # Second loop to insert only after all vectors pass validation
        for vector_id, vector in vectors.items():
            self.vectors[vector_id] = np.asarray(vector, dtype=float)

    def get_all_vectors(self):
        # Return vector IDs and their corresponding vectors as a matrix.

        ids = list(self.vectors.keys())

        if not ids:
            return ids, np.empty((0, self.dimension))

        matrix = np.array([
            self.vectors[vector_id] for vector_id in ids
        ])

        return ids, matrix
