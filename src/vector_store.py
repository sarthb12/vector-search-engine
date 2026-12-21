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