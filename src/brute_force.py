import numpy as np

from src.similarity_metrics import (
    cosine_similarities,
    euclidean_distances,
    dot_products
)


def top_k(scores, k, higher_is_better):
    #Return indices and scores of the best k results.

    if k <= 0:
        raise ValueError("k must be positive")

    n = len(scores)

    if n == 0:
        return np.empty(0, dtype=np.int64), scores[:0]

    k = min(k, n)

    # Convert everything into a smaller-is-better problem
    keyed = -scores if higher_is_better else scores

    # Select the k best positions without sorting everything
    if k < n:
        indices = np.argpartition(keyed, k - 1)[:k]
    else:
        indices = np.arange(n)

    # Sort only the selected k results
    order = np.argsort(keyed[indices], kind="stable")

    indices = indices[order]

    return indices, scores[indices]


class BruteForceIndex:

    def __init__(self, store, metric="cosine"):
        self.store = store
        self.metric = metric

        self.ids = []
        self.matrix = None

        if metric not in ["cosine", "euclidean", "dot"]:
            raise ValueError("Unsupported similarity metric")

    def build(self):
        """Build the search index from all stored vectors."""

        self.ids, self.matrix = self.store.get_all_vectors()

    def search(self, query, k=10):
        """Find the top-k nearest vectors to a query."""

        if self.matrix is None:
            raise RuntimeError(
                "Index has not been built. Call build() first."
            )

        query = np.asarray(query, dtype=float)

        if query.ndim != 1 or len(query) != self.store.dimension:
            raise ValueError("Query dimension mismatch")

        if len(self.ids) == 0:
            return []

        # Calculate scores using the selected metric
        if self.metric == "cosine":
            scores = cosine_similarities(query, self.matrix)
            higher_is_better = True

        elif self.metric == "euclidean":
            scores = euclidean_distances(query, self.matrix)
            higher_is_better = False

        else:
            scores = dot_products(query, self.matrix)
            higher_is_better = True

        # Select the best k results
        indices, selected_scores = top_k(
            scores, k, higher_is_better
        )

        # Convert matrix positions into vector IDs
        results = []

        for index, score in zip(indices, selected_scores):
            results.append({
                "id": self.ids[index],
                "score": float(score)
            })

        return results
