import faiss
import numpy as np
import os

INDEX_PATH = "data/faiss.index"


class VectorIndex:
    def __init__(self, dim):
        self.dim = dim

        if os.path.exists(INDEX_PATH):
            self.index = faiss.read_index(INDEX_PATH)
        else:
            self.index = faiss.IndexFlatL2(dim)

    def add(self, vectors):
        vectors = np.array(vectors).astype("float32")
        self.index.add(vectors)
        faiss.write_index(self.index, INDEX_PATH)

    def search(self, query_vec, k=3):
        query_vec = np.array(query_vec).astype("float32")
        D, I = self.index.search(query_vec, k)
        return I[0], D[0]

