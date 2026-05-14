import faiss
import numpy as np
from copy import deepcopy


class FaissIndex:
    def __init__(self, dim: int):
        self.faiss_index = faiss.IndexIDMap(faiss.IndexFlatIP(dim))

    def insert_embeddings(self, embeddings, ids):
        norm_embeddings = deepcopy(embeddings)
        faiss.normalize_L2(norm_embeddings)
        ids_array = np.asarray(list(ids), dtype=np.int64)
        self.faiss_index.add_with_ids(norm_embeddings, ids_array)

    def search(self, query_embedded, k=3):

        faiss.normalize_L2(query_embedded)

        results = self.faiss_index.search(query_embedded, k)

        return results
