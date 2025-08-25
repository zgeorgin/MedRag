import faiss
from typing import List, Tuple
import numpy as np

"""
Обёртка для индексера с FAISS
"""

class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self.vectors = None  # np.ndarray
        self.ids: List[str] = []
        self.index = faiss.IndexFlatIP(dim)

    def build(self, vecs: np.ndarray, ids: List[str]):
        self.vectors = vecs.astype(np.float32)
        self.ids = ids
        self.index.add(self.vectors)

    def search(self, q: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        D, I = self.index.search(q.astype(np.float32), top_k)
        res = []
        for drow, irow in zip(D, I):
            res.append([(self.ids[idx], float(score)) for idx, score in zip(irow, drow)])
        return res[0]