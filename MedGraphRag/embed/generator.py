from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List

"""
Обёртка для генератора эмбеддингов
"""

class EmbeddingBackend:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32):
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size

    def encode(self, texts: List[str]) -> np.ndarray:
        return np.array(self.model.encode(texts, batch_size=self.batch_size, show_progress_bar=True, normalize_embeddings=True))

