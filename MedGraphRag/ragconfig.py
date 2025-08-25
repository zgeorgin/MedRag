from typing import Optional
import logging
from dataclasses import dataclass

"""
Конфиг RAG
"""

@dataclass
class GraphRAGConfig:
    data_dir: str = "./data_docs" 
    index_dir: str = "./artifacts/index"
    graph_path: str = "./artifacts/graph.json"
    mapping_path: str = "./artifacts/node2chunks.json"  # привязка узлов графа к чанкам
    chunks_path: str = "./artifacts/chunks.jsonl"

    max_chunk_tokens: int = 320
    chunk_overlap_tokens: int = 64

    embed_model_name: str = "intfloat/multilingual-e5-small"
    embed_batch_size: int = 32
    cross_encoder_name: Optional[str] = None

    hf_model_name: Optional[str] = "Qwen/Qwen2.5-7B-Instruct"

    device: str = "cpu"

    # Ретривер
    top_k_vector: int = 5
    top_k_graph: int = 5
    hybrid_alpha: float = 0.5  # вес векторной части в гибриде

    # Реранк
    use_reranker: bool = False
    rerank_top_n: int = 20
    final_k: int = 12

    # Оценка
    evaluation_dir: str = "./artifacts/eval"
    random_seed: int = 42

    # Журналирование
    log_level: int = logging.INFO
