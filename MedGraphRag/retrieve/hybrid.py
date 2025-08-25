from embed.generator import EmbeddingBackend
from embed.index import VectorIndex
import os, json
import numpy as np
from typing import Dict, Any, List, Tuple
import re
from graph.extract import EntityRelationExtractor
from graph.graphstore import GraphStore
from rank_bm25 import BM25Okapi
from ragconfig import GraphRAGConfig
"""
Гибридный ретривер с векторным и графовым поиском
"""

class HybridRetriever:
    def __init__(self, cfg: GraphRAGConfig):
        self.cfg = cfg
        # Загрузим эмбеддинги
        vec_path = os.path.join(cfg.index_dir, "vectors.npy")
        ids_path = os.path.join(cfg.index_dir, "ids.json")
        self.vecs = np.load(vec_path)
        with open(ids_path, "r", encoding="utf-8") as f:
            self.ids = json.load(f)
        # Восстановим чанки
        self.id2chunk: Dict[str, Dict[str, Any]] = {}
        with open(cfg.chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                self.id2chunk[c["id"]] = c

        self.emb = EmbeddingBackend(cfg.embed_model_name, device=cfg.device, batch_size=cfg.embed_batch_size)
        self.index = VectorIndex(dim=self.vecs.shape[1])
        self.index.build(self.vecs, self.ids)

        corpus = [self.id2chunk[cid]["text"] for cid in self.ids]
        self._bm25_tok = [re.findall(r"[A-Za-zА-Яа-яёЁ0-9\-]+", t.lower()) for t in corpus]
        self.bm25 = BM25Okapi(self._bm25_tok)

        self.gs = GraphStore()
        self.gs.load(cfg.graph_path, cfg.mapping_path)

    def vector_search(self, query: str, k: int) -> List[Tuple[str, float]]:
        qv = self.emb.encode([query])[0].reshape(1, -1)
        return self.index.search(qv, top_k=k)

    def bm25_search(self, query: str, k: int) -> List[Tuple[str, float]]:
        toks = re.findall(r"[A-Za-zА-Яа-яёЁ0-9\-]+", query.lower())
        scores = self.bm25.get_scores(toks)
        order = np.argsort(scores)[::-1][:k]
        return [(self.ids[i], float(scores[i])) for i in order]

    def graph_search(self, query: str, k: int) -> List[Tuple[str, float]]:
        # 1) из запроса извлечь сущности (или ключевые токены)
        ex = EntityRelationExtractor()
        ents = ex.extract_entities(query, max_ents=8)
        labels = [e.label for e in ents]
        if not labels:
            # если сущностей нет — fallback к BM25
            return self.bm25_search(query, k)
        # 2) получить взвешенных соседей
        weights = self.gs.neighbors_weighted(labels, max_hops=2)
        # 3) развернуть в чанки
        cand_chunks: Dict[str, float] = {}
        for node, w in weights.items():
            for cid in self.gs.node2chunks.get(node, [])[:50]:
                cand_chunks[cid] = max(cand_chunks.get(cid, 0.0), w)
        # 4) вернуть top-k чанков с весами
        items = sorted(cand_chunks.items(), key=lambda x: x[1], reverse=True)[:k]
        return items

    def hybrid_search(self, query: str) -> List[Tuple[str, str, float]]:
        v = self.vector_search(query, self.cfg.top_k_vector)
        g = self.graph_search(query, self.cfg.top_k_graph)
        # нормализуем оценки в [0,1]
        def norm(scores: List[float]) -> List[float]:
            if not scores:
                return []
            smin, smax = min(scores), max(scores)
            if smax - smin < 1e-8:
                return [1.0 for _ in scores]
            return [(s - smin) / (smax - smin + 1e-12) for s in scores]
        v_ids, v_s = [x[0] for x in v], [x[1] for x in v]
        g_ids, g_s = [x[0] for x in g], [x[1] for x in g]
        v_s = norm(v_s)
        g_s = norm(g_s)
        score: Dict[str, float] = {}
        for cid, s in zip(v_ids, v_s):
            score[cid] = score.get(cid, 0.0) + self.cfg.hybrid_alpha * s
        for cid, s in zip(g_ids, g_s):
            score[cid] = score.get(cid, 0.0) + (1 - self.cfg.hybrid_alpha) * s
        # Соберём тексты
        triples = [(cid, self.id2chunk[cid]["text"], score[cid]) for cid in score]
        triples.sort(key=lambda x: x[2], reverse=True)
        # Реранк при необходимости
        if self.reranker:
            triples = self.reranker.rerank(query, triples[:self.cfg.rerank_top_n], top_n=self.cfg.final_k)
        else:
            triples = triples[:self.cfg.final_k]
        return triples