from utils.io import ensure_dir, list_files, ensure_file
from utils.chunking import read_text, chunk_text
from tqdm import tqdm
import logging
from typing import List, Dict, Any, Tuple
import uuid
from embed.generator import EmbeddingBackend
from embed.index import VectorIndex
import numpy as np
import os
import json
from ragconfig import GraphRAGConfig

"""
Pipeline: Документ -> Чанки -> Эмбеддинги -> FAISS
"""

class Chunk:
    def __init__(self, id = 0, file = '', ord = 0, text = '', json_chunk = None):
        if json_chunk is not None:
            try:
                self.id = json_chunk["id"]
                self.file = json_chunk["file"]
                self.ord = json_chunk["ord"]
                self.text = json_chunk["text"]
            except Exception:
                raise RuntimeError("Не правильный JSON передан в Chunk")
            return
        
        self.id = id
        self.file = file
        self.ord = ord
        self.text = text
    
    def dump_json(self):
        return {"id" : self.id, "file" : self.file, "ord" : self.ord, "text" : self.text}
    


class Ingestor:
    def __init__(self, cfg: GraphRAGConfig):
        self.cfg = cfg
    
    def get_chunks(self) -> List[Chunk]:
        ensure_dir(os.path.dirname(self.cfg.chunks_path))
        files = list_files(self.cfg.data_dir)
        logging.info(f"Найдено файлов: {len(files)}")
        chunks: List[Chunk] = []
        if not ensure_file(self.cfg.chunks_path):
            for fp in tqdm(files):
                text = read_text(fp)
                if not text:
                    continue
                parts = chunk_text(text, self.cfg.max_chunk_tokens, self.cfg.chunk_overlap_tokens)
                for k, ch in enumerate(parts):
                    cid = f"C_{uuid.uuid4().hex[:12]}"
                    chunks.append(Chunk(cid, fp, k, ch))

            with open(self.cfg.chunks_path, "w", encoding="utf-8") as f:
                for c in chunks:
                    f.write(json.dumps(c.dump_json(), ensure_ascii=False) + '\n')
            print(f"Чанки были добавлены в {self.cfg.chunks_path}")
        else:
            with open(self.cfg.chunks_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        chunks.append(Chunk(json_chunk = json.loads(line)))
            print(f"Чанки были загружены из {self.cfg.chunks_path}")      
        if not chunks:
            raise RuntimeError("Нет чанков для индексации — проверьте data_dir")
        
        return chunks

    def get_embs(self, chunks: List[Chunk]) -> np.ndarray:
        emb = EmbeddingBackend(self.cfg.embed_model_name, device=self.cfg.device, batch_size=self.cfg.embed_batch_size)
        vecs = emb.encode([c.text for c in tqdm(chunks)])
        # Индекс
        ensure_dir(self.cfg.index_dir)
        index = VectorIndex(dim=vecs.shape[1])
        index.build(vecs.astype(np.float32), [c.id for c in chunks])
        # Сохраним векторный индекс в простом виде (матрица + id)
        np.save(os.path.join(self.cfg.index_dir, "vectors.npy"), vecs.astype(np.float32))
        with open(os.path.join(self.cfg.index_dir, "ids.json"), "w", encoding="utf-8") as f:
            json.dump([c.id for c in chunks], f)
        return vecs
    
    def run(self) -> Tuple[List[Dict[str, Any]], np.ndarray, List[str]]:
        """Возвращает: chunks(list of dict), embeddings(np.ndarray), ids(list)."""
        chunks = self.get_chunks()
        vecs = self.get_embs(chunks)
        return chunks, vecs, [c.id for c in chunks]
