from ragconfig import GraphRAGConfig
from typing import Optional, List, Dict, Any
from ingest.ingestor import Chunk
from graph.extract import EntityRelationExtractor, Entity, Relation
from graph.graphstore import GraphStore
from tqdm import tqdm
from Model.LLM import LLM
"""
Строит граф, привязывая отношения к сущностям и чанкам
"""

class GraphBuilder:
    def __init__(self, cfg: GraphRAGConfig, llm: LLM, extractor: Optional[EntityRelationExtractor] = None):
        self.cfg = cfg
        self.extractor = extractor or EntityRelationExtractor(llm)

    def run(self, chunks: List[Chunk]) -> GraphStore: 
        gs = GraphStore() 
        for c in tqdm(chunks, desc="Graph build"): 
            text = c.text 
            ents = self.extractor.extract_entities(text) 
            print(ents)
            if not ents:
                continue 
            labels = [e.label for e in ents] 
            for e in ents: 
                gs.add_entity(e)
                gs.link_chunk(e.label, c.id)
            rels = self.extractor.extract_relations(text, labels)
            for r in rels:
                gs.add_relation(r) 
        gs.save(self.cfg.graph_path, self.cfg.mapping_path) 
        return gs
    
    def run_batch(self, chunks: List[Chunk]) -> GraphStore:
        gs = GraphStore()

        texts = [c.text for c in chunks]
        chunk_ids = [c.id for c in chunks]

        entities_for_all = []
        # Можно прогонять за несколько «крупных» шагов, чтобы не перегружать VRAM:
        step = self.extractor.batch_size # эвристика; при желании вынести в конфиг
        for i in tqdm(range(0, len(texts), step), desc="Entities (batched)"):
            batch_texts = texts[i:i+step]
            batch_entities_lists = self.extractor.extract_entities_batch(batch_texts, max_ents=30)
            entities_for_all.extend(batch_entities_lists)
        
        print(batch_entities_lists)
        rel_indices = [idx for idx, ents in enumerate(entities_for_all) if len(ents) > 0]
        rel_texts = [texts[idx] for idx in rel_indices]
        rel_entities = [entities_for_all[idx] for idx in rel_indices]

        relations_for_needed: List[List[Relation]] = []
        for i in tqdm(range(0, len(rel_texts), step), desc="Relations (batched)"):
            batch_texts = rel_texts[i:i+step]
            batch_ents = rel_entities[i:i+step]
            batch_relations_lists = self.extractor.extract_relations_batch(batch_texts, batch_ents)
            relations_for_needed.extend(batch_relations_lists)

        # сопоставим обратно по индексам
        idx_to_relations: Dict[int, List[Relation]] = {}
        for local_i, global_idx in enumerate(rel_indices):
            idx_to_relations[global_idx] = relations_for_needed[local_i]

        for idx, c in enumerate(tqdm(chunks, desc="Graph build")):
            ents = entities_for_all[idx]
            if not ents:
                continue

            for e in ents:
                gs.add_entity(e)
                gs.link_chunk(e.label, c.id)

            rels = idx_to_relations.get(idx, [])
            for r in rels:
                gs.add_relation(r)

        gs.save(self.cfg.graph_path, self.cfg.mapping_path)
        return gs
