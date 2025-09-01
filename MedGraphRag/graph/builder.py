from ragconfig import GraphRAGConfig
from typing import Optional, List, Dict, Any
from graph.extract import EntityRelationExtractor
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

    def run(self, chunks: List[Dict[str, Any]]) -> GraphStore:
        gs = GraphStore()
        for c in tqdm(chunks, desc="Graph build"):
            text = c["text"]
            ents = self.extractor.extract_entities(text)
            if not ents:
                continue
            labels = [e.label for e in ents]
            for e in ents:
                gs.add_entity(e)
                gs.link_chunk(e.label, c["id"])
            rels = self.extractor.extract_relations(text, labels)
            for r in rels:
                gs.add_relation(r)
        gs.save(self.cfg.graph_path, self.cfg.mapping_path)
        return gs
