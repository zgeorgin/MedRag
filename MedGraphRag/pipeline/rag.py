import logging
from utils.io import set_seed
from ragconfig import GraphRAGConfig
from ingest.ingestor import Ingestor
from graph.builder import GraphBuilder
from retrieve.hybrid import HybridRetriever
from typing import Dict, Any
from Model.LLM import LLM
class GraphRAG:
    def __init__(self, cfg: GraphRAGConfig):
        self.cfg = cfg
        logging.basicConfig(level=cfg.log_level, format="[%(levelname)s] %(message)s")
        set_seed(cfg.random_seed)
        self.l = LLM(cfg.hf_model_name)
        print("1")

    def build_all(self):
        # Инжест → Граф
        ing = Ingestor(self.cfg)
        chunks, vecs, ids = ing.run()
        gb = GraphBuilder(self.cfg, self.l)
        gs = gb.run(chunks)
        logging.info(f"Graph nodes: {gs.G.number_of_nodes()}, edges: {gs.G.number_of_edges()}")

    def answer(self, prompt: str, question: str) -> Dict[str, Any]:
        retr = HybridRetriever(self.cfg)
        ranked = retr.hybrid_search(question, self.l)
        snippets = [(cid, txt) for cid, txt, sc in ranked]
        info = []
        for cid, text in snippets:
            t = text.replace("\n", " ")
            info.append(f"[CID: {cid}] {t}")

        info = "\n".join(info)
        self.l.set_prompt(prompt)
        message = f"Вопрос: {question} \n\n Вспомогательная информация: \n {info}"
        answer = self.l.get_answer(message, False)
        print(message)
        return {
            "question": question,
            "answer": answer,
            "citations": [cid for cid, _, _ in ranked]
        }
