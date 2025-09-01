from typing import Dict, List
import networkx as nx
from graph.graphtypes import Entity, Relation
from utils.io import ensure_dir
import json
import os

"""
Графовое хранилище на NetworkX
"""

class GraphStore:
    def __init__(self):
        self.G = nx.MultiDiGraph()
        self.node2chunks: Dict[str, List[str]] = {}

    def add_entity(self, e: Entity):
        self.G.add_node(e.label, type=e.type)

    def add_relation(self, r: Relation):
        self.G.add_edge(r.head, r.tail, key=r.relation, relation=r.relation)

    def link_chunk(self, entity_label: str, chunk_id: str):
        self.node2chunks.setdefault(entity_label, []).append(chunk_id)

    def save(self, graph_path: str, mapping_path: str):
        data = nx.node_link_data(self.G)
        ensure_dir(os.path.dirname(graph_path))
        with open(graph_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(self.node2chunks, f, ensure_ascii=False)

    def load(self, graph_path: str, mapping_path: str):
        with open(graph_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.G = nx.node_link_graph(data)
        with open(mapping_path, "r", encoding="utf-8") as f:
            self.node2chunks = json.load(f)

    def neighbors_weighted(self, labels: List[str], max_hops: int = 2) -> Dict[str, float]:
        """Собирает окрестность вокруг стартовых узлов, уменьшая вес с ростом расстояния."""
        weights: Dict[str, float] = {}
        for start in labels:
            if start not in self.G:
                continue
            weights[start] = weights.get(start, 0.0) + 1.0
            frontier = {start}
            visited = {start}
            for hop in range(1, max_hops + 1):
                new_frontier = set()
                for u in frontier:
                    for v in self.G.successors(u):
                        if v not in visited:
                            decay = 1.0 / (hop + 1)
                            weights[v] = weights.get(v, 0.0) + decay
                            new_frontier.add(v)
                            visited.add(v)
                    for v in self.G.predecessors(u):
                        if v not in visited:
                            decay = 1.0 / (hop + 1)
                            weights[v] = weights.get(v, 0.0) + decay
                            new_frontier.add(v)
                            visited.add(v)
                frontier = new_frontier
        return weights