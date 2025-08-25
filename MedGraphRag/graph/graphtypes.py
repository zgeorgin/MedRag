"""
Сущности и рёбра графа
"""

class Entity:
    def __init__(self, id: str, label: str, type: str):
        self.id = id
        self.label = label
        self.type = type  # Disease/Drug/Symptom/Test/Procedure/Guideline/Other

    def to_dict(self):
        return {"id": self.id, "label": self.label, "type": self.type}


class Relation:
    def __init__(self, head: str, relation: str, tail: str):
        self.head = head
        self.relation = relation  # treats/has_symptom/contraindicated_with/requires/dose_of/etc.
        self.tail = tail

    def to_tuple(self):
        return (self.head, self.relation, self.tail)