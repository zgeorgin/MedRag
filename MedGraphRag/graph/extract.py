from graphtypes import Entity, Relation
import spacy
from typing import List
import uuid
import re

"""
Извлечение сущностей и ребёр
"""

class EntityRelationExtractor:
    def __init__(self):
        self.nlp = spacy.load("ru_core_news_lg")

        # Примерные словари #TODO: дополнить или брать из источников
        self.disease_kw = ["болезн", "синдром", "инфекц", "астма", "диабет", "пневмони"]
        self.drug_kw = ["препарат", "таблет", "капсул", "раствор", "вакцин", "антибиотик"]
        self.symptom_kw = ["симптом", "боль", "кашель", "лихорад", "озноб", "сып"]

    def _guess_type(self, span: str) -> str:
        low = span.lower()
        if any(x in low for x in self.drug_kw):
            return "Drug"
        if any(x in low for x in self.symptom_kw):
            return "Symptom"
        if any(x in low for x in self.disease_kw):
            return "Disease"
        return "Other"

    def extract_entities(self, text: str, max_ents: int = 30) -> List[Entity]:
        ents: List[Entity] = []
        doc = self.nlp(text)
        for ent in doc.ents:
            if ent.label_ in {"DISEASE", "DRUG", "MEDICATION", "SYMPTOM"}:
                etype = {
                        "DISEASE": "Disease",
                        "SYMPTOM": "Symptom",
                        "DRUG": "Drug",
                        "MEDICATION": "Drug"
                }.get(ent.label_, "Other")
            else:
                etype = self._guess_type(ent.text)
            eid = f"E_{uuid.uuid4().hex[:10]}"
            ents.append(Entity(eid, ent.text.strip(), etype))
        uniq = {}
        for e in ents:
            key = e.label.lower()
            if key not in uniq:
                uniq[key] = e
        return list(uniq.values())[:max_ents]

    def extract_relations(self, text: str, entity_labels: List[str]) -> List[Relation]:
        """
        Простая Эвристика по шаблонам. #TODO: заменить на LLM
        """
        rels: List[Relation] = []
        lowers = [l.lower() for l in entity_labels]
        for i, a in enumerate(entity_labels):
            for j, b in enumerate(entity_labels):
                if i == j:
                    continue
                al, bl = a.lower(), b.lower()
                
                patterns = [
                    (rf"{re.escape(al)}[^.]{0,80}лечит[^.]{0,80}{re.escape(bl)}", "treats"),
                    (rf"{re.escape(bl)}[^.]{0,80}лечится[^.]{0,80}{re.escape(al)}", "treats"),
                    (rf"{re.escape(al)}[^.]{0,80}симптом[^.]{0,80}{re.escape(bl)}", "has_symptom"),
                    (rf"{re.escape(al)}[^.]{0,80}противопоказан[^.]{0,40}{re.escape(bl)}", "contraindicated_with"),
                ]
                for pat, rname in patterns:
                    if re.search(pat, text.lower()):
                        rels.append(Relation(a, rname, b))

        uniq = set()
        out = []
        for r in rels:
            t = (r.head.lower(), r.relation, r.tail.lower())
            if t not in uniq:
                uniq.add(t)
                out.append(r)
        return out