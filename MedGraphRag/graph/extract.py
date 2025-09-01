from graph.graphtypes import Entity, Relation
from Model.LLM import LLM
from typing import List
import uuid
import re
import json
from graph.UMLStypes import UMLS_ENTITIES, UMLS_RELATIONS
"""
Извлечение сущностей и ребёр
"""

class EntityRelationExtractor:
    def __init__(self, llm: LLM):
        print("Created Extractor1!")
        self.llm = llm

    def extract_entities(self, text: str, max_ents: int = 30) -> List[Entity]:
        ents: List[Entity] = []
        self.llm.set_prompt(f"""
        ВАЖНО: Выведи только JSON-массив. Никаких комментариев, текста или пояснений.
        Каждая сущность — объект вида: {{"name": "...", "type": "...", "context": "..."}}.
        "type" выбирай только из этого списка: {UMLS_ENTITIES}.
        Если нет сущностей — верни []
                            """)

        answer = self.llm.get_answer(text, False)
        print(answer)
        try:
            entitity_json = json.loads(answer)
            print(entitity_json)
            for ent in entitity_json:
                eid = f"E_{uuid.uuid4().hex[:10]}"
                ents.append(Entity(eid, ent["name"], ent["type"]))
        except Exception:
            print("НЕВЕРНЫЙ JSON!")
        uniq = {}
        for e in ents:
            key = e.label.lower()
            if key not in uniq:
                uniq[key] = e
        return list(uniq.values())[:max_ents]

    def extract_relations(self, text: str, entity_labels: List[str]) -> List[Relation]:
        rels: List[Relation] = []
        
        prompt = f"""
        Ты — экстрактор клинических фактов. Твоя задача — извлечь бинарные отношения между заданными сущностями из данного текста (chunk).

        ВАЖНО:
        - Выведи ТОЛЬКО валидный JSON-массив объектов без пояснений, без кода и без текста до/после JSON.
        - Если отношений нет — выведи [].
        - Используй ТОЛЬКО имена сущностей из предоставленного списка (строгое совпадение строк).
        - Каждое отношение должно иметь краткую дословную цитату из текста в поле "evidence".
        - Пиши "relation" ТОЛЬКО из разрешённого списка ниже.

        Разрешённые отношения (semantic relations):
        - "treats" — A лечит/применяется для терапии B
        - "has_symptom" — A имеет симптом B
        - "causes" — A вызывает B
        - "contraindicated_with" — A противопоказан при/в сочетании с B
        - "interacts_with" — A взаимодействует с B (лекарственное/клинически значимое взаимодействие).
        - "diagnoses" — A диагностирует B (тест/процедура → состояние)
        - "prevents" — A предотвращает B
        - "indicates" — A указывает на B (признак/результат → состояние)

        СХЕМА ВЫВОДА (каждый элемент массива):
        {{
        "head": "строка, имя сущности ИЗ списка",
        "relation": "одна из: [\"treats\",\"has_symptom\",\"causes\",\"contraindicated_with\",\"interacts_with\",\"diagnoses\",\"prevents\",\"indicates\"]",
        "tail": "строка, имя сущности ИЗ списка",
        }}

        СПИСОК ДОПУСТИМЫХ ИМЁН СУЩНОСТЕЙ (используй только их, без новых вариантов):
        {entity_labels}
        """
        #        "evidence": "короткая цитата на русском из данного chunk, подтверждающая отношение"
        self.llm.set_prompt(prompt)
        answer = self.llm.get_answer(text, False)
        print(answer)
        uniq = set()
        out = []
        try:
            relation_json = json.loads(answer)
            print(relation_json)
            for rel in relation_json:
                rels.append(Relation(rel["head"], rel["relation"], rel["tail"]))
        except Exception:
            print("НЕВЕРНЫЙ JSON!")
        for r in rels:
            t = (r.head.lower(), r.relation, r.tail.lower())
            if t not in uniq:
                uniq.add(t)
                out.append(r)
        return out
    