from graph.graphtypes import Entity, Relation
from Model.LLM import LLM
from typing import List
import uuid
import re
import json
from graph.prompts import _get_entities_prompt, _get_relations_prompt
from datasets import Dataset
"""
Извлечение сущностей и ребёр
"""

class EntityRelationExtractor:
    def __init__(self, llm: LLM):
        self.llm = llm
        self.batch_size = 16

    def _dedup_entities(self, ents: List[Entity], max_ents: int) -> List[Entity]:
        uniq = {}
        for e in ents:
            key = e.label.lower()
            if key not in uniq:
                uniq[key] = e
        return list(uniq.values())[:max_ents]

    def extract_entities(self, text: str, max_ents: int = 30) -> List[Entity]:
        ents: List[Entity] = []
        self.llm.set_prompt(_get_entities_prompt())

        answer = self.llm.get_answer(text, False)
    
        try:
            entitity_json = json.loads(answer)
            print(entitity_json)
            for ent in entitity_json:
                eid = f"E_{uuid.uuid4().hex[:10]}"
                ents.append(Entity(eid, ent["name"], ent["type"]))
        except Exception:
            print("Неверный формат JSON!")
        self._dedup_entities(ents, max_ents)
        return ents

    def extract_relations(self, text: str, entity_labels: List[str]) -> List[Relation]:
        rels: List[Relation] = []
        
        prompt = _get_relations_prompt(entity_labels=entity_labels)
        
        self.llm.set_prompt(prompt)
        answer = self.llm.get_answer(text, False)

        uniq = set()
        print(answer)
        out = []
        try:
            relation_json = json.loads(answer)
            print(relation_json)
            for rel in relation_json:
                rels.append(Relation(rel["head"], rel["relation"], rel["tail"]))
        except Exception:
            print("Неверный формат JSON!")
        for r in rels:
            t = (r.head.lower(), r.relation, r.tail.lower())
            if t not in uniq:
                uniq.add(t)
                out.append(r)
        return out
    
    def extract_entities_batch(self, texts: List[str], max_ents: int = 30) -> List[List[Entity]]:
        """
        Возвращает список результатов по порядку входных текстов:
        entities_per_text[i] -> список Entity для texts[i]
        """
        sys_prompt = _get_entities_prompt()

        # Соберём prompts с chat_template
        prompts = [self.llm._chat_format(sys_prompt, t) for t in texts]

        ds = Dataset.from_dict({"text": prompts})

        generations = self.llm.get_answer_ds(ds)

        # Преобразуем pipeline-ответ к списку строк
        gen_texts = []
        for item in generations:
            # text-generation pipeline для dataset возвращает список словарей на каждый элемент
            if isinstance(item, list) and item and "generated_text" in item[0]:
                gen_texts.append(item[0]["generated_text"])
            elif isinstance(item, dict) and "generated_text" in item:
                gen_texts.append(item["generated_text"])
            else:
                gen_texts.append("[]")

        results: List[List[Entity]] = []
        for txt in gen_texts:
            ents: List[Entity] = []
            try:
                parsed = json.loads(txt)
            except:
                print("Неправильный формат JSON!")
            if isinstance(parsed, list):
                for ent in parsed:
                    try:
                        eid = f"E_{uuid.uuid4().hex[:10]}"
                        ents.append(Entity(eid, ent["name"], ent["type"]))
                    except Exception:
                        continue
            results.append(self._dedup_entities(ents, max_ents))
            print(ents)
        return results

    def extract_relations_batch(self, texts: List[str], entities_per_text: List[List[Entity]]) -> List[List[Relation]]:
        """
        На вход: тексты и соответствующие списки сущностей (из extract_entities_batch).
        На выход: relations_per_text[i] -> список Relation для texts[i]
        """
        assert len(texts) == len(entities_per_text)

        prompts = []
        for t, ents in zip(texts, entities_per_text):
            labels = [e.label for e in ents]
            sys_prompt = _get_relations_prompt(labels)
            prompts.append(self.llm._chat_format(sys_prompt, t))

        ds = Dataset.from_dict({"text": prompts})
        generations = self.llm.get_answer_ds(ds)

        gen_texts = []
        for item in generations:
            if isinstance(item, list) and item and "generated_text" in item[0]:
                gen_texts.append(item[0]["generated_text"])
            elif isinstance(item, dict) and "generated_text" in item:
                gen_texts.append(item["generated_text"])
            else:
                gen_texts.append("[]")

        out: List[List[Relation]] = []
        for txt in gen_texts:
            rels: List[Relation] = []
            try:
                parsed = json.loads(txt)
            except:
                print("Неверный JSON!!!")
            if isinstance(parsed, list):
                for rel in parsed:
                    try:
                        rels.append(Relation(rel["head"], rel["relation"], rel["tail"]))
                    except Exception:
                        continue

            uniq = set()
            deduped: List[Relation] = []
            for r in rels:
                k = (r.head.lower(), r.relation, r.tail.lower())
                if k not in uniq:
                    uniq.add(k)
                    deduped.append(r)
            out.append(deduped)
            print(rels)
        return out