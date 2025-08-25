from pipeline.rag import GraphRAG
from ragconfig import GraphRAGConfig
import os
from Parser.questionParser import get_questions
import tqdm 
import json

"""
Главная функция для запуска RAG
"""

if __name__ == "__name__":
    cfg = GraphRAGConfig(
        data_dir=os.environ.get("RAG_DATA_DIR", "./data/KR_RF"),
        index_dir=os.environ.get("RAG_INDEX_DIR", "./artifacts/index"),
        graph_path=os.environ.get("RAG_GRAPH_PATH", "./artifacts/graph.json"),
        mapping_path=os.environ.get("RAG_MAP_PATH", "./artifacts/node2chunks.json"),
        chunks_path=os.environ.get("RAG_CHUNKS", "./artifacts/chunks.jsonl"),
        embed_model_name=os.environ.get("RAG_EMBED", "intfloat/multilingual-e5-small"),
        cross_encoder_name=os.environ.get("RAG_RERANK", None),
        openai_model=os.environ.get("RAG_OPENAI_MODEL", None),
        dataset = os.en
        hf_model_name=os.environ.get("RAG_HF_MODEL", "Qwen/Qwen2.5-3B-Instruct"),
        device=os.environ.get("RAG_DEVICE", "cuda"),
    )

    g = GraphRAG(cfg)
    question_filename = "datasets/test.jsonl"
    questions = get_questions(filename)

    PROMPT = "Ты - врач, проходящий тест по медицине. Тебе будет задан вопрос и варианты ответа, \
               а ты должен ответить на него один из четырех вариантов ответа: '1', '2', '3' или '4'. Отвечай только это и не добавляй ничего больше. \
               Также тебе будут подаваться вспомогательные материалы, по которым можно будет дать ответ на поставленный вопрос"

    answers_filename = "answers/answersLLM+RAG.jsonl"
    with open (answers_filename, 'w') as file:
        for question in tqdm(questions):
            answer = g.answer(PROMPT, question)
            answer_json = {'idx' : question.idx, 'answer': answer['answer']}
            file.write(json.dumps(answer_json) + '\n')