from pipeline.rag import GraphRAG
from ragconfig import GraphRAGConfig
import os
from Parser.questionParser import get_questions
from tqdm import tqdm 
import json

"""
Главная функция для запуска RAG
"""

if __name__ == "__main__":
   
    cfg = GraphRAGConfig(
        data_dir=os.environ.get("RAG_DATA_DIR", "./data/Test"),
        index_dir=os.environ.get("RAG_INDEX_DIR", "./artifacts3/index"),
        graph_path=os.environ.get("RAG_GRAPH_PATH", "./artifacts3/graph.json"),
        mapping_path=os.environ.get("RAG_MAP_PATH", "./artifacts3/node2chunks.json"),
        chunks_path=os.environ.get("RAG_CHUNKS", "./artifacts3/chunks.jsonl"),
        embed_model_name=os.environ.get("RAG_EMBED", "intfloat/multilingual-e5-small"),
        cross_encoder_name=os.environ.get("RAG_RERANK", None),
        hf_model_name=os.environ.get("RAG_HF_MODEL", "Qwen/Qwen2.5-32B-Instruct"),
        device=os.environ.get("RAG_DEVICE", "cuda"),
    )
   
    g = GraphRAG(cfg)
    g.build_all()

    #PROMPT = "Ты - медицинский помощник. Отвечай на вопросы, которые будут тебе даны вместе с вспомогательной информацией. Отвечай только по ней!"
    #question = "Чем характеризуется вторая степень травмы селезёнки по классификации Пугачёва?"
    #answer = g.answer(PROMPT, question)
    #print(answer)
    
    if False:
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