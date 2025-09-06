import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline

class LLM:
    def __init__(self, model_id: str):
        self.compute_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

        bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,               # INT4
        bnb_4bit_quant_type="nf4",       # лучшее качество для 4-бит
        bnb_4bit_use_double_quant=True,  # экономит память
        bnb_4bit_compute_dtype=self.compute_dtype
        )

        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",               # сам раскинет по устройствам (ожидаем всё на cuda:0)
            low_cpu_mem_usage=True,
        )
        from transformers import GenerationConfig

        # сбросить generation_config к чистому состоянию на базе config модели
        self.model.generation_config = GenerationConfig.from_model_config(self.model.config)

        # явно выключить сэмплинг и обнулить конфликтующие поля
        gc = self.model.generation_config
        gc.do_sample = False
        gc.temperature = None
        gc.top_p = None
        gc.top_k = None
        # (при желании) другие: gc.typical_p = None, gc.penalty_alpha = None
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tok,
            do_sample=False,            # стабильные ответы для RAG
            temperature = None
        )

        self.messages = []

    def set_prompt(self, prompt: str):
        self.messages = [{"role" : "system", "content": prompt}]
    
    def get_answer(self, message: str, save_to_history: bool = True) -> str:
        self.messages.append({"role" : "user", "content": message})
        query = self.tok.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)
        answer = self.pipe(query, max_new_tokens=1000)[0]["generated_text"][len(query):]

        if save_to_history:
            self.messages.append({"role" : "assistant", "content": answer})
        else:
            self.messages.pop()
        
        return answer