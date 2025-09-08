import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
from datasets import Dataset
from transformers.pipelines.pt_utils import KeyDataset
class LLM:
    def __init__(self, model_id: str):
        self.compute_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

        #bnb_cfg = BitsAndBytesConfig(
        #load_in_4bit=True,               # INT4
        #bnb_4bit_quant_type="nf4",       # лучшее качество для 4-бит
        #bnb_4bit_use_double_quant=True,  # экономит память
        #bnb_4bit_compute_dtype=self.compute_dtype
        #)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            attn_implementation="flash_attention_2",
            torch_dtype = self.compute_dtype,
            device_map={"":3}, 
            use_cache=True
        )
        from transformers import GenerationConfig

        self.model.generation_config = GenerationConfig.from_model_config(self.model.config)

        gc = self.model.generation_config
        gc.do_sample = False
        gc.temperature = None
        gc.top_p = None
        gc.top_k = None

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
    
    def _chat_format(self, system_prompt: str, user_text: str) -> str:
        """Собираем чат в строку через chat_template, чтобы сохранить поведение Instruct-модели."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text}
        ]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def get_answer_ds(self, ds: Dataset):
        results: list[str] = []
        for out in self.pipe(
            KeyDataset(ds, "text"),    
            batch_size=16,                 
            max_new_tokens=1000,
            truncation=True,
            pad_token_id=self.tok.eos_token_id, 
            return_full_text=False,
            do_sample=False
        ):
            if isinstance(out, list) and out and "generated_text" in out[0]:
                results.append(out[0]["generated_text"])
            elif isinstance(out, dict) and "generated_text" in out:
                results.append(out["generated_text"])
            else:
                results.append("")
        return results
        