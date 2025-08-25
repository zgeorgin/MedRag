from langchain.document_loaders import PyMuPDFLoader
import re
import logging
from utils.io import strip_md
from typing import List

"""
Утилиты для чанкования документов
"""

class SimpleTokenizer:
    """
    Простой токенизатор по знакам препинания работает лучше, чем обрез по символам
    """
    def encode(self, text: str) -> List[str]:
        return re.findall(r"\w+|[^\w\s]", text, re.U)

    def decode(self, tokens: List[str]) -> str:
        return " ".join(tokens)



def read_text(path: str) -> str:
    if path.lower().endswith(".pdf"):
        try:
            pages = PyMuPDFLoader(path).load()
            pages = [page.page_content or "" for page in pages]
            return "\n".join(pages)
        except Exception as e:
            logging.warning(f"PDF read failed for {path}: {e}")
            return ""
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()


def chunk_text(text: str, max_tokens: int, overlap: int) -> List[str]:
    tokenizer = SimpleTokenizer()
    toks = tokenizer.encode(strip_md(text))
    chunks = []
    i = 0
    while i < len(toks):
        j = min(i + max_tokens, len(toks))
        chunk = tokenizer.decode(toks[i:j])
        chunks.append(chunk)
        if j == len(toks):
            break
        i = j - overlap
        if i < 0:
            i = 0
    return chunks

