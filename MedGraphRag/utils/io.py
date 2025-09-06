import random
import numpy as np
import os
import glob
import re
from typing import List

"""
Утилиты для обработки ввода (папок и файлов)
"""

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def ensure_file(path: str):
    return os.path.exists(path)

def strip_md(text: str) -> str:
    """
    Лишние символы понадобилось обработать в некоторых файлах из датасета
    """
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\[(.*?)\]\((.*?)\)", r"\1", text)
    text = re.sub(r"[#>*_~`]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def list_files(root: str) -> List[str]:
    pats = ["**/*.txt", "**/*.md", "**/*.pdf"]
    files = []
    for p in pats:
        files.extend(glob.glob(os.path.join(root, p), recursive=True))
    return sorted(files)
