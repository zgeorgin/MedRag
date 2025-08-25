from Parser.question import Question
import pandas as pd

def get_questions(filename: str) -> list[Question]:
    df = pd.read_json(filename, lines=True)
    result = []
    for row in df.iterrows():
        result.append(Question(row[1]))
    return result
