class Question:
    def __init__(self, data: dict):
        try:
            self.idx = data["idx"]
            self.question = data["question"]
            self.a1 = data["1"]
            self.a2 = data["2"]
            self.a3 = data["3"]
            self.a4 = data["4"]
        except:
            raise Exception("Неправильный формат вопроса!!!")

