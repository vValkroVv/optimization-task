import ast


def process_ast(string):
    return ast.literal_eval(string)


def last_problem(doc):
    return process_ast(doc["problems"])[-1]


def get_answer_option(problem):
    letter_to_num = {"A": 0, "B": 1, "C": 2, "D": 3}
    answer = letter_to_num[problem["answer"]]
    return problem["options"][answer]


def doc_to_choice(doc):
    problem = last_problem(doc)
    choices = [problem["options"][i] for i in range(4)]
    return choices


def doc_to_text(doc):
    text = "Article: " + doc["article"] + "\n\n"
    for problem in process_ast(doc["problems"])[:-1]:
        if problem["question"][-6:] == "  _  .":
            text += problem["question"][:-5] + get_answer_option(problem) + "\n"
        else:
            question = "Question: " + problem["question"] + "\n"
            answer = "Answer: " + get_answer_option(problem) + "\n"
            text += question + answer
    text += last_problem(doc)["question"]
    return text


def doc_to_target(doc):
    letter_to_num = {"A": 0, "B": 1, "C": 2, "D": 3}
    answer = letter_to_num[last_problem(doc)["answer"]]
    return answer


MAX_ARTICLE_DEMOS = 5


def _options_answer(doc):
    return doc["options"]["ABCD".index(doc["answer"])]


def process_docs_per_question(dataset):
    by_article = {}
    for doc in dataset:
        by_article.setdefault(doc["example_id"], []).append(doc)

    def add_demos(doc):
        others = [
            other
            for other in by_article[doc["example_id"]]
            if other["question"] != doc["question"]
        ]
        demos = "".join(
            f"Q: {other['question']}\nA: {_options_answer(other)}\n\n"
            for other in others[:MAX_ARTICLE_DEMOS]
        )
        return {"demos": demos}

    return dataset.map(add_demos)
