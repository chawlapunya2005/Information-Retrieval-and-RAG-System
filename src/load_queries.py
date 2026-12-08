
import pandas as pd

# File paths
QUESTIONS_PATH = "data/lotte/technology/dev/questions.search.tsv"
QAS_PATH = "data/lotte/technology/dev/qas.search.jsonl"


def load_queries():

    print("Loading search questions...")

    # Load questions
    questions = pd.read_csv(
        QUESTIONS_PATH,
        sep="\t",
        header=None,
        names=["qid", "query"]
    )

    # Load relevance information
    qas = pd.read_json(QAS_PATH, lines=True)

    print("\nQuestions loaded:", len(questions))
    print("Relevance records loaded:", len(qas))

    print("\nFirst 5 questions:")
    print(questions.head())

    print("\nFirst 5 relevance records:")
    print(qas[["qid", "answer_pids"]].head())

    return questions, qas


if __name__ == "__main__":
    questions, qas = load_queries()

