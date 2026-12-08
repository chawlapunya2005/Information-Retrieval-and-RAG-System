
import re
from rank_bm25 import BM25Okapi

from src.load_data import load_passages
from src.cache_utils import load_cache, save_cache


CACHE_PATH = "data/cache/bm25_index.pkl"

# Common words that usually add little meaning to a search query
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "does", "do", "did", "how", "what", "which",
    "who", "when", "where", "why", "to", "of",
    "in", "on", "at", "for", "and", "or", "but",
    "with", "from", "by", "it", "this", "that"
}


def preprocess_text(text):

    # Convert to lowercase and extract words without punctuation
    words = re.findall(r"\b[a-z0-9]+\b", text.lower())

    # Remove common words
    words = [
        word for word in words
        if word not in STOPWORDS
    ]

    return words


class BM25Search:

    def __init__(self, passages=None):

        print("Initializing BM25 Search...")

        self.passages = (
            passages if passages is not None else load_passages()
        )

        self.bm25 = load_cache(CACHE_PATH)

        if self.bm25 is not None:

            print("BM25 index loaded from cache!")

        else:

            print("\nBuilding BM25 index for the first time...")

            tokenized_passages = [
                preprocess_text(passage["text"])
                for passage in self.passages
            ]

            self.bm25 = BM25Okapi(tokenized_passages)

            save_cache(CACHE_PATH, self.bm25)

            print("BM25 index created successfully!")

    def search(self, query, top_k=10):

        tokenized_query = preprocess_text(query)

        print("Processed query:", tokenized_query)

        scores = self.bm25.get_scores(tokenized_query)

        top_indices = scores.argsort()[::-1][:top_k]

        results = []

        for index in top_indices:

            if scores[index] <= 0:
                continue

            passage = self.passages[index].copy()
            passage["score"] = float(scores[index])

            results.append(passage)

        return results


if __name__ == "__main__":

    search_engine = BM25Search()

    query = input("\nEnter your question: ")

    results = search_engine.search(query)

    print("\nTop BM25 Search Results:")

    for row in results:
        print("\nPassage ID:", row["passage_id"])
        print("Score:", row["score"])
        print("Text:", row["text"])
