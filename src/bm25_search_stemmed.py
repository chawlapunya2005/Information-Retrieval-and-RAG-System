
from rank_bm25 import BM25Okapi

from src.load_data import load_passages
from src.cache_utils import load_cache, save_cache
from src.preprocessing import preprocess_text


CACHE_PATH = "data/cache/bm25_stemmed_index.pkl"


class BM25StemmedSearch:

    def __init__(self, passages=None):

        print("Initializing Stemmed BM25 Search...")

        self.passages = (
            passages if passages is not None else load_passages()
        )

        self.bm25 = load_cache(CACHE_PATH)

        if self.bm25 is not None:

            print("Stemmed BM25 index loaded from cache!")

        else:

            print("\nBuilding Stemmed BM25 index...")
            print("This may take some time for 1.27 million passages.")

            tokenized_passages = []

            for i, passage in enumerate(self.passages):

                words = preprocess_text(passage["text"])
                tokenized_passages.append(words)

                if (i + 1) % 100000 == 0:
                    print("Processed:", i + 1, "passages")

            print("\nCreating BM25 index...")

            self.bm25 = BM25Okapi(tokenized_passages)

            print("\nSaving Stemmed BM25 index...")

            save_cache(CACHE_PATH, self.bm25)

            print("\nStemmed BM25 index created successfully!")

    def search(self, query, top_k=10):

        tokenized_query = preprocess_text(query)

        print("Processed stemmed query:", tokenized_query)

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

    search_engine = BM25StemmedSearch()

    query = input("\nEnter your question: ")

    results = search_engine.search(query)

    print("\nTop Stemmed BM25 Search Results:")

    for row in results:
        print("\nPassage ID:", row["passage_id"])
        print("Score:", row["score"])
        print("Text:", row["text"])
