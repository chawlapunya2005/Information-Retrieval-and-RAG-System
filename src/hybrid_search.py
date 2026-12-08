
from src.bm25_search import BM25Search
from src.onnx_semantic_search import ONNXSemanticSearch
from src.tfidf_search_sqlite import TFIDFSQLiteSearch


class HybridSearch:

    def __init__(self, passages=None):

        print("Initializing Hybrid Search...")

        print("\nInitializing SQLite Stemmed TF-IDF...")
        self.tfidf = TFIDFSQLiteSearch()

        print("\nLoading passages for BM25 and Semantic Search...")

        if passages is None:
            from src.load_data import load_passages
            passages = load_passages()

        self.bm25 = BM25Search(passages)
        self.semantic = ONNXSemanticSearch(passages)

        print("\nAll three retrieval models initialized!")
        print("Hybrid Search is ready!")

    def combine_results(
        self,
        tfidf_results,
        bm25_results,
        semantic_results,
        top_k=10
    ):

        # Reciprocal Rank Fusion
        rrf_scores = {}
        passages_by_id = {}

        k = 60

        retrieval_results = [
            tfidf_results,
            bm25_results,
            semantic_results
        ]

        for model_results in retrieval_results:

            for rank, row in enumerate(model_results, start=1):

                pid = row["passage_id"]

                rrf_scores[pid] = (
                    rrf_scores.get(pid, 0)
                    + 1 / (k + rank)
                )

                # Keep the passage text returned by the models.
                passages_by_id[pid] = row

        ranked_passages = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        results = []

        for pid, score in ranked_passages:

            passage = passages_by_id[pid].copy()
            passage["score"] = score

            results.append(passage)

        return results

    def search(self, query, top_k=10):

        candidate_k = 100

        print("\nSearching using Stemmed SQLite TF-IDF...")

        tfidf_results = self.tfidf.search(
            query,
            top_k=candidate_k
        )

        print("\nSearching using BM25...")

        bm25_results = self.bm25.search(
            query,
            top_k=candidate_k
        )

        print("\nSearching using ONNX Semantic Search...")

        semantic_results = self.semantic.search(
            query,
            top_k=candidate_k
        )

        return self.combine_results(
            tfidf_results,
            bm25_results,
            semantic_results,
            top_k=top_k
        )

    def close(self):

        self.tfidf.close()


if __name__ == "__main__":

    search_engine = HybridSearch()

    try:

        while True:

            query = input(
                "\nEnter your question (or type 'exit'): "
            )

            if query.lower().strip() == "exit":
                break

            if not query.strip():
                print("Please enter a question.")
                continue

            results = search_engine.search(query)

            print("\nTop Hybrid Search Results:")

            for row in results:

                print("\nPassage ID:", row["passage_id"])
                print("Hybrid Score:", row["score"])
                print("Text:", row["text"])

    finally:

        search_engine.close()
