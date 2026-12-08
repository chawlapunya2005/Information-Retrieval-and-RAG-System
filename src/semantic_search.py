
import os
import numpy as np
from sentence_transformers import SentenceTransformer

from src.load_data import load_passages


EMBEDDINGS_DIR = "data/embeddings"
CHUNK_SIZE = 10000


class SemanticSearch:

    def __init__(self):
        print("Initializing Semantic Search...")

        self.passages = load_passages()

        print("\nLoading Sentence Transformer model...")

        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        print("\nChecking saved embeddings...")

        self.generate_embeddings()

        print("\nSemantic Search model is ready!")

    def generate_embeddings(self):

        total = len(self.passages)

        os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

        print("\nChecking embedding chunks...")

        for start in range(0, total, CHUNK_SIZE):

            end = min(start + CHUNK_SIZE, total)

            file_path = os.path.join(
                EMBEDDINGS_DIR,
                f"passages_{start}.npy"
            )

            if os.path.exists(file_path):
                print(f"Already saved: passages {start} to {end}")
                continue

            print(f"\nProcessing passages {start} to {end}")

            texts = [
                passage["text"]
                for passage in self.passages[start:end]
            ]

            embeddings = self.model.encode(
                texts,
                batch_size=128,
                show_progress_bar=True,
                convert_to_numpy=True
            )

            np.save(file_path, embeddings)

            print("Saved:", file_path)

    def search(self, query, top_k=10):

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True
        )

        query_norm = np.linalg.norm(query_embedding)

        all_scores = np.zeros(len(self.passages))

        for start in range(0, len(self.passages), CHUNK_SIZE):

            end = min(start + CHUNK_SIZE, len(self.passages))

            file_path = os.path.join(
                EMBEDDINGS_DIR,
                f"passages_{start}.npy"
            )

            embeddings = np.load(file_path, mmap_mode="r")

            # Calculate cosine similarity using NumPy
            document_norms = np.linalg.norm(
                embeddings,
                axis=1
            )

            dot_products = np.dot(
                embeddings,
                query_embedding.T
            ).flatten()

            scores = np.zeros(len(embeddings))

            valid = document_norms > 0

            if query_norm > 0:
                scores[valid] = (
                    dot_products[valid] /
                    (document_norms[valid] * query_norm)
                )

            all_scores[start:end] = scores

        top_indices = np.argsort(all_scores)[::-1][:top_k]

        results = []

        for index in top_indices:

            passage = self.passages[index].copy()

            passage["score"] = float(all_scores[index])

            results.append(passage)

        return results


if __name__ == "__main__":

    search_engine = SemanticSearch()

    query = input("\nEnter your question: ")

    results = search_engine.search(query)

    print("\nTop search results:")

    for row in results:
        print("\nPassage ID:", row["passage_id"])
        print("Score:", row["score"])
        print("Text:", row["text"])
