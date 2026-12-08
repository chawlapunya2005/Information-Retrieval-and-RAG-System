
import os
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from src.load_data import load_passages


MODEL_DIR = "models/all-MiniLM-L6-v2"
EMBEDDINGS_DIR = "data/embeddings"
CHUNK_SIZE = 10000
MAX_LENGTH = 256


class ONNXSemanticSearch:

    def __init__(self, passages=None):

        print("Initializing ONNX Semantic Search...")

        self.passages = (
            passages if passages is not None else load_passages()
        )

        print("\nLoading tokenizer...")

        self.tokenizer = Tokenizer.from_file(
            os.path.join(MODEL_DIR, "tokenizer.json")
        )

        self.tokenizer.enable_truncation(
            max_length=MAX_LENGTH
        )

        print("\nLoading ONNX model...")

        self.session = ort.InferenceSession(
            os.path.join(MODEL_DIR, "model.onnx"),
            providers=["CPUExecutionProvider"]
        )

        print("\nONNX Semantic Search initialized successfully!")

    def create_query_embedding(self, query):

        encoded = self.tokenizer.encode(query)

        inputs = {
            "input_ids": np.array(
                [encoded.ids], dtype=np.int64
            ),
            "attention_mask": np.array(
                [encoded.attention_mask], dtype=np.int64
            ),
            "token_type_ids": np.array(
                [encoded.type_ids], dtype=np.int64
            )
        }

        output = self.session.run(
            ["last_hidden_state"], inputs
        )[0]

        mask = np.array(
            [encoded.attention_mask], dtype=np.float32
        )

        # Mean pooling
        embedding = (
            (output * mask[:, :, None]).sum(axis=1)
            / mask.sum(axis=1)[:, None]
        )

        # Normalize query embedding
        embedding = embedding / (
            np.linalg.norm(
                embedding,
                axis=1,
                keepdims=True
            ) + 1e-12
        )

        return embedding

    def search(self, query, top_k=10):

        print("\nCreating query embedding...")

        query_embedding = self.create_query_embedding(query)

        print("\nSearching saved embedding chunks...")

        candidate_indices = []
        candidate_scores = []

        for start in range(0, len(self.passages), CHUNK_SIZE):

            end = min(
                start + CHUNK_SIZE,
                len(self.passages)
            )

            file_path = os.path.join(
                EMBEDDINGS_DIR,
                f"passages_{start}.npy"
            )

            embeddings = np.load(
                file_path,
                mmap_mode="r"
            )

            # Passage embeddings are already normalized.
            # Query embedding is also normalized.
            # Therefore, dot product directly gives cosine similarity.

            scores = np.dot(
                embeddings,
                query_embedding.T
            ).flatten()

            # Select top results from this chunk
            local_k = min(top_k, len(scores))

            local_indices = np.argpartition(
                scores,
                -local_k
            )[-local_k:]

            for index in local_indices:

                candidate_indices.append(
                    start + index
                )

                candidate_scores.append(
                    float(scores[index])
                )

        # Select global top-k from chunk candidates
        candidate_scores = np.array(candidate_scores)

        best_positions = np.argsort(
            candidate_scores
        )[::-1][:top_k]

        results = []

        for position in best_positions:

            index = candidate_indices[position]

            passage = self.passages[index].copy()

            passage["score"] = float(
                candidate_scores[position]
            )

            results.append(passage)

        return results


if __name__ == "__main__":

    search_engine = ONNXSemanticSearch()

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

        print("\nTop Semantic Search Results:")

        for row in results:

            print("\nPassage ID:", row["passage_id"])
            print("Score:", row["score"])
            print("Text:", row["text"])
