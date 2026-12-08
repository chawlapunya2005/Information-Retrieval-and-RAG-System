
import re
import math
from collections import Counter, defaultdict

import numpy as np

from src.load_data import load_passages
from src.cache_utils import load_cache, save_cache


CACHE_PATH = "data/cache/tfidf_index.pkl"


class TFIDFSearch:

    def __init__(self, passages=None):

        print("Initializing TF-IDF Search...")

        self.passages = passages if passages is not None else load_passages()

        cached_data = load_cache(CACHE_PATH)

        if cached_data is not None:

            self.total_documents = cached_data["total_documents"]
            self.idf = cached_data["idf"]
            self.document_vectors = cached_data["document_vectors"]

            print("TF-IDF index loaded from cache!")

        else:

            print("\nBuilding TF-IDF index for the first time...")

            self.documents = []
            self.document_frequency = defaultdict(int)

            for passage in self.passages:

                words = re.findall(
                    r"\b[a-zA-Z0-9]+\b",
                    passage["text"].lower()
                )

                self.documents.append(words)

                for word in set(words):
                    self.document_frequency[word] += 1

            self.total_documents = len(self.documents)

            self.idf = {}

            for word, frequency in self.document_frequency.items():

                self.idf[word] = (
                    math.log(
                        (self.total_documents + 1) / (frequency + 1)
                    ) + 1
                )

            self.document_vectors = []

            for words in self.documents:

                word_counts = Counter(words)
                total_words = len(words)

                vector = {}

                if total_words > 0:

                    for word, count in word_counts.items():

                        tf = count / total_words
                        vector[word] = tf * self.idf[word]

                self.document_vectors.append(vector)

            save_cache(
                CACHE_PATH,
                {
                    "total_documents": self.total_documents,
                    "idf": self.idf,
                    "document_vectors": self.document_vectors
                }
            )

            print("TF-IDF index created successfully!")

    def search(self, query, top_k=10):

        query_words = re.findall(
            r"\b[a-zA-Z0-9]+\b",
            query.lower()
        )

        query_counts = Counter(query_words)
        total_words = len(query_words)

        query_vector = {}

        if total_words > 0:

            for word, count in query_counts.items():

                if word in self.idf:

                    tf = count / total_words
                    query_vector[word] = tf * self.idf[word]

        query_norm = math.sqrt(
            sum(value ** 2 for value in query_vector.values())
        )

        if query_norm == 0:
            return []

        scores = np.zeros(self.total_documents)

        for index, document_vector in enumerate(self.document_vectors):

            dot_product = sum(
                query_vector.get(word, 0) * value
                for word, value in document_vector.items()
            )

            document_norm = math.sqrt(
                sum(value ** 2 for value in document_vector.values())
            )

            if document_norm > 0:

                scores[index] = (
                    dot_product / (query_norm * document_norm)
                )

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for index in top_indices:

            if scores[index] <= 0:
                continue

            passage = self.passages[index].copy()
            passage["score"] = float(scores[index])

            results.append(passage)

        return results


if __name__ == "__main__":

    search_engine = TFIDFSearch()

    query = input("\nEnter your question: ")

    results = search_engine.search(query)

    print("\nTop search results:")

    for row in results:
        print("\nPassage ID:", row["passage_id"])
        print("Score:", row["score"])
        print("Text:", row["text"])
