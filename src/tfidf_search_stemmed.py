
import math
from collections import Counter, defaultdict
import heapq

from src.load_data import load_passages
from src.cache_utils import load_cache, save_cache
from src.preprocessing import preprocess_text


# New cache: preserves your old TF-IDF index
CACHE_PATH = "data/cache/tfidf_stemmed_inverted_index.pkl"


class TFIDFSearch:

    def __init__(self, passages=None):

        print("Initializing TF-IDF Search...")

        self.passages = passages if passages is not None else load_passages()

        cached_data = load_cache(CACHE_PATH)

        if cached_data is not None:

            self.total_documents = cached_data["total_documents"]
            self.idf = cached_data["idf"]
            self.inverted_index = cached_data["inverted_index"]
            self.document_norms = cached_data["document_norms"]

            print("Stemmed TF-IDF inverted index loaded from cache!")

        else:

            print("\nBuilding stemmed TF-IDF inverted index...")
            print("This may take some time for 1.27 million passages.")

            self.total_documents = len(self.passages)

            document_frequency = defaultdict(int)

            # First pass: calculate document frequency
            print("\nStep 1: Calculating document frequencies...")

            for i, passage in enumerate(self.passages):

                words = preprocess_text(passage["text"])

                for word in set(words):
                    document_frequency[word] += 1

                if (i + 1) % 100000 == 0:
                    print("Processed:", i + 1, "passages")

            # Calculate IDF
            print("\nStep 2: Calculating IDF...")

            self.idf = {}

            for word, frequency in document_frequency.items():

                self.idf[word] = (
                    math.log(
                        (self.total_documents + 1) / (frequency + 1)
                    ) + 1
                )

            # Second pass: build inverted index
            print("\nStep 3: Building inverted index...")

            self.inverted_index = defaultdict(list)
            self.document_norms = []

            for i, passage in enumerate(self.passages):

                words = preprocess_text(passage["text"])

                word_counts = Counter(words)
                total_words = len(words)

                squared_norm = 0

                if total_words > 0:

                    for word, count in word_counts.items():

                        tf = count / total_words
                        weight = tf * self.idf[word]

                        self.inverted_index[word].append(
                            (i, weight)
                        )

                        squared_norm += weight ** 2

                self.document_norms.append(
                    math.sqrt(squared_norm)
                )

                if (i + 1) % 100000 == 0:
                    print("Indexed:", i + 1, "passages")

            # Save the new index
            print("\nSaving inverted index...")

            save_cache(
                CACHE_PATH,
                {
                    "total_documents": self.total_documents,
                    "idf": self.idf,
                    "inverted_index": dict(self.inverted_index),
                    "document_norms": self.document_norms
                }
            )

            print("\nStemmed TF-IDF inverted index created successfully!")

    def search(self, query, top_k=10):

        # Apply exactly the same preprocessing to the query
        query_words = preprocess_text(query)

        print("Processed query:", query_words)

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

        # Use the inverted index to score only matching documents
        document_scores = defaultdict(float)

        for word, query_weight in query_vector.items():

            postings = self.inverted_index.get(word, [])

            for document_id, document_weight in postings:

                document_scores[document_id] += (
                    query_weight * document_weight
                )

        # Calculate cosine similarity
        results_with_scores = []

        for document_id, dot_product in document_scores.items():

            document_norm = self.document_norms[document_id]

            if document_norm > 0:

                score = dot_product / (
                    query_norm * document_norm
                )

                if score > 0:

                    results_with_scores.append(
                        (document_id, score)
                    )

        # Select the highest scoring documents
        top_results = heapq.nlargest(
            top_k,
            results_with_scores,
            key=lambda item: item[1]
        )

        results = []

        for document_id, score in top_results:

            passage = self.passages[document_id].copy()
            passage["score"] = float(score)

            results.append(passage)

        return results


if __name__ == "__main__":

    search_engine = TFIDFSearch()

    query = input("\nEnter your question: ")

    results = search_engine.search(query)

    print("\nTop TF-IDF Search Results:")

    for row in results:

        print("\nPassage ID:", row["passage_id"])
        print("Score:", row["score"])
        print("Text:", row["text"])
