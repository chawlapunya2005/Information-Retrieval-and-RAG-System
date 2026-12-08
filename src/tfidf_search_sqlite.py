
import os
import csv
import math
import sqlite3
import heapq

from collections import Counter, defaultdict
from functools import lru_cache

from src.preprocessing import preprocess_text


DATASET_PATH = "data/lotte/technology/dev/collection.tsv"

# Separate database. The old database is preserved.
DB_PATH = "data/cache/tfidf_stemmed_inverted_csv.sqlite"


class TFIDFSQLiteSearch:

    def __init__(self, database_path=DB_PATH, max_documents=None):

        print("Initializing SQLite TF-IDF Search...")

        self.database_path = database_path
        self.max_documents = max_documents

        os.makedirs(os.path.dirname(database_path), exist_ok=True)

        self.connection = sqlite3.connect(database_path)

        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute("PRAGMA cache_size=-50000")

        self.create_tables()
        self.create_or_load_index()

    # --------------------------------------------------
    # 1. CREATE DATABASE TABLES
    # --------------------------------------------------

    def create_tables(self):

        cursor = self.connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS term_stats (
                term TEXT PRIMARY KEY,
                df INTEGER NOT NULL,
                idf REAL NOT NULL
            ) WITHOUT ROWID
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS postings (
                term TEXT NOT NULL,
                document_id INTEGER NOT NULL,
                tf REAL NOT NULL,
                PRIMARY KEY (term, document_id)
            ) WITHOUT ROWID
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS document_norms (
                document_id INTEGER PRIMARY KEY,
                norm REAL NOT NULL
            )
        """)

        # Store complete passage text directly.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS passages (
                document_id INTEGER PRIMARY KEY,
                passage_id INTEGER NOT NULL,
                text TEXT NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        self.connection.commit()

    # --------------------------------------------------
    # 2. LOAD EXISTING INDEX OR BUILD NEW INDEX
    # --------------------------------------------------

    def create_or_load_index(self):

        cursor = self.connection.cursor()

        status = cursor.execute(
            "SELECT value FROM metadata WHERE key = 'build_complete'"
        ).fetchone()

        if status is not None and status[0] == "1":

            row = cursor.execute(
                "SELECT value FROM metadata WHERE key = 'total_documents'"
            ).fetchone()

            self.total_documents = int(row[0])

            print("Existing SQLite index loaded successfully!")
            print("Total indexed passages:", self.total_documents)

            return

        if status is not None:

            raise RuntimeError(
                "An incomplete index exists. Please check before rebuilding."
            )

        existing_postings = cursor.execute(
            "SELECT COUNT(*) FROM postings"
        ).fetchone()[0]

        existing_passages = cursor.execute(
            "SELECT COUNT(*) FROM passages"
        ).fetchone()[0]

        if existing_postings > 0 or existing_passages > 0:

            raise RuntimeError(
                "An incomplete index exists. Please check before rebuilding."
            )

        self.build_index()

    # --------------------------------------------------
    # 3. BUILD THE INVERTED INDEX
    # --------------------------------------------------

    def build_index(self):

        print("\nBuilding corrected SQLite inverted index...")
        print("Reading complete CSV records.")
        print("The complete dataset will not be loaded into RAM.")

        cursor = self.connection.cursor()

        # ----------------------------------------------
        # PASS 1: SAVE PASSAGES AND CALCULATE DF
        # ----------------------------------------------

        print("\nPass 1: Saving passages and calculating DF...")

        document_frequency = defaultdict(int)

        passage_batch = []

        self.total_documents = 0
        doc_id = 0

        with open(
            DATASET_PATH,
            "r",
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.reader(file, delimiter="\t")

            for row in reader:

                if (
                    self.max_documents is not None
                    and doc_id >= self.max_documents
                ):
                    break

                if len(row) < 2:
                    continue

                try:
                    passage_id = int(row[0])
                except ValueError:
                    continue

                text = row[1]

                words = preprocess_text(text)

                for word in set(words):
                    document_frequency[word] += 1

                passage_batch.append(
                    (doc_id, passage_id, text)
                )

                doc_id += 1
                self.total_documents += 1

                # Save in batches to control RAM usage.
                if len(passage_batch) >= 5000:

                    cursor.executemany(
                        "INSERT INTO passages VALUES (?, ?, ?)",
                        passage_batch
                    )

                    cursor.executemany("""
                        INSERT INTO term_stats (term, df, idf)
                        VALUES (?, ?, ?)
                        ON CONFLICT(term)
                        DO UPDATE SET df = df + excluded.df
                    """, [
                        (word, count, 0)
                        for word, count in document_frequency.items()
                    ])

                    self.connection.commit()

                    passage_batch.clear()
                    document_frequency.clear()

                if self.total_documents % 100000 == 0:

                    print("Processed:", self.total_documents)

        # Save remaining records.
        if passage_batch:

            cursor.executemany(
                "INSERT INTO passages VALUES (?, ?, ?)",
                passage_batch
            )

        if document_frequency:

            cursor.executemany("""
                INSERT INTO term_stats (term, df, idf)
                VALUES (?, ?, ?)
                ON CONFLICT(term)
                DO UPDATE SET df = df + excluded.df
            """, [
                (word, count, 0)
                for word, count in document_frequency.items()
            ])

        self.connection.commit()

        print("\nTotal complete passages processed:", self.total_documents)

        # ----------------------------------------------
        # CALCULATE IDF
        # ----------------------------------------------

        print("\nCalculating IDF values...")

        cursor.execute("""
            UPDATE term_stats
            SET idf = ln(1.0 * (? + 1) / (df + 1)) + 1
        """, (self.total_documents,))

        self.connection.commit()

        # ----------------------------------------------
        # PASS 2: BUILD POSTINGS AND DOCUMENT NORMS
        # ----------------------------------------------

        print("\nPass 2: Building inverted index postings...")

        idf_cursor = self.connection.cursor()

        @lru_cache(maxsize=50000)
        def get_idf(term):

            row = idf_cursor.execute(
                "SELECT idf FROM term_stats WHERE term = ?",
                (term,)
            ).fetchone()

            if row is None:
                return 0.0

            return row[0]

        posting_batch = []
        norm_batch = []

        doc_id = 0

        with open(
            DATASET_PATH,
            "r",
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.reader(file, delimiter="\t")

            for row in reader:

                if (
                    self.max_documents is not None
                    and doc_id >= self.max_documents
                ):
                    break

                if len(row) < 2:
                    continue

                words = preprocess_text(row[1])

                counts = Counter(words)
                total_words = len(words)

                squared_norm = 0.0

                if total_words > 0:

                    for word, count in counts.items():

                        tf = count / total_words
                        idf = get_idf(word)

                        if idf == 0:
                            continue

                        posting_batch.append(
                            (word, doc_id, tf)
                        )

                        weight = tf * idf
                        squared_norm += weight ** 2

                norm_batch.append(
                    (doc_id, math.sqrt(squared_norm))
                )

                doc_id += 1

                # Flush batches to SQLite.
                if len(norm_batch) >= 5000:

                    if posting_batch:

                        cursor.executemany(
                            "INSERT INTO postings VALUES (?, ?, ?)",
                            posting_batch
                        )

                    cursor.executemany(
                        "INSERT INTO document_norms VALUES (?, ?)",
                        norm_batch
                    )

                    self.connection.commit()

                    posting_batch.clear()
                    norm_batch.clear()

                if doc_id % 100000 == 0:

                    print("Indexed:", doc_id)

        # Save remaining records.
        if posting_batch:

            cursor.executemany(
                "INSERT INTO postings VALUES (?, ?, ?)",
                posting_batch
            )

        if norm_batch:

            cursor.executemany(
                "INSERT INTO document_norms VALUES (?, ?)",
                norm_batch
            )

        if doc_id != self.total_documents:

            raise RuntimeError(
                "Passage count differs between the two indexing passes."
            )

        self.connection.commit()
        idf_cursor.close()

        # ----------------------------------------------
        # MARK INDEX COMPLETE
        # ----------------------------------------------

        cursor.execute(
            "INSERT INTO metadata VALUES (?, ?)",
            ("total_documents", str(self.total_documents))
        )

        cursor.execute(
            "INSERT INTO metadata VALUES (?, ?)",
            ("build_complete", "1")
        )

        self.connection.commit()

        print("\nSQLite inverted index created successfully!")
        print("Total indexed passages:", self.total_documents)

    # --------------------------------------------------
    # 4. TF-IDF SEARCH
    # --------------------------------------------------

    def search(self, query, top_k=10):

        words = preprocess_text(query)
        counts = Counter(words)

        if not counts:
            return []

        cursor = self.connection.cursor()

        total_words = len(words)

        query_vector = {}
        idf_values = {}

        for word, count in counts.items():

            row = cursor.execute(
                "SELECT idf FROM term_stats WHERE term = ?",
                (word,)
            ).fetchone()

            if row is not None:

                tf = count / total_words

                query_vector[word] = tf * row[0]
                idf_values[word] = row[0]

        if not query_vector:
            return []

        query_norm = math.sqrt(
            sum(weight ** 2 for weight in query_vector.values())
        )

        document_scores = defaultdict(float)

        for word, query_weight in query_vector.items():

            idf = idf_values[word]

            postings_cursor = self.connection.cursor()

            postings_cursor.execute("""
                SELECT document_id, tf
                FROM postings
                WHERE term = ?
            """, (word,))

            for document_id, tf in postings_cursor:

                document_scores[document_id] += (
                    query_weight * tf * idf
                )

            postings_cursor.close()

        candidates = []

        for document_id, dot_product in document_scores.items():

            row = cursor.execute(
                "SELECT norm FROM document_norms WHERE document_id = ?",
                (document_id,)
            ).fetchone()

            if row is not None and row[0] > 0:

                score = dot_product / (query_norm * row[0])

                if score > 0:

                    candidates.append(
                        (document_id, score)
                    )

        top_results = heapq.nlargest(
            top_k,
            candidates,
            key=lambda item: item[1]
        )

        # Retrieve complete passage text from SQLite.
        results = []

        for document_id, score in top_results:

            row = cursor.execute("""
                SELECT passage_id, text
                FROM passages
                WHERE document_id = ?
            """, (document_id,)).fetchone()

            if row is None:
                continue

            passage_id, text = row

            results.append({
                "passage_id": passage_id,
                "text": text,
                "score": float(score)
            })

        return results

    # --------------------------------------------------
    # 5. CLOSE DATABASE
    # --------------------------------------------------

    def close(self):

        self.connection.close()


# --------------------------------------------------
# 6. RUN SEARCH DIRECTLY
# --------------------------------------------------

if __name__ == "__main__":

    search_engine = TFIDFSQLiteSearch()

    try:

        query = input("\nEnter your question: ")

        results = search_engine.search(query)

        print("\nTop Stemmed TF-IDF Results:")

        for result in results:

            print("\nPassage ID:", result["passage_id"])
            print("Score:", result["score"])
            print("Text:", result["text"])

    finally:

        search_engine.close()
