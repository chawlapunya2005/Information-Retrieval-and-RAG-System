
from src.load_data import load_passages
from src.tfidf_search import TFIDFSearch
from src.bm25_search import BM25Search
from src.onnx_semantic_search import ONNXSemanticSearch


# Load dataset once
passages = load_passages()

# Initialize all three retrieval models
tfidf = TFIDFSearch(passages)
bm25 = BM25Search(passages)
semantic = ONNXSemanticSearch(passages)

query = "How does Bluetooth work?"

models = [
    ("TF-IDF", tfidf),
    ("BM25", bm25),
    ("Semantic Search", semantic)
]

# Test each model separately
for model_name, model in models:

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    results = model.search(query, top_k=5)

    for rank, row in enumerate(results, start=1):

        print("\nRank:", rank)
        print("Passage ID:", row["passage_id"])
        print("Score:", row["score"])
        print("Text:", row["text"])
