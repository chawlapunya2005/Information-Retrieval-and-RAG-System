# Information Retrieval and RAG System

This project implements an information retrieval and retrieval-augmented generation (RAG) application using the LoTTE Technology dataset. It provides a Streamlit interface that compares:

- TF-IDF retrieval
- BM25 retrieval
- ONNX semantic retrieval
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- Gemini-generated answers based on retrieved passages

## Requirements

- Windows or another Python-capable operating system
- Python 3.12 recommended
- An internet connection for Gemini API requests
- A Google Gemini API key
- The LoTTE Technology dataset
- A compatible MiniLM ONNX model and its tokenizer
- Passage embeddings for the LoTTE collection

## Installation

From the project directory:

```powershell
python -m venv venv312
.\venv312\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

## Configure the Gemini API Key

Create a `.env` file in the project root if it does not already exist:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Do not commit the `.env` file or share the API key publicly.

## Run the Application

Activate the virtual environment and start Streamlit:

```powershell
.\venv312\Scripts\Activate.ps1
python -m streamlit run app.py
```

Open the URL displayed by Streamlit, normally:

```text
http://localhost:8501
```

Enter a question and select **Search**. The application will show the generated answer, source passages, and results from all four retrieval methods.

## Dataset

The GitHub repository does not include the dataset or model assets. Obtain the LoTTE Technology dataset from its official distribution or your project copy, then arrange the development split so these files exist:

```text
data/lotte/technology/dev/collection.tsv
data/lotte/technology/dev/qas.search.jsonl
```

If you already have the project's `lotte.tar.gz` archive, extract it from the project root:

```powershell
tar -xzf .\data\lotte.tar.gz -C .\data
```

The archive should create the `data/lotte/` folder. The search code builds the BM25 and SQLite TF-IDF indexes locally when their cached indexes are absent; first-time indexing can take a while.

## Semantic Search Model and Embeddings

The ONNX semantic retriever expects these local assets:

```text
models/all-MiniLM-L6-v2/model.onnx
models/all-MiniLM-L6-v2/tokenizer.json
data/embeddings/passages_0.npy
data/embeddings/passages_10000.npy
...additional passages_<offset>.npy files...
```

These large files are not included in the GitHub repository. Obtain the compatible ONNX model and tokenizer from the project assets. To generate passage embeddings locally instead of copying the `.npy` files, install Sentence Transformers and run the project's embedding generator:

```powershell
python -m pip install sentence-transformers
python -c "from src.semantic_search import SemanticSearch; SemanticSearch()"
```

Embedding generation downloads the `all-MiniLM-L6-v2` model and processes the full collection; it can require substantial time and disk space. The ONNX model and tokenizer are still required by the app even if you generate embeddings this way.

## GitHub and Local Configuration

The current `.gitignore` excludes `.env`, `__pycache__/`, `venv/`, and `venv312/`. Keep your Gemini API key in the local `.env` file and do not commit it. The dataset, ONNX model, and embedding files are also intentionally omitted from the repository; restore them locally before running the app.

## Command-Line Modules

Retrieval modules can also be run directly:

```powershell
python -m src.hybrid_search
python -m src.tfidf_search_sqlite
python -m src.rag
```

## Evaluation

Run the evaluation module from the project root:

```powershell
python -m src.evaluation
```

The evaluation module currently evaluates the first 10 queries in `data/lotte/technology/dev/qas.search.jsonl`. It writes `evaluation_results.csv` and `precision_recall_curve.png` in the project root.

## Troubleshooting

### Gemini API key not found

Ensure `.env` exists in the project root and contains:

```text
GEMINI_API_KEY=<your-key>
```

### Missing dataset or model files

Run the application from the project root so relative paths such as `data/lotte/` and `models/all-MiniLM-L6-v2/` resolve correctly.

### Missing Python packages

Install the project dependencies again:

```powershell
python -m pip install -r requirements.txt
```
