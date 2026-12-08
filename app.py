
import streamlit as st

from src.hybrid_search import HybridSearch
from src.rag import RAGSystem


st.set_page_config(
    page_title="IR and RAG System",
    page_icon="🔎",
    layout="wide"
)


@st.cache_resource
def load_systems():

    # Initialize retrieval models only once.
    search_engine = HybridSearch()

    # Give the same search engine to RAG.
    rag_system = RAGSystem(search_engine=search_engine)

    return search_engine, rag_system


st.title("Information Retrieval and RAG System")

st.subheader("LoTTE Technology Dataset")

st.write(
    "Search the LoTTE dataset using four retrieval methods "
    "and generate an answer using Gemini."
)

st.info(
    "Retrieval methods: TF-IDF, BM25, Semantic Search and Hybrid RRF"
)

query = st.text_input(
    "Enter your question:",
    placeholder="Example: How many devices can connect to Bluetooth?"
)

if st.button("Search", type="primary"):

    if not query.strip():

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner(
                "Searching passages and generating your answer..."
            ):

                search_engine, rag_system = load_systems()

                # 1. TF-IDF
                tfidf_results = search_engine.tfidf.search(
                    query, top_k=10
                )

                # 2. BM25
                bm25_results = search_engine.bm25.search(
                    query, top_k=10
                )

                # 3. Semantic Search
                semantic_results = search_engine.semantic.search(
                    query, top_k=10
                )

                # 4. Hybrid RRF
                hybrid_results = search_engine.combine_results(
                    tfidf_results,
                    bm25_results,
                    semantic_results,
                    top_k=10
                )

                # 5. Generate RAG answer using existing Hybrid results.
                answer, sources = rag_system.generate_answer(
                    query,
                    top_k=5,
                    results=hybrid_results
                )

            st.success("Search and answer generation completed!")

            # Display generated answer.
            st.header("Generated Answer")

            st.write(answer)

            # Display sources used by RAG.
            st.subheader("Sources Used for Answer")

            for i, source in enumerate(sources[:5], start=1):

                with st.expander(
                    f"Source {i} | Passage ID: {source['passage_id']}"
                ):

                    st.write(source["text"])

            st.divider()

            # Display all four retrieval methods.
            st.header("Retrieval Results Comparison")

            methods = [
                ("TF-IDF", tfidf_results),
                ("BM25", bm25_results),
                ("Semantic Search", semantic_results),
                ("Hybrid RRF", hybrid_results)
            ]

            tabs = st.tabs(
                [method[0] for method in methods]
            )

            for tab, (method_name, results) in zip(tabs, methods):

                with tab:

                    st.subheader(method_name)

                    st.write(
                        f"Retrieved {len(results)} passages."
                    )

                    if not results:

                        st.info("No relevant passages found.")

                    for rank, result in enumerate(results, start=1):

                        with st.expander(
                            f"Rank {rank} | "
                            f"Passage ID: {result['passage_id']} | "
                            f"Score: {result['score']:.4f}"
                        ):

                            st.write(result["text"])

        except Exception as error:

            st.error(f"An error occurred: {error}")


st.divider()

st.caption(
    "Information Retrieval and RAG Project | "
    "Dataset: LoTTE Technology"
)
