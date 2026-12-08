
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

from src.hybrid_search import HybridSearch


class RAGSystem:

    def __init__(self):
        print("Initializing RAG System...")

        # Step 1: Initialize Hybrid Search
        self.search_engine = HybridSearch()

        # Step 2: Load the FLAN-T5-small model
        model_name = "google/flan-t5-small"

        print("\nLoading FLAN-T5 model...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        print("\nRAG System initialized successfully!")

    def generate_answer(self, query, top_k=5):

        # Step 1: Retrieve relevant passages
        print("\nRetrieving relevant passages...")

        results = self.search_engine.search(query, top_k=top_k)

        # Step 2: Prepare context with source IDs
        context = ""

        for i, (_, row) in enumerate(results.iterrows(), start=1):

            context += (
                f"\nSource {i} "
                f"(Passage ID: {row['passage_id']}):\n"
                f"{row['text']}\n"
            )

        # Step 3: Prepare the prompt
        prompt = f"""
You are a helpful question-answering assistant.

Answer the user's question clearly and completely using
only the information in the provided context.

Instructions:
- Include all important information relevant to the question.
- Write in simple, understandable language.
- Combine information from the sources when useful.
- Do not give unrelated information.
- Do not make up facts.
- If the context does not contain enough information,
  say that the retrieved documents do not contain enough information.

Context:
{context}

Question: {query}

Answer:
"""

        # Step 4: Convert prompt into model input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True
        )

        # Step 5: Generate the answer
        with torch.no_grad():

            output = self.model.generate(
                **inputs,
                max_new_tokens=150,
                num_beams=4,
                repetition_penalty=1.2,
                no_repeat_ngram_size=2,
                early_stopping=True
            )

        answer = self.tokenizer.decode(
            output[0],
            skip_special_tokens=True
        )

        # Step 6: Return answer and retrieved sources
        return answer, results


if __name__ == "__main__":

    rag = RAGSystem()

    print("\n" + "=" * 50)
    print("WELCOME TO THE IR QUESTION ANSWERING SYSTEM")
    print("=" * 50)

    while True:

        question = input("\nEnter your question (or type 'exit' to stop): ")

        if question.lower().strip() == "exit":
            print("\nThank you for using the IR system!")
            break

        if not question.strip():
            print("\nPlease enter a question.")
            continue

        answer, sources = rag.generate_answer(question)

        print("\n" + "=" * 50)
        print("GENERATED ANSWER")
        print("=" * 50)

        print(answer)

        print("\n" + "=" * 50)
        print("SOURCE PASSAGES")
        print("=" * 50)

        for _, row in sources.iterrows():

            print("\nPassage ID:", row["passage_id"])
            print("Hybrid Score:", row["score"])
            print("Text:", row["text"])

        print("\n" + "=" * 50)
