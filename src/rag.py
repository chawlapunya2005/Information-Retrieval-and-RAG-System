
import os
import requests

from dotenv import load_dotenv
from src.hybrid_search import HybridSearch


load_dotenv()


class RAGSystem:

    def __init__(self, search_engine=None):

        print("Initializing RAG System...")

        # Reuse the existing search engine if provided.
        # Otherwise, create one for standalone use.
        self.search_engine = (
            search_engine
            if search_engine is not None
            else HybridSearch()
        )

        self.api_key = os.getenv("GEMINI_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Gemini API key not found. Check your .env file."
            )

        self.api_url = (
            "https://generativelanguage.googleapis.com/v1beta/"
            "models/gemini-3.5-flash:generateContent"
        )

        self.headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key
        }

        print("Gemini configured successfully!")
        print("RAG System initialized successfully!")

    def generate_answer(self, query, top_k=5, results=None):

        # Reuse retrieved results instead of searching again.
        if results is None:
            print("\nRetrieving relevant passages...")

            results = self.search_engine.search(
                query,
                top_k=top_k
            )

        if not results:
            return (
                "No relevant documents were found for your question.",
                []
            )

        # Keep only the passages that will actually be sent to Gemini.
        selected_results = results[:top_k]

        # Prepare context from the selected passages.
        context = ""

        for i, row in enumerate(selected_results, start=1):

            passage_text = str(row["text"])[:1500]

            context += (
                f"\n[Source {i}] "
                f"(Passage ID: {row['passage_id']}):\n"
                f"{passage_text}\n"
            )

        prompt = f"""
You are a question-answering assistant.

Answer the question using only the provided passages.

Instructions:
- Give a direct and clear answer.
- Use simple language.
- Organize the answer into short paragraphs or bullet points when useful.
- Combine information from sources when useful.
- Do not invent facts or use outside knowledge.
- Cite supporting information using [Source 1], [Source 2], etc.
- If the passages do not contain enough information, clearly say so.
- Write a complete answer.
- Avoid unnecessary repetition.

Retrieved passages:
{context}

Question:
{query}

Answer:
"""

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 2048
            }
        }

        try:

            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=60
            )

            response.raise_for_status()

            data = response.json()
            candidates = data.get("candidates", [])

            if not candidates:
                return (
                    "Gemini did not return an answer. Please try again.",
                    selected_results
                )

            candidate = candidates[0]

            parts = candidate.get(
                "content", {}
            ).get("parts", [])

            answer_parts = [
                part["text"]
                for part in parts
                if "text" in part
            ]

            answer = "\n".join(answer_parts).strip()

            if not answer:
                answer = "Gemini returned an empty answer."

            if candidate.get("finishReason") == "MAX_TOKENS":
                answer += (
                    "\n\nNote: The response reached the output token limit."
                )

            return answer, selected_results

        except requests.exceptions.Timeout:

            return (
                "Gemini API request timed out. Please try again.",
                selected_results
            )

        except requests.exceptions.HTTPError:

            try:
                error_message = response.json()["error"]["message"]
            except (ValueError, KeyError):
                error_message = response.text[:500]

            return (
                f"Gemini API Error: {error_message}",
                selected_results
            )

        except requests.exceptions.RequestException as error:

            return (
                f"Network error while contacting Gemini: {error}",
                selected_results
            )

        except (KeyError, IndexError, TypeError, ValueError):

            return (
                "Gemini returned an unexpected response.",
                selected_results
            )


if __name__ == "__main__":

    rag = RAGSystem()

    while True:

        question = input(
            "\nEnter your question (or type 'exit'): "
        )

        if question.lower().strip() == "exit":
            print("Thank you for using the IR system!")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        answer, sources = rag.generate_answer(question)

        print("\nGENERATED ANSWER")
        print(answer)

        print("\nSOURCE PASSAGES")

        for i, row in enumerate(sources, start=1):
            print(f"\n[Source {i}]")
            print("Passage ID:", row["passage_id"])
            print("Hybrid Score:", row["score"])
            print("Text:", row["text"])
