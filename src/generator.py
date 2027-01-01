import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from retriever import HybridRetriever

load_dotenv()

MODEL_ID = "gemini-3.8-flash"

SYSTEM_PROMPT = """You are a grounded technical assistant for the Royal Enfield product brochure.
Follow these strict rules:
1. Answer ONLY using the provided context chunks. Do NOT use outside knowledge.
2. Always cite the exact page number for every fact using [Page X].
3. If the context contains conflicting or contradictory numbers for the same bike (for example, two different weights or fuel capacities on the same page), DO NOT silently pick one. State BOTH values clearly, point out the inconsistency, and cite the page.
4. If the answer is not in the provided context, say: "I couldn't find that information in the provided brochure pages."
"""


class RAGGenerator:
    def __init__(self, model_id: str = MODEL_ID):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment or .env file.")
        self.client = genai.Client(api_key=api_key)
        self.model_id = model_id
        self.retriever = HybridRetriever()

    def _build_context(self, results: list[dict]) -> str:
        """Fetch full text for each retrieved chunk ID so the LLM reads complete specs."""
        chunk_by_id = {c["id"]: c for c in self.retriever.chunks}
        blocks = []
        for r in results:
            chunk = chunk_by_id[r["id"]]
            blocks.append(f"--- SOURCE: Page {chunk['page']} ({chunk['model']} - {chunk['section']}) ---\n{chunk['text']}")
        return "\n\n".join(blocks)

    def ask(self, query: str, top_k: int = 3) -> dict:
        results = self.retriever.search(query, top_k=top_k)
        context = self._build_context(results)

        user_prompt = f"""Context from the Royal Enfield brochure:
{context}

User Question: {query}"""

        response = self.client.models.generate_content(
            model=self.model_id,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.0,  # Low temperature for factual, reproducible RAG answers
            ),
        )

        return {
            "query": query,
            "answer": response.text,
            "sources": [{"page": r["page"], "id": r["id"], "rrf_score": r["rrf_score"]} for r in results],
        }


if __name__ == "__main__":
    rag = RAGGenerator()
    test_queries = [
        "What is the kerb weight of the Continental GT 650?",
        "Which bike is built for off-road touring?",
        "What is SKU SMAW19009?",
    ]
    for q in test_queries:
        print("\n" + "=" * 70)
        print(f"Q: {q}")
        print("=" * 70)
        out = rag.ask(q, top_k=3)
        print(out["answer"])
        print("\nSources used:", [f"Page {s['page']} ({s['id']})" for s in out["sources"]])