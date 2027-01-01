import os
import random
import time
from google import genai
from google.genai import errors, types

from retriever import HybridRetriever

SYSTEM_PROMPT = """You are a grounded technical assistant for the Royal Enfield product brochure.
Follow these strict rules:
1. Answer ONLY using the provided context chunks. Do NOT use outside knowledge or invent prices or competitor comparisons.
2. Always cite the exact page number for every fact using [Page X].
3. If the context contains conflicting or contradictory numbers for the same bike (for example, two different weights or fuel capacities on the same page), DO NOT silently pick one. State BOTH values clearly, point out the inconsistency, and cite the page.
4. For partially answerable questions (e.g., asking to compare Royal Enfield to another brand or cheaper bikes, which are not in the brochure): briefly state what the brochure does not cover (e.g., competitor brands or pricing), then answer the relevant part using the grounded facts from the provided context with [Page X] citations.
5. Only if NONE of the provided context is relevant to the question, say: "I couldn't find that information in the provided brochure pages."
"""


class RAGGenerator:
    def __init__(
        self,
        model: str = "gemini-3.8-flash",
        api_key: str | None = None,
    ):
        self.model = model
        self.client = genai.Client(api_key=api_key or os.getenv("GEMINI_API_KEY"))
        self.retriever = HybridRetriever()

    def _generate_with_retry(
        self,
        prompt: str,
        max_retries: int = 4,
        base_delay: float = 2.0,
    ) -> str:
        """Call Gemini with exponential backoff + jitter for transient 429/503 errors."""
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.1,
                    ),
                )
                return response.text or ""
            except errors.APIError as e:
                is_retryable = e.code in (429, 503)
                if not is_retryable or attempt == max_retries - 1:
                    raise

                # Exponential backoff: ~2s, ~4s, ~8s + small jitter
                delay = (base_delay * (2 ** attempt)) + random.uniform(0, 0.5)
                print(
                    f"[Retry {attempt + 1}/{max_retries - 1}] "
                    f"API {e.code} error; waiting {delay:.1f}s..."
                )
                time.sleep(delay)

        return ""

    def ask(self, query: str, top_k: int = 5) -> dict:
        hits = self.retriever.search(query, top_k=top_k)

        context_blocks = [
            f"[Page {h['page']} | ID: {h['id']}]\n{h['text']}"
            for h in hits
        ]
        context = "\n\n---\n\n".join(context_blocks)

        user_prompt = (
            f"Context from the Royal Enfield brochure:\n\n{context}\n\n"
            f"Question: {query}\n"
            f"Answer clearly using only the context above:"
        )

        answer = self._generate_with_retry(user_prompt)
        sources = [
            {
                "page": h["page"],
                "id": h["id"],
                "rrf_score": round(h["rrf_score"], 5),
            }
            for h in hits
        ]

        return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    rag = RAGGenerator()
    test_query = "What colours are available for the Continental GT 650?"
    result = rag.ask(test_query)
    print(result["answer"])
    print("\nSources:", result["sources"])