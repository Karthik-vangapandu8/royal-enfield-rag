import json
import re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("data/chunks.json")
EMBED_MODEL = "all-MiniLM-L6-v2"


def tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer for BM25 (keeps SKUs like jk19005 intact)."""
    return re.findall(r"[a-z0-9]+", text.lower())

STOPWORDS = {
    "which", "what", "who", "where", "when", "why", "how",
    "is", "are", "was", "were", "does", "do", "did", "has", "have",
    "the", "a", "an", "for", "of", "in", "on", "to", "and", "or",
    "royal", "enfield", "motorcycle", "motorcycles", "bike", "bikes",
}


def normalize_for_bm25(text: str) -> list[str]:
    """Normalize text for BM25: split number/unit pairs, hyphens, and drop filler words."""
    text = text.lower()
    text = re.sub(r"(\d)([a-z])", r"\1 \2", text)
    text = re.sub(r"[-/(),:;?]", " ", text)
    return [tok for tok in text.split() if tok not in STOPWORDS]


class HybridRetriever:
    def __init__(self, chunks_path: Path = CHUNKS_PATH):
        self.chunks = json.loads(chunks_path.read_text())
        self.texts = [c["text"] for c in self.chunks]

        # 1. Keyword index (BM25)
        tokenized_corpus = [normalize_for_bm25(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. Vector index (local sentence-transformers)
        self.model = SentenceTransformer(EMBED_MODEL, device="cpu")
        self.embeddings = self.model.encode(self.texts, normalize_embeddings=True)

    def search(self, query: str, top_k: int = 3, rrf_k: int = 60) -> list[dict]:
        """Combine BM25 and Vector rankings using Reciprocal Rank Fusion (RRF)."""
        # BM25 ranking
        tokenized_query = normalize_for_bm25(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_ranked = np.argsort(bm25_scores)[::-1]

        # Vector cosine similarity ranking
        q_emb = self.model.encode([query], normalize_embeddings=True)[0]
        vec_scores = self.embeddings @ q_emb
        vec_ranked = np.argsort(vec_scores)[::-1]

        # Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        for rank, idx in enumerate(bm25_ranked):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(vec_ranked):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)

        top_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append({
                "id": chunk["id"],
                "page": chunk["page"],
                "model": chunk["model"],
                "section": chunk["section"],
                "rrf_score": round(rrf_scores[idx], 5),
                "bm25_score": round(float(bm25_scores[idx]), 3),
                "vec_score": round(float(vec_scores[idx]), 3),
                "preview": chunk["text"][:160].replace("\n", " ") + "...",
            })
        return results


if __name__ == "__main__":
    retriever = HybridRetriever()
    test_queries = [
        "What is the kerb weight of the Continental GT 650?",
        "Which bike is built for off-road touring?",
        "What is SKU SMAW19009?",
    ]
    for q in test_queries:
        print(f"\nQuery: {q}")
        print("-" * 60)
        for r in retriever.search(q, top_k=3):
            print(
                f"  [{r['id']}] page={r['page']} | "
                f"rrf={r['rrf_score']} (bm25={r['bm25_score']}, vec={r['vec_score']})"
            )