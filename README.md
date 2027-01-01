# Royal Enfield Product Brochure — Production RAG Pipeline

A grounded Retrieval-Augmented Generation (RAG) system built over the Royal Enfield product brochure PDF. Designed with engineering rigor: hybrid retrieval (BM25 + Sentence Transformers fused via Reciprocal Rank Fusion), strict page-level citations, resilient API retry logic, and systematic query-by-query evaluation.

---

## Architecture

```text
PDF Brochure ──► Chunking (data/chunks.json)
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
  BM25 (Lexical)              Sentence Transformers (Dense)
  + normalize_for_bm25()      (Semantic Embeddings)
        └───────────────┬───────────────┘
                        ▼
        Reciprocal Rank Fusion (RRF) — top_k=5
                        │
                        ▼
        RAGGenerator (gemini-3.8-flash, temperature=0.1)
        + Exponential Backoff & Jitter (429 / 503)
        + Strict Grounded SYSTEM_PROMPT ([Page X] citations)
```

---

## Engineering Errors & How We Solved Them

Every gap below was uncovered through real query testing rather than guesswork.

| # | Category | Error / Failure Mode | Root Cause | Solution Implemented | Verified Result |
|---|---|---|---|---|---|
| 1 | **Lexical Retrieval (BM25)** | Q2 (*"648cc parallel-twin engine"*) missed Page 22 at `top_k=3`. | Tokenization mismatch: PDF wrote `648 cc parallel twin` (with spaces), while query used `648cc parallel-twin`. BM25 splits on whitespace, causing zero exact token overlap. | Added `normalize_for_bm25()` in `src/retriever.py` to split digits from letters (`re.sub(r"(\d)([a-z])", r"\1 \2", text)`) and replace hyphens/punctuation with spaces. | Improved matching on unit/number queries across brochure spec sheets. |
| 2 | **Domain Noise in BM25** | Even after unit normalization, Page 22 still ranked **#8** on Q2. | Common filler and brand words (`"which"`, `"royal"`, `"enfield"`, `"motorcycle"`) appeared across almost every page, allowing short marketing pages (`p02`, `p03`, `p17`) to outscore dense spec sheets (`p22`). | Added a domain-specific `STOPWORDS` filter inside `normalize_for_bm25()` removing question words and brochure-wide brand terms (`"royal"`, `"enfield"`, `"motorcycle"`, etc.). | Page 22 jumped from **#8 → #5**. |
| 3 | **Context Window Clipping** | Q2 (`p22` at #5) and Q4 (`p26` at #4) both failed to reach the LLM. | Default `top_k=3` cut off relevant specification pages sitting just outside the top 3 results. | Increased default retrieval depth from `top_k=3` to `top_k=5` in `src/generator.py` (`ask(query, top_k=5)`). | Both **Q2** (`[Page 22]`) and **Q4** (`[Page 26]`) flipped from FAIL to **PASS**. |
| 4 | **PDF Text Extraction Artifact** | Q4 returned `"Ventura Blueblack Magic"` as a single colour name. | Raw PDF parsing merged two adjacent colour labels (`VENTURA BLUE` + `BLACK MAGIC`) without a space (`VENTURA BLUEBLACK MAGIC`). Similar merges appeared on `p18` (`LAKE BLUESNOW WHITE`) and `p22` (`Mark threeBaker Express`). | Documented as an upstream data-quality limitation; future fix involves layout-aware PDF extraction or post-processing. | Grounded citation still verified on `[Page 26]`. |
| 5 | **API Resilience (`503` / `429`)** | Batch test runs crashed mid-execution on `503 UNAVAILABLE` and `429 RESOURCE_EXHAUSTED` spikes. | Unguarded `generate_content()` calls failed immediately on transient server overload or rate-limit bursts. | Added `_generate_with_retry()` in `src/generator.py` with **exponential backoff + random jitter** (`2s, 4s, 8s + uniform(0, 0.5)`), retrying only on retryable codes `(429, 503)` and failing fast on `400`/`401`. | Successfully recovered from transient `503` spikes during evaluation. |
| 6 | **Daily Free-Tier Quota (`429`)** | Q10 crashed after hitting `GenerateRequestsPerDayPerProjectPerModel-FreeTier` (`limit: 20` requests/day). | Retrying a *daily* quota exhaustion error behaves identically to a temporary rate limit in the current handler, burning retry delay without succeeding. | Documented the distinction between *per-minute* rate limits (retryable) and *daily* quotas (non-retryable). Shifted Q10–Q13 evaluation to local-only `HybridRetriever` testing (**0 API cost**). | Enabled zero-cost semantic debugging of retrieval quality. |
| 7 | **Over-Strict Refusal Prompt** | Partially answerable questions (e.g., comparing Royal Enfield to outside brands) were over-refused. | Original system prompt lacked nuanced handling for mixed in-scope/out-of-scope buyer questions. | Upgraded `SYSTEM_PROMPT` to explicitly instruct the model to state what the brochure does *not* cover, then answer the relevant grounded part with `[Page X]` citations, and flag contradictory values on the same page. | Cleaner, honest partial answers without hallucinating competitor specs. |
| 8 | **Global Aggregation Gap** | Q9 (*"most powerful engine among the models described"*) answered Bullet 500 / Classic 500 (`27.2 bhp`) instead of the 650 Twins. | Standard `top_k=5` retrieval is designed for single-fact lookup, not global comparisons across all models. Pages `p22` and `p26` never entered context, so Gemini honestly reported only the two power ratings it saw (`p6`, `p14`). | Identified as an architectural limitation for future work: query routing to fetch *all* `specifications` chunks (or a structured spec table) for superlative/comparison queries. | Verified zero hallucination; root cause isolated to retrieval scope. |
| 9 | **Accent Normalization** | Q11 (*"café-racer styling"*) ranked the Continental GT 650 (`p25`) at **#5**. | Accented `é` in `"café-racer"` did not match plain `"cafe"` in BM25 lexical tokenization. | Logged as next quick fix: add Unicode accent folding (`unicodedata.normalize("NFKD", text)`) inside `normalize_for_bm25()`. | Local retrieval confirmed embeddings still rescued `p25` at #5. |

---

## Full Evaluation Log (Q1–Q13)

### End-to-End RAG Tests (Q1–Q9)

| # | Test Query | Retrieved Pages | Verdict | Engineering Note |
|---|---|---|---|---|
| Q1 | *Himalayan engine and maximum power* | `p18`, `p6`, `p17` | **PASS** | Retry logic recovered after transient `503 ServerError`; accurate specs cited from `[Page 18]`. |
| Q2 | *Which motorcycle has a 648cc parallel-twin engine?* | `p3`, `p14`, `p6`, `p25`, `p22` | **PASS (Fixed)** | Initially missed at `top_k=3` (ranked #8). Unit normalization + hyphen splitting + stopword removal moved `p22` to #5; `top_k=5` brought it into context. |
| Q3 | *Fuel tank capacity of the Interceptor 650* | `p22`, `p21`, `p26` | **PASS** | Exact match (`13.7 Ltr`) cited from `[Page 22]`. |
| Q4 | *Colours available for the Continental GT 650* | `p25`, `p24`, `p27`, `p26`, `p22` | **PASS (Fixed)** | Initially missed at `top_k=3`. Increasing to `top_k=5` pulled `p26` in at #4. PDF merge artifact noted on `VENTURA BLUEBLACK MAGIC`. |
| Q5 | *Does the Bullet support electric starting?* | `p6`, `p5`, `p9` | **PASS (Partial)** | Correctly cited Bullet 500 (`Electric/Kick`, `[Page 6]`); did not disambiguate Bullet Trials Works Replica. |
| Q6 | *Suspension system of the Himalayan* | `p17`, `p18`, `p16` | **PASS** | Complete front & rear suspension specs cited from `[Page 18]`. |
| Q7 | *Accessories available for the Interceptor* | `p23`, `p20`, `p22` | **PASS** | Pulled all 8 accessories accurately from `[Page 23]`. |
| Q8 | *Bike for roads as well as rough mountain terrain* | `p13`, `p2`, `p18`, `p14`, `p3` | **PASS** | Semantic search mapped `"rough mountain terrain"` cleanly to **Himalayan** (`p18`, `220 mm` ground clearance, dual-purpose tyres). |
| Q9 | *Most powerful engine among the models described* | `p3`, `p5`, `p6`, `p9`, `p14` | **FAIL (Aggregation Gap)** | `p22` and `p26` missed by `top_k=5`; model remained grounded and reported only `p6`/`p14` (`27.2 bhp`). |

### Local-Only Semantic Retrieval Tests (Q10–Q13, Zero API Cost)

| # | Test Query | Retrieved Pages (`top_k=5`) | Verdict | Retrieval Observation |
|---|---|---|---|---|
| Q10 | *Relaxed, upright riding position* | `p17`, `p18`, `p2`, `p13`, `p9` | **LIKELY PASS** | Correctly surfaced **Himalayan** (`p17`, `p18`) and **Classic 500** (`p13`). |
| Q11 | *Designed around café-racer styling* | `p10`, `p14`, `p28`, `p21`, `p25` | **PASS (#5)** | Found **Continental GT 650** (`p25`) at #5; accented `é` hindered BM25 lexical match. |
| Q12 | *Luggage-carrying capabilities for touring* | `p10`, `p18`, `p13`, `p15`, `p7` | **PARTIAL** | Found `p18`, `p15`, `p7`, but missed Himalayan (`p19`) and Interceptor (`p23`) accessory pages. |
| Q13 | *Twin-cylinder configuration* | `p25`, `p10`, `p14`, `p3`, `p26` | **PARTIAL** | Found Continental GT 650 (`p25`, `p26`), but missed **Interceptor 650 (`p22`)** because `"twin"` matched `"twin shock absorbers"` on `p10` and `p14`. |

---

## Key Project Files

- `src/retriever.py` — `HybridRetriever` combining BM25 (with `normalize_for_bm25` and `STOPWORDS`) + Sentence Transformers fused via RRF.
- `src/generator.py` — `RAGGenerator` wrapping `gemini-3.8-flash` (`top_k=5` default, `temperature=0.1`, `_generate_with_retry` exponential backoff with jitter, strict grounded `SYSTEM_PROMPT`).
- `data/chunks.json` — Pre-extracted brochure pages indexed for retrieval.

---

## Running Locally

```bash
export GEMINI_API_KEY="your_api_key_here"
python3 src/generator.py
```

### Zero-Cost Local Retrieval Check (No API Quota Used)

```bash
python3 -c '
import sys
sys.path.insert(0, "src")
from retriever import HybridRetriever

r = HybridRetriever()
for i, h in enumerate(r.search("648cc parallel-twin engine", top_k=5), 1):
    print("#" + str(i), "p" + str(h["page"]), h["id"])
'
```