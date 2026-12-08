# CompareBite – Implementation Roadmap

**Project:** CompareBite – AI-Powered Restaurant Comparison Using Customer Reviews  
**Dataset:** [ManikaSaini/zomato-restaurant-recommendation](https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation)  
**Primary References:** [docs/architecture.md](architecture.md), [docs/probelm statement.txt](probelm%20statement.txt)

---

## Implementation Roadmap

```mermaid
flowchart LR
    P0["Phase 0<br/>Setup"] --> P1["Phase 1<br/>Load & Clean Data"]
    P1 --> P2["Phase 2<br/>Chunking"]
    P2 --> P3["Phase 3<br/>Embeddings & ChromaDB"]
    P3 --> P4["Phase 4<br/>Retrieval"]
    P4 --> P5["Phase 5<br/>Groq Generation"]
    P5 --> P6["Phase 6<br/>Guardrails"]
    P6 --> P7["Phase 7<br/>Streamlit UI"]
    P7 --> P8["Phase 8<br/>Testing"]
    P8 --> P9["Phase 9<br/>Deploy on Render"]
```

## Phase Summary

| Phase | Name | Primary Output | Dependencies | Est. Effort |
|---|---|---|---|---|
| 0 | Setup | `.venv`, `requirements.txt`, `.env`, `.gitignore` | None | 1–2 hrs |
| 1 | Load and Clean the Data | `data/zomato_clean.parquet`, `src/data_loader.py` | Phase 0 | 2–3 hrs |
| 2 | Chunking | `src/review_processor.py`, traceable review chunks | Phase 1 | 2–3 hrs |
| 3 | Embeddings and Vector Database | `src/vector_store.py`, persistent `chroma_db/` | Phase 2 | 2–3 hrs |
| 4 | Retrieval | `src/retriever.py` with metadata-filtered search | Phase 3 | 2–3 hrs |
| 5 | Generation with Groq | `src/comparator.py` with grounded prompts | Phase 4 | 3–4 hrs |
| 6 | Guardrails | `src/guardrails.py` enforcing all safety rules | Phase 5 | 2–3 hrs |
| 7 | UI | `app.py` (Streamlit side-by-side comparison + chat) | Phase 6 | 3–4 hrs |
| 8 | Testing | `tests/` suite + 20+ evaluation queries | Phase 7 | 3–4 hrs |
| 9 | Deploy on Render | Live public Render URL + env config | Phase 8 | 1–2 hrs |

---

## Free Tools and Resource Limitations

- **Approved Free Stack:** Python 3.11+, Streamlit Community Edition, Pandas, NumPy, FastEmbed (`BAAI/bge-small-en-v1.5` ONNX), ChromaDB (local persistent), Groq free-tier API, Hugging Face public dataset, GitHub, and Render free web service.
- **Prohibited / Avoided:** PyTorch, `sentence-transformers`, paid APIs, external review scraping, and unnecessary dependencies.
- **Memory & Storage:** Process embeddings in batches, persist ChromaDB locally, and account for Render's ephemeral filesystem on free-tier instances.
- **API Limits:** Handle Groq free-tier rate limits, timeouts, and transient errors gracefully with retries and clear user-facing fallback messages. Never commit `.env` or API keys to GitHub.

## Dataset Validation Rule

The dataset (`ManikaSaini/zomato-restaurant-recommendation`) **must** be inspected before finalizing implementation:
- **Verified Structure:** 51,717 rows, 17 columns (`name`, `rate`, `votes`, `location`, `rest_type`, `dish_liked`, `cuisines`, `approx_cost(for two people)`, `reviews_list`, etc.).
- **Review Availability:** `reviews_list` contains stringified `(rating_str, review_text)` tuples, enabling review-based RAG. However, some restaurants have empty `reviews_list` (`[]`) or fewer than 5 usable reviews; these must trigger insufficient-evidence warnings rather than fabricated conclusions.
- **Fallback:** If any subset or future dataset lacks review text, the system must rely only on structured metadata, clearly document the limitation, and never invent customer opinions.

---

## Phase 0 – Setup

- **Task:** Initialize the project repository, Python 3.11+ virtual environment, core dependencies, `.gitignore`, `.env.example`, and Groq free-tier API access.
- **Goal:** Establish a reproducible, secret-safe local development environment.
- **Tools:** Python 3.11+, `venv`, `pip`, `python-dotenv`, Git, Groq Console (free tier).
- **Dependencies:** None.
- **Estimated Effort:** 1–2 hours.
- **Implementation Steps:**
  1. Create project directories (`src/`, `tests/`, `data/`, `docs/`).
  2. Create and activate `.venv`.
  3. Create `requirements.txt` with lightweight dependencies (`pandas`, `numpy`, `datasets`, `fastembed`, `chromadb`, `groq`, `streamlit`, `python-dotenv`, `pytest`).
  4. Configure `.gitignore` to exclude `.venv/`, `.env`, `data/`, and `chroma_db/`.
  5. Obtain a free `GROQ_API_KEY` and store it in `.env` (never committed).
- **Exit Criteria:**
  - [ ] Virtual environment activates cleanly and imports core packages.
  - [ ] `.env` is ignored by Git and `GROQ_API_KEY` loads via `python-dotenv`.

---

## Phase 1 – Load and Clean the Data

- **Task:** Download the Hugging Face Zomato dataset, inspect columns and data types, handle missing values, normalize restaurant names, and deduplicate records.
- **Goal:** Produce a clean, validated restaurant metadata table (`data/zomato_clean.parquet`) with documented limitations.
- **Tools:** Python, Pandas, NumPy, Hugging Face `datasets`.
- **Dependencies:** Phase 0.
- **Estimated Effort:** 2–3 hours.
- **Implementation Steps:**
  1. Download `ManikaSaini/zomato-restaurant-recommendation` (`train` split) and save `data/zomato_raw.parquet`.
  2. Inspect all 17 columns, null counts, and sample `reviews_list` entries.
  3. Parse `rate` (e.g., `"4.1/5"` → `float`, `"NEW"`/`"-"` → `None`) and `approx_cost(for two people)` (e.g., `"1,200"` → `int`).
  4. Normalize `name` (`name_normalized`) and deduplicate by `(name_normalized, location)` keeping the richest `reviews_list` and highest `votes`.
  5. Save `data/zomato_clean.parquet` and write unit tests in `tests/test_data_loader.py`.
- **Exit Criteria:**
  - [ ] `data/zomato_clean.parquet` is generated with 12,137 unique restaurant-location records.
  - [ ] Missing values are handled without synthetic imputation.
  - [ ] Unit tests for cleaning and deduplication pass.

---

## Phase 2 – Review Chunking

- **Task:** Convert cleaned customer reviews (`data/processed/reviews_cleaned.csv`) into traceable chunks using the **one-review-per-chunk** strategy.
- **Goal:** Prepare clean, restaurant-isolated review chunks ready for FastEmbed and ChromaDB without splitting meaningful review context.
- **Tools:** Python, Pandas.
- **Dependencies:** Phase 1.
- **Estimated Effort:** 2–3 hours.
- **Selected Strategy:** **One-review-per-chunk** (one genuine customer review = one chunk, with a recursive character split fallback only for the ~1% of reviews exceeding 1,000 characters).
- **Why This Strategy:**
  - Keeps each customer review intact (99% of reviews are $\le 1,000$ chars; median is 232 chars).
  - Avoids splitting meaningful review context or introducing unnecessary chunk overlap.
  - Preserves the 1:1 relationship between a review, its `review_rating`, and its `restaurant_id`.
  - Enables strict restaurant-specific metadata filtering (`where={"restaurant_id": ...}`) in ChromaDB.
  - Supports aspect-based retrieval (Food Quality, Service, Ambience, Value for Money) without losing surrounding context.
- **Chunk Metadata Structure:**
  - `chunk_id` (`{review_id}_chunk_{chunk_index}`), `review_id`, `restaurant_id`, `restaurant_name`, `name_normalized`, `location`, `review_rating`, `chunk_index`.
- **Output File Location:** `data/processed/review_chunks.parquet`.
- **Implementation Steps:**
  1. Load `data/processed/reviews_cleaned.csv` and verify `review_text`, `restaurant_id`, and `review_id`.
  2. Strip mojibake/control characters and drop null or empty reviews.
  3. Create one chunk per review (splitting only reviews $>1,000$ chars with `chunk_size=800`, `overlap=100`).
  4. Attach full restaurant and review metadata to every chunk and save to `data/processed/review_chunks.parquet`.
- **Validation & Testing:** Unit tests in `tests/test_preprocessing.py` verifying empty-review filtering, chunk metadata preservation, and long-review fallback.
- **Exit Criteria:**
  - [ ] Every chunk is traceable to its `restaurant_id`, `restaurant_name`, and `review_id`.
  - [ ] Reviews from different restaurants are never mixed.
  - [ ] `data/processed/review_chunks.parquet` is generated and verified.
  - [ ] Unit tests in `tests/test_preprocessing.py` pass.

---

## Phase 3 – Embeddings and Vector Database

- **Purpose:** Generate 384-dimensional ONNX embeddings for every valid review chunk from Phase 2 (`data/processed/review_chunks.parquet`) and store them with full metadata in a persistent local ChromaDB collection.
- **Approved Technology Choices:**
  - **Embedding Model:** `BAAI/bge-small-en-v1.5` (MIT Licence) via **FastEmbed** (ONNX CPU inference, zero PyTorch / `sentence-transformers` dependency).
  - **Vector Database:** **ChromaDB** (`PersistentClient`) at `data/Chroma/`, collection `comparebite_reviews`, configured with **cosine** distance (`hnsw:space: cosine`), which is ideal for normalized dense semantic embeddings.
- **Batch Processing & Duplicate Prevention:**
  - Process chunks in batches (e.g., 256 chunks per batch) to bound RAM usage.
  - Use deterministic `chunk_id`s with `collection.upsert(...)` so re-running ingestion is idempotent and never creates duplicate records.
- **Error Handling & Validation:**
  - Validate non-empty text inputs, non-empty 384-dim embedding vectors, and handle model initialization/download errors clearly.
- **Dependencies:** Phase 2.
- **Estimated Effort:** 2–3 hours.
- **Exit Criteria:**
  - [ ] `src/embeddings.py` initializes `BAAI/bge-small-en-v1.5` once and generates 384-dim vectors in batches.
  - [ ] `src/vector_store.py` persists embeddings, documents, and metadata in `data/Chroma/` (`comparebite_reviews`).
  - [ ] Sample metadata-filtered queries (`where={"restaurant_id": ...}`) return expected restaurant-specific chunks.

---

## Phase 4 – Retrieval

- **Purpose:** Independently retrieve restaurant-specific, aspect-focused customer review evidence from `data/Chroma/` (`comparebite_reviews`) for Restaurant A and Restaurant B.
- **Approved Strategy:** Metadata-filtered semantic retrieval with restaurant-specific (`where={"restaurant_id": ...}`) and aspect-specific searches (Food Quality, Service, Ambience, Value for Money).
- **Key Components:**
  - **ChromaDB Connection:** Opens existing `data/Chroma/` (`comparebite_reviews`) without recreating or deleting data.
  - **Query Embedding:** Uses `EmbeddingGenerator` (`BAAI/bge-small-en-v1.5`, 384-dim ONNX CPU).
  - **Restaurant Resolution:** Resolves names against `data/processed/restaurants_cleaned.csv` (case/whitespace-insensitive), detects missing restaurants, and disambiguates multi-branch names by `location`.
  - **Aspect-Specific Search:** Runs 4 dedicated semantic queries per restaurant, deduplicates by `review_id`, and preserves `distance`, `review_rating`, and `review_text`.
  - **Minimum Evidence & No-Match Handling:** Flags `< 5` usable reviews and returns empty aspect lists when no relevant chunks match.
- **Dependencies:** Phase 3.
- **Estimated Effort:** 2–3 hours.
- **Exit Criteria:**
  - [ ] `src/retrieval.py` resolves valid restaurants and rejects missing ones.
  - [ ] Retrieval never mixes reviews between Restaurant A and Restaurant B.
  - [ ] Retrieved snippets include `review_id`, `review_rating`, and `distance`.
  - [ ] Unit tests in `tests/test_retrieval.py` pass.

---

## Phase 5 – Generation with Groq

- **Task:** Integrate Groq-hosted `openai/gpt-oss-20b` (`temperature=0.2`, `max_completion_tokens=500`, `reasoning_effort="low"`) with the Phase 4 retrieval pipeline.
- **Goal:** Generate four-dimension comparisons, supporting snippets (`review_id` + rating), strengths/weaknesses, and balanced conclusions strictly from retrieved evidence.
- **Tools:** Groq Python SDK (`groq`), `python-dotenv`, `src/prompts.py`, `src/llm.py`, `src/comparison.py`.
- **Dependencies:** Phase 4.
- **Estimated Effort:** 3–4 hours.
- **Implementation Steps:**
  1. Configure `GROQ_API_KEY` and `GROQ_MODEL=openai/gpt-oss-20b` in `.env` via `python-dotenv`.
  2. Define strict `SYSTEM_PROMPT` and concise `build_comparison_prompt()` in `src/prompts.py`.
  3. Implement `GroqLLMClient` in `src/llm.py` with controlled retry on HTTP 429, timeout/auth error handling, and secret protection.
  4. Orchestrate retrieval + generation + follow-up questions in `src/comparison.py`.
- **Exit Criteria:**
  - [ ] `src/llm.py` and `src/comparison.py` generate grounded comparisons without inventing facts.
  - [ ] Missing/invalid API keys, rate limits, and timeouts are handled gracefully.
  - [ ] Unit tests in `tests/test_llm_and_comparison.py` pass.

---

## Phase 6 – Guardrails

- **Task:** Implement lightweight, rule-based input and output guardrails in `src/guardrails.py` and connect them to `src/comparison.py`.
- **Goal:** Prevent off-topic queries, prompt injections, fabricated review IDs, and unsupported winner declarations without external moderation APIs.
- **Tools:** Python standard library, `pytest`.
- **Dependencies:** Phase 5.
- **Estimated Effort:** 2–3 hours.
- **Implementation Steps:**
  1. **Stage A (`validate_user_question`):** Reject empty, oversized (`>1000` chars), prompt-injection, and off-topic queries before retrieval.
  2. **Stage B (`validate_llm_response`):** Reject empty responses, fabricated `review_id`s, and winner declarations when either restaurant has `< 5` usable reviews.
  3. **Pipeline Integration:** Connect Stage A before retrieval and Stage B after Groq generation in `src/comparison.py`.
- **Exit Criteria:**
  - [ ] All 11 guardrail unit tests in `tests/test_guardrails.py` pass.

---

## Phase 7 – UI & Backend Integration (Flask + Google Stitch UI)

- **Task:** Connect the existing Google Stitch frontend (`UI/index.html`) to a lightweight Flask server (`app.py`) without altering the visual design.
- **Goal:** Deliver an end-to-end web application supporting natural-language comparison queries, guardrails, ChromaDB retrieval, and Groq generation.
- **Tools:** Flask, Gunicorn (`Procfile`), `UI/index.html` (`fetch('/api/compare')`).
- **Dependencies:** Phase 6.
- **Estimated Effort:** 3–4 hours.
- **API Endpoints:**
  - `GET /`: Serves `UI/index.html`.
  - `GET /api/health`: Returns `{"status": "ok", "service": "CompareBite"}`.
  - `POST /api/compare`: Validates input via `validate_user_question()`, extracts restaurant pair, runs `compare_restaurants()`, and returns structured JSON.
- **Exit Criteria:**
  - [ ] `GET /`, `GET /api/health`, and `POST /api/compare` pass Flask test-client checks in `tests/test_app.py`.

---

## Phase 8 – Testing

- **Task:** Execute comprehensive unit, integration, retrieval, guardrail, and UI tests across at least 20 diverse test queries.
- **Goal:** Verify accuracy, grounding, and reliability before deployment.
- **Tools:** `pytest`, Streamlit manual/automated checks.
- **Dependencies:** Phase 7.
- **Estimated Effort:** 3–4 hours.
- **Implementation Steps:**
  1. Run unit tests for data cleaning, chunking, retrieval, and guardrails.
  2. Test 20+ queries covering popular pairs, breakfast/budget preferences, missing restaurants, `<5` reviews, conflicting reviews, prompt injections, and unrelated questions.
  3. Audit LLM outputs against actual retrieved reviews to confirm zero fabrication.
- **Exit Criteria:**
  - [ ] 20+ test queries pass with zero fabricated reviews or unsupported winners.

---

## Phase 9 – Deploy on Render

- **Task:** Prepare the application for free-tier Render deployment, configure environment variables, and verify the live public URL.
- **Goal:** Make CompareBite publicly accessible within free-tier resource limits.
- **Tools:** Render (free web service), GitHub, `requirements.txt`.
- **Dependencies:** Phase 8.
- **Estimated Effort:** 1–2 hours.
- **Implementation Steps:**
  1. Verify `requirements.txt` and configure Render build (`pip install -r requirements.txt`) and start (`streamlit run app.py --server.port $PORT --server.address 0.0.0.0`) commands.
  2. Set `GROQ_API_KEY` in Render's Environment Variables dashboard.
  3. Deploy from GitHub and test live comparison queries on the public URL.
- **Exit Criteria:**
  - [ ] Application starts cleanly on Render and serves comparisons via the public URL.

---

## Final Project Completion Checklist

- [ ] Users can select/search any two restaurants from the Zomato dataset.
- [ ] Natural-language comparison requests and preferences are supported.
- [ ] RAG retrieves restaurant-specific reviews via FastEmbed + ChromaDB.
- [ ] Four-dimension analysis (Food, Service, Ambience, Value) is evidence-grounded.
- [ ] `<5` usable reviews trigger an insufficient-evidence warning and block winner declaration.
- [ ] All guardrails (dataset-only, no hallucination, prompt injection, off-topic) pass.
- [ ] Streamlit UI includes all required elements, follow-up chat, and footer.
- [ ] 20+ test queries pass and application runs both locally and on Render.
