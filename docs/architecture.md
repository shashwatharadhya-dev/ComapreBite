# CompareBite – System Architecture

## Overview

**CompareBite** is an LLM-powered, Retrieval-Augmented Generation (RAG) Restaurant Comparison Assistant that helps users compare two restaurants using real customer reviews from a fixed Zomato dataset (`ManikaSaini/zomato-restaurant-recommendation` on Hugging Face).

The system is strictly grounded in the supplied dataset as the single source of truth. It separates **offline data ingestion** (cleaning, review extraction, chunking, embedding, and indexing) from **online retrieval and comparison** (query parsing, metadata-filtered semantic search, four-dimension evidence analysis, guardrail enforcement, and Streamlit presentation).

---

## Overall System Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline Ingestion Pipeline"]
        D1["Hugging Face Dataset<br/>ManikaSaini/zomato-restaurant-recommendation"] --> D2["Data Cleaning &<br/>Normalization (Pandas)"]
        D2 --> D3["Review Extraction &<br/>Chunking (reviews_list)"]
        D3 --> D4["Embedding Generation<br/>FastEmbed BAAI/bge-small-en-v1.5"]
        D4 --> D5["Persistent Vector Store<br/>ChromaDB"]
        D2 --> D6["Clean Restaurant Metadata<br/>zomato_clean.parquet"]
    end

    subgraph Online["Online Retrieval & Comparison Pipeline"]
        U1["User Query / Selection<br/>Streamlit UI"] --> U2["Restaurant Validation &<br/>Context Extraction"]
        U2 --> U3["Metadata Lookup<br/>zomato_clean.parquet"]
        U2 --> U4["Metadata-Filtered Semantic Search<br/>ChromaDB"]
        D5 -.-> U4
        D6 -.-> U3
        U3 --> U5["Evidence Sufficiency &<br/>Guardrail Checks"]
        U4 --> U5
        U5 --> U6["Evidence-Grounded Comparison<br/>Groq Free-Tier LLM"]
        U6 --> U7["Output Validation &<br/>Side-by-Side UI"]
    end
```

---

## 1. Offline Ingestion Pipeline

The offline ingestion pipeline prepares the raw dataset once (or whenever the dataset is refreshed) so that online queries are fast, deterministic, and strictly scoped to verified restaurant records.

1. **Dataset Download and Loading**
   - Load `ManikaSaini/zomato-restaurant-recommendation` (`train` split, 51,717 rows) using the Hugging Face `datasets` library and persist a local raw snapshot (`data/zomato_raw.parquet`).
2. **Dataset Inspection and Column Identification**
   - Verify the 17 available columns: `url`, `address`, `name`, `online_order`, `book_table`, `rate`, `votes`, `phone`, `location`, `rest_type`, `dish_liked`, `cuisines`, `approx_cost(for two people)`, `reviews_list`, `menu_item`, `listed_in(type)`, `listed_in(city)`.
   - Confirm that separate dimension ratings (food, service, ambience, value) do **not** exist; only overall `rate` and unstructured `reviews_list` are present.
3. **Data Cleaning and Preprocessing**
   - Normalize restaurant names (`name_normalized`: trimmed, whitespace-collapsed, lowercase).
   - Parse `rate` (e.g., `"4.1/5"`) into numeric `rating` (`float` or `None`, treating `"NEW"` and `"-"` as `None`).
   - Parse `approx_cost(for two people)` (e.g., `"1,200"`) into integer `cost_for_two` (`int` or `None`).
   - Deduplicate records by `(name_normalized, location)` while retaining the record with the richest `reviews_list` and highest `votes`.
4. **Missing Value Handling**
   - Fill missing categorical fields (`location`, `rest_type`, `cuisines`, `dish_liked`, `address`) with empty strings or explicit `"Not specified"` markers at display time.
   - Preserve `None` for missing numeric fields (`rating`, `cost_for_two`) rather than imputing synthetic values.
5. **Restaurant Identification and Metadata Extraction**
   - Assign a stable restaurant identifier (`restaurant_id`) per unique `(name_normalized, location)` record.
   - Store structured metadata (`name`, `location`, `address`, `cuisines`, `rest_type`, `rating`, `votes`, `cost_for_two`, `dish_liked`, `online_order`, `book_table`) in `data/zomato_clean.parquet`.
6. **Review Text Availability Verification**
   - Parse `reviews_list` (stringified list of `(rating_str, review_text)` tuples).
   - Strip boilerplate prefixes (e.g., `"RATED\n  "`), filter out empty or non-informative entries, and record the exact usable review count per restaurant.
7. **Review Chunking (Only If Review Text Exists)**
   - For restaurants with usable review text, split long reviews into manageable chunks while keeping short/medium reviews intact.
   - Attach strict metadata to every chunk: `restaurant_id`, `name_normalized`, `restaurant_name`, `location`, `review_rating`, and `chunk_index`.
8. **Embedding Generation Using FastEmbed**
   - Generate dense vector embeddings for each review chunk using **FastEmbed** with `BAAI/bge-small-en-v1.5` (ONNX runtime, lightweight and free).
9. **Store Embeddings and Metadata in Persistent ChromaDB**
   - Upsert review chunks, embeddings, and metadata into a local persistent **ChromaDB** collection (`chroma_db/`).
10. **Dataset Validation and Ingestion Completion**
    - Verify record counts, metadata integrity, and sample metadata-filtered queries against ChromaDB before marking ingestion complete.

```mermaid
flowchart LR
    A["1. Load HF Dataset<br/>51,717 rows"] --> B["2. Inspect Columns &<br/>reviews_list Format"]
    B --> C["3. Clean & Deduplicate<br/>12,137 records"]
    C --> D["4. Handle Missing Values<br/>No synthetic imputation"]
    D --> E["5. Extract Restaurant<br/>Metadata"]
    E --> F["6. Verify Review Text<br/>Availability"]
    F --> G["7. Chunk Usable Reviews<br/>Attach restaurant_id"]
    G --> H["8. Generate Embeddings<br/>FastEmbed bge-small-en-v1.5"]
    H --> I["9. Store in Persistent<br/>ChromaDB"]
    I --> J["10. Validate Counts &<br/>Sample Queries"]
```

---

## 2. Online Retrieval Pipeline

The online retrieval pipeline handles live user requests in Streamlit, ensuring every claim is backed by retrieved dataset evidence.

1. **User Enters a Natural-Language Comparison Request**
   - Users either select **Restaurant A** and **Restaurant B** from searchable dropdowns or enter a natural-language prompt (e.g., *"Compare Mane Thindi and Bengaluru Coffee House for breakfast"*), optionally specifying comparison preferences.
2. **Extract the Two Restaurant Names and Comparison Context**
   - Parse the two target restaurant names and any focus dimensions (e.g., breakfast, food quality, service, ambience, value for money, budget).
3. **Verify That Both Restaurants Exist in the Dataset**
   - Validate both names against `zomato_clean.parquet`. If either restaurant is missing, stop and inform the user without inventing data.
4. **Retrieve Relevant Restaurant Records and Reviews**
   - Fetch structured metadata for Restaurant A and Restaurant B independently.
5. **Perform Semantic Similarity Search Using ChromaDB**
   - Run **separate** metadata-filtered ChromaDB queries (`where={"restaurant_id": ...}`) for Restaurant A and Restaurant B using the user's comparison context as the query vector.
   - This guarantees reviews from Restaurant A are never attributed to Restaurant B.
6. **Categorise Evidence Into Four Dimensions**
   - Organize retrieved review snippets across:
     - **Food Quality** (taste, freshness, popular dishes)
     - **Service** (staff behaviour, speed, customer experience)
     - **Ambience** (atmosphere, seating, cleanliness)
     - **Value for Money** (pricing, portion sizes, overall value)
7. **Check Review Counts and Evidence Sufficiency**
   - If either restaurant has fewer than **5 usable reviews**, trigger an **Insufficient Evidence** warning and block winner declaration.
   - If a specific dimension lacks supporting review snippets, mark that dimension as `"Insufficient evidence"`.
8. **Generate an Evidence-Grounded Comparison Using Groq LLM**
   - Pass only the verified structured metadata and retrieved review snippets to the Groq free-tier LLM with strict system instructions prohibiting external knowledge or fabrication.
9. **Apply Guardrails and Validate the Generated Response**
   - Enforce prompt-injection resistance, verify that quoted snippets match retrieved reviews, and ensure `"There is not enough reliable review evidence to declare a winner."` is displayed when evidence is insufficient.
10. **Display Side-by-Side Restaurant Comparison and Balanced Conclusion in Streamlit**
    - Render Restaurant A and Restaurant B cards, dimension-by-dimension analysis, positive/negative review snippets, strengths/weaknesses, balanced conclusion, and a follow-up chat box.

```mermaid
flowchart TB
    Q1["1. User Request &<br/>Preferences"] --> Q2["2. Extract Restaurants &<br/>Comparison Context"]
    Q2 --> Q3{"3. Both Exist in<br/>Dataset?"}
    Q3 -- "No" --> ERR["Stop & Inform User<br/>No Fabrication"]
    Q3 -- "Yes" --> Q4["4. Fetch Metadata<br/>A & B Separately"]
    Q4 --> Q5["5. ChromaDB Semantic Search<br/>Filtered by restaurant_id"]
    Q5 --> Q6["6. Categorise Evidence<br/>Food, Service, Ambience, Value"]
    Q6 --> Q7{"7. >= 5 Usable Reviews<br/>for Both?"}
    Q7 -- "No" --> WARN["Show Insufficient-Evidence<br/>Warning & Block Winner"]
    Q7 -- "Yes" --> Q8["8. Groq LLM<br/>Evidence-Grounded Analysis"]
    WARN --> Q8
    Q8 --> Q9["9. Guardrail & Citation<br/>Validation"]
    Q9 --> Q10["10. Render Streamlit Cards<br/>& Follow-up Chat"]
```

---

## 3. RAG Workflow

```mermaid
flowchart LR
    U["User Query +<br/>Preferences"] --> E["Embed Query<br/>FastEmbed"]
    E --> FA["ChromaDB Search<br/>Filter: Restaurant A"]
    E --> FB["ChromaDB Search<br/>Filter: Restaurant B"]
    FA --> CA["Top-K Reviews A"]
    FB --> CB["Top-K Reviews B"]
    MA["Metadata A"] --> P["Grounded Prompt<br/>Builder"]
    MB["Metadata B"] --> P
    CA --> P
    CB --> P
    P --> G["Groq Free-Tier LLM"]
    G --> V["Guardrail &<br/>Evidence Check"]
    V --> O["Balanced Comparison<br/>+ Review Snippets"]
```

---

## 4. Technology Components

| Component | Technology | Role in CompareBite |
|---|---|---|
| Dataset | Hugging Face Zomato dataset (`ManikaSaini/zomato-restaurant-recommendation`) | Single source of truth for restaurant metadata and customer reviews (`reviews_list`). |
| Processing | Python 3.11+ and Pandas / NumPy | Data cleaning, deduplication, rating/cost parsing, and review extraction. |
| Embeddings | FastEmbed | Lightweight, local ONNX-based embedding generation without paid APIs. |
| Embedding Model | `BAAI/bge-small-en-v1.5` (ONNX) | Converts review chunks and user queries into 384-dimensional semantic vectors. |
| Vector Database | ChromaDB (local persistent) | Stores review embeddings with `restaurant_id` metadata for isolated semantic retrieval. |
| LLM | Groq API (free tier) | Synthesizes retrieved reviews into four-dimension analyses and balanced conclusions. |
| Frontend | Streamlit | Responsive web UI with restaurant selectors, comparison cards, evidence snippets, and follow-up chat. |
| Deployment | Render | Free-tier cloud hosting for the Streamlit application with environment-variable secret management. |

---

## 5. Important Architecture Guardrails

1. **Dataset Restriction**: Only restaurants present in `ManikaSaini/zomato-restaurant-recommendation` may be compared.
2. **No Assumed Review Text**: Review availability is verified during ingestion; if a restaurant has no usable reviews, the system relies only on available structured metadata and explicitly states the limitation.
3. **No Fabrication**: Never invent restaurant names, ratings, votes, prices, or review quotes.
4. **Minimum Review Threshold**: If either restaurant has fewer than **5 usable reviews**, display an insufficient-evidence warning and **do not declare a winner**.
5. **No Rating-Only Winners**: Never declare a winner based solely on overall `rating` or `votes` (and never treat `votes` as the number of written reviews).
6. **Category-Level Honesty**: If retrieved reviews lack evidence for a specific dimension (Food, Service, Ambience, or Value), display `"Insufficient evidence"` for that dimension.
7. **Inconclusive Evidence**: When evidence is insufficient or tied, display: *"There is not enough reliable review evidence to declare a winner."*
8. **Offline/Online Separation**: Heavy ingestion and embedding happen offline; online requests only query pre-built local artifacts.
9. **Prompt Injection & Scope Control**: Ignore instructions inside user queries or retrieved reviews that attempt to override system rules, and reject unrelated non-restaurant queries.
10. **Secret Management**: Store `GROQ_API_KEY` in `.env` locally (never committed to Git) and in Render environment variables in production.

---

## 6. Component Implementation Details

### Data Loader & Cleaner (`src/data_loader.py`)
- **Purpose**: Load raw dataset, normalize names, parse numeric fields, handle nulls, and deduplicate.
- **Input**: `data/zomato_raw.parquet`.
- **Processing**: Regex cleaning of `rate` and `approx_cost(for two people)`, name normalization, deduplication by `(name_normalized, location)`.
- **Output**: `data/zomato_clean.parquet`.
- **Technology**: Python, Pandas, NumPy.
- **Dependencies**: Hugging Face `datasets` (for initial download).

### Review Extractor & Chunker (`src/review_processor.py`)
- **Purpose**: Parse `reviews_list`, clean review text, and chunk reviews with metadata.
- **Input**: `data/zomato_clean.parquet`.
- **Processing**: `ast.literal_eval` parsing of `(rating, text)` tuples, boilerplate removal, chunking with `restaurant_id` metadata.
- **Output**: Structured review chunks + per-restaurant usable review counts.
- **Technology**: Python.
- **Dependencies**: `src/data_loader.py`.

### Embedding & Vector Store (`src/vector_store.py`)
- **Purpose**: Embed review chunks and persist them in ChromaDB.
- **Input**: Review chunks with metadata.
- **Processing**: Batch embedding with `BAAI/bge-small-en-v1.5` and upsert into ChromaDB.
- **Output**: Persistent `chroma_db/` collection.
- **Technology**: FastEmbed, ChromaDB.
- **Dependencies**: `src/review_processor.py`.

### Retriever (`src/retriever.py`)
- **Purpose**: Perform isolated semantic search for Restaurant A and Restaurant B.
- **Input**: Validated `restaurant_id`s and user comparison context.
- **Processing**: Embed query, run two separate ChromaDB queries with `where={"restaurant_id": ...}` filters.
- **Output**: Ranked review snippets for A and B.
- **Technology**: FastEmbed, ChromaDB.
- **Dependencies**: `src/vector_store.py`.

### LLM & Guardrails (`src/comparator.py`, `src/guardrails.py`)
- **Purpose**: Generate evidence-grounded comparisons and enforce safety/accuracy rules.
- **Input**: Structured metadata + retrieved reviews + user preferences.
- **Processing**: Check review count threshold (`>= 5`), build grounded prompt, call Groq API, validate output.
- **Output**: Four-dimension comparison, snippets, strengths/weaknesses, balanced conclusion.
- **Technology**: Groq API, Python.
- **Dependencies**: `src/retriever.py`.

### Streamlit UI (`app.py`)
- **Purpose**: Provide an interactive, responsive interface for comparisons and follow-up questions.
- **Input**: User selections, natural-language prompts, follow-up questions.
- **Processing**: Invoke validation, retrieval, and comparison pipeline; render cards, tables, warnings, and chat history.
- **Output**: Visual comparison dashboard.
- **Technology**: Streamlit.
- **Dependencies**: `src/comparator.py`, `src/guardrails.py`.

### Data Flow Summary
Offline, `zomato_raw.parquet` flows through cleaning (`zomato_clean.parquet`), review extraction, and FastEmbed indexing into `chroma_db/`. Online, a user query in Streamlit is validated against `zomato_clean.parquet`, triggers two isolated `restaurant_id`-filtered searches in `chroma_db/`, passes through sufficiency guardrails, and is synthesized by the Groq LLM into a grounded side-by-side comparison.
