# CompareBite – AI-Powered Restaurant Comparison Using Customer Reviews

CompareBite is an LLM-powered, RAG-based Restaurant Comparison Assistant that helps users compare two restaurants using real customer reviews from the fixed Zomato dataset (`ManikaSaini/zomato-restaurant-recommendation`).

## Technology Stack

- **Language:** Python 3.11+
- **Frontend:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Embeddings:** FastEmbed (`BAAI/bge-small-en-v1.5` ONNX)
- **Vector Database:** ChromaDB (local persistent)
- **LLM:** Groq API (free tier)

## Project Structure

```text
CompareBite/
├── docs/
│   ├── architecture.md
│   ├── implementation.md
│   └── edgecases.md
├── data/
│   ├── raw/
│   └── processed/
├── chroma_db/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── comparison.py
│   ├── guardrails.py
│   └── llm.py
├── tests/
│   └── test_setup.py
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## Install Dependencies

```powershell
pip install -r requirements.txt
```

## Configure Groq API Credentials

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Add your free-tier Groq API key and model name in `.env`:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=your_available_free_tier_model
   ```

## Run CompareBite

```powershell
streamlit run app.py
```
