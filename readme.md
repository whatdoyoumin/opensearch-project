## Project Structure
```
opensearch-project/
├── data/
│   ├── cleaned_papers.ndjson   # Auto-generated chunked NDJSON output
│   ├── context.pdf
│   ├── harness.pdf
│   └── prompt.pdf
├── frontend/
│   └── index.html              # Custom HTML/JS search & RAG frontend
├── images/
│   ├── screenshot-bm25.png     # BM25 keyword search demo screenshot
│   ├── screenshot-hybrid.png   # Hybrid search demo screenshot
│   └── screenshot-neural.png   # Neural search demo screenshot
├── src/
│   ├── app.py                  # FastAPI backend (Keyword, Neural, Hybrid + RAG)
│   ├── ingest_opensearch.py    # OpenSearch index creation & bulk ingestion
│   └── prepare_ndjson.py       # PDF -> Chunked NDJSON converter
├── docker-compose.yml          # OpenSearch cluster & dashboard setup
├── .env                        # Environment variables (keys, cluster URLs)
├── .gitignore                  # Git ignored files (venv, .env, __pycache__)
├── ollamasetup.txt             # Local Ollama setup & configuration notes
├── requirements.txt            # Python dependencies
└── readme.md                   # Project documentation
```

## Quick Start

1. **Activate virtual environment & install dependencies:**
   ```bash
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Start OpenSearch:**
   ```bash
   docker compose up -d
   ```
3. **Prepare and index the data:**
   ```bash
   python src/prepare_ndjson.py
   python src/ingest_opensearch.py
   ```
4. **Run the FastAPI server:**
   ```bash
   python -m uvicorn src.app:app --reload --port 8000
   ```
   Open **http://localhost:8000** in your browser. *(Demo screenshots are available in the `images/` folder.)*

## Roadmap & Status *(As of 13 Dec 2026)*

- [x] **Ingestion & Indexing:** Parse PDFs, chunk text, generate vector embeddings, and store in OpenSearch.
- [x] **Search Retrieval:** Query OpenSearch using keyword (BM25), neural, and hybrid search to return top-k chunks.
- [ ] **Context Injection *(In Progress)*:** Inject retrieved chunks with metadata into the system prompt as context.
- [ ] **Cited Generation *(In Progress)*:** Send augmented prompt to an LLM (Ollama) to generate a cited answer or abstain when confidence is low.
- [ ] **Optional:** Add RAG evaluation metrics and guardrails.

## Known Constraints / Notes

* **Single-Node Cluster:** Production OpenSearch setups ideally run 3 master nodes to form a quorum. Due to local RAM constraints, this project is configured with a single master node in `docker-compose.yml`.
Use code with caution.

## Planned Architecture

```mermaid
flowchart LR
    subgraph Ingestion ["1. Offline Data Ingestion"]
        direction TB
        PDFs["📄 PDFs<br/>(data/*.pdf)"] --> Prep["prepare_ndjson.py<br/>(Parse & Chunk)"]
        Prep --> NDJSON["cleaned_papers.ndjson"]
        NDJSON --> Ingest["ingest_opensearch.py<br/>(Generate Embeddings)"]
    end

    subgraph Storage ["2. Vector & Keyword Store"]
        OS[("🔍 OpenSearch<br/>(BM25 + k-NN Vectors)")]
    end

    subgraph Runtime ["3. Search & RAG Pipeline"]
        direction TB
        UI["🌐 Frontend<br/>(frontend/index.html)"] <--> API["⚡ FastAPI Backend<br/>(src/app.py)"]
        API <-->|"Keyword / Neural / Hybrid"| OS
        API -.->|"Top-k Chunks + Prompt<br/>(In Progress)"| LLM["🦙 Local LLM<br/>(Ollama)"]
        LLM -.->|"Cited Answer / Abstain"| API
    end

    Ingest -->|"Bulk Index"| OS

    style LLM stroke-dasharray: 5 5
```
