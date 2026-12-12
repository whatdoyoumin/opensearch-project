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

## To Load Application
- Load virtual environment and pip installs
- Run data prep and ingestion script and docker compose file: docker compose up -d to index the data 

```
python -m uvicorn src.app:app --reload --port 8000
```
Should be available on http:// localhost:8000

Screenshots available in images folder


Planned Steps
1. Ingestion and Indexing - Parse PDF, chunk text and generate vector embeddings to store in opensearch✅
2. Query Opensearch using keyword, neural and hybrid search to return top-k chunks✅

In Progress:
3. Inject the retrieved chunks with metadata into system prompt as context 
4. Send augmented prompt to an LLM to generate a cited answer or abstain if confidence is low.
Optional: Evals/Guardrails

Work in Progress as of 13 Dec 2026.

Issues:
Ideal to have 3 master nodes to form a quorum, but local computer does not have enough free memory so one master node was used for this project.
