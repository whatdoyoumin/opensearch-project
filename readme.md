## Project Structure
```
opensearch-project/
├── data/
│   ├── context.pdf
│   ├── harness.pdf
│   ├── prompt.pdf
│   └── processed/              # Auto-generated NDJSON output
├── src/
│   ├── prepare_ndjson.py       # PDF -> Chunked NDJSON converter
│   ├── ingest_opensearch.py    # OpenSearch index creation & bulk ingestion
│   └── app.py                  # FastAPI backend (Keyword, Neural, Hybrid + RAG)
├── static/
│   └── index.html              # Custom HTML/JS search & RAG frontend
├── docker-compose.yml          # 3 Master nodes, 1 Data node, 1 Dashboard
├── .env                        # Environment variables (OpenAI key, cluster URLs)
├── requirements.txt            # Python dependencies
└── README.md                   # Architecture diagram, setup steps & roadmap
```

Planned Steps
1. Ingestion and Indexing - Parse PDF, chunk text and generate vector embeddings to store in opensearch
2. Query Opensearch using keyword, neural and hybrid search to return top-k chunks
3. Inject the retrieved chunks with metadata into system prompt as context 
4. Send augmented prompt to an LLM to generate a cited answer or abstain if confidence is low.
Optional: Evals/Guardrails

Work in Progress as of Dec 2026.

Issues:
Ideal to have 3 master nodes to form a quorum, but local computer does not have enough free memory so one master node was used for this project.
