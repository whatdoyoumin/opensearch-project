## Project Structure

opensearch-agentic-rag/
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



