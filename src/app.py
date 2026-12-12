import os
import torch
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from opensearchpy import OpenSearch
from sentence_transformers import SentenceTransformer

load_dotenv()

OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST", "http://localhost:9200")
INDEX_NAME = os.getenv("OPENSEARCH_INDEX", "arxiv_papers")
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

app = FastAPI(title="OpenSearch Single-Node RAG")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"
embedder = SentenceTransformer(MODEL_NAME, device=device)
os_client = OpenSearch(hosts=[OPENSEARCH_HOST], use_ssl=False, verify_certs=False)


class SearchRequest(BaseModel):
    query: str
    mode: str = "hybrid"  # "keyword", "neural", or "hybrid"
    top_k: int = 5


@app.post("/api/search")
def search(req: SearchRequest):
    q_vec = embedder.encode([req.query], normalize_embeddings=True)[0].tolist()

    if req.mode == "keyword":
        body = {
            "size": req.top_k,
            "_source": {"excludes": ["embedding"]},
            "query": {"match": {"text": {"query": req.query}}},
        }
        res = os_client.search(index=INDEX_NAME, body=body)
    elif req.mode == "neural":
        body = {
            "size": req.top_k,
            "_source": {"excludes": ["embedding"]},
            "query": {"knn": {"embedding": {"vector": q_vec, "k": req.top_k}}},
        }
        res = os_client.search(index=INDEX_NAME, body=body)
    else:  # hybrid
        body = {
            "size": req.top_k,
            "_source": {"excludes": ["embedding"]},
            "query": {
                "hybrid": {
                    "queries": [
                        {"match": {"text": {"query": req.query}}},
                        {"knn": {"embedding": {"vector": q_vec, "k": req.top_k}}},
                    ]
                }
            },
        }
        res = os_client.search(
            index=INDEX_NAME,
            body=body,
            params={"search_pipeline": "hybrid-pipeline"},
        )

    hits = [
        {
            "score": h["_score"],
            "source_file": h["_source"]["source_file"],
            "page": h["_source"]["page"],
            "text": h["_source"]["text"],
        }
        for h in res["hits"]["hits"]
    ]
    return {"mode": req.mode, "results": hits}


if os.path.isdir("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")