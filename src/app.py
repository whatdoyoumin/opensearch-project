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
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

app = FastAPI(title="OpenSearch Single-Node Hybrid Search")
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
@app.post("/search")  # Alias so index.html works whether calling /search or /api/search
def search(req: SearchRequest):
    query_for_embed = (
        f"{BGE_QUERY_PREFIX}{req.query}" if "bge-" in MODEL_NAME.lower() else req.query
    )
    q_vec = embedder.encode([query_for_embed], normalize_embeddings=True)[0].tolist()

    lexical_clause = {
        "multi_match": {
            "query": req.query,
            "fields": ["paper_title^2.5", "section^1.5", "text"],
        }
    }

    if req.mode == "keyword":
        body = {
            "size": req.top_k,
            "_source": {"excludes": ["embedding"]},
            "query": lexical_clause,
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
                        lexical_clause,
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

    hits = []
    for h in res["hits"]["hits"]:
        src = h["_source"]
        source_file = src.get("source_file", "Unknown.pdf")
        paper_title = src.get("paper_title") or source_file
        section = src.get("section", "")
        page = src.get("page", "?")

        hits.append(
            {
                "score": h["_score"],
                "source": paper_title,  # Used by index.html as the main card heading
                "paper_title": paper_title,
                "source_file": source_file,
                "section": section,
                "topic_tag": src.get("topic_tag", ""),
                "page": f"{source_file} • {section} • Page {page}" if section else f"{source_file} • Page {page}",
                "text": src.get("text", ""),
            }
        )

    return {"mode": req.mode, "results": hits}


if os.path.isdir("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")