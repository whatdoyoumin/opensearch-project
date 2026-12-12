import os
import json
from pathlib import Path
import torch
from dotenv import load_dotenv
from opensearchpy import OpenSearch, helpers
from sentence_transformers import SentenceTransformer

load_dotenv()

OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST", "http://localhost:9200")
INDEX_NAME = os.getenv("OPENSEARCH_INDEX", "arxiv_papers")
NDJSON_PATH = Path(os.getenv("NDJSON_OUTPUT", "data/cleaned_papers.ndjson"))
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
BATCH_SIZE = 8  # Small batch size keeps system RAM & VRAM footprint minimal


def get_client() -> OpenSearch:
    return OpenSearch(
        hosts=[OPENSEARCH_HOST],
        use_ssl=False,
        verify_certs=False,
    )


def ensure_index(client: OpenSearch, vector_dim: int):
    if client.indices.exists(index=INDEX_NAME):
        return

    index_body = {
        "settings": {
            "index": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "knn": True,
                "knn.algo_param.ef_search": 64,
            }
        },
        "mappings": {
            "properties": {
                "chunk_id": {"type": "keyword"},
                "source_file": {"type": "keyword"},
                "topic_tag": {"type": "keyword"},
                "page": {"type": "integer"},
                "chunk_index": {"type": "integer"},
                "text": {"type": "text", "analyzer": "standard"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": vector_dim,
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                        "engine": "lucene",
                        "parameters": {"ef_construction": 128, "m": 16},
                    },
                },
            }
        },
    }
    client.indices.create(index=INDEX_NAME, body=index_body)
    print(f"Created single-node index '{INDEX_NAME}' (1 shard, 0 replicas, dim={vector_dim})")


def ensure_search_pipeline(client: OpenSearch):
    pipeline_body = {
        "description": "Hybrid keyword + neural score normalization",
        "phase_results_processors": [
            {
                "normalization-processor": {
                    "normalization": {"technique": "min_max"},
                    "combination": {
                        "technique": "arithmetic_mean",
                        "parameters": {"weights": [0.4, 0.6]},
                    },
                }
            }
        ],
    }
    client.transport.perform_request(
        "PUT", "/_search/pipeline/hybrid-pipeline", body=pipeline_body
    )


def stream_batches(path: Path, batch_size: int):
    batch = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            batch.append(json.loads(line))
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def ingest():
    if not NDJSON_PATH.exists():
        raise FileNotFoundError(f"{NDJSON_PATH} not found. Run prepare_ndjson.py first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading embedding model '{MODEL_NAME}' on {device}...")
    model = SentenceTransformer(MODEL_NAME, device=device)
    vector_dim = model.get_sentence_embedding_dimension()

    client = get_client()
    ensure_index(client, vector_dim)
    ensure_search_pipeline(client)

    indexed = 0
    for batch in stream_batches(NDJSON_PATH, BATCH_SIZE):
        texts = [item["text"] for item in batch]
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

        actions = []
        for item, vec in zip(batch, vectors):
            item["embedding"] = vec.tolist()
            actions.append(
                {
                    "_op_type": "index",
                    "_index": INDEX_NAME,
                    "_id": item["chunk_id"],
                    "_source": item,
                }
            )

        helpers.bulk(client, actions, refresh=False)
        indexed += len(actions)
        print(f"Indexed {indexed} chunks...")

    client.indices.refresh(index=INDEX_NAME)
    print(f"Done. Total chunks upserted into '{INDEX_NAME}': {indexed}")


if __name__ == "__main__":
    ingest()