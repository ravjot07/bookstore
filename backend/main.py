"""
FastAPI backend for CMU Book Summary semantic search MVP.
Exposes /search endpoint using Elasticsearch retriever API with hybrid search and reranking.
"""
import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from elasticsearch import Elasticsearch
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="CMU Book Search API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Elasticsearch client
ELASTIC_CLOUD_URL = os.getenv("ELASTIC_CLOUD_URL")
ELASTIC_API_KEY = os.getenv("ELASTIC_API_KEY")
INDEX_NAME = "cmu_book_catalog"
EMBEDDING_INFERENCE_ID = "jina-embeddings-v3"
RERANK_INFERENCE_ID = "jina-reranker-v3"


def get_es_client() -> Elasticsearch:
    """Create Elasticsearch client."""
    if not ELASTIC_CLOUD_URL or not ELASTIC_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="ELASTIC_CLOUD_URL and ELASTIC_API_KEY must be set",
        )
    return Elasticsearch(
        hosts=[ELASTIC_CLOUD_URL],
        api_key=ELASTIC_API_KEY,
    )


@app.get("/search")
async def search(q: str = Query(..., min_length=1)):
    """
    Search books using hybrid search (multi_match + knn) with semantic reranking.
    Stage 1 (Hybrid): RRF combines lexical (multi_match on title/plot_summary) and
    semantic (knn on plot_embedding) retrievers.
    Stage 2 (Reranker): Jina AI cross-encoder reranks candidates by relevance.
    """
    if not q.strip():
        return {"hits": []}

    es = get_es_client()

    # Get query embedding for knn (Stage 1 - semantic branch)
    inference_resp = es.inference.text_embedding(
        inference_id=EMBEDDING_INFERENCE_ID,
        input=q,
        input_type="search",
    )
    # Extract embedding: response has text_embedding array of objects with embedding field
    text_embeddings = inference_resp.get("text_embedding", [])
    if not text_embeddings:
        raise HTTPException(
            status_code=500,
            detail="Failed to get query embedding from inference API",
        )
    emb_obj = text_embeddings[0] if isinstance(text_embeddings[0], dict) else {}
    query_vector = (
        emb_obj.get("embedding")
        or emb_obj.get("predicted_value")
        or (text_embeddings[0] if isinstance(text_embeddings[0], list) else None)
    )
    if not query_vector or not isinstance(query_vector, list):
        raise HTTPException(
            status_code=500,
            detail="Invalid embedding format from inference API",
        )

    # Execute search with retriever: text_similarity_reranker wrapping RRF hybrid search
    # Stage 1: RRF combines multi_match (lexical) + knn (semantic)
    # Stage 2: Jina reranker refines top candidates by cross-encoder relevance
    response = es.search(
        index=INDEX_NAME,
        retriever={
            "text_similarity_reranker": {
                "retriever": {
                    "rrf": {
                        "retrievers": [
                            {
                                "standard": {
                                    "query": {
                                        "multi_match": {
                                            "query": q,
                                            "fields": ["title", "plot_summary"],
                                        }
                                    }
                                }
                            },
                            {
                                "knn": {
                                    "field": "plot_embedding",
                                    "query_vector": query_vector,
                                    "k": 20,
                                    "num_candidates": 100,
                                }
                            },
                        ],
                        "rank_window_size": 50,
                    }
                },
                "field": "plot_summary",
                "inference_id": RERANK_INFERENCE_ID,
                "inference_text": q,
                "rank_window_size": 50,
            }
        },
        size=10,
        _source=["title", "author", "plot_summary"],
    )

    hits = []
    for hit in response.get("hits", {}).get("hits", []):
        src = hit.get("_source", {})
        hits.append(
            {
                "title": src.get("title", ""),
                "author": src.get("author", ""),
                "plot_summary": src.get("plot_summary", ""),
                "score": hit.get("_score"),
            }
        )

    return {"hits": hits}
