"""
Elasticsearch setup script for CMU Book Summary semantic search MVP.
Initializes inference endpoints, ingest pipeline, index, and indexes a subset of books.
"""
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from elasticsearch.exceptions import BadRequestError

load_dotenv()

# --- Configuration ---
ELASTIC_CLOUD_URL = os.getenv("ELASTIC_CLOUD_URL")
ELASTIC_API_KEY = os.getenv("ELASTIC_API_KEY")
JINA_API_KEY = os.getenv("JINA_API_KEY")

# Inference endpoint IDs
EMBEDDING_INFERENCE_ID = "jina-embeddings-v3"
RERANK_INFERENCE_ID = "jina-reranker-v3"

# Index and pipeline names
INDEX_NAME = "cmu_book_catalog"
PIPELINE_NAME = "cmu_book_embedding_pipeline"

# Dataset path (download from https://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz)
# Supports both booksummaries.txt and booksummaries/booksummaries.txt
DATASET_PATH = (
    Path(__file__).parent / "booksummaries" / "booksummaries.txt"
    if (Path(__file__).parent / "booksummaries" / "booksummaries.txt").exists()
    else Path(__file__).parent / "booksummaries.txt"
)
SUBSET_SIZE = 500


def get_es_client() -> Elasticsearch:
    """Create Elasticsearch client from environment variables."""
    if not ELASTIC_CLOUD_URL or not ELASTIC_API_KEY:
        raise ValueError(
            "Set ELASTIC_CLOUD_URL and ELASTIC_API_KEY in .env"
        )
    return Elasticsearch(
        hosts=[ELASTIC_CLOUD_URL],
        api_key=ELASTIC_API_KEY,
    )


def register_embedding_endpoint(es: Elasticsearch) -> None:
    """Register text_embedding inference endpoint using Jina AI jina-embeddings-v3."""
    try:
        es.inference.put(
            task_type="text_embedding",
            inference_id=EMBEDDING_INFERENCE_ID,
            inference_config={
                "service": "jinaai",
                "service_settings": {
                    "model_id": "jina-embeddings-v3",
                    "api_key": JINA_API_KEY,
                },
            },
        )
        print(f"Registered text_embedding endpoint: {EMBEDDING_INFERENCE_ID}")
    except BadRequestError as e:
        if "resource_already_exists_exception" in str(e) or "already exists" in str(e).lower():
            print(f"Text_embedding endpoint {EMBEDDING_INFERENCE_ID} already exists, skipping.")
        else:
            raise


def register_rerank_endpoint(es: Elasticsearch) -> None:
    """Register rerank inference endpoint using Jina AI jina-reranker-v3."""
    try:
        es.inference.put(
            task_type="rerank",
            inference_id=RERANK_INFERENCE_ID,
            inference_config={
                "service": "jinaai",
                "service_settings": {
                    "model_id": "jina-reranker-v3",
                    "api_key": JINA_API_KEY,
                },
                "task_settings": {
                    "top_n": 10,
                    "return_documents": True,
                },
            },
        )
        print(f"Registered rerank endpoint: {RERANK_INFERENCE_ID}")
    except BadRequestError as e:
        if "resource_already_exists_exception" in str(e) or "already exists" in str(e).lower():
            print(f"Rerank endpoint {RERANK_INFERENCE_ID} already exists, skipping.")
        else:
            raise


def create_ingest_pipeline(es: Elasticsearch) -> None:
    """Create ingest pipeline with inference processor for plot_summary -> plot_embedding."""
    es.ingest.put_pipeline(
        id=PIPELINE_NAME,
        processors=[
            {
                "inference": {
                    "model_id": EMBEDDING_INFERENCE_ID,
                    "input_output": [
                        {
                            "input_field": "plot_summary",
                            "output_field": "plot_embedding",
                        }
                    ],
                }
            }
        ],
    )
    print(f"Created ingest pipeline: {PIPELINE_NAME}")


def create_index(es: Elasticsearch) -> None:
    """Create cmu_book_catalog index with mappings and default ingest pipeline."""
    if es.indices.exists(index=INDEX_NAME):
        es.indices.delete(index=INDEX_NAME)
        print(f"Deleted existing index: {INDEX_NAME}")

    es.indices.create(
        index=INDEX_NAME,
        mappings={
            "properties": {
                "wiki_id": {"type": "keyword"},
                "freebase_id": {"type": "keyword"},
                "title": {"type": "text"},
                "author": {"type": "text"},
                "pub_date": {"type": "keyword"},
                "genres": {"type": "text"},
                "plot_summary": {"type": "text"},
                "plot_embedding": {
                    "type": "dense_vector",
                    "dims": 1024,
                    "index": True,
                    "similarity": "cosine",
                },
            }
        },
        settings={
            "default_pipeline": PIPELINE_NAME,
        },
    )
    print(f"Created index: {INDEX_NAME}")


def load_and_index_books(es: Elasticsearch) -> None:
    """Load booksummaries.txt and index a subset of books."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. "
            "Download from https://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz "
            "and extract booksummaries.txt to the backend directory (or booksummaries/)."
        )

    df = pd.read_csv(
        DATASET_PATH,
        sep="\t",
        header=None,
        names=[
            "wiki_id",
            "freebase_id",
            "title",
            "author",
            "pub_date",
            "genres",
            "plot_summary",
        ],
        on_bad_lines="skip",
    )

    # Drop rows with missing plot_summary
    df = df.dropna(subset=["plot_summary"])
    df = df[df["plot_summary"].str.strip() != ""]

    # Take subset for faster indexing
    subset = df.head(SUBSET_SIZE)

    actions = []
    for idx, row in subset.iterrows():
        doc = {
            "wiki_id": str(row.get("wiki_id", "")),
            "freebase_id": str(row.get("freebase_id", "")),
            "title": str(row.get("title", "")),
            "author": str(row.get("author", "")),
            "pub_date": str(row.get("pub_date", "")),
            "genres": str(row.get("genres", "")),
            "plot_summary": str(row.get("plot_summary", "")),
        }
        actions.append({"index": {"_index": INDEX_NAME, "_id": str(idx)}})
        actions.append(doc)

    es.bulk(operations=actions, refresh="wait")
    print(f"Indexed {len(subset)} books into {INDEX_NAME}")


def main() -> None:
    if not JINA_API_KEY:
        raise ValueError("Set JINA_API_KEY in .env")

    es = get_es_client()

    register_embedding_endpoint(es)
    register_rerank_endpoint(es)
    create_ingest_pipeline(es)
    create_index(es)
    load_and_index_books(es)

    print("Setup complete.")


if __name__ == "__main__":
    main()
