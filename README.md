# CMU Book Search MVP

Semantic search application using the CMU Book Summary Dataset, Elasticsearch 8.17+, Jina AI embeddings and reranking, FastAPI, and React.

## Architecture

- **Stage 1 (Hybrid)**: RRF combines lexical search (`multi_match` on title/plot_summary) and semantic search (`knn` on plot_embedding).
- **Stage 2 (Reranker)**: Jina AI cross-encoder reranks candidates by relevance.

## Setup

### 1. Download the dataset

```bash
cd backend
curl -OL https://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz
tar -xzf booksummaries.tar.gz
```

### 2. Backend

```bash
cd backend
cp .env.example .env
# Edit .env with your ELASTIC_CLOUD_URL, ELASTIC_API_KEY, and JINA_API_KEY
pip install -r requirements.txt
python setup_es.py
uvicorn main:app --reload --port 8000
```

### 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 and search.

## Environment Variables

| Variable | Description |
|---------|-------------|
| `ELASTIC_CLOUD_URL` | Elasticsearch deployment URL (e.g. `https://xxx.es.us-central1.gcp.cloud.es.io`) |
| `ELASTIC_API_KEY` | Elasticsearch API key |
| `JINA_API_KEY` | Jina AI API key ([get one](https://jina.ai/#apiform)) |
