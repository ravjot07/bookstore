import { useState } from 'react'

// API base URL - Vite proxy forwards /search to FastAPI in dev; set VITE_API_URL for production
const API_BASE = import.meta.env.VITE_API_URL || (import.meta.env.DEV ? '' : 'http://localhost:8000')

// Truncate plot summary to a max character length
const TRUNCATE_LENGTH = 200

function App() {
  const [query, setQuery] = useState('')
  const [hits, setHits] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const handleSearch = async (e) => {
    e.preventDefault()
    if (!query.trim()) return

    setLoading(true)
    setError(null)
    setHits([])

    try {
      // Stage 1 (Hybrid): FastAPI /search uses Elasticsearch retriever API.
      // RRF combines multi_match (title/plot_summary) + knn (plot_embedding).
      // Stage 2 (Reranker): Jina AI cross-encoder reranks candidates by relevance.
      const res = await fetch(
        `${API_BASE}/search?q=${encodeURIComponent(query.trim())}`
      )
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}))
        throw new Error(errData.detail || `Search failed: ${res.status}`)
      }
      const data = await res.json()
      setHits(data.hits || [])
    } catch (err) {
      setError(err.message || 'Search failed')
    } finally {
      setLoading(false)
    }
  }

  const truncate = (text) => {
    if (!text) return ''
    return text.length > TRUNCATE_LENGTH
      ? text.slice(0, TRUNCATE_LENGTH) + '...'
      : text
  }

  return (
    <div style={styles.container}>
      <header style={styles.header}>
        <h1 style={styles.title}>CMU Book Search</h1>
        <p style={styles.subtitle}>
          Semantic search with hybrid retrieval and Jina AI reranking
        </p>
      </header>

      <form onSubmit={handleSearch} style={styles.form}>
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search books by plot, theme, or topic..."
          style={styles.input}
          disabled={loading}
        />
        <button type="submit" style={styles.button} disabled={loading}>
          {loading ? 'Searching...' : 'Search'}
        </button>
      </form>

      {error && (
        <div style={styles.error}>
          {error}
        </div>
      )}

      <section style={styles.results}>
        {hits.length > 0 && (
          <p style={styles.resultCount}>
            {hits.length} result{hits.length !== 1 ? 's' : ''}
          </p>
        )}
        {hits.map((hit, idx) => (
          <article key={idx} style={styles.card}>
            <h2 style={styles.cardTitle}>{hit.title || 'Untitled'}</h2>
            <p style={styles.author}>by {hit.author || 'Unknown'}</p>
            <p style={styles.plot}>{truncate(hit.plot_summary)}</p>
            {hit.score != null && (
              <p style={styles.score}>
                Relevance score: {Number(hit.score).toFixed(4)}
              </p>
            )}
          </article>
        ))}
      </section>
    </div>
  )
}

const styles = {
  container: {
    maxWidth: 720,
    margin: '0 auto',
    padding: '2rem 1rem',
  },
  header: {
    textAlign: 'center',
    marginBottom: '2rem',
  },
  title: {
    fontSize: '2rem',
    fontWeight: 700,
    margin: 0,
    background: 'linear-gradient(90deg, #e94560, #ff6b6b)',
    WebkitBackgroundClip: 'text',
    WebkitTextFillColor: 'transparent',
    backgroundClip: 'text',
  },
  subtitle: {
    marginTop: '0.5rem',
    color: '#a0a0a0',
    fontSize: '0.95rem',
  },
  form: {
    display: 'flex',
    gap: '0.75rem',
    marginBottom: '2rem',
  },
  input: {
    flex: 1,
    padding: '0.75rem 1rem',
    fontSize: '1rem',
    border: '1px solid #333',
    borderRadius: 8,
    background: 'rgba(255,255,255,0.05)',
    color: '#fff',
    outline: 'none',
  },
  button: {
    padding: '0.75rem 1.5rem',
    fontSize: '1rem',
    fontWeight: 600,
    border: 'none',
    borderRadius: 8,
    background: 'linear-gradient(90deg, #e94560, #ff6b6b)',
    color: '#fff',
    cursor: 'pointer',
  },
  error: {
    padding: '1rem',
    marginBottom: '1rem',
    background: 'rgba(233, 69, 96, 0.2)',
    border: '1px solid #e94560',
    borderRadius: 8,
    color: '#ff6b6b',
  },
  results: {
    display: 'flex',
    flexDirection: 'column',
    gap: '1rem',
  },
  resultCount: {
    color: '#a0a0a0',
    fontSize: '0.9rem',
    marginBottom: '0.5rem',
  },
  card: {
    padding: '1.25rem',
    background: 'rgba(255,255,255,0.03)',
    border: '1px solid rgba(255,255,255,0.08)',
    borderRadius: 12,
  },
  cardTitle: {
    fontSize: '1.25rem',
    margin: '0 0 0.25rem 0',
    color: '#fff',
  },
  author: {
    margin: '0 0 0.75rem 0',
    color: '#a0a0a0',
    fontSize: '0.9rem',
  },
  plot: {
    margin: 0,
    lineHeight: 1.6,
    color: '#ccc',
    fontSize: '0.95rem',
  },
  score: {
    marginTop: '0.75rem',
    fontSize: '0.85rem',
    color: '#e94560',
    fontWeight: 500,
  },
}

export default App
