import { useEffect, useMemo, useState } from 'react'
import DebateGraph from './components/DebateGraph'
import DebateList from './components/DebateList'
import DetailPanel from './components/DetailPanel'
import ModelComparison from './components/ModelComparison'
import RoundViewer from './components/RoundViewer'
import SummaryStrip from './components/SummaryStrip'
import TrainingLab from './components/TrainingLab'
import UploadPanel from './components/UploadPanel'

const API = '/api'
const MAX_UPLOAD_BYTES = 5 * 1024 * 1024

function uploadErrorDetail(body) {
  const detail = body?.detail
  if (detail?.problems) return { message: detail.message, problems: detail.problems }
  if (Array.isArray(detail)) return { message: 'The file is not a valid debate.', problems: detail.map((item) => item.msg) }
  return { message: typeof detail === 'string' ? detail : 'Upload failed.', problems: [] }
}

function indexEntry(debate) {
  return {
    id: debate.id,
    title: debate.title,
    category: debate.category,
    participants: debate.participants,
    start_date: debate.start_date,
    total_votes: debate.summary.total_votes,
    valid_transitions: debate.summary.valid_transitions,
    switchers: debate.summary.switchers,
    switch_rate: debate.summary.switch_rate,
    uploaded: true,
  }
}

function sortIndex(items, sortBy) {
  return [...items].sort((a, b) => {
    if (sortBy === 'switchers') return b.switchers - a.switchers
    if (sortBy === 'switchRate') return b.switch_rate - a.switch_rate
    if (sortBy === 'date') return (b.start_date || '').localeCompare(a.start_date || '')
    return b.valid_transitions - a.valid_transitions
  })
}

export default function App() {
  const [index, setIndex] = useState([])
  const [activeId, setActiveId] = useState(null)
  const [debate, setDebate] = useState(null)
  const [selectedVoter, setSelectedVoter] = useState(null)
  const [mode, setMode] = useState('before')
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState('All categories')
  const [sortBy, setSortBy] = useState('valid')
  const [onlySwitchers, setOnlySwitchers] = useState(false)
  const [nodeLimit, setNodeLimit] = useState(60)
  const [annotations, setAnnotations] = useState({})
  const [backendOnline, setBackendOnline] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [prediction, setPrediction] = useState(null)
  const [predictionLoading, setPredictionLoading] = useState(false)
  const [predictionError, setPredictionError] = useState('')
  const [modelVersion, setModelVersion] = useState(0)
  const [uploads, setUploads] = useState({})
  const [uploadState, setUploadState] = useState({})

  useEffect(() => {
    fetch('/data/debates_index.json')
      .then((response) => {
        if (!response.ok) throw new Error('Could not load the debate index.')
        return response.json()
      })
      .then((data) => {
        setIndex(data)
        setActiveId(data[0]?.id || null)
      })
      .catch((reason) => setError(reason.message))
      .finally(() => setLoading(false))
  }, [])

  useEffect(() => {
    fetch(`${API}/health`)
      .then((response) => setBackendOnline(response.ok))
      .catch(() => setBackendOnline(false))
  }, [])

  useEffect(() => {
    if (!activeId) return
    setDebate(null)
    setSelectedVoter(null)
    if (uploads[activeId]) {
      setDebate(uploads[activeId])
    } else {
      fetch(`/data/debates/${activeId}.json`)
        .then((response) => {
          if (!response.ok) throw new Error('Could not load the selected debate.')
          return response.json()
        })
        .then(setDebate)
        .catch((reason) => setError(reason.message))
    }

    const local = JSON.parse(localStorage.getItem(`dpe:${activeId}`) || '{}')
    setAnnotations(local)
    fetch(`${API}/annotations?debate_id=${encodeURIComponent(activeId)}`)
      .then((response) => {
        if (!response.ok) throw new Error()
        return response.json()
      })
      .then((rows) => {
        const fromServer = Object.fromEntries(rows.map((row) => [row.username, row]))
        setAnnotations((current) => ({ ...current, ...fromServer }))
        setBackendOnline(true)
      })
      .catch(() => setBackendOnline(false))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeId])

  useEffect(() => {
    setPrediction(null)
    setPredictionError('')
    // The models cover strict PRO/CON -> PRO/CON transitions (ties and unknowns are out of scope),
    // plus uploaded voters whose after stance is not recorded yet.
    const predictable = selectedVoter?.predictable ?? selectedVoter?.is_valid_transition
    // Right after a debate switch, the previous debate's voter is still selected for one render.
    // The graph passes a positioned copy of the voter, so compare usernames, not objects.
    const inDebate = debate?.id === activeId
      && Boolean(debate?.voters?.some((voter) => voter.username === selectedVoter?.username))
    if (!predictable || !inDebate || !backendOnline) {
      setPredictionLoading(false)
      return undefined
    }
    const controller = new AbortController()
    setPredictionLoading(true)
    setPredictionError('')
    fetch(`${API}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ debate_id: activeId, username: selectedVoter.username }),
      signal: controller.signal,
    })
      .then(async (response) => {
        const body = await response.json()
        if (!response.ok) throw new Error(body.detail || 'Prediction unavailable.')
        return body
      })
      .then(setPrediction)
      .catch((reason) => {
        if (reason.name !== 'AbortError') setPredictionError(reason.message)
      })
      .finally(() => setPredictionLoading(false))
    return () => controller.abort()
  }, [selectedVoter, activeId, debate, backendOnline, modelVersion])

  const categories = useMemo(
    () => ['All categories', ...new Set(index.map((item) => item.category).sort())],
    [index],
  )

  const filteredIndex = useMemo(() => {
    const normalized = query.trim().toLowerCase()
    const filtered = index.filter((item) => {
      const inCategory = category === 'All categories' || item.category === category
      const searchable = `${item.title} ${item.participants.map((p) => p.username).join(' ')}`.toLowerCase()
      return inCategory && searchable.includes(normalized)
    })
    // Uploaded debates stay at the top, whatever the filters.
    return [...Object.values(uploads).reverse().map(indexEntry), ...sortIndex(filtered, sortBy)]
  }, [index, query, category, sortBy, uploads])

  async function uploadDebate(file) {
    if (file.size > MAX_UPLOAD_BYTES) {
      setUploadState({ error: true, message: 'The file is larger than 5 MB.' })
      return
    }
    let payload
    try {
      payload = JSON.parse(await file.text())
    } catch (reason) {
      setUploadState({ error: true, message: `This is not valid JSON: ${reason.message}` })
      return
    }
    setUploadState({ busy: true })
    try {
      const response = await fetch(`${API}/debates/upload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const body = await response.json().catch(() => ({}))
      if (!response.ok) {
        setUploadState({ error: true, ...uploadErrorDetail(body) })
        return
      }
      const uploaded = body.debate
      setUploads((current) => ({ ...current, [uploaded.id]: uploaded }))
      setActiveId(uploaded.id)
      setUploadState({ message: `Loaded “${uploaded.title}” with ${uploaded.summary.total_votes} voters.`, warnings: body.warnings })
    } catch {
      setBackendOnline(false)
      setUploadState({ error: true, message: 'The backend is not reachable. Start it and try again.' })
    }
  }

  async function saveAnnotation(username, label, note) {
    const next = { ...annotations, [username]: { username, label, note } }
    setAnnotations(next)
    localStorage.setItem(`dpe:${activeId}`, JSON.stringify(next))
    if (!backendOnline) return { stored: 'browser' }
    try {
      const response = await fetch(`${API}/annotations/${encodeURIComponent(activeId)}/${encodeURIComponent(username)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ label, note }),
      })
      if (!response.ok) throw new Error()
      const saved = await response.json()
      setAnnotations((current) => ({ ...current, [username]: saved }))
      return { stored: 'database' }
    } catch {
      setBackendOnline(false)
      return { stored: 'browser' }
    }
  }

  if (loading) return <div className="page-state">Loading debate sample…</div>
  if (error && !index.length) return <div className="page-state error">{error}</div>

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-mark" aria-hidden="true">D</div>
        <div className="brand-copy">
          <div className="eyebrow">DS 7400 · Final project</div>
          <h1>Debate Persuasion Explorer</h1>
        </div>
        <div className="research-question">
          <span>Research lens</span>
          Can a neural network predict whether a voter switches stance after a debate?
        </div>
        <div className={`status-pill ${backendOnline ? 'online' : ''}`} title="Annotations always save locally; start the backend for SQLite persistence.">
          <span className="status-dot" />
          {backendOnline ? 'SQLite connected' : 'Browser storage'}
        </div>
      </header>

      <main className="dashboard">
        <aside className="debate-sidebar panel">
          <div className="panel-heading">
            <div>
              <span className="step-label">01</span>
              <h2>Choose a debate</h2>
            </div>
            <span className="count-badge" title="All 51 browser debates form the fixed test set">{filteredIndex.length} shown</span>
          </div>
          <UploadPanel onUpload={uploadDebate} state={uploadState} backendOnline={backendOnline} />
          <label className="field-label" htmlFor="debate-search">Search title or debater</label>
          <div className="search-wrap">
            <span aria-hidden="true">⌕</span>
            <input id="debate-search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="e.g. climate, religion…" />
          </div>
          <div className="filter-grid">
            <label>
              <span>Category</span>
              <select value={category} onChange={(event) => setCategory(event.target.value)}>
                {categories.map((name) => <option key={name}>{name}</option>)}
              </select>
            </label>
            <label>
              <span>Sort by</span>
              <select value={sortBy} onChange={(event) => setSortBy(event.target.value)}>
                <option value="valid">Valid voters</option>
                <option value="switchers">Switchers</option>
                <option value="switchRate">Switch rate</option>
                <option value="date">Date</option>
              </select>
            </label>
          </div>
          <p className="sample-note">
            Fixed test set · every debate shown here is excluded from training and validation.
          </p>
          <DebateList items={filteredIndex} activeId={activeId} onSelect={setActiveId} />
        </aside>

        <section className="workspace">
          {debate ? (
            <>
              <section className="debate-hero panel">
                <div className="title-block">
                  <div className="eyebrow">{debate.category} · {debate.start_date || 'Date unavailable'}</div>
                  <h2>{debate.title}</h2>
                  <div className="participant-line">
                    {debate.participants.map((participant) => (
                      <span className={participant.position === 'PRO' ? 'pro-text' : 'con-text'} key={`${participant.username}-${participant.position}`}>
                        <b>{participant.position}</b> {participant.username}
                      </span>
                    ))}
                  </div>
                </div>
                <div className="source-stack">
                  {debate.uploaded ? (
                    <>
                      <span className="source-link" title="This debate came from an uploaded file; it is kept in memory until the backend restarts">
                        Uploaded file
                      </span>
                      <small>Kept in memory until the backend restarts</small>
                    </>
                  ) : (
                    <>
                      <a
                        className="source-link"
                        href={`/data/debates/${debate.id}.json`}
                        target="_blank"
                        rel="noreferrer"
                        title="Open the processed dataset record used by this viewer"
                      >
                        Dataset record ↗
                      </a>
                      <a
                        className="dataset-citation"
                        href="https://doi.org/10.6084/m9.figshare.28326899"
                        target="_blank"
                        rel="noreferrer"
                        title="Figshare page from which the project data files were downloaded"
                      >
                        Downloaded from Figshare · record 28326899
                      </a>
                      <a
                        className="original-citation"
                        href="https://aclanthology.org/P19-1057/"
                        target="_blank"
                        rel="noreferrer"
                        title="Original DDO corpus paper"
                      >
                        Original DDO data: Durmus &amp; Cardie
                      </a>
                      <small>Collected from Debate.org · 2007–2017</small>
                    </>
                  )}
                </div>
              </section>

              <SummaryStrip summary={debate.summary} />

              <section className="explorer-grid">
                <div className="graph-card panel">
                  <div className="graph-toolbar">
                    <div>
                      <span className="step-label">02</span>
                      <h2>Explore audience stance</h2>
                    </div>
                    <div className="segmented" aria-label="Stance timing">
                      <button className={mode === 'before' ? 'active' : ''} onClick={() => setMode('before')}>Before</button>
                      <button className={mode === 'after' ? 'active' : ''} onClick={() => setMode('after')}>After</button>
                    </div>
                  </div>
                  <div className="graph-controls">
                    <label className="checkbox-control">
                      <input type="checkbox" checked={onlySwitchers} onChange={(event) => setOnlySwitchers(event.target.checked)} />
                      Only switchers
                    </label>
                    <label className="range-control">
                      Voters shown <b>{nodeLimit}</b>
                      <input type="range" min="12" max="120" step="6" value={nodeLimit} onChange={(event) => setNodeLimit(Number(event.target.value))} />
                    </label>
                    <div className="legend" aria-label="Node color legend">
                      <span><i className="legend-dot pro" />PRO</span>
                      <span><i className="legend-dot con" />CON</span>
                      <span><i className="legend-dot other" />Tie / unknown</span>
                    </div>
                  </div>
                  <div className="graph-caption">
                    <span><b>Selected line</b> this voter voted on the debate</span>
                    <span><b>Colored dashed lines</b> PRO/CON debater role</span>
                    <span><b>Two voter rings</b> spacing only</span>
                    <span><b>Gold outline</b> stance changed</span>
                  </div>
                  <DebateGraph
                    debate={debate}
                    mode={mode}
                    selectedVoter={selectedVoter}
                    onSelectVoter={setSelectedVoter}
                    onlySwitchers={onlySwitchers}
                    nodeLimit={nodeLimit}
                    annotations={annotations}
                  />
                </div>

                <DetailPanel
                  voter={selectedVoter}
                  profile={selectedVoter ? debate.profiles[selectedVoter.username] : null}
                  annotation={selectedVoter ? annotations[selectedVoter.username] : null}
                  onSave={saveAnnotation}
                  backendOnline={backendOnline}
                  prediction={prediction}
                  predictionLoading={predictionLoading}
                  predictionError={predictionError}
                />
              </section>

              <ModelComparison backendOnline={backendOnline} modelVersion={modelVersion} />

              <TrainingLab backendOnline={backendOnline} onModelUpdated={() => setModelVersion((value) => value + 1)} />

              <RoundViewer key={debate.id} rounds={debate.rounds} participants={debate.participants} />
            </>
          ) : <div className="panel page-state">Loading selected debate…</div>}
        </section>
      </main>

      <footer>
        <span>Access: Figshare record 28326899 · Original DDO: Durmus &amp; Cardie</span>
        <span>HW2 MLP · HW3 issue attention · HW4 Siamese belief encoder · 51-debate fixed test set</span>
      </footer>
    </div>
  )
}
