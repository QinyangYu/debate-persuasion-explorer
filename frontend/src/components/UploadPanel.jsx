export default function UploadPanel({ onUpload, state, backendOnline }) {
  function choose(event) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (file) onUpload(file)
  }

  return (
    <div className="upload-box">
      <div className="upload-actions">
        <label className={`upload-button ${!backendOnline || state.busy ? 'disabled' : ''}`}>
          <input type="file" accept=".json,application/json" onChange={choose} disabled={!backendOnline || state.busy} />
          {state.busy ? 'Checking file…' : '⤒ Upload a debate (JSON)'}
        </label>
        <a href="/data/sample_upload.json" download="sample_upload.json" title="A valid example file: one test debate in the upload format">
          Sample file
        </a>
      </div>
      {!backendOnline && <p className="upload-message">Start the backend to upload a debate.</p>}
      {state.message && <p className={`upload-message ${state.error ? 'error' : 'ok'}`}>{state.message}</p>}
      {state.problems?.length > 0 && (
        <ul className="upload-problems">
          {state.problems.slice(0, 8).map((problem) => <li key={problem}>{problem}</li>)}
          {state.problems.length > 8 && <li>…and {state.problems.length - 8} more</li>}
        </ul>
      )}
      {state.warnings?.length > 0 && (
        <ul className="upload-warnings">
          {state.warnings.map((warning) => <li key={warning}>{warning}</li>)}
        </ul>
      )}
    </div>
  )
}
