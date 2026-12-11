import { useEffect, useState } from 'react'

const labels = ['Needs review', 'Notable switch', 'Stable stance', 'Exclude later']

function signed(value) {
  return `${value >= 0 ? '+' : ''}${value.toFixed(2)}`
}

function debaterLine(name, elo, agreement, sharedIssues) {
  const who = `${name || 'unknown'} (Elo ${elo || 'unavailable'})`
  if (agreement == null) return `${who}; no shared big issues`
  return `${who}; belief agreement ${signed(agreement)} over ${sharedIssues} shared issues`
}

function ModelRows({ models }) {
  return (
    <div className="model-rows" role="table" aria-label="Switch probability from each model">
      {models.map((model) => (
        <div className={`model-row ${model.primary ? 'primary' : ''}`} role="row" key={model.key}>
          <span className="model-name" role="cell" title={model.primary ? 'Primary model: best mean validation Switch PR-AUC' : ''}>
            {model.primary && <b aria-label="primary">★ </b>}{model.label}
          </span>
          <span className="model-bar" role="cell" title={`Decision threshold ${(model.decision_threshold * 100).toFixed(1)}%`}>
            <i style={{ width: `${model.switch_probability * 100}%` }} />
            <em style={{ left: `${model.decision_threshold * 100}%` }} />
          </span>
          <span className="model-probability" role="cell">{(model.switch_probability * 100).toFixed(1)}%</span>
          <span className={`model-call ${model.predicted_switched ? 'switch' : 'stay'}`} role="cell">
            {model.predicted_switched ? 'Switch' : 'Stay'}
            {model.matches_observed != null && <i className={model.matches_observed ? 'correct' : 'incorrect'}>{model.matches_observed ? ' ✓' : ' ✕'}</i>}
          </span>
        </div>
      ))}
    </div>
  )
}

export default function DetailPanel({ voter, profile, annotation, onSave, backendOnline, prediction, predictionLoading, predictionError }) {
  const [label, setLabel] = useState('Needs review')
  const [note, setNote] = useState('')
  const [message, setMessage] = useState('')

  useEffect(() => {
    setLabel(annotation?.label || (voter?.switched ? 'Notable switch' : 'Stable stance'))
    setNote(annotation?.note || '')
    setMessage('')
  }, [voter?.username])

  if (!voter) {
    return (
      <aside className="detail-panel panel empty-detail">
        <div className="empty-orbit"><span>+</span></div>
        <h2>Select a voter</h2>
        <p>Click any outer node to inspect its recorded transition and add a research label.</p>
      </aside>
    )
  }

  const beliefs = prediction?.input_summary?.beliefs
  const learned = prediction?.learned_beliefs
  const predictable = voter.predictable ?? voter.is_valid_transition
  const observed = prediction?.observed_switched != null

  async function submit(event) {
    event.preventDefault()
    const result = await onSave(voter.username, label, note.trim())
    setMessage(result.stored === 'database' ? 'Saved to SQLite' : 'Saved in this browser')
  }

  return (
    <aside className="detail-panel panel">
      <div className="panel-heading compact">
        <div>
          <span className="step-label">03</span>
          <h2>Voter detail</h2>
        </div>
        <span className={`change-badge ${voter.switched ? 'yes' : ''}`}>{voter.switched ? 'Changed' : 'Stable'}</span>
      </div>
      <div className="voter-identity">
        <div className="avatar">{voter.username.slice(0, 2).toUpperCase()}</div>
        <div><strong>{voter.username}</strong><span>{voter.vote_time || 'Vote time unavailable'}</span></div>
      </div>
      <div className="transition-flow">
        <div className={voter.before.toLowerCase()}><span>Before</span><strong>{voter.before}</strong></div>
        <b>→</b>
        <div className={voter.after.toLowerCase()}><span>After</span><strong>{voter.after}</strong></div>
      </div>
      {profile && (
        <div className="profile-grid">
          <div title="Political ideology self-reported on the user's Debate.org profile"><span>Self-reported politics</span><b>{profile.political_ideology || 'Not available'}</b></div>
          <div title="Debate.org's Elo-style participant rating"><span>Debate.org Elo</span><b>{profile.elo_ranking || 'Not available'}</b></div>
          <div title="Number of debates in which this user was a debater"><span>As participant</span><b>{profile.number_of_all_debates}</b></div>
          <div title="Number of debates on which this user cast a vote"><span>Votes cast</span><b>{profile.number_of_voted_debates}</b></div>
        </div>
      )}
      <section className="prediction-card">
        <div className="prediction-title"><h3>Model predictions</h3></div>
        {!predictable && (
          <p className="prediction-state">
            Not predicted. The model covers only voters whose recorded stance is PRO or CON both before and after the debate. This record is {voter.before} → {voter.after}, so there is no Stay/Switch outcome to predict or check.
          </p>
        )}
        {predictionLoading && <p className="prediction-state">Running inference…</p>}
        {predictionError && <p className="prediction-state error">{predictionError}</p>}
        {prediction && !predictionLoading && (
          <>
            <div className="prediction-primary">
              <span>Predicted result · {prediction.primary_model}</span>
              <strong>{prediction.predicted_class} · {prediction.predicted_transition}</strong>
            </div>
            <div className="probability-row"><span>Switch probability</span><b>{(prediction.switch_probability * 100).toFixed(1)}%</b></div>
            <div className="probability-track"><i style={{ width: `${prediction.switch_probability * 100}%` }} /></div>
            <div className="probability-classes">
              {Object.entries(prediction.probabilities).map(([name, probability]) => <span key={name}><i>{name.replaceAll(' ', '')}</i><b>{(probability * 100).toFixed(1)}%</b></span>)}
            </div>
            {observed ? (
              <p className={`prediction-check ${prediction.predicted_switched === prediction.observed_switched ? 'correct' : 'incorrect'}`}>
                {prediction.predicted_switched === prediction.observed_switched ? '✓ Matches the recorded Switch/Stay outcome' : '✕ Does not match the recorded Switch/Stay outcome'}
              </p>
            ) : (
              <p className="prediction-check pending">No recorded after stance, so this prediction cannot be checked.</p>
            )}
            {prediction.models?.length > 1 && (
              <>
                <div className="model-rows-title">
                  <span>All models</span>
                  <small>bar = Switch probability · tick = decision threshold</small>
                </div>
                <ModelRows models={prediction.models} />
              </>
            )}
            <details className="model-inputs">
              <summary>Model inputs used for this prediction</summary>
              <ul>
                <li><b>Initial stance:</b> {prediction.before}</li>
                <li><b>Debate:</b> {prediction.input_summary.category}; {prediction.input_summary.rounds} {prediction.input_summary.rounds === 1 ? 'round' : 'rounds'}</li>
                <li><b>Arguments:</b> {prediction.input_summary.pro_argument_words} PRO words and {prediction.input_summary.con_argument_words} CON words, plus separate hashed text vectors{prediction.input_summary.text_embeddings ? ' and MiniLM sentence-embedding vectors' : ''}</li>
                <li><b>User profile:</b> politics {prediction.input_summary.political_ideology || 'unavailable'}; religion {prediction.input_summary.religious_ideology || 'unavailable'}; Elo {prediction.input_summary.elo_ranking || 'unavailable'}</li>
                <li><b>User activity:</b> {prediction.input_summary.debates_as_participant ?? 'unavailable'} debates; {prediction.input_summary.votes_cast ?? 'unavailable'} votes</li>
                {beliefs && (
                  <>
                    <li><b>Big-issue beliefs:</b> stances on {beliefs.voter_issues_answered} of 48 Debate.org big issues</li>
                    <li><b>Initially backed debater:</b> {debaterLine(beliefs.same_side_debater, beliefs.same_side_debater_elo, beliefs.same_side_agreement, beliefs.same_side_shared_issues)}</li>
                    <li><b>Opposing debater:</b> {debaterLine(beliefs.other_side_debater, beliefs.other_side_debater_elo, beliefs.other_side_agreement, beliefs.other_side_shared_issues)}</li>
                    <li title="Agreement with the opposing debater minus agreement with the initially backed debater. Positive values mean the voter's beliefs sit closer to the other side."><b>Relative dissonance:</b> {beliefs.relative_dissonance == null ? 'unavailable (needs shared issues with both debaters)' : signed(beliefs.relative_dissonance)}</li>
                  </>
                )}
                {learned && (
                  <li title="Cosine similarity of belief embeddings from the HW4 Siamese encoder; learned dissonance = similarity with the opposing debater minus similarity with the backed debater">
                    <b>Learned belief similarity (HW4 encoder):</b> backed debater {signed(learned.similarity_same)}, opposing debater {signed(learned.similarity_opposing)}; learned dissonance {signed(learned.learned_relative_dissonance)}
                  </li>
                )}
              </ul>
              <small>The recorded after stance and post-debate judging fields are excluded.</small>
            </details>
          </>
        )}
        {predictable && !prediction && !predictionLoading && !predictionError && <p className="prediction-state">Start the backend and train the model to enable inference.</p>}
      </section>
      <form className="annotation-form" onSubmit={submit}>
        <div className="annotation-title">
          <div><h3>Research annotation</h3></div>
          <small title="Where this optional manual label and note will be stored">{backendOnline ? 'SQLite' : 'Local'}</small>
        </div>
        <p className="annotation-help">Optional manual label and note for later research review.</p>
        <label>
          <span>Label</span>
          <select value={label} onChange={(event) => setLabel(event.target.value)}>
            {labels.map((item) => <option key={item}>{item}</option>)}
          </select>
        </label>
        <label>
          <span>Note</span>
          <textarea value={note} onChange={(event) => setNote(event.target.value)} placeholder="Why is this transition noteworthy?" rows="3" />
        </label>
        <button type="submit">Save annotation</button>
        {message && <p className="save-message">✓ {message}</p>}
      </form>
    </aside>
  )
}
