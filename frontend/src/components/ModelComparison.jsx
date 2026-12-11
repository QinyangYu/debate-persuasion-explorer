import { useEffect, useState } from 'react'

const COLUMNS = [
  ['validation_pr_auc', 'Validation PR-AUC', 'Primary metric and model-selection criterion: how well switchers are ranked above stayers (random ranking = switch rate, 6.4%)'],
  ['test_pr_auc', 'Test PR-AUC', 'The same on the 51 fixed test debates (random ranking = 12.4%)'],
  ['test_balanced_accuracy', 'Test balanced accuracy', 'Mean of Switch recall and Stay recall at the calibrated threshold'],
  ['test_switch_f1', 'Test Switch F1', 'Harmonic mean of Switch precision and recall at the calibrated threshold'],
]

function meanSd(value, digits = 3) {
  if (!value) return '–'
  return `${value.mean.toFixed(digits)} ± ${value.sd.toFixed(digits)}`
}

function paired(value) {
  if (!value) return 'baseline'
  const sign = value.mean >= 0 ? '+' : '−'
  return `${sign}${Math.abs(value.mean).toFixed(4)} (${value.seeds_better}/${value.seeds} seeds)`
}

export default function ModelComparison({ backendOnline, modelVersion }) {
  const [info, setInfo] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!backendOnline) return
    fetch('/api/model')
      .then((response) => {
        if (!response.ok) throw new Error('Model information is unavailable.')
        return response.json()
      })
      .then((body) => {
        setInfo(body)
        setError('')
      })
      .catch((reason) => setError(reason.message))
  }, [backendOnline, modelVersion])

  const comparison = info?.comparison
  return (
    <section className="model-comparison panel">
      <div className="panel-heading">
        <div>
          <span className="step-label">04</span>
          <h2>Compare the models</h2>
        </div>
        {comparison && <span className="count-badge">{comparison.seeds.length} seeds each</span>}
      </div>
      {!backendOnline && <p className="prediction-state">Start the backend to see the model comparison.</p>}
      {error && <p className="prediction-state error">{error}</p>}
      {backendOnline && info && !comparison && <p className="prediction-state">Run the HW4 experiments and analysis to fill this table.</p>}
      {comparison && (
        <>
          <div className="comparison-scroll">
            <table className="comparison-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th title="Trainable parameters">Parameters</th>
                  {COLUMNS.map(([key, label, help]) => <th key={key} title={help}>{label}</th>)}
                  <th title="Same-seed difference in validation PR-AUC from the HW2 MLP; seeds where the model is better">Δ validation vs. HW2</th>
                </tr>
              </thead>
              <tbody>
                {comparison.variants.map((variant) => (
                  <tr key={variant.key} className={variant.key === comparison.primary ? 'primary' : ''}>
                    <td>
                      {variant.key === comparison.primary && <b title="Primary model in the app">★ </b>}
                      {variant.label}
                      {!variant.in_app && <small> (experiment only)</small>}
                    </td>
                    <td>
                      {variant.parameters.toLocaleString()}
                      {variant.trainable_parameters !== variant.parameters && <small> ({variant.trainable_parameters.toLocaleString()} trained)</small>}
                    </td>
                    {COLUMNS.map(([key]) => <td key={key}>{meanSd(variant.metrics[key])}</td>)}
                    <td>{paired(variant.paired_validation_vs_hw2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="comparison-note">
            Mean ± standard deviation over seeds. {comparison.selection_rule} The test set (51 debates, 231 switchers) was never used for any choice; with so few switchers, test differences smaller than the seed-to-seed spread are noise.
          </p>
        </>
      )}
    </section>
  )
}
