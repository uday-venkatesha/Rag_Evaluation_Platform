/*
 * Page 1: the list of all runs, newest first. (Phase 11)
 *
 * Tick two runs and press "Compare" to see them side by side.
 * While any run is queued or running, the list refreshes itself every 2 seconds.
 */

import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'

import { useRuns } from '../api/hooks'
import { ErrorBox, Loading, StatusBadge } from '../components/Feedback'
import { HEADLINE_METRICS, formatCost, formatDate, formatScore, shortId } from '../metrics'

export function RunsPage() {
  const { data: runs, isPending, error } = useRuns()
  // The ids of the ticked runs (at most 2).
  const [selected, setSelected] = useState<string[]>([])
  const navigate = useNavigate()

  function toggle(runId: string) {
    if (selected.includes(runId)) {
      setSelected(selected.filter((id) => id !== runId))
    } else {
      // Keep the last two ticked: ticking a third replaces the oldest.
      setSelected([...selected, runId].slice(-2))
    }
  }

  if (isPending) return <Loading what="Loading runs" />
  if (error) return <ErrorBox error={error} />

  return (
    <>
      <div className="page-header">
        <h1>Runs</h1>
        <div className="actions">
          <button
            disabled={selected.length !== 2}
            onClick={() => navigate(`/compare?a=${selected[0]}&b=${selected[1]}`)}
            title="Tick two runs to compare them"
          >
            Compare {selected.length}/2
          </button>
          <Link className="button" to="/new">
            + New run
          </Link>
        </div>
      </div>

      {runs.length === 0 ? (
        <p>
          No runs yet. <Link to="/new">Start one</Link>.
        </p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th />
                <th>Run</th>
                <th>Status</th>
                <th>Created</th>
                {HEADLINE_METRICS.map((metric) => (
                  <th key={metric.key} className="num" title={metric.explanation}>
                    {metric.label}
                  </th>
                ))}
                <th className="num">Cost</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((run) => (
                <tr key={run.id}>
                  <td>
                    <input
                      type="checkbox"
                      checked={selected.includes(run.id)}
                      onChange={() => toggle(run.id)}
                      aria-label={`Select run ${run.name ?? run.id} to compare`}
                    />
                  </td>
                  <td>
                    <Link to={`/runs/${run.id}`}>{run.name ?? '(no name)'}</Link>{' '}
                    <span className="muted mono">{shortId(run.id)}</span>
                  </td>
                  <td>
                    <StatusBadge status={run.status} />
                  </td>
                  <td className="muted">{formatDate(run.created_at)}</td>
                  {HEADLINE_METRICS.map((metric) => (
                    <td key={metric.key} className="num">
                      {formatScore(run.metrics?.[metric.key])}
                    </td>
                  ))}
                  <td className="num">{formatCost(run.cost_usd)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  )
}
