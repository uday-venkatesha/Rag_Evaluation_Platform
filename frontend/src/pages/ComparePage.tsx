/*
 * Page 3: compare two runs. (Phase 11)
 *
 * The two run ids live in the address (/compare?a=...&b=...), so a comparison
 * can be bookmarked or sent to someone.
 *
 * Read it in this order:
 *   1. the averages, and the change B - A (green = better, red = worse)
 *   2. per question: how many got better vs worse. A small average change
 *      made of "16 better, 32 worse" is real; "3 better, 2 worse" may be luck.
 *   3. the questions that changed, to see WHY.
 */

import { Link, useSearchParams } from 'react-router-dom'

import { useComparison, useRunQuestions, useRuns } from '../api/hooks'
import type { RunSummary } from '../api/types'
import { RunsBarChart } from '../components/Charts'
import { ErrorBox, Loading } from '../components/Feedback'
import { deltaClass, formatDelta, formatScore, metricInfo, shortId } from '../metrics'

function runLabel(run: RunSummary | undefined, id: string): string {
  return run ? `${run.name ?? '(no name)'} (${shortId(run.id)})` : shortId(id)
}

// A dropdown to choose one of the completed runs.
function RunPicker({
  label,
  value,
  runs,
  onChange,
}: {
  label: string
  value: string | undefined
  runs: RunSummary[]
  onChange: (runId: string) => void
}) {
  return (
    <label className="field">
      <span>{label}</span>
      {/* If the id matches no run, show "choose a run…" rather than a wrong run. */}
      <select
        value={runs.some((run) => run.id === value) ? value : ''}
        onChange={(event) => onChange(event.target.value)}
      >
        <option value="" disabled>
          choose a run…
        </option>
        {runs.map((run) => (
          <option key={run.id} value={run.id}>
            {runLabel(run, run.id)}
          </option>
        ))}
      </select>
    </label>
  )
}

// Show a per-question value: booleans as ✓/✗, numbers with 3 decimals.
function showValue(value: number | boolean): string {
  if (typeof value === 'boolean') return value ? '✓' : '✗'
  return formatScore(value)
}

export function ComparePage() {
  const [params, setParams] = useSearchParams()
  const a = params.get('a') ?? undefined
  const b = params.get('b') ?? undefined

  const runsQuery = useRuns()
  const comparisonQuery = useComparison(a, b)
  // The questions' text, for the "what changed" list.
  const questionsQuery = useRunQuestions(b, 'completed')

  function choose(which: 'a' | 'b', runId: string) {
    const next = new URLSearchParams(params)
    next.set(which, runId)
    setParams(next)
  }

  if (runsQuery.isPending) return <Loading what="Loading runs" />
  if (runsQuery.error) return <ErrorBox error={runsQuery.error} />

  const completed = runsQuery.data.filter((run) => run.status === 'completed')
  const runA = runsQuery.data.find((run) => run.id === a)
  const runB = runsQuery.data.find((run) => run.id === b)
  const comparison = comparisonQuery.data

  const questionText: Record<string, string> = {}
  for (const question of questionsQuery.data ?? []) {
    questionText[question.query_id] = question.question
  }

  return (
    <>
      <div className="page-header">
        <h1>Compare runs</h1>
      </div>

      <div className="pickers">
        <RunPicker label="Run A (before)" value={a} runs={completed} onChange={(id) => choose('a', id)} />
        <span className="vs">vs</span>
        <RunPicker label="Run B (after)" value={b} runs={completed} onChange={(id) => choose('b', id)} />
      </div>

      {(a === undefined || b === undefined) && <p className="muted">Choose two completed runs.</p>}
      {a !== undefined && a === b && <p className="muted">Choose two different runs.</p>}
      {comparisonQuery.isLoading && <Loading what="Comparing" />}
      {comparisonQuery.error && <ErrorBox error={comparisonQuery.error} />}

      {comparison && (
        <>
          <div className="two-columns">
            <section className="panel">
              <h3>Averages</h3>
              <table>
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th className="num">A</th>
                    <th className="num">B</th>
                    <th className="num">B − A</th>
                  </tr>
                </thead>
                <tbody>
                  {comparison.metrics.map((row) => (
                    <tr key={row.name}>
                      <td title={metricInfo(row.name)?.explanation}>{metricInfo(row.name)?.label ?? row.name}</td>
                      <td className="num">{formatScore(row.a)}</td>
                      <td className="num">{formatScore(row.b)}</td>
                      <td className={`num delta ${deltaClass(row.name, row.delta)}`}>{formatDelta(row.delta)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="muted">
                Green = better, red = worse. (For the refusal rate, lower is better.)
              </p>
            </section>

            <section className="panel">
              <h3>Question by question ({comparison.questions_in_both} in both runs)</h3>
              <table>
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th className="num">B better</th>
                    <th className="num">B worse</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(comparison.per_question).map(([name, counts]) => (
                    <tr key={name}>
                      <td>{metricInfo(name)?.label ?? name}</td>
                      <td className="num delta good">{counts.better}</td>
                      <td className="num delta bad">{counts.worse}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="muted">
                Many questions moving the same way = a real effect. A few moving both ways may just be
                luck (see the sign test in the Phase 9 note).
              </p>
            </section>
          </div>

          <section className="panel">
            <h3>Averages side by side</h3>
            <RunsBarChart
              nameA={runLabel(runA, comparison.run_a)}
              nameB={runLabel(runB, comparison.run_b)}
              rows={comparison.metrics.map((row) => ({
                metric: metricInfo(row.name)?.label ?? row.name,
                a: row.a,
                b: row.b,
              }))}
            />
          </section>

          <section className="panel">
            <h3>Questions that changed ({comparison.changed.length})</h3>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Question</th>
                    <th>What changed (A → B)</th>
                  </tr>
                </thead>
                <tbody>
                  {comparison.changed.map((change) => (
                    <tr key={change.query_id}>
                      <td>{questionText[change.query_id] ?? change.query_id}</td>
                      <td>
                        {Object.entries(change.differences).map(([name, values]) => {
                          const improved = values.b > values.a
                          return (
                            <span key={name} className={`change ${improved ? 'good' : 'bad'}`}>
                              {metricInfo(name)?.label ?? name}: {showValue(values.a)} → {showValue(values.b)}
                            </span>
                          )
                        })}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="muted">
              Open a run to read the answers: <Link to={`/runs/${comparison.run_a}`}>run A</Link> ·{' '}
              <Link to={`/runs/${comparison.run_b}`}>run B</Link>
            </p>
          </section>
        </>
      )}
    </>
  )
}
