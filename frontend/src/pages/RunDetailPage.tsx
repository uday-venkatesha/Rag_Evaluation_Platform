/*
 * Page 2: one run, in detail. (Phase 11)
 *
 *   - status and progress (refreshes itself while the run is going)
 *   - the headline numbers
 *   - a chart of how one score is spread over the questions
 *   - every question in a table; filter to the problems, click one to drill down
 */

import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'

import { useRun, useRunQuestions } from '../api/hooks'
import type { QuestionResult } from '../api/types'
import { ScoreHistogram } from '../components/Charts'
import { ErrorBox, Loading, ProgressBar, StatusBadge } from '../components/Feedback'
import { MetricCards } from '../components/MetricCards'
import { QuestionDetail } from '../components/QuestionDetail'
import { formatCost, formatDate, formatDuration, formatScore } from '../metrics'

/*
 * Filters for the question table. Each one is a test: "show this question?"
 * They are the usual places to look for problems.
 */
const FILTERS: { key: string; label: string; keep: (q: QuestionResult) => boolean }[] = [
  { key: 'all', label: 'All', keep: () => true },
  {
    key: 'missed',
    label: 'Search missed (Recall@5 = 0)',
    keep: (q) => q.metrics['recall@5'] === 0,
  },
  { key: 'refused', label: 'Refused', keep: (q) => q.metrics.refused === true },
  {
    key: 'unfaithful',
    label: 'Faithfulness < 1',
    keep: (q) => typeof q.metrics.faithfulness === 'number' && q.metrics.faithfulness < 1,
  },
  {
    key: 'no-gold',
    label: 'Gold answer missing',
    keep: (q) => q.metrics.contains_gold_answer === false,
  },
  { key: 'errors', label: 'Errors', keep: (q) => q.error !== null || q.metrics.judge_error !== undefined },
]

// The scores the chart can show.
const CHART_SCORES = [
  { key: 'faithfulness', label: 'Faithfulness' },
  { key: 'answer_relevancy', label: 'Answer relevancy' },
  { key: 'mrr', label: 'MRR' },
  { key: 'ndcg@10', label: 'nDCG@10' },
]

// Collect one score from every question (skipping questions without it).
function scoresOf(questions: QuestionResult[], key: string): number[] {
  const scores = []
  for (const question of questions) {
    const value = question.metrics[key]
    if (typeof value === 'number') {
      scores.push(value)
    }
  }
  return scores
}

export function RunDetailPage() {
  // The run id comes from the address: /runs/<runId>
  const { runId = '' } = useParams()
  const { data: run, isPending, error } = useRun(runId)
  const isActive = run !== undefined && (run.status === 'queued' || run.status === 'running')
  const questionsQuery = useRunQuestions(runId, run?.status)

  const [filterKey, setFilterKey] = useState('all')
  const [chartKey, setChartKey] = useState('faithfulness')
  const [openQueryId, setOpenQueryId] = useState<string | null>(null)

  if (isPending) return <Loading what="Loading run" />
  if (error) return <ErrorBox error={error} />

  const questions = questionsQuery.data ?? []
  const filter = FILTERS.find((f) => f.key === filterKey) ?? FILTERS[0]
  const shown = questions.filter(filter.keep)
  const openQuestion = questions.find((q) => q.query_id === openQueryId)
  const chartLabel = CHART_SCORES.find((s) => s.key === chartKey)?.label ?? chartKey

  return (
    <>
      <div className="page-header">
        <div>
          <h1>
            {run.name ?? '(no name)'} <StatusBadge status={run.status} />
          </h1>
          <p className="muted mono">{run.id}</p>
          {run.config.description && <p>{run.config.description}</p>}
        </div>
        <div className="actions">
          <Link className="button secondary" to={`/compare?a=${run.id}`}>
            Compare with…
          </Link>
        </div>
      </div>

      {isActive && <ProgressBar answered={run.progress.answered} total={run.progress.total} />}
      {run.status === 'queued' && (
        <p className="muted">Waiting for the worker. Is `make worker` running?</p>
      )}
      {run.error && <ErrorBox error={run.error} />}

      <MetricCards metrics={run.metrics} />

      {/* Facts about the run, and its config: what exactly produced these numbers. */}
      <div className="two-columns">
        <section className="panel">
          <h3>Run</h3>
          <dl className="facts">
            <dt>Dataset</dt>
            <dd>{run.dataset_name}</dd>
            <dt>Questions</dt>
            <dd>
              {run.progress.total}
              {run.metrics?.failed_questions ? ` (${run.metrics.failed_questions} failed)` : ''}
            </dd>
            <dt>Created</dt>
            <dd>{formatDate(run.created_at)}</dd>
            <dt>Took</dt>
            <dd>{formatDuration(run.started_at, run.finished_at)}</dd>
            <dt>Avg latency</dt>
            <dd>{run.metrics?.avg_latency_ms ? `${Math.round(run.metrics.avg_latency_ms)} ms` : '–'}</dd>
            <dt>Cost</dt>
            <dd>{formatCost(run.cost_usd)}</dd>
          </dl>
        </section>
        <section className="panel">
          <h3>Config</h3>
          <dl className="facts">
            <dt>Chunks</dt>
            <dd>
              {run.config.chunk_size} characters, {run.config.chunk_overlap} overlap
            </dd>
            <dt>Search</dt>
            <dd>
              top {run.config.top_k_documents} documents, {run.config.context_chunks} chunks to the LLM
            </dd>
            <dt>Embeddings</dt>
            <dd>{run.config.embedding_model}</dd>
            <dt>LLM / prompt</dt>
            <dd>
              {run.config.llm_model} / {run.config.prompt_version}
            </dd>
            <dt>Judge</dt>
            <dd>{run.config.judge_model}</dd>
          </dl>
        </section>
      </div>

      <section className="panel">
        <div className="panel-header">
          <h3>How {chartLabel} is spread over the questions</h3>
          <select value={chartKey} onChange={(event) => setChartKey(event.target.value)}>
            {CHART_SCORES.map((score) => (
              <option key={score.key} value={score.key}>
                {score.label}
              </option>
            ))}
          </select>
        </div>
        <ScoreHistogram scores={scoresOf(questions, chartKey)} label={chartLabel} />
      </section>

      <section className="panel">
        <div className="panel-header">
          <h3>
            Questions ({shown.length} of {questions.length})
          </h3>
          <div className="filters">
            {FILTERS.map((f) => (
              <button
                key={f.key}
                className={f.key === filterKey ? 'chip active' : 'chip'}
                onClick={() => setFilterKey(f.key)}
              >
                {f.label} ({questions.filter(f.keep).length})
              </button>
            ))}
          </div>
        </div>

        {/* The drill-down opens above the table, so it's easy to see. */}
        {openQuestion && <QuestionDetail result={openQuestion} onClose={() => setOpenQueryId(null)} />}

        {questionsQuery.error && <ErrorBox error={questionsQuery.error} />}
        <div className="table-wrap">
          <table className="clickable">
            <thead>
              <tr>
                <th>Question</th>
                <th>Answer</th>
                <th className="num">Recall@5</th>
                <th className="num">MRR</th>
                <th className="num">Faithful.</th>
                <th className="num">Relevancy</th>
                <th className="num">Gold?</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((q) => (
                <tr
                  key={q.query_id}
                  onClick={() => setOpenQueryId(q.query_id)}
                  className={q.query_id === openQueryId ? 'selected' : ''}
                >
                  <td>{q.question}</td>
                  <td className={q.metrics.refused ? 'refused' : ''}>{q.error ? '⚠️ error' : q.answer}</td>
                  <td className="num">{formatScore(q.metrics['recall@5'])}</td>
                  <td className="num">{formatScore(q.metrics.mrr)}</td>
                  <td className="num">{formatScore(q.metrics.faithfulness)}</td>
                  <td className="num">{formatScore(q.metrics.answer_relevancy)}</td>
                  <td className="num">
                    {q.metrics.contains_gold_answer === undefined ? '–' : q.metrics.contains_gold_answer ? '✓' : '✗'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}
