/*
 * Everything about ONE question: the drill-down where debugging happens. (Phase 11)
 *
 * Reading it top to bottom answers "where did it go wrong?":
 *   1. the question and the correct (gold) answer
 *   2. what our system answered
 *   3. its scores
 *   4. the chunks the LLM read, with the ones from the CORRECT document in green.
 *      No green chunk?  -> a retrieval problem (the LLM never saw the answer).
 *      Green chunk but a wrong answer? -> a generation problem.
 *   5. a link to the full LangSmith trace
 */

import { useTracing } from '../api/hooks'
import type { QuestionResult } from '../api/types'
import { formatCost, formatScore } from '../metrics'

// Show a per-question value: true/false as ✓/✗, numbers with 3 decimals.
function showValue(value: unknown): string {
  if (value === true) return '✓ yes'
  if (value === false) return '✗ no'
  if (typeof value === 'number') return formatScore(value)
  return '–'
}

// The scores worth showing for one question, in a fixed order.
const QUESTION_SCORES = [
  { key: 'recall@5', label: 'Recall@5' },
  { key: 'mrr', label: 'MRR' },
  { key: 'ndcg@10', label: 'nDCG@10' },
  { key: 'faithfulness', label: 'Faithfulness' },
  { key: 'answer_relevancy', label: 'Answer relevancy' },
  { key: 'refused', label: 'Refused' },
  { key: 'contains_gold_answer', label: 'Contains gold' },
]

function TraceLink({ traceId }: { traceId: string | null }) {
  const { data: tracing } = useTracing()
  if (traceId === null) {
    return <span className="muted">No trace (tracing was off for this run).</span>
  }
  const template = tracing?.trace_url_template
  if (!template) {
    return <code>{traceId}</code>
  }
  return (
    <a href={template.replace('{trace_id}', traceId)} target="_blank" rel="noreferrer">
      Open the trace in LangSmith ↗
    </a>
  )
}

export function QuestionDetail({ result, onClose }: { result: QuestionResult; onClose: () => void }) {
  const foundCorrectChunk = result.contexts.some((context) => context.is_correct_document)

  return (
    <div className="detail">
      <div className="detail-header">
        <h3>{result.question}</h3>
        <button className="secondary" onClick={onClose}>
          Close ✕
        </button>
      </div>

      <dl className="facts">
        <dt>Gold answer</dt>
        <dd>{result.gold_answers.join('  |  ')}</dd>
        <dt>Our answer</dt>
        <dd className={result.metrics.refused ? 'refused' : ''}>{result.answer ?? '–'}</dd>
        {result.error && (
          <>
            <dt>Error</dt>
            <dd className="error-text">{result.error}</dd>
          </>
        )}
        {result.metrics.judge_error && (
          <>
            <dt>Judge error</dt>
            <dd className="error-text">{result.metrics.judge_error}</dd>
          </>
        )}
        <dt>Trace</dt>
        <dd>
          <TraceLink traceId={result.trace_id} />
        </dd>
        <dt>Latency / cost</dt>
        <dd>
          {result.latency_ms !== null ? `${Math.round(result.latency_ms)} ms` : '–'} ·{' '}
          {formatCost(result.cost_usd)}
        </dd>
      </dl>

      <div className="score-row">
        {QUESTION_SCORES.map((score) => (
          <div key={score.key} className="score-chip">
            <span className="muted">{score.label}</span>
            <strong>{showValue(result.metrics[score.key])}</strong>
          </div>
        ))}
      </div>

      <h4>
        Chunks the LLM read ({result.contexts.length}){' '}
        <span className="muted">
          — correct document: {result.correct_doc_ids.join(', ')}
          {foundCorrectChunk ? '' : '  → none of these chunks is from it: a RETRIEVAL problem'}
        </span>
      </h4>
      <ol className="contexts">
        {result.contexts.map((context) => (
          <li
            key={`${context.doc_id}-${context.chunk_index}`}
            className={context.is_correct_document ? 'context correct' : 'context'}
          >
            <div className="context-meta">
              {context.is_correct_document ? '✅ correct document' : 'other document'} · {context.doc_id} ·
              chunk {context.chunk_index}
            </div>
            {context.text}
          </li>
        ))}
      </ol>

      <p className="muted">
        Search ranking (documents, best first): {result.retrieved_doc_ids.join(', ') || '–'}
      </p>
    </div>
  )
}
