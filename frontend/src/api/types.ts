/*
 * The shapes of the API's answers, written in TypeScript. (Phase 11)
 *
 * These mirror backend/src/rag_eval/api/schemas.py field for field. That file
 * is the CONTRACT: if a field is renamed there, it must be renamed here too.
 * TypeScript then shows an error everywhere the old name is still used,
 * instead of the page silently showing "undefined".
 *
 * (`string | null` means "a string, or nothing".)
 */

export type RunStatus = 'queued' | 'running' | 'completed' | 'failed'

// The settings of one run (RunConfig in the backend, configs/*.yaml on disk).
export interface RunConfig {
  name: string
  description: string | null
  dataset: string
  sample: number | null // null = all questions
  chunk_size: number
  chunk_overlap: number
  embedding_model: string
  top_k_documents: number
  context_chunks: number
  llm_model: string
  prompt_version: string
  judge_model: string
  judge_concurrency: number
}

// The averages of a run. Every value may be missing (null) until it's completed.
// `[name: string]: ...` allows the extra keys too, like "recall@10".
export interface RunMetrics {
  'recall@5'?: number | null
  mrr?: number | null
  'ndcg@10'?: number | null
  faithfulness?: number | null
  answer_relevancy?: number | null
  refusal_rate?: number | null
  contains_gold_answer?: number | null
  questions?: number
  failed_questions?: number
  unjudged_answers?: number
  avg_latency_ms?: number | null
  [name: string]: number | null | undefined
}

export interface RunSummary {
  id: string
  name: string | null
  status: RunStatus
  dataset_name: string
  created_at: string // a date as text, e.g. "2026-12-05T23:41:02Z"
  started_at: string | null
  finished_at: string | null
  cost_usd: number | null
  metrics: RunMetrics | null
  error: string | null
}

export interface Progress {
  answered: number
  total: number
}

export interface RunDetail extends RunSummary {
  config: RunConfig
  progress: Progress
}

// One chunk the LLM read when answering.
export interface Context {
  doc_id: string
  chunk_index: number
  text: string
  is_correct_document: boolean // is it from a document in the answer key?
}

// The scores of ONE question. Generation scores are null for refusals.
export interface QuestionMetrics {
  mrr?: number
  'recall@5'?: number
  'ndcg@10'?: number
  faithfulness?: number | null
  answer_relevancy?: number | null
  refused?: boolean
  contains_gold_answer?: boolean
  judged?: boolean
  judge_error?: string
  [name: string]: number | boolean | string | null | undefined
}

export interface QuestionResult {
  query_id: string
  question: string
  gold_answers: string[]
  answer: string | null
  correct_doc_ids: string[]
  retrieved_doc_ids: string[]
  contexts: Context[]
  metrics: QuestionMetrics
  latency_ms: number | null
  cost_usd: number | null
  trace_id: string | null
  error: string | null
}

export interface MetricComparison {
  name: string
  a: number | null
  b: number | null
  delta: number | null // b - a
}

export interface Comparison {
  run_a: string
  run_b: string
  metrics: MetricComparison[]
  per_question: Record<string, { better: number; worse: number }>
  changed: {
    query_id: string
    differences: Record<string, { a: number | boolean; b: number | boolean }>
  }[]
  questions_in_both: number
}

export interface Health {
  status: string
  database: boolean
  queue: boolean
}

export interface DatasetInfo {
  name: string
  documents: number
  questions: number
}

export interface ConfigPreset {
  file: string
  config: RunConfig
}

export interface Tracing {
  enabled: boolean
  trace_url_template: string | null // contains "{trace_id}" to fill in
}
