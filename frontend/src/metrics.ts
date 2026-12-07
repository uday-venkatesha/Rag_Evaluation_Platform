/*
 * The headline metrics: their names, plain-English meaning, and how to show them.
 * (Phase 11) Used by the metric cards, the runs table and the compare page.
 */

export interface MetricInfo {
  key: string // the name in the API's JSON, e.g. "recall@5"
  label: string // the name shown on screen
  explanation: string // shown when you hover over the label
  higherIsBetter: boolean // refusals are the one metric where LOWER is better
  stage: 'retrieval' | 'generation'
}

// The same 7 metrics, in the same order, as `make runs` (HEADLINE in runner.py).
export const HEADLINE_METRICS: MetricInfo[] = [
  {
    key: 'recall@5',
    label: 'Recall@5',
    explanation: 'How often the correct document is in the top 5 search results.',
    higherIsBetter: true,
    stage: 'retrieval',
  },
  {
    key: 'mrr',
    label: 'MRR',
    explanation: 'How high the first correct document is ranked: 1st = 1.0, 2nd = 0.5, 3rd = 0.33...',
    higherIsBetter: true,
    stage: 'retrieval',
  },
  {
    key: 'ndcg@10',
    label: 'nDCG@10',
    explanation: 'How good the whole top-10 ranking is: correct documents near the top count more.',
    higherIsBetter: true,
    stage: 'retrieval',
  },
  {
    key: 'faithfulness',
    label: 'Faithfulness',
    explanation: 'Share of the claims in the answer that the retrieved text supports (catches hallucinations). Refusals are not judged.',
    higherIsBetter: true,
    stage: 'generation',
  },
  {
    key: 'answer_relevancy',
    label: 'Answer relevancy',
    explanation: 'Does the answer address the question? (The judge guesses the question back from the answer.)',
    higherIsBetter: true,
    stage: 'generation',
  },
  {
    key: 'refusal_rate',
    label: 'Refusal rate',
    explanation: 'Share of questions answered with "I don\'t know". Lower is better, but a refusal beats a made-up answer.',
    higherIsBetter: false,
    stage: 'generation',
  },
  {
    key: 'contains_gold_answer',
    label: 'Contains gold',
    explanation: 'Share of answers that contain the correct SQuAD answer word for word (a free check, no LLM).',
    higherIsBetter: true,
    stage: 'generation',
  },
]

// Look up a metric's info by its key (undefined if it isn't a headline metric).
export function metricInfo(key: string): MetricInfo | undefined {
  return HEADLINE_METRICS.find((metric) => metric.key === key)
}

// ---- Formatting --------------------------------------------------------------

// 0.85417 -> "0.854";  missing -> "–"
export function formatScore(value: number | null | undefined): string {
  if (value === null || value === undefined) {
    return '–'
  }
  return value.toFixed(3)
}

// 0.0036 -> "$0.0036"
export function formatCost(value: number | null | undefined): string {
  if (value === null || value === undefined) {
    return '–'
  }
  return `$${value.toFixed(4)}`
}

// +0.032 / -0.036 (always with a sign, so the direction is obvious)
export function formatDelta(value: number | null | undefined): string {
  if (value === null || value === undefined) {
    return '–'
  }
  return `${value >= 0 ? '+' : ''}${value.toFixed(3)}`
}

// "2026-12-05T23:41:02Z" -> "Dec 5, 23:41" (in your own time zone)
export function formatDate(value: string | null): string {
  if (value === null) {
    return '–'
  }
  return new Date(value).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

// How long between two dates: "24s" or "6m 12s".
export function formatDuration(start: string | null, end: string | null): string {
  if (start === null || end === null) {
    return '–'
  }
  const seconds = Math.round((new Date(end).getTime() - new Date(start).getTime()) / 1000)
  if (seconds < 60) {
    return `${seconds}s`
  }
  return `${Math.floor(seconds / 60)}m ${seconds % 60}s`
}

// Run ids are long uuids; the first 8 characters are enough to recognise one.
export function shortId(id: string): string {
  return id.slice(0, 8)
}

/*
 * Is a change good, bad or neutral? For most metrics up is good; for the
 * refusal rate, down is good. Returns a CSS class name.
 */
export function deltaClass(key: string, delta: number | null | undefined): string {
  if (delta === null || delta === undefined || Math.abs(delta) < 0.0005) {
    return 'neutral'
  }
  const higherIsBetter = metricInfo(key)?.higherIsBetter ?? true
  const improved = higherIsBetter ? delta > 0 : delta < 0
  return improved ? 'good' : 'bad'
}
