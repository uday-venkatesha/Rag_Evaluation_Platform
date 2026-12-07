/*
 * Talking to the API: one small function per endpoint. (Phase 11)
 *
 * Every function returns a Promise ("an answer that arrives later") with a
 * typed result. Pages never call fetch() themselves; they use these, through
 * the hooks in hooks.ts.
 */

import type {
  Comparison,
  ConfigPreset,
  DatasetInfo,
  Health,
  QuestionResult,
  RunConfig,
  RunDetail,
  RunSummary,
  Tracing,
} from './types'

// Where the API lives. It can be changed without touching the code, by
// setting VITE_API_URL (for example in frontend/.env.local).
export const API_URL: string = import.meta.env.VITE_API_URL ?? 'http://localhost:8001'

// An error from the API, keeping its status code (404, 400, 503...) and message.
export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

/*
 * The API explains errors in a "detail" field. It is either a sentence
 * (our own 400/404/503 errors) or a list of problems (FastAPI's 422 errors:
 * one entry per invalid field). Turn either into one readable sentence.
 */
function errorMessage(body: unknown, fallback: string): string {
  if (typeof body !== 'object' || body === null || !('detail' in body)) {
    return fallback
  }
  const detail = (body as { detail: unknown }).detail
  if (typeof detail === 'string') {
    return detail
  }
  if (Array.isArray(detail)) {
    const problems: string[] = []
    for (const problem of detail) {
      // e.g. loc = ["body", "chunk_size"], msg = "Input should be greater than 0"
      const field = Array.isArray(problem.loc) ? problem.loc.slice(1).join('.') : ''
      problems.push(field ? `${field}: ${problem.msg}` : String(problem.msg))
    }
    return problems.join('; ')
  }
  return fallback
}

// Send one request and return the JSON answer, or throw an ApiError.
async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_URL}${path}`, {
      ...options,
      headers: { 'Content-Type': 'application/json' },
    })
  } catch {
    // fetch() itself fails when nothing answers at that address at all.
    throw new ApiError(0, `Cannot reach the API at ${API_URL}. Is \`make api\` running?`)
  }

  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) {
    throw new ApiError(response.status, errorMessage(body, `${response.status} ${response.statusText}`))
  }
  return body as T
}

// ---- One function per endpoint ----------------------------------------------

export function getRuns(): Promise<RunSummary[]> {
  return request('/runs')
}

export function getRun(runId: string): Promise<RunDetail> {
  return request(`/runs/${runId}`)
}

export function getRunQuestions(runId: string): Promise<QuestionResult[]> {
  return request(`/runs/${runId}/questions`)
}

export function getComparison(a: string, b: string): Promise<Comparison> {
  const params = new URLSearchParams({ a, b })
  return request(`/runs/compare?${params}`)
}

export function startRun(config: RunConfig): Promise<RunDetail> {
  return request('/runs', { method: 'POST', body: JSON.stringify(config) })
}

export function getHealth(): Promise<Health> {
  // /health answers 503 with a body when something is down; we want that body,
  // not an error, so this one uses fetch directly.
  return fetch(`${API_URL}/health`)
    .then((response) => response.json() as Promise<Health>)
    .catch(() => ({ status: 'unreachable', database: false, queue: false }))
}

export function getDatasets(): Promise<DatasetInfo[]> {
  return request('/datasets')
}

export function getConfigPresets(): Promise<ConfigPreset[]> {
  return request('/configs')
}

export function getTracing(): Promise<Tracing> {
  return request('/tracing')
}
