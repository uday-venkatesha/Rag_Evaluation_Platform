/*
 * Small building blocks used on every page: loading, errors, status badges,
 * and the progress bar. (Phase 11)
 *
 * A React "component" is a function that returns what to show. Its inputs
 * are called "props", e.g. <StatusBadge status="running" />.
 */

import type { RunStatus } from '../api/types'

export function Loading({ what = 'Loading' }: { what?: string }) {
  return <p className="muted">{what}…</p>
}

// Show any error as a red box with its message.
export function ErrorBox({ error }: { error: unknown }) {
  const message = error instanceof Error ? error.message : String(error)
  return <div className="error-box">⚠️ {message}</div>
}

// A coloured pill: queued (grey), running (blue), completed (green), failed (red).
export function StatusBadge({ status }: { status: RunStatus }) {
  return <span className={`badge badge-${status}`}>{status}</span>
}

// "answered 37 / 200" with a bar.
export function ProgressBar({ answered, total }: { answered: number; total: number }) {
  const percent = total > 0 ? Math.round((answered / total) * 100) : 0
  return (
    <div className="progress">
      <div className="progress-track">
        <div className="progress-fill" style={{ width: `${percent}%` }} />
      </div>
      <span className="muted">
        answered {answered} / {total} ({percent}%)
      </span>
    </div>
  )
}
