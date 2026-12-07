/*
 * The row of headline numbers at the top of a run, grouped by stage:
 * first the search (retrieval), then the answers (generation). (Phase 11)
 */

import type { RunMetrics } from '../api/types'
import { HEADLINE_METRICS, formatScore } from '../metrics'

export function MetricCards({ metrics }: { metrics: RunMetrics | null }) {
  const stages = [
    { stage: 'retrieval', title: '🔎 Retrieval: did we find the right text?' },
    { stage: 'generation', title: '✍️ Generation: is the answer good?' },
  ]
  return (
    <div className="metric-groups">
      {stages.map(({ stage, title }) => (
        <section key={stage}>
          <h3 className="group-title">{title}</h3>
          <div className="cards">
            {HEADLINE_METRICS.filter((metric) => metric.stage === stage).map((metric) => (
              // `title` = the tooltip you see when hovering over a card.
              <div className="card" key={metric.key} title={metric.explanation}>
                <div className="card-label">{metric.label} ⓘ</div>
                <div className="card-value">{formatScore(metrics?.[metric.key])}</div>
              </div>
            ))}
          </div>
        </section>
      ))}
    </div>
  )
}
