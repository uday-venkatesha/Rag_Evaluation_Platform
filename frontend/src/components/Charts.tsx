/*
 * The two charts of the dashboard, drawn with Recharts. (Phase 11)
 *
 *   ScoreHistogram   how ONE score is spread over the questions of a run
 *   RunsBarChart     two runs' averages side by side (compare page)
 *
 * WHY A HISTOGRAM AND NOT JUST THE AVERAGE?
 * -----------------------------------------
 * An average of 0.85 can mean "everything is pretty good" or "most are perfect
 * and a few are terrible". The histogram shows which. The terrible ones are the
 * questions worth opening.
 */

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

// Colours (from a palette checked for colour-blind readers): run A blue, run B orange.
const COLOR_A = '#257de0'
const COLOR_B = '#f47230'
const AXIS_TEXT = { fill: '#666666', fontSize: 12 }
const GRID = '#e6e6e6'

/*
 * Put scores between 0 and 1 into 5 buckets: 0–0.2, 0.2–0.4, ... 0.8–1.0.
 * (A score of exactly 1.0 goes into the last bucket.)
 */
function bucketScores(scores: number[]) {
  const buckets = []
  for (let i = 0; i < 5; i++) {
    buckets.push({ range: `${(i * 0.2).toFixed(1)}–${((i + 1) * 0.2).toFixed(1)}`, questions: 0 })
  }
  for (const score of scores) {
    const index = Math.min(Math.floor(score * 5), 4)
    buckets[index].questions += 1
  }
  return buckets
}

export function ScoreHistogram({ scores, label }: { scores: number[]; label: string }) {
  if (scores.length === 0) {
    return <p className="muted">No {label} scores yet.</p>
  }
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={bucketScores(scores)} margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="range" tick={AXIS_TEXT} tickLine={false} axisLine={{ stroke: GRID }} />
        <YAxis allowDecimals={false} tick={AXIS_TEXT} tickLine={false} axisLine={false} width={32} />
        <Tooltip
          cursor={{ fill: 'rgba(0,0,0,0.04)' }}
          formatter={(value) => [`${value} questions`, `${label}`]}
          labelFormatter={(range) => `score ${range}`}
        />
        <Bar dataKey="questions" fill={COLOR_A} radius={[4, 4, 0, 0]} maxBarSize={56} />
      </BarChart>
    </ResponsiveContainer>
  )
}

export interface PairedValue {
  metric: string // the label, e.g. "MRR"
  a: number | null
  b: number | null
}

export function RunsBarChart({ rows, nameA, nameB }: { rows: PairedValue[]; nameA: string; nameB: string }) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={rows} margin={{ top: 8, right: 8, bottom: 8, left: 0 }} barGap={2}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="metric" tick={AXIS_TEXT} tickLine={false} axisLine={{ stroke: GRID }} />
        <YAxis domain={[0, 1]} tick={AXIS_TEXT} tickLine={false} axisLine={false} width={32} />
        <Tooltip
          cursor={{ fill: 'rgba(0,0,0,0.04)' }}
          formatter={(value) => (typeof value === 'number' ? value.toFixed(3) : '–')}
        />
        {/* Legend text stays in the normal text colour; the coloured square shows which bar. */}
        <Legend
          wrapperStyle={{ fontSize: 13 }}
          formatter={(value) => <span style={{ color: '#191919' }}>{value}</span>}
        />
        <Bar dataKey="a" name={`A: ${nameA}`} fill={COLOR_A} radius={[4, 4, 0, 0]} maxBarSize={28} />
        <Bar dataKey="b" name={`B: ${nameB}`} fill={COLOR_B} radius={[4, 4, 0, 0]} maxBarSize={28} />
      </BarChart>
    </ResponsiveContainer>
  )
}
