/*
 * The pages of the dashboard and their addresses ("routes"). (Phase 11)
 *
 *   /               all runs
 *   /runs/:runId    one run, with the per-question drill-down
 *   /compare        two runs side by side (?a=<run id>&b=<run id>)
 *   /new            start a new run
 *
 * Every page is drawn inside <Layout> (the top bar).
 */

import { Route, Routes } from 'react-router-dom'

import { Layout } from './components/Layout'
import { ComparePage } from './pages/ComparePage'
import { NewRunPage } from './pages/NewRunPage'
import { RunDetailPage } from './pages/RunDetailPage'
import { RunsPage } from './pages/RunsPage'

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<RunsPage />} />
        <Route path="/runs/:runId" element={<RunDetailPage />} />
        <Route path="/compare" element={<ComparePage />} />
        <Route path="/new" element={<NewRunPage />} />
        <Route path="*" element={<p>Page not found.</p>} />
      </Route>
    </Routes>
  )
}
