/*
 * The frame around every page: the top bar with links and the health light.
 * (Phase 11) <Outlet /> is where the current page is drawn.
 */

import { NavLink, Outlet } from 'react-router-dom'

import { useHealth } from '../api/hooks'

// A dot that is green when the API, Postgres and Redis are all reachable.
function HealthLight() {
  const { data: health } = useHealth()
  if (health === undefined) {
    return null
  }
  const ok = health.status === 'ok'
  let title = 'API, database and queue are all up'
  if (health.status === 'unreachable') {
    title = 'The API is not reachable. Start it with `make api`.'
  } else if (!ok) {
    title = `Database: ${health.database ? 'up' : 'DOWN'}, queue (Redis): ${health.queue ? 'up' : 'DOWN'}`
  }
  return (
    <span className="health" title={title}>
      <span className={`dot ${ok ? 'dot-ok' : 'dot-bad'}`} />
      {ok ? 'healthy' : health.status}
    </span>
  )
}

export function Layout() {
  return (
    <>
      <header className="topbar">
        <span className="brand">📊 RAG Evaluation</span>
        <nav>
          {/* NavLink adds the class "active" to the link of the current page. */}
          <NavLink to="/" end>
            Runs
          </NavLink>
          <NavLink to="/compare">Compare</NavLink>
          <NavLink to="/new">New run</NavLink>
        </nav>
        <HealthLight />
      </header>
      <main className="page">
        <Outlet />
      </main>
    </>
  )
}
