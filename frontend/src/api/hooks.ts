/*
 * "Hooks": how pages get data from the API. (Phase 11)
 *
 * WHY TANSTACK QUERY?
 * -------------------
 * Fetching data on a web page sounds simple, but you quickly need:
 *   - a "loading..." state and an error state,
 *   - a CACHE, so going back to a page shows it instantly,
 *   - POLLING: asking again every few seconds while a run is still going,
 *   - refreshing the list after you start a new run.
 * TanStack Query does all of that. A page just writes:
 *
 *     const { data, isPending, error } = useRun(runId)
 *
 * Each query has a KEY, like ['run', '47434c8c']. Same key = same cached data.
 */

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import {
  getComparison,
  getConfigPresets,
  getDatasets,
  getHealth,
  getRun,
  getRunQuestions,
  getRuns,
  getTracing,
  startRun,
} from './client'
import type { RunConfig, RunStatus } from './types'

// How often to ask again while a run is still working.
const POLL_EVERY_MS = 2000

function isFinished(status: RunStatus | undefined): boolean {
  return status === 'completed' || status === 'failed'
}

// All runs. Keeps refreshing while any run is queued or running.
export function useRuns() {
  return useQuery({
    queryKey: ['runs'],
    queryFn: getRuns,
    refetchInterval: (query) => {
      const runs = query.state.data ?? []
      const anyActive = runs.some((run) => !isFinished(run.status))
      return anyActive ? POLL_EVERY_MS : false // false = stop polling
    },
  })
}

// One run. Keeps refreshing until it is completed or failed.
export function useRun(runId: string) {
  return useQuery({
    queryKey: ['run', runId],
    queryFn: () => getRun(runId),
    refetchInterval: (query) => (isFinished(query.state.data?.status) ? false : POLL_EVERY_MS),
  })
}

/*
 * The questions of one run. While the run is going (`runStatus` queued or
 * running) we keep polling. The status is also part of the KEY: when the run
 * becomes "completed", the key changes, so the questions are fetched once more
 * and we get the final scores (they are added at the very end of a run).
 */
export function useRunQuestions(runId: string | undefined, runStatus?: RunStatus) {
  return useQuery({
    queryKey: ['questions', runId, runStatus],
    queryFn: () => getRunQuestions(runId!),
    enabled: runId !== undefined, // don't ask until we know which run
    refetchInterval: runStatus !== undefined && !isFinished(runStatus) ? POLL_EVERY_MS : false,
    // While the new list loads, keep showing the old one, but only for the SAME run.
    placeholderData: (previous, previousQuery) =>
      previousQuery?.queryKey[1] === runId ? previous : undefined,
  })
}

export function useComparison(a: string | undefined, b: string | undefined) {
  return useQuery({
    queryKey: ['compare', a, b],
    queryFn: () => getComparison(a!, b!),
    enabled: a !== undefined && b !== undefined && a !== b,
  })
}

// Is the API up, and can it reach Postgres and Redis? Checked every 10 seconds.
export function useHealth() {
  return useQuery({ queryKey: ['health'], queryFn: getHealth, refetchInterval: 10_000 })
}

export function useDatasets() {
  return useQuery({ queryKey: ['datasets'], queryFn: getDatasets })
}

export function useConfigPresets() {
  return useQuery({ queryKey: ['configs'], queryFn: getConfigPresets })
}

// Tracing settings never change while the API runs: ask once.
export function useTracing() {
  return useQuery({ queryKey: ['tracing'], queryFn: getTracing, staleTime: Infinity })
}

/*
 * Starting a run CHANGES data on the server, so it's a "mutation", not a query.
 * Afterwards the cached run list is out of date: we mark it "invalidated" so
 * it is fetched again.
 */
export function useStartRun() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (config: RunConfig) => startRun(config),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['runs'] }),
  })
}
