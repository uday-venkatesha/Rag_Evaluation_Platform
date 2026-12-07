/*
 * The starting point of the dashboard: put the app on the page. (Phase 11)
 *
 * Two "providers" wrap the whole app, so every page can use them:
 *   QueryClientProvider   the shared cache of API data (TanStack Query)
 *   BrowserRouter         page addresses like /runs/47434c8c (React Router)
 */

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'

import App from './App.tsx'
import './index.css'

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1, // if a request fails, try once more before showing the error
      refetchOnWindowFocus: false, // don't re-ask every time you switch back to the tab
    },
  },
})

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </QueryClientProvider>
  </StrictMode>,
)
