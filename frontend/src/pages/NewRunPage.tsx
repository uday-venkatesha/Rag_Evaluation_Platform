/*
 * Page 4: start a new run. (Phase 11)
 *
 * Pick a ready-made config (configs/*.yaml) to fill in the form, change what
 * you want to test, and press Start. The API checks everything (and refuses
 * chunk settings that were never ingested), queues the run, and we jump to
 * its page to watch it.
 *
 * TIP: change ONE setting at a time compared with the baseline, otherwise you
 * can't tell which change caused the difference.
 */

import { useState } from 'react'
import { useNavigate } from 'react-router-dom'

import { useConfigPresets, useDatasets, useStartRun } from '../api/hooks'
import type { ConfigPreset, DatasetInfo, RunConfig } from '../api/types'
import { ErrorBox, Loading } from '../components/Feedback'

// The form's starting values, if there are no presets. Same defaults as the backend.
const DEFAULT_CONFIG: RunConfig = {
  name: 'my-run',
  description: null,
  dataset: 'squad-dev-200q-seed42',
  sample: 5,
  chunk_size: 200,
  chunk_overlap: 20,
  embedding_model: 'text-embedding-3-small',
  top_k_documents: 10,
  context_chunks: 5,
  llm_model: 'gpt-4o-mini',
  prompt_version: 'v1',
  judge_model: 'gpt-4o-mini',
  judge_concurrency: 8,
}

// The number fields of the form, with a short hint for each.
const NUMBER_FIELDS: { key: keyof RunConfig; label: string; hint: string }[] = [
  { key: 'chunk_size', label: 'Chunk size', hint: 'characters per chunk (must already be ingested)' },
  { key: 'chunk_overlap', label: 'Chunk overlap', hint: 'characters shared by neighbouring chunks' },
  { key: 'top_k_documents', label: 'Top K documents', hint: 'documents the search returns' },
  { key: 'context_chunks', label: 'Context chunks', hint: 'chunks given to the LLM' },
  { key: 'judge_concurrency', label: 'Judge concurrency', hint: 'judge requests at once (1–32)' },
]

const TEXT_FIELDS: { key: keyof RunConfig; label: string }[] = [
  { key: 'embedding_model', label: 'Embedding model' },
  { key: 'llm_model', label: 'LLM (answers)' },
  { key: 'prompt_version', label: 'Prompt version' },
  { key: 'judge_model', label: 'Judge LLM (scores)' },
]

/*
 * The page first waits for the presets and datasets, THEN draws the form.
 * That way the form can start filled in with smoke.yaml (5 questions: cheap
 * and quick) instead of starting empty and being filled in a moment later.
 */
export function NewRunPage() {
  const presets = useConfigPresets()
  const datasets = useDatasets()

  if (presets.isPending || datasets.isPending) return <Loading />
  if (presets.error) return <ErrorBox error={presets.error} />
  if (datasets.error) return <ErrorBox error={datasets.error} />
  return <NewRunForm presets={presets.data} datasets={datasets.data} />
}

function NewRunForm({ presets, datasets }: { presets: ConfigPreset[]; datasets: DatasetInfo[] }) {
  const startRun = useStartRun()
  const navigate = useNavigate()

  const firstPreset = presets.find((preset) => preset.file === 'smoke.yaml') ?? presets[0]
  const [presetFile, setPresetFile] = useState(firstPreset?.file ?? '')
  const [config, setConfig] = useState<RunConfig>(firstPreset?.config ?? DEFAULT_CONFIG)

  function choosePreset(file: string) {
    const preset = presets.find((p) => p.file === file)
    if (preset) {
      setPresetFile(file)
      setConfig(preset.config)
    }
  }

  // Change one field of the config (keeping all the others).
  function update(key: keyof RunConfig, value: string | number | null) {
    setConfig({ ...config, [key]: value })
  }

  function submit(event: React.FormEvent) {
    event.preventDefault() // don't reload the page (what a browser form does by default)
    startRun.mutate(config, {
      onSuccess: (run) => navigate(`/runs/${run.id}`),
    })
  }

  const questionCount = datasets.find((d) => d.name === config.dataset)?.questions

  return (
    <>
      <div className="page-header">
        <h1>New run</h1>
      </div>

      <form className="panel form" onSubmit={submit}>
        <label className="field">
          <span>Start from a preset</span>
          <select value={presetFile} onChange={(event) => choosePreset(event.target.value)}>
            {presets.map((preset) => (
              <option key={preset.file} value={preset.file}>
                {preset.file} — {preset.config.description ?? preset.config.name}
              </option>
            ))}
          </select>
        </label>

        <div className="form-grid">
          <label className="field">
            <span>Name</span>
            <input value={config.name} required maxLength={100} onChange={(e) => update('name', e.target.value)} />
          </label>
          <label className="field">
            <span>Description</span>
            <input
              value={config.description ?? ''}
              placeholder="What are you testing?"
              onChange={(e) => update('description', e.target.value || null)}
            />
          </label>
          <label className="field">
            <span>Dataset</span>
            <select value={config.dataset} onChange={(e) => update('dataset', e.target.value)}>
              {datasets.map((dataset) => (
                <option key={dataset.name} value={dataset.name}>
                  {dataset.name} ({dataset.questions} questions)
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Sample</span>
            <input
              type="number"
              min={1}
              value={config.sample ?? ''}
              placeholder={`all ${questionCount ?? ''}`}
              onChange={(e) => update('sample', e.target.value === '' ? null : Number(e.target.value))}
            />
            <small className="muted">questions to run (empty = all). Each costs about $0.0007.</small>
          </label>

          {NUMBER_FIELDS.map((field) => (
            <label className="field" key={field.key}>
              <span>{field.label}</span>
              <input
                type="number"
                value={config[field.key] as number}
                onChange={(e) => update(field.key, Number(e.target.value))}
              />
              <small className="muted">{field.hint}</small>
            </label>
          ))}

          {TEXT_FIELDS.map((field) => (
            <label className="field" key={field.key}>
              <span>{field.label}</span>
              <input value={config[field.key] as string} onChange={(e) => update(field.key, e.target.value)} />
            </label>
          ))}
        </div>

        {startRun.error && <ErrorBox error={startRun.error} />}

        <div className="actions">
          <button type="submit" disabled={startRun.isPending}>
            {startRun.isPending ? 'Starting…' : '▶ Start run'}
          </button>
        </div>
      </form>
    </>
  )
}
