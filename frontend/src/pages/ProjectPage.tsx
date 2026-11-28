import { useCallback, useEffect, useRef, useState } from 'react'
import { api, colorFor, loadOrder, type Automation, type EffortSummary, type ImageInfo, type Job, type LabelCount, type Order, type Project } from '../api'
import { go } from '../App'

export default function ProjectPage({ projectId }: { projectId: number }) {
  const [project, setProject] = useState<Project | null>(null)
  const [images, setImages] = useState<ImageInfo[]>([])
  const [effort, setEffort] = useState<EffortSummary>({})
  const [uploading, setUploading] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [labels, setLabels] = useState<LabelCount[]>([])
  const [job, setJob] = useState<Job>({ running: false })
  const [auto, setAuto] = useState<Automation | null>(null)
  const [order, setOrderState] = useState<Order>(loadOrder)
  const poll = useRef<number | null>(null)
  const [newLabel, setNewLabel] = useState('')
  const [editing, setEditing] = useState<{ old: string; value: string } | null>(null)

  const load = useCallback(async () => {
    const p = await api.project(projectId)
    setProject(p)
    setLabels(await api.labels(projectId))
    setImages(await api.images(projectId))
    setEffort(await api.effort(projectId))
    setAuto(await api.automation(projectId))
  }, [projectId])

  // ---------- background AI jobs (batch pre-labelling, find similar) ----------
  const watchJob = useCallback(() => {
    if (poll.current) return
    poll.current = window.setInterval(async () => {
      const j = await api.job(projectId)
      setJob(j)
      if (!j.running) {
        window.clearInterval(poll.current!)
        poll.current = null
        load()
      }
    }, 1000)
  }, [projectId, load])

  useEffect(() => {
    api.job(projectId).then((j) => {
      setJob(j)
      if (j.running) watchJob()
    })
    return () => {
      if (poll.current) window.clearInterval(poll.current)
      poll.current = null
    }
  }, [projectId, watchJob])

  const autolabel = async () => {
    const j = await api.autolabel(projectId)
    setJob(j)
    if (j.running) watchJob()
  }

  const setOrder = (o: Order) => {
    setOrderState(o)
    try {
      localStorage.setItem('order', o)
    } catch {
      /* keep it in memory only */
    }
  }

  useEffect(() => {
    load()
  }, [load])

  const upload = async (files: File[]) => {
    if (!files.length) return
    setUploading(true)
    try {
      await api.upload(projectId, files)
      await load()
    } finally {
      setUploading(false)
    }
  }

  // ---------- labels: defined by the user per project ----------
  const addLabels = async () => {
    if (!project) return
    const list = newLabel.split(/[,\n]/).map((c) => c.trim()).filter(Boolean)
    if (!list.length) return
    await api.updateProject(projectId, project.name, [...project.classes, ...list])
    setNewLabel('')
    await load()
  }

  const renameLabel = async () => {
    if (!editing) return
    const name = editing.value.trim()
    setEditing(null)
    if (!name || name === editing.old) return
    await api.renameLabel(projectId, editing.old, name)
    await load()
  }

  const deleteLabel = async (l: LabelCount) => {
    if (l.count > 0 && !window.confirm(`Delete "${l.name}" and its ${l.count} annotations?`)) return
    await api.deleteLabel(projectId, l.name)
    await load()
  }

  const moveLabel = async (i: number, dir: -1 | 1) => {
    if (!project) return
    const list = [...project.classes]
    const j = i + dir
    if (j < 0 || j >= list.length) return
    ;[list[i], list[j]] = [list[j], list[i]]
    await api.updateProject(projectId, project.name, list)
    await load()
  }

  if (!project) return <main className="page">Loading…</main>
  const done = images.filter((i) => i.status === 'done').length
  // review queue: not-done images first, most uncertain first (never pre-labelled counts as most uncertain)
  const sorted =
    order === 'uncertain'
      ? [...images].sort(
          (a, b) =>
            Number(a.status === 'done') - Number(b.status === 'done') ||
            (b.uncertainty ?? 2) - (a.uncertainty ?? 2) ||
            a.id - b.id,
        )
      : images
  const firstOpen = sorted.find((i) => i.status !== 'done') ?? sorted[0]
  const preLabelled = images.filter((i) => i.uncertainty != null).length
  const pct = (v: number | null | undefined) => (v == null ? '–' : `${Math.round(v * 100)}%`)

  return (
    <main className="page">
      <div className="row spread">
        <h1>{project.name}</h1>
        <div className="row">
          {firstOpen && (
            <button className="primary" onClick={() => go(`/p/${projectId}/img/${firstOpen.id}`)}>
              Start annotating
            </button>
          )}
          <a className="button" href={api.exportUrl(projectId, false)}>Export all</a>
          <a className="button" href={api.exportUrl(projectId, true)}>Export done only</a>
        </div>
      </div>
      <p className="muted">
        {images.length} images · {done} done · {preLabelled} pre-labelled by AI · export gives COCO JSON, YOLO (boxes and masks) and Pascal VOC, zipped with the images
      </p>

      <section
        className={`dropzone ${dragOver ? 'over' : ''}`}
        onDragOver={(e) => {
          e.preventDefault()
          setDragOver(true)
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragOver(false)
          upload(Array.from(e.dataTransfer.files))
        }}
      >
        {uploading ? 'Uploading…' : 'Drop images or a .zip here, or '}
        {!uploading && (
          <label className="linklike">
            choose files
            <input type="file" multiple accept="image/*,.zip" hidden onChange={(e) => upload(Array.from(e.target.files ?? []))} />
          </label>
        )}
      </section>

      <section className="panel">
        <h2>Labels</h2>
        <p className="muted">
          Your own labels for this project. The AI reads these names to find objects, so plain words work best
          (for example "hairline crack" rather than "c1"). Keys 1–9 in the editor follow this order. Renaming updates every annotation.
        </p>
        <ul className="labels">
          {labels.map((l) => {
            const i = project.classes.indexOf(l.name)
            return (
              <li key={l.name} className={l.in_project ? '' : 'orphan'}>
                <span className="dot" style={{ background: colorFor(l.name, project.classes) }} />
                {editing?.old === l.name ? (
                  <input
                    autoFocus
                    value={editing.value}
                    onChange={(e) => setEditing({ old: l.name, value: e.target.value })}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') renameLabel()
                      if (e.key === 'Escape') setEditing(null)
                    }}
                    onBlur={renameLabel}
                  />
                ) : (
                  <span className="label-name" title="Click to rename" onClick={() => setEditing({ old: l.name, value: l.name })}>
                    {i >= 0 && i < 9 ? `${i + 1}. ` : ''}{l.name}
                  </span>
                )}
                <span className="muted">{l.count}{l.in_project ? '' : ' · not in label list'}</span>
                {i >= 0 && (
                  <>
                    <button title="Move up" disabled={i === 0} onClick={() => moveLabel(i, -1)}>↑</button>
                    <button title="Move down" disabled={i === project.classes.length - 1} onClick={() => moveLabel(i, 1)}>↓</button>
                  </>
                )}
                <button title="Delete label" onClick={() => deleteLabel(l)}>✕</button>
              </li>
            )
          })}
          {labels.length === 0 && <li className="muted">No labels yet. Add what you want to find in these images.</li>}
        </ul>
        <div className="row">
          <input
            className="grow"
            value={newLabel}
            placeholder="Add labels, comma separated"
            onChange={(e) => setNewLabel(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && addLabels()}
          />
          <button onClick={addLabels}>Add</button>
        </div>
      </section>

      <section className="panel">
        <div className="row spread">
          <h2>AI pre-labelling</h2>
          <button className="primary" disabled={job.running || images.length === 0 || project.classes.length === 0} onClick={autolabel}>
            Pre-label all images with AI
          </button>
        </div>
        <p className="muted">
          Runs the AI on every image that is not done and has no labels yet, using the labels above. The results open as suggestions
          in the editor, ready to accept or fix. Select an object in the editor and press Shift+F to find similar objects in all images.
        </p>
        {job.kind && (
          <div className="job">
            <div className="bar"><div style={{ width: `${job.total ? (100 * (job.done ?? 0)) / job.total : 100}%` }} /></div>
            <span className="muted">
              {job.kind === 'similar' ? 'Find similar' : 'Pre-labelling'}: {job.done}/{job.total} images · {job.found} objects found
              {!job.running && job.seconds != null ? ` · finished in ${job.seconds} s` : ''}
              {job.error ? ` · error: ${job.error}` : ''}
            </span>
          </div>
        )}
      </section>

      {auto && auto.images_done_with_ai > 0 && (
        <section className="panel">
          <h2>Automation</h2>
          <p className="muted">
            On the {auto.images_done_with_ai} finished images that had AI pre-labels, compared with the final labels you approved
            (a match is the same label with box overlap of at least 0.5; suggestions shown from confidence {auto.conf}).
          </p>
          <div className="kpis">
            <div><strong>{pct(auto.ai_found_share)}</strong><span>of final objects the AI had already proposed</span></div>
            <div><strong>{pct(auto.accepted_unchanged_share)}</strong><span>accepted without any change</span></div>
            <div><strong>{pct(auto.suggestions_kept_share)}</strong><span>of shown suggestions kept</span></div>
            <div><strong>{auto.prelabel_box_ap.AP50 != null ? auto.prelabel_box_ap.AP50.toFixed(2) : '–'}</strong><span>pre-label box AP50 (AP {auto.prelabel_box_ap.AP?.toFixed(2) ?? '–'})</span></div>
            <div><strong>{auto.speedup != null ? `${auto.speedup}×` : '–'}</strong><span>faster per object than manual</span></div>
          </div>
          <table>
            <thead>
              <tr><th>Label</th><th>Final objects</th><th>AI found</th><th>Recall</th><th>Precision</th></tr>
            </thead>
            <tbody>
              {Object.entries(auto.per_class).filter(([, c]) => c.final || c.shown).map(([name, c]) => (
                <tr key={name}>
                  <td><span className="dot" style={{ background: colorFor(name, project.classes) }} /> {name}</td>
                  <td>{c.final}</td><td>{c.found}</td><td>{pct(c.recall)}</td><td>{pct(c.precision)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {Object.keys(effort).length > 0 && (
        <section className="panel">
          <h2>Effort: manual vs assisted</h2>
          <table>
            <thead>
              <tr><th>Mode</th><th>Images</th><th>Objects</th><th>Sec / image</th><th>Sec / object</th><th>Clicks / object</th><th>Accepted</th><th>Rejected</th></tr>
            </thead>
            <tbody>
              {Object.entries(effort).map(([mode, m]) => (
                <tr key={mode}>
                  <td>{mode}</td><td>{m.images}</td><td>{m.objects}</td><td>{m.sec_per_image}</td>
                  <td>{m.sec_per_object}</td><td>{m.clicks_per_object}</td><td>{m.accepted}</td><td>{m.rejected}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      <div className="row spread">
        <h2>Images</h2>
        <label className="row">
          Order
          <select value={order} onChange={(e) => setOrder(e.target.value as Order)}>
            <option value="upload">Upload order</option>
            <option value="uncertain">Review queue: most uncertain first</option>
          </select>
        </label>
      </div>
      <ul className="grid">
        {sorted.map((img) => (
          <li key={img.id} className={`thumb ${img.status}`} onClick={() => go(`/p/${projectId}/img/${img.id}`)}>
            <div className="thumb-img" role="img" aria-label={img.filename} style={{ backgroundImage: `url(${api.imageUrl(img.id)})` }} />
            <div className="thumb-meta">
              <span title={img.filename}>{img.filename}</span>
              <span>
                {img.status === 'done' ? '✓' : ''} {img.n_annotations ?? 0}
                {img.status !== 'done' && img.uncertainty != null && (
                  <span className="badge" title="AI suggestions · share of them the AI is unsure about">
                    {' '}AI {img.n_suggestions} · {Math.round(img.uncertainty * 100)}% unsure
                  </span>
                )}
              </span>
            </div>
          </li>
        ))}
      </ul>
    </main>
  )
}
