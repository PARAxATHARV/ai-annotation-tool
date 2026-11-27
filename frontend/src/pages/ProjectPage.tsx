import { useCallback, useEffect, useState } from 'react'
import { api, colorFor, type EffortSummary, type ImageInfo, type LabelCount, type Project } from '../api'
import { go } from '../App'

export default function ProjectPage({ projectId }: { projectId: number }) {
  const [project, setProject] = useState<Project | null>(null)
  const [images, setImages] = useState<ImageInfo[]>([])
  const [effort, setEffort] = useState<EffortSummary>({})
  const [uploading, setUploading] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [labels, setLabels] = useState<LabelCount[]>([])
  const [newLabel, setNewLabel] = useState('')
  const [editing, setEditing] = useState<{ old: string; value: string } | null>(null)

  const load = useCallback(async () => {
    const p = await api.project(projectId)
    setProject(p)
    setLabels(await api.labels(projectId))
    setImages(await api.images(projectId))
    setEffort(await api.effort(projectId))
  }, [projectId])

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
  const firstOpen = images.find((i) => i.status !== 'done') ?? images[0]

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
        {images.length} images · {done} done · export gives COCO JSON and YOLO labels (boxes and masks), zipped with the images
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

      <ul className="grid">
        {images.map((img) => (
          <li key={img.id} className={`thumb ${img.status}`} onClick={() => go(`/p/${projectId}/img/${img.id}`)}>
            <div className="thumb-img" role="img" aria-label={img.filename} style={{ backgroundImage: `url(${api.imageUrl(img.id)})` }} />
            <div className="thumb-meta">
              <span title={img.filename}>{img.filename}</span>
              <span>{img.status === 'done' ? '✓' : ''} {img.n_annotations ?? 0}</span>
            </div>
          </li>
        ))}
      </ul>
    </main>
  )
}
