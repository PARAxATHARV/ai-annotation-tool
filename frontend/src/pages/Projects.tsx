import { useEffect, useState } from 'react'
import { api, type Project } from '../api'
import { go } from '../App'

export default function Projects() {
  const [projects, setProjects] = useState<Project[]>([])
  const [name, setName] = useState('')
  const [classes, setClasses] = useState('')

  useEffect(() => {
    api.projects().then(setProjects)
  }, [])

  const create = async () => {
    if (!name.trim()) return
    const list = classes.split(/[,\n]/).map((c) => c.trim()).filter(Boolean)
    const p = await api.createProject(name.trim(), list)
    go(`/p/${p.id}`)
  }

  return (
    <main className="page">
      <h1>Projects</h1>
      <ul className="cards">
        {projects.map((p) => (
          <li key={p.id} className="card" onClick={() => go(`/p/${p.id}`)}>
            <strong>{p.name}</strong>
            <span className="muted">{p.classes.length} labels</span>
          </li>
        ))}
        {projects.length === 0 && <li className="muted">No projects yet. Create one below.</li>}
      </ul>

      <section className="panel">
        <h2>New project</h2>
        <label>
          Name
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Solar panel defects" />
        </label>
        <label>
          Labels (comma or one per line). Write them in plain words: the AI uses these names to find objects, for any kind of image.
          <textarea rows={4} value={classes} onChange={(e) => setClasses(e.target.value)} placeholder="crack, bird droppings, broken cell" />
        </label>
        <div className="row">
          <button type="button" className="primary" onClick={create}>Create project</button>
        </div>
      </section>
    </main>
  )
}
