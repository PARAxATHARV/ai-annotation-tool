import { useEffect, useState } from 'react'
import Annotator from './pages/Annotator'
import ProjectPage from './pages/ProjectPage'
import Projects from './pages/Projects'

// Tiny hash router: #/ , #/p/1 , #/p/1/img/5
function useHash() {
  const [hash, setHash] = useState(window.location.hash || '#/')
  useEffect(() => {
    const on = () => setHash(window.location.hash || '#/')
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return hash
}

export const go = (path: string) => {
  window.location.hash = path
}

type ModelStatus = { device: string; yolo_loaded: boolean; sam_loaded: boolean; yolo_weights: string; sam_weights: string }

// Shows which models run and where: everything is local, no hosted AI service
function ModelBadge() {
  const [st, setSt] = useState<ModelStatus | null>(null)
  useEffect(() => {
    const load = () => fetch('/api/models/status').then((r) => r.json()).then(setSt).catch(() => setSt(null))
    load()
    const t = window.setInterval(load, 10000)
    return () => window.clearInterval(t)
  }, [])
  if (!st) return <span className="model-badge off">AI backend not reachable</span>
  const name = (w: string) => w.replace(/\.pt$/, '')
  const loaded = st.yolo_loaded || st.sam_loaded
  return (
    <span className="model-badge" title={`Detector ${st.yolo_loaded ? 'loaded' : 'loads on first use'} · segmenter ${st.sam_loaded ? 'loaded' : 'loads on first use'}`}>
      <span className={`dot ${loaded ? 'on' : ''}`} /> Local AI: {name(st.yolo_weights)} + {name(st.sam_weights)} · {st.device}
    </span>
  )
}

export default function App() {
  const hash = useHash()
  const img = hash.match(/^#\/p\/(\d+)\/img\/(\d+)/)
  const proj = hash.match(/^#\/p\/(\d+)/)
  return (
    <div className="app">
      <header className="topbar">
        <a href="#/" className="brand">AI Annotation Tool</a>
        <span className="grow" />
        <ModelBadge />
      </header>
      {img ? (
        <Annotator key={img[2]} projectId={Number(img[1])} imageId={Number(img[2])} />
      ) : proj ? (
        <ProjectPage projectId={Number(proj[1])} />
      ) : (
        <Projects />
      )}
    </div>
  )
}
