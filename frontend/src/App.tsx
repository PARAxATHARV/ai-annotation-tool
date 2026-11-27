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

export default function App() {
  const hash = useHash()
  const img = hash.match(/^#\/p\/(\d+)\/img\/(\d+)/)
  const proj = hash.match(/^#\/p\/(\d+)/)
  return (
    <div className="app">
      <header className="topbar">
        <a href="#/" className="brand">AI Annotation Tool</a>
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