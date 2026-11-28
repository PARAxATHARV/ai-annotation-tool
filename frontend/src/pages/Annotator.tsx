import type Konva from 'konva'
import { useEffect, useRef, useState } from 'react'
import { Circle, Image as KImage, Layer, Line, Rect, Stage, Transformer } from 'react-konva'
import useImage from 'use-image'
import { api, colorFor, loadOrder, type AnnotationData, type ImageInfo, type Project } from '../api'
import { go } from '../App'
import { EffortTracker } from '../effort'

type Ann = AnnotationData & { key: number; status: 'accepted' | 'suggested' }
type Tool = 'select' | 'box' | 'polygon' | 'click'
type Mode = 'manual' | 'assisted'
type Pt = { x: number; y: number }
type ClickPt = Pt & { label: number }

let nextKey = 1
const withKey = (a: AnnotationData, status: Ann['status']): Ann => ({ ...a, key: nextKey++, status })

const bboxOf = (poly: number[]) => {
  const xs = poly.filter((_, i) => i % 2 === 0)
  const ys = poly.filter((_, i) => i % 2 === 1)
  const x0 = Math.min(...xs)
  const y0 = Math.min(...ys)
  return [x0, y0, Math.max(...xs) - x0, Math.max(...ys) - y0]
}

const round1 = (v: number) => Math.round(v * 10) / 10

const iou = (a: number[], b: number[]) => {
  const iw = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]))
  const ih = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]))
  const inter = iw * ih
  const union = a[2] * a[3] + b[2] * b[3] - inter
  return union > 0 ? inter / union : 0
}

const loadMode = (): Mode => {
  try {
    return localStorage.getItem('mode') === 'manual' ? 'manual' : 'assisted'
  } catch {
    return 'assisted'
  }
}

export default function Annotator({ projectId, imageId }: { projectId: number; imageId: number }) {
  const [info, setInfo] = useState<ImageInfo | null>(null)
  const [project, setProject] = useState<Project | null>(null)
  const [anns, setAnns] = useState<Ann[]>([])
  const [selected, setSelected] = useState<number | null>(null)
  const [tool, setTool] = useState<Tool>('select')
  const [mode, setModeState] = useState<Mode>(loadMode)
  const [currentClass, setCurrentClass] = useState('')
  const [minConf, setMinConf] = useState(0.25)
  const [busy, setBusy] = useState('')
  const [dirty, setDirty] = useState(false)
  const [size, setSize] = useState({ w: 800, h: 600 })
  // drafts
  const [boxDraft, setBoxDraft] = useState<{ a: Pt; b: Pt } | null>(null)
  const [polyDraft, setPolyDraft] = useState<number[]>([])
  const [mouse, setMouse] = useState<Pt | null>(null)
  const [clickPts, setClickPts] = useState<ClickPt[]>([])
  const [clickMask, setClickMask] = useState<number[] | null>(null)
  const [clickBox, setClickBox] = useState<number[] | null>(null) // rough box prompt [x, y, w, h]

  const [img] = useImage(api.imageUrl(imageId))
  const wrapRef = useRef<HTMLDivElement>(null)
  const trRef = useRef<Konva.Transformer>(null)
  const layerRef = useRef<Konva.Layer>(null)
  const effort = useRef(new EffortTracker())
  const classes = project?.classes ?? []

  // ---------- loading ----------
  useEffect(() => {
    const tracker = effort.current
    ;(async () => {
      const [i, p, saved] = await Promise.all([api.image(imageId, loadOrder()), api.project(projectId), api.annotations(imageId)])
      setInfo(i)
      setProject(p)
      setCurrentClass((c) => c || p.classes[0] || 'object')
      setAnns(saved.map((a) => withKey(a, 'accepted')))
      if (loadMode() === 'assisted' && saved.length === 0) {
        // use stored pre-labels (batch run or an earlier visit) when there are any, otherwise ask the AI now
        const pre = await api.predictions(imageId)
        if (pre.length) {
          setAnns(pre.map(({ kind: _kind, ...a }) => withKey(a, 'suggested')))
          setBusy(`${pre.filter((x) => (x.score ?? 0) >= 0.25).length} pre-labels loaded`)
        } else runSuggest()
      }
    })()
    return () => tracker.stop()
  }, [imageId, projectId])

  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // fit the whole image inside the canvas area (minus its 8px padding on each side)
  const scale = info ? Math.min((size.w - 16) / info.width, (size.h - 16) / info.height) : 1

  const setMode = (m: Mode) => {
    setModeState(m)
    try {
      localStorage.setItem('mode', m)
    } catch {
      /* private mode: keep it in memory only */
    }
    if (m === 'manual') {
      setAnns((a) => a.filter((x) => x.status === 'accepted'))
      if (tool === 'click') setTool('select')
    }
  }

  // ---------- edits ----------
  const edit = (n = 1) => {
    effort.current.edits += n
    setDirty(true)
  }

  const addAnn = (a: AnnotationData) => {
    const ann = withKey(a, 'accepted')
    setAnns((list) => [...list, ann])
    setSelected(ann.key)
    edit()
  }

  const updateAnn = (key: number, patch: Partial<Ann>) => {
    setAnns((list) =>
      list.map((a) => {
        if (a.key !== key) return a
        if (a.status === 'suggested') effort.current.accepted += 1 // editing a suggestion accepts it
        return { ...a, ...patch, status: 'accepted' }
      }),
    )
    edit()
  }

  const removeAnn = (key: number) => {
    const a = anns.find((x) => x.key === key)
    if (a?.status === 'suggested') effort.current.rejected += 1
    setAnns((list) => list.filter((x) => x.key !== key))
    if (selected === key) setSelected(null)
    edit()
  }

  const visibleSuggestion = (a: Ann) => a.status === 'suggested' && (a.score ?? 1) >= minConf
  const suggestions = anns.filter(visibleSuggestion)

  const acceptAll = () => {
    effort.current.accepted += suggestions.length
    setAnns((list) =>
      list
        .filter((a) => a.status === 'accepted' || visibleSuggestion(a))
        .map((a) => ({ ...a, status: 'accepted' as const })),
    )
    edit()
  }

  const rejectAll = () => {
    effort.current.rejected += suggestions.length
    setAnns((list) => list.filter((a) => a.status === 'accepted'))
    edit()
  }

  // ---------- AI ----------
  async function runSuggest() {
    setBusy('AI is looking for your labels…')
    try {
      // ask for everything above 0.05 once; the slider filters on the client
      const r = await api.suggest(imageId, 0.05)
      if (r.note) {
        setBusy(r.note)
        return
      }
      setAnns((list) => [...list.filter((a) => a.status === 'accepted'), ...r.suggestions.map((s) => withKey(s, 'suggested'))])
      setBusy(`AI: ${r.suggestions.length} suggestions in ${r.ms} ms${r.encode_ms ? ` (labels encoded in ${r.encode_ms} ms)` : ''}`)
    } catch (e) {
      setBusy(`AI error: ${e}`)
    }
  }

  // one object from SAM prompts: clicks (green = object, red = background) and/or a rough box
  const sendPrompt = async (pts: ClickPt[], box: number[] | null) => {
    setClickPts(pts)
    setClickBox(box)
    setBusy('MobileSAM…')
    try {
      const r = await api.click(imageId, pts.map((p) => [round1(p.x), round1(p.y)]), pts.map((p) => p.label), box?.map(round1))
      setClickMask(r.polygon)
      setBusy(r.polygon ? `MobileSAM: ${r.ms} ms · Enter to add, click to refine` : 'No mask found, try another point')
    } catch (e) {
      setBusy(`AI error: ${e}`)
    }
  }

  const clearPrompt = () => {
    setClickPts([])
    setClickBox(null)
    setClickMask(null)
  }

  const commitClickMask = () => {
    if (!clickMask) return
    addAnn({ class_name: currentClass, polygon: clickMask, bbox: bboxOf(clickMask).map(round1), source: 'sam', score: null })
    clearPrompt()
  }

  // turn a box annotation (drawn by hand or suggested) into a tight mask with SAM
  const boxToMask = async (key: number) => {
    const a = anns.find((x) => x.key === key)
    if (!a || mode !== 'assisted') return
    setBusy('MobileSAM: box → mask…')
    try {
      const r = await api.click(imageId, [], [], a.bbox)
      if (!r.polygon) {
        setBusy('No mask found inside this box')
        return
      }
      updateAnn(key, { polygon: r.polygon, bbox: bboxOf(r.polygon).map(round1), source: 'sam' })
      setBusy(`Box → mask in ${r.ms} ms`)
    } catch (e) {
      setBusy(`AI error: ${e}`)
    }
  }

  // find similar: the selected object becomes a visual example
  const findSimilar = async (scope: 'image' | 'project') => {
    const a = anns.find((x) => x.key === selected)
    if (!a || mode !== 'assisted') return
    setBusy(scope === 'image' ? 'Looking for similar objects…' : 'Starting search in all images…')
    try {
      const r = await api.similar(imageId, a.bbox, a.class_name, scope)
      if (scope === 'image') {
        const fresh = (r.suggestions ?? []).filter((sg) => !anns.some((x) => iou(x.bbox, sg.bbox) > 0.5))
        setAnns((list) => [...list, ...fresh.map((sg) => withKey(sg, 'suggested'))])
        setBusy(`Similar to this ${a.class_name}: ${fresh.length} new suggestions in ${r.ms} ms`)
      } else {
        setBusy(`Searching ${r.total ?? 0} other images for "${a.class_name}". Results appear as pre-labels; progress is on the project page.`)
      }
    } catch (e) {
      setBusy(`AI error: ${e}`)
    }
  }

  // labels are the project's own: add one without leaving the editor
  const addLabel = async () => {
    if (!project) return
    const name = window.prompt('New label name')?.trim()
    if (!name) return
    const p = await api.updateProject(project.id, project.name, [...project.classes, name])
    setProject(p)
    setCurrentClass(name)
    if (selected != null) updateAnn(selected, { class_name: name })
  }

  // ---------- drawing ----------
  const imgPoint = (stage: Konva.Stage | null): Pt | null => {
    const p = stage?.getPointerPosition()
    if (!p || !info) return null
    return {
      x: Math.max(0, Math.min(info.width, p.x / scale)),
      y: Math.max(0, Math.min(info.height, p.y / scale)),
    }
  }

  const finishPolygon = () => {
    if (polyDraft.length >= 6) {
      const poly = polyDraft.map(round1)
      addAnn({ class_name: currentClass, polygon: poly, bbox: bboxOf(poly).map(round1), source: 'manual', score: null })
    }
    setPolyDraft([])
  }

  const onDown = (e: Konva.KonvaEventObject<MouseEvent>) => {
    const p = imgPoint(e.target.getStage())
    if (!p) return
    const onEmpty = e.target === e.target.getStage() || e.target.name() === 'bg'
    if (tool === 'select' && onEmpty) setSelected(null)
    if (tool === 'box' || (tool === 'click' && mode === 'assisted')) setBoxDraft({ a: p, b: p })
    if (tool === 'polygon') {
      const [fx, fy] = polyDraft
      if (polyDraft.length >= 6 && Math.hypot((fx - p.x) * scale, (fy - p.y) * scale) < 10) finishPolygon()
      else setPolyDraft((d) => [...d, p.x, p.y])
    }
  }

  const onMove = (e: Konva.KonvaEventObject<MouseEvent>) => {
    const p = imgPoint(e.target.getStage())
    setMouse(p)
    if (boxDraft && p) setBoxDraft({ ...boxDraft, b: p })
  }

  const onUp = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (!boxDraft) return
    const x = Math.min(boxDraft.a.x, boxDraft.b.x)
    const y = Math.min(boxDraft.a.y, boxDraft.b.y)
    const w = Math.abs(boxDraft.a.x - boxDraft.b.x)
    const h = Math.abs(boxDraft.a.y - boxDraft.b.y)
    const dragged = w * scale > 4 && h * scale > 4
    if (tool === 'click') {
      // AI tool: a drag is a rough box prompt, a click is a point prompt
      if (dragged) sendPrompt(clickPts, [x, y, w, h])
      else {
        const label = e.evt.button === 2 || e.evt.shiftKey || e.evt.altKey ? 0 : 1
        sendPrompt([...clickPts, { ...boxDraft.a, label }], clickBox)
      }
    } else if (dragged) {
      addAnn({ class_name: currentClass, bbox: [x, y, w, h].map(round1), polygon: null, source: 'manual', score: null })
    }
    setBoxDraft(null)
  }

  // attach the resize handles to the selected box
  useEffect(() => {
    const tr = trRef.current
    if (!tr) return
    const node = selected != null ? layerRef.current?.findOne(`#box-${selected}`) : undefined
    tr.nodes(node ? [node] : [])
    tr.getLayer()?.batchDraw()
  }, [selected, anns, tool])

  // ---------- saving and navigation ----------
  const accepted = () =>
    anns.filter((a) => a.status === 'accepted').map(({ class_name, bbox, polygon, source, score }) => ({ class_name, bbox, polygon, source, score }))

  const save = async (done = false) => {
    await api.save(imageId, accepted(), done)
    setDirty(false)
  }

  const leave = async (target: string, done: boolean) => {
    if (done && mode === 'assisted' && suggestions.length > 0 &&
        !window.confirm(`${suggestions.length} AI suggestions are not accepted yet and will be dropped. Continue?`)) return
    await save(done)
    const t = effort.current
    if (t.touched()) {
      await api.logEffort(imageId, {
        mode, seconds: Math.round(t.seconds() * 10) / 10,
        clicks: t.clicks, keys: t.keys, edits: t.edits, accepted: t.accepted, rejected: t.rejected,
      })
    }
    go(target)
  }

  const nextTarget = info?.next_id ? `/p/${projectId}/img/${info.next_id}` : `/p/${projectId}`
  const prevTarget = info?.prev_id ? `/p/${projectId}/img/${info.prev_id}` : `/p/${projectId}`

  // ---------- keyboard ----------
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => {})
  keyRef.current = (e: KeyboardEvent) => {
    const tag = (e.target as HTMLElement).tagName
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return
    effort.current.keys += 1
    const k = e.key.toLowerCase()
    if ((e.metaKey || e.ctrlKey) && k === 's') {
      e.preventDefault()
      save()
      return
    }
    if (k === 'v') setTool('select')
    else if (k === 'b') setTool('box')
    else if (k === 'p') setTool('polygon')
    else if (k === 'a' && mode === 'assisted') setTool('click')
    else if (k === 'y' && suggestions.length) acceptAll()
    else if (k === 'm' && selected != null) boxToMask(selected)
    else if (k === 'f' && selected != null) findSimilar(e.shiftKey ? 'project' : 'image')
    else if (k === 'enter') {
      if (polyDraft.length) finishPolygon()
      else if (clickMask) commitClickMask()
    } else if (k === 'escape') {
      setPolyDraft([])
      clearPrompt()
      setBoxDraft(null)
      setSelected(null)
    } else if ((k === 'delete' || k === 'backspace') && selected != null) removeAnn(selected)
    else if (k === 'arrowright' || k === 'n') leave(nextTarget, false)
    else if (k === 'arrowleft') leave(prevTarget, false)
    else if (/^[1-9]$/.test(k) && classes[Number(k) - 1]) {
      const c = classes[Number(k) - 1]
      setCurrentClass(c)
      if (selected != null) updateAnn(selected, { class_name: c })
    }
  }
  useEffect(() => {
    const on = (e: KeyboardEvent) => keyRef.current(e)
    window.addEventListener('keydown', on)
    return () => window.removeEventListener('keydown', on)
  }, [])

  // ---------- render ----------
  const sw = 2 / scale // stroke width that looks the same at any zoom
  const shown = anns.filter((a) => a.status === 'accepted' || (mode === 'assisted' && visibleSuggestion(a)))
  const classOptions = (cur: string) => (classes.includes(cur) ? classes : [cur, ...classes])

  return (
    <div className="annotator" onPointerDown={() => (effort.current.clicks += 1)}>
      <div className="toolbar">
        <div className="seg">
          {(['select', 'box', 'polygon', 'click'] as Tool[]).map((t) => (
            <button
              key={t}
              className={tool === t ? 'active' : ''}
              disabled={t === 'click' && mode === 'manual'}
              onClick={() => setTool(t)}
              title={{ select: 'Select and edit (V)', box: 'Draw box (B)', polygon: 'Draw polygon mask (P)', click: 'AI mask: click the object or drag a rough box (A)' }[t]}
            >
              {{ select: 'Select', box: 'Box', polygon: 'Polygon', click: 'AI mask' }[t]}
            </button>
          ))}
        </div>
        <label>
          Class
          <select
            value={currentClass}
            onChange={(e) => (e.target.value === '__new__' ? addLabel() : setCurrentClass(e.target.value))}
          >
            {classOptions(currentClass).map((c) => (
              <option key={c} value={c}>{classes.indexOf(c) >= 0 && classes.indexOf(c) < 9 ? `${classes.indexOf(c) + 1}. ` : ''}{c}</option>
            ))}
            <option value="__new__">+ New label…</option>
          </select>
        </label>
        <div className="seg">
          <button className={mode === 'manual' ? 'active' : ''} onClick={() => setMode('manual')}>Manual</button>
          <button className={mode === 'assisted' ? 'active' : ''} onClick={() => setMode('assisted')}>Assisted</button>
        </div>
        {mode === 'assisted' && (
          <>
            <button onClick={runSuggest}>Run AI</button>
            <label title="Hide suggestions below this confidence">
              Min conf {minConf.toFixed(2)}
              <input type="range" min={0.05} max={0.95} step={0.05} value={minConf} onChange={(e) => setMinConf(Number(e.target.value))} />
            </label>
          </>
        )}
        <span className="grow" />
        <span className="muted">
          {info ? `${(info.index ?? 0) + 1} / ${info.total} · ${info.filename}` : ''} {dirty ? '· unsaved' : ''}
        </span>
        <button onClick={() => leave(prevTarget, false)}>← Prev</button>
        <button onClick={() => save()}>Save</button>
        <button className="primary" onClick={() => leave(nextTarget, true)}>Done & next →</button>
      </div>

      <div className="workarea">
        <div className={`canvas-wrap tool-${tool}`} ref={wrapRef} onContextMenu={(e) => e.preventDefault()}>
          {info && (
            <Stage width={info.width * scale} height={info.height * scale} onMouseDown={onDown} onMouseMove={onMove} onMouseUp={onUp}>
              <Layer ref={layerRef} scaleX={scale} scaleY={scale}>
                <KImage image={img} name="bg" width={info.width} height={info.height} />
                {shown.map((a) => {
                  const color = colorFor(a.class_name, classes)
                  const isSel = a.key === selected
                  const dash = a.status === 'suggested' ? [6 / scale, 4 / scale] : undefined
                  const common = {
                    stroke: color,
                    strokeWidth: isSel ? sw * 1.5 : sw,
                    dash,
                    listening: tool === 'select',
                    onMouseDown: () => setSelected(a.key),
                  }
                  if (a.polygon) {
                    return (
                      <Line
                        key={a.key}
                        {...common}
                        points={a.polygon}
                        closed
                        fill={color + (isSel ? '55' : '33')}
                        draggable={isSel && tool === 'select'}
                        onDragEnd={(e) => {
                          const dx = e.target.x()
                          const dy = e.target.y()
                          e.target.position({ x: 0, y: 0 })
                          const poly = a.polygon!.map((v, i) => round1(v + (i % 2 === 0 ? dx : dy)))
                          updateAnn(a.key, { polygon: poly, bbox: bboxOf(poly).map(round1) })
                        }}
                      />
                    )
                  }
                  const [x, y, w, h] = a.bbox
                  return (
                    <Rect
                      key={a.key}
                      id={`box-${a.key}`}
                      {...common}
                      x={x}
                      y={y}
                      width={w}
                      height={h}
                      fill={color + '22'}
                      strokeScaleEnabled={false}
                      draggable={isSel && tool === 'select'}
                      onDragEnd={(e) => updateAnn(a.key, { bbox: [round1(e.target.x()), round1(e.target.y()), w, h] })}
                      onTransformEnd={(e) => {
                        const n = e.target
                        const nb = [n.x(), n.y(), n.width() * n.scaleX(), n.height() * n.scaleY()].map(round1)
                        n.scale({ x: 1, y: 1 })
                        updateAnn(a.key, { bbox: nb })
                      }}
                    />
                  )
                })}
                {/* draggable corner points of the selected polygon */}
                {tool === 'select' &&
                  shown
                    .filter((a) => a.key === selected && a.polygon)
                    .flatMap((a) =>
                      a.polygon!.filter((_, i) => i % 2 === 0).map((px, j) => (
                        <Circle
                          key={`${a.key}-${j}`}
                          x={px}
                          y={a.polygon![j * 2 + 1]}
                          radius={5 / scale}
                          fill="#fff"
                          stroke={colorFor(a.class_name, classes)}
                          strokeWidth={sw}
                          draggable
                          onDragEnd={(e) => {
                            const poly = [...a.polygon!]
                            poly[j * 2] = round1(e.target.x())
                            poly[j * 2 + 1] = round1(e.target.y())
                            updateAnn(a.key, { polygon: poly, bbox: bboxOf(poly).map(round1) })
                          }}
                          onDblClick={() => {
                            if (a.polygon!.length <= 6) return
                            const poly = a.polygon!.filter((_, i) => Math.floor(i / 2) !== j)
                            updateAnn(a.key, { polygon: poly, bbox: bboxOf(poly).map(round1) })
                          }}
                        />
                      )),
                    )}
                <Transformer ref={trRef} rotateEnabled={false} ignoreStroke keepRatio={false} />
                {/* drafts */}
                {boxDraft && (
                  <Rect
                    x={Math.min(boxDraft.a.x, boxDraft.b.x)}
                    y={Math.min(boxDraft.a.y, boxDraft.b.y)}
                    width={Math.abs(boxDraft.a.x - boxDraft.b.x)}
                    height={Math.abs(boxDraft.a.y - boxDraft.b.y)}
                    stroke={colorFor(currentClass, classes)}
                    strokeWidth={sw}
                    listening={false}
                  />
                )}
                {polyDraft.length > 0 && (
                  <Line
                    points={mouse ? [...polyDraft, mouse.x, mouse.y] : polyDraft}
                    stroke={colorFor(currentClass, classes)}
                    strokeWidth={sw}
                    listening={false}
                  />
                )}
                {clickMask && (
                  <Line points={clickMask} closed stroke="#ffffff" strokeWidth={sw} dash={[4 / scale, 3 / scale]} fill="rgba(0,180,255,0.35)" listening={false} />
                )}
                {clickBox && (
                  <Rect x={clickBox[0]} y={clickBox[1]} width={clickBox[2]} height={clickBox[3]} stroke="#00b4ff" strokeWidth={sw} dash={[6 / scale, 4 / scale]} listening={false} />
                )}
                {clickPts.map((p, i) => (
                  <Circle key={i} x={p.x} y={p.y} radius={5 / scale} fill={p.label ? '#2ecc71' : '#e74c3c'} stroke="#fff" strokeWidth={sw / 2} listening={false} />
                ))}
              </Layer>
            </Stage>
          )}
        </div>

        <aside className="side">
          <div className="status">{busy || 'Ready'}</div>
          {mode === 'assisted' && suggestions.length > 0 && (
            <div className="row">
              <span className="grow">{suggestions.length} suggestions</span>
              <button className="primary" onClick={acceptAll} title="Y">Accept all</button>
              <button onClick={rejectAll}>Reject all</button>
            </div>
          )}
          {mode === 'assisted' && selected != null && anns.some((x) => x.key === selected) && (
            <div className="row similar">
              <span className="grow muted">Find more like the selected object:</span>
              <button onClick={() => findSimilar('image')} title="F">This image</button>
              <button onClick={() => findSimilar('project')} title="Shift+F">All images</button>
            </div>
          )}
          <ul className="ann-list">
            {shown.map((a) => (
              <li key={a.key} className={`${a.key === selected ? 'sel' : ''} ${a.status}`} onClick={() => setSelected(a.key)}>
                <span className="dot" style={{ background: colorFor(a.class_name, classes) }} />
                <select value={a.class_name} onChange={(e) => updateAnn(a.key, { class_name: e.target.value })} onClick={(e) => e.stopPropagation()}>
                  {classOptions(a.class_name).map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
                <span className="badge" title={a.polygon ? 'mask' : 'box'}>
                  {a.polygon ? 'mask' : 'box'} · {a.source}{a.score != null ? ` ${a.score.toFixed(2)}` : ''}
                </span>
                {!a.polygon && mode === 'assisted' && (
                  <button
                    title="Turn this box into a mask with SAM (M)"
                    onClick={(e) => {
                      e.stopPropagation()
                      boxToMask(a.key)
                    }}
                  >
                    ⬚→◆
                  </button>
                )}
                {a.status === 'suggested' && (
                  <button
                    title="Accept"
                    onClick={(e) => {
                      e.stopPropagation()
                      effort.current.accepted += 1
                      setAnns((l) => l.map((x) => (x.key === a.key ? { ...x, status: 'accepted' } : x)))
                      edit()
                    }}
                  >
                    ✓
                  </button>
                )}
                <button
                  title={a.status === 'suggested' ? 'Reject' : 'Delete'}
                  onClick={(e) => {
                    e.stopPropagation()
                    removeAnn(a.key)
                  }}
                >
                  ✕
                </button>
              </li>
            ))}
          </ul>
          <details className="help">
            <summary>Shortcuts</summary>
            <p>V select · B box · P polygon · A AI mask (click the object, drag a rough box, right-click or Shift-click marks background) · M box → mask · F find similar here (Shift+F in all images) · Enter finish · Esc cancel · Y accept all · 1–9 class · Del delete · ← → previous / next (saves) · Cmd+S save. Double-click a polygon corner to remove it.</p>
          </details>
        </aside>
      </div>
    </div>
  )
}
