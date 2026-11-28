// Small typed wrapper around the backend REST API.

export type Project = { id: number; name: string; classes: string[] }

export type ImageInfo = {
  id: number
  project_id: number
  filename: string
  width: number
  height: number
  status: 'new' | 'done'
  n_annotations?: number
  n_suggestions?: number
  uncertainty?: number | null
  prev_id?: number | null
  next_id?: number | null
  index?: number
  total?: number
}

export type Source = 'manual' | 'yolo' | 'sam'

export type AnnotationData = {
  class_name: string
  bbox: number[] // [x, y, w, h] in image pixels
  polygon: number[] | null // flat [x1, y1, x2, y2, ...] or null for a box only
  source: Source
  score: number | null
}

export type Job = { running: boolean; kind?: string; total?: number; done?: number; found?: number; error?: string | null; seconds?: number }

export type ClassStats = { final: number; found: number; shown: number; kept: number; recall: number | null; precision: number | null }

export type Automation = {
  images_done_with_ai: number
  images_pre_labelled: number
  final_objects: number
  ai_shown: number
  ai_found_share: number | null
  accepted_unchanged_share: number | null
  suggestions_kept_share: number | null
  prelabel_box_ap: { AP?: number; AP50?: number }
  per_class: Record<string, ClassStats>
  sec_per_object: Record<string, number>
  speedup: number | null
  conf: number
}

export type Order = 'upload' | 'uncertain'

export const loadOrder = (): Order => {
  try {
    return localStorage.getItem('order') === 'uncertain' ? 'uncertain' : 'upload'
  } catch {
    return 'upload'
  }
}

export type LabelCount = { name: string; count: number; in_project: boolean }

export type EffortSummary = Record<
  string,
  { images: number; objects: number; sec_per_image: number; sec_per_object: number; clicks_per_object: number; accepted: number; rejected: number; edits: number }
>

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init)
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json() as Promise<T>
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const api = {
  projects: () => req<Project[]>('/api/projects'),
  project: (id: number) => req<Project>(`/api/projects/${id}`),
  createProject: (name: string, classes: string[]) => req<Project>('/api/projects', json('POST', { name, classes })),
  updateProject: (id: number, name: string, classes: string[]) =>
    req<Project>(`/api/projects/${id}`, json('PATCH', { name, classes })),
  images: (pid: number) => req<ImageInfo[]>(`/api/projects/${pid}/images`),
  upload: (pid: number, files: File[]) => {
    const fd = new FormData()
    files.forEach((f) => fd.append('files', f))
    return req<{ added: number }>(`/api/projects/${pid}/images`, { method: 'POST', body: fd })
  },
  image: (id: number, order: Order = 'upload') => req<ImageInfo>(`/api/images/${id}?order=${order}`),
  imageUrl: (id: number) => `/api/images/${id}/file`,
  annotations: (id: number) => req<AnnotationData[]>(`/api/images/${id}/annotations`),
  save: (id: number, anns: AnnotationData[], done = false) =>
    req<{ saved: number }>(`/api/images/${id}/annotations?done=${done}`, json('PUT', anns)),
  suggest: (id: number, conf: number) =>
    req<{ suggestions: AnnotationData[]; ms: number; encode_ms: number; note?: string }>(`/api/images/${id}/suggest?conf=${conf}`, { method: 'POST' }),
  click: (id: number, points: number[][], labels: number[], box?: number[]) =>
    req<{ polygon: number[] | null; bbox: number[] | null; ms: number }>(`/api/images/${id}/click`, json('POST', { points, labels, box: box ?? null })),
  predictions: (id: number) => req<(AnnotationData & { kind: string })[]>(`/api/images/${id}/predictions`),
  similar: (id: number, box: number[], class_name: string, scope: 'image' | 'project', conf = 0.3) =>
    req<{ suggestions?: AnnotationData[]; ms?: number } & Job>(`/api/images/${id}/similar`, json('POST', { box, class_name, scope, conf })),
  autolabel: (pid: number) => req<Job>(`/api/projects/${pid}/autolabel`, { method: 'POST' }),
  job: (pid: number) => req<Job>(`/api/projects/${pid}/job`),
  automation: (pid: number) => req<Automation>(`/api/projects/${pid}/automation`),
  labels: (pid: number) => req<LabelCount[]>(`/api/projects/${pid}/labels`),
  renameLabel: (pid: number, old: string, name: string) =>
    req<{ project: Project; annotations_updated: number }>(`/api/projects/${pid}/labels/rename`, json('POST', { old, new: name })),
  deleteLabel: (pid: number, name: string) =>
    req<{ project: Project; annotations_deleted: number }>(`/api/projects/${pid}/labels/delete`, json('POST', { name })),
  logEffort: (id: number, body: Record<string, number | string>) => req(`/api/images/${id}/effort`, json('POST', body)),
  effort: (pid: number) => req<EffortSummary>(`/api/projects/${pid}/effort`),
  exportUrl: (pid: number, onlyDone: boolean) => `/api/projects/${pid}/export?only_done=${onlyDone}`,
}

const PALETTE = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#469990', '#9a6324', '#800000', '#808000', '#000075', '#ffe119']
export const colorFor = (cls: string, classes: string[]) => {
  const i = classes.indexOf(cls)
  if (i >= 0) return PALETTE[i % PALETTE.length]
  let h = 0
  for (const ch of cls) h = (h * 31 + ch.charCodeAt(0)) >>> 0
  return PALETTE[h % PALETTE.length]
}
