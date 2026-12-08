export interface PerfumeSummary {
  perfumeId: number
  name: string
  brand: string
  releaseYear: number | null
  concentration: string | null
  mainAccords: string[]
  dominantAccord: string | null
  cloudColor: string
}

export interface PerfumeDetail extends PerfumeSummary {
  topNotes: string[]
  middleNotes: string[]
  baseNotes: string[]
  ratingValue: number | null
  ratingCount: number | null
  perfumers: string | null
  url: string | null
  projectedPosition3D: [number, number, number]
}

export interface Recommendation extends PerfumeDetail {
  rank: number
  klScore: number
  matchPercent: number
  sharedNotesWithA: string[]
  sharedNotesWithB: string[]
  sharedNotesWithBoth: string[]
  commonAccords: string[]
  explanation: string
  dislikedNotesContained: string[]
}

export interface Cloud {
  mean3D: [number, number, number]
  cov3D: number[][]
  color: string
}

export interface BlendResult {
  blendId: string
  modelVersion: string
  createdAt: string
  perfumeA: PerfumeDetail
  perfumeB: PerfumeDetail
  mode: 'overlap' | 'bridge'
  overlapScore: number
  overlapPercentile: number
  nearIdentical: boolean
  sharedNotesAB: string[]
  commonAccordsAB: string[]
  clouds: { A: Cloud; B: Cloud; blend: Cloud }
  recommendations: Recommendation[]
  filterRestricting: boolean
}

export interface SearchResponse {
  query: string
  items: PerfumeSummary[]
  hint: null | 'hangul' | 'no_match' | 'insufficient_notes'
}

export interface Meta {
  modelVersion: string
  accordColors: Record<string, string>
  dust: [number, number, number, string][]
  perfumeCount: number
}

async function j<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `요청 실패 (${res.status})`
    try { msg = (await res.json()).detail ?? msg } catch { /* ignore */ }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

export const api = {
  search: (q: string, signal?: AbortSignal) =>
    fetch(`/api/search?q=${encodeURIComponent(q)}`, { signal }).then(r => j<SearchResponse>(r)),
  notes: (q: string) =>
    fetch(`/api/notes?q=${encodeURIComponent(q)}`).then(r => j<{ items: { noteId: number; name: string; frequency: number }[] }>(r)),
  meta: () => fetch('/api/meta').then(r => j<Meta>(r)),
  blend: (a: number, b: number, dislikedNotes: string[]) =>
    fetch('/api/blend', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ perfumeIdA: a, perfumeIdB: b, dislikedNotes }),
    }).then(r => j<BlendResult>(r)),
}
