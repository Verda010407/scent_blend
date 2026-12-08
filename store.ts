import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { api, type BlendResult, type PerfumeSummary } from './api'

/** Application state machine (spec §4):
 * idle → searching → one_selected → searching → two_selected → computing → animating → result_shown
 * computing → error ; error → computing (retry) | two_selected (cancel)
 */
export type Phase =
  | 'idle' | 'searching' | 'one_selected' | 'two_selected'
  | 'computing' | 'animating' | 'result_shown' | 'error'
export type AnimSub = 'formation' | 'convergence' | 'merge' | 'dissipation'

export const TIMELINE = { formation: 1.2, convergence: 3.0, merge: 3.8, dissipation: 5.0 } as const

export interface HistoryEntry {
  blendId: string
  createdAt: string
  modelVersion: string
  a: { id: number; name: string; brand: string }
  b: { id: number; name: string; brand: string }
  recIds: number[]
  recNames: string[]
}

interface State {
  phase: Phase
  animSub: AnimSub | null
  slotA: PerfumeSummary | null
  slotB: PerfumeSummary | null
  result: BlendResult | null
  error: string | null
  disliked: string[]
  history: HistoryEntry[]
  hoveredRec: number | null
  detailId: number | null
  replay: boolean            // reopened from history -> no animation
  modelVersion: string | null
  theme: 'dark' | 'light'

  startSearching: () => void
  stopSearching: () => void
  select: (p: PerfumeSummary) => string | null
  remove: (slot: 'A' | 'B') => void
  blend: (opts?: { replay?: boolean }) => Promise<void>
  setAnimSub: (s: AnimSub) => void
  finishAnimation: () => void
  retry: () => void
  cancelError: () => void
  reset: () => void
  toggleDislike: (note: string) => void
  setHovered: (id: number | null) => void
  setDetail: (id: number | null) => void
  openHistory: (h: HistoryEntry) => void
  clearHistory: () => void
  setModelVersion: (v: string) => void
  toggleTheme: () => void
}

const selectionPhase = (a: unknown, b: unknown): Phase =>
  a && b ? 'two_selected' : a || b ? 'one_selected' : 'idle'

export const useStore = create<State>()(
  persist(
    (set, get) => ({
      phase: 'idle', animSub: null, slotA: null, slotB: null, result: null, error: null,
      disliked: [], history: [], hoveredRec: null, detailId: null, replay: false,
      modelVersion: null, theme: 'dark',

      startSearching: () => {
        const p = get().phase
        if (p === 'idle' || p === 'one_selected') set({ phase: 'searching' })
      },
      stopSearching: () => {
        if (get().phase === 'searching') set({ phase: selectionPhase(get().slotA, get().slotB) })
      },
      select: (p) => {
        const { slotA, slotB, phase } = get()
        if (slotA?.perfumeId === p.perfumeId || slotB?.perfumeId === p.perfumeId) return '서로 다른 향수 두 개를 선택하세요'
        let a = slotA, b = slotB
        if (!a) a = p
        else if (!b) b = p
        else return '이미 두 개를 선택했어요. 하나를 지운 뒤 다시 선택하세요'
        const changedAfterResult = phase === 'result_shown'
        set({ slotA: a, slotB: b, phase: selectionPhase(a, b), ...(changedAfterResult ? { result: null } : {}) })
        return null
      },
      remove: (slot) => {
        const s = slot === 'A' ? { slotA: null } : { slotB: null }
        const next = { ...get(), ...s }
        // keep A filled first
        const a = next.slotA ?? next.slotB
        const b = next.slotA ? next.slotB : null
        set({ slotA: a, slotB: b, phase: selectionPhase(a, b), result: null, animSub: null })
      },
      blend: async (opts) => {
        const { slotA, slotB, disliked } = get()
        if (!slotA || !slotB) return
        set({ phase: 'computing', error: null, replay: !!opts?.replay, detailId: null })
        try {
          const r = await api.blend(slotA.perfumeId, slotB.perfumeId, disliked)
          const entry: HistoryEntry = {
            blendId: r.blendId, createdAt: r.createdAt, modelVersion: r.modelVersion,
            a: { id: slotA.perfumeId, name: slotA.name, brand: slotA.brand },
            b: { id: slotB.perfumeId, name: slotB.name, brand: slotB.brand },
            recIds: r.recommendations.map(x => x.perfumeId),
            recNames: r.recommendations.map(x => x.name),
          }
          const history = opts?.replay
            ? get().history
            : [entry, ...get().history.filter(h => !(h.a.id === entry.a.id && h.b.id === entry.b.id))].slice(0, 20)
          const reduced = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
          const skip = opts?.replay || reduced
          set({ result: r, history, phase: skip ? 'result_shown' : 'animating', animSub: skip ? null : 'formation' })
        } catch (e) {
          set({ phase: 'error', error: (e as Error).message })
        }
      },
      setAnimSub: (s) => { if (get().phase === 'animating' && get().animSub !== s) set({ animSub: s }) },
      finishAnimation: () => { if (get().phase === 'animating') set({ phase: 'result_shown', animSub: null }) },
      retry: () => { void get().blend() },
      cancelError: () => set({ phase: 'two_selected', error: null }),
      reset: () => set({ phase: 'idle', slotA: null, slotB: null, result: null, animSub: null, error: null, detailId: null }),
      toggleDislike: (note) => {
        const d = get().disliked
        set({ disliked: d.includes(note) ? d.filter(x => x !== note) : [...d, note] })
      },
      setHovered: (id) => set({ hoveredRec: id }),
      setDetail: (id) => set({ detailId: id }),
      openHistory: (h) => {
        set({
          slotA: { perfumeId: h.a.id, name: h.a.name, brand: h.a.brand, releaseYear: null, concentration: null, mainAccords: [], dominantAccord: null, cloudColor: '#ccc' },
          slotB: { perfumeId: h.b.id, name: h.b.name, brand: h.b.brand, releaseYear: null, concentration: null, mainAccords: [], dominantAccord: null, cloudColor: '#ccc' },
          phase: 'two_selected',
        })
        void get().blend({ replay: true }).then(() => {
          const r = get().result
          if (r) set({ slotA: r.perfumeA, slotB: r.perfumeB })
        })
      },
      clearHistory: () => set({ history: [] }),
      setModelVersion: (v) => set({ modelVersion: v }),
      toggleTheme: () => set({ theme: get().theme === 'dark' ? 'light' : 'dark' }),
    }),
    {
      name: 'scent-blend',
      partialize: (s) => ({ history: s.history, disliked: s.disliked, theme: s.theme }),
    },
  ),
)
