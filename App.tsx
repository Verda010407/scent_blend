import { useEffect, useMemo, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { api, type Meta } from './api'
import { useStore } from './store'
import SearchBox from './components/SearchBox'
import SelectionTray from './components/SelectionTray'
import Stage from './components/Stage'
import Fallback2D from './components/Fallback2D'
import Results from './components/Results'
import { AboutPanel, DetailPanel, SidePanel } from './components/Panels'

const SUB_LABEL: Record<string, string> = {
  formation: '두 향이 구름으로 피어나는 중…',
  convergence: '두 구름이 서로에게 다가가는 중…',
  merge: '겹치는 향을 찾는 중…',
  dissipation: '구름이 걷히는 중…',
}

function hasWebGL() {
  try {
    const c = document.createElement('canvas')
    return !!(c.getContext('webgl2') || c.getContext('webgl'))
  } catch { return false }
}

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null)
  const [side, setSide] = useState(false)
  const [about, setAbout] = useState(false)
  const { phase, animSub, error, retry, cancelError, finishAnimation, reset, theme, toggleTheme, setModelVersion, result } = useStore()
  const webgl = useMemo(hasWebGL, [])

  useEffect(() => { api.meta().then(m => { setMeta(m); setModelVersion(m.modelVersion) }).catch(() => {}) }, [setModelVersion])
  useEffect(() => { document.body.classList.toggle('light', theme === 'light') }, [theme])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && phase === 'animating') finishAnimation() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [phase, finishAnimation])

  return (
    <div className="min-h-screen">
      <header className="flex items-center gap-3 px-6 py-4">
        <div className="h-7 w-7 rounded-full bg-gradient-to-br from-sky-300 via-amber-200 to-rose-300 blur-[1px]" />
        <div>
          <div className="text-lg font-bold tracking-tight">Scent Blend</div>
          <div className="text-xs text-white/50">좋아하는 두 향을 섞어, 세 번째 향을 발견하세요</div>
        </div>
        <div className="ml-auto flex items-center gap-2 text-sm">
          {meta && <span className="hidden text-xs text-white/30 md:inline">향수 {meta.perfumeCount.toLocaleString()}개 · {meta.modelVersion}</span>}
          <button onClick={() => setAbout(true)} className="rounded-lg px-3 py-1.5 text-white/70 hover:bg-white/10">추천 방식</button>
          <button onClick={toggleTheme} className="rounded-lg px-3 py-1.5 text-white/70 hover:bg-white/10">{theme === 'dark' ? '라이트' : '다크'}</button>
          <button onClick={() => setSide(true)} className="rounded-lg px-3 py-1.5 text-white/70 hover:bg-white/10">설정 · 기록</button>
        </div>
      </header>

      <section className="space-y-4 px-6">
        <SearchBox />
        <SelectionTray />
      </section>

      <section className="relative mx-6 mt-5 h-[58vh] min-h-[380px] overflow-hidden rounded-3xl border border-white/10">
        {webgl ? <Stage meta={meta} /> : <Fallback2D meta={meta} />}
        <AnimatePresence>
          {phase === 'animating' && (
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="pointer-events-none absolute inset-x-0 top-4 flex justify-center">
              <div className="rounded-full bg-black/50 px-4 py-1.5 text-sm text-white/80 backdrop-blur">{animSub ? SUB_LABEL[animSub] : ''}</div>
            </motion.div>
          )}
        </AnimatePresence>
        {phase === 'animating' && (
          <button onClick={finishAnimation} className="absolute bottom-4 right-4 rounded-full bg-white/10 px-4 py-1.5 text-sm text-white/80 backdrop-blur hover:bg-white/20">
            애니메이션 건너뛰기 (Esc)
          </button>
        )}
        {(phase === 'idle' || phase === 'searching') && (
          <div className="pointer-events-none absolute inset-x-0 bottom-5 text-center text-sm text-white/40">
            점 하나하나가 향수예요. 색은 대표 어코드를 뜻해요.
          </div>
        )}
        {phase === 'result_shown' && (
          <div className="absolute left-4 top-4 text-[11px] text-white/40">드래그로 회전 · 스크롤로 확대 · 점을 눌러 상세 보기</div>
        )}
        {phase === 'error' && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/60">
            <div className="rounded-2xl bg-[#141826] p-5 text-center">
              <div className="text-rose-300">{error}</div>
              <div className="mt-3 flex justify-center gap-2">
                <button onClick={retry} className="rounded-lg bg-white/10 px-4 py-1.5 hover:bg-white/20">다시 시도</button>
                <button onClick={cancelError} className="rounded-lg px-4 py-1.5 text-white/60 hover:bg-white/10">취소</button>
              </div>
            </div>
          </div>
        )}
      </section>

      <section className="px-6 py-6">
        <AnimatePresence mode="wait">
          {phase === 'result_shown' && result && (
            <motion.div key={result.blendId} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.3 }}>
              <Results />
              <div className="mt-4 text-right">
                <button onClick={reset} className="text-sm text-white/50 hover:text-white">처음부터 ↺</button>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </section>

      <SidePanel open={side} onClose={() => setSide(false)} />
      <DetailPanel />
      <AboutPanel open={about} onClose={() => setAbout(false)} />
    </div>
  )
}
