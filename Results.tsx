import { motion } from 'framer-motion'
import { useStore } from '../store'
import type { BlendResult, Recommendation } from '../api'

function NoteChip({ n, src }: { n: string; src: 'A' | 'B' | 'AB' }) {
  const cls = src === 'AB' ? 'bg-amber-200/20 text-amber-100 border-amber-200/40'
    : src === 'A' ? 'bg-sky-300/10 text-sky-100 border-sky-300/30' : 'bg-rose-300/10 text-rose-100 border-rose-300/30'
  return <span className={`rounded-full border px-2 py-0.5 text-[11px] ${cls}`}>{src === 'AB' ? 'A·B' : src} {n}</span>
}

function Card({ r, i }: { r: Recommendation; i: number }) {
  const hovered = useStore(s => s.hoveredRec)
  const { setHovered, setDetail } = useStore.getState()
  const on = hovered === r.perfumeId
  const onlyA = r.sharedNotesWithA.filter(n => !r.sharedNotesWithBoth.includes(n))
  const onlyB = r.sharedNotesWithB.filter(n => !r.sharedNotesWithBoth.includes(n))
  return (
    <motion.div
      initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.08 * i, duration: 0.45 }}
      onMouseEnter={() => setHovered(r.perfumeId)} onMouseLeave={() => setHovered(null)}
      className={`flex flex-col rounded-2xl border p-4 transition-colors ${on ? 'border-amber-200/60 bg-white/10' : 'border-white/10 bg-white/[0.04]'}`}>
      <div className="flex items-center gap-2">
        <span className="flex h-7 w-7 items-center justify-center rounded-full text-sm font-bold text-black" style={{ background: r.cloudColor }}>{r.rank}</span>
        <span className="ml-auto text-sm font-bold text-amber-200">{r.matchPercent.toFixed(0)}%</span>
      </div>
      <div className="mt-2 font-semibold leading-tight">{r.name}</div>
      <div className="text-xs text-white/50">{r.brand}{r.releaseYear ? ` · ${r.releaseYear}` : ''}</div>
      <p className="mt-2 text-xs text-white/70 leading-relaxed">{r.explanation}</p>
      <div className="mt-2 flex flex-wrap gap-1">
        {r.sharedNotesWithBoth.slice(0, 3).map(n => <NoteChip key={'ab' + n} n={n} src="AB" />)}
        {onlyA.slice(0, 2).map(n => <NoteChip key={'a' + n} n={n} src="A" />)}
        {onlyB.slice(0, 2).map(n => <NoteChip key={'b' + n} n={n} src="B" />)}
      </div>
      {r.dislikedNotesContained.length > 0 && (
        <div className="mt-2 text-[11px] text-rose-300">비선호 노트 포함: {r.dislikedNotesContained.join(', ')}</div>
      )}
      <button onClick={() => setDetail(r.perfumeId)} className="mt-auto pt-3 text-left text-xs font-semibold text-amber-200/90 hover:text-amber-100">상세 보기 →</button>
    </motion.div>
  )
}

export function ResultSummary({ r }: { r: BlendResult }) {
  const top = (100 - r.overlapPercentile).toFixed(0)
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-white/70">
      <span className={`rounded-full px-3 py-1 text-xs font-bold ${r.mode === 'overlap' ? 'bg-emerald-300/15 text-emerald-200' : 'bg-violet-300/15 text-violet-200'}`}>
        {r.mode === 'overlap' ? '겹침 추천' : '브리지 추천'}
      </span>
      <span>겹침 점수 <b className="text-white">{(r.overlapScore * 100).toFixed(1)}%</b> <span className="text-white/40">(무작위 조합 중 상위 {top}%)</span></span>
      {r.commonAccordsAB.length > 0 && <span>공통 어코드: {r.commonAccordsAB.join(', ')}</span>}
      {r.mode === 'bridge' && <span className="text-violet-200/80">두 향수의 공통점이 적어 두 향의 중간 지점에서 추천했어요.</span>}
      {r.nearIdentical && <span className="text-amber-200/80">두 향수가 거의 같아요. 새로운 발견을 원하면 더 다른 향수를 골라보세요.</span>}
      {r.filterRestricting && <span className="text-rose-300/80">비선호 필터 때문에 추천 후보가 제한되고 있어요.</span>}
    </div>
  )
}

export default function Results() {
  const r = useStore(s => s.result)
  if (!r) return null
  return (
    <div className="w-full">
      <ResultSummary r={r} />
      <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
        {r.recommendations.map((x, i) => <Card key={x.perfumeId} r={x} i={i} />)}
      </div>
    </div>
  )
}
