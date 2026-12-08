import { useEffect, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { api } from '../api'
import { useStore } from '../store'

export function DetailPanel() {
  const { detailId, result, setDetail } = useStore()
  const r = result?.recommendations.find(x => x.perfumeId === detailId)
  return (
    <AnimatePresence>
      {r && (
        <motion.div className="fixed inset-0 z-40 flex items-end sm:items-center justify-center bg-black/50 p-4"
          initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setDetail(null)}>
          <motion.div onClick={e => e.stopPropagation()} initial={{ y: 30 }} animate={{ y: 0 }} exit={{ y: 30 }}
            className="w-full max-w-lg rounded-3xl border border-white/10 bg-[#121522] p-6 shadow-2xl">
            <div className="flex items-start gap-3">
              <span className="mt-1 h-4 w-4 rounded-full" style={{ background: r.cloudColor }} />
              <div className="flex-1">
                <div className="text-xl font-bold">{r.name}</div>
                <div className="text-sm text-white/50">
                  {r.brand}{r.releaseYear ? ` · ${r.releaseYear}` : ''}{r.concentration ? ` · ${r.concentration}` : ''}
                </div>
              </div>
              <button onClick={() => setDetail(null)} className="text-2xl leading-none text-white/40 hover:text-white">×</button>
            </div>
            <div className="mt-4 grid grid-cols-3 gap-3 text-sm">
              {([['탑', r.topNotes], ['미들', r.middleNotes], ['베이스', r.baseNotes]] as const).map(([k, v]) => (
                <div key={k} className="rounded-xl bg-white/5 p-3">
                  <div className="mb-1 text-[11px] uppercase tracking-widest text-white/40">{k}</div>
                  <div className="text-white/85">{v.join(', ') || '-'}</div>
                </div>
              ))}
            </div>
            <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-2 text-sm">
              <dt className="text-white/40">주요 어코드</dt><dd>{r.mainAccords.join(', ') || '-'}</dd>
              <dt className="text-white/40">평점</dt><dd>{r.ratingValue != null ? `${r.ratingValue.toFixed(1)} / 10 (${r.ratingCount}명)` : '-'}</dd>
              <dt className="text-white/40">조향사</dt><dd>{r.perfumers || '-'}</dd>
              <dt className="text-white/40">일치율</dt><dd>{r.matchPercent.toFixed(1)}% (KL {r.klScore.toFixed(1)})</dd>
            </dl>
            {r.url && <a href={r.url} target="_blank" rel="noreferrer" className="mt-4 inline-block text-sm text-amber-200 hover:underline">Parfumo에서 보기 ↗</a>}
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}

export function SidePanel({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { disliked, toggleDislike, history, openHistory, clearHistory, modelVersion } = useStore()
  const [q, setQ] = useState('')
  const [opts, setOpts] = useState<{ name: string; frequency: number }[]>([])
  useEffect(() => {
    if (!open) return
    const t = setTimeout(() => { api.notes(q).then(r => setOpts(r.items)).catch(() => {}) }, 150)
    return () => clearTimeout(t)
  }, [q, open])
  return (
    <AnimatePresence>
      {open && (
        <motion.aside initial={{ x: 380 }} animate={{ x: 0 }} exit={{ x: 380 }} transition={{ type: 'tween', duration: 0.25 }}
          className="fixed right-0 top-0 z-30 h-full w-[340px] overflow-y-auto border-l border-white/10 bg-[#0f1220]/95 p-5 backdrop-blur">
          <div className="flex items-center">
            <h2 className="text-lg font-bold">설정 · 기록</h2>
            <button onClick={onClose} className="ml-auto text-2xl leading-none text-white/40 hover:text-white">×</button>
          </div>

          <section className="mt-5">
            <h3 className="text-sm font-semibold text-white/80">비선호 노트</h3>
            <p className="mt-1 text-xs text-white/40">선택한 노트를 가진 향수는 추천에서 감점돼요. 다음 블렌드부터 적용됩니다.</p>
            <div className="mt-2 flex flex-wrap gap-1">
              {disliked.map(n => (
                <button key={n} onClick={() => toggleDislike(n)} className="rounded-full bg-rose-400/20 px-2 py-0.5 text-xs text-rose-100">{n} ×</button>
              ))}
            </div>
            <input value={q} onChange={e => setQ(e.target.value)} placeholder="노트 검색 (예: oud)"
              className="mt-2 w-full rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-sm outline-none focus:border-amber-200/60" />
            <div className="mt-2 flex flex-wrap gap-1">
              {opts.filter(o => !disliked.includes(o.name)).map(o => (
                <button key={o.name} onClick={() => toggleDislike(o.name)} className="rounded-full bg-white/10 px-2 py-0.5 text-xs hover:bg-white/20">+ {o.name}</button>
              ))}
            </div>
          </section>

          <section className="mt-7">
            <div className="flex items-center">
              <h3 className="text-sm font-semibold text-white/80">최근 조합 ({history.length}/20)</h3>
              {history.length > 0 && <button onClick={clearHistory} className="ml-auto text-xs text-white/40 hover:text-rose-300">기록 삭제</button>}
            </div>
            <ul className="mt-2 space-y-2">
              {history.map(h => (
                <li key={h.blendId}>
                  <button onClick={() => { openHistory(h); onClose() }} className="w-full rounded-xl border border-white/10 bg-white/5 p-3 text-left hover:bg-white/10">
                    <div className="text-sm font-medium truncate">{h.a.name} + {h.b.name}</div>
                    <div className="mt-0.5 text-[11px] text-white/40 truncate">→ {h.recNames.slice(0, 3).join(', ')}</div>
                    <div className="mt-0.5 text-[10px] text-white/30">
                      {new Date(h.createdAt).toLocaleString('ko-KR')}
                      {modelVersion && h.modelVersion !== modelVersion && <span className="ml-1 text-amber-300">· 이전 모델로 생성됨 (다시 계산됨)</span>}
                    </div>
                  </button>
                </li>
              ))}
              {history.length === 0 && <li className="text-xs text-white/30">아직 기록이 없어요.</li>}
            </ul>
          </section>
        </motion.aside>
      )}
    </AnimatePresence>
  )
}

export function AboutPanel({ open, onClose }: { open: boolean; onClose: () => void }) {
  return (
    <AnimatePresence>
      {open && (
        <motion.div className="fixed inset-0 z-40 flex items-center justify-center bg-black/60 p-4" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}>
          <div onClick={e => e.stopPropagation()} className="max-w-lg rounded-3xl border border-white/10 bg-[#121522] p-6 text-sm leading-relaxed text-white/80">
            <h2 className="mb-3 text-lg font-bold text-white">어떻게 추천하나요?</h2>
            <ol className="list-decimal space-y-2 pl-5">
              <li>향수 31,000여 개의 탑·미들·베이스 노트로 변분 오토인코더(VAE)를 학습해, 각 향수를 16차원 잠재공간의 <b>확률 분포(구름)</b>로 표현해요.</li>
              <li>고른 두 향수의 분포를 곱해 <b>겹치는 영역</b>을 구해요. 공통점이 거의 없으면 두 구름의 중간 지점을 사용해요(브리지 모드).</li>
              <li>모든 향수와 겹침 영역 사이의 <b>KL 발산</b>을 계산해 가까운 향수를 찾고, 같은 라인 제품이 몰리지 않게 다양성 재정렬을 해요.</li>
              <li>화면의 3D 공간은 16차원 잠재공간을 PCA로 3차원에 투영한 모습이에요.</li>
            </ol>
            <p className="mt-4 text-xs text-white/50">노트는 실제 화학 성분이 아니라 표기된 구성이에요. 추천은 노트 공간에서의 유사도이며, 실제 향이 똑같다는 의미는 아니에요.<br />데이터 출처: Parfumo (TidyTuesday 2024-12-10). 상업적 이용 시 별도 라이선스 검토가 필요해요.</p>
            <button onClick={onClose} className="mt-4 rounded-xl bg-white/10 px-4 py-2 hover:bg-white/20">닫기</button>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
