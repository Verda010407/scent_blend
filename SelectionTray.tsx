import { useStore } from '../store'
import type { PerfumeSummary } from '../api'

function Slot({ label, p, onRemove }: { label: string; p: PerfumeSummary | null; onRemove: () => void }) {
  return (
    <div className={`flex-1 min-w-0 rounded-2xl border px-4 py-3 transition-colors ${p ? 'border-white/20 bg-white/5' : 'border-dashed border-white/15'}`}>
      <div className="text-[11px] uppercase tracking-widest text-white/40">{label}</div>
      {p ? (
        <div className="flex items-start gap-2">
          <span className="mt-1.5 h-3 w-3 shrink-0 rounded-full" style={{ background: p.cloudColor, boxShadow: `0 0 12px ${p.cloudColor}` }} />
          <div className="min-w-0 flex-1">
            <div className="font-semibold truncate">{p.name}</div>
            <div className="text-xs text-white/50 truncate">{p.brand}</div>
            {p.mainAccords.length > 0 && (
              <div className="mt-1 flex flex-wrap gap-1">
                {p.mainAccords.slice(0, 3).map(a => (
                  <span key={a} className="rounded-full bg-white/10 px-2 py-0.5 text-[11px]">{a}</span>
                ))}
              </div>
            )}
          </div>
          <button onClick={onRemove} aria-label={`${label} 삭제`} className="text-white/40 hover:text-white text-lg leading-none">×</button>
        </div>
      ) : (
        <div className="text-sm text-white/30 py-1">검색해서 선택하세요</div>
      )}
    </div>
  )
}

export default function SelectionTray() {
  const { slotA, slotB, remove, blend, phase } = useStore()
  const ready = !!(slotA && slotB) && (phase === 'two_selected' || phase === 'result_shown')
  const busy = phase === 'computing' || phase === 'animating'
  return (
    <div className="flex flex-col sm:flex-row items-stretch gap-3 w-full max-w-3xl mx-auto">
      <Slot label="향수 A" p={slotA} onRemove={() => remove('A')} />
      <button
        disabled={!ready || busy}
        onClick={() => blend()}
        className="shrink-0 rounded-2xl px-6 py-3 font-bold text-[#1b1206] bg-gradient-to-br from-amber-200 to-rose-300 shadow-lg shadow-rose-500/20 disabled:opacity-30 disabled:cursor-not-allowed hover:brightness-110 transition"
      >
        {phase === 'computing' ? '계산 중…' : '블렌드'}
      </button>
      <Slot label="향수 B" p={slotB} onRemove={() => remove('B')} />
    </div>
  )
}
