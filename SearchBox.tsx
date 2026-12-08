import { useEffect, useRef, useState } from 'react'
import { api, type PerfumeSummary, type SearchResponse } from '../api'
import { useStore } from '../store'

const HINTS: Record<string, string> = {
  hangul: '향수 이름을 영어로 입력해 주세요 (데이터셋이 영어로 되어 있어요)',
  no_match: '데이터셋에 일치하는 향수가 없습니다',
  insufficient_notes: '데이터셋에 있지만 노트 정보가 부족해 선택할 수 없는 향수예요',
}

function highlight(text: string, q: string) {
  const norm = (s: string) => s.normalize('NFKD').replace(/[̀-ͯ]/g, '').toLowerCase()
  const t = norm(text), nq = norm(q.trim())
  if (!nq) return text
  let i = t.startsWith(nq) ? 0 : t.indexOf(' ' + nq)
  if (i < 0) return text
  if (i > 0) i += 1
  return (<>{text.slice(0, i)}<mark>{text.slice(i, i + nq.length)}</mark>{text.slice(i + nq.length)}</>)
}

export default function SearchBox() {
  const { select, startSearching, stopSearching, slotA, slotB } = useStore()
  const [q, setQ] = useState('')
  const [res, setRes] = useState<SearchResponse | null>(null)
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const [msg, setMsg] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const full = !!(slotA && slotB)

  useEffect(() => {
    if (!q.trim()) { setRes(null); return }
    const ctl = new AbortController()
    const t = setTimeout(() => {
      api.search(q, ctl.signal).then(r => { setRes(r); setActive(0) }).catch(() => {})
    }, 150)
    return () => { clearTimeout(t); ctl.abort() }
  }, [q])

  const choose = (p: PerfumeSummary) => {
    const err = select(p)
    setMsg(err)
    if (!err) { setQ(''); setRes(null); setOpen(false) }
    inputRef.current?.focus()
  }

  const items = res?.items ?? []
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); setOpen(true); setActive(a => Math.min(a + 1, items.length - 1)) }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setActive(a => Math.max(a - 1, 0)) }
    else if (e.key === 'Enter') { e.preventDefault(); if (items[active]) choose(items[active]) }
    else if (e.key === 'Escape') { setOpen(false); stopSearching() }
  }

  return (
    <div className="relative w-full max-w-2xl mx-auto">
      <input
        ref={inputRef}
        value={q}
        disabled={full}
        onChange={e => { setQ(e.target.value); setOpen(true); setMsg(null); startSearching() }}
        onFocus={() => { setOpen(true); startSearching() }}
        onBlur={() => setTimeout(() => { setOpen(false); stopSearching() }, 150)}
        onKeyDown={onKey}
        placeholder={full ? '두 향수를 모두 골랐어요 — 블렌드를 눌러보세요' : slotA ? '두 번째 향수를 검색하세요' : '좋아하는 향수 이름을 입력하세요 (예: Bleu de Chanel)'}
        className="w-full rounded-2xl bg-white/5 border border-white/15 px-5 py-3.5 text-base outline-none focus:border-amber-300/70 focus:bg-white/10 placeholder:text-white/40 disabled:opacity-50"
        aria-autocomplete="list"
        aria-controls="search-list"
        role="combobox"
        aria-expanded={open && !!res}
      />
      {msg && <p className="mt-2 text-sm text-rose-300">{msg}</p>}
      {open && res && q.trim() && (
        <ul id="search-list" role="listbox"
          className="absolute z-30 mt-2 w-full rounded-2xl border border-white/10 bg-[#141826]/95 backdrop-blur shadow-2xl overflow-hidden">
          {items.map((p, i) => (
            <li key={p.perfumeId} role="option" aria-selected={i === active}
              onMouseDown={e => { e.preventDefault(); choose(p) }}
              onMouseEnter={() => setActive(i)}
              className={`flex items-center gap-3 px-4 py-2.5 cursor-pointer ${i === active ? 'bg-white/10' : ''}`}>
              <span className="h-3 w-3 shrink-0 rounded-full" style={{ background: p.cloudColor }} />
              <span className="flex-1 min-w-0">
                <span className="block truncate">{highlight(p.name, q)}</span>
                <span className="block text-xs text-white/50 truncate">
                  {p.brand}{p.releaseYear ? ` · ${p.releaseYear}` : ''}{p.concentration ? ` · ${p.concentration}` : ''}
                </span>
              </span>
              {p.dominantAccord && <span className="text-xs text-white/40">{p.dominantAccord}</span>}
            </li>
          ))}
          {items.length === 0 && res.hint && (
            <li className="px-4 py-3 text-sm text-white/60">{HINTS[res.hint]}</li>
          )}
        </ul>
      )}
    </div>
  )
}
