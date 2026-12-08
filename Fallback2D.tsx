import type { Meta } from '../api'
import { useStore } from '../store'

/** 2D fallback when WebGL is unavailable: first two PCA components, clouds as ellipses. */
export default function Fallback2D({ meta }: { meta: Meta | null }) {
  const result = useStore(s => s.result)
  const phase = useStore(s => s.phase)
  const { setHovered, setDetail } = useStore.getState()
  const hovered = useStore(s => s.hoveredRec)
  const sx = (x: number) => 50 + x * 4.5, sy = (y: number) => 50 - y * 4.5
  const ell = (c: { mean3D: number[]; cov3D: number[][]; color: string }, key: string) => (
    <ellipse key={key} cx={sx(c.mean3D[0])} cy={sy(c.mean3D[1])}
      rx={Math.sqrt(c.cov3D[0][0]) * 4.5 * 3.4} ry={Math.sqrt(c.cov3D[1][1]) * 4.5 * 3.4}
      fill={c.color} fillOpacity={0.25} stroke={c.color} strokeOpacity={0.6} strokeWidth={0.2} />
  )
  return (
    <div className="relative h-full w-full bg-[#07080d]">
      <svg viewBox="0 0 100 100" className="h-full w-full" preserveAspectRatio="xMidYMid meet">
        {meta?.dust.slice(0, 2500).map(([x, y, , c], i) => <circle key={i} cx={sx(x)} cy={sy(y)} r={0.18} fill={c} opacity={0.25} />)}
        {result && phase === 'result_shown' && (
          <>
            {ell(result.clouds.A, 'A')}{ell(result.clouds.B, 'B')}{ell(result.clouds.blend, 'blend')}
            {result.recommendations.map(r => (
              <g key={r.perfumeId} onMouseEnter={() => setHovered(r.perfumeId)} onMouseLeave={() => setHovered(null)} onClick={() => setDetail(r.perfumeId)} style={{ cursor: 'pointer' }}>
                <circle cx={sx(r.projectedPosition3D[0])} cy={sy(r.projectedPosition3D[1])} r={hovered === r.perfumeId ? 1.4 : 0.9} fill={r.cloudColor} />
                <text x={sx(r.projectedPosition3D[0]) + 1.4} y={sy(r.projectedPosition3D[1]) + 0.6} fontSize={2} fill="#fff">{r.rank}</text>
              </g>
            ))}
          </>
        )}
      </svg>
      <div className="absolute left-3 top-3 rounded bg-black/50 px-2 py-1 text-[11px] text-white/60">WebGL을 사용할 수 없어 2D로 표시합니다</div>
    </div>
  )
}
