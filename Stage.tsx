import { useEffect, useMemo, useRef } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Html, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'
import { useStore, TIMELINE } from '../store'
import type { BlendResult, Cloud, Meta } from '../api'

const IS_MOBILE = typeof window !== 'undefined' && window.innerWidth < 768
const N_PER_CLOUD = IS_MOBILE ? 600 : 1500
const SPREAD = 1.2          // visual exaggeration of cloud size
const BLEND_SPREAD = 1.5
const SEPARATION = 3.4     // initial left/right offset of the two clouds (scene units)

// ---------- math helpers ----------
type V3 = [number, number, number]
function cholesky3(c: number[][]): number[][] {
  const a = c.map((r, i) => r.map((v, j) => v + (i === j ? 1e-4 : 0)))
  const L = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
  for (let i = 0; i < 3; i++) for (let j = 0; j <= i; j++) {
    let s = a[i][j]
    for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k]
    L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-8)) : s / L[j][j]
  }
  return L
}
function inv3(m: number[][]): number[][] {
  const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2]
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g
  const det = a * A + b * B + c * C || 1e-9
  return [
    [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
  ]
}
function randn(rng: () => number) {
  const u = Math.max(rng(), 1e-9), v = rng()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}
function mulberry32(seed: number) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
const ease = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x))
const easeIn = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x)
const clamp01 = (x: number) => Math.min(1, Math.max(0, x))

let _sprite: THREE.Texture | null = null
function spriteTexture() {
  if (_sprite) return _sprite
  const c = document.createElement('canvas')
  c.width = c.height = 64
  const g = c.getContext('2d')!
  const grd = g.createRadialGradient(32, 32, 0, 32, 32, 32)
  grd.addColorStop(0, 'rgba(255,255,255,1)')
  grd.addColorStop(0.35, 'rgba(255,255,255,0.55)')
  grd.addColorStop(1, 'rgba(255,255,255,0)')
  g.fillStyle = grd
  g.fillRect(0, 0, 64, 64)
  _sprite = new THREE.CanvasTexture(c)
  return _sprite
}

// ---------- background dust ----------
function Dust({ meta, dim }: { meta: Meta; dim: boolean }) {
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry()
    const pos = new Float32Array(meta.dust.length * 3)
    const col = new Float32Array(meta.dust.length * 3)
    const c = new THREE.Color()
    meta.dust.forEach(([x, y, z, hex], i) => {
      pos.set([x, y, z], i * 3)
      c.set(hex)
      col.set([c.r, c.g, c.b], i * 3)
    })
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3))
    g.setAttribute('color', new THREE.BufferAttribute(col, 3))
    return g
  }, [meta])
  const mat = useRef<THREE.PointsMaterial>(null)
  useFrame(() => {
    if (mat.current) mat.current.opacity += ((dim ? 0.12 : 0.55) - mat.current.opacity) * 0.05
  })
  return (
    <points geometry={geo}>
      <pointsMaterial ref={mat} size={0.2} vertexColors transparent opacity={0.55} depthWrite={false}
        map={spriteTexture()} blending={THREE.AdditiveBlending} sizeAttenuation />
    </points>
  )
}

// ---------- the cloud transition sequence ----------
interface ParticleSet {
  start: Float32Array; own: Float32Array; drift: Float32Array; blend: Float32Array; away: Float32Array
  baseColor: Float32Array; overlapW: Float32Array; mixColor: THREE.Color
}

function buildParticles(r: BlendResult): ParticleSet {
  const rng = mulberry32(parseInt(r.blendId.slice(0, 8), 16) || 1)
  const n = N_PER_CLOUD * 2
  const s: ParticleSet = {
    start: new Float32Array(n * 3), own: new Float32Array(n * 3), drift: new Float32Array(n * 3),
    blend: new Float32Array(n * 3), away: new Float32Array(n * 3), baseColor: new Float32Array(n * 3),
    overlapW: new Float32Array(n), mixColor: new THREE.Color(),
  }
  const clouds: Cloud[] = [r.clouds.A, r.clouds.B]
  const colorA = new THREE.Color(r.clouds.A.color)
  const colorB = new THREE.Color(r.clouds.B.color)
  if (Math.hypot(colorA.r - colorB.r, colorA.g - colorB.g, colorA.b - colorB.b) < 0.25) {
    // same dominant accord -> rotate B's hue so the two clouds stay distinguishable
    const hsl = { h: 0, s: 0, l: 0 }
    colorB.getHSL(hsl)
    colorB.setHSL((hsl.h + 0.35) % 1, Math.max(0.55, hsl.s), Math.min(0.72, Math.max(0.55, hsl.l)))
  }
  const cloudColors = [colorA, colorB]
  s.mixColor.copy(colorA).lerpHSL(colorB, 0.5)
  { const h = { h: 0, s: 0, l: 0 }; s.mixColor.getHSL(h); s.mixColor.setHSL(h.h, Math.max(h.s, 0.6), Math.min(Math.max(h.l, 0.6), 0.75)) }
  // visual separation: A starts on the left, B on the right (camera-right axis), decaying to 0 during convergence
  const v = new THREE.Vector3(0.35, 0.3, 1).normalize()
  const right = new THREE.Vector3(v.z, 0, -v.x).normalize()
  const Ls = clouds.map(c => cholesky3(c.cov3D.map(row => row.map(v => v * SPREAD * SPREAD))))
  const Lb = cholesky3(r.clouds.blend.cov3D.map(row => row.map(v => v * BLEND_SPREAD * BLEND_SPREAD)))
  const invs = clouds.map(c => inv3(c.cov3D.map(row => row.map(v => v * SPREAD * SPREAD))))
  const mb = r.clouds.blend.mean3D
  const col = new THREE.Color()
  for (let i = 0; i < n; i++) {
    const ci = i < N_PER_CLOUD ? 0 : 1
    const c = clouds[ci], L = Ls[ci], m = c.mean3D
    const z: V3 = [randn(rng), randn(rng), randn(rng)]
    const own: V3 = [0, 1, 2].map(k => m[k] + L[k][0] * z[0] + L[k][1] * z[1] + L[k][2] * z[2]) as V3
    const bl: V3 = [0, 1, 2].map(k => mb[k] + Lb[k][0] * z[0] + Lb[k][1] * z[1] + Lb[k][2] * z[2]) as V3
    // drift: whole cloud moves 65% of the way toward the blended mean, keeping its shape
    const sep = (ci === 0 ? -1 : 1) * SEPARATION
    const offs: V3 = [right.x * sep, right.y * sep, right.z * sep]
    const dr: V3 = [0, 1, 2].map(k => own[k] + (mb[k] - m[k]) * 0.65) as V3
    own[0] += offs[0]; own[1] += offs[1]; own[2] += offs[2]
    // formation start: scattered shell around the cloud
    const dir = new THREE.Vector3(randn(rng), randn(rng), randn(rng)).normalize()
    const rad = 5 + rng() * 6
    const st: V3 = [own[0] + dir.x * rad, own[1] + dir.y * rad - 3, own[2] + dir.z * rad]
    const out = new THREE.Vector3(bl[0] - mb[0], bl[1] - mb[1], bl[2] - mb[2])
    if (out.lengthSq() < 1e-6) out.set(randn(rng), randn(rng), randn(rng))
    out.normalize().multiplyScalar(6 + rng() * 8)
    s.start.set(st, i * 3); s.own.set(own, i * 3); s.drift.set(dr, i * 3); s.blend.set(bl, i * 3)
    s.away.set([bl[0] + out.x, bl[1] + out.y + 1.5, bl[2] + out.z], i * 3)
    col.copy(cloudColors[ci])
    s.baseColor.set([col.r, col.g, col.b], i * 3)
    // overlap weight: how deep this particle sits inside the *other* cloud (Mahalanobis)
    const o = clouds[1 - ci], inv = invs[1 - ci]
    const d = [own[0] - offs[0] - o.mean3D[0], own[1] - offs[1] - o.mean3D[1], own[2] - offs[2] - o.mean3D[2]]
    let m2 = 0
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) m2 += d[a] * inv[a][b] * d[b]
    s.overlapW[i] = Math.exp(-m2 / 8)
  }
  return s
}

function CloudSequence({ result }: { result: BlendResult }) {
  const { setAnimSub, finishAnimation } = useStore.getState()
  const ps = useMemo(() => buildParticles(result), [result])
  const n = N_PER_CLOUD * 2
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(ps.start.slice(), 3))
    g.setAttribute('color', new THREE.BufferAttribute(ps.baseColor.slice(), 3))
    return g
  }, [ps])
  const mat = useRef<THREE.PointsMaterial>(null)
  const t0 = useRef<number | null>(null)

  useFrame(({ clock }) => {
    if (t0.current === null) t0.current = clock.elapsedTime
    const t = clock.elapsedTime - t0.current
    const pos = geo.attributes.position.array as Float32Array
    const col = geo.attributes.color.array as Float32Array
    const mc = ps.mixColor
    let opacity = 1
    let sub: 'formation' | 'convergence' | 'merge' | 'dissipation'
    if (t < TIMELINE.formation) sub = 'formation'
    else if (t < TIMELINE.convergence) sub = 'convergence'
    else if (t < TIMELINE.merge) sub = 'merge'
    else sub = 'dissipation'
    setAnimSub(sub)

    const uF = ease(t / TIMELINE.formation)
    const uC = ease((t - TIMELINE.formation) / (TIMELINE.convergence - TIMELINE.formation))
    const uM = ease((t - TIMELINE.convergence) / (TIMELINE.merge - TIMELINE.convergence))
    const uD = easeIn((t - TIMELINE.merge) / (TIMELINE.dissipation - TIMELINE.merge))
    if (sub === 'formation') opacity = clamp01(uF * 1.4)
    if (sub === 'dissipation') opacity = 1 - uD

    for (let i = 0; i < n; i++) {
      const k = i * 3
      for (let a = 0; a < 3; a++) {
        let p: number
        if (sub === 'formation') p = ps.start[k + a] + (ps.own[k + a] - ps.start[k + a]) * uF
        else if (sub === 'convergence') p = ps.own[k + a] + (ps.drift[k + a] - ps.own[k + a]) * uC
        else if (sub === 'merge') p = ps.drift[k + a] + (ps.blend[k + a] - ps.drift[k + a]) * uM
        else p = ps.blend[k + a] + (ps.away[k + a] - ps.blend[k + a]) * uD
        pos[k + a] = p
      }
      // colors: own color -> mixed color, overlap region brightens during convergence
      const mixT = sub === 'formation' ? 0 : sub === 'convergence' ? uC * 0.55 : sub === 'merge' ? 0.55 + 0.45 * uM : 1
      const glow = sub === 'convergence' ? 1 + ps.overlapW[i] * 0.6 * uC : sub === 'merge' ? 1 + ps.overlapW[i] * 0.6 * (1 - uM) + 0.1 * uM : 1
      const mcArr = [mc.r, mc.g, mc.b]
      for (let a = 0; a < 3; a++) {
        const base = ps.baseColor[k + a] * (1 - mixT) + mcArr[a] * mixT
        col[k + a] = Math.min(1, base * glow)
      }
    }
    geo.attributes.position.needsUpdate = true
    geo.attributes.color.needsUpdate = true
    if (mat.current) mat.current.opacity = opacity * 0.9
    if (t >= TIMELINE.dissipation) finishAnimation()
  })

  const animSub = useStore(s => s.animSub)
  return (
    <>
      <points geometry={geo}>
        <pointsMaterial ref={mat} size={IS_MOBILE ? 0.2 : 0.15} vertexColors transparent depthWrite={false}
          map={spriteTexture()} blending={THREE.NormalBlending} sizeAttenuation />
      </points>
      {(animSub === 'merge') && (
        <Html position={result.clouds.blend.mean3D} center zIndexRange={[20, 0]}>
          <div className="pointer-events-none whitespace-nowrap rounded-full bg-black/60 px-4 py-2 text-center text-sm text-white backdrop-blur">
            <div className="text-[10px] uppercase tracking-widest text-white/60">{result.mode === 'overlap' ? 'Overlap' : 'Bridge'}</div>
            <div className="font-bold text-lg">{(result.overlapScore * 100).toFixed(1)}%</div>
          </div>
        </Html>
      )}
    </>
  )
}

// ---------- interactive result space ----------
function ResultSpace({ result }: { result: BlendResult }) {
  const hovered = useStore(s => s.hoveredRec)
  const { setHovered, setDetail } = useStore.getState()
  const group = useRef<THREE.Group>(null)
  const t0 = useRef<number | null>(null)
  useFrame(({ clock }) => {
    if (t0.current === null) t0.current = clock.elapsedTime
    const u = ease((clock.elapsedTime - t0.current) / 0.8)
    if (group.current) group.current.scale.setScalar(0.001 + u)
  })
  const marker = (p: [number, number, number], label: string, color: string) => (
    <group position={p}>
      <mesh><sphereGeometry args={[0.18, 20, 20]} /><meshBasicMaterial color={color} /></mesh>
      <Html center position={[0, 0.55, 0]} zIndexRange={[15, 0]}>
        <div className="pointer-events-none rounded-md bg-black/60 px-1.5 py-0.5 text-[11px] font-bold text-white">{label}</div>
      </Html>
    </group>
  )
  return (
    <group>
      {marker(result.clouds.A.mean3D, 'A', result.clouds.A.color)}
      {marker(result.clouds.B.mean3D, 'B', result.clouds.B.color)}
      <mesh position={result.clouds.blend.mean3D}>
        <torusGeometry args={[0.45, 0.025, 8, 48]} />
        <meshBasicMaterial color={result.clouds.blend.color} transparent opacity={0.7} />
      </mesh>
      <group ref={group}>
        {result.recommendations.map(r => {
          const on = hovered === r.perfumeId
          return (
            <group key={r.perfumeId} position={r.projectedPosition3D}>
              <mesh
                onPointerOver={e => { e.stopPropagation(); setHovered(r.perfumeId); document.body.style.cursor = 'pointer' }}
                onPointerOut={() => { setHovered(null); document.body.style.cursor = '' }}
                onClick={e => { e.stopPropagation(); setDetail(r.perfumeId) }}
                scale={on ? 1.6 : 1}>
                <sphereGeometry args={[0.22, 24, 24]} />
                <meshBasicMaterial color={r.cloudColor} />
              </mesh>
              <mesh scale={on ? 2.6 : 1.8}>
                <sphereGeometry args={[0.22, 16, 16]} />
                <meshBasicMaterial color={r.cloudColor} transparent opacity={0.18} depthWrite={false} />
              </mesh>
              <Html center position={[0, 0.6, 0]} zIndexRange={[15, 0]}>
                <div className={`pointer-events-none whitespace-nowrap rounded-full px-2 py-0.5 text-xs font-semibold ${on ? 'bg-amber-200 text-black' : 'bg-black/60 text-white'}`}>
                  {r.rank}{on ? ` · ${r.name}` : ''}
                </div>
              </Html>
            </group>
          )
        })}
      </group>
    </group>
  )
}

// ---------- camera framing ----------
function CameraRig({ result, tight }: { result: BlendResult | null; tight: boolean }) {
  const { camera } = useThree()
  const controls = useThree(s => s.controls) as OrbitControlsImpl | null
  const target = useRef(new THREE.Vector3(0, 0, 0))
  const camPos = useRef(new THREE.Vector3(0, 4, 26))
  const settling = useRef(0)
  useEffect(() => {
    if (!result) {
      target.current.set(0, 0, 0)
      camPos.current.set(0, 4, 26)
    } else {
      const pts = [result.clouds.A.mean3D, result.clouds.B.mean3D, result.clouds.blend.mean3D,
        ...result.recommendations.map(r => r.projectedPosition3D)].map(p => new THREE.Vector3(...p))
      const c = pts.reduce((acc, p) => acc.add(p), new THREE.Vector3()).divideScalar(pts.length)
      const rad = Math.max(tight ? 1.0 : 2.2, ...pts.map(p => p.distanceTo(c)))
      target.current.copy(c)
      camPos.current.copy(c).add(new THREE.Vector3(0.35, 0.3, 1).normalize().multiplyScalar(tight ? rad * 2.6 + 2 : rad * 2.4 + 5))
    }
    settling.current = 90
  }, [result, tight])
  useFrame(() => {
    if (settling.current <= 0) return
    settling.current -= 1
    camera.position.lerp(camPos.current, 0.06)
    if (controls) { controls.target.lerp(target.current, 0.06); controls.update() }
    else camera.lookAt(target.current)
  })
  return null
}

export default function Stage({ meta }: { meta: Meta | null }) {
  const phase = useStore(s => s.phase)
  const result = useStore(s => s.result)
  const animating = phase === 'animating'
  const showResult = phase === 'result_shown' && !!result
  return (
    <Canvas camera={{ position: [0, 4, 26], fov: 45 }} dpr={[1, 2]} gl={{ antialias: true }}>
      <color attach="background" args={['#07080d']} />
      {meta && <Dust meta={meta} dim={animating || showResult} />}
      {animating && result && <CloudSequence key={result.blendId} result={result} />}
      {showResult && <ResultSpace key={result!.blendId} result={result!} />}
      <CameraRig result={animating || showResult ? result : null} tight={showResult} />
      <OrbitControls makeDefault enableDamping enabled={!animating} enablePan={false} minDistance={4} maxDistance={60}
        autoRotate={phase === 'idle' || phase === 'searching'} autoRotateSpeed={0.35} />
    </Canvas>
  )
}
