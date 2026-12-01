import { useEffect, useRef, useState } from 'react'
import { createJelly, type PresetName } from './jelly'

type Api = Awaited<ReturnType<typeof createJelly>>

const PRESETS: { id: PresetName; label: string; color: string }[] = [
  { id: 'orange', label: 'Orange', color: '#f27a1a' },
  { id: 'blood', label: 'Blood Orange', color: '#b3201a' },
  { id: 'lemon', label: 'Lemon', color: '#f2c315' },
]

function Slider({ id, label, value, onChange }: { id: string; label: string; value: number; onChange: (v: number) => void }) {
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <label htmlFor={id} className="text-[11px] font-medium uppercase tracking-[0.14em] text-[#3a2a1a]/70">
          {label}
        </label>
        <span className="text-[11px] tabular-nums text-[#3a2a1a]/50">{Math.round(value * 100)}</span>
      </div>
      <input
        id={id}
        type="range"
        min={0}
        max={1}
        step={0.01}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="jelly-range"
        style={{ ['--fill' as string]: `${value * 100}%` }}
      />
    </div>
  )
}

function Toggle({ label, on, onChange }: { label: string; on: boolean; onChange: (v: boolean) => void }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      onClick={() => onChange(!on)}
      className="flex min-h-11 flex-1 items-center justify-between gap-3 rounded-full px-1 text-left text-[13px] text-[#3a2a1a]/80"
    >
      <span>{label}</span>
      <span className={`relative h-6 w-10 shrink-0 rounded-full transition-colors ${on ? 'bg-[#e8742a]' : 'bg-[#3a2a1a]/20'}`}>
        <span className={`absolute top-0.5 h-5 w-5 rounded-full bg-[#fffaf0] shadow transition-all ${on ? 'left-[18px]' : 'left-0.5'}`} />
      </span>
    </button>
  )
}

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const apiRef = useRef<Api | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [firm, setFirm] = useState(0.5)
  const [damp, setDamp] = useState(0.5)
  const [paused, setPaused] = useState(false)
  const [mesh, setMesh] = useState(false)
  const [slow, setSlow] = useState(false)
  const [preset, setPreset] = useState<PresetName>('orange')

  useEffect(() => {
    let dead = false
    if (!canvasRef.current) return
    createJelly(canvasRef.current)
      .then((api) => {
        if (dead) return api.destroy()
        apiRef.current = api
        ;(window as any).__jelly = api
      })
      .catch((e) => !dead && setError(String(e?.message ?? e)))
    return () => {
      dead = true
      apiRef.current?.destroy()
      apiRef.current = null
    }
  }, [])

  const api = () => apiRef.current

  return (
    <div className="relative h-full w-full select-none overflow-hidden bg-[#f6eedd]">
      <canvas ref={canvasRef} className="absolute inset-0 h-full w-full" aria-label="Interactive 3D gummy orange slice" />

      <header className="pointer-events-none absolute left-6 top-6 sm:left-12 sm:top-12 lg:left-16 lg:top-1/2 lg:-translate-y-1/2">
        <p className="mb-3 text-[11px] font-medium uppercase tracking-[0.22em] text-[#3a2a1a]/50">A soft-body study</p>
        <h1 className="font-serif-display text-[clamp(3.25rem,9vw,8.5rem)] italic leading-[0.88] tracking-tight text-[#3a2a1a]">
          Citrus
          <br />
          Jelly.
        </h1>
      </header>

      <p className="pointer-events-none absolute left-6 top-[calc(6rem+clamp(6.5rem,18vw,15rem))] hidden text-sm tracking-wide text-[#3a2a1a]/60 sm:left-12 lg:bottom-12 lg:left-16 lg:top-auto lg:block">
        Grab. Stretch. Let go.
      </p>

      <aside
        className="absolute inset-x-3 bottom-3 rounded-3xl border border-[#3a2a1a]/10 bg-[#fffaf0]/75 p-4 shadow-[0_20px_60px_-20px_rgba(120,70,20,0.35)] backdrop-blur-xl sm:inset-x-auto sm:bottom-auto sm:right-8 sm:top-1/2 sm:w-[300px] sm:-translate-y-1/2 sm:p-5 lg:right-14"
        aria-label="Controls"
      >
        <p className="mb-2 text-center text-xs tracking-wide text-[#3a2a1a]/55 sm:hidden">Grab. Stretch. Let go.</p>
        <div className="grid grid-cols-2 gap-x-5 gap-y-1 sm:grid-cols-1">
          <Slider id="firm" label="Firmness" value={firm} onChange={(v) => { setFirm(v); api()?.setFirmness(v) }} />
          <Slider id="damp" label="Internal damping" value={damp} onChange={(v) => { setDamp(v); api()?.setDamping(v) }} />
        </div>

        <div className="mt-3 grid grid-cols-3 gap-2">
          <button type="button" onClick={() => api()?.nudge()} className="min-h-11 rounded-full bg-[#e8742a] text-[13px] font-medium text-white shadow-sm transition active:scale-95 hover:bg-[#d96a22]">
            Give it a nudge
          </button>
          <button
            type="button"
            onClick={() => { api()?.reset(); setPaused(false); api()?.setPaused(false) }}
            className="min-h-11 rounded-full border border-[#3a2a1a]/20 text-[13px] font-medium text-[#3a2a1a] transition active:scale-95 hover:bg-[#3a2a1a]/5"
          >
            Reset
          </button>
          <button
            type="button"
            aria-pressed={paused}
            onClick={() => { setPaused(!paused); api()?.setPaused(!paused) }}
            className="min-h-11 rounded-full border border-[#3a2a1a]/20 text-[13px] font-medium text-[#3a2a1a] transition active:scale-95 hover:bg-[#3a2a1a]/5"
          >
            {paused ? 'Resume' : 'Pause'}
          </button>
        </div>

        <div className="mt-3 flex gap-4 sm:flex-col sm:gap-0">
          <Toggle label="Show mesh" on={mesh} onChange={(v) => { setMesh(v); api()?.setMesh(v) }} />
          <Toggle label="¼ speed" on={slow} onChange={(v) => { setSlow(v); api()?.setSlow(v) }} />
        </div>

        <div className="mt-3 grid grid-cols-3 gap-2" role="radiogroup" aria-label="Colour preset">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              role="radio"
              aria-checked={preset === p.id}
              onClick={() => { setPreset(p.id); api()?.setPreset(p.id) }}
              className={`flex min-h-11 flex-col items-center justify-center gap-1 rounded-2xl border px-1 py-1.5 text-[11px] leading-tight transition ${preset === p.id ? 'border-[#3a2a1a]/50 bg-white/70' : 'border-transparent hover:bg-white/50'}`}
            >
              <span className="h-4 w-4 rounded-full shadow-inner" style={{ background: p.color, boxShadow: 'inset 0 -2px 3px rgba(0,0,0,.2), inset 0 2px 3px rgba(255,255,255,.4)' }} />
              <span className="text-center text-[#3a2a1a]/80">{p.label}</span>
            </button>
          ))}
        </div>
      </aside>

      {error && (
        <div className="absolute inset-0 z-10 flex items-center justify-center bg-[#f6eedd] p-8">
          <div className="max-w-md text-center">
            <h2 className="font-serif-display text-5xl italic text-[#3a2a1a]">WebGPU is unavailable.</h2>
            <p className="mt-4 text-[15px] leading-relaxed text-[#3a2a1a]/70">
              Citrus Jelly renders its soft-body slice with WebGPU and WGSL shaders. Try a recent version of Chrome, Edge or Safari, or enable WebGPU in your browser settings, then reload.
            </p>
            <p className="mt-4 text-xs text-[#3a2a1a]/45">{error}</p>
          </div>
        </div>
      )}
    </div>
  )
}
