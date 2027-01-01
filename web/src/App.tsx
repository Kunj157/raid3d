import { ClipboardList, Info, Pause, Play, Rotate3d } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { contactFrame, loadRaid, type Raid } from './scene/load'
import { type Layers, Stage, type View } from './scene/stage'
import { About } from './ui/About'
import { Clip } from './ui/Clip'
import { Report } from './ui/Report'
import { Timeline } from './ui/Timeline'

const VIEWS: { id: Exclude<View, 'free'>; label: string }[] = [
  { id: 'video', label: 'Video' },
  { id: 'side', label: 'Side' },
  { id: 'raider', label: 'Raider' },
  { id: 'top', label: 'Top' },
]
const LAYERS: { id: keyof Layers; label: string }[] = [
  { id: 'way', label: 'Way home' },
  { id: 'trail', label: 'Raider path' },
  { id: 'hold', label: 'Hold' },
  { id: 'hidden', label: 'Hidden parts' },
]
const SPEEDS = [1, 0.5, 0.25]
const BESIDE = '(min-width: 1180px)' // the report has its own place next to the scene

export function App() {
  const [raid, setRaid] = useState<Raid | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    loadRaid('./raid.scene').then(setRaid, (e: Error) => setError(e.message))
  }, [])
  if (error) return <p className="status">{error}. Reload the page to try again.</p>
  if (!raid) return <p className="status">Loading the raid</p>
  return <Replay raid={raid} />
}

function Replay({ raid }: { raid: Raid }) {
  const { meta } = raid
  const host = useRef<HTMLDivElement>(null)
  const stage = useRef<Stage | null>(null)
  const panel = useRef<HTMLElement>(null)
  const about = useRef<HTMLDialogElement>(null)
  const [frame, setFrame] = useState(0)
  const [playing, setPlaying] = useState(() => !matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [speed, setSpeed] = useState(0.5)
  const [view, setView] = useState<View>('video')
  const [turning, setTurning] = useState(false)
  const [layers, setLayers] = useState<Layers>({ way: false, trail: false, hold: false, hidden: false })
  const [report, setReport] = useState(() => matchMedia(BESIDE).matches)
  const reportBox = useRef<HTMLDivElement>(null)
  const clock = useRef({ playing, speed, frame: 0 })
  clock.current.playing = playing && !turning
  clock.current.speed = speed
  const contact = contactFrame(meta)
  const { analysis } = meta

  useEffect(() => {
    const s = new Stage(host.current!, raid)
    stage.current = s
    if (import.meta.env.DEV) Object.assign(window, { stage: s })
    s.onFreeView = () => setView('free')
    let id = 0
    let before = performance.now()
    const tick = (now: number) => {
      const c = clock.current
      if (c.playing) {
        c.frame += (Math.min(Math.max(now - before, 0), 100) / 1000) * meta.fps * c.speed
        if (c.frame >= meta.frames - 1) c.frame = 0
        setFrame(c.frame)
      }
      before = now
      if (s.frame !== c.frame) s.setFrame(c.frame)
      s.render(now)
      id = requestAnimationFrame(tick)
    }
    id = requestAnimationFrame(tick)
    const watch = new ResizeObserver(() =>
      s.resize({ bottom: panel.current!.offsetHeight, right: matchMedia(BESIDE).matches ? reportBox.current!.offsetWidth : 0 }),
    )
    watch.observe(host.current!)
    watch.observe(panel.current!)
    watch.observe(reportBox.current!)
    return () => {
      cancelAnimationFrame(id)
      watch.disconnect()
      s.dispose()
    }
  }, [raid, meta])

  useEffect(() => stage.current?.setLayers(layers), [layers])

  const seek = useCallback((f: number) => {
    stage.current?.stopOrbit()
    clock.current.frame = f
    setFrame(f)
    setPlaying(false)
  }, [])
  const toggle = useCallback(() => {
    stage.current?.stopOrbit()
    setPlaying((p) => !p)
  }, [])
  const choose = (v: Exclude<View, 'free'>) => {
    stage.current?.setView(v)
    setView(v)
  }
  const lookAround = (at: number) => {
    seek(at)
    stage.current?.setFrame(at)
    setTurning(true)
    setView('free')
    stage.current?.lookAround(() => setTurning(false))
  }

  /** On a small screen the report covers the scene, so it closes before something happens there. */
  const closeOver = () => {
    if (!matchMedia(BESIDE).matches) setReport(false)
  }
  const showHold = () => {
    closeOver()
    setLayers((x) => ({ ...x, hold: true }))
    lookAround(analysis.hold!.first + analysis.hold!.vertices.length - 1)
  }
  const toggleLayer = (id: keyof Layers) => {
    // Before the contact there is no hold to see.
    if (id === 'hold' && !layers.hold && analysis.hold && frame < analysis.hold.first) return showHold()
    setLayers((x) => ({ ...x, [id]: !x[id] }))
  }

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.code === 'Escape' && !about.current?.open) return setReport(false)
      if (e.code !== 'Space' || about.current?.open || (e.target as HTMLElement).closest('button, a')) return
      e.preventDefault()
      toggle()
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  }, [toggle])

  const f = Math.floor(frame)
  const gap = meta.gap[f]
  const speedNow = analysis.speed[f]
  const way = analysis.wayHome[f]
  const defenders = meta.players.filter((p) => p.role === 'defender')
  const seen = defenders.filter((p) => p.present[f]).length
  const held = analysis.hold !== null && f >= analysis.hold.first

  return (
    <main className={report ? 'with-report' : undefined}>
      <div ref={host} className="stage" />
      <header>
        <div>
          <h1>raid3d</h1>
          <p>
            A kabaddi raid from one video<span>. Drag to turn it</span>
          </p>
        </div>
        <nav>
          <button className="text-button" aria-expanded={report} onClick={() => setReport((r) => !r)}>
            <ClipboardList size={16} strokeWidth={1.5} />
            Report
          </button>
          <button className="text-button" onClick={() => about.current?.showModal()}>
            <Info size={16} strokeWidth={1.5} />
            How it works
          </button>
        </nav>
      </header>

      <figure className="clip">
        <Clip src="./clip.webp" frame={frame} rows={Math.ceil(meta.frames / 8)} />
      </figure>

      <section ref={panel} className="panel" aria-label="Replay">
        <div className="figures">
          <p>
            <span>Nearest defender</span>
            <b>{gap === null ? 'not visible' : gap <= 0.05 ? 'contact' : `${gap.toFixed(2)} m`}</b>
          </p>
          <p>
            <span>Raider speed</span>
            <b>{speedNow === null ? 'not sure' : `${speedNow.toFixed(1)} m/s`}</b>
          </p>
          <p>
            <span>Way home{!held && `, ${seen} of ${defenders.length} defenders`}</span>
            <b>{held ? 'held' : way === null ? 'not visible' : `${way.toFixed(1)} of ${analysis.wayHomeOf} m`}</b>
          </p>
          <button className="turn" onClick={() => (turning ? stage.current?.stopOrbit() : lookAround(contact))} aria-pressed={turning}>
            <Rotate3d size={18} strokeWidth={1.5} />
            {turning ? 'Stop' : 'Look around the contact'}
          </button>
        </div>

        <div className="play">
          <button className="icon-button" onClick={toggle} aria-label={playing ? 'Pause' : 'Play'}>
            {playing ? <Pause size={18} strokeWidth={1.5} /> : <Play size={18} strokeWidth={1.5} />}
          </button>
          <Timeline meta={meta} frame={frame} contact={contact} onSeek={seek} />
          <button
            className="speed"
            onClick={() => setSpeed(SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length])}
            aria-label={`Speed ${speed}, change`}
          >
            {speed}x
          </button>
        </div>

        <div className="options">
          <div className="segments" role="group" aria-label="Camera">
            {VIEWS.map((v) => (
              <button key={v.id} aria-pressed={view === v.id} onClick={() => choose(v.id)}>
                {v.label}
              </button>
            ))}
          </div>
          <div className="layers" role="group" aria-label="Show">
            {LAYERS.map((l) => (
              <button key={l.id} aria-pressed={layers[l.id]} onClick={() => toggleLayer(l.id)}>
                {l.label}
              </button>
            ))}
          </div>
        </div>
      </section>
      <div ref={reportBox} className="report-box">
        {report && (
          <Report
            meta={meta}
            frame={frame}
            onMoment={(m) => {
              closeOver()
              seek(m)
            }}
            onHold={showHold}
            onClose={() => setReport(false)}
          />
        )}
      </div>
      <About dialog={about} />
    </main>
  )
}
