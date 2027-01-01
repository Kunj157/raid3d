import { type PointerEvent, useMemo, useRef } from 'react'
import type { Meta } from '../scene/load'

type Props = { meta: Meta; frame: number; contact: number; onSeek: (frame: number) => void }

const LIMIT = 2.5 // metres at the top of the curve

/** The scrub bar is the distance between the raider and the nearest defender. */
export function Timeline({ meta, frame, contact, onSeek }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const last = meta.frames - 1
  const { area, line } = useMemo(() => {
    const parts: string[] = []
    const fills: string[] = []
    let run: string[] = []
    let first = 0
    const close = (end: number) => {
      if (run.length > 1) {
        parts.push(`M${run.join('L')}`)
        fills.push(`M${first},100L${run.join('L')}L${end},100Z`)
      }
      run = []
    }
    meta.gap.forEach((g, i) => {
      if (g === null) return close(i - 1)
      if (!run.length) first = i
      run.push(`${i},${(100 - (Math.min(g, LIMIT) / LIMIT) * 92).toFixed(1)}`)
    })
    close(last)
    return { area: fills.join(''), line: parts.join('') }
  }, [meta, last])

  const seek = (e: PointerEvent) => {
    const r = box.current!.getBoundingClientRect()
    onSeek(Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1) * last)
  }
  const seconds = (f: number) => (f / meta.fps).toFixed(1)

  return (
    <div
      ref={box}
      className="timeline"
      role="slider"
      tabIndex={0}
      aria-label="Time in the raid"
      aria-valuemin={0}
      aria-valuemax={Number(seconds(last))}
      aria-valuenow={Number(seconds(frame))}
      aria-valuetext={`${seconds(frame)} seconds`}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId)
        seek(e)
      }}
      onPointerMove={(e) => e.buttons && seek(e)}
      onKeyDown={(e) => {
        const step = { ArrowLeft: -1, ArrowRight: 1, PageDown: -10, PageUp: 10, Home: -last, End: last }[e.key]
        if (step === undefined) return
        e.preventDefault()
        onSeek(Math.min(Math.max(Math.round(frame) + step, 0), last))
      }}
    >
      <svg viewBox={`0 0 ${last} 100`} preserveAspectRatio="none" aria-hidden="true">
        <path d={area} className="curve-area" />
        <path d={line} className="curve" />
      </svg>
      {meta.analysis.moments.map((m) => (
        <i key={m.frame + m.kind} className="moment" style={{ left: `${(m.frame / last) * 100}%` }} />
      ))}
      <i className="mark" style={{ left: `${(contact / last) * 100}%` }} />
      <i className="head" style={{ transform: `translateX(${(frame / last) * 100}cqw)` }} />
    </div>
  )
}
