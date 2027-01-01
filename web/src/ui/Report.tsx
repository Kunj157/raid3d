import { X } from 'lucide-react'
import type { Meta } from '../scene/load'

type Props = { meta: Meta; frame: number; onMoment: (frame: number) => void; onHold: () => void; onClose: () => void }

const metres = (v: number) => `${Math.abs(v).toFixed(1)} m`

/** What happened in the raid, in words and numbers. */
export function Report({ meta, frame, onMoment, onHold, onClose }: Props) {
  const { moments, lines, hold, players } = meta.analysis
  const now = moments.reduce((last, m, i) => (m.frame <= frame ? i : last), -1)
  return (
    <aside className="report" aria-labelledby="report-title">
      <div className="report-top">
        <h2 id="report-title">Raid report</h2>
        <button className="icon-button" onClick={onClose} aria-label="Close the report">
          <X size={18} strokeWidth={1.5} />
        </button>
      </div>

      <h3>What happened</h3>
      <ol className="moments">
        {moments.map((m, i) => (
          <li key={m.frame + m.kind}>
            <button onClick={() => onMoment(m.frame)} aria-current={i === now ? 'step' : undefined}>
              <time>{(m.frame / meta.fps).toFixed(1)} s</time>
              <span>{m.text}</span>
            </button>
          </li>
        ))}
      </ol>

      {lines && (
        <>
          <h3>How far the raider went in</h3>
          <Depth x={meta.court.x} deepest={meta.court.x[2] - lines.pastBaulk} />
          <p>
            {metres(lines.pastBaulk)} {lines.pastBaulk > 0 ? 'past' : 'before'} the baulk line, {metres(lines.pastBonus)}{' '}
            {lines.pastBonus > 0 ? 'past' : 'before'} the bonus line, with a foot on the floor
          </p>
        </>
      )}

      {hold && (
        <>
          <h3>The hold</h3>
          <dl>
            {hold.closing !== undefined && (
              <>
                <dt>Raider before the contact</dt>
                <dd>{hold.raiderSpeed?.toFixed(1)} m/s</dd>
                <dt>{players[hold.player].label} before the contact</dt>
                <dd>{hold.catcherSpeed?.toFixed(1)} m/s</dd>
              </>
            )}
            <dt>Height of the hold</dt>
            <dd>
              {hold.from.toFixed(1)} to {hold.to.toFixed(1)} m
            </dd>
          </dl>
          <button className="wide-button" onClick={onHold}>
            Show the hold on the body
          </button>
        </>
      )}

      <h3>Players</h3>
      <table>
        <thead>
          <tr>
            <th scope="col">Name</th>
            <th scope="col">Distance</th>
            <th scope="col">Top speed</th>
          </tr>
        </thead>
        <tbody>
          {players.map((p) => (
            <tr key={p.label}>
              <th scope="row">{p.label}</th>
              <td>{p.distance.toFixed(1)} m</td>
              <td>{p.topSpeed === null ? 'not sure' : `${p.topSpeed.toFixed(1)} m/s`}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        Estimates from one camera. Each player counts only while the replay shows them, and a speed only when the video shows the player clearly.
      </p>
    </aside>
  )
}

/** The half court from the mid line (left) to the end line (right), with the deepest foot of the raider. */
function Depth({ x, deepest }: { x: number[]; deepest: number }) {
  const at = (v: number) => `${(1 - v / x[3]) * 100}%`
  return (
    <div className="depth" aria-hidden="true">
      <i className="depth-run" style={{ width: at(deepest) }} />
      <i className="depth-foot" style={{ left: at(deepest) }} />
      {[
        [x[3], 'Mid'],
        [x[2], 'Baulk'],
        [x[1], 'Bonus'],
        [x[0], 'End'],
      ].map(([v, name]) => (
        <span key={name} style={{ left: at(v as number) }}>
          {name}
        </span>
      ))}
    </div>
  )
}
