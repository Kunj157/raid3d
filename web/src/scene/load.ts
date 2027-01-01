// Reads the scene file that src/raid3d/scene.py writes.

export type Vec3 = [number, number, number]

export type Player = {
  name: string
  role: 'raider' | 'defender'
  scale: number
  present: number[]
  visible: number[]
  lift: number[]
}

export type Moment = { frame: number; kind: 'chain' | 'turn' | 'closed' | 'closing' | 'contact'; text: string }

/** What src/raid3d/analysis.py found. null: the video does not support a value. */
export type Analysis = {
  moments: Moment[]
  lines: { frame: number; pastBaulk: number; pastBonus: number } | null
  hold: {
    first: number
    player: number
    /** Raider vertices that the defender touches, for each frame from `first` on */
    vertices: number[][]
    from: number
    to: number
    closing?: number
    raiderSpeed?: number
    catcherSpeed?: number
  } | null
  players: { label: string; distance: number; topSpeed: number | null; seen: number }[]
  /** Raider, m/s */
  speed: (number | null)[]
  /** Metres of the mid line that the raider reaches first */
  wayHome: (number | null)[]
  wayHomeOf: number
  /** Where each player is after `lead` seconds at the present speed: player, frame, xy */
  ahead: [number, number][][]
  lead: number
}

export type Meta = {
  court: { name: string; x: number[]; y: number[] }
  fps: number
  first: number
  frames: number
  vertices: number
  faces: number[]
  players: Player[]
  analysis: Analysis
  gap: (number | null)[]
  gapPlayer: (number | null)[]
  /** The nearest points: on the raider, on the defender */
  gapEnds: ([Vec3, Vec3] | null)[]
  camera: { p: Vec3; R: number[]; f: number }[]
  videoSize: [number, number]
}

export type Raid = {
  meta: Meta
  /** Metres: player, frame, vertex, xyz */
  positions: Float32Array
  /** 0 to 255, how much of the time the video showed this vertex: player, frame, vertex */
  seen: Uint8Array
}

const MAGIC = 'RAID3D02'
const STEP = 0.001

export function decode(raw: ArrayBuffer): Raid {
  const text = new TextDecoder()
  if (text.decode(new Uint8Array(raw, 0, 8)) !== MAGIC) throw new Error('This is not a raid3d scene file')
  const headLength = new DataView(raw).getUint32(8, true)
  const meta = JSON.parse(text.decode(new Uint8Array(raw, 12, headLength))) as Meta
  const perFrame = meta.vertices * 3
  const count = meta.players.length * meta.frames * perFrame
  const parent = new Uint16Array(raw, 12 + headLength, meta.vertices)
  const start = 12 + headLength + meta.vertices * 2
  const low = new Uint8Array(raw, start, count)
  const high = new Uint8Array(raw, start + count, count)
  const positions = new Float32Array(count)
  // The sums wrap in 16 bits, like in Python.
  const sum = new Int16Array(perFrame)
  const move = new Int16Array(perFrame)
  for (let p = 0, i = 0; p < meta.players.length; p++) {
    sum.fill(0)
    for (let f = 0; f < meta.frames; f++) {
      for (let v = 0; v < perFrame; v++, i++) {
        const zigzag = low[i] | (high[i] << 8)
        const step = (zigzag >> 1) ^ -(zigzag & 1)
        // Each vertex moves like its parent plus a small step. Vertex 0 has no parent.
        move[v] = v < 3 ? step : step + move[parent[(v / 3) | 0] * 3 + (v % 3)]
        sum[v] += move[v]
        positions[i] = sum[v] * STEP
      }
    }
  }
  return { meta, positions, seen: new Uint8Array(raw, start + count * 2, count / 3) }
}

export async function loadRaid(url: string): Promise<Raid> {
  const answer = await fetch(url)
  if (!answer.ok) throw new Error(`The scene file did not load (${answer.status})`)
  let raw = await answer.arrayBuffer()
  const head = new Uint8Array(raw, 0, 2)
  if (head[0] === 0x1f && head[1] === 0x8b) {
    const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))
    raw = await new Response(stream).arrayBuffer()
  }
  return decode(raw)
}

/** The moment to stop and look around: the first contact, or else the smallest gap. */
export function contactFrame(meta: Meta, touch = 0.05): number {
  const first = meta.gap.findIndex((g) => g !== null && g <= touch)
  if (first >= 0) return first
  let best = 0
  meta.gap.forEach((g, i) => {
    if (g !== null && g < (meta.gap[best] ?? Infinity)) best = i
  })
  return best
}
