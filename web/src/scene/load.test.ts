import { describe, expect, it } from 'vitest'
import { contactFrame, decode, type Meta } from './load'

function file(meta: object, delta: number[], seen: number[]) {
  let head = JSON.stringify(meta)
  head += ' '.repeat((4 - (head.length % 4)) % 4)
  const raw = new ArrayBuffer(12 + head.length + delta.length * 2 + seen.length)
  new Uint8Array(raw).set(new TextEncoder().encode('RAID3D01'))
  new DataView(raw).setUint32(8, head.length, true)
  new Uint8Array(raw).set(new TextEncoder().encode(head), 12)
  new Int16Array(raw, 12 + head.length, delta.length).set(delta)
  new Uint8Array(raw, 12 + head.length + delta.length * 2).set(seen)
  return raw
}

describe('decode', () => {
  it('adds the steps of each frame and starts again for each player', () => {
    const raw = file({ players: [{}, {}], frames: 2, vertices: 1 }, [2000, 4000, 0, 200, 0, 2, -2000, 0, 0, 0, 0, 0], [255, 0, 9, 8])
    const { positions, seen } = decode(raw)
    const expected = [1, 2, 0, 1.1, 2, 0.001, -1, 0, 0, -1, 0, 0]
    expected.forEach((v, i) => expect(positions[i]).toBeCloseTo(v, 5))
    expect([...seen]).toEqual([255, 0, 9, 8])
  })

  it('handles steps that wrap in 16 bits', () => {
    const { positions } = decode(file({ players: [{}], frames: 2, vertices: 1 }, [30000, 0, 0, 65536 - 60000, 0, 0], [1, 1]))
    expect(positions[3]).toBeCloseTo(-15, 3)
  })

  it('refuses another file', () => {
    expect(() => decode(new ArrayBuffer(64))).toThrow('not a raid3d scene')
  })
})

describe('contactFrame', () => {
  it('takes the first contact, or the smallest gap', () => {
    expect(contactFrame({ gap: [null, 1, 0.04, 0] } as unknown as Meta)).toBe(2)
    expect(contactFrame({ gap: [null, 1, 0.3, 0.5] } as unknown as Meta)).toBe(2)
  })
})
