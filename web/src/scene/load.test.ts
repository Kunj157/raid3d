import { describe, expect, it } from 'vitest'
import golden from './golden.json'
import { contactFrame, decode, type Meta } from './load'

describe('decode', () => {
  it('reads the same numbers as Python', async () => {
    const bytes = Uint8Array.from(atob(golden.file), (c) => c.charCodeAt(0))
    const raw = await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
    const { meta, positions, seen } = decode(raw)
    expect(meta.faces).toEqual(golden.faces)
    expect(positions.length).toBe(golden.positions.length)
    golden.positions.forEach((v, i) => expect(positions[i]).toBeCloseTo(v, 4))
    expect([...seen]).toEqual(golden.seen)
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
