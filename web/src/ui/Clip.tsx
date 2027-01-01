import { useEffect, useRef, useState } from 'react'

type Props = { src: string; frame: number; columns?: number; rows: number }

const [WIDTH, HEIGHT] = [480, 270]

/** The video as one sheet of pictures, so that it is always at the same frame as the 3D scene. */
export function Clip({ src, frame, columns = 8, rows }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [sheet, setSheet] = useState<HTMLImageElement | null>(null)
  useEffect(() => {
    const image = new Image()
    image.onload = () => setSheet(image)
    image.src = src
    return () => {
      image.onload = null
    }
  }, [src])
  const f = Math.floor(frame)
  useEffect(() => {
    if (!sheet) return
    const w = sheet.width / columns
    const h = sheet.height / rows
    canvas.current?.getContext('2d')?.drawImage(sheet, (f % columns) * w, Math.floor(f / columns) * h, w, h, 0, 0, WIDTH, HEIGHT)
  }, [sheet, f, columns, rows])
  return <canvas ref={canvas} width={WIDTH} height={HEIGHT} role="img" aria-label="The video at the same moment" />
}
