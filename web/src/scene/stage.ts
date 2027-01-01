// Draws the court and the players with three.js. World: x, y on the floor, z up, metres.
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { contactFrame, type Raid } from './load'

export type View = 'video' | 'side' | 'top' | 'raider' | 'free'
export type Layers = { way: boolean; trail: boolean; hold: boolean; hidden: boolean }

const COLORS = { raider: '#f0b92d', defender: '#b8412f', mat: '#24508f', out: '#a84a42', tape: '#ece7dc', touch: '#c22f1c', hall: '#12110f' }
const MAX_PLAYERS = 8
const TRAIL_STEP = 14
const UP = new THREE.Vector3(0, 0, 1)
const ease = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2)

type Pose = { position: THREE.Vector3; target: THREE.Vector3; fov: number }

export class Stage {
  frame = 0
  view: View = 'video'
  onFreeView: () => void = () => {}
  private renderer: THREE.WebGLRenderer
  private scene = new THREE.Scene()
  private camera = new THREE.PerspectiveCamera(40, 1, 0.05, 80)
  private controls: OrbitControls
  private bodies: { mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>; contact: THREE.Mesh }[] = []
  private trail = new THREE.Group()
  private gapLine: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>
  private showHidden = { value: 0 }
  private showHold = { value: 0 }
  private space = {
    on: { value: 0 },
    raider: { value: new THREE.Vector3() }, // z is 1 when the raider is there
    others: { value: Array.from({ length: MAX_PLAYERS }, () => new THREE.Vector3()) },
  }
  private move: { from: Pose; to: () => Pose; start: number; ms: number } | null = null
  private orbit: { start: number; ms: number; done: () => void } | null = null
  private centres: Float32Array // player, frame, xyz
  private reduced = matchMedia('(prefers-reduced-motion: reduce)').matches

  constructor(
    private host: HTMLElement,
    private raid: Raid,
  ) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
    this.renderer.shadowMap.enabled = true
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping
    this.renderer.toneMappingExposure = 1.15
    host.append(this.renderer.domElement)
    this.camera.up.copy(UP)
    this.scene.background = new THREE.Color(COLORS.hall)
    this.scene.fog = new THREE.Fog(COLORS.hall, 14, 34)

    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.enableDamping = true
    this.controls.maxPolarAngle = Math.PI / 2 - 0.02
    this.controls.minDistance = 1
    this.controls.maxDistance = 22
    this.controls.addEventListener('start', () => {
      this.move = null
      this.stopOrbit()
      if (this.view !== 'free') {
        this.view = 'free'
        this.onFreeView()
      }
    })

    this.centres = this.findCentres()
    this.addLight()
    this.addCourt()
    this.addBodies()
    this.gapLine = new THREE.Line(
      new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3)),
      new THREE.LineBasicMaterial({ color: COLORS.tape, transparent: true, depthTest: false }),
    )
    this.gapLine.frustumCulled = false
    this.scene.add(this.trail, this.gapLine)
    this.resize()
    this.setFrame(0)
    this.apply(this.poseOf('video'))
  }

  private findCentres() {
    const { meta, positions } = this.raid
    const out = new Float32Array(meta.players.length * meta.frames * 3)
    for (let i = 0; i < out.length / 3; i++) {
      for (let v = 0; v < meta.vertices; v++)
        for (let a = 0; a < 3; a++) out[i * 3 + a] += positions[(i * meta.vertices + v) * 3 + a] / meta.vertices
    }
    return out
  }

  private addLight() {
    const { x, y } = this.raid.meta.court
    this.scene.add(new THREE.HemisphereLight('#fff4e0', '#3a2a22', 1.1))
    const key = new THREE.DirectionalLight('#fff1da', 2.6)
    key.position.set(x[3] * 0.2, -2, 9)
    key.target.position.set(x[3] * 0.6, y[3] / 2, 0)
    key.castShadow = true
    key.shadow.mapSize.set(2048, 2048)
    key.shadow.bias = -0.0004
    key.shadow.normalBias = 0.02
    Object.assign(key.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 1, far: 24 })
    const rim = new THREE.DirectionalLight('#b9cdf2', 1.4)
    rim.position.set(x[3] + 5, y[3] + 6, 5)
    rim.target.position.copy(key.target.position)
    this.scene.add(key, key.target, rim, rim.target)
  }

  private addCourt() {
    const { x, y } = this.raid.meta.court
    const length = x[3] * 2 // the other half is the mirror image of this half
    const size = [length + 30, y[3] + 30]
    const material = new THREE.MeshStandardMaterial({ roughness: 0.92 })
    material.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, {
        uSpaceOn: this.space.on,
        uRaider: this.space.raider,
        uOthers: this.space.others,
        uCourt: { value: new THREE.Vector2(length, y[3]) },
        uMat: { value: new THREE.Color(COLORS.mat) },
        uOut: { value: new THREE.Color(COLORS.out) },
        uTape: { value: new THREE.Color(COLORS.tape) },
        uSpace: { value: new THREE.Color(COLORS.raider) },
        uX: { value: x },
        uY: { value: y },
      })
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec2 vFloor;')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nvFloor = (modelMatrix * vec4(position, 1.0)).xy;')
      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec2 vFloor;
          uniform float uSpaceOn; uniform vec3 uRaider; uniform vec3 uOthers[${MAX_PLAYERS}];
          uniform vec2 uCourt; uniform vec3 uMat, uOut, uTape, uSpace; uniform float uX[4]; uniform float uY[4];
          float tape(float d, float inside) { // 5 cm wide, smooth at every distance
            float w = fwidth(d);
            return inside * (1.0 - smoothstep(0.025 - w * 0.5, 0.025 + w, abs(d)));
          }`,
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          vec2 p = vFloor;
          float inX = step(-0.025, p.x) * step(p.x, uCourt.x + 0.025);
          float inY = step(-0.025, p.y) * step(p.y, uCourt.y + 0.025);
          float inPlay = step(uY[1], p.y) * step(p.y, uY[2]);
          float half_x = min(p.x, uCourt.x - p.x); // mirror
          float open = 0.0;
          vec3 floorColor = mix(uOut, uMat, inX * inY);
          vec2 seam = abs(fract(p + 0.5) - 0.5); vec2 sw = fwidth(p);
          float joint = 1.0 - smoothstep(0.004, 0.004 + max(sw.x, sw.y), min(seam.x, seam.y));
          floorColor *= 1.0 - 0.10 * joint;
          if (uSpaceOn > 0.0 && uRaider.z > 0.5 && inX * inY > 0.5 && p.x <= uX[3]) {
            float own = distance(p, uRaider.xy), near = 1e3;
            for (int i = 0; i < ${MAX_PLAYERS}; i++) if (uOthers[i].z > 0.5) near = min(near, distance(p, uOthers[i].xy));
            float d = near - own;
            float inside = smoothstep(0.0, fwidth(d) * 1.5, d);
            floorColor = mix(floorColor, uSpace, inside * uSpaceOn * 0.5);
            open = inside * uSpaceOn;
          }
          float line = 0.0;
          for (int i = 0; i < 4; i++) line = max(line, tape(half_x - uX[i], (i == 1 || i == 2) ? inPlay : inY));
          for (int i = 0; i < 4; i++) line = max(line, tape(p.y - uY[i], inX));
          diffuseColor.rgb = mix(floorColor, uTape, line);
          // The open part of the mid line: 16 cm wide
          float home = (1.0 - smoothstep(0.08, 0.08 + fwidth(p.x), abs(p.x - uX[3] + 0.08))) * inPlay * open;
          diffuseColor.rgb = mix(diffuseColor.rgb, uSpace * 1.25, home);`,
        )
    }
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(size[0], size[1]), material)
    floor.position.set(length / 2, y[3] / 2, 0)
    floor.receiveShadow = true
    this.scene.add(floor)
  }

  private bodyMaterial(color: string) {
    const material = new THREE.MeshStandardMaterial({ color, roughness: 0.62, side: THREE.DoubleSide })
    material.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, { uShowHidden: this.showHidden, uShowHold: this.showHold, uTouch: { value: new THREE.Color(COLORS.touch) } })
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nattribute float seen; attribute float touch; varying float vSeen; varying float vTouch;')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nvSeen = seen; vTouch = touch;')
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', '#include <common>\nvarying float vSeen; varying float vTouch; uniform float uShowHidden; uniform float uShowHold; uniform vec3 uTouch;')
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          diffuseColor.rgb = mix(diffuseColor.rgb, uTouch, uShowHold * smoothstep(0.0, 0.7, vTouch));
          if (uShowHidden > 0.5 && vSeen < 0.5) { // parts that the video did not show: open lines
            if (mod(gl_FragCoord.x + gl_FragCoord.y, 7.0) > 2.5) discard;
            diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.92, 0.9, 0.86), 0.55);
          }`,
        )
    }
    return material
  }

  private addBodies() {
    const { meta } = this.raid
    for (const player of meta.players) {
      const geometry = new THREE.BufferGeometry()
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(meta.vertices * 3), 3).setUsage(THREE.DynamicDrawUsage))
      geometry.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(meta.vertices * 3), 3).setUsage(THREE.DynamicDrawUsage))
      geometry.setAttribute('seen', new THREE.BufferAttribute(new Uint8Array(meta.vertices), 1, true).setUsage(THREE.DynamicDrawUsage))
      geometry.setAttribute('touch', new THREE.BufferAttribute(new Float32Array(meta.vertices), 1).setUsage(THREE.DynamicDrawUsage))
      geometry.setIndex(meta.faces)
      const mesh = new THREE.Mesh(geometry, this.bodyMaterial(COLORS[player.role]))
      mesh.castShadow = mesh.receiveShadow = true
      mesh.frustumCulled = false
      // A soft dark spot under the feet, because one shadow map is too coarse for contact.
      const contact = new THREE.Mesh(
        new THREE.CircleGeometry(0.45, 32),
        new THREE.ShaderMaterial({
          transparent: true,
          depthWrite: false,
          vertexShader: 'varying vec2 vP; void main() { vP = position.xy / 0.45; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
          fragmentShader: 'varying vec2 vP; void main() { gl_FragColor = vec4(0.03, 0.03, 0.05, 0.42 * pow(max(1.0 - length(vP), 0.0), 1.5)); }',
        }),
      )
      this.scene.add(mesh, contact)
      this.bodies.push({ mesh, contact })
    }
  }

  setLayers(layers: Layers) {
    this.space.on.value = layers.way ? 1 : 0
    this.showHold.value = layers.hold ? 1 : 0
    this.showHidden.value = layers.hidden ? 1 : 0
    this.trail.visible = layers.trail
    if (layers.trail && !this.trail.children.length) this.addTrail()
    this.updateTrail()
    this.updateHold()
  }

  /** Colours the places where the raider was held until now. The defender becomes clear, so that you see them. */
  private updateHold() {
    const { hold } = this.raid.meta.analysis
    if (!hold) return
    const past = this.frame >= hold.first
    const { material } = this.bodies[hold.player].mesh
    const clear = past && this.showHold.value > 0
    if (material.transparent !== clear) {
      material.transparent = clear
      material.opacity = clear ? 0.28 : 1
      material.depthWrite = !clear
      material.needsUpdate = true
    }
    if (!clear) return
    const touch = this.bodies[this.raiderIndex].mesh.geometry.getAttribute('touch') as THREE.BufferAttribute
    const values = touch.array as Float32Array
    values.fill(0)
    const until = Math.min(Math.floor(this.frame) - hold.first, hold.vertices.length - 1)
    for (let i = 0; i <= until; i++) for (const v of hold.vertices[i]) values[v] += 1 / hold.vertices.length
    touch.needsUpdate = true
  }

  private get raiderIndex() {
    return this.raid.meta.players.findIndex((q) => q.role === 'raider')
  }

  private addTrail() {
    const { meta, positions } = this.raid
    const p = meta.players.findIndex((q) => q.role === 'raider')
    const size = meta.vertices * 3
    for (let f = 0; f < meta.frames; f += TRAIL_STEP) {
      if (!meta.players[p].present[f]) continue
      const at = (p * meta.frames + f) * size
      const geometry = new THREE.BufferGeometry()
      geometry.setAttribute('position', new THREE.BufferAttribute(positions.slice(at, at + size), 3))
      geometry.setIndex(meta.faces)
      geometry.computeVertexNormals()
      const material = new THREE.MeshStandardMaterial({ color: COLORS.raider, transparent: true, opacity: 0.22, depthWrite: false })
      const mesh = new THREE.Mesh(geometry, material)
      mesh.userData.frame = f
      this.trail.add(mesh)
    }
  }

  private updateTrail() {
    for (const m of this.trail.children) m.visible = m.userData.frame < this.frame - 4
  }

  /** The frame can be between two video frames. Then the bodies are between the two poses. */
  setFrame(frame: number) {
    const { meta, positions, seen } = this.raid
    this.frame = Math.min(Math.max(frame, 0), meta.frames - 1)
    const a = Math.floor(this.frame)
    const b = Math.min(a + 1, meta.frames - 1)
    const size = meta.vertices * 3
    let slot = 0
    meta.players.forEach((player, p) => {
      const { mesh, contact } = this.bodies[p]
      const here = Boolean(player.present[a])
      mesh.visible = contact.visible = here
      if (!here) {
        if (player.role === 'raider') this.space.raider.value.z = 0
        return
      }
      const w = player.present[b] ? this.frame - a : 0
      const from = (p * meta.frames + a) * size
      const to = (p * meta.frames + b) * size
      const position = mesh.geometry.getAttribute('position') as THREE.BufferAttribute
      const target = position.array as Float32Array
      for (let i = 0; i < size; i++) target[i] = positions[from + i] * (1 - w) + positions[to + i] * w
      position.needsUpdate = true
      const visible = mesh.geometry.getAttribute('seen') as THREE.BufferAttribute
      ;(visible.array as Uint8Array).set(seen.subarray(from / 3, from / 3 + meta.vertices))
      visible.needsUpdate = true
      mesh.geometry.computeVertexNormals()
      const c = this.centre(p)
      contact.position.set(c.x, c.y, 0.004)
      // The floor shows who is first when everybody keeps their speed for a moment.
      const path = meta.analysis.ahead[p]
      const spot = player.role === 'raider' ? this.space.raider.value : this.space.others.value[slot++]
      spot.set(path[a][0] * (1 - w) + path[b][0] * w, path[a][1] * (1 - w) + path[b][1] * w, 1)
    })
    for (; slot < MAX_PLAYERS; slot++) this.space.others.value[slot].z = 0
    const { hold } = meta.analysis
    if (hold && a >= hold.first) this.space.raider.value.z = 0 // no way home any more
    this.updateTrail()
    this.updateHold()
    this.updateGap(a)
  }

  private updateGap(frame: number) {
    const { meta } = this.raid
    const ends = meta.gapEnds[frame]
    const gap = meta.gap[frame]
    this.gapLine.visible = ends !== null && gap !== null && gap > 0.05
    if (!ends) return
    const at = this.gapLine.geometry.getAttribute('position') as THREE.BufferAttribute
    // The ends are known for whole video frames. Between two frames they move with the bodies.
    ;[this.raiderIndex, meta.gapPlayer[frame]].forEach((p, i) => {
      const end = new THREE.Vector3(...ends[i])
      if (p !== null && meta.players[p].present[frame + 1]) end.add(this.centre(p)).sub(this.centre(p, frame))
      at.setXYZ(i, end.x, end.y, end.z)
    })
    at.needsUpdate = true
  }

  private centre(p: number, frame = this.frame) {
    const n = this.raid.meta.frames
    const a = Math.floor(frame)
    const b = Math.min(a + 1, n - 1)
    const w = frame - a
    const c = this.centres
    const [i, j] = [(p * n + a) * 3, (p * n + b) * 3]
    return new THREE.Vector3(c[i] * (1 - w) + c[j] * w, c[i + 1] * (1 - w) + c[j + 1] * w, c[i + 2] * (1 - w) + c[j + 2] * w)
  }

  private raiderCentre() {
    const p = this.raiderIndex
    const { present } = this.raid.meta.players[p]
    let f = this.frame
    while (f > 0 && !present[Math.floor(f)]) f = Math.floor(f) - 1
    return this.centre(p, f)
  }

  private get narrow() {
    return this.host.clientWidth < this.host.clientHeight
  }

  private poseOf(view: Exclude<View, 'free'>): Pose {
    const { meta } = this.raid
    const { x, y } = meta.court
    const raider = this.raiderCentre()
    if (view === 'video') {
      const cam = meta.camera[Math.floor(this.frame)]
      const position = new THREE.Vector3(...cam.p)
      // Look where the video camera looked, but turn towards the raider so that the tackle is in the picture.
      const direction = raider.clone().sub(position)
      const fov = this.narrow ? 38 : 26
      return { position, target: position.clone().addScaledVector(direction.normalize(), 7), fov }
    }
    if (view === 'side') {
      const back = this.narrow ? 9 : 5.6
      return { position: new THREE.Vector3(raider.x - back, raider.y - back * 0.35, 2.1), target: raider.clone().setZ(0.8), fov: 38 }
    }
    if (view === 'top') {
      return { position: new THREE.Vector3(x[3] / 2, y[3] / 2 - 0.02, this.narrow ? 22 : 16), target: new THREE.Vector3(x[3] / 2, y[3] / 2, 0), fov: 45 }
    }
    // From the head of the raider towards the middle of the defenders.
    const others = meta.players.flatMap((q, p) => (q.role === 'defender' && q.present[Math.floor(this.frame)] ? [this.centre(p)] : []))
    const middle = others.reduce((s, c) => s.add(c), new THREE.Vector3()).divideScalar(Math.max(others.length, 1))
    const away = raider.clone().sub(others.length ? middle : new THREE.Vector3(0, y[3] / 2, 0)).setZ(0)
    if (away.length() < 0.2) away.set(1, 0, 0)
    away.normalize()
    return { position: raider.clone().addScaledVector(away, 1.7).setZ(1.9), target: raider.clone().addScaledVector(away, -2).setZ(0.6), fov: 58 }
  }

  private apply(pose: Pose) {
    this.camera.position.copy(pose.position)
    this.controls.target.copy(pose.target)
    if (this.camera.fov !== pose.fov) {
      this.camera.fov = pose.fov
      this.camera.updateProjectionMatrix()
    }
  }

  setView(view: Exclude<View, 'free'>) {
    this.stopOrbit()
    this.view = view
    this.controls.maxPolarAngle = Math.PI / 2 - 0.02
    this.glide(() => this.poseOf(view), 900)
  }

  private glide(to: () => Pose, ms: number) {
    const from = { position: this.camera.position.clone(), target: this.controls.target.clone(), fov: this.camera.fov }
    this.move = { from, to, start: performance.now(), ms: this.reduced ? 0 : ms }
  }

  get contact() {
    return contactFrame(this.raid.meta)
  }

  /** Time stands still and the camera goes once around the players. */
  lookAround(done: () => void) {
    this.move = null
    this.view = 'free'
    if (this.reduced) return done()
    this.orbit = { start: performance.now(), ms: 7000, done }
    const ends = this.raid.meta.gapEnds[Math.floor(this.frame)]
    const target = ends ? new THREE.Vector3(ends[0][0], ends[0][1], 0.75) : this.raiderCentre().setZ(0.75)
    const offset = this.camera.position.clone().sub(target)
    const angle = Math.atan2(offset.y, offset.x)
    const from = { r: Math.hypot(offset.x, offset.y), z: this.camera.position.z, target: this.controls.target.clone(), fov: this.camera.fov }
    const r = this.narrow ? 6.5 : 4.6
    this.orbitStep = (t) => {
      const e = ease(t)
      const settle = ease(Math.min(t * 3, 1))
      const radius = from.r + (r - from.r) * settle
      const a = angle + e * Math.PI * 2
      this.apply({
        position: new THREE.Vector3(target.x + Math.cos(a) * radius, target.y + Math.sin(a) * radius, from.z + (1.6 + 0.8 * Math.sin(t * Math.PI) - from.z) * settle),
        target: from.target.clone().lerp(target, settle),
        fov: from.fov + (42 - from.fov) * settle,
      })
    }
  }
  private covered = { bottom: 0, right: 0 }
  private orbitStep: (t: number) => void = () => {}

  stopOrbit() {
    const orbit = this.orbit
    this.orbit = null
    orbit?.done()
  }

  /** covered: pixels that the panels hide. The scene moves to the middle of the free part. */
  resize(covered = this.covered) {
    this.covered = covered
    const { clientWidth: w, clientHeight: h } = this.host
    if (!w || !h) return
    this.renderer.setSize(w, h)
    this.camera.aspect = w / h
    this.camera.setViewOffset(w, h, covered.right / 2, covered.bottom / 2, w, h)
    this.camera.updateProjectionMatrix()
  }

  render(now: number) {
    if (this.orbit) {
      const t = Math.min((now - this.orbit.start) / this.orbit.ms, 1)
      this.orbitStep(Math.max(t, 0))
      if (t >= 1) this.stopOrbit()
    } else if (this.move) {
      const t = this.move.ms ? Math.min((now - this.move.start) / this.move.ms, 1) : 1
      const e = ease(Math.max(t, 0))
      const { from } = this.move
      const to = this.move.to()
      this.apply({
        position: from.position.clone().lerp(to.position, e),
        target: from.target.clone().lerp(to.target, e),
        fov: from.fov + (to.fov - from.fov) * e,
      })
      if (t >= 1) this.move = null
    } else if (this.view !== 'free') {
      this.apply(this.poseOf(this.view))
    }
    this.controls.update()
    this.renderer.render(this.scene, this.camera)
  }

  dispose() {
    this.controls.dispose()
    this.scene.traverse((o) => {
      if (o instanceof THREE.Mesh || o instanceof THREE.Line) {
        o.geometry.dispose()
        ;(o.material as THREE.Material).dispose()
      }
    })
    this.renderer.dispose()
    this.renderer.domElement.remove()
  }
}
