// Drift tire marks: black ribbons laid by the rear wheels while the
// car slides, fading out over a few seconds (QQ飞车 / 跑跑卡丁车
// style). One preallocated BufferGeometry ring buffer — segments are
// overwritten oldest-first, so a long drift never allocates and the
// whole trail is a single draw call. Self and remote cars share this
// one buffer: the drift flag rides the position sync (flags bit1),
// and each viewer lays the ribbons under the interpolated remote
// cars locally — no mark geometry ever crosses the network.

import * as THREE from "three";

// Sized for the whole room drifting at once: one car lays ~90
// segments/s (two wheels, one per 0.55m at speed) and marks live 7s,
// so 1000 only covered ~1.5 cars before the ring ate fresh marks.
const MAX_SEGMENTS = 3200;
const LIFE_MS = 7000;
const WIDTH = 0.36;
const START_ALPHA = 0.72;

interface MarkSegment {
  ax: number;
  az: number;
  bx: number;
  bz: number;
  birth: number;
}

export class TireMarks {
  private geometry = new THREE.BufferGeometry();
  private material = new THREE.MeshBasicMaterial({
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    // DoubleSide as belt-and-braces: the ribbon lies flat on the road
    // and is only ever seen from above, but a winding slip here once
    // culled every mark (front faces pointed down). One draw call,
    // so the extra fragments cost nothing.
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  });
  private mesh = new THREE.Mesh(this.geometry, this.material);
  private positions = new Float32Array(MAX_SEGMENTS * 4 * 3);
  private colors = new Float32Array(MAX_SEGMENTS * 4 * 4);
  private segments: MarkSegment[] = [];
  private head = 0;
  private anyAlive = false;

  constructor() {
    // Everything starts hidden below the world with zero alpha.
    for (let i = 0; i < MAX_SEGMENTS * 4; i++) {
      this.positions[i * 3 + 1] = -20;
    }
    const index = new Uint32Array(MAX_SEGMENTS * 6);
    for (let s = 0; s < MAX_SEGMENTS; s++) {
      const v = s * 4;
      // Winding must face UP (+Y): verts are [a+n, a-n, b+n, b-n]
      // with n the left normal of a→b, so (0,2,1)/(2,3,1) is CCW
      // seen from above. The reverse order faces down and the whole
      // trail is backface-culled — marks laid but never visible.
      index.set([v, v + 2, v + 1, v + 2, v + 3, v + 1], s * 6);
      this.segments.push({ ax: 0, az: 0, bx: 0, bz: 0, birth: -Infinity });
    }
    this.geometry.setIndex(new THREE.BufferAttribute(index, 1));
    this.geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(this.positions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    this.geometry.setAttribute(
      "color",
      new THREE.BufferAttribute(this.colors, 4).setUsage(THREE.DynamicDrawUsage),
    );
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;
  }

  /** (Re)attach to a scene — setupScene rebuilds the scene on
      renderer recovery, the trail data survives in this object. */
  attach(scene: THREE.Scene): void {
    scene.add(this.mesh);
  }

  clear(): void {
    for (const seg of this.segments) seg.birth = -Infinity;
    for (let i = 0; i < MAX_SEGMENTS * 4; i++) {
      this.positions[i * 3 + 1] = -20;
      this.colors[i * 4 + 3] = 0;
    }
    this.anyAlive = false;
    this.geometry.attributes.position!.needsUpdate = true;
    this.geometry.attributes.color!.needsUpdate = true;
  }

  /** Lay one ribbon segment from (ax,az) to (bx,bz) at height y. */
  addSegment(
    ax: number,
    az: number,
    bx: number,
    bz: number,
    y: number,
    now: number,
  ): void {
    const dx = bx - ax;
    const dz = bz - az;
    const len = Math.hypot(dx, dz);
    if (len < 0.05) return;
    const nx = (-dz / len) * (WIDTH / 2);
    const nz = (dx / len) * (WIDTH / 2);
    const s = this.head;
    this.head = (this.head + 1) % MAX_SEGMENTS;
    const seg = this.segments[s]!;
    seg.ax = ax;
    seg.az = az;
    seg.bx = bx;
    seg.bz = bz;
    seg.birth = now;
    const v = s * 4;
    const verts: Array<[number, number]> = [
      [ax + nx, az + nz],
      [ax - nx, az - nz],
      [bx + nx, bz + nz],
      [bx - nx, bz - nz],
    ];
    for (let i = 0; i < 4; i++) {
      const [vx, vz] = verts[i]!;
      this.positions[(v + i) * 3] = vx;
      this.positions[(v + i) * 3 + 1] = y;
      this.positions[(v + i) * 3 + 2] = vz;
      this.colors[(v + i) * 4] = 0.04;
      this.colors[(v + i) * 4 + 1] = 0.04;
      this.colors[(v + i) * 4 + 2] = 0.05;
      this.colors[(v + i) * 4 + 3] = START_ALPHA;
    }
    this.anyAlive = true;
    this.geometry.attributes.position!.needsUpdate = true;
    this.geometry.attributes.color!.needsUpdate = true;
  }

  /** Fade every live segment toward invisible; expired ones drop
      below the world so they vanish even if a backend ignored the
      vertex alpha. RGB also lightens as a fade proxy. */
  update(now: number): void {
    if (!this.anyAlive) return;
    let alive = false;
    for (let s = 0; s < MAX_SEGMENTS; s++) {
      const seg = this.segments[s]!;
      const age = now - seg.birth;
      if (age < 0 || age > LIFE_MS) {
        if (seg.birth !== -Infinity && age > LIFE_MS) {
          seg.birth = -Infinity;
          const v = s * 4;
          for (let i = 0; i < 4; i++) {
            this.positions[(v + i) * 3 + 1] = -20;
            this.colors[(v + i) * 4 + 3] = 0;
          }
        }
        continue;
      }
      alive = true;
      const k = age / LIFE_MS;
      const alpha = START_ALPHA * (1 - k) * (1 - k);
      const shade = 0.04 + 0.34 * k;
      const v = s * 4;
      for (let i = 0; i < 4; i++) {
        this.colors[(v + i) * 4] = shade;
        this.colors[(v + i) * 4 + 1] = shade;
        this.colors[(v + i) * 4 + 2] = shade + 0.01;
        this.colors[(v + i) * 4 + 3] = alpha;
      }
    }
    this.anyAlive = alive;
    this.geometry.attributes.position!.needsUpdate = true;
    this.geometry.attributes.color!.needsUpdate = true;
  }

  /** 2D fallback: stroke the same segments as fading dark lines. */
  draw2d(
    g: CanvasRenderingContext2D,
    toScreen: (x: number, z: number) => [number, number],
    scale: number,
    now: number,
  ): void {
    if (!this.anyAlive) return;
    g.lineCap = "round";
    g.lineWidth = Math.max(2, WIDTH * scale);
    for (const seg of this.segments) {
      const age = now - seg.birth;
      if (age < 0 || age > LIFE_MS) continue;
      const k = age / LIFE_MS;
      g.strokeStyle = `rgba(18,18,22,${(START_ALPHA * (1 - k) * (1 - k)).toFixed(3)})`;
      const [ax, ay] = toScreen(seg.ax, seg.az);
      const [bx, by] = toScreen(seg.bx, seg.bz);
      g.beginPath();
      g.moveTo(ax, ay);
      g.lineTo(bx, by);
      g.stroke();
    }
  }
}
