// Track math shared by the 3D renderer, the 2D fallback, physics and AI.
//
// The circuit is a closed Catmull-Rom spline through hand-placed control
// points (a kidney-shaped dirt loop). It is baked once into arc-length
// samples; everything else (road ribbon, fences, AI pathing, lap and
// checkpoint判定, ranking progress) reads from those samples.

import * as THREE from "three";

export const ROAD_HALF_WIDTH = 7;
export const TOTAL_LAPS = 3;

/** The three lobby-selectable maps. All share the same circuit spline
    (minimap, lap/checkpoint logic and AI route stay valid); they differ
    in elevation, obstacles and dressing:
    - classic: flat dirt loop, no obstacles.
    - obstacle: flat, but barriers/cones/tire stacks on the road are
      knockable rigid bodies (see props.ts) plus ramps that launch
      the car.
    - mountain: the road climbs and dives on an embankment, slope
      accelerates/brakes the car, AI adapts its pace to the grade. */
export type MapId = "classic" | "obstacle" | "mountain";

export const MAP_IDS: MapId[] = ["classic", "obstacle", "mountain"];

export function resolveMapId(value: unknown): MapId {
  return value === "obstacle" || value === "mountain" ? value : "classic";
}

function smoothstep(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/** Road surface height at arc length s. Mountain only; the start
    straight and the whole human/AI grid column (s in [-125, +35])
    stay flat so grid slots and the gantry never float. */
export function elevationAt(s: number, map: MapId): number {
  if (map !== "mountain") return 0;
  const L = track.length;
  const w = ((s % L) + L) % L;
  const env = smoothstep(35, 115, w) * (1 - smoothstep(L - 205, L - 125, w));
  if (env <= 0) return 0;
  const hills =
    7 +
    4.4 * Math.sin((w / L) * Math.PI * 4 + 0.6) +
    2.7 * Math.sin((w / L) * Math.PI * 6 + 2.1);
  return env * Math.max(0.2, hills);
}

/** d(elevation)/ds along direction of travel (grade, ~tan of slope). */
export function slopeAt(s: number, map: MapId): number {
  if (map !== "mountain") return 0;
  const d = 2.5;
  return (elevationAt(s + d, map) - elevationAt(s - d, map)) / (2 * d);
}

/** Ground height for a car at (s, lateral): full road height on the
    embankment, blending down to the grass plane off the side. */
export function groundHeightAt(s: number, lateral: number, map: MapId): number {
  const elev = elevationAt(s, map);
  if (elev === 0) return 0;
  const off = Math.abs(lateral);
  if (off <= ROAD_HALF_WIDTH + 1) return elev;
  return elev * Math.max(0, 1 - (off - ROAD_HALF_WIDTH - 1) / 7);
}

export interface Obstacle {
  /** Arc length along the circuit. */
  s: number;
  /** Lateral offset from centerline (left positive). */
  lateral: number;
  kind: "barrier" | "cone" | "tire" | "ramp";
  /** Collision radius for solid kinds; ramps trigger instead. */
  radius: number;
}



export const PALETTE = {
  sky: 0xbfe3f2,
  grass: 0x7ec850,
  grassDark: 0x63b03c,
  dirt: 0xc98d54,
  dirtDark: 0xb57a42,
  cream: 0xf5f1e6,
  wood: 0x9a6a44,
  woodDark: 0x7c5334,
  leaf: 0x3f9e4d,
  leafLight: 0x5cb85c,
  rock: 0x9aa3a8,
  cloud: 0xffffff,
  hill: 0x6db56a,
  hillFar: 0x8fc7a8,
  tireRed: 0xe8452c,
  signal: 0xffc93c,
};

export const CAR_COLORS = [
  "#e8452c", // red
  "#2c7be8", // blue
  "#ffc93c", // yellow
  "#37b24d", // green
  "#e84fd8", // pink
  "#7b4fe8", // purple
  "#ff8a3c", // orange
  "#22c3c3", // teal
];

export const AI_DRIVERS = [
  { name: "AI·阿强", color: "#2c7be8" },
  { name: "AI·小蓝", color: "#22c3c3" },
  { name: "AI·闪电", color: "#ffc93c" },
  { name: "AI·阿紫", color: "#7b4fe8" },
  { name: "AI·粉团", color: "#e84fd8" },
];

// Control points (x, z) of the loop, counter-clockwise seen from above.
// Start/finish sits on the southern straight near (0, -64).
const CONTROL_POINTS: Array<[number, number]> = [
  [0, -64],
  [38, -58],
  [62, -34],
  [66, -2],
  [52, 26],
  [58, 52],
  [34, 72],
  [2, 78],
  [-32, 70],
  [-54, 48],
  [-46, 20],
  [-64, -6],
  [-60, -38],
  [-34, -58],
];

export interface TrackSample {
  x: number;
  z: number;
  /** Unit tangent along direction of travel. */
  tx: number;
  tz: number;
  /** Unit normal pointing to the left of travel. */
  nx: number;
  nz: number;
  /** Arc length from the start line. */
  s: number;
  /** Heading angle (atan2 style, 0 = +x axis) of the tangent. */
  heading: number;
  curvature: number;
}

const SAMPLE_COUNT = 900;

class Track {
  readonly samples: TrackSample[] = [];
  readonly length: number;

  constructor() {
    const curve = new THREE.CatmullRomCurve3(
      CONTROL_POINTS.map(([x, z]) => new THREE.Vector3(x, 0, z)),
      true,
      "centripetal",
    );
    const points = curve.getSpacedPoints(SAMPLE_COUNT);
    // getSpacedPoints returns SAMPLE_COUNT+1 points for a closed curve with
    // the last duplicating the first; drop the duplicate.
    points.pop();
    const n = points.length;
    let length = 0;
    const raw: Array<Omit<TrackSample, "s" | "curvature">> = [];
    for (let i = 0; i < n; i++) {
      const p = points[i]!;
      const next = points[(i + 1) % n]!;
      const prev = points[(i - 1 + n) % n]!;
      let tx = next.x - prev.x;
      let tz = next.z - prev.z;
      const tl = Math.hypot(tx, tz) || 1;
      tx /= tl;
      tz /= tl;
      raw.push({
        x: p.x,
        z: p.z,
        tx,
        tz,
        nx: -tz,
        nz: tx,
        heading: Math.atan2(tz, tx),
      });
      length += Math.hypot(next.x - p.x, next.z - p.z);
    }
    this.length = length;
    for (let i = 0; i < n; i++) {
      const prev = raw[(i - 6 + n) % n]!;
      const next = raw[(i + 6) % n]!;
      let dh = next.heading - prev.heading;
      while (dh > Math.PI) dh -= Math.PI * 2;
      while (dh < -Math.PI) dh += Math.PI * 2;
      this.samples.push({
        ...raw[i]!,
        s: (i / n) * length,
        curvature: Math.abs(dh),
      });
    }
  }

  /** Sample at arc length s (wraps), interpolated. */
  at(s: number): TrackSample {
    const n = this.samples.length;
    const wrapped = ((s % this.length) + this.length) % this.length;
    const f = (wrapped / this.length) * n;
    const i = Math.floor(f) % n;
    const j = (i + 1) % n;
    const t = f - Math.floor(f);
    const a = this.samples[i]!;
    const b = this.samples[j]!;
    let dh = b.heading - a.heading;
    while (dh > Math.PI) dh -= Math.PI * 2;
    while (dh < -Math.PI) dh += Math.PI * 2;
    const heading = a.heading + dh * t;
    return {
      x: a.x + (b.x - a.x) * t,
      z: a.z + (b.z - a.z) * t,
      tx: Math.cos(heading),
      tz: Math.sin(heading),
      nx: -Math.sin(heading),
      nz: Math.cos(heading),
      s: wrapped,
      heading,
      curvature: a.curvature + (b.curvature - a.curvature) * t,
    };
  }

  /**
   * Nearest sample to (x, z), searching a window around `hintIndex` so a
   * car cutting across the infield cannot teleport its progress to the far
   * side of the loop. Pass hintIndex = -1 for a global search (respawn).
   */
  nearest(
    x: number,
    z: number,
    hintIndex: number,
  ): { index: number; sample: TrackSample; dist: number; lateral: number } {
    const n = this.samples.length;
    let best = 0;
    let bestD2 = Infinity;
    if (hintIndex < 0) {
      for (let i = 0; i < n; i++) {
        const sm = this.samples[i]!;
        const d2 = (sm.x - x) ** 2 + (sm.z - z) ** 2;
        if (d2 < bestD2) {
          bestD2 = d2;
          best = i;
        }
      }
    } else {
      const WINDOW = 70;
      for (let k = -WINDOW; k <= WINDOW; k++) {
        const i = (((hintIndex + k) % n) + n) % n;
        const sm = this.samples[i]!;
        const d2 = (sm.x - x) ** 2 + (sm.z - z) ** 2;
        if (d2 < bestD2) {
          bestD2 = d2;
          best = i;
        }
      }
    }
    const sample = this.samples[best]!;
    const lateral = (x - sample.x) * sample.nx + (z - sample.z) * sample.nz;
    return { index: best, sample, dist: Math.sqrt(bestD2), lateral };
  }

  /** Distance to the centerline, coarse (every 6th sample) — for scattering props. */
  coarseDist(x: number, z: number): number {
    let best = Infinity;
    for (let i = 0; i < this.samples.length; i += 6) {
      const sm = this.samples[i]!;
      const d = Math.hypot(sm.x - x, sm.z - z);
      if (d < best) best = d;
    }
    return best;
  }
}

export const track = new Track();

/** Obstacle-course layout: solids alternate sides leaving a clear gap,
    ramps sit on straighter stretches. Nothing near the grid/start. */
export const OBSTACLES: Obstacle[] = (() => {
  const L = track.length;
  const spec: Array<[number, number, Obstacle["kind"]]> = [
    [0.09, -3.4, "barrier"],
    [0.14, 3.2, "cone"],
    [0.19, 0.4, "tire"],
    [0.24, -2.8, "ramp"],
    [0.3, 3.6, "barrier"],
    [0.36, -3.8, "cone"],
    [0.41, 1.8, "barrier"],
    [0.47, -1.6, "tire"],
    [0.52, 3.0, "ramp"],
    [0.58, -3.4, "barrier"],
    [0.63, 3.8, "cone"],
    [0.68, -0.6, "barrier"],
    [0.74, 2.6, "tire"],
    [0.79, -3.0, "ramp"],
    [0.85, 3.4, "barrier"],
    [0.9, -3.6, "cone"],
    [0.94, 1.2, "tire"],
  ];
  return spec.map(([frac, lateral, kind]) => ({
    s: frac * L,
    lateral,
    kind,
    radius: kind === "barrier" ? 1.7 : kind === "tire" ? 1.15 : kind === "cone" ? 0.8 : 2.3,
  }));
})();

/** Deterministic RNG so every client scatters the same world. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function angleLerp(a: number, b: number, t: number): number {
  let d = b - a;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  return a + d * t;
}

export function formatMs(ms: number | null | undefined): string {
  if (ms == null || !Number.isFinite(ms)) return "--:--.-";
  const totalSec = ms / 1000;
  const m = Math.floor(totalSec / 60);
  const s = totalSec - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}
