// Track math shared by the 3D renderer, the 2D fallback, physics and AI.
//
// Each map has its own circuit: a closed Catmull-Rom spline through
// hand-placed control points, baked into arc-length samples. The
// exported `track` is the active circuit; `track.loadMap(map)` swaps
// its samples in place so every reader (road ribbon, fences, AI
// pathing, lap/checkpoint判定, ranking progress, respawn) follows the
// current map's shape. All three share the southern start straight so
// the grid column (s in [-125, +35]) stays gentle and flat.

import * as THREE from "three";

export const ROAD_HALF_WIDTH = 7;
export const TOTAL_LAPS = 3;

/** The three lobby-selectable maps, each with its own circuit shape.
    All three roughly doubled in size (lap ~920-1040m) with more bends:
    - classic: kidney/gourd loop with a pinched waist, flat, no
      obstacles. Tightest radius ~12m.
    - obstacle: S-bends and a proper hairpin (tightest ~11m) plus
      knockable barriers/cones/tire stacks (see props.ts) and ramps.
    - mountain: near-continuous switchbacks (tightest ~10.6m) on a
      rolling embankment; slope accelerates/brakes the car, AI
      adapts its pace to the grade.
    Radii are after bakeTrack's curvature-limited smoothing; the raw
    spline dips to ~6m on the mountain map, tighter than the road
    is wide, which folded the road collider into invisible walls. */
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
export function elevationAt(s: number, map: MapId, length = track.length): number {
  if (map !== "mountain") return 0;
  const L = length;
  const w = ((s % L) + L) % L;
  const env = smoothstep(35, 130, w) * (1 - smoothstep(L - 230, L - 130, w));
  if (env <= 0) return 0;
  // Three stacked wave frequencies: long climbs, medium rollers and a
  // short ripple, so the road is almost always rising or falling.
  // Peak ~18m, worst-case grade ~0.3.
  const hills =
    8 +
    5.2 * Math.sin((w / L) * Math.PI * 6 + 0.6) +
    3.4 * Math.sin((w / L) * Math.PI * 10 + 2.1) +
    1.7 * Math.sin((w / L) * Math.PI * 18 + 4.0);
  return env * Math.max(0.2, hills);
}

/** d(elevation)/ds along direction of travel (grade, ~tan of slope). */
export function slopeAt(s: number, map: MapId): number {
  if (map !== "mountain") return 0;
  const d = 2.5;
  return (elevationAt(s + d, map) - elevationAt(s - d, map)) / (2 * d);
}

/** Embankment cross-section shared by the visual skirt, the Rapier
    road collider and groundHeightAt, so what the driver sees is
    exactly what the wheels hit: flat shoulder past the road edge,
    then a skirt flaring out as it drops to the grass. */
export const EMBANKMENT_SHOULDER = 0.8;
export const EMBANKMENT_FLARE = 2.6;

/** Skirt flare for one side of a sample, clamped on the inside of a
    bend so the skirt base never crosses the centre of curvature.
    A cross-section reaching past that centre folds back over the
    road, and the folded triangles become an invisible wall across
    the driving surface (the mountain switchbacks' old bug: skirt
    stations at |lateral| 15 on bends of radius ~6-10m). */
export function embankmentFlare(
  sm: { turn: number },
  side: number,
): number {
  if (side * sm.turn <= 0) return EMBANKMENT_FLARE;
  const radius = 1 / Math.abs(sm.turn);
  const room = radius - 0.8 - (ROAD_HALF_WIDTH + EMBANKMENT_SHOULDER);
  return Math.min(EMBANKMENT_FLARE, Math.max(0.6, room));
}

/** Ground height for a car at (s, lateral): full road height across
    the road and shoulder, blending down the skirt to the grass. */
export function groundHeightAt(s: number, lateral: number, map: MapId): number {
  const elev = elevationAt(s, map);
  if (elev === 0) return 0;
  const off = Math.abs(lateral);
  const top = ROAD_HALF_WIDTH + EMBANKMENT_SHOULDER;
  if (off <= top) return elev;
  return elev * Math.max(0, 1 - (off - top) / EMBANKMENT_FLARE);
}

export interface Obstacle {
  /** Fraction of lap length; s is derived from the active circuit. */
  frac: number;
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

// Control points (x, z) per map, counter-clockwise seen from above.
// Start/finish sits on the southern straight near (0, -118) on all
// three; shapes diverge from the east rise onwards. Checked
// numerically after bakeTrack smoothing: lap classic ~925m /
// obstacle ~1035m / mountain ~917m, grid zone untouched (radius
// >= ~17m there), tightest bend classic ~12m / obstacle hairpin
// ~11m / mountain switchback ~10.6m, no self-crossings,
// parallel legs >= 37m apart (road is 14m wide).
const MAP_CONTROL_POINTS: Record<MapId, Array<[number, number]>> = {
  // Kidney/gourd: pinched waist on the east, indented west flank.
  classic: [
    [0, -118], [52, -114], [96, -104], [124, -78], [132, -40], [114, -8],
    [84, 2], [70, 28], [88, 56], [106, 92], [78, 128], [36, 148],
    [-4, 136], [-28, 154], [-68, 144], [-98, 114], [-86, 74], [-106, 42],
    [-94, 4], [-114, -32], [-102, -74], [-68, -104], [-34, -116],
  ],
  // S-bends + hairpin: east leg climbs, folds back south on the inner
  // leg, then S-curves across the north and wiggles down the west.
  obstacle: [
    [0, -118], [56, -114], [102, -100], [130, -70], [136, -28], [126, 14],
    [102, 34], [80, 26], [64, 4], [46, -2], [34, 18], [44, 48],
    [66, 66], [92, 72], [108, 96], [92, 124], [56, 140], [14, 132],
    [-24, 146], [-64, 136], [-96, 112], [-84, 76], [-104, 42], [-92, 4],
    [-110, -36], [-100, -78], [-66, -106], [-32, -116],
  ],
  // Near-continuous switchbacks on both flanks, hardly a straight.
  mountain: [
    [0, -118], [44, -112], [76, -117], [104, -100], [116, -74], [100, -50],
    [124, -30], [108, -2], [128, 28], [104, 52], [120, 82], [92, 112],
    [52, 104], [24, 128], [-14, 116], [-42, 138], [-80, 124], [-66, 90],
    [-94, 62], [-76, 30], [-98, -2], [-84, -36], [-98, -64], [-72, -100],
    [-38, -115],
  ],
};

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
  /** Signed curvature in rad/m: the centre of the bend sits at
      p + n / turn, so sign(turn) is the inside lateral direction. */
  turn: number;
}

const SAMPLE_COUNT = 900;

interface BakedTrack {
  samples: TrackSample[];
  length: number;
}

function bakeTrack(controlPoints: Array<[number, number]>): BakedTrack {
    const curve = new THREE.CatmullRomCurve3(
      controlPoints.map(([x, z]) => new THREE.Vector3(x, 0, z)),
      true,
      "centripetal",
    );
    const spaced = curve.getSpacedPoints(SAMPLE_COUNT);
    // getSpacedPoints returns SAMPLE_COUNT+1 points for a closed curve with
    // the last duplicating the first; drop the duplicate.
    spaced.pop();
    const n = spaced.length;
    const px = spaced.map((p) => p.x);
    const pz = spaced.map((p) => p.z);

    // Curvature-limited smoothing: the raw spline's tightest bends
    // (mountain switchbacks, radius ~6m) are tighter than the road
    // is wide, so the road ribbon and its collider fold over
    // themselves at the apex and cars hit invisible walls. Pull
    // samples toward their chord midpoint only where the local
    // radius is under ~13m; straights and gentle bends (including
    // the start grid) stay exactly where the spline put them.
    // Measured after: tightest radius ~10.6m mountain / ~10.9m
    // obstacle / ~12m classic, max displacement ~2m at apexes.
    const headings = new Float64Array(n);
    const weights = new Float64Array(n);
    const smoothWeights = new Float64Array(n);
    for (let iter = 0; iter < 120; iter++) {
      let length = 0;
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        length += Math.hypot(px[j]! - px[i]!, pz[j]! - pz[i]!);
        const prev = (i - 1 + n) % n;
        headings[i] = Math.atan2(pz[j]! - pz[prev]!, px[j]! - px[prev]!);
      }
      const window = (6 / n) * length;
      let anyTight = false;
      for (let i = 0; i < n; i++) {
        let dh = headings[(i + 3) % n]! - headings[(i - 3 + n) % n]!;
        while (dh > Math.PI) dh -= Math.PI * 2;
        while (dh < -Math.PI) dh += Math.PI * 2;
        const radius = Math.abs(dh) > 1e-9 ? window / Math.abs(dh) : Infinity;
        weights[i] = Math.max(0, Math.min(1, (13 - radius) / 13));
        if (weights[i]! > 0) anyTight = true;
      }
      if (!anyTight) break;
      for (let i = 0; i < n; i++) {
        let sum = 0;
        for (let d = -6; d <= 6; d++) sum += weights[(i + d + n) % n]!;
        smoothWeights[i] = sum / 13;
      }
      const ox = [...px];
      const oz = [...pz];
      for (let i = 0; i < n; i++) {
        const f = 0.35 * smoothWeights[i]!;
        if (f === 0) continue;
        const a = (i - 2 + n) % n;
        const b = (i + 2) % n;
        px[i] = ox[i]! + f * ((ox[a]! + ox[b]!) / 2 - ox[i]!);
        pz[i] = oz[i]! + f * ((oz[a]! + oz[b]!) / 2 - oz[i]!);
      }
    }

    let length = 0;
    const raw: Array<Omit<TrackSample, "s" | "curvature" | "turn">> = [];
    for (let i = 0; i < n; i++) {
      const next = (i + 1) % n;
      const prev = (i - 1 + n) % n;
      let tx = px[next]! - px[prev]!;
      let tz = pz[next]! - pz[prev]!;
      const tl = Math.hypot(tx, tz) || 1;
      tx /= tl;
      tz /= tl;
      raw.push({
        x: px[i]!,
        z: pz[i]!,
        tx,
        tz,
        nx: -tz,
        nz: tx,
        heading: Math.atan2(tz, tx),
      });
      length += Math.hypot(px[next]! - px[i]!, pz[next]! - pz[i]!);
    }
    const samples: TrackSample[] = [];
    for (let i = 0; i < n; i++) {
      const prev = raw[(i - 6 + n) % n]!;
      const next = raw[(i + 6) % n]!;
      let dh = next.heading - prev.heading;
      while (dh > Math.PI) dh -= Math.PI * 2;
      while (dh < -Math.PI) dh += Math.PI * 2;
      const prev3 = raw[(i - 3 + n) % n]!;
      const next3 = raw[(i + 3) % n]!;
      let dh3 = next3.heading - prev3.heading;
      while (dh3 > Math.PI) dh3 -= Math.PI * 2;
      while (dh3 < -Math.PI) dh3 += Math.PI * 2;
      samples.push({
        ...raw[i]!,
        s: (i / n) * length,
        curvature: Math.abs(dh),
        turn: dh3 / ((6 / n) * length),
      });
    }
    return { samples, length };
}

const BAKED_TRACKS: Record<MapId, BakedTrack> = {
  classic: bakeTrack(MAP_CONTROL_POINTS.classic),
  obstacle: bakeTrack(MAP_CONTROL_POINTS.obstacle),
  mountain: bakeTrack(MAP_CONTROL_POINTS.mountain),
};

/** Baked geometry of any map without switching the active circuit
    (map-picker thumbnails draw all three shapes). */
export function trackGeometryFor(map: MapId): BakedTrack {
  return BAKED_TRACKS[map];
}

function sampleAt(baked: BakedTrack, s: number): TrackSample {
  const { samples, length } = baked;
  const n = samples.length;
  const wrapped = ((s % length) + length) % length;
  const f = (wrapped / length) * n;
  const i = Math.floor(f) % n;
  const j = (i + 1) % n;
  const t = f - Math.floor(f);
  const a = samples[i]!;
  const b = samples[j]!;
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
    turn: a.turn + (b.turn - a.turn) * t,
  };
}

/** Sample of any map's circuit at arc length s (wraps). */
export function trackAtFor(map: MapId, s: number): TrackSample {
  return sampleAt(BAKED_TRACKS[map], s);
}

class Track {
  samples: TrackSample[] = BAKED_TRACKS.classic.samples;
  length: number = BAKED_TRACKS.classic.length;
  map: MapId = "classic";

  /** Switch the active circuit in place: samples/length swap to the
      map's baked shape and obstacle arc positions follow its length.
      Every module reading `track.*` sees the new shape immediately. */
  loadMap(map: MapId): void {
    this.map = map;
    const baked = BAKED_TRACKS[map];
    this.samples = baked.samples;
    this.length = baked.length;
    for (const o of OBSTACLES) o.s = o.frac * baked.length;
  }

  /** Sample at arc length s (wraps), interpolated. */
  at(s: number): TrackSample {
    return sampleAt({ samples: this.samples, length: this.length }, s);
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

/** Guardrails: one shared segment list drives the visual beams/posts
    (world.ts), the Rapier fixed colliders (rapier.ts) and the arcade
    clamp (engine.ts), so the rail the driver sees is exactly the rail
    the car hits on every backend.
    - mountain: both sides, full lap — the road rides an embankment up
      to ~18m and either edge is a fall.
    - classic / obstacle: the outside of corners only (the important
      sections where a car actually runs wide); straights stay open
      grass so the flat maps keep their run-off character. Runs are
      dilated past the bend and short gaps filled, and the ends flare
      outward so a rail end never presents a blunt wall to traffic.
    The beam centreline sits just past the cream edge line, on the
    flat shoulder (mountain shoulder top ends at |lateral| 7.8), so a
    car stopped against it still has all four wheels on the road. */
export const GUARDRAIL_LATERAL = ROAD_HALF_WIDTH + 0.55;
/** Beam thickness; colliders and the arcade clamp use the same value. */
export const GUARDRAIL_THICKNESS = 0.18;

export interface GuardrailSegment {
  /** +1 = left of travel, -1 = right. */
  side: 1 | -1;
  /** Segment index along the lap (colour alternation / run parity). */
  index: number;
  /** Endpoints along direction of travel; y is the road height there. */
  ax: number;
  ay: number;
  az: number;
  bx: number;
  by: number;
  bz: number;
}

interface GuardrailLayout {
  segments: GuardrailSegment[];
  step: number;
  /** Active flag per segment index, per side (arcade clamp lookup). */
  active: Record<string, boolean[]>;
}

const GUARDRAIL_CACHE = new Map<MapId, GuardrailLayout>();

function guardrailLayout(map: MapId): GuardrailLayout {
  const cached = GUARDRAIL_CACHE.get(map);
  if (cached) return cached;
  const baked = BAKED_TRACKS[map];
  const nSeg = Math.max(24, Math.round(baked.length / 3.4));
  const step = baked.length / nSeg;
  const segments: GuardrailSegment[] = [];
  const active: Record<string, boolean[]> = {};
  for (const side of [1, -1] as const) {
    const flags = new Array<boolean>(nSeg).fill(map === "mountain");
    if (map !== "mountain") {
      // Outside of a bend: the bend centre sits at p + n/turn, so the
      // inside lateral direction is sign(turn) and the outside — where
      // a car running wide ends up — is the opposite side. Radius
      // under ~55m counts as a corner worth guarding.
      for (let i = 0; i < nSeg; i++) {
        const sm = sampleAt(baked, (i + 0.5) * step);
        const s = sm.s;
        // Keep the grid / gantry straight clear.
        if (s < 45 || s > baked.length - 90) continue;
        if (Math.abs(sm.turn) > 1 / 55 && Math.sign(sm.turn) === -side) {
          flags[i] = true;
        }
      }
      // Dilate each run ~20m past the bend (entry/exit run-wide zone),
      // then fill short gaps so a flickering threshold never leaves a
      // car-sized hole mid-corner.
      const dilate = 6;
      const grown = flags.slice();
      for (let i = 0; i < nSeg; i++) {
        if (!flags[i]) continue;
        for (let k = -dilate; k <= dilate; k++) {
          grown[(((i + k) % nSeg) + nSeg) % nSeg] = true;
        }
      }
      for (let i = 0; i < nSeg; i++) flags[i] = grown[i]!;
      let gapStart = -1;
      for (let i = 0; i <= nSeg; i++) {
        const on = i < nSeg && flags[i % nSeg]!;
        if (!on && gapStart < 0) gapStart = i;
        if (on && gapStart >= 0) {
          if (i - gapStart <= 8) {
            for (let k = gapStart; k < i; k++) flags[k % nSeg] = true;
          }
          gapStart = -1;
        }
      }
      // Re-clear the grid straight after dilation/gap-fill.
      for (let i = 0; i < nSeg; i++) {
        const s = (i + 0.5) * step;
        if (s < 45 || s > baked.length - 90) flags[i] = false;
      }
    }
    active[String(side)] = flags;
    // Rail points at segment boundaries; a point where a run starts
    // or ends flares outward (flat maps) so the end deflects a car
    // back toward the road instead of spearing it.
    const points: Array<{ x: number; y: number; z: number }> = [];
    for (let i = 0; i < nSeg; i++) {
      const s = i * step;
      const sm = sampleAt(baked, s);
      const before = flags[(i - 1 + nSeg) % nSeg]!;
      const after = flags[i]!;
      const flare = before !== after ? 0.9 : 0;
      const lateral = side * (GUARDRAIL_LATERAL + flare);
      points.push({
        x: sm.x + sm.nx * lateral,
        y: elevationAt(s, map, baked.length),
        z: sm.z + sm.nz * lateral,
      });
    }
    for (let i = 0; i < nSeg; i++) {
      if (!flags[i]) continue;
      const a = points[i]!;
      const b = points[(i + 1) % nSeg]!;
      segments.push({
        side,
        index: i,
        ax: a.x,
        ay: a.y,
        az: a.z,
        bx: b.x,
        by: b.y,
        bz: b.z,
      });
    }
  }
  const layout = { segments, step, active };
  GUARDRAIL_CACHE.set(map, layout);
  return layout;
}

export function guardrailSegments(map: MapId): GuardrailSegment[] {
  return guardrailLayout(map).segments;
}

/** Is there a rail on `side` at arc length s? (Arcade clamp lookup;
    the Rapier backend collides with the segment cuboids directly.) */
export function guardrailActiveAt(map: MapId, s: number, side: number): boolean {
  const layout = guardrailLayout(map);
  const flags = layout.active[String(side > 0 ? 1 : -1)];
  if (!flags) return false;
  const length = BAKED_TRACKS[map].length;
  const wrapped = ((s % length) + length) % length;
  return flags[Math.floor(wrapped / layout.step) % flags.length] ?? false;
}

/** Obstacle-course layout: solids alternate sides leaving a clear gap,
    ramps sit on straighter stretches. Nothing near the grid/start. */
export const OBSTACLES: Obstacle[] = (() => {
  const L = BAKED_TRACKS.obstacle.length;
  const spec: Array<[number, number, Obstacle["kind"]]> = [
    [0.07, -3.4, "barrier"],
    [0.11, 3.2, "cone"],
    [0.15, 0.4, "tire"],
    [0.19, -2.8, "ramp"],
    [0.23, 3.6, "barrier"],
    [0.27, -3.8, "cone"],
    [0.31, 1.8, "barrier"],
    [0.35, -1.6, "tire"],
    [0.39, 3.0, "ramp"],
    [0.43, -3.4, "barrier"],
    [0.47, 3.8, "cone"],
    [0.51, -0.6, "barrier"],
    [0.55, 2.6, "tire"],
    [0.59, -3.0, "ramp"],
    [0.63, 3.4, "barrier"],
    [0.67, -3.6, "cone"],
    [0.71, 1.2, "tire"],
    [0.75, -2.4, "barrier"],
    [0.79, 3.4, "ramp"],
    [0.83, -3.8, "cone"],
    [0.87, 2.2, "barrier"],
    [0.91, -1.4, "tire"],
    [0.95, 3.2, "cone"],
  ];
  return spec.map(([frac, lateral, kind]) => ({
    frac,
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
