// Game engine: arcade car physics, AI pace cars, remote-player
// interpolation, race state (countdown / laps / checkpoints / finish),
// chase camera, synthesized audio, and a 2D top-down fallback renderer
// used when no GPU backend can be created after tiered retries.
//
// Rendering is WebGPU-first (Chrome is the primary target): three.js
// WebGPURenderer picks the WebGPU backend when the browser offers an
// adapter and falls back to its WebGL2 backend automatically when it
// does not. A mid-game device loss rebuilds on WebGL. Logical state
// (self / AI / remotes) is renderer-agnostic; three.js visuals are
// attached only when a GPU backend exists.

import * as THREE from "three";
import { WebGPURenderer } from "three/webgpu";
import {
  AI_DRIVERS,
  GUARDRAIL_LATERAL,
  GUARDRAIL_THICKNESS,
  OBSTACLES,
  ROAD_HALF_WIDTH,
  TOTAL_LAPS,
  angleLerp,
  elevationAt,
  groundHeightAt,
  guardrailActiveAt,
  guardrailSegments,
  mulberry32,
  slopeAt,
  track,
  type MapId,
} from "./track";

export type { MapId };
import { buildWorld, createCar, preloadCarModels, setMaxAnisotropy, type CarVisual, type World } from "./world";
import { modelCacheStats, type ModelCacheSource } from "./modelCache";
import { carById, carPhysics, resolveCarId, type CarId } from "./cars";
import { PropField, type PropCarInput } from "./props";
import { RapierPhysics } from "./rapier";
import { TireMarks } from "./tireMarks";

export interface InputState {
  up: boolean;
  down: boolean;
  left: boolean;
  right: boolean;
  /** Nitro (Ctrl / touch nitro button). */
  boost: boolean;
  /** Drift (Shift / touch drift button): break the rear loose. */
  drift: boolean;
}

export interface RemotePlayerState {
  playerId: string;
  nickname: string;
  color: string;
  car: string;
  x: number;
  y: number;
  z: number;
  heading: number;
  speed: number;
  lap: number;
  progress: number;
  racing: boolean;
  finished: boolean;
  finishMs: number | null;
  /** Nitro active — drives the exhaust flame on remote cars. */
  boosting: boolean;
  /** Drift engaged — lays black tire marks under remote cars. */
  drifting: boolean;
  hornAt: number;
  emoji: string;
  emojiAt: number;
}

export interface RacerRow {
  id: string;
  name: string;
  color: string;
  lap: number;
  progress: number;
  finished: boolean;
  finishMs: number | null;
  isSelf: boolean;
  isAI: boolean;
  /** World position + heading for the HUD minimap. */
  x: number;
  z: number;
  heading: number;
}

export interface HudState {
  mode: "loading" | "3d" | "2d";
  diagnostic: string;
  speedKmh: number;
  lap: number;
  totalLaps: number;
  raceMs: number | null;
  lastLapMs: number | null;
  bestLapMs: number | null;
  rank: number;
  racers: RacerRow[];
  humanCount: number;
  fps: number;
  drawCalls: number;
  triangles: number;
  phase: "idle" | "countdown" | "racing" | "finished";
  countdown: number | null;
  finishMs: number | null;
  wrongWay: boolean;
  offTrack: boolean;
  boosting: boolean;
  /** Engine output 0..1 for the bottom-right power gauge: throttle
      load blended with speed fraction, pinned to 1 while nitro fires,
      decaying to a coast value off-throttle. */
  power: number;
  /** Arcade drift engaged — HUD chip + tire marks. */
  drifting: boolean;
  /** Local pause (multiplayer: only this car stops; the room races on). */
  paused: boolean;
  /** Practice stats since freeDrive/startRace. */
  practiceMs: number;
  distanceM: number;
  topSpeedKmh: number;
  /** Mobile auto-throttle setting (full throttle without holding a
      button; brake overrides it). HUD shows it while driving. */
  autoThrottle: boolean;
  /** Estimated sync delay in ms: how far behind the newest snapshot
      remote cars render (adaptive interp buffer + half a snapshot
      interval). Null when no snapshot has arrived recently. */
  syncDelayMs: number | null;
  /** Current quality tier + what the renderer actually got (MSAA can be
      refused by the GPU, in which case msaa reports false). */
  quality: QualityTier;
  pixelRatio: number;
  msaa: boolean;
  shadowMap: number;
  /** GPU backend actually in use: WebGPU when Chrome offers an adapter,
      WebGL when it does not (or after a device-loss rebuild). Null in
      the 2D fallback / while loading. */
  backend: "webgpu" | "webgl" | null;
  /** Physics backend: Rapier WASM vehicle/rigid-body simulation, or
      the hand-written arcade physics while Rapier loads / if the WASM
      module fails (the Rapier package adds ~4.2MB raw to the bundle). */
  physics: "rapier" | "arcade";
  /** Simon GLB model-cache outcome: served from IndexedDB, downloaded
      (and cached), direct download because IndexedDB is unavailable,
      or still loading. Shown as a status chip. */
  modelCache: ModelCacheSource | "loading";
}

/** Render quality tiers. Antialiasing is a context-creation attribute, so
    crossing the 流畅 boundary rebuilds the renderer (scene/state kept);
    均衡↔精致 only changes pixel ratio + shadow map size.
    The old build capped phones at pixelRatio 1.5 with MSAA off whenever
    devicePixelRatio >= 2 — exactly the visible jaggies on flagship
    panels. 均衡 (1.75 + MSAA) is the default; the garage preview always
    renders at up to 2.0 so the car looks clean up close. */
export type QualityTier = "smooth" | "balanced" | "fine";

export interface QualitySpec {
  label: string;
  desc: string;
  pixelRatio: number;
  antialias: boolean;
  /** Shadow map size; 0 = blob shadows only. */
  shadowMap: number;
}

export const QUALITY_TIERS: Record<QualityTier, QualitySpec> = {
  smooth: { label: "流畅", desc: "1.25x · 无MSAA", pixelRatio: 1.25, antialias: false, shadowMap: 0 },
  balanced: { label: "均衡", desc: "1.75x · MSAA", pixelRatio: 1.75, antialias: true, shadowMap: 1024 },
  fine: { label: "精致", desc: "2x · MSAA · 高清阴影", pixelRatio: 2, antialias: true, shadowMap: 2048 },
};

export const QUALITY_ORDER: QualityTier[] = ["smooth", "balanced", "fine"];

/** A renderer that finished async initialization, with the backend it
    actually got (WebGPU, or WebGL when the browser has no adapter). */
interface MadeRenderer {
  renderer: WebGPURenderer;
  canvas: HTMLCanvasElement;
  msaa: boolean;
  backend: "webgpu" | "webgl";
}

function loadQuality(): QualityTier {
  try {
    const saved = localStorage.getItem("race-quality");
    if (saved === "smooth" || saved === "balanced" || saved === "fine") return saved;
  } catch {
    // storage unavailable; default tier applies
  }
  return "balanced";
}

/** A human-vs-human contact the local solver just predicted, reported
    to the sync server over the reliable WS channel. The server
    re-derives the impulse from these inputs (validating the pair
    against its own room state) and broadcasts one authoritative
    impulse to the whole room; every client then corrects its local
    prediction to that exact impulse, so both drivers end up with the
    identical velocity change instead of two divergent local solves.
    Normal points from the reporter toward the other car; va is the
    reporter's true velocity, vb the other car as seen locally. */
export interface HitReport {
  otherId: string;
  nx: number;
  nz: number;
  vax: number;
  vaz: number;
  vbx: number;
  vbz: number;
  penetration: number;
}

/** The server's authoritative impulse for a human pair, canonical
    order a/b by player id: car a receives (-dvx,-dvz) + yawA, car b
    receives (+dvx,+dvz) + yawB. Broadcast to the whole room over WS
    (reliable, ordered) — never over the WT datagram channel, which
    stays 60Hz positions only and may drop packets. */
export interface AuthoritativeHit {
  /** Server hit sequence; duplicates / replays are ignored. */
  seq: number;
  aId: string;
  bId: string;
  dvx: number;
  dvz: number;
  yawA: number;
  yawB: number;
  strength: number;
}

export interface GameCallbacks {
  onHud: (hud: HudState) => void;
  onToast: (text: string) => void;
  /** Human-human contact predicted locally; the caller forwards it
      to the sync server (RaceNet.sendHit). Absent in local mode. */
  onHitReport?: (report: HitReport) => void;
}

interface AiCar {
  name: string;
  color: string;
  carId: CarId;
  visual: CarVisual | null;
  s: number;
  startS: number;
  lateral: number;
  baseSpeed: number;
  phase: number;
  active: boolean;
  finished: boolean;
  finishMs: number | null;
  x: number;
  z: number;
  y: number;
  heading: number;
  speed: number;
  wheelSpin: number;
  bubbleUntil: number;
  /** AI nitro surge on straights — drives its exhaust flame. */
  boosting: boolean;
  /** Lateral velocity from collisions, decays back to the racing line. */
  latVel: number;
  /** Visual yaw kick from collision torque, decays to zero. */
  yawOffset: number;
  /** performance.now() until which a solid hit leaves this car
      staggered: slower target pace, gentler speed recovery, slower
      drift back to the racing line — a hit visibly costs it time
      instead of being shrugged off in a few frames. */
  staggerUntil: number;
}

/** One timestamped snapshot of a remote car, kept for interpolation.
    `t` is the local performance.now() receipt time of the snapshot that
    carried it — the render clock and the buffer share one time base, so
    no server-clock offset estimation is needed. */
interface RemoteSnapshot {
  t: number;
  x: number;
  y: number;
  z: number;
  heading: number;
  speed: number;
  /** Drift flag as of this snapshot, so tire marks start/stop in
      step with the interpolated (delayed) rendered position instead
      of the newest state, which runs interpDelayMs ahead of it. */
  drifting: boolean;
}

interface RemoteCar {
  state: RemotePlayerState;
  visual: CarVisual | null;
  /** Car model the visual was built for; rebuilt only when this changes. */
  visualCarId: string;
  /** Paint currently on the visual; updated in place via setColor. */
  visualColor: string;
  /** Name-plate contents last drawn, so 60Hz snapshots don't redraw it
      (compared field-wise; no template string built per snapshot). */
  plateName: string;
  plateColor: string;
  /** Last raw car id from the wire + its resolved form, so the
      resolveCarId lookup only runs when the id actually changes. */
  rawCarId: string;
  resolvedCarId: CarId;
  /** Timestamped snapshots, oldest first, for interpolated rendering. */
  buffer: RemoteSnapshot[];
  x: number;
  y: number;
  z: number;
  heading: number;
  lastHornAt: number;
  lastEmojiAt: number;
  bubbleUntil: number;
  wheelSpin: number;
  /** Local collision offset from the synced position: a remote car we
      hit visibly gets pushed, then springs back to its synced path
      (its own client simulates the same hit from its side). */
  offsetX: number;
  offsetZ: number;
  offsetVelX: number;
  offsetVelZ: number;
  yawOffset: number;
  /** Last rear-wheel positions where this car's tire marks were
      laid; null breaks the ribbon (drift released / teleported). */
  markLast: Array<{ x: number; z: number } | null>;
}

/** Remote cars render behind the newest snapshot so there is almost
    always a pair of snapshots to interpolate between. The delay adapts
    between these bounds from measured snapshot interval + jitter: a
    clean 60Hz stream needs only the floor, a jittery one (or the 50Hz
    WS fallback under load) earns a deeper buffer instead of stalling
    into extrapolation every few frames. */
const INTERP_DELAY_MIN_MS = 50;
const INTERP_DELAY_MAX_MS = 100;
/** When snapshots stall, extrapolate along the last velocity for at most
    this long (in render time), then hold and let the smoothing converge. */
const MAX_EXTRAPOLATE_MS = 150;

/** Human-hit sync: one predicted/reported impulse per pair per
    window (the server dedupes with the same window, first report
    wins), and only solid hits are reported — light taps stay local. */
const HIT_COOLDOWN_MS = 280;
const HIT_REPORT_MIN = 0.55;
/** A prediction older than this no longer matches an authoritative
    broadcast (the correction would double-count a stale local hit). */
const HIT_PREDICTION_TTL_MS = 900;

/** Canonical order for a human pair: numeric ids ascending (the sync
    server issues numeric ids), string order as fallback. Both
    clients and the server derive the same a/b from the same pair. */
function canonicalPair(id1: string, id2: string): [string, string] {
  const n1 = Number(id1);
  const n2 = Number(id2);
  if (Number.isFinite(n1) && Number.isFinite(n2)) {
    return n1 <= n2 ? [id1, id2] : [id2, id1];
  }
  return id1 <= id2 ? [id1, id2] : [id2, id1];
}

const GRID_S = -8; // front human grid slot, metres before the start line
// Grid sides: human players line up on the right of the road, AI cars in
// a single column on the left — the two groups never share a slot row.
const HUMAN_GRID_LATERAL = 2.8;
const AI_GRID_LATERAL = -4.3;
// Human slots form one column behind the front slot, each a car length
// plus clear space behind the previous (car ~4.5m), so no two humans
// ever spawn stacked on the same point. Slot index comes from the
// player's position in the room roster sorted by player id — every
// client computes the same assignment from the same roster, and a
// mid-race joiner lands on the first slot after the existing players.
const GRID_GAP = 7.5;
const MAX_GRID_SLOT = 15; // room cap is 16 players
/** Finish distance from the grid; per-map circuit lengths differ. */
function raceDistance(): number {
  return -GRID_S + TOTAL_LAPS * track.length;
}

export class Game {
  private container: HTMLElement;
  private cb: GameCallbacks;
  private mode: "loading" | "3d" | "2d" = "loading";
  private diagnostic = "";
  private disposed = false;
  private raf = 0;
  private lastFrameAt = performance.now();
  private hudAt = 0;
  private fpsEma = 60;
  private quality: QualityTier = loadQuality();
  private msaaOn = false;
  private shadowMapOn = false;
  private fpsGraceUntil = 0;
  private lowFpsSince = 0;

  // three.js (WebGPU-first; backend reports what actually initialized)
  private renderer: WebGPURenderer | null = null;
  private backend: "webgpu" | "webgl" | null = null;
  /** Sticky after a WebGPU device loss: rebuilds stay on WebGL. */
  private forceWebGL = false;
  /** Monotonic token so overlapping async renderer rebuilds (quality
      switch vs device loss) resolve latest-wins. */
  private rendererSwapSeq = 0;
  private rendererRebuilding = false;
  private scene: THREE.Scene | null = null;
  private camera: THREE.PerspectiveCamera | null = null;
  private world: World | null = null;
  /** Knockable obstacle props: local-only physics, never synced. */
  private props = new PropField();
  /** Rapier WASM physics, null until loaded (or forever if the WASM
      module fails — then the arcade stepSelf/props/collide path runs
      exactly as before). */
  private rapier: RapierPhysics | null = null;
  private rapierAcc = 0;
  private rapierPitch = 0;
  private rapierRoll = 0;
  private rapierGrounded = true;
  private prevVy = 0;
  private mapId: MapId = "classic";
  private lastRampAt = 0;
  private lastObstacleToastAt = 0;
  private canvas: HTMLCanvasElement | null = null;
  private ctx2d: CanvasRenderingContext2D | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private viewW = 800;
  private viewH = 600;

  // identity
  private selfName = "兔哥";
  private selfColor = "#e8452c";
  private selfCarId: CarId = "simon";
  private preview = false;
  private selfVisual: CarVisual | null = null;

  // self physics
  private x = 0;
  private z = 0;
  private y = 0;
  private vy = 0;
  /** Respawn drop: throttle held off until the car lands back on the
      track, then landSquash drives the landing cushion. */
  private dropHold = false;
  /** Arcade drift engaged this frame (either physics backend). */
  private drifting = false;
  private marks = new TireMarks();
  private markLast: Array<{ x: number; z: number } | null> = [null, null];
  private landSquash = 0;
  private heading = 0;
  private velX = 0;
  private velZ = 0;
  private steerVis = 0;
  private wheelSpin = 0;
  private nearestIdx = 0;
  private prevS = 0;
  private unwrapped = GRID_S;
  private startS = GRID_S;
  private offTrack = false;
  private wrongWay = false;
  private input: InputState = { up: false, down: false, left: false, right: false, boost: false, drift: false };
  private jumpQueued = false;
  // Mobile auto-throttle: full throttle with no button held, so the
  // right thumb is free for the big nitro button. Brake overrides it
  // (decelerate, then reverse while held); releasing brake resumes.
  private autoThrottle = false;

  // race state
  private phase: HudState["phase"] = "idle";
  private paused = false;
  private pausedAt = 0;
  private practiceStartAt = 0;
  private distanceM = 0;
  private topSpeedKmh = 0;
  private countdownEndsAt = 0;
  private lastCountdownShown: number | null = null;
  private raceStartAt = 0;
  private finishMs: number | null = null;
  private lapTimes: number[] = [];
  private lapStartElapsed = 0;
  private nextCheckpointK = 1;

  // others
  private ai: AiCar[] = [];
  private remotes = new Map<string, RemoteCar>();
  private humanCount = 1;
  /** Own room id ("" in local mode); canonicalises human hit pairs. */
  private selfId = "";
  /** Human-pair hit bookkeeping, keyed by canonical "aId|bId": the
      locally predicted impulse awaiting the server's authoritative
      correction, plus report/apply timestamps that suppress double
      impulses while a hit is in flight (see collide/applyHit). */
  private hitPairs = new Map<
    string,
    {
      predDvx: number;
      predDvz: number;
      predYawA: number;
      predYawB: number;
      predictedAt: number;
      lastReportAt: number;
      lastAuthAt: number;
      lastAuthSeq: number;
    }
  >();
  /** Scratch set reused by applyRemotePlayers (runs at snapshot rate). */
  private seenScratch = new Set<string>();
  // Adaptive interpolation buffer, driven by snapshot arrival stats.
  private interpDelayMs = 70;
  private snapIntervalEma = 1000 / 60;
  private snapJitterEma = 0;
  private lastSnapshotAt = 0;
  /** This player's grid slot (0 = front of the human column). */
  private gridSlot = 0;

  // bubbles / sync fields
  private hornAt = 0;
  private emoji = "";
  private emojiAt = 0;
  private selfBubbleUntil = 0;

  // camera
  private camYawOffset = 0;
  private camPitchOffset = 0;
  private camPos = new THREE.Vector3(0, 8, -90);
  private camHigh = false;
  private shake = 0;
  private orbitAngle = 0;
  private lastRenderAt = 0;
  private userDrove = false;
  private reducedMotion =
    typeof window !== "undefined" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // audio
  private audio: AudioContext | null = null;
  private engineOsc: OscillatorNode | null = null;
  private engineGain: GainNode | null = null;
  private muted = false;
  private lastThudAt = 0;

  // 2D fallback scenery
  private dots2d: Array<{ x: number; z: number; r: number; c: string }> = [];

  constructor(container: HTMLElement, cb: GameCallbacks) {
    this.container = container;
    this.cb = cb;
    // Warm every car model in parallel with renderer setup: the Simon
    // GLB through the IndexedDB cache (garage preview never waits on
    // the network; it has no stand-in model) and the procedural cars'
    // shared geometries at idle, so a remote player spawning mid-race
    // renders the right car the same frame their identity arrives.
    preloadCarModels();
    const grid = track.at(GRID_S);
    this.x = grid.x + grid.nx * HUMAN_GRID_LATERAL;
    this.z = grid.z + grid.nz * HUMAN_GRID_LATERAL;
    this.heading = grid.heading;
    this.orbitAngle = grid.heading + 2.6; // front three-quarter preview view
    this.prevS = track.at(GRID_S).s;
    this.nearestIdx = track.nearest(this.x, this.z, -1).index;
    const aiModels: CarId[] = ["seal", "songplus", "seagull", "han", "yuanplus"];
    this.ai = AI_DRIVERS.map((d, i) => {
      const startS = GRID_S - 7 - i * 6.5;
      const sm = track.at(startS);
      const lateral = AI_GRID_LATERAL;
      const carId = aiModels[i % aiModels.length]!;
      const spec = carById(carId);
      return {
        name: d.name,
        color: spec.colors[i % spec.colors.length]!.hex,
        carId,
        visual: null,
        s: startS,
        startS,
        lateral,
        baseSpeed: 24.5 + carById(carId).perf.top * 0.55 - i * 0.7,
        phase: i * 1.7,
        active: true,
        finished: false,
        finishMs: null,
        x: sm.x + sm.nx * lateral,
        z: sm.z + sm.nz * lateral,
        y: 0,
        heading: sm.heading,
        speed: 0,
        wheelSpin: 0,
        bubbleUntil: 0,
        boosting: false,
        latVel: 0,
        yawOffset: 0,
        staggerUntil: 0,
      };
    });
    const rng = mulberry32(777);
    for (let i = 0; i < 420; i++) {
      const r = Math.sqrt(rng()) * 190;
      const a = rng() * Math.PI * 2;
      const x = Math.cos(a) * r;
      const z = Math.sin(a) * r;
      if (track.coarseDist(x, z) < ROAD_HALF_WIDTH + 2.5) continue;
      this.dots2d.push({
        x,
        z,
        r: 1.4 + rng() * 2.2,
        c: rng() < 0.75 ? "#3f9e4d" : "#5cb85c",
      });
    }
  }

  async init(): Promise<void> {
    this.observeSize();
    // Rapier loads in parallel with the renderer; the arcade physics
    // drives until it lands, then the chassis teleports to the car's
    // current logical state and takes over seamlessly.
    void RapierPhysics.load().then((physics) => {
      if (!physics || this.disposed) {
        physics?.dispose();
        return;
      }
      this.rapier = physics;
      physics.setMap(this.mapId);
      physics.syncProps(this.props);
      physics.placeSelf(this.x, this.y, this.z, this.heading);
      this.cb.onHud(this.hudState(performance.now()));
    });
    const ok = await this.tryCreateRenderer();
    if (this.disposed) return;
    if (ok) {
      try {
        this.setupScene();
        this.mode = "3d";
      } catch (err) {
        // Scene construction failed: fall back to the 2D renderer rather
        // than leaving a blank page.
        console.error("3D scene setup failed, using 2D fallback", err);
        this.diagnostic = err instanceof Error ? err.message : String(err);
        void this.renderer?.dispose().catch(() => undefined);
        this.renderer = null;
        this.backend = null;
        this.scene = null;
        this.canvas?.remove();
        this.setup2d();
        this.mode = "2d";
      }
    } else {
      this.setup2d();
      this.mode = "2d";
    }
    this.lastFrameAt = performance.now();
    this.fpsGraceUntil = performance.now() + 8000;
    const loop = () => {
      if (this.disposed) return;
      this.raf = requestAnimationFrame(loop);
      const now = performance.now();
      const dt = Math.min(0.05, (now - this.lastFrameAt) / 1000);
      this.lastFrameAt = now;
      if (dt > 0) this.fpsEma = this.fpsEma * 0.92 + (1 / dt) * 0.08;
      this.maybeAutoDegrade(now);
      try {
        this.step(dt, now);
        this.render(now);
      } catch (err) {
        console.error("game frame error", err);
      }
      if (now - this.hudAt > 100) {
        this.hudAt = now;
        this.cb.onHud(this.hudState(now));
      }
    };
    loop();
    this.cb.onHud(this.hudState(performance.now()));
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.resizeObserver?.disconnect();
    void this.renderer?.dispose().catch(() => undefined);
    this.canvas?.remove();
    void this.audio?.close().catch(() => undefined);
    this.rapier?.dispose();
    this.rapier = null;
  }

  // ---- public controls -----------------------------------------------------

  setIdentity(name: string, color: string, carId: CarId = this.selfCarId): void {
    const carChanged = carId !== this.selfCarId;
    const colorChanged = color !== this.selfColor;
    this.selfName = name;
    this.selfColor = color;
    this.selfCarId = carId;
    if (carChanged && this.scene) {
      if (this.selfVisual) {
        this.scene.remove(this.selfVisual.group);
        this.selfVisual.dispose();
      }
      this.selfVisual = createCar(color, carId);
      this.selfVisual.shadow.visible = !this.shadowMapOn;
      this.selfVisual.setName(name, color);
      this.selfVisual.setNameVisible(false);
      this.scene.add(this.selfVisual.group);
    } else {
      if (colorChanged) this.selfVisual?.setColor(color);
      this.selfVisual?.setName(name, color);
    }
  }

  /** Rebuild the player's own car visual in place — used when the
   *  server vehicle catalog lands after startup (SQLite config may
   *  differ from the bundled defaults the preview was built with). */
  refreshSelfCar(): void {
    if (!this.scene || !this.selfVisual) return;
    this.scene.remove(this.selfVisual.group);
    this.selfVisual.dispose();
    this.selfVisual = createCar(this.selfColor, this.selfCarId);
    this.selfVisual.shadow.visible = !this.shadowMapOn;
    this.selfVisual.setName(this.selfName, this.selfColor);
    this.selfVisual.setNameVisible(false);
    this.scene.add(this.selfVisual.group);
  }

  get map(): MapId {
    return this.mapId;
  }

  /** Switch map: swap the active circuit shape, rebuild the world
      dressing (road/elevation/obstacles) and re-park on the grid.
      Called from the lobby (host pick / sync) and again from the
      start broadcast so everyone loads the same map. No-op when the
      map is unchanged, so duplicate syncs are free. */
  setMap(map: MapId): void {
    if (map === this.mapId && this.world) return;
    this.mapId = map;
    this.marks.clear();
    this.markLast = [null, null];
    track.loadMap(map);
    // Prop homes are baked from the circuit, so rebuild the field.
    this.props = new PropField();
    this.props.reset();
    this.rapier?.setMap(map);
    this.rapier?.syncProps(this.props);
    if (this.scene && this.mode === "3d") {
      this.world?.dispose();
      this.world = buildWorld(this.scene, map, this.props);
      this.applyQuality();
    }
    if (this.preview || this.phase === "idle") this.parkAtGrid();
  }

  /** Garage preview: slow orbit around the player's car. */
  setPreview(on: boolean): void {
    this.preview = on;
    // Preview renders at up to 2.0 pixel ratio; leaving it drops back to
    // the tier ratio and restarts the auto-degrade grace window.
    this.applySize();
    this.lowFpsSince = 0;
    if (!on) this.fpsGraceUntil = Math.max(this.fpsGraceUntil, performance.now() + 4000);
    if (on) {
      this.velX = 0;
      this.velZ = 0;
      this.input = { up: false, down: false, left: false, right: false, boost: false, drift: false };
    }
  }

  setInput(input: Partial<InputState>): void {
    Object.assign(this.input, input);
    if (input.up || input.down) this.userDrove = true;
  }

  /** Mobile auto-throttle on/off (garage toggle, persisted by the UI).
      Kept separate from input.up so clearInput()/blur can never leave
      a stuck manual throttle behind, and turning it off mid-press
      stops the car instead of stranding input.up=true. */
  setAutoThrottle(on: boolean): void {
    this.autoThrottle = on;
  }

  /** Throttle actually applied this frame. Manual input always counts
      (PC keyboard unchanged, W+S behaves as before); auto-throttle
      only fills in while driving — never during the countdown (no
      jump start), in the garage preview, after finishing, or while
      the brake is held (brake/reverse wins, release resumes). */
  private effectiveThrottle(): boolean {
    if (this.dropHold) return false;
    if (this.input.up) return true;
    return (
      this.autoThrottle &&
      !this.input.down &&
      !this.preview &&
      this.phase !== "countdown" &&
      this.phase !== "finished"
    );
  }

  /** Release every control at once (window blur, tab hidden, call, …)
      so throttle/steering can never stick on. */
  clearInput(): void {
    this.input = { up: false, down: false, left: false, right: false, boost: false, drift: false };
    this.jumpQueued = false;
  }

  queueJump(): void {
    this.jumpQueued = true;
  }

  horn(): void {
    this.hornAt = Date.now();
    this.selfBubbleUntil = performance.now() + 1600;
    this.selfVisual?.setBubble("叭！");
    this.playHorn(0.5);
  }

  sendEmoji(emoji: string): void {
    this.emoji = emoji;
    this.emojiAt = Date.now();
    this.selfBubbleUntil = performance.now() + 2400;
    this.selfVisual?.setBubble(emoji);
    this.beep(880, 0.09, 0.12);
  }

  /** 复原: drop back onto the track centreline at the car's current
      progress — never ahead of it, so lap/progress cannot gain from
      respawning (a geometric nearest-point respawn could shortcut
      across the infield). The car appears above the road facing along
      the track, speed zeroed, and falls to the ground with a landing
      cushion; throttle stays held off until it lands. */
  respawn(): void {
    if (this.preview || this.phase === "countdown" || this.phase === "finished") return;
    const target = track.at(this.unwrapped);
    this.x = target.x;
    this.z = target.z;
    this.heading = target.heading;
    this.velX = 0;
    this.velZ = 0;
    this.y = groundHeightAt(target.s, 0, this.mapId) + 3.2;
    this.vy = 0;
    this.dropHold = true;
    this.nearestIdx = track.nearest(this.x, this.z, -1).index;
    this.prevS = target.s;
    this.rapier?.placeSelf(this.x, this.y, this.z, this.heading);
    this.beep(440, 0.12, 0.08);
    this.cb.onToast("复原 · 落回赛道中央");
  }

  toggleCamera(): void {
    this.camHigh = !this.camHigh;
    this.cb.onToast(this.camHigh ? "高空视角" : "跟随视角");
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.engineGain && this.audio) {
      this.engineGain.gain.setTargetAtTime(muted ? 0 : 0.05, this.audio.currentTime, 0.1);
    }
  }

  /** Arc length of this player's grid slot. */
  private gridS(): number {
    return GRID_S - this.gridSlot * GRID_GAP;
  }

  /** Assign this player's grid slot from their roster position. While
      parked in the garage/lobby preview the car moves to its slot
      immediately (so the lobby already shows everyone separated);
      mid-race the slot is only recorded and applies at the next
      countdown, never teleporting a driving car. */
  setGridSlot(slot: number): void {
    const next = Math.max(0, Math.min(MAX_GRID_SLOT, Math.round(slot) || 0));
    if (next === this.gridSlot) return;
    this.gridSlot = next;
    if (this.preview) this.parkAtGrid();
  }

  /** Place the self car on its grid slot, stationary, facing forward.
      startS stays at the front slot for everyone, so progress starts
      at -slot*GRID_GAP and ranking/finish use one absolute line.
      The car is placed ON the road at suspension rest height — race
      starts never drop from the sky; the falling animation belongs
      to respawn() （复原） alone. Any leftover drop/landing state from
      a previous race is cleared so the countdown cannot inherit a
      squash, shake or throttle hold. */
  private placeAtGridSlot(): void {
    const s = this.gridS();
    const grid = track.at(s);
    this.x = grid.x + grid.nx * HUMAN_GRID_LATERAL;
    this.z = grid.z + grid.nz * HUMAN_GRID_LATERAL;
    this.y = groundHeightAt(s, HUMAN_GRID_LATERAL, this.mapId);
    this.vy = 0;
    this.dropHold = false;
    this.landSquash = 0;
    this.prevVy = 0;
    this.rapierGrounded = true;
    this.shake = 0;
    this.heading = grid.heading;
    this.velX = 0;
    this.velZ = 0;
    this.startS = GRID_S;
    this.unwrapped = s;
    this.prevS = grid.s;
    this.nearestIdx = track.nearest(this.x, this.z, -1).index;
    this.orbitAngle = grid.heading + 2.6;
    this.rapier?.placeSelf(this.x, this.y, this.z, this.heading);
  }

  /** Pause/resume locally. Race clock and countdown shift by the paused
      duration so local timing stays fair; other players keep racing. */
  setPaused(on: boolean): void {
    if (on === this.paused) return;
    const now = performance.now();
    if (on) {
      this.paused = true;
      this.pausedAt = now;
      this.clearInput();
    } else {
      const shift = now - this.pausedAt;
      this.paused = false;
      if (this.phase === "countdown") this.countdownEndsAt += shift;
      if (this.raceStartAt) this.raceStartAt += shift;
      if (this.practiceStartAt) this.practiceStartAt += shift;
    }
    this.cb.onHud(this.hudState(now));
  }

  startRace(): void {
    this.paused = false;
    this.drifting = false;
    this.marks.clear();
    this.markLast = [null, null];
    this.props.reset(); // new race: every knockable back home
    this.rapier?.syncProps(this.props);
    this.practiceStartAt = performance.now();
    this.distanceM = 0;
    this.topSpeedKmh = 0;
    this.placeAtGridSlot();
    this.finishMs = null;
    this.lapTimes = [];
    this.lapStartElapsed = 0;
    this.nextCheckpointK = 1;
    this.ai.forEach((car) => {
      car.s = car.startS;
      car.lateral = AI_GRID_LATERAL;
      car.finished = false;
      car.finishMs = null;
      car.speed = 0;
      car.latVel = 0;
      car.yawOffset = 0;
      car.boosting = false;
      // Reposition now, not on the first stepAi: a stale x/z/y from
      // the previous race would flash the AI pack elsewhere (or at
      // mountain altitude) for the opening frames.
      const sm = track.at(car.s);
      car.x = sm.x + sm.nx * car.lateral;
      car.z = sm.z + sm.nz * car.lateral;
      car.y = groundHeightAt(car.s, car.lateral, this.mapId);
      car.heading = sm.heading;
    });
    this.phase = "countdown";
    this.countdownEndsAt = performance.now() + 3400;
    this.lastCountdownShown = null;
    this.userDrove = true;
    this.camYawOffset = 0;
    this.camPitchOffset = 0;
    // Camera cuts straight to the chase position: no swoop down from
    // the garage orbit, the countdown simply starts behind the car.
    this.snapCameraBehind();
    this.cb.onHud(this.hudState(performance.now()));
  }

  /** Put the chase camera at its resting spot behind the car right
      now (race start / practice start), instead of lerping there
      from wherever the preview orbit left it. */
  private snapCameraBehind(): void {
    const dist = this.camHigh ? 17 : 11.5;
    const height = this.camHigh ? 11 : 5.3;
    this.camPos.set(
      this.x - Math.cos(this.heading) * dist,
      height + this.y,
      this.z - Math.sin(this.heading) * dist,
    );
    this.camera?.position.copy(this.camPos);
  }

  /** Park everyone back on the grid for the garage preview. */
  parkAtGrid(): void {
    this.paused = false;
    this.drifting = false;
    this.marks.clear();
    this.markLast = [null, null];
    this.props.reset();
    this.rapier?.syncProps(this.props);
    this.placeAtGridSlot();
    this.phase = "idle";
    this.finishMs = null;
    this.ai.forEach((car) => {
      car.s = car.startS;
      car.lateral = AI_GRID_LATERAL;
      car.speed = 0;
      car.finished = false;
      car.finishMs = null;
      const sm = track.at(car.s);
      car.x = sm.x + sm.nx * car.lateral;
      car.z = sm.z + sm.nz * car.lateral;
      car.y = groundHeightAt(car.s, car.lateral, this.mapId);
      car.heading = sm.heading;
    });
    const portrait = this.viewW < this.viewH;
    const dist = portrait ? 17 : 9.5;
    this.camPos.set(
      this.x + Math.cos(this.orbitAngle) * dist,
      portrait ? 5.5 : 4.0,
      this.z + Math.sin(this.orbitAngle) * dist,
    );
    this.camera?.position.copy(this.camPos);
    this.cb.onHud(this.hudState(performance.now()));
  }

  freeDrive(): void {
    this.props.reset();
    this.rapier?.syncProps(this.props);
    this.phase = "idle";
    this.finishMs = null;
    this.paused = false;
    this.practiceStartAt = performance.now();
    this.distanceM = 0;
    this.topSpeedKmh = 0;
    // Practice drives with the same chase camera as a race. Marking
    // userDrove is what keeps the camera out of the idle 360° orbit
    // branch (phase stays "idle" in practice, and auto-throttle
    // never presses up/down to set it) — without this the orbit
    // camera circled the car for the whole practice session.
    this.userDrove = true;
    this.camYawOffset = 0;
    this.camPitchOffset = 0;
    // Starting practice from the parked grid: same direct cut behind
    // the car as a race start (from the finish panel the camera is
    // already there, so the snap is invisible).
    if (Math.abs(this.forwardSpeed()) < 1) this.snapCameraBehind();
    this.cb.onHud(this.hudState(performance.now()));
  }

  async retry3d(): Promise<void> {
    if (this.mode === "3d") return;
    const oldCanvas = this.canvas;
    const ok = await this.tryCreateRenderer();
    if (this.disposed) return;
    if (ok) {
      oldCanvas?.remove();
      this.ctx2d = null;
      this.setupScene();
      this.mode = "3d";
      this.cb.onToast("3D 已恢复");
    } else {
      this.cb.onToast("GPU 仍不可用，继续 2D 模式");
    }
    this.cb.onHud(this.hudState(performance.now()));
  }

  applyRemotePlayers(
    players: RemotePlayerState[],
    selfId: string,
    receivedAt: number = performance.now(),
  ): void {
    this.selfId = selfId;
    // Arrival stats feed the adaptive interp delay. Gaps over 500ms
    // (join, tab switch, reconnect) say nothing about steady jitter.
    if (this.lastSnapshotAt > 0) {
      const gap = receivedAt - this.lastSnapshotAt;
      if (gap > 0 && gap < 500) {
        this.snapJitterEma += (Math.abs(gap - this.snapIntervalEma) - this.snapJitterEma) * 0.1;
        this.snapIntervalEma += (gap - this.snapIntervalEma) * 0.1;
        const target = clamp(
          2.2 * this.snapIntervalEma + 2.5 * this.snapJitterEma,
          INTERP_DELAY_MIN_MS,
          INTERP_DELAY_MAX_MS,
        );
        // Ease toward the target: a step change in render time would
        // visibly speed up / slow down every remote car at once.
        this.interpDelayMs += (target - this.interpDelayMs) * 0.08;
      }
    }
    this.lastSnapshotAt = receivedAt;
    const seen = this.seenScratch;
    seen.clear();
    let humans = 1;
    for (const p of players) {
      if (p.playerId === selfId) continue;
      humans++;
      seen.add(p.playerId);
      // Backdate a fresh/teleported car's first snapshot by the interp
      // delay so it starts moving with the next snapshot instead of
      // sitting still for one delay window.
      const snap: RemoteSnapshot = {
        t: receivedAt,
        x: p.x,
        y: p.y,
        z: p.z,
        heading: p.heading,
        speed: p.speed,
        drifting: p.drifting,
      };
      let car = this.remotes.get(p.playerId);
      if (!car) {
        car = {
          state: p,
          visual: null,
          visualCarId: "",
          visualColor: "",
          plateName: "",
          plateColor: "",
          rawCarId: "",
          resolvedCarId: "seal",
          buffer: [{ ...snap, t: receivedAt - this.interpDelayMs }],
          x: p.x,
          y: p.y,
          z: p.z,
          heading: p.heading,
          lastHornAt: p.hornAt,
          lastEmojiAt: p.emojiAt,
          bubbleUntil: 0,
          wheelSpin: 0,
          offsetX: 0,
          offsetZ: 0,
          offsetVelX: 0,
          offsetVelZ: 0,
          yawOffset: 0,
          markLast: [null, null],
        };
        this.remotes.set(p.playerId, car);
        this.ensureRemoteVisual(car);
        this.cb.onToast(`${p.nickname} 加入了房间`);
      } else {
        const last = car.buffer[car.buffer.length - 1];
        const jump = last ? Math.hypot(p.x - last.x, p.z - last.z) : 0;
        if (jump > 32) {
          // Respawn / reset-to-track teleport: drop history and snap,
          // interpolating across the jump would drag the car overland.
          car.buffer = [{ ...snap, t: receivedAt - this.interpDelayMs }];
          car.x = p.x;
          car.z = p.z;
          car.y = p.y;
          car.heading = p.heading;
          car.markLast = [null, null];
        } else if (last && receivedAt <= last.t) {
          car.buffer[car.buffer.length - 1] = snap;
        } else {
          car.buffer.push(snap);
          if (car.buffer.length > 32) car.buffer.splice(0, car.buffer.length - 32);
        }
      }
      car.state = p;
      this.syncRemoteVisual(car);
      if (p.hornAt > car.lastHornAt) {
        car.lastHornAt = p.hornAt;
        car.bubbleUntil = performance.now() + 1600;
        car.visual?.setBubble("叭！");
        const d = Math.hypot(p.x - this.x, p.z - this.z);
        this.playHorn(Math.max(0, 0.45 - d * 0.008));
      }
      if (p.emojiAt > car.lastEmojiAt && p.emoji) {
        car.lastEmojiAt = p.emojiAt;
        car.bubbleUntil = performance.now() + 2400;
        car.visual?.setBubble(p.emoji);
      }
    }
    for (const [id, car] of this.remotes) {
      if (!seen.has(id)) {
        if (car.visual && this.scene) {
          this.scene.remove(car.visual.group);
          car.visual.dispose();
        }
        this.rapier?.removeOther(id);
        this.remotes.delete(id);
        this.cb.onToast(`${car.state.nickname} 离开了房间`);
      }
    }
    if (humans !== this.humanCount) {
      this.humanCount = humans;
      // AI cars fill the grid when few humans are around.
      const aiTarget = Math.max(2, Math.min(5, 6 - humans));
      for (let i = 0; i < this.ai.length; i++) {
        const car = this.ai[i]!;
        car.active = i < aiTarget;
        if (car.visual) car.visual.group.visible = car.active;
      }
    }
  }

  /** Bring a remote car's visual in line with its latest state:
      model rebuild only on a car change, repaint in place on a
      color-only change, name plate redraw only when it differs. */
  private syncRemoteVisual(car: RemoteCar): void {
    const p = car.state;
    if (p.car !== car.rawCarId) {
      car.rawCarId = p.car;
      car.resolvedCarId = resolveCarId(p.car, "seal");
    }
    if (car.visual && this.scene && car.resolvedCarId !== car.visualCarId) {
      this.scene.remove(car.visual.group);
      car.visual.dispose();
      car.visual = null;
      this.ensureRemoteVisual(car);
    } else if (car.visual && p.color !== car.visualColor) {
      car.visual.setColor(p.color);
      car.visualColor = p.color;
    }
    if (car.visual && (p.nickname !== car.plateName || p.color !== car.plateColor)) {
      car.plateName = p.nickname;
      car.plateColor = p.color;
      car.visual.setName(p.nickname, p.color);
    }
  }

  /** Car model + paint from the reliable identity channel. Applies
      immediately — in the lobby before position sync opens, and
      mid-race without waiting for the next snapshot — so every viewer
      renders the same car for a player regardless of WT/WS channel.
      A player not yet in the remotes table (identity beat their first
      snapshot) is covered by the net layer's identity override on
      that snapshot. */
  setRemoteIdentity(playerId: string, carId: CarId, color: string): void {
    const car = this.remotes.get(playerId);
    if (!car) return;
    car.state.car = carId;
    car.state.color = color;
    this.syncRemoteVisual(car);
  }

  /** Bubble + sound for a remote player's emote (via WebSocket event). */
  remoteEmote(playerId: string, emoji: string): void {
    const car = this.remotes.get(playerId);
    if (!car || !emoji) return;
    car.state.emoji = emoji;
    car.state.emojiAt = Date.now();
    car.bubbleUntil = performance.now() + 2400;
    car.visual?.setBubble(emoji);
  }

  /** Bubble + distance-attenuated horn for a remote player. */
  remoteHorn(playerId: string): void {
    const car = this.remotes.get(playerId);
    if (!car) return;
    car.state.hornAt = Date.now();
    car.bubbleUntil = performance.now() + 1600;
    car.visual?.setBubble("叭！");
    const d = Math.hypot(car.x - this.x, car.z - this.z);
    this.playHorn(Math.max(0, 0.45 - d * 0.008));
  }

  /** Nitro actually firing: button held with throttle applied, never
      in the garage preview, countdown, or after finishing. Drives the
      self exhaust flame, the HUD badge and the synced flags bit. */
  private selfBoosting(): boolean {
    return (
      this.input.boost &&
      this.effectiveThrottle() &&
      !this.preview &&
      this.phase !== "countdown" &&
      this.phase !== "finished"
    );
  }

  syncFields(): Omit<RemotePlayerState, "playerId" | "nickname" | "color"> {
    return {
      x: round2(this.x),
      y: round2(this.y),
      z: round2(this.z),
      heading: round3(this.heading),
      speed: round2(this.forwardSpeed()),
      lap: this.currentLap(),
      progress: round2(this.progress()),
      racing: this.phase === "racing" || this.phase === "countdown",
      finished: this.phase === "finished",
      finishMs: this.finishMs,
      boosting: this.selfBoosting(),
      // Synced so every viewer lays tire marks under this car while
      // it slides (flags bit1 in net.ts). Raw engagement state: the
      // receiving side applies its own speed/ground gates.
      drifting: this.drifting && !this.preview,
      car: this.selfCarId,
      hornAt: this.hornAt,
      emoji: this.emoji,
      emojiAt: this.emojiAt,
    };
  }

  // ---- renderer setup --------------------------------------------------------

  private observeSize(): void {
    const measure = () => {
      const rect = this.container.getBoundingClientRect();
      this.viewW = Math.max(280, rect.width);
      this.viewH = Math.max(280, rect.height);
      this.applySize();
    };
    measure();
    this.resizeObserver = new ResizeObserver(measure);
    this.resizeObserver.observe(this.container);
  }

  /** Effective pixel ratio: the tier cap, boosted to 2.0 in the garage
      preview where the car fills the screen and edges are scrutinised. */
  private pixelRatio(): number {
    const cap = this.preview ? 2 : QUALITY_TIERS[this.quality].pixelRatio;
    return Math.min(cap, window.devicePixelRatio || 1);
  }

  getQuality(): QualityTier {
    return this.quality;
  }

  /** Switch quality tier. Crossing the MSAA boundary rebuilds the
      renderer around the same scene, camera and game state (MSAA is a
      creation-time setting on both backends); initialization is async,
      so the old renderer keeps drawing until the new one is ready and
      then they swap. three.js re-uploads geometry/textures to the new
      backend on the next frame. */
  setQuality(tier: QualityTier, opts?: { auto?: boolean }): void {
    if (tier === this.quality && this.mode === "3d" && !this.rendererRebuilding) {
      this.applySize();
      return;
    }
    const spec = QUALITY_TIERS[tier];
    if (this.mode === "3d" && this.renderer && spec.antialias !== this.msaaOn) {
      const seq = ++this.rendererSwapSeq;
      this.rendererRebuilding = true;
      void (async () => {
        const made = await this.createRenderer(spec.antialias);
        if (this.disposed || seq !== this.rendererSwapSeq) {
          if (made) void made.renderer.dispose().catch(() => undefined);
          return;
        }
        this.rendererRebuilding = false;
        if (!made) {
          this.cb.onToast("画质切换失败，继续使用当前画质");
          return;
        }
        this.swapRenderer(made);
        this.finishQualitySwitch(tier, opts);
      })();
      return;
    }
    this.finishQualitySwitch(tier, opts);
  }

  private finishQualitySwitch(tier: QualityTier, opts?: { auto?: boolean }): void {
    this.quality = tier;
    try {
      localStorage.setItem("race-quality", tier);
    } catch {
      // storage unavailable; tier just won't persist
    }
    this.lowFpsSince = 0;
    this.fpsGraceUntil = performance.now() + 6000;
    this.applyQuality();
    this.applySize();
    this.cb.onHud(this.hudState(performance.now()));
    if (opts?.auto) {
      this.cb.onToast(
        `帧率偏低，已自动降到「${QUALITY_TIERS[tier].label}」画质，可在选车界面改回`,
      );
    }
  }

  /** Install a freshly initialized renderer in place of the current one
      (quality rebuild / device-loss recovery). The old canvas leaves
      the DOM only after the new one is in, so there is no blank frame. */
  private swapRenderer(made: MadeRenderer): void {
    const oldRenderer = this.renderer;
    const oldCanvas = this.canvas;
    this.renderer = made.renderer;
    this.canvas = made.canvas;
    this.msaaOn = made.msaa;
    this.backend = made.backend;
    this.container.appendChild(made.canvas);
    this.attachDrag(made.canvas);
    oldCanvas?.remove();
    if (oldRenderer && oldRenderer !== made.renderer) {
      void oldRenderer.dispose().catch(() => undefined);
    }
    setMaxAnisotropy(made.renderer.getMaxAnisotropy());
    this.applyAnisotropyToScene();
    this.applyQuality();
    this.applySize();
  }

  /** Apply tier settings that don't need a new context: shadow map on/off
      + size, blob-shadow visibility. Pixel ratio goes through applySize. */
  private applyQuality(): void {
    const spec = QUALITY_TIERS[this.quality];
    const wantShadow = spec.shadowMap > 0;
    if (this.renderer) {
      this.renderer.shadowMap.enabled = wantShadow;
      this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    }
    this.world?.setShadowMap(wantShadow, spec.shadowMap);
    if (wantShadow !== this.shadowMapOn && this.scene) {
      // Toggling shadow maps changes every material's shader defines.
      this.scene.traverse((node) => {
        if (node instanceof THREE.Mesh) {
          const mats = Array.isArray(node.material) ? node.material : [node.material];
          for (const mat of mats) mat.needsUpdate = true;
        }
      });
    }
    this.shadowMapOn = wantShadow;
    const blobVisible = !wantShadow;
    if (this.selfVisual) this.selfVisual.shadow.visible = blobVisible;
    for (const car of this.ai) if (car.visual) car.visual.shadow.visible = blobVisible;
    for (const car of this.remotes.values()) {
      if (car.visual) car.visual.shadow.visible = blobVisible;
    }
  }

  private applyAnisotropyToScene(): void {
    if (!this.renderer || !this.scene) return;
    const max = this.renderer.getMaxAnisotropy();
    this.scene.traverse((node) => {
      if (node instanceof THREE.Mesh || node instanceof THREE.Sprite) {
        const mats = Array.isArray(node.material) ? node.material : [node.material];
        for (const mat of mats) {
          const map = (mat as THREE.MeshLambertMaterial).map;
          if (map && map.anisotropy !== max) {
            map.anisotropy = max;
            map.needsUpdate = true;
          }
        }
      }
    });
  }

  /** Sustained <30 FPS outside the garage drops one tier (never raises). */
  private maybeAutoDegrade(now: number): void {
    if (this.mode !== "3d" || this.preview || this.quality === "smooth" || this.rendererRebuilding) {
      this.lowFpsSince = 0;
      return;
    }
    if (now < this.fpsGraceUntil || document.visibilityState !== "visible") {
      this.lowFpsSince = 0;
      return;
    }
    if (this.fpsEma >= 32) {
      this.lowFpsSince = 0;
      return;
    }
    if (this.fpsEma < 30) {
      if (this.lowFpsSince === 0) this.lowFpsSince = now;
      else if (now - this.lowFpsSince > 4000) {
        const idx = QUALITY_ORDER.indexOf(this.quality);
        const lower = QUALITY_ORDER[Math.max(0, idx - 1)]!;
        this.setQuality(lower, { auto: true });
      }
    }
  }

  private applySize(): void {
    const dpr = this.pixelRatio();
    if (this.renderer && this.camera) {
      this.renderer.setPixelRatio(dpr);
      this.renderer.setSize(this.viewW, this.viewH);
      this.camera.aspect = this.viewW / this.viewH;
      this.camera.updateProjectionMatrix();
    }
    if (this.canvas && this.ctx2d) {
      this.canvas.width = Math.round(this.viewW * dpr);
      this.canvas.height = Math.round(this.viewH * dpr);
      this.canvas.style.width = `${this.viewW}px`;
      this.canvas.style.height = `${this.viewH}px`;
    }
  }

  /**
   * One round of renderer attempts for the wanted MSAA setting, WebGPU
   * first: WebGPURenderer itself falls back to its WebGL2 backend when
   * the browser has no WebGPU adapter (non-Chrome, old Chrome, some
   * WebViews), so the first attempt already covers both. The ladder
   * then forces WebGL (covers a WebGPU init that hangs or throws past
   * three's own fallback), drops MSAA, and finally goes low-power bare
   * minimum. Returns the renderer, the backend it actually got, and
   * whether MSAA was requested successfully.
   */
  private async createRenderer(wantAntialias: boolean): Promise<MadeRenderer | null> {
    interface Attempt {
      antialias: boolean;
      forceWebGL: boolean;
      powerPreference: "high-performance" | "low-power";
      stencil: boolean;
    }
    const attempts: Attempt[] = [
      { antialias: wantAntialias, forceWebGL: this.forceWebGL, powerPreference: "high-performance", stencil: true },
      ...(this.forceWebGL
        ? []
        : [{ antialias: wantAntialias, forceWebGL: true, powerPreference: "high-performance", stencil: true } as Attempt]),
      ...(wantAntialias
        ? [{ antialias: false, forceWebGL: this.forceWebGL, powerPreference: "high-performance", stencil: true } as Attempt]
        : []),
      { antialias: false, forceWebGL: true, powerPreference: "low-power", stencil: false },
    ];
    for (const attempt of attempts) {
      const canvas = document.createElement("canvas");
      let renderer: WebGPURenderer | null = null;
      try {
        renderer = new WebGPURenderer({
          canvas,
          antialias: attempt.antialias,
          forceWebGL: attempt.forceWebGL,
          powerPreference: attempt.powerPreference,
          stencil: attempt.stencil,
        });
        // Adapter requests normally settle in milliseconds; a hung one
        // must not leave the loading screen up forever.
        await Promise.race([
          renderer.init(),
          sleep(8000).then(() => {
            throw new Error("GPU 初始化超时");
          }),
        ]);
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.12;
        this.styleCanvas(canvas);
        const backend =
          (renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend === true
            ? "webgpu"
            : "webgl";
        const made: MadeRenderer = { renderer, canvas, msaa: attempt.antialias, backend };
        renderer.onDeviceLost = (info) => this.handleDeviceLost(made, info.api);
        return made;
      } catch (err) {
        this.diagnostic = err instanceof Error ? err.message : String(err);
        if (renderer) void renderer.dispose().catch(() => undefined);
      }
    }
    return null;
  }

  /** GPU device/context lost mid-game (driver reset, tab GPU crash):
      rebuild the renderer — on WebGL if WebGPU was the one that died —
      around the same scene and state. If even that fails, drop to the
      2D fallback instead of a frozen canvas. */
  private handleDeviceLost(made: MadeRenderer, api: "WebGPU" | "WebGL"): void {
    if (this.disposed || this.renderer !== made.renderer || this.mode !== "3d") return;
    console.error(`GPU device lost (${api}), rebuilding renderer`);
    if (api === "WebGPU") this.forceWebGL = true;
    const seq = ++this.rendererSwapSeq;
    this.rendererRebuilding = true;
    void (async () => {
      const next = await this.createRenderer(QUALITY_TIERS[this.quality].antialias);
      if (this.disposed || seq !== this.rendererSwapSeq) {
        if (next) void next.renderer.dispose().catch(() => undefined);
        return;
      }
      this.rendererRebuilding = false;
      if (next) {
        this.swapRenderer(next);
        this.cb.onToast(
          next.backend === "webgl" && made.backend === "webgpu"
            ? "WebGPU 设备丢失，已切换到 WebGL 继续"
            : "图形设备已恢复",
        );
        this.cb.onHud(this.hudState(performance.now()));
      } else {
        this.diagnostic = "图形设备丢失且重建失败";
        this.renderer = null;
        this.backend = null;
        this.canvas?.remove();
        this.setup2d();
        this.mode = "2d";
        this.cb.onHud(this.hudState(performance.now()));
      }
    })();
  }

  /**
   * Initial renderer creation with two delayed retry rounds (browser GPU
   * processes often recover after a moment).
   */
  private async tryCreateRenderer(): Promise<boolean> {
    const delays = [0, 700, 1800];
    for (const delay of delays) {
      if (delay > 0) await sleep(delay);
      if (this.disposed) return false;
      const made = await this.createRenderer(QUALITY_TIERS[this.quality].antialias);
      if (made) {
        this.renderer = made.renderer;
        this.canvas = made.canvas;
        this.msaaOn = made.msaa;
        this.backend = made.backend;
        this.container.appendChild(made.canvas);
        this.attachDrag(made.canvas);
        setMaxAnisotropy(made.renderer.getMaxAnisotropy());
        this.diagnostic = "";
        return true;
      }
    }
    return false;
  }

  private styleCanvas(canvas: HTMLCanvasElement): void {
    canvas.style.position = "absolute";
    canvas.style.inset = "0";
    canvas.style.touchAction = "none";
    canvas.setAttribute("aria-label", "赛车游戏画面，拖拽可转动视角");
  }

  private setupScene(): void {
    if (!this.renderer) return;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(55, this.viewW / this.viewH, 0.1, 1100);
    this.camera.position.copy(this.camPos);
    this.world = buildWorld(this.scene, this.mapId, this.props);
    this.marks.attach(this.scene);
    this.selfVisual = createCar(this.selfColor, this.selfCarId);
    this.selfVisual.setName(this.selfName, this.selfColor);
    this.selfVisual.setNameVisible(false);
    this.scene.add(this.selfVisual.group);
    for (const car of this.ai) {
      car.visual = createCar(car.color, car.carId);
      car.visual.setName(car.name, car.color);
      car.visual.group.visible = car.active;
      this.scene.add(car.visual.group);
    }
    for (const car of this.remotes.values()) this.ensureRemoteVisual(car);
    this.applyQuality();
    this.applySize();
  }

  private ensureRemoteVisual(car: RemoteCar): void {
    if (!this.scene || car.visual) return;
    const carId: CarId = resolveCarId(car.state.car, "seal");
    car.visual = createCar(car.state.color, carId);
    car.visual.shadow.visible = !this.shadowMapOn;
    car.visualCarId = carId;
    car.visualColor = car.state.color;
    car.plateName = car.state.nickname;
    car.plateColor = car.state.color;
    car.visual.setName(car.state.nickname, car.state.color);
    this.scene.add(car.visual.group);
  }

  private setup2d(): void {
    const canvas = document.createElement("canvas");
    this.styleCanvas(canvas);
    this.container.appendChild(canvas);
    this.canvas = canvas;
    this.ctx2d = canvas.getContext("2d");
    this.attachDrag(canvas);
    this.applySize();
  }

  private attachDrag(canvas: HTMLCanvasElement): void {
    // Track one pointerId: a second finger touching the scene (while the
    // other thumb holds throttle) must not hijack or end the drag.
    let dragId: number | null = null;
    let lastX = 0;
    let lastY = 0;
    canvas.addEventListener("pointerdown", (e) => {
      if (dragId !== null) return;
      dragId = e.pointerId;
      lastX = e.clientX;
      lastY = e.clientY;
      try {
        canvas.setPointerCapture(e.pointerId);
      } catch {
        // capture is best-effort; move/up still arrive on the canvas
      }
      this.ensureAudio();
    });
    canvas.addEventListener("pointermove", (e) => {
      if (e.pointerId !== dragId) return;
      if (this.preview) {
        this.orbitAngle -= (e.clientX - lastX) * 0.01;
        lastX = e.clientX;
        lastY = e.clientY;
        return;
      }
      this.camYawOffset -= (e.clientX - lastX) * 0.005;
      this.camPitchOffset = clamp(this.camPitchOffset + (e.clientY - lastY) * 0.004, -0.25, 0.65);
      lastX = e.clientX;
      lastY = e.clientY;
    });
    const end = (e: PointerEvent) => {
      if (e.pointerId === dragId) dragId = null;
    };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("lostpointercapture", end);
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  // ---- simulation -------------------------------------------------------------

  private forwardSpeed(): number {
    return this.velX * Math.cos(this.heading) + this.velZ * Math.sin(this.heading);
  }

  private progress(): number {
    return this.unwrapped - this.startS;
  }

  private currentLap(): number {
    const lap = Math.floor((this.progress() + this.startS) / track.length) + 1;
    return clamp(lap, 1, TOTAL_LAPS);
  }

  private step(dt: number, now: number): void {
    if (this.paused) return; // local freeze; render continues
    // Countdown state machine.
    if (this.phase === "countdown") {
      const remain = this.countdownEndsAt - now;
      const shown = remain > 400 ? Math.ceil((remain - 400) / 1000) : 0;
      if (shown !== this.lastCountdownShown) {
        this.lastCountdownShown = shown;
        this.beep(shown === 0 ? 990 : 440, shown === 0 ? 0.45 : 0.18, 0.22);
        this.cb.onHud(this.hudState(now));
      }
      if (remain <= 0) {
        this.phase = "racing";
        this.raceStartAt = now;
        this.cb.onToast("GO！出发");
        this.cb.onHud(this.hudState(now));
      }
    }

    // Garage preview freezes the grid: AI pace cars must not ram the
    // player's parked car while they are choosing a model.
    if (!this.preview) {
      const held = this.phase === "countdown";
      if (this.rapier) {
        // Fixed 60Hz physics, decoupled from the render rate: the
        // accumulator absorbs frame jitter, capped at 3 steps so a
        // slow frame never spirals. AI logic steps in lockstep so
        // its kinematic body tracks the logical car.
        this.rapierAcc = Math.min(this.rapierAcc + dt, 3 / 60);
        while (this.rapierAcc >= 1 / 60) {
          this.rapierAcc -= 1 / 60;
          this.stepAi(1 / 60, now, held);
          this.stepSelfRapier(1 / 60, held, now);
        }
        for (const impact of this.rapier.impacts.splice(0)) {
          this.handlePropImpact(impact.kind, impact.strength, now);
        }
      } else {
        const sub = Math.max(1, Math.ceil(dt / (1 / 90)));
        const sdt = dt / sub;
        for (let i = 0; i < sub; i++) {
          if (!held) this.stepSelf(sdt);
          // Arcade guardrail: clamp every substep so a fast car
          // cannot tunnel the beam between frames.
          if (!held) this.applyGuardrail(now, false);
          this.stepAi(sdt, now, held);
        }
        if (this.mapId === "obstacle") this.stepProps(dt, now);
      }
      this.collide(now, dt);
      // Car-car separation must not shove the self car through a
      // rail (arcade: full clamp; Rapier: deep-penetration net).
      this.applyGuardrail(now, !!this.rapier);
      this.updateProgress(now);
      const fwdAbs = Math.abs(this.forwardSpeed());
      this.distanceM += fwdAbs * dt;
      this.topSpeedKmh = Math.max(this.topSpeedKmh, Math.round(fwdAbs * 3.6));
    }
    this.updateDriftMarks(now);
    this.stepRemotes(dt, now);

    if (this.selfBubbleUntil && now > this.selfBubbleUntil) {
      this.selfBubbleUntil = 0;
      this.selfVisual?.setBubble(null);
    }
    for (const car of this.remotes.values()) {
      if (car.bubbleUntil && now > car.bubbleUntil) {
        car.bubbleUntil = 0;
        car.visual?.setBubble(null);
      }
    }
    this.updateEngineSound();
  }

  /** Lay black tire marks from both rear wheels while drifting.
      Segments join consecutive wheel positions; releasing the drift
      breaks the ribbon so the next slide starts a fresh pair. Marks
      fade over ~7s inside TireMarks. */
  private updateDriftMarks(now: number): void {
    this.marks.update(now);
    const sample = track.samples[this.nearestIdx];
    const speed = Math.hypot(this.velX, this.velZ);
    if (!this.drifting || this.preview || speed < 7 || !sample) {
      this.markLast = [null, null];
      return;
    }
    const lateral =
      (this.x - sample.x) * sample.nx + (this.z - sample.z) * sample.nz;
    const groundY = groundHeightAt(sample.s, lateral, this.mapId);
    if (this.y > groundY + 0.3) {
      this.markLast = [null, null];
      return;
    }
    this.layDriftMarks(this.x, this.z, this.heading, groundY, this.markLast, now);
  }

  /** Lay one pair of rear-wheel ribbon segments for a drifting car
      (self or remote) into the shared TireMarks buffer. `last` is
      the car's per-wheel ribbon state: null entries start a fresh
      ribbon, and a wheel that jumped implausibly far since its last
      segment (teleport, snapshot stall, respawn) restarts instead
      of streaking one long mark across the map. */
  private layDriftMarks(
    cx: number,
    cz: number,
    heading: number,
    groundY: number,
    last: Array<{ x: number; z: number } | null>,
    now: number,
  ): void {
    const cosH = Math.cos(heading);
    const sinH = Math.sin(heading);
    // Rear wheels: local (-1.35, ±0.83) rotated into world space
    // (forward = (cos h, sin h); local +z maps to (-sin h, cos h)).
    for (let i = 0; i < 2; i++) {
      const lz = i === 0 ? 0.83 : -0.83;
      const wx = cx + -1.35 * cosH - lz * sinH;
      const wz = cz + -1.35 * sinH + lz * cosH;
      const prev = last[i];
      if (!prev) {
        last[i] = { x: wx, z: wz };
        continue;
      }
      const moved = Math.hypot(wx - prev.x, wz - prev.z);
      if (moved > 2.5) {
        last[i] = { x: wx, z: wz };
      } else if (moved >= 0.55) {
        // Road ribbon sits at +0.02, cream edge lines at +0.035 —
        // marks at +0.05 clear both without visibly floating.
        this.marks.addSegment(prev.x, prev.z, wx, wz, groundY + 0.05, now);
        last[i] = { x: wx, z: wz };
      }
    }
  }

  private stepSelf(dt: number): void {
    const fwdX = Math.cos(this.heading);
    const fwdZ = Math.sin(this.heading);
    let fwd = this.velX * fwdX + this.velZ * fwdZ;
    let lat = -this.velX * fwdZ + this.velZ * fwdX;

    const near = track.nearest(this.x, this.z, this.nearestIdx);
    this.nearestIdx = near.index;
    this.offTrack = near.dist > ROAD_HALF_WIDTH + 0.4;
    const groundY = groundHeightAt(near.sample.s, near.lateral, this.mapId);
    const grounded = this.y <= groundY + 0.001;

    const phys = carPhysics(carById(this.selfCarId));
    const throttle = this.effectiveThrottle();
    const boost = this.input.boost && throttle;
    let topSpeed = boost ? phys.boostSpeed : phys.topSpeed;
    if (this.offTrack) topSpeed *= 0.46;

    // Arcade drift (Shift): steering at speed breaks the rear loose
    // by cutting lateral grip; a stronger catch grip past ~29° of
    // slip caps the angle so holding the key tracks around the
    // corner instead of spinning. Release / slow / airborne ends it.
    const steerInput = (this.input.left ? 1 : 0) - (this.input.right ? 1 : 0);
    if (this.input.drift && grounded && Math.abs(fwd) > 9 && steerInput !== 0) {
      this.drifting = true;
    }
    if (!this.input.drift || !grounded || Math.abs(fwd) < 6) {
      this.drifting = false;
    }

    if (grounded) {
      if (throttle) {
        const accel =
          (boost ? phys.boostAccel : phys.accel) *
          Math.max(0, 1 - fwd / (topSpeed * 1.12));
        fwd += accel * dt;
      }
      if (this.input.down) {
        if (fwd > 0.6) fwd -= 27 * dt;
        else fwd = Math.max(-11, fwd - 11 * dt);
      }
      // Drag + rolling resistance; grass drags much harder.
      const drag = this.offTrack ? 1.05 : 0.32;
      fwd *= Math.exp(-drag * dt);
      if (!throttle && !this.input.down) fwd *= Math.exp(-0.55 * dt);
      const grip = this.drifting
        ? Math.abs(lat) > Math.abs(fwd) * 0.55
          ? 3.4
          : 1.05
        : boost
          ? phys.grip * 0.7
          : phys.grip;
      lat *= Math.exp(-grip * dt);
      if (this.drifting) fwd *= Math.exp(-0.12 * dt);
      // Mountain grade: gravity along the slope, signed by how aligned
      // the nose is with the direction of travel.
      if (this.mapId === "mountain") {
        const align = fwdX * near.sample.tx + fwdZ * near.sample.tz;
        fwd -= slopeAt(near.sample.s, this.mapId) * align * 5.6 * dt;
      }
      // Obstacle-course ramps launch the car when hit at speed.
      if (this.mapId === "obstacle" && fwd > 8) {
        const nowMs = performance.now();
        if (nowMs - this.lastRampAt > 900) {
          for (const o of OBSTACLES) {
            if (o.kind !== "ramp") continue;
            let ds = near.sample.s - o.s;
            if (ds > track.length / 2) ds -= track.length;
            if (ds < -track.length / 2) ds += track.length;
            if (Math.abs(ds) < 2.4 && Math.abs(near.lateral - o.lateral) < 2.1) {
              this.lastRampAt = nowMs;
              this.vy = 6.2 + fwd * 0.13;
              this.beep(620, 0.14, 0.1);
              this.cb.onToast("跳台起飞！");
              break;
            }
          }
        }
      }
    }

    this.steerVis += (steerInput - this.steerVis) * Math.min(1, dt * 10);
    if (grounded || this.y < groundY + 0.6) {
      const speedFactor = clamp(fwd / 6, -1, 1) * (phys.topSpeed / (phys.topSpeed + Math.abs(fwd) * 0.5));
      // Forward is (cos heading, sin heading) in XZ, so a larger heading
      // swings the nose toward the driver's right; steering left
      // (steerInput > 0) must therefore decrease heading. speedFactor is
      // signed, so reversing flips the response like a real car.
      this.heading -= steerInput * phys.steerRate * (this.drifting ? 1.5 : 1) * speedFactor * dt;
    }

    if (this.jumpQueued) {
      this.jumpQueued = false;
      if (grounded) {
        this.vy = 7.6;
        this.beep(520, 0.12, 0.1);
      }
    }
    const nfX = Math.cos(this.heading);
    const nfZ = Math.sin(this.heading);
    this.velX = nfX * fwd - nfZ * lat;
    this.velZ = nfZ * fwd + nfX * lat;
    this.x += this.velX * dt;
    this.z += this.velZ * dt;

    // Vertical: airborne integrates gravity and lands on the (possibly
    // elevated) ground; grounded cars follow the surface exactly.
    const nearAfter = track.nearest(this.x, this.z, this.nearestIdx);
    this.nearestIdx = nearAfter.index;
    const groundAfter = groundHeightAt(nearAfter.sample.s, nearAfter.lateral, this.mapId);
    if (this.vy > 0 || this.y > groundAfter + 0.001) {
      this.vy -= 22 * dt;
      this.y += this.vy * dt;
      if (this.y <= groundAfter) {
        this.y = groundAfter;
        // Landing cushion: squash proportional to impact speed (the
        // respawn drop lands at ~12 m/s), recovered in render3d.
        if (this.vy < -3.5 && !this.reducedMotion) {
          this.landSquash = Math.min(1, -this.vy / 12);
          this.shake = Math.max(this.shake, 0.12);
        }
        this.vy = 0;
        this.dropHold = false;
      }
    } else {
      this.y = groundAfter;
      this.vy = 0;
      this.dropHold = false;
    }

    const r = Math.hypot(this.x, this.z);
    if (r > 235) {
      this.x *= 235 / r;
      this.z *= 235 / r;
    }
    this.wheelSpin += (fwd / 0.43) * dt;
    this.wrongWay =
      fwd > 4 && fwdX * near.sample.tx + fwdZ * near.sample.tz < -0.35;
    if (this.offTrack && Math.abs(fwd) > 6 && !this.reducedMotion) {
      this.shake = Math.max(this.shake, 0.05);
    }
  }

  /** Rapier-backed self step: feed input + car tuning to the vehicle
      controller, sync AI/remote kinematic bodies, then write the
      chassis state back into the logical fields everything else reads
      (sync, HUD, progress, camera). Gameplay rules (auto-throttle,
      nitro, jump, respawn drop, off-track slowdown, ramp toast) match
      the arcade stepSelf. */
  private stepSelfRapier(dt: number, held: boolean, now: number): void {
    const rapier = this.rapier!;
    const near = track.nearest(this.x, this.z, this.nearestIdx);
    this.nearestIdx = near.index;
    this.offTrack = near.dist > ROAD_HALF_WIDTH + 0.4;

    for (const car of this.ai) {
      rapier.syncOther(`ai-${car.name}`, car.x, car.y, car.z, car.heading, car.active);
    }
    for (const car of this.remotes.values()) {
      rapier.syncOther(
        car.state.playerId,
        car.x + car.offsetX,
        car.y,
        car.z + car.offsetZ,
        car.heading,
        true,
      );
    }

    const phys = carPhysics(carById(this.selfCarId));
    const throttle = this.effectiveThrottle();
    const boost = this.input.boost && throttle;
    const offFactor = this.offTrack ? 0.46 : 1;
    const jump = this.jumpQueued;
    this.jumpQueued = false;
    const state = rapier.step(
      dt,
      {
        throttle,
        brake: this.input.down,
        boost,
        drift: this.input.drift && !held,
        steer: (this.input.left ? 1 : 0) - (this.input.right ? 1 : 0),
        jumpQueued: jump && !held,
        held,
        offTrack: this.offTrack,
        topSpeed: phys.topSpeed * offFactor,
        boostSpeed: phys.boostSpeed * offFactor,
        accel: phys.accel,
        boostAccel: phys.boostAccel,
        handling: carById(this.selfCarId).perf.handling,
      },
      this.props,
    );
    if (jump && state.grounded) this.beep(520, 0.12, 0.1);

    // Landing cushion on touchdown, respawn drop release.
    if (state.grounded && !this.rapierGrounded) {
      if (this.prevVy < -3.5 && !this.reducedMotion) {
        this.landSquash = Math.min(1, -this.prevVy / 12);
        this.shake = Math.max(this.shake, 0.12);
      }
      this.dropHold = false;
    }
    this.prevVy = state.vy;
    this.rapierGrounded = state.grounded;

    this.x = state.x;
    this.z = state.z;
    this.y = state.y;
    this.vy = state.vy;
    this.heading = state.heading;
    this.velX = state.velX;
    this.velZ = state.velZ;
    this.wheelSpin = -state.wheelSpin;
    this.steerVis = clamp(state.steerAngle / 0.55, -1, 1);
    this.rapierPitch = state.pitch;
    this.rapierRoll = state.roll;
    this.drifting = state.drifting;

    // World boundary: keep the car inside the grass disc.
    const r = Math.hypot(this.x, this.z);
    if (r > 300) {
      const k = 300 / r;
      this.x *= k;
      this.z *= k;
      rapier.placeSelf(this.x, this.y, this.z, this.heading);
    }

    const fwd = state.forwardSpeed;
    this.wrongWay =
      fwd > 4 &&
      Math.cos(this.heading) * near.sample.tx +
        Math.sin(this.heading) * near.sample.tz <
        -0.35;
    if (this.offTrack && Math.abs(fwd) > 6 && !this.reducedMotion) {
      this.shake = Math.max(this.shake, 0.05);
    }
    // Ramp launch toast (the wedge collider does the actual launch).
    if (this.mapId === "obstacle" && fwd > 8 && now - this.lastRampAt > 900) {
      for (const o of OBSTACLES) {
        if (o.kind !== "ramp") continue;
        let ds = near.sample.s - o.s;
        if (ds > track.length / 2) ds -= track.length;
        if (ds < -track.length / 2) ds += track.length;
        if (Math.abs(ds) < 2.4 && Math.abs(near.lateral - o.lateral) < 2.1) {
          this.lastRampAt = now;
          this.beep(620, 0.14, 0.1);
          this.cb.onToast("跳台起飞！");
          break;
        }
      }
    }
  }

  private stepAi(dt: number, now: number, held: boolean): void {
    for (const car of this.ai) {
      if (!car.active) continue;
      if (held) {
        car.speed = 0;
        car.boosting = false;
      } else {
        const ahead = track.at(car.s + 20);
        const corner = clamp(1 - ahead.curvature * 0.52, 0.52, 1);
        const surge = Math.sin(now / 2600 + car.phase);
        // AI nitro: fires in bursts on straights while racing (the same
        // surge wave that modulates its target speed), flame included.
        car.boosting =
          (this.phase === "racing" || this.phase === "idle") &&
          !car.finished &&
          corner > 0.86 &&
          surge > 0.45 &&
          car.speed > 17;
        let target = car.baseSpeed * corner * (1 + 0.1 * surge);
        // Map adaptation: mountain grades change AI pace, obstacle
        // course makes it a touch more cautious overall.
        if (this.mapId === "mountain") {
          target *= clamp(1 - slopeAt(car.s + 12, this.mapId) * 0.55, 0.7, 1.16);
        } else if (this.mapId === "obstacle") {
          target *= 0.95;
        }
        if (this.phase === "racing" && !car.finished) {
          // Gentle rubber-banding keeps the pack in sight.
          const diff = this.progress() - (car.s - car.startS);
          target *= clamp(1 + diff * 0.0011, 0.9, 1.13);
        }
        if (car.finished) target = Math.min(target, 17);
        // Staggered after a solid hit: pace drops and both the
        // slow-down (pushed faster than target) and the recovery
        // acceleration are capped low, so the shove stays visible
        // for a second-plus instead of snapping back instantly.
        const staggered = now < car.staggerUntil;
        if (staggered) target *= 0.82;
        car.speed += clamp(
          target - car.speed,
          -(staggered ? 7 : 22) * dt,
          (staggered ? 5 : 13) * dt,
        );
        car.s += car.speed * dt;
        // AI racing line stays on the left half, clear of the humans.
        let wander = -2.4 + Math.sin(now / 3400 + car.phase * 2.1) * 1.5;
        if (this.mapId === "obstacle") {
          // Steer around the next solid obstacle on its line — unless
          // it has already been knocked clear of its slot.
          for (let oi = 0; oi < OBSTACLES.length; oi++) {
            const o = OBSTACLES[oi]!;
            if (o.kind === "ramp" || this.props.displaced(oi)) continue;
            let ds = o.s - car.s;
            ds = ((ds % track.length) + track.length) % track.length;
            if (ds < 30 && Math.abs(o.lateral - wander) < 2.6) {
              wander = clamp(o.lateral + (wander >= o.lateral ? 3.4 : -3.4), -5.2, 5.2);
              break;
            }
          }
        }
        car.lateral = clamp(car.lateral + car.latVel * dt, -6.2, 6.2);
        car.latVel *= Math.exp(-(staggered ? 1.5 : 2.6) * dt);
        car.lateral +=
          (wander - car.lateral) * Math.min(1, dt * (staggered ? 0.35 : 0.7));
        if (
          this.phase === "racing" &&
          !car.finished &&
          car.s - car.startS >= raceDistance()
        ) {
          car.finished = true;
          car.finishMs = Math.round(now - this.raceStartAt);
        }
      }
      const sm = track.at(car.s);
      car.x = sm.x + sm.nx * car.lateral;
      car.z = sm.z + sm.nz * car.lateral;
      car.y = groundHeightAt(car.s, car.lateral, this.mapId);
      if (this.mapId === "obstacle" && car.speed > 8) {
        // AI takes ramps on its line with a little hop arc.
        for (const o of OBSTACLES) {
          if (o.kind !== "ramp") continue;
          let ds = car.s - o.s;
          ds = ((ds % track.length) + track.length) % track.length;
          if (ds < 14 && Math.abs(car.lateral - o.lateral) < 2.1) {
            car.y += Math.sin((ds / 14) * Math.PI) * 1.6;
            break;
          }
        }
      }
      car.heading = sm.heading;
      car.yawOffset *= Math.exp(-2.0 * dt);
      car.wheelSpin += (car.speed / 0.43) * dt;
    }
  }

  private stepRemotes(dt: number, now: number): void {
    // Render remotes interpDelayMs in the past (adaptive, 50-100ms):
    // there is normally a snapshot pair straddling the render time, so
    // motion is true linear interpolation instead of chasing the latest
    // point (the old exponential chase surged and stalled with every
    // snapshot — the visible 一卡一跳).
    const renderT = now - this.interpDelayMs;
    // Gentle chase on top of the interpolated target: absorbs the small
    // discontinuity when a late snapshot ends an extrapolation, so the
    // car converges smoothly instead of snapping back. The chase is
    // softer while recovering from extrapolation (target just jumped
    // back to truth) than during steady interpolation.
    const kSteady = 1 - Math.exp(-36 * dt);
    const kRecover = 1 - Math.exp(-16 * dt);
    for (const car of this.remotes.values()) {
      const buf = car.buffer;
      if (buf.length === 0) continue;
      // Drop snapshots fully behind the render time, keeping the newest
      // one at-or-before it as the interpolation anchor. One splice
      // instead of repeated shift() memmoves.
      let drop = 0;
      while (buf.length - drop > 2 && buf[drop + 1]!.t <= renderT) drop++;
      if (drop > 0) buf.splice(0, drop);
      const first = buf[0]!;
      const last = buf[buf.length - 1]!;
      let tx: number;
      let ty: number;
      let tz: number;
      let tHeading: number;
      let tSpeed: number;
      let tDrifting: boolean;
      let extrapolating = false;
      if (renderT <= first.t) {
        ({ x: tx, y: ty, z: tz, heading: tHeading, speed: tSpeed, drifting: tDrifting } = first);
      } else if (renderT >= last.t) {
        extrapolating = true;
        // Snapshots stalled: extrapolate along the velocity implied by
        // the last pair (falls back to heading × speed), capped, then
        // hold still while the chase smoothing converges onto it.
        const ageSec = Math.min(renderT - last.t, MAX_EXTRAPOLATE_MS) / 1000;
        let vx = Math.cos(last.heading) * last.speed;
        let vz = Math.sin(last.heading) * last.speed;
        const prev = buf[buf.length - 2];
        if (prev && last.t > prev.t) {
          const spanSec = (last.t - prev.t) / 1000;
          const pvx = (last.x - prev.x) / spanSec;
          const pvz = (last.z - prev.z) / spanSec;
          if (Math.hypot(pvx, pvz) < 60) {
            vx = pvx;
            vz = pvz;
          }
        }
        tx = last.x + vx * ageSec;
        tz = last.z + vz * ageSec;
        ty = last.y;
        tHeading = last.heading;
        tSpeed = last.speed;
        tDrifting = last.drifting;
      } else {
        // Find the pair straddling renderT (buffer is short: ~3-6 deep).
        let a = first;
        let b = last;
        for (let i = 1; i < buf.length; i++) {
          if (buf[i]!.t >= renderT) {
            a = buf[i - 1]!;
            b = buf[i]!;
            break;
          }
        }
        const span = Math.max(1, b.t - a.t);
        const alpha = Math.min(1, Math.max(0, (renderT - a.t) / span));
        tx = a.x + (b.x - a.x) * alpha;
        ty = a.y + (b.y - a.y) * alpha;
        tz = a.z + (b.z - a.z) * alpha;
        tHeading = angleLerp(a.heading, b.heading, alpha);
        tSpeed = a.speed + (b.speed - a.speed) * alpha;
        // Flag of the interval's start snapshot: marks begin/end with
        // the rendered slide, not a snapshot early or late.
        tDrifting = a.drifting;
      }
      const dist = Math.hypot(tx - car.x, tz - car.z);
      if (dist > 8) {
        car.x = tx;
        car.y = ty;
        car.z = tz;
        car.heading = tHeading;
        car.markLast = [null, null];
      } else {
        const k = extrapolating || dist > 1.5 ? kRecover : kSteady;
        car.x += (tx - car.x) * k;
        car.y += (ty - car.y) * k;
        car.z += (tz - car.z) * k;
        car.heading = angleLerp(car.heading, tHeading, k);
      }
      car.wheelSpin += (tSpeed / 0.43) * dt;
      // Collision offset springs back to the synced path. Soft enough
      // that a solid hit visibly shoves the car a metre-plus off its
      // line for the better part of a second (the old stiff spring
      // swallowed the push in ~0.2s), capped so repeated hits can't
      // walk the visual far from its synced truth.
      car.offsetVelX += (-car.offsetX * 9 - car.offsetVelX * 3.4) * dt;
      car.offsetVelZ += (-car.offsetZ * 9 - car.offsetVelZ * 3.4) * dt;
      car.offsetX += car.offsetVelX * dt;
      car.offsetZ += car.offsetVelZ * dt;
      const offLen = Math.hypot(car.offsetX, car.offsetZ);
      if (offLen > 3.2) {
        car.offsetX *= 3.2 / offLen;
        car.offsetZ *= 3.2 / offLen;
      }
      car.yawOffset *= Math.exp(-2.0 * dt);
      // Remote drift tire marks: the synced drift flag (flags bit1)
      // plus the interpolated speed gate the ribbon; the sender's
      // own client already ended the drift when airborne, and the
      // flag travels with the position snapshots, so no separate
      // ground check is needed here. Marks follow the visual car
      // (collision offset + yaw kick included) at its synced height.
      if (tDrifting && !this.preview && Math.abs(tSpeed) >= 6) {
        this.layDriftMarks(
          car.x + car.offsetX,
          car.z + car.offsetZ,
          car.heading + car.yawOffset,
          car.y,
          car.markLast,
          now,
        );
      } else {
        car.markLast = [null, null];
      }
    }
  }

  /** Knockable props: self/AI/remote cars all shove them locally.
      Remote and AI hits are visual only (no speed change — their own
      clients simulate their scrub); the self car loses speed by prop
      weight. Nothing here is synced, so ranking is untouched. */
  private stepProps(dt: number, now: number): void {
    const cars: PropCarInput[] = [
      {
        x: this.x,
        z: this.z,
        y: this.y,
        vx: this.velX,
        vz: this.velZ,
        heading: this.heading,
        isSelf: true,
        applyScrub: (factor, yawKick) => {
          this.velX *= 1 - factor;
          this.velZ *= 1 - factor;
          this.heading += yawKick;
        },
      },
    ];
    for (const car of this.ai) {
      if (!car.active) continue;
      const sm = track.at(car.s);
      cars.push({
        x: car.x,
        z: car.z,
        y: car.y,
        vx: sm.tx * car.speed + sm.nx * car.latVel,
        vz: sm.tz * car.speed + sm.nz * car.latVel,
        heading: car.heading,
        isSelf: false,
      });
    }
    for (const car of this.remotes.values()) {
      cars.push({
        x: car.x + car.offsetX,
        z: car.z + car.offsetZ,
        y: car.y,
        vx: Math.cos(car.heading) * car.state.speed + car.offsetVelX,
        vz: Math.sin(car.heading) * car.state.speed + car.offsetVelZ,
        heading: car.heading,
        isSelf: false,
      });
    }
    const impact = this.props.step(dt, cars, now);
    if (impact) this.handlePropImpact(impact.kind, impact.strength, now);
  }

  /** Toast + thud + shake for a prop hit, shared by the arcade prop
      field and the Rapier rigid bodies. */
  private handlePropImpact(
    kind: "barrier" | "cone" | "tire" | "crate" | "barrel",
    strength: number,
    now: number,
  ): void {
    if (now - this.lastThudAt > 180) {
      this.lastThudAt = now;
      const weight = kind === "barrier" ? 1 : kind === "cone" ? 0.35 : 0.65;
      this.thud(clamp((strength / 18) * weight + 0.15, 0.12, 1));
      if (!this.reducedMotion && kind !== "cone") {
        this.shake = Math.max(this.shake, kind === "barrier" ? 0.2 : 0.1);
      }
    }
    if (strength > 9 && now - this.lastObstacleToastAt > 3200) {
      this.lastObstacleToastAt = now;
      this.cb.onToast(
        kind === "barrier"
          ? "路障撞飞了！"
          : kind === "tire"
            ? "轮胎堆撞散了！"
            : kind === "barrel"
              ? "油桶滚起来了！"
              : kind === "crate"
                ? "木箱撞碎散了！"
                : "锥桶飞了！",
      );
    }
  }

  /** Car-car collisions: one equal-mass impulse solver for every
      pair (self / AI / remote), in both physics backends. Rapier
      keeps other cars out of the chassis' contact set (a kinematic
      body is an infinite-mass wall — the old setup where hitting
      anyone only ever hurt the player), so this solver is the single
      authority on car-car contact and the split is symmetric by
      construction: the striker gives up (1+e)/2 of the closing speed
      along the contact normal, the struck car gains exactly that,
      plus a tangential friction scrub and a torque kick that turns
      both noses. Positional separation moves each car half the
      penetration. AI cars take the hit in their logical speed /
      lateral velocity and stagger; remote cars through their local
      offset spring; the self car's share goes to the Rapier chassis
      or the arcade velocity, whichever is live. Contact shape is an
      oriented box per car (SAT in the XZ plane), so a rear-end
      shove, a side swipe and a T-bone all connect at the real
      bodywork instead of a compromise circle.
      Human-vs-human pairs additionally sync through the server: the
      impulse solved here is a local prediction (applied immediately
      so the hit feels instant), reported over the reliable WS
      channel; the server re-derives one authoritative impulse and
      broadcasts it to the room, and applyAuthoritativeHit corrects
      every client to that exact impulse. Without this, each driver
      solved the hit from their own (interpolation-delayed) view and
      the two outcomes diverged — the struck car then got dragged
      back by position sync, which read as "collision didn't sync".
      WT datagrams stay 60Hz positions only; hits are low-frequency
      must-not-drop events and belong on WS. */
  private collide(now: number, dt: number): void {
    interface Body {
      x: number;
      z: number;
      y: number;
      vx: number;
      vz: number;
      heading: number;
      isSelf: boolean;
      kind: "self" | "ai" | "remote";
      /** Room player id for human cars ("" for AI / local mode). */
      id: string;
      move: (dx: number, dz: number) => void;
      impulse: (dvx: number, dvz: number) => void;
      yaw: (dHeading: number) => void;
      /** Notified with the normal impulse magnitude on a solid hit. */
      hit?: (strength: number) => void;
    }
    const rapier = this.rapier;
    const bodies: Body[] = [
      {
        x: this.x,
        z: this.z,
        y: this.y,
        vx: this.velX,
        vz: this.velZ,
        heading: this.heading,
        isSelf: true,
        kind: "self",
        id: this.selfId,
        move: (dx, dz) => {
          this.x += dx;
          this.z += dz;
          rapier?.applySelfHit(0, 0, dx, dz, 0);
        },
        impulse: (dvx, dvz) => {
          this.velX += dvx;
          this.velZ += dvz;
          rapier?.applySelfHit(dvx, dvz, 0, 0, 0);
        },
        yaw: (d) => {
          if (rapier) {
            // Chassis yaw-rate kick; angular damping + steering bleed
            // it off over the next few tenths of a second.
            rapier.applySelfHit(0, 0, 0, 0, d * 7);
          } else {
            this.heading += d;
          }
          this.steerVis = clamp(this.steerVis + d * 2.2, -1, 1);
        },
      },
    ];
    for (const car of this.ai) {
      if (!car.active) continue;
      const sm = track.at(car.s);
      bodies.push({
        x: car.x,
        z: car.z,
        y: car.y,
        vx: sm.tx * car.speed + sm.nx * car.latVel,
        vz: sm.tz * car.speed + sm.nz * car.latVel,
        heading: car.heading,
        isSelf: false,
        kind: "ai",
        id: "",
        move: (dx, dz) => {
          car.s += dx * sm.tx + dz * sm.tz;
          car.lateral = clamp(car.lateral + dx * sm.nx + dz * sm.nz, -6.2, 6.2);
          car.x += dx;
          car.z += dz;
        },
        impulse: (dvx, dvz) => {
          const nvx = sm.tx * car.speed + sm.nx * car.latVel + dvx;
          const nvz = sm.tz * car.speed + sm.nz * car.latVel + dvz;
          car.speed = clamp(nvx * sm.tx + nvz * sm.tz, -6, 60);
          car.latVel = clamp(nvx * sm.nx + nvz * sm.nz, -14, 14);
        },
        yaw: (d) => {
          car.yawOffset = clamp(car.yawOffset + d, -0.55, 0.55);
        },
        hit: (strength) => {
          if (strength > 2.2) {
            car.staggerUntil = Math.max(car.staggerUntil, now + 1200);
          }
        },
      });
    }
    for (const car of this.remotes.values()) {
      bodies.push({
        x: car.x + car.offsetX,
        z: car.z + car.offsetZ,
        y: car.y,
        vx: Math.cos(car.heading) * car.state.speed + car.offsetVelX,
        vz: Math.sin(car.heading) * car.state.speed + car.offsetVelZ,
        heading: car.heading,
        isSelf: false,
        kind: "remote",
        id: car.state.playerId,
        move: (dx, dz) => {
          car.offsetX += dx;
          car.offsetZ += dz;
        },
        impulse: (dvx, dvz) => {
          car.offsetVelX = clamp(car.offsetVelX + dvx, -16, 16);
          car.offsetVelZ = clamp(car.offsetVelZ + dvz, -16, 16);
        },
        yaw: (d) => {
          car.yawOffset = clamp(car.yawOffset + d, -0.55, 0.55);
        },
      });
    }
    // Restitution kept low: a shove, not a bounce. At e=0.22 the
    // struck car still takes 61% of the closing speed — clearly
    // launched — while the striker keeps enough momentum to drive
    // through instead of ricocheting off.
    const RESTITUTION = 0.22;
    const HALF_LEN = 2.2; // oriented-box half extents, metres
    const HALF_WID = 0.95;
    const BROAD = 4.9; // > 2 * box diagonal
    // Separation stiffness as a rate, so the push-out speed is the
    // same at any frame rate; two iterations keep pile-ups stable.
    const sepRate = 1 - Math.exp(-30 * dt);
    let selfHitStrength = 0;
    for (let iter = 0; iter < 2; iter++) {
      for (let i = 0; i < bodies.length; i++) {
        for (let j = i + 1; j < bodies.length; j++) {
          const a = bodies[i]!;
          const b = bodies[j]!;
          if (Math.abs(a.y - b.y) > 1.3) continue; // jumped clean over
          const dx = b.x - a.x;
          const dz = b.z - a.z;
          if (dx * dx + dz * dz > BROAD * BROAD) continue;
          // SAT over both cars' forward/right axes.
          const afx = Math.cos(a.heading);
          const afz = Math.sin(a.heading);
          const bfx = Math.cos(b.heading);
          const bfz = Math.sin(b.heading);
          const axes: Array<[number, number]> = [
            [afx, afz],
            [-afz, afx],
            [bfx, bfz],
            [-bfz, bfx],
          ];
          let penetration = Infinity;
          let nx = 0;
          let nz = 0;
          let separated = false;
          for (const [ax, az] of axes) {
            const ra =
              HALF_LEN * Math.abs(ax * afx + az * afz) +
              HALF_WID * Math.abs(ax * -afz + az * afx);
            const rb =
              HALF_LEN * Math.abs(ax * bfx + az * bfz) +
              HALF_WID * Math.abs(ax * -bfz + az * bfx);
            const dist = dx * ax + dz * az;
            const overlap = ra + rb - Math.abs(dist);
            if (overlap <= 0) {
              separated = true;
              break;
            }
            if (overlap < penetration) {
              penetration = overlap;
              const sign = dist >= 0 ? 1 : -1;
              nx = ax * sign;
              nz = az * sign;
            }
          }
          if (separated) continue;
          // Positional separation: half each, capped so a deep
          // spawn overlap resolves over a few frames, not a teleport.
          const push = Math.min(penetration / 2, 0.6) * sepRate;
          a.move(-nx * push, -nz * push);
          b.move(nx * push, nz * push);
          a.x -= nx * push;
          a.z -= nz * push;
          b.x += nx * push;
          b.z += nz * push;
          // Normal impulse, equal masses.
          const vn = (b.vx - a.vx) * nx + (b.vz - a.vz) * nz;
          if (vn >= 0) continue;
          // Human pair: one impulse per cooldown window. While a hit
          // is in flight to the server (or just landed authoritatively)
          // further local impulses for the same pair are suppressed —
          // separation above still pushes the cars apart — so the
          // prediction and the server correction can never stack into
          // a double hit. A sustained shove becomes a pulse every
          // cooldown, identical on both clients.
          const humanPair =
            a.kind !== "ai" && b.kind !== "ai" && a.id !== "" && b.id !== "";
          let pairState: {
            predDvx: number;
            predDvz: number;
            predYawA: number;
            predYawB: number;
            predictedAt: number;
            lastReportAt: number;
            lastAuthAt: number;
            lastAuthSeq: number;
          } | null = null;
          let pairFlip = false;
          if (humanPair) {
            const [canonA, canonB] = canonicalPair(a.id, b.id);
            pairFlip = a.id !== canonA;
            const key = `${canonA}|${canonB}`;
            pairState = this.hitPairs.get(key) ?? null;
            if (!pairState) {
              pairState = {
                predDvx: 0,
                predDvz: 0,
                predYawA: 0,
                predYawB: 0,
                predictedAt: -1e9,
                lastReportAt: -1e9,
                lastAuthAt: -1e9,
                lastAuthSeq: -1,
              };
              this.hitPairs.set(key, pairState);
            }
            if (
              now - pairState.predictedAt < HIT_COOLDOWN_MS ||
              now - pairState.lastAuthAt < HIT_COOLDOWN_MS
            ) {
              continue;
            }
          }
          const impulse = (-(1 + RESTITUTION) * vn) / 2;
          // Tangential friction: scrub a slice of the relative slide
          // so side swipes drag both cars instead of gliding past.
          const tx = -nz;
          const tz = nx;
          const vt = (b.vx - a.vx) * tx + (b.vz - a.vz) * tz;
          const friction = clamp(-vt * 0.09, -(impulse * 0.6 + 0.3), impulse * 0.6 + 0.3);
          const dvx = impulse * nx + friction * tx;
          const dvz = impulse * nz + friction * tz;
          // Pre-impulse velocities for the server report.
          const vax = a.vx;
          const vaz = a.vz;
          const vbx = b.vx;
          const vbz = b.vz;
          a.impulse(-dvx, -dvz);
          b.impulse(dvx, dvz);
          a.vx -= dvx;
          a.vz -= dvz;
          b.vx += dvx;
          b.vz += dvz;
          // Torque from the contact point offset (midpoint approx).
          const cx = (a.x + b.x) / 2;
          const cz = (a.z + b.z) / 2;
          const yawA = clamp(((cx - a.x) * -dvz - (cz - a.z) * -dvx) * 0.007, -0.09, 0.09);
          const yawB = clamp(((cx - b.x) * dvz - (cz - b.z) * dvx) * 0.007, -0.09, 0.09);
          a.yaw(yawA);
          b.yaw(yawB);
          if (pairState) {
            // Record the prediction in canonical (aId -> bId) terms
            // so the authoritative correction is a plain delta.
            pairState.predDvx = pairFlip ? -dvx : dvx;
            pairState.predDvz = pairFlip ? -dvz : dvz;
            pairState.predYawA = pairFlip ? yawB : yawA;
            pairState.predYawB = pairFlip ? yawA : yawB;
            pairState.predictedAt = now;
            // Report only hits involving the self car (the other
            // driver reports from their side; the server dedupes the
            // pair and first report wins). Self is always body a.
            // Light taps stay local — below the threshold the two
            // local solves already agree closely enough, and the
            // correction path still fixes them if the other side
            // reports.
            if (a.isSelf && impulse >= HIT_REPORT_MIN && this.cb.onHitReport) {
              pairState.lastReportAt = now;
              this.cb.onHitReport({
                otherId: b.id,
                nx: round3(nx),
                nz: round3(nz),
                vax: round2(vax),
                vaz: round2(vaz),
                vbx: round2(vbx),
                vbz: round2(vbz),
                penetration: round2(penetration),
              });
            }
          }
          if (iter === 0) {
            a.hit?.(impulse);
            b.hit?.(impulse);
            if (a.isSelf || b.isSelf) {
              selfHitStrength = Math.max(selfHitStrength, impulse);
            }
          }
        }
      }
    }
    if (selfHitStrength > 1.4 && now - this.lastThudAt > 240) {
      this.lastThudAt = now;
      this.thud(clamp(0.35 + selfHitStrength * 0.07, 0.35, 1));
      if (!this.reducedMotion) {
        this.shake = Math.max(
          this.shake,
          0.1 + Math.min(0.14, selfHitStrength * 0.012),
        );
      }
    }
  }

  /** Self car's share of an impulse, whichever physics backend is
      live (same feed as the collide() body closures). */
  private applySelfImpulse(dvx: number, dvz: number, yaw: number): void {
    this.velX += dvx;
    this.velZ += dvz;
    if (this.rapier) {
      this.rapier.applySelfHit(dvx, dvz, 0, 0, yaw * 7);
    } else if (yaw !== 0) {
      this.heading += yaw;
    }
    if (yaw !== 0) this.steerVis = clamp(this.steerVis + yaw * 2.2, -1, 1);
  }

  /** Apply the server's authoritative impulse for a human pair.
      Every client in the room receives the same broadcast over WS
      and converges to the identical total velocity change: a client
      that already predicted the hit locally applies only the delta
      (authoritative − predicted), a driver who had not detected it
      yet (their view of the striker was interpolation-delayed)
      applies the full impulse, and bystanders correct both remote
      cars' offset springs the same way. This is what makes the two
      drivers' outcomes identical instead of each solving from their
      own delayed view and position sync dragging one car back. */
  applyAuthoritativeHit(hit: AuthoritativeHit): void {
    const now = performance.now();
    const [canonA, canonB] = canonicalPair(hit.aId, hit.bId);
    const key = `${canonA}|${canonB}`;
    let state = this.hitPairs.get(key);
    if (!state) {
      state = {
        predDvx: 0,
        predDvz: 0,
        predYawA: 0,
        predYawB: 0,
        predictedAt: -1e9,
        lastReportAt: -1e9,
        lastAuthAt: -1e9,
        lastAuthSeq: -1,
      };
      this.hitPairs.set(key, state);
    }
    if (hit.seq >= 0 && hit.seq <= state.lastAuthSeq) return; // replay
    state.lastAuthSeq = hit.seq;
    const hasPrediction = now - state.predictedAt < HIT_PREDICTION_TTL_MS;
    const deltaDvx = hit.dvx - (hasPrediction ? state.predDvx : 0);
    const deltaDvz = hit.dvz - (hasPrediction ? state.predDvz : 0);
    const deltaYawA = hit.yawA - (hasPrediction ? state.predYawA : 0);
    const deltaYawB = hit.yawB - (hasPrediction ? state.predYawB : 0);
    state.predictedAt = -1e9;
    state.predDvx = 0;
    state.predDvz = 0;
    state.predYawA = 0;
    state.predYawB = 0;
    state.lastAuthAt = now;
    // Bound the bookkeeping map (pairs are at most room-size², but a
    // long session with churn should not accumulate forever).
    if (this.hitPairs.size > 96) {
      for (const [k, v] of this.hitPairs) {
        if (now - v.lastAuthAt > 30000 && now - v.predictedAt > 30000) {
          this.hitPairs.delete(k);
        }
      }
    }
    const selfInvolved = this.selfId !== "" && (hit.aId === this.selfId || hit.bId === this.selfId);
    if (selfInvolved) {
      if (hit.aId === this.selfId) {
        this.applySelfImpulse(-deltaDvx, -deltaDvz, deltaYawA);
      } else {
        this.applySelfImpulse(deltaDvx, deltaDvz, deltaYawB);
      }
      // Sound/shake already fired at prediction time; only a driver
      // who never predicted (hit arrives out of their blind spot)
      // gets the impact feedback now.
      if (!hasPrediction && hit.strength > 1.4 && now - this.lastThudAt > 240) {
        this.lastThudAt = now;
        this.thud(clamp(0.35 + hit.strength * 0.07, 0.35, 1));
        if (!this.reducedMotion) {
          this.shake = Math.max(
            this.shake,
            0.1 + Math.min(0.14, hit.strength * 0.012),
          );
        }
      }
    }
    // Remote cars in the pair: correct their offset springs by the
    // same delta (their true velocity change arrives via position
    // sync; the offset is the immediate visual shove).
    const remoteA = hit.aId === this.selfId ? undefined : this.remotes.get(hit.aId);
    if (remoteA) {
      remoteA.offsetVelX = clamp(remoteA.offsetVelX - deltaDvx, -16, 16);
      remoteA.offsetVelZ = clamp(remoteA.offsetVelZ - deltaDvz, -16, 16);
      remoteA.yawOffset = clamp(remoteA.yawOffset + deltaYawA, -0.55, 0.55);
    }
    const remoteB = hit.bId === this.selfId ? undefined : this.remotes.get(hit.bId);
    if (remoteB) {
      remoteB.offsetVelX = clamp(remoteB.offsetVelX + deltaDvx, -16, 16);
      remoteB.offsetVelZ = clamp(remoteB.offsetVelZ + deltaDvz, -16, 16);
      remoteB.yawOffset = clamp(remoteB.yawOffset + deltaYawB, -0.55, 0.55);
    }
  }

  /** Guardrail clamp for the self car. The Rapier backend collides
      with the segment cuboids directly, so there this is only a
      safety net for deep penetration (car-car separation shoving
      the chassis through the beam between physics steps); the
      arcade backend has no rigid bodies, so this analytic clamp —
      same lateral, same active sections as the visual rail — is its
      guardrail. Only a shallow penetration band is corrected: a car
      legitimately far from the centreline (infield, respawn) is
      never yanked back to the rail. */
  private applyGuardrail(now: number, safetyNetOnly: boolean): void {
    const near = track.nearest(this.x, this.z, this.nearestIdx);
    this.nearestIdx = near.index;
    const lateral = near.lateral;
    const side = lateral >= 0 ? 1 : -1;
    if (!guardrailActiveAt(this.mapId, near.sample.s, side)) return;
    // Airborne over the rail (jump / ramp flight) clears it.
    if (this.y > elevationAt(near.sample.s, this.mapId) + 1.0) return;
    // Car extent toward the rail from its heading vs the tangent.
    const rel = this.heading - near.sample.heading;
    const extent =
      2.2 * Math.abs(Math.sin(rel)) + 0.95 * Math.abs(Math.cos(rel));
    const maxLat = GUARDRAIL_LATERAL - GUARDRAIL_THICKNESS / 2 - extent;
    const penetration = Math.abs(lateral) - maxLat;
    if (penetration <= 0) return;
    if (penetration > 1.4) return; // not a rail crossing; leave it
    if (safetyNetOnly && penetration < 0.3) return; // Rapier contact owns it
    const nx = near.sample.nx * side;
    const nz = near.sample.nz * side;
    const moveX = -nx * penetration;
    const moveZ = -nz * penetration;
    this.x += moveX;
    this.z += moveZ;
    // Kill the outward velocity with a small bounce, scrub the
    // tangential slide by impact strength (a scrape, not a wall of
    // glue: glancing contact keeps most of its speed).
    const vn = this.velX * nx + this.velZ * nz;
    let dvx = 0;
    let dvz = 0;
    if (vn > 0) {
      const tx = -nz;
      const tz = nx;
      const vt = this.velX * tx + this.velZ * tz;
      const scrub = Math.min(0.3, vn * 0.018);
      const newVn = -vn * 0.18;
      const newVt = vt * (1 - scrub);
      dvx = nx * newVn + tx * newVt - this.velX;
      dvz = nz * newVn + tz * newVt - this.velZ;
      this.velX += dvx;
      this.velZ += dvz;
      if (vn > 3 && now - this.lastThudAt > 240) {
        this.lastThudAt = now;
        this.thud(clamp(0.3 + vn * 0.045, 0.3, 1));
        if (!this.reducedMotion) {
          this.shake = Math.max(this.shake, 0.08 + Math.min(0.16, vn * 0.008));
        }
      }
    }
    this.rapier?.applySelfHit(dvx, dvz, moveX, moveZ, 0);
  }

  private updateProgress(now: number): void {
    const near = track.nearest(this.x, this.z, this.nearestIdx);
    this.nearestIdx = near.index;
    let delta = near.sample.s - this.prevS;
    if (delta > track.length / 2) delta -= track.length;
    if (delta < -track.length / 2) delta += track.length;
    // Only count progress near the road; infield shortcuts freeze it.
    if (Math.abs(delta) < track.length / 4 && near.dist < 16) {
      this.unwrapped += delta;
    }
    this.prevS = near.sample.s;

    if (this.phase !== "racing") return;
    const elapsed = now - this.raceStartAt;
    const progress = this.progress();
    // Checkpoint thresholds every quarter lap.
    while (progress >= -this.startS + (this.nextCheckpointK * track.length) / 4) {
      const k = this.nextCheckpointK;
      this.nextCheckpointK++;
      if (k % 4 === 0) {
        const lapMs = Math.round(elapsed - this.lapStartElapsed);
        this.lapTimes.push(lapMs);
        this.lapStartElapsed = elapsed;
        if (k / 4 >= TOTAL_LAPS) {
          this.phase = "finished";
          this.finishMs = Math.round(elapsed);
          this.fanfare();
          this.cb.onToast("完赛！");
        } else {
          this.cb.onToast(`第 ${k / 4} 圈完成 · 进入第 ${k / 4 + 1} 圈`);
          this.chime();
        }
      } else {
        this.cb.onToast("检查点 ✓");
        this.chime();
      }
      this.cb.onHud(this.hudState(now));
      if (this.phase !== "racing") break;
    }
  }

  // ---- rendering ---------------------------------------------------------------

  private render(now: number): void {
    if (this.mode === "3d" && this.renderer && this.scene && this.camera) {
      this.render3d(now);
    } else if (this.mode === "2d" && this.ctx2d && this.canvas) {
      this.render2d(now);
    }
  }

  private placeVisual(
    visual: CarVisual,
    x: number,
    y: number,
    z: number,
    heading: number,
    wheelSpin: number,
    steer: number,
    roll: number,
    pitch = 0,
    groundY = 0,
  ): void {
    visual.group.position.set(x, y, z);
    visual.group.rotation.y = -heading;
    visual.body.rotation.x = roll;
    visual.body.rotation.z = pitch;
    for (const spin of visual.spinNodes) spin.node.rotation.z = -wheelSpin * spin.sign;
    for (const pivot of visual.frontPivots) pivot.rotation.y = steer * 0.42;
    visual.shadow.position.y = 0.04 + groundY - y;
    const shadowScale = clamp(1 - (y - groundY) * 0.16, 0.45, 1);
    visual.shadow.scale.set(
      visual.shadowScale.x * shadowScale,
      1,
      visual.shadowScale.z * shadowScale,
    );
  }

  private render3d(now: number): void {
    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastRenderAt) / 1000 || 0.016));
    this.lastRenderAt = now;
    const renderer = this.renderer!;
    const scene = this.scene!;
    const camera = this.camera!;
    this.world?.update(now / 1000);
    if (this.shadowMapOn) this.world?.followShadow(this.x, this.z);

    if (this.selfVisual) {
      const roll = this.rapier
        ? clamp(this.rapierRoll, -0.35, 0.35)
        : clamp(-this.steerVis * Math.abs(this.forwardSpeed()) * 0.0022, -0.09, 0.09);
      const selfS = track.samples[this.nearestIdx]?.s ?? 0;
      const selfPitch = this.rapier
        ? clamp(this.rapierPitch, -0.5, 0.5)
        : Math.atan(slopeAt(selfS, this.mapId)) +
          clamp(this.vy * 0.012, -0.14, 0.2);
      this.placeVisual(
        this.selfVisual,
        this.x,
        this.y,
        this.z,
        this.heading,
        this.wheelSpin,
        this.steerVis,
        roll,
        selfPitch,
        groundHeightAt(selfS, 0, this.mapId),
      );
      // Landing cushion recovery: body squashes then springs back.
      if (this.landSquash > 0.001) {
        const sq = this.landSquash;
        this.selfVisual.body.scale.set(1 + sq * 0.05, 1 - sq * 0.16, 1 + sq * 0.05);
        this.landSquash *= Math.exp(-dt * 7);
      } else if (this.selfVisual.body.scale.y !== 1) {
        this.selfVisual.body.scale.set(1, 1, 1);
      }
      this.selfVisual.setBoosting(this.selfBoosting());
      this.selfVisual.updateFlame(now);
    }
    for (const car of this.ai) {
      if (car.visual && car.active) {
        this.placeVisual(
          car.visual, car.x, car.y, car.z, car.heading + car.yawOffset, car.wheelSpin, 0, 0,
          Math.atan(slopeAt(car.s, this.mapId)),
          groundHeightAt(car.s, car.lateral, this.mapId),
        );
        car.visual.setBoosting(car.boosting);
        car.visual.updateFlame(now);
      }
    }
    for (const car of this.remotes.values()) {
      if (car.visual) {
        const remoteS = car.state.progress + GRID_S;
        this.placeVisual(
          car.visual, car.x, car.y, car.z, car.heading + car.yawOffset, car.wheelSpin, 0, 0,
          Math.atan(slopeAt(remoteS, this.mapId)),
          elevationAt(remoteS, this.mapId),
        );
        car.visual.setBoosting(car.state.boosting);
        car.visual.updateFlame(now);
      }
    }

    // Camera.
    const speed = Math.abs(this.forwardSpeed());
    if (this.preview || (!this.userDrove && this.phase === "idle")) {
      if (!this.reducedMotion) this.orbitAngle += dt * (this.preview ? 0.22 : 0.3);
      const portrait = this.viewW < this.viewH;
      const dist = this.preview ? (portrait ? 17 : 9.5) : 14;
      const cx = this.x + Math.cos(this.orbitAngle) * dist;
      const cz = this.z + Math.sin(this.orbitAngle) * dist;
      camera.position.lerp(
        new THREE.Vector3(cx, this.y + (this.preview ? (portrait ? 5.5 : 4.0) : 6.2), cz),
        1 - Math.exp(-3.2 * dt),
      );
      // Aim below the car in preview so it sits in the upper half of the
      // screen, clear of the garage bottom sheet on phones.
      camera.lookAt(this.x, this.y + (this.preview ? (portrait ? -6.0 : -0.6) : 1.0), this.z);
    } else {
      if (speed > 5) this.camYawOffset *= Math.exp(-0.55 * (1 / 60));
      const dist = this.camHigh ? 17 : 11.5 + speed * 0.05;
      const height = (this.camHigh ? 11 : 5.3) + this.camPitchOffset * 9;
      const backAngle = this.heading + Math.PI + this.camYawOffset;
      const desired = new THREE.Vector3(
        this.x + Math.cos(backAngle) * dist,
        Math.max(2.2, height) + this.y,
        this.z + Math.sin(backAngle) * dist,
      );
      camera.position.lerp(desired, 1 - Math.exp(-4.6 / 60));
      const look = new THREE.Vector3(
        this.x + Math.cos(this.heading) * 6,
        1.3 + this.y,
        this.z + Math.sin(this.heading) * 6,
      );
      if (this.shake > 0.003) {
        look.x += (Math.random() - 0.5) * this.shake;
        look.y += (Math.random() - 0.5) * this.shake * 0.7;
        this.shake *= Math.exp(-7 / 60);
      }
      camera.lookAt(look);
    }
    const targetFov = this.input.boost && this.effectiveThrottle() && speed > 20 ? 64 : 55;
    if (Math.abs(camera.fov - targetFov) > 0.05) {
      camera.fov += (targetFov - camera.fov) * 0.07;
      camera.updateProjectionMatrix();
    }
    renderer.render(scene, camera);
  }

  private render2d(now: number): void {
    const g = this.ctx2d!;
    const canvas = this.canvas!;
    const dpr = this.pixelRatio();
    const w = this.viewW;
    const h = this.viewH;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = "#7ec850";
    g.fillRect(0, 0, w, h);
    const scale = Math.min(w, h) / 105;
    const toScreen = (x: number, z: number): [number, number] => [
      w / 2 + (x - this.x) * scale,
      h / 2 + (z - this.z) * scale,
    ];
    // Trees.
    for (const dot of this.dots2d) {
      const [sx, sy] = toScreen(dot.x, dot.z);
      if (sx < -30 || sy < -30 || sx > w + 30 || sy > h + 30) continue;
      g.fillStyle = "rgba(29,58,20,0.18)";
      g.beginPath();
      g.arc(sx + 3, sy + 3, dot.r * scale, 0, Math.PI * 2);
      g.fill();
      g.fillStyle = dot.c;
      g.beginPath();
      g.arc(sx, sy, dot.r * scale, 0, Math.PI * 2);
      g.fill();
    }
    // Road.
    const strokeLoop = (offset: number, width: number, color: string, dash: number[] = []) => {
      g.strokeStyle = color;
      g.lineWidth = width * scale;
      g.setLineDash(dash.map((d) => d * scale));
      g.beginPath();
      track.samples.forEach((sm, i) => {
        const [sx, sy] = toScreen(sm.x + sm.nx * offset, sm.z + sm.nz * offset);
        if (i === 0) g.moveTo(sx, sy);
        else g.lineTo(sx, sy);
      });
      g.closePath();
      g.stroke();
      g.setLineDash([]);
    };
    strokeLoop(0, ROAD_HALF_WIDTH * 2 + 1.2, "#a8a29a");
    strokeLoop(0, ROAD_HALF_WIDTH * 2, "#c98d54");
    strokeLoop(ROAD_HALF_WIDTH - 0.35, 0.7, "#f5f1e6");
    strokeLoop(-ROAD_HALF_WIDTH + 0.35, 0.7, "#f5f1e6");
    strokeLoop(0, 0.45, "#f5f1e6", [2.2, 4.8]);
    // Guardrails: red/cream segments at the road edge (same shared
    // segment list as the 3D beams and both physics backends).
    g.lineWidth = Math.max(2, 0.38 * scale);
    g.lineCap = "round";
    for (const seg of guardrailSegments(this.mapId)) {
      const [ax, ay] = toScreen(seg.ax, seg.az);
      const [bx, by] = toScreen(seg.bx, seg.bz);
      if (
        (ax < -40 && bx < -40) || (ax > w + 40 && bx > w + 40) ||
        (ay < -40 && by < -40) || (ay > h + 40 && by > h + 40)
      ) {
        continue;
      }
      g.strokeStyle = seg.index % 2 === 0 ? "#e8452c" : "#f5f1e6";
      g.beginPath();
      g.moveTo(ax, ay);
      g.lineTo(bx, by);
      g.stroke();
    }
    // Drift tire marks over the road surface.
    this.marks.draw2d(g, toScreen, scale, now);
    // Start line.
    {
      const sm = track.at(0);
      const [ax, ay] = toScreen(sm.x + sm.nx * ROAD_HALF_WIDTH, sm.z + sm.nz * ROAD_HALF_WIDTH);
      const [bx, by] = toScreen(sm.x - sm.nx * ROAD_HALF_WIDTH, sm.z - sm.nz * ROAD_HALF_WIDTH);
      g.strokeStyle = "#1c1c22";
      g.lineWidth = 2.2 * scale;
      g.beginPath();
      g.moveTo(ax, ay);
      g.lineTo(bx, by);
      g.stroke();
    }
    if (this.mapId === "obstacle") {
      // Fixed ramps at home; knockable props at their live positions.
      for (const o of OBSTACLES) {
        if (o.kind !== "ramp") continue;
        const sm = track.at(o.s);
        const [ox, oy] = toScreen(sm.x + sm.nx * o.lateral, sm.z + sm.nz * o.lateral);
        g.fillStyle = "#ffc93c";
        g.beginPath();
        g.arc(ox, oy, Math.max(3, o.radius * scale), 0, Math.PI * 2);
        g.fill();
        g.strokeStyle = "#ffffff";
        g.lineWidth = 1.5;
        g.stroke();
      }
      const propColors = {
        barrier: "#e8452c",
        cone: "#ff6a2a",
        tire: "#f5f1e6",
        crate: "#b07a45",
        barrel: "#2c7be8",
      } as const;
      for (const p of this.props.props) {
        const [ox, oy] = toScreen(p.pos.x, p.pos.z);
        if (ox < -30 || oy < -30 || ox > w + 30 || oy > h + 30) continue;
        g.fillStyle = "rgba(29,58,20,0.25)";
        g.beginPath();
        g.arc(ox + 2, oy + 3, Math.max(3, Math.min(p.spec.radius, 1.1) * scale), 0, Math.PI * 2);
        g.fill();
        g.fillStyle = propColors[p.kind];
        g.beginPath();
        g.arc(ox, oy, Math.max(3, Math.min(p.spec.radius, 1.1) * scale), 0, Math.PI * 2);
        g.fill();
        g.strokeStyle = "#ffffff";
        g.lineWidth = 1.5;
        g.stroke();
      }
    }
    const drawCar = (
      x: number,
      z: number,
      heading: number,
      color: string,
      name: string,
      bubble: string | null,
      isSelf: boolean,
      carId: string = "seal",
      boosting = false,
    ) => {
      const [sx, sy] = toScreen(x, z);
      g.save();
      g.translate(sx, sy);
      g.rotate(heading);
      if (boosting) {
        // Nitro flame: orange outer + blue core triangles at the tail.
        const bw0 = carById(carId).length * scale;
        const flicker = 0.85 + 0.3 * Math.abs(Math.sin(now / 37 + x));
        for (const [len, half, fill] of [
          [1.5 * flicker, 0.34, "rgba(255,122,42,0.85)"],
          [0.95 * flicker, 0.2, "rgba(46,168,255,0.9)"],
        ] as const) {
          g.fillStyle = fill;
          for (const side of [-1, 1]) {
            g.beginPath();
            g.moveTo(-bw0 / 2, side * 0.55 * scale - half * scale);
            g.lineTo(-bw0 / 2 - len * scale, side * 0.55 * scale);
            g.lineTo(-bw0 / 2, side * 0.55 * scale + half * scale);
            g.closePath();
            g.fill();
          }
        }
      }
      g.fillStyle = "rgba(29,58,20,0.3)";
      g.beginPath();
      g.ellipse(2, 3, 2.1 * scale, 1.25 * scale, 0, 0, Math.PI * 2);
      g.fill();
      g.fillStyle = color;
      const bw = carById(carId).length * scale;
      const bh = 1.85 * scale;
      g.beginPath();
      g.roundRect(-bw / 2, -bh / 2, bw, bh, 0.55 * scale);
      g.fill();
      g.fillStyle = "#22303c";
      g.beginPath();
      g.roundRect(-0.25 * scale, -0.72 * scale, 1.5 * scale, 1.44 * scale, 0.4 * scale);
      g.fill();
      g.fillStyle = "#fff3b0";
      g.fillRect(bw / 2 - 0.32 * scale, -bh / 2 + 0.18 * scale, 0.26 * scale, 0.42 * scale);
      g.fillRect(bw / 2 - 0.32 * scale, bh / 2 - 0.6 * scale, 0.26 * scale, 0.42 * scale);
      if (isSelf) {
        g.strokeStyle = "#ffffff";
        g.lineWidth = 2;
        g.beginPath();
        g.roundRect(-bw / 2 - 3, -bh / 2 - 3, bw + 6, bh + 6, 0.7 * scale);
        g.stroke();
      }
      g.restore();
      g.font = "bold 12px system-ui, sans-serif";
      g.textAlign = "center";
      const label = bubble ? `${name} ${bubble}` : name;
      const tw = g.measureText(label).width + 14;
      g.fillStyle = "rgba(20,32,43,0.72)";
      g.beginPath();
      g.roundRect(sx - tw / 2, sy - 2.6 * scale - 12, tw, 19, 9);
      g.fill();
      g.fillStyle = "#f5f1e6";
      g.fillText(label, sx, sy - 2.6 * scale + 2);
    };
    for (const car of this.ai) {
      if (car.active) {
        drawCar(car.x, car.z, car.heading + car.yawOffset, car.color, car.name, null, false, car.carId, car.boosting);
      }
    }
    for (const car of this.remotes.values()) {
      const bubble =
        car.bubbleUntil > now
          ? car.state.emojiAt >= car.state.hornAt && car.state.emoji
            ? car.state.emoji
            : "叭！"
          : null;
      drawCar(car.x + car.offsetX, car.z + car.offsetZ, car.heading + car.yawOffset, car.state.color, car.state.nickname, bubble, false, car.state.car, car.state.boosting);
    }
    const selfBubble =
      this.selfBubbleUntil > now
        ? this.emojiAt >= this.hornAt && this.emoji
          ? this.emoji
          : "叭！"
        : null;
    drawCar(this.x, this.z, this.heading, this.selfColor, this.selfName, selfBubble, true, this.selfCarId, this.selfBoosting());
    void canvas;
  }

  // ---- HUD ---------------------------------------------------------------------

  private hudState(now: number): HudState {
    const rows: RacerRow[] = [
      {
        id: "self",
        name: this.selfName,
        color: this.selfColor,
        lap: this.currentLap(),
        progress: this.progress(),
        finished: this.phase === "finished",
        finishMs: this.finishMs,
        isSelf: true,
        isAI: false,
        x: this.x,
        z: this.z,
        heading: this.heading,
      },
    ];
    for (const car of this.remotes.values()) {
      rows.push({
        id: car.state.playerId,
        name: car.state.nickname,
        color: car.state.color,
        lap: car.state.lap,
        progress: car.state.progress,
        finished: car.state.finished,
        finishMs: car.state.finishMs,
        isSelf: false,
        isAI: false,
        x: car.x,
        z: car.z,
        heading: car.heading,
      });
    }
    for (const car of this.ai) {
      if (!car.active) continue;
      const progress = car.s - car.startS;
      rows.push({
        id: `ai-${car.name}`,
        name: car.name,
        color: car.color,
        lap: clamp(Math.floor((progress + car.startS) / track.length) + 1, 1, TOTAL_LAPS),
        progress,
        finished: car.finished,
        finishMs: car.finishMs,
        isSelf: false,
        isAI: true,
        x: car.x,
        z: car.z,
        heading: car.heading,
      });
    }
    rows.sort((a, b) => {
      if (a.finished && b.finished) return (a.finishMs ?? 0) - (b.finishMs ?? 0);
      if (a.finished) return -1;
      if (b.finished) return 1;
      return b.progress - a.progress;
    });
    const rank = rows.findIndex((r) => r.isSelf) + 1;
    // Power-gauge value: revs jump the moment throttle is applied
    // (even held against the countdown), then climb with speed;
    // nitro pins it to full, coasting/braking lets it fall back.
    const boosting = this.selfBoosting();
    const speedFrac = clamp(
      Math.abs(this.forwardSpeed()) / carPhysics(carById(this.selfCarId)).boostSpeed,
      0,
      1,
    );
    const throttle =
      this.effectiveThrottle() && !this.preview && this.phase !== "finished";
    const power = boosting ? 1 : throttle ? 0.42 + 0.53 * speedFrac : speedFrac * 0.3;
    const raceMs =
      this.phase === "racing"
        ? Math.round(now - this.raceStartAt)
        : this.phase === "finished"
          ? this.finishMs
          : null;
    return {
      mode: this.mode,
      diagnostic: this.diagnostic,
      speedKmh: Math.round(Math.abs(this.forwardSpeed()) * 3.6),
      lap: this.currentLap(),
      totalLaps: TOTAL_LAPS,
      raceMs,
      lastLapMs: this.lapTimes[this.lapTimes.length - 1] ?? null,
      bestLapMs: this.lapTimes.length ? Math.min(...this.lapTimes) : null,
      rank,
      racers: rows,
      humanCount: this.humanCount,
      fps: Math.round(this.fpsEma),
      drawCalls: this.renderer ? this.renderer.info.render.drawCalls : 0,
      triangles: this.renderer ? this.renderer.info.render.triangles : 0,
      phase: this.phase,
      countdown: this.phase === "countdown" ? this.lastCountdownShown : null,
      finishMs: this.finishMs,
      wrongWay: this.wrongWay && this.phase === "racing",
      offTrack: this.offTrack,
      boosting,
      power: Math.round(power * 1000) / 1000,
      drifting: this.drifting,
      paused: this.paused,
      practiceMs: this.practiceStartAt ? Math.max(0, now - this.practiceStartAt) : 0,
      distanceM: this.distanceM,
      topSpeedKmh: this.topSpeedKmh,
      autoThrottle: this.autoThrottle,
      syncDelayMs:
        this.lastSnapshotAt > 0 && now - this.lastSnapshotAt < 1500
          ? Math.round(this.interpDelayMs + this.snapIntervalEma / 2)
          : null,
      quality: this.quality,
      pixelRatio: Math.round(this.pixelRatio() * 100) / 100,
      msaa: this.msaaOn,
      shadowMap: this.shadowMapOn ? QUALITY_TIERS[this.quality].shadowMap : 0,
      backend: this.mode === "3d" ? this.backend : null,
      physics: this.rapier ? "rapier" : "arcade",
      modelCache: modelCacheStats().source,
    };
  }

  // ---- audio ---------------------------------------------------------------------

  ensureAudio(): void {
    if (this.audio) {
      if (this.audio.state === "suspended") void this.audio.resume();
      return;
    }
    try {
      const ctx = new AudioContext();
      this.audio = ctx;
      const osc = ctx.createOscillator();
      osc.type = "sawtooth";
      osc.frequency.value = 55;
      const filter = ctx.createBiquadFilter();
      filter.type = "lowpass";
      filter.frequency.value = 420;
      const gain = ctx.createGain();
      gain.gain.value = 0;
      osc.connect(filter).connect(gain).connect(ctx.destination);
      osc.start();
      this.engineOsc = osc;
      this.engineGain = gain;
    } catch {
      this.audio = null;
    }
  }

  private updateEngineSound(): void {
    if (!this.audio || !this.engineOsc || !this.engineGain) return;
    const speed = Math.abs(this.forwardSpeed());
    const target = this.muted ? 0 : 0.018 + Math.min(0.05, speed * 0.0016);
    this.engineGain.gain.setTargetAtTime(target, this.audio.currentTime, 0.09);
    this.engineOsc.frequency.setTargetAtTime(
      52 + speed * 4.4 + (this.effectiveThrottle() ? 14 : 0),
      this.audio.currentTime,
      0.07,
    );
  }

  private tone(freq: number, dur: number, volume: number, type: OscillatorType, delay = 0): void {
    if (!this.audio || this.muted) return;
    const ctx = this.audio;
    const osc = ctx.createOscillator();
    osc.type = type;
    osc.frequency.value = freq;
    const gain = ctx.createGain();
    const start = ctx.currentTime + delay;
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(volume, start + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + dur);
    osc.connect(gain).connect(ctx.destination);
    osc.start(start);
    osc.stop(start + dur + 0.05);
  }

  private beep(freq: number, dur: number, volume: number): void {
    this.tone(freq, dur, volume, "square");
  }

  private chime(): void {
    this.tone(1046, 0.16, 0.12, "sine");
    this.tone(1568, 0.22, 0.1, "sine", 0.09);
  }

  private fanfare(): void {
    [523, 659, 784, 1046].forEach((f, i) => this.tone(f, 0.34, 0.16, "triangle", i * 0.14));
  }

  private playHorn(volume: number): void {
    if (volume <= 0.01) return;
    this.tone(392, 0.38, volume, "square");
    this.tone(494, 0.38, volume * 0.85, "square");
  }

  private thud(strength = 1): void {
    if (!this.audio || this.muted) return;
    const ctx = this.audio;
    const buffer = ctx.createBuffer(1, ctx.sampleRate * 0.12, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < data.length; i++) {
      data[i] = (Math.random() * 2 - 1) * (1 - i / data.length);
    }
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.value = 180 + strength * 320;
    const gain = ctx.createGain();
    gain.gain.value = 0.5 * strength;
    src.connect(filter).connect(gain).connect(ctx.destination);
    src.start();
  }
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

