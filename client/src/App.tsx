// 多人互动赛车游戏 — HUD, room join panel, touch controls and the
// WebSocket room sync (client/src/game/net.ts) around the game engine.

import {
  Component,
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { actionFields } from "@hatch/space-sdk/fields" with { type: "macro" };
import type { Actions } from "../../server/src/actions";
import {
  Game,
  QUALITY_ORDER,
  QUALITY_TIERS,
  type HudState,
  type InputState,
  type QualityTier,
  type RacerRow,
  type RemotePlayerState,
} from "./game/engine";
import {
  RaceNet,
  type MapId,
  type NetChannel,
  type NetPlayer,
  type NetStats,
  type NetStatus,
} from "./game/net";
import { OBSTACLES, elevationAt, formatMs, trackAtFor, trackGeometryFor } from "./game/track";
import {
  CARS,
  applyCarCatalog,
  carById,
  isCarId,
  onCarCatalogChange,
  resolveCarId,
  type CarId,
} from "./game/cars";
import { api } from "./api";
import { MultiTouchTracker, type TouchSourceKind } from "./game/touchInput";

const FIELDS = actionFields<typeof Actions>();
const EMOJIS = ["😀", "😡", "👍", "💨"];
const EMOJI_LABELS = ["开心", "生气", "点赞", "加速"];

// Minimap / map-thumbnail geometry per map, derived from the same baked
// splines the physics and world renderer use, so each little circuit
// matches its road shape and can never drift from it.
interface MapGeo {
  path: string;
  start: [number, number];
  point: (x: number, z: number) => [number, number];
  obstaclePoints: Array<{ x: number; y: number; kind: string }>;
  mountainSegments: Array<{ d: string; stroke: string }>;
  peakPoints: Array<[number, number]>;
}

function buildMapGeo(id: MapId): MapGeo {
  const { samples, length } = trackGeometryFor(id);
  const bounds = samples.reduce(
    (b, s) => ({
      minX: Math.min(b.minX, s.x),
      maxX: Math.max(b.maxX, s.x),
      minZ: Math.min(b.minZ, s.z),
      maxZ: Math.max(b.maxZ, s.z),
    }),
    { minX: Infinity, maxX: -Infinity, minZ: Infinity, maxZ: -Infinity },
  );
  const pad = 9;
  const point = (x: number, z: number): [number, number] => {
    const w = bounds.maxX - bounds.minX + pad * 2;
    const h = bounds.maxZ - bounds.minZ + pad * 2;
    return [
      ((x - bounds.minX + pad) / w) * 100,
      ((bounds.maxZ - z + pad) / h) * 100,
    ];
  };
  const path =
    samples
      .filter((_, i) => i % 6 === 0)
      .map((s, i) => {
        const [x, y] = point(s.x, s.z);
        return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ") + " Z";
  const start = point(samples[0]!.x, samples[0]!.z);

  // Obstacle markers at their real (s, lateral) spots on this circuit.
  const obstaclePoints =
    id === "obstacle"
      ? OBSTACLES.map((o) => {
          const sm = trackAtFor(id, o.frac * length);
          const [x, y] = point(sm.x + sm.nx * o.lateral, sm.z + sm.nz * o.lateral);
          return { x, y, kind: o.kind };
        })
      : [];

  // Mountain road tinted segment by segment with its real elevation,
  // plus markers on the highest crests.
  const mountainSegments: MapGeo["mountainSegments"] = [];
  const peakPoints: Array<[number, number]> = [];
  if (id === "mountain") {
    const step = 10;
    const n = samples.length;
    for (let i = 0; i < n; i += step) {
      const a = samples[i]!;
      const b = samples[(i + step) % n]!;
      const [ax, ay] = point(a.x, a.z);
      const [bx, by] = point(b.x, b.z);
      const elev =
        (elevationAt(a.s, "mountain", length) + elevationAt(b.s, "mountain", length)) / 2;
      mountainSegments.push({
        d: `M${ax.toFixed(1)},${ay.toFixed(1)} L${bx.toFixed(1)},${by.toFixed(1)}`,
        stroke: elevationColor(elev),
      });
    }
    const steps = 180;
    const elevs = Array.from({ length: steps }, (_, i) =>
      elevationAt((i / steps) * length, "mountain", length),
    );
    const maxima: Array<{ i: number; elev: number }> = [];
    for (let i = 0; i < steps; i++) {
      const e = elevs[i]!;
      if (e < 9) continue;
      let isMax = true;
      for (let k = -6; k <= 6; k++) {
        if (k !== 0 && elevs[(i + k + steps) % steps]! > e) {
          isMax = false;
          break;
        }
      }
      if (isMax) maxima.push({ i, elev: e });
    }
    maxima.sort((a, b) => b.elev - a.elev);
    for (const m of maxima) {
      if (peakPoints.length >= 3) break;
      const sm = trackAtFor(id, (m.i / steps) * length);
      const pt = point(sm.x, sm.z);
      if (peakPoints.every(([px, py]) => Math.hypot(px - pt[0], py - pt[1]) > 26)) {
        peakPoints.push(pt);
      }
    }
  }

  return { path, start, point, obstaclePoints, mountainSegments, peakPoints };
}

function lerpColor(a: [number, number, number], b: [number, number, number], t: number): string {
  const c = a.map((v, i) => Math.round(v + (b[i]! - v) * t));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

/** Dirt lowland → rocky brown-grey → pale summit, by road height. */
function elevationColor(elev: number): string {
  const t = Math.min(1, Math.max(0, elev / 14));
  return t < 0.55
    ? lerpColor([201, 141, 84], [141, 124, 104], t / 0.55)
    : lerpColor([141, 124, 104], [238, 243, 246], (t - 0.55) / 0.45);
}

const MAP_GEO: Record<MapId, MapGeo> = {
  classic: buildMapGeo("classic"),
  obstacle: buildMapGeo("obstacle"),
  mountain: buildMapGeo("mountain"),
};

function loadSaved(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function save(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch {
    // storage unavailable; identity just won't persist
  }
}

/** Overlay error boundary: a render throw in HUD/panels (finish
    standings, lobby rows…) must not unmount the whole app — that
    disposed the game, closed the socket and ejected the player from
    the room mid-race. The canvas and net connection live outside
    this boundary and keep running; the fallback offers a retry that
    re-renders the overlays in place. */
class OverlayBoundary extends Component<
  { children: ReactNode },
  { failed: boolean }
> {
  override state = { failed: false };

  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true };
  }

  override componentDidCatch(err: unknown): void {
    console.error("overlay render failed", err);
  }

  override render(): ReactNode {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="absolute inset-x-0 bottom-0 z-50 flex justify-center p-3 pb-safe-offset-24">
        <div className="race-sheet race-panel-in w-full max-w-[20rem] rounded-[1.2rem] p-4 text-center">
          <p className="text-[15px] font-black">界面出了点问题</p>
          <p className="mt-1 text-[12px] font-semibold text-white/55">
            比赛和房间连接还在，点下面恢复界面，不用刷新页面。
          </p>
          <button
            type="button"
            className="race-primary race-btn mt-3 min-h-11 w-full rounded-xl px-3 py-2 text-[15px] font-black text-white"
            onClick={() => this.setState({ failed: false })}
          >
            恢复界面
          </button>
        </div>
      </div>
    );
  }
}

/** First-visit car: a player with no saved pick gets a random car and
    color from the full garage, so a room of newcomers isn't all Simon
    buggies. The identity effect persists the pick on mount, so later
    visits keep it; players with a saved car keep theirs untouched.
    Computed once so the carId and color state initializers agree. */
let initialPick: { carId: CarId; color: string } | null = null;
function initialCarPick(): { carId: CarId; color: string } {
  if (initialPick) return initialPick;
  const saved = loadSaved("race-car");
  if (saved) {
    const id = resolveCarId(saved);
    initialPick = {
      carId: id,
      color: loadSaved(`race-color-${id}`) ?? carById(id).colors[0]!.hex,
    };
  } else {
    const spec = CARS[Math.floor(Math.random() * CARS.length)]!;
    const paint = spec.colors[Math.floor(Math.random() * spec.colors.length)]!;
    initialPick = { carId: spec.id, color: paint.hex };
  }
  return initialPick;
}

/** Random Chinese nickname for a new player: a racing-flavoured head
    plus a role tail (20 x 18 = 360 combos, all four characters).
    The player can edit it freely in the room panel or tap the dice
    to draw another; whatever they end up with is saved and kept. */
const NICKNAME_HEADS = [
  "疾风", "闪电", "烈焰", "极速", "追风", "夜行", "狂飙", "飞驰",
  "破晓", "逐光", "雷霆", "流星", "旋风", "赤焰", "寒冰", "晨曦",
  "星辰", "沧海", "青山", "乘风",
] as const;
const NICKNAME_TAILS = [
  "车手", "骑士", "猎手", "飞侠", "浪子", "达人", "新星", "旅人",
  "行者", "勇者", "少年", "少女", "小子", "高手", "之王", "传说",
  "萌新", "团长",
] as const;

function randomNickname(exclude = ""): string {
  let name = exclude;
  while (name === exclude) {
    const head = NICKNAME_HEADS[Math.floor(Math.random() * NICKNAME_HEADS.length)]!;
    const tail = NICKNAME_TAILS[Math.floor(Math.random() * NICKNAME_TAILS.length)]!;
    name = head + tail;
  }
  return name;
}

/** Nicknames the game itself used to seed before random names: the
    account display name 山本イツキ， then a hardcoded 兔哥 that the
    identity effect auto-saved for every first-time visitor. A saved
    copy of either (without the migrated flag the identity effect now
    writes) was never chosen by the player, so it is replaced with a
    random name once; a player who types 兔哥 themselves afterwards
    keeps it, because the flag is already set by then. */
function isLegacyDefaultNickname(name: string): boolean {
  return name === "兔哥" || /山本|イツキ/.test(name);
}

function toRemote(p: NetPlayer): RemotePlayerState {
  return {
    playerId: p.id,
    nickname: p.name,
    color: p.color,
    car: p.car,
    x: p.x,
    y: p.y,
    z: p.z,
    heading: p.heading,
    speed: p.speed,
    lap: p.lap,
    progress: p.progress,
    boosting: p.boosting,
    drifting: p.drifting,
    racing: true,
    finished: false,
    finishMs: null,
    hornAt: 0,
    emoji: "",
    emojiAt: 0,
  };
}

/** Roster order = join order. Server ids increase per join, so sorting
    by id gives every client the same stable order. Snapshot player
    order itself is NOT stable (server-side map iteration), and feeding
    it straight to the lobby list made rows swap places at snapshot rate — the
    visible text flicker. This order also assigns grid slots: a
    player's index here is their slot in the human starting column. */
function comparePlayerId(a: string, b: string): number {
  const na = Number(a);
  const nb = Number(b);
  if (a.trim() !== "" && b.trim() !== "" && Number.isFinite(na) && Number.isFinite(nb)) {
    return na - nb;
  }
  return a < b ? -1 : a > b ? 1 : 0;
}

function sortRoster(players: NetPlayer[]): NetPlayer[] {
  return [...players].sort((a, b) => comparePlayerId(a.id, b.id));
}

const MAP_CARDS: Array<{ id: MapId; name: string; desc: string }> = [
  { id: "classic", name: "经典肾形", desc: "加长葫芦弯道 · 平坦土路纯拼速度" },
  { id: "obstacle", name: "障碍赛", desc: "加长S弯发夹弯 · 撞飞路障 · 跳台起飞" },
  { id: "mountain", name: "山地赛", desc: "盘山连环弯 · 波澜起伏少直道" },
];

const MAP_THUMB_BG: Record<MapId, string> = {
  classic: "linear-gradient(150deg, #7cc653 0%, #4f9a38 100%)",
  obstacle: "linear-gradient(150deg, #6fb84a 0%, #478c34 100%)",
  mountain: "linear-gradient(150deg, #82b05a 0%, #527a3e 100%)",
};

/** Programmatic top-down thumbnail of the circuit for the map picker:
    grass, kerbed dirt road, start dot, plus each map's signature —
    real obstacle spots, or elevation-tinted road with peak markers. */
function MapThumb({ id, selected }: { id: MapId; selected: boolean }) {
  const geo = MAP_GEO[id];
  return (
    <span
      aria-hidden="true"
      className={`relative block h-14 w-14 shrink-0 overflow-hidden rounded-lg border ${
        selected ? "border-[#b8f135]/80" : "border-white/18"
      }`}
      style={{ background: MAP_THUMB_BG[id] }}
    >
      <svg viewBox="0 0 100 100" className="h-full w-full" preserveAspectRatio="xMidYMid meet">
        {/* Infield trees */}
        <g fill="#2f7a2e" opacity="0.45">
          <circle cx="40" cy="42" r="4.4" />
          <circle cx="59" cy="57" r="5" />
          <circle cx="47" cy="63" r="3.6" />
          <circle cx="61" cy="39" r="3.4" />
        </g>
        {/* Kerb, then the road itself */}
        <path d={geo.path} fill="none" stroke="#f5f1e6" strokeWidth="13" strokeLinejoin="round" opacity="0.85" />
        {id === "mountain" ? (
          geo.mountainSegments.map((seg, i) => (
            <path
              key={i}
              d={seg.d}
              fill="none"
              stroke={seg.stroke}
              strokeWidth="10.5"
              strokeLinecap="round"
            />
          ))
        ) : (
          <path d={geo.path} fill="none" stroke="#c98d54" strokeWidth="10.5" strokeLinejoin="round" />
        )}
        {/* Centre dashes */}
        <path
          d={geo.path}
          fill="none"
          stroke="#fff8e8"
          strokeWidth="1.3"
          strokeDasharray="3.5 3"
          opacity="0.75"
        />
        {id === "obstacle" &&
          geo.obstaclePoints.map((p, i) =>
            p.kind === "barrier" ? (
              <rect
                key={i}
                x={p.x - 4.4}
                y={p.y - 2.2}
                width="8.8"
                height="4.4"
                rx="1"
                fill="#e8452c"
                stroke="#ffffff"
                strokeWidth="0.9"
              />
            ) : p.kind === "cone" ? (
              <polygon
                key={i}
                points={`${p.x},${p.y - 4.6} ${p.x - 4.2},${p.y + 3.6} ${p.x + 4.2},${p.y + 3.6}`}
                fill="#ff8a3c"
                stroke="#ffffff"
                strokeWidth="0.9"
                strokeLinejoin="round"
              />
            ) : p.kind === "tire" ? (
              <circle
                key={i}
                cx={p.x}
                cy={p.y}
                r="4"
                fill="#1c242c"
                stroke="#f5f1e6"
                strokeWidth="1.1"
              />
            ) : (
              <polygon
                key={i}
                points={`${p.x},${p.y - 3.6} ${p.x + 5.2},${p.y} ${p.x},${p.y + 3.6} ${p.x - 5.2},${p.y}`}
                fill="#45ddff"
                stroke="#ffffff"
                strokeWidth="0.9"
                strokeLinejoin="round"
              />
            ),
          )}
        {id === "mountain" &&
          geo.peakPoints.map(([x, y], i) => (
            <polygon
              key={i}
              points={`${x},${y - 5.8} ${x - 5.4},${y + 4.2} ${x + 5.4},${y + 4.2}`}
              fill="#ffffff"
              stroke="rgba(16,29,40,0.35)"
              strokeWidth="0.8"
              strokeLinejoin="round"
            />
          ))}
        {/* Start / finish */}
        <circle
          cx={geo.start[0]}
          cy={geo.start[1]}
          r="2.6"
          fill="#ffffff"
          stroke="#101d28"
          strokeWidth="1.1"
        />
      </svg>
      {selected && (
        <span className="pointer-events-none absolute inset-0 rounded-lg ring-2 ring-[#b8f135]/70 ring-inset" />
      )}
    </span>
  );
}

/** Identity of a lobby row: only these fields may repaint it. */
function rosterSig(players: NetPlayer[]): string {
  return players
    .map((pl) => `${pl.id}|${pl.name}|${pl.car}|${pl.color.toLowerCase()}|${pl.ready ? 1 : 0}`)
    .join(";");
}

// Is this a phone/tablet the player drives by touch? Touch controls,
// the compact mobile HUD and auto-throttle follow this: mobile gets
// all three, PC gets none (manual W/arrow throttle, full HUD).
// Three signals, in order:
// 1. Mobile UA — decisive even when an Android in-app webview reports
//    a fine pointer (must still count as mobile, or there is no way
//    to drive). iPadOS Safari sends a desktop Macintosh UA, so a
//    Macintosh UA with multi-touch counts as iPad.
// 2. Coarse primary pointer (finger-first device).
// 3. Touch points on a small screen. Touch points alone are not
//    enough: a touchscreen laptop reports them with a mouse as the
//    primary pointer on a large screen and must count as PC.
function detectTouch(): boolean {
  if (typeof window === "undefined") return false;
  const ua = navigator.userAgent || "";
  if (
    /Android|iPhone|iPod|iPad|HarmonyOS|Mobile|Tablet|webOS|BlackBerry|IEMobile|Opera Mini/i.test(
      ua,
    )
  ) {
    return true;
  }
  if (/Macintosh/i.test(ua) && navigator.maxTouchPoints > 1) return true;
  if (window.matchMedia("(pointer: coarse)").matches) return true;
  const touchPoints = navigator.maxTouchPoints > 0 || "ontouchstart" in window;
  if (!touchPoints) return false;
  return Math.min(window.screen.width, window.screen.height) <= 540;
}

/** Horizontal strip scrolling: press-and-drag (mouse/pen), native touch
    swipe, side arrows and vertical-wheel-to-horizontal.
    The drag only engages after the pointer moves past an 8px threshold
    and pointer capture is taken only at that moment — a plain click
    (press + release in place, however shaky) is never captured,
    intercepted or suppressed, so card onClick always selects. Only the
    click trailing a real drag is swallowed, via a one-shot capture
    listener armed on drag end. Touch pointers are left to native
    overflow scrolling (touch-pan-x), which cancels pointer events and
    suppresses the trailing click itself; a light tap stays a click. */
function useStripScroll(active: boolean) {
  const ref = useRef<HTMLDivElement>(null);
  const [edges, setEdges] = useState({ left: false, right: true });

  const syncEdges = useCallback(() => {
    const el = ref.current;
    if (!el) return;
    const max = el.scrollWidth - el.clientWidth;
    setEdges({ left: el.scrollLeft > 20, right: el.scrollLeft < max - 20 });
  }, []);

  useEffect(() => {
    if (!active) return;
    const el = ref.current;
    if (!el) return;
    syncEdges();
    // Vertical wheel over the strip scrolls it sideways; a non-passive
    // listener is required to stop the sheet behind from scrolling too.
    // Only when the strip can actually move that way, so wheel at the
    // ends still scrolls the sheet. This never intercepts clicks.
    const onWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
      const max = el.scrollWidth - el.clientWidth;
      if (max <= 0) return;
      const next = Math.min(max, Math.max(0, el.scrollLeft + e.deltaY));
      if (next === el.scrollLeft) return;
      e.preventDefault();
      el.scrollLeft = next;
    };
    el.addEventListener("wheel", onWheel, { passive: false });

    interface Drag {
      id: number;
      startX: number;
      startScroll: number;
      engaged: boolean;
      lastX: number;
      lastT: number;
      velocity: number;
    }
    let drag: Drag | null = null;
    let suppressClickUntil = 0;
    let momentumRaf = 0;
    const stopMomentum = () => {
      if (momentumRaf) cancelAnimationFrame(momentumRaf);
      momentumRaf = 0;
    };
    const onPointerDown = (e: PointerEvent) => {
      if (e.pointerType === "touch") return;
      if (e.pointerType === "mouse" && e.button !== 0) return;
      stopMomentum();
      drag = {
        id: e.pointerId,
        startX: e.clientX,
        startScroll: el.scrollLeft,
        engaged: false,
        lastX: e.clientX,
        lastT: performance.now(),
        velocity: 0,
      };
    };
    const onPointerMove = (e: PointerEvent) => {
      if (!drag || e.pointerId !== drag.id) return;
      const dx = e.clientX - drag.startX;
      if (!drag.engaged) {
        if (Math.abs(dx) <= 8) return;
        drag.engaged = true;
        el.setPointerCapture(e.pointerId);
        el.style.scrollSnapType = "none";
        el.style.cursor = "grabbing";
      }
      e.preventDefault();
      const now = performance.now();
      const dt = Math.max(1, now - drag.lastT);
      drag.velocity = ((drag.lastX - e.clientX) / dt) * 16;
      drag.lastX = e.clientX;
      drag.lastT = now;
      el.scrollLeft = drag.startScroll - dx;
    };
    const endDrag = (e: PointerEvent) => {
      if (!drag || e.pointerId !== drag.id) return;
      const wasEngaged = drag.engaged;
      const velocity = drag.velocity;
      drag = null;
      if (!wasEngaged) return;
      el.style.scrollSnapType = "";
      el.style.cursor = "";
      suppressClickUntil = performance.now() + 350;
      if (
        Math.abs(velocity) > 1 &&
        !window.matchMedia("(prefers-reduced-motion: reduce)").matches
      ) {
        let v = velocity;
        const step = () => {
          v *= 0.94;
          if (Math.abs(v) < 0.4) {
            momentumRaf = 0;
            return;
          }
          el.scrollLeft += v;
          momentumRaf = requestAnimationFrame(step);
        };
        momentumRaf = requestAnimationFrame(step);
      }
    };
    const onClickCapture = (e: MouseEvent) => {
      if (performance.now() < suppressClickUntil) {
        e.preventDefault();
        e.stopPropagation();
        suppressClickUntil = 0;
      }
    };
    el.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", endDrag);
    window.addEventListener("pointercancel", endDrag);
    el.addEventListener("click", onClickCapture, true);
    const ro = new ResizeObserver(syncEdges);
    ro.observe(el);
    return () => {
      el.removeEventListener("wheel", onWheel);
      el.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", endDrag);
      window.removeEventListener("pointercancel", endDrag);
      el.removeEventListener("click", onClickCapture, true);
      stopMomentum();
      ro.disconnect();
    };
  }, [active, syncEdges]);

  const scrollByCards = useCallback((dir: 1 | -1) => {
    ref.current?.scrollBy({ left: dir * 190, behavior: "smooth" });
  }, []);

  return { ref, edges, scrollByCards, onScroll: syncEdges };
}

export function App() {
  const containerRef = useRef<HTMLDivElement>(null);
  const gameRef = useRef<Game | null>(null);
  const netRef = useRef<RaceNet | null>(null);
  const toastTimer = useRef<number | undefined>(undefined);
  const lastHornAt = useRef(0);
  const lastEmojiAt = useRef(0);

  const [hud, setHud] = useState<HudState | null>(null);
  const hudRef = useRef<HudState | null>(null);
  hudRef.current = hud;
  const [toast, setToast] = useState("");
  const [nickname, setNickname] = useState(() => {
    // New player (nothing saved) or a legacy auto-seeded default:
    // draw a random Chinese nickname. A name the player actually
    // saved is kept as-is. The identity effect below persists the
    // result plus the migrated flag, so the draw happens once.
    const saved = loadSaved("race-nickname")?.trim();
    if (!saved) return randomNickname();
    if (isLegacyDefaultNickname(saved) && loadSaved("race-nickname-migrated") !== "1") {
      return randomNickname();
    }
    return saved;
  });
  // Name shown/sent when the input is cleared mid-edit: the name this
  // session started with, never a hardcoded default shared by everyone.
  const fallbackNicknameRef = useRef(nickname);
  const displayNickname = nickname.trim() || fallbackNicknameRef.current;
  const [roomInput, setRoomInput] = useState(() => {
    const saved = loadSaved("race-room");
    return saved && saved !== "public" ? saved : "";
  });
  const [roomCode, setRoomCode] = useState(() => loadSaved("race-room") ?? "public");
  const [carId, setCarId] = useState<CarId>(() => initialCarPick().carId);
  // Bumps when the SQLite vehicle catalog replaces the bundled
  // defaults, so the garage re-renders from the live CARS array.
  const [, setCatalogTick] = useState(0);
  const [color, setColor] = useState(() => initialCarPick().color);
  // Screen + independent panels: home (main interface, not in a room),
  // lobby (in a room, waiting), race. The garage （选车） and room
  // （开房间/加入房间） panels open and close independently of each
  // other and of the room connection — changing car in the lobby
  // never leaves the room. panel=null shows the main entries (home)
  // or the lobby itself.
  const [step, setStep] = useState<"home" | "lobby" | "race">("home");
  const [panel, setPanel] = useState<"garage" | "map" | "room" | null>(null);
  const [lobbyPlayers, setLobbyPlayers] = useState<NetPlayer[]>([]);
  const [selfId, setSelfId] = useState("");
  const [ready, setReady] = useState(false);
  const [mapId, setMapId] = useState<MapId>(() => {
    const saved = loadSaved("race-map");
    return saved === "obstacle" || saved === "mountain" ? saved : "classic";
  });
  const [quality, setQuality] = useState<QualityTier>(() => {
    const saved = loadSaved("race-quality");
    return saved === "smooth" || saved === "fine" ? saved : "balanced";
  });
  const [helpOpen, setHelpOpen] = useState(false);
  const [paused, setPaused] = useState(false);
  const [practice, setPractice] = useState(false);
  const [practiceSummary, setPracticeSummary] = useState<{
    ms: number;
    distanceM: number;
    topSpeedKmh: number;
    bestLapMs: number | null;
  } | null>(null);
  const pausedRef = useRef(false);
  pausedRef.current = paused;
  const [muted, setMuted] = useState(false);
  const [netStatus, setNetStatus] = useState<NetStatus>("closed");
  const [netError, setNetError] = useState("");
  // Position-sync channel: WebTransport datagrams when available,
  // WebSocket fallback otherwise. Shown in the HUD status panel.
  const [netChannel, setNetChannel] = useState<NetChannel>("ws");
  // Live WS/WT metrics for the always-on key-metrics bar (FPS comes
  // from the engine HUD). Polled at 2Hz — packet-rate callbacks would
  // re-render the whole HUD at snapshot rate for a 10px readout.
  const [netStats, setNetStats] = useState<NetStats | null>(null);
  useEffect(() => {
    const tick = () => setNetStats(netRef.current?.stats() ?? null);
    tick();
    const timer = window.setInterval(tick, 500);
    return () => window.clearInterval(timer);
  }, []);
  // Play mode: local (default — solo race / free practice, never
  // connects to the sync server, zero bandwidth) vs online (explicit
  // 开房间/加入房间）. Not persisted: every load defaults to local so
  // merely opening the game never touches the server.
  const [mode, setMode] = useState<"local" | "online">("local");
  // Position sync actually running (online room with >1 player),
  // reported by RaceNet's bandwidth gate.
  const [syncActive, setSyncActive] = useState(false);
  const [isTouch, setIsTouch] = useState(detectTouch);
  const [isFullscreen, setIsFullscreen] = useState(false);
  // Re-detect on rotation / resize / pointer change (foldables,
  // split-screen, plugging in a mouse) so the layout follows the
  // device instead of freezing at first paint.
  useEffect(() => {
    const update = () => setIsTouch(detectTouch());
    const mq = window.matchMedia("(pointer: coarse)");
    mq.addEventListener?.("change", update);
    window.addEventListener("resize", update);
    window.addEventListener("orientationchange", update);
    return () => {
      mq.removeEventListener?.("change", update);
      window.removeEventListener("resize", update);
      window.removeEventListener("orientationchange", update);
    };
  }, []);
  useEffect(() => {
    const update = () => setIsFullscreen(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", update);
    update();
    return () => document.removeEventListener("fullscreenchange", update);
  }, []);
  // Auto-throttle is mobile-only, default ON there: no throttle button
  // to hold, right thumb steers, left thumb owns nitro/reverse; reverse
  // overrides it and releasing brake resumes. Persisted, toggleable in
  // the garage (switch renders on touch devices only). PC never
  // auto-runs: manual W/arrow throttle, no switch, and a desktop
  // session never overwrites the saved mobile preference.
  const [autoThrottle, setAutoThrottle] = useState(() => {
    const saved = loadSaved("race-auto-throttle");
    return saved != null ? saved === "1" : isTouch;
  });
  const autoThrottleActive = isTouch && autoThrottle;

  const identityRef = useRef({ nickname, roomCode, color, carId });
  identityRef.current = { nickname, roomCode, color, carId };
  const stepRef = useRef(step);
  stepRef.current = step;
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const readyRef = useRef(ready);
  readyRef.current = ready;
  /** True after the first welcome of this page session: a later one
      is a reconnect (new server id, same room seat to restore). */
  const welcomedRef = useRef(false);
  const panelRef = useRef(panel);
  panelRef.current = panel;
  const lobbySigRef = useRef("");
  const lastLobbySyncAtRef = useRef(0);
  const lobbyPlayersRef = useRef<NetPlayer[]>([]);
  const selfIdRef = useRef("");
  const startFallbackRef = useRef<number | undefined>(undefined);
  const beginRaceRef = useRef<(map?: MapId) => void>(() => {});
  const mapIdRef = useRef<MapId>(mapId);

  // HUD is the source of truth for quality (auto-degrade changes it too).
  useEffect(() => {
    if (hud?.quality) setQuality(hud.quality);
  }, [hud?.quality]);

  const showToast = useCallback((text: string) => {
    setToast(text);
    window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(""), 2600);
  }, []);

  /** Mobile fullscreen toggle. iPhone Safari and some in-app
      webviews refuse element fullscreen — say so instead of
      failing silently, and point at the home-screen route. */
  const toggleFullscreen = useCallback(async () => {
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else if (document.documentElement.requestFullscreen) {
        await document.documentElement.requestFullscreen({
          navigationUI: "hide",
        } as FullscreenOptions);
      } else {
        showToast("当前浏览器不支持全屏，可添加到主屏幕打开");
      }
    } catch {
      showToast("全屏被浏览器拒绝，可添加到主屏幕打开");
    }
  }, [showToast]);

  // Lobby roster from welcome/join/leave/snapshot. Snapshots arrive at
  // 60Hz with unstable player order, so: sort into join order first,
  // commit only when the visible roster (set/name/car/color) actually
  // changed, and reuse the previous object for every unchanged player
  // so memoized rows never repaint. Also derives this player's grid
  // slot from their roster index — a joiner not yet in the list takes
  // the slot after everyone present (they hold the newest id).
  const syncLobbyPlayers = useCallback((players: NetPlayer[]) => {
    lastLobbySyncAtRef.current = performance.now();
    const sorted = sortRoster(players);
    const selfIdx = sorted.findIndex((pl) => pl.id === selfIdRef.current);
    gameRef.current?.setGridSlot(selfIdx >= 0 ? selfIdx : sorted.length);
    const sig = rosterSig(sorted);
    if (sig === lobbySigRef.current) return;
    lobbySigRef.current = sig;
    const prevById = new Map(lobbyPlayersRef.current.map((pl) => [pl.id, pl]));
    const merged = sorted.map((pl) => {
      const prev = prevById.get(pl.id);
      return prev &&
        prev.name === pl.name &&
        prev.car === pl.car &&
        prev.color.toLowerCase() === pl.color.toLowerCase() &&
        prev.ready === pl.ready
        ? prev
        : pl;
    });
    lobbyPlayersRef.current = merged;
    setLobbyPlayers(merged);
  }, []);

  // Create the game once.
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const game = new Game(container, {
      onHud: setHud,
      onToast: showToast,
      // Human-hit prediction -> server adjudication over WS. In
      // local mode netRef has no connection and this is a no-op
      // (there are no remote humans to hit anyway).
      onHitReport: (report) => netRef.current?.sendHit(report),
    });
    gameRef.current = game;
    game.setIdentity(identityRef.current.nickname, identityRef.current.color, identityRef.current.carId);
    game.setMap(mapIdRef.current);
    game.setPreview(true);
    void game.init();
    return () => {
      game.dispose();
      gameRef.current = null;
    };
  }, [showToast]);

  // Vehicle catalog: the bundled cars.json defaults render first;
  // then the SQLite-backed catalog (listCars) replaces them if the
  // editor saved anything server-side. On the public site there is
  // no actions endpoint — the fetch fails quietly and the bundled
  // defaults stay, which is exactly the pre-editor behavior.
  useEffect(() => {
    const off = onCarCatalogChange(() => {
      setCatalogTick((t) => t + 1);
      gameRef.current?.refreshSelfCar();
      // The saved pick may have been deleted from the catalog.
      if (!isCarId(identityRef.current.carId)) {
        const first = CARS[0]!;
        setCarId(first.id);
        setColor(first.colors[0]!.hex);
      }
    });
    let cancelled = false;
    api
      .listCars({})
      .then((res) => {
        if (!cancelled) applyCarCatalog(res.cars.map((entry) => entry.config));
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
      off();
    };
  }, []);

  // Auto-throttle: apply to the engine + persist the garage toggle.
  // Declared after game creation so the mount run reaches the engine.
  useEffect(() => {
    gameRef.current?.setAutoThrottle(autoThrottleActive);
    // Only touch devices own this preference; a desktop session must
    // not overwrite a saved mobile choice with its default.
    if (isTouch) save("race-auto-throttle", autoThrottle ? "1" : "0");
  }, [autoThrottle, autoThrottleActive, isTouch]);

  // Keep identity applied + persisted. The migrated flag marks that
  // any legacy seeded default has been replaced, so a 兔哥 saved from
  // here on is one the player typed themselves and must be kept.
  useEffect(() => {
    const name = nickname.trim() || fallbackNicknameRef.current;
    gameRef.current?.setIdentity(name, color, carId);
    // Announce car + paint on the reliable channel (stored by RaceNet
    // and re-sent on welcome if not connected yet), so the room sees
    // the right car in the lobby immediately — not the join default,
    // and not only after position sync opens.
    netRef.current?.sendIdentity(carId, color);
    save("race-nickname", name);
    save("race-nickname-migrated", "1");
    save("race-car", carId);
    save(`race-color-${carId}`, color);
  }, [nickname, color, carId]);

  // Room code is remembered as typed, even before joining, so closing
  // and reopening the room panel (or the game) keeps it.
  useEffect(() => {
    save("race-room", roomInput.trim() || "public");
  }, [roomInput]);

  // Room sync: snapshot in at 60Hz, own state out at 60Hz over
  // WebTransport datagrams (50Hz on the WebSocket fallback; the exact
  // cadence is scheduled inside RaceNet). All of it only while the
  // room holds more than one player — RaceNet's bandwidth gate keeps
  // a solo lobby silent, and local mode never connects at all.
  useEffect(() => {
    const net = new RaceNet({
      onWelcome: (id, _serverColor, _room, players, receivedAt, map) => {
        // Player-chosen car color wins; it rides along in every state
        // report, and remote cars are painted from the snapshot color.
        const reconnected = welcomedRef.current;
        welcomedRef.current = true;
        setSelfId(id);
        selfIdRef.current = id;
        if (stepRef.current === "race") {
          // Mid-race reconnect: the race state (map, lap, progress)
          // is local and must survive untouched. The server welcome
          // carries no map; adopting anything here rebuilt the world
          // under the moving car. Just re-seat and keep driving.
          if (reconnected) showToast("已重新连上房间，继续比赛");
        } else if (map) {
          // Map picked in the map panel before joining: if we turn out
          // to be the host (earliest in the room), keep it and sync it
          // to the room via {t:'map'}; otherwise the room's map wins
          // and non-hosts only ever see it read-only.
          const sorted = sortRoster(players);
          const amHost = sorted.length === 0 || sorted[0]!.id === id;
          if (amHost && mapIdRef.current !== map) {
            gameRef.current?.setMap(mapIdRef.current);
            net.sendMap(mapIdRef.current);
          } else {
            mapIdRef.current = map;
            setMapId(map);
            save("race-map", map);
            gameRef.current?.setMap(map);
          }
        } else {
          // Server sent no map (current Go server): keep the local
          // pick. If we are host, publish it so late joiners align;
          // the start broadcast carries the map to everyone anyway.
          const sorted = sortRoster(players);
          const amHost = sorted.length === 0 || sorted[0]!.id === id;
          if (amHost) net.sendMap(mapIdRef.current);
          if (reconnected) showToast("已重新连上房间");
        }
        // Ready state lives on the server per connection; a reconnect
        // is a fresh connection, so re-assert it or the lobby waits
        // on a player who already readied.
        if (readyRef.current && stepRef.current === "lobby") {
          net.sendReady(true);
        }
        syncLobbyPlayers(players);
        gameRef.current?.applyRemotePlayers(players.map(toRemote), id, receivedAt);
      },
      onSnapshot: (players, receivedAt) => {
        // The lobby list only needs car/color/ready changes, which the
        // reliable join/leave/ready events already deliver instantly;
        // re-sorting + signature-checking the roster at the full 60Hz
        // snapshot rate is pure waste, so snapshot-driven refreshes
        // throttle to 4Hz. Remote-car positions stay at full rate.
        if (receivedAt - lastLobbySyncAtRef.current >= 250) {
          syncLobbyPlayers(players);
        }
        gameRef.current?.applyRemotePlayers(players.map(toRemote), net.selfId, receivedAt);
      },
      onJoin: (player) => {
        syncLobbyPlayers([
          ...lobbyPlayersRef.current.filter((pl) => pl.id !== player.id),
          player,
        ]);
      },
      onLeave: (id) => {
        const remaining = lobbyPlayersRef.current.filter((pl) => pl.id !== id);
        syncLobbyPlayers(remaining);
        // Remove their car now: if the room drops to one player the
        // sync gate closes and no further snapshot would clear it.
        gameRef.current?.applyRemotePlayers(
          remaining.map(toRemote),
          net.selfId,
          performance.now(),
        );
      },
      onReady: (id, isReady) => {
        syncLobbyPlayers(
          lobbyPlayersRef.current.map((pl) =>
            pl.id === id ? { ...pl, ready: isReady } : pl,
          ),
        );
      },
      // Reliable car/paint announcement: lobby row and the 3D remote
      // car update at once, whichever channel carries positions.
      onIdentity: (id, car, color) => {
        syncLobbyPlayers(
          lobbyPlayersRef.current.map((pl) =>
            pl.id === id ? { ...pl, car, color } : pl,
          ),
        );
        gameRef.current?.setRemoteIdentity(id, car, color);
      },
      onMap: (_id, map) => {
        // Never rebuild the world under a running race: a map event
        // arriving mid-race (host reconnect re-publishing, replay) is
        // recorded for the next race only via the start broadcast.
        if (stepRef.current === "race") return;
        mapIdRef.current = map;
        setMapId(map);
        gameRef.current?.setMap(map);
      },
      onStart: (_id, map) => {
        // Unified start: only the waiting lobby reacts, so a start in a
        // room you already left (or while free-driving) can't yank you.
        if (stepRef.current === "lobby") beginRaceRef.current(map ?? undefined);
      },
      onEmote: (id, emoji) => gameRef.current?.remoteEmote(id, emoji),
      onHorn: (id) => gameRef.current?.remoteHorn(id),
      // Server-authoritative hit impulse: correct the local
      // prediction so both drivers take the identical velocity change.
      onHit: (hit) => gameRef.current?.applyAuthoritativeHit(hit),
      onChannel: setNetChannel,
      onSyncActive: setSyncActive,
      onStatus: (status, message) => {
        setNetStatus(status);
        if (status === "error") {
          setNetError(message ?? "连接被拒绝");
          showToast(message ?? "连接被拒绝");
        } else if (status === "connected") {
          setNetError("");
        }
      },
    });
    netRef.current = net;
    // Seed own identity so the welcome handler can announce it the
    // moment a room connection lands.
    net.sendIdentity(identityRef.current.carId, identityRef.current.color);
    // No connection until the player picks a room and joins it — while
    // choosing a car they are not in any room yet, and the send loop
    // skips building state fields entirely until connected.
    // Driven by requestAnimationFrame so reports leave right after the
    // physics frame that produced them (a setInterval drifts against
    // the render clock and adds up to a frame of extra latency);
    // RaceNet's deadline schedule holds the 60/50Hz cadence. A 1s
    // fallback keeps a heartbeat going while the tab is hidden and
    // rAF is suspended.
    let raf = 0;
    const sendOwnState = () => {
      const game = gameRef.current;
      if (!game || !net.syncing) return;
      const f = game.syncFields();
      net.sendState({
        x: f.x,
        y: f.y,
        z: f.z,
        heading: f.heading,
        speed: f.speed,
        lap: f.lap,
        progress: f.progress,
        car: identityRef.current.carId,
        color: identityRef.current.color,
        boosting: f.boosting,
        drifting: f.drifting,
      });
    };
    const loop = () => {
      raf = requestAnimationFrame(loop);
      sendOwnState();
    };
    loop();
    const heartbeat = window.setInterval(sendOwnState, 1000);
    // Poke an immediate reconnect when the network returns or the tab
    // becomes visible again — background timers are suspended on
    // mobile, so the scheduled backoff may not fire for a long time.
    const poke = () => net.pokeReconnect();
    const onVisible = () => {
      if (document.visibilityState === "visible") poke();
    };
    window.addEventListener("online", poke);
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      cancelAnimationFrame(raf);
      window.clearInterval(heartbeat);
      window.removeEventListener("online", poke);
      document.removeEventListener("visibilitychange", onVisible);
      net.dispose();
      netRef.current = null;
    };
  }, [showToast, syncLobbyPlayers]);

  /** Room panel -> join (or create) the room and wait in the lobby.
      This is the one explicit action that connects to the sync
      server; even then, state sync stays off until a second player
      is in the room (RaceNet bandwidth gate). */
  const joinRoom = useCallback(() => {
    const next = roomInput.trim() || "public";
    const name = identityRef.current.nickname.trim() || fallbackNicknameRef.current;
    setMode("online");
    setRoomCode(next);
    selfIdRef.current = "";
    setReady(false);
    syncLobbyPlayers([]);
    setSelfId("");
    netRef.current?.connect(next, name);
    setStep("lobby");
    setPanel(null);
    showToast(next === "public" ? "已进入公共房间等待大厅" : `已进入房间「${next}」等待大厅`);
  }, [roomInput, showToast, syncLobbyPlayers]);

  /** Leave the room entirely, back to the main interface, optionally
      with one panel already open. */
  const exitToHome = useCallback(
    (openPanel: "garage" | "map" | "room" | null) => {
      window.clearTimeout(startFallbackRef.current);
      welcomedRef.current = false;
      netRef.current?.disconnect();
      // Leaving a room returns to the local default: fully offline
      // until the player explicitly opens/joins a room again. (The
      // room panel may reopen right away, but nothing connects
      // until 开房间/加入房间 is pressed.)
      setMode("local");
      setSyncActive(false);
      selfIdRef.current = "";
      setReady(false);
      syncLobbyPlayers([]);
      setSelfId("");
      gameRef.current?.setPaused(false);
      setPaused(false);
      setPracticeSummary(null);
      // Drop remote cars so a following local race/practice is clean.
      gameRef.current?.applyRemotePlayers([], "", performance.now());
      gameRef.current?.parkAtGrid();
      gameRef.current?.setPreview(true);
      setStep("home");
      setPanel(openPanel);
      setHelpOpen(false);
    },
    [syncLobbyPlayers],
  );

  const selectCar = useCallback((id: CarId) => {
    setCarId(id);
    setColor(loadSaved(`race-color-${id}`) ?? carById(id).colors[0]!.hex);
  }, []);

  const cycleCar = useCallback(
    (dir: 1 | -1) => {
      const idx = CARS.findIndex((c) => c.id === identityRef.current.carId);
      const next = CARS[(idx + dir + CARS.length) % CARS.length]!;
      selectCar(next.id);
    },
    [selectCar],
  );

  // Garage strip: arrows/wheel scroll it; cards select via native click.
  const carStrip = useStripScroll(panel === "garage");

  /** Open the garage panel in place — home or lobby, the room
      connection (if any) stays up while changing car. */
  const openGarage = useCallback(() => setPanel("garage"), []);
  /** Exit a race/practice entirely back to the main interface.
      Car/map changes only happen before a race or back in the
      lobby, never straight out of a running race. */
  const exitToMain = useCallback(() => exitToHome(null), [exitToHome]);

  const doHorn = useCallback(() => {
    // Pointer + touch events can both fire for one tap on Android.
    const now = performance.now();
    if (now - lastHornAt.current < 350) return;
    lastHornAt.current = now;
    gameRef.current?.ensureAudio();
    gameRef.current?.horn();
    netRef.current?.sendHorn();
  }, []);

  const doEmoji = useCallback((emoji: string) => {
    const now = performance.now();
    if (now - lastEmojiAt.current < 350) return;
    lastEmojiAt.current = now;
    gameRef.current?.ensureAudio();
    gameRef.current?.sendEmoji(emoji);
    netRef.current?.sendEmote(emoji);
  }, []);

  /** Enter the countdown. Called from the server start broadcast (the
      whole lobby at once), or locally as a fallback. */
  const beginRace = useCallback((map?: MapId) => {
    window.clearTimeout(startFallbackRef.current);
    const game = gameRef.current;
    if (!game) return;
    const raceMap = map ?? mapIdRef.current;
    mapIdRef.current = raceMap;
    setMapId(raceMap);
    game.setMap(raceMap);
    game.ensureAudio();
    game.setPreview(false);
    game.startRace();
    setPractice(false);
    setPaused(false);
    setPracticeSummary(null);
    setStep("race");
    setPanel(null);
    setHelpOpen(false);
  }, []);
  beginRaceRef.current = beginRace;

  /** Local mode race: solo vs AI, no room, no connection at all. */
  const startLocalRace = useCallback(() => {
    setMode("local");
    beginRace();
  }, [beginRace]);

  /** Lobby start button (host only, enabled once everyone is ready —
      enforced by the button state). The server broadcasts start back
      to everyone (sender included); if that never arrives (offline /
      old server) fall back to starting locally, so a solo player is
      never stuck in the lobby. */
  const requestStart = useCallback(() => {
    if (netStatus === "connected") {
      netRef.current?.sendStart(mapIdRef.current);
      window.clearTimeout(startFallbackRef.current);
      startFallbackRef.current = window.setTimeout(() => {
        if (stepRef.current === "lobby") beginRace();
      }, 1200);
    } else {
      beginRace();
    }
  }, [netStatus, beginRace]);

  const toggleReady = useCallback(() => {
    setReady((prev) => {
      netRef.current?.sendReady(!prev);
      return !prev;
    });
  }, []);

  /** Map pick from the map panel: before joining it is a local
      pre-pick (kept + broadcast if we become host); in the lobby
      only the host may change it, synced via {t:'map'}; during a
      race the panel is unreachable and this no-ops. */
  const pickMap = useCallback((map: MapId) => {
    if (stepRef.current === "race") return;
    if (stepRef.current === "lobby") {
      const sorted = sortRoster(lobbyPlayersRef.current);
      const amHost =
        !netRef.current?.connected ||
        sorted.length === 0 ||
        sorted[0]!.id === selfIdRef.current;
      if (!amHost) return;
    }
    mapIdRef.current = map;
    setMapId(map);
    save("race-map", map);
    gameRef.current?.setMap(map);
    netRef.current?.sendMap(map);
  }, []);

  /** Finish/pause -> back to the waiting lobby for the next race.
      Ready resets: the next race needs a fresh all-ready. In local
      mode there is no lobby, so this exits to the main interface. */
  const backToLobby = useCallback(() => {
    if (modeRef.current === "local") {
      exitToHome(null);
      return;
    }
    setPaused(false);
    setPracticeSummary(null);
    gameRef.current?.setPaused(false);
    setReady(false);
    netRef.current?.sendReady(false);
    gameRef.current?.parkAtGrid();
    gameRef.current?.setPreview(true);
    setStep("lobby");
    setPanel(null);
  }, [exitToHome]);

  const freeDrive = useCallback(() => {
    // Free practice never connects: from home it is pure local play
    // (zero bandwidth). From the lobby / finish panel the room
    // connection the player already chose stays up, and the sync
    // gate still keeps a solo room silent.
    if (stepRef.current === "home") setMode("local");
    const game = gameRef.current;
    if (!game) return;
    game.ensureAudio();
    game.setPreview(false);
    game.freeDrive();
    setPractice(true);
    setPaused(false);
    setPracticeSummary(null);
    setStep("race");
    setPanel(null);
  }, []);

  const togglePause = useCallback(() => {
    if (stepRef.current !== "race") return;
    const next = !pausedRef.current;
    setPaused(next);
    gameRef.current?.setPaused(next);
  }, []);

  const restartFromPause = useCallback(() => {
    setPaused(false);
    gameRef.current?.setPaused(false);
    if (practice) {
      gameRef.current?.parkAtGrid();
      gameRef.current?.setPreview(false);
      gameRef.current?.freeDrive();
    } else {
      beginRace();
    }
  }, [practice, beginRace]);

  const endPractice = useCallback(() => {
    setPaused(false);
    gameRef.current?.setPaused(false);
    gameRef.current?.clearInput();
    setPracticeSummary({
      ms: hudRef.current?.practiceMs ?? 0,
      distanceM: hudRef.current?.distanceM ?? 0,
      topSpeedKmh: hudRef.current?.topSpeedKmh ?? 0,
      bestLapMs: hudRef.current?.bestLapMs ?? null,
    });
  }, []);

  // Keyboard controls.
  useEffect(() => {
    const keyMap: Record<string, keyof InputState> = {
      KeyW: "up",
      ArrowUp: "up",
      KeyS: "down",
      ArrowDown: "down",
      KeyA: "left",
      ArrowLeft: "left",
      KeyD: "right",
      ArrowRight: "right",
      ControlLeft: "boost",
      ControlRight: "boost",
      ShiftLeft: "drift",
      ShiftRight: "drift",
    };
    const isTyping = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      return t != null && (t.tagName === "INPUT" || t.tagName === "TEXTAREA");
    };
    const down = (e: KeyboardEvent) => {
      if (isTyping(e)) return;
      if ((e.code === "Escape" || e.code === "KeyP") && !e.repeat) {
        if (stepRef.current === "race" && hudRef.current?.phase !== "finished") {
          e.preventDefault();
          togglePause();
        }
        return;
      }
      if (pausedRef.current) return;
      if (stepRef.current !== "race") {
        if (panelRef.current === "garage") {
          if (e.code === "ArrowLeft" || e.code === "KeyA") cycleCar(-1);
          else if (e.code === "ArrowRight" || e.code === "KeyD") cycleCar(1);
        }
        return;
      }
      const game = gameRef.current;
      if (!game) return;
      const mapped = keyMap[e.code];
      if (mapped) {
        e.preventDefault();
        game.ensureAudio();
        game.setInput({ [mapped]: true });
        return;
      }
      if (e.repeat) return;
      if (e.code === "Space") {
        e.preventDefault();
        game.ensureAudio();
        game.queueJump();
      } else if (e.code === "KeyH") {
        doHorn();
      } else if (e.code === "KeyR") {
        game.respawn();
      } else if (e.code === "KeyC") {
        game.toggleCamera();
      } else if (e.code.startsWith("Digit")) {
        const idx = Number(e.code.slice(5)) - 1;
        const emoji = EMOJIS[idx];
        if (emoji) doEmoji(emoji);
      }
    };
    const up = (e: KeyboardEvent) => {
      const mapped = keyMap[e.code];
      if (mapped) gameRef.current?.setInput({ [mapped]: false });
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, [doHorn, doEmoji, cycleCar, togglePause]);

  // Incoming call / app switch / screen lock: release every control so
  // throttle or steering never sticks on when the player comes back.
  useEffect(() => {
    const reset = () => gameRef.current?.clearInput();
    const onVisibility = () => {
      if (document.visibilityState === "hidden") reset();
    };
    window.addEventListener("blur", reset);
    window.addEventListener("pagehide", reset);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("blur", reset);
      window.removeEventListener("pagehide", reset);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, []);

  const menuOpen = step !== "race";
  const spec = carById(carId);
  const mapCard = MAP_CARDS.find((c) => c.id === mapId) ?? MAP_CARDS[0]!;
  const phase = hud?.phase ?? "idle";
  const racing = phase === "racing" || phase === "countdown";
  const carIndex = Math.max(0, CARS.findIndex((c) => c.id === carId));
  const roomLabel =
    mode === "local" ? "本地单人" : roomCode === "public" ? "公共房间" : roomCode;
  const syncDelayLabel =
    hud?.syncDelayMs != null ? ` · 同步 ~${hud.syncDelayMs}ms` : "";
  const playerCount = lobbyPlayers.length || hud?.humanCount || 1;
  const connectionLabel =
    netStatus === "connected"
      ? syncActive
        ? `已连接 · ${playerCount} 人 · ${netChannel === "wt" ? "WT" : "WS"} 同步中${syncDelayLabel}`
        : `已连接 · ${playerCount} 人 · 等待加入 · 未同步`
      : netStatus === "connecting"
        ? "连接中…"
        : netStatus === "reconnecting"
          ? "断线重连中…"
          : netStatus === "error"
            ? netError || "连接被拒绝"
            : mode === "local"
              ? "本地模式 · 未联网"
              : step === "home"
                ? "未连接 · 开房间后加入"
                : "已断开";
  const connectionTone =
    netStatus === "connected"
      ? syncActive
        ? "bg-emerald-400"
        : "bg-[#ffc93c]"
      : mode === "local" && netStatus === "closed"
        ? "bg-[#45ddff]"
        : netStatus === "error" || netStatus === "closed"
          ? "bg-red-400"
          : "bg-[#ffc93c]";
  // Key-metrics bar segments: FPS (engine) + WS/WT state and the
  // measured snapshot rate of whichever channel carries positions.
  // Touch gets terse values so the pill fits between the minimap and
  // the leaderboard on a 360px phone; desktop spells the states out.
  const fpsValue = hud?.fps ?? null;
  const snapHz = netStats?.snapHz ?? null;
  const wsMetric: MetricSegment = (() => {
    if (netStatus === "connected") {
      return syncActive && netChannel === "ws"
        ? {
            label: "WS",
            value: snapHz != null ? (isTouch ? `${snapHz}Hz` : `同步中 ${snapHz}Hz`) : "同步中",
            dot: "bg-emerald-400",
            tone: "text-emerald-300",
          }
        : { label: "WS", value: isTouch ? "已连" : "已连接", dot: "bg-emerald-400", tone: "text-emerald-300" };
    }
    if (netStatus === "connecting")
      return { label: "WS", value: "连接中", dot: "bg-[#ffc93c]", tone: "text-[#ffd970]" };
    if (netStatus === "reconnecting")
      return { label: "WS", value: "重连中", dot: "bg-[#ffc93c]", tone: "text-[#ffd970]" };
    if (netStatus === "error")
      return { label: "WS", value: isTouch ? "拒绝" : "被拒绝", dot: "bg-red-400", tone: "text-red-300" };
    return mode === "local"
      ? { label: "WS", value: "本地", dot: "bg-[#45ddff]", tone: "text-[#a5ecff]" }
      : { label: "WS", value: "未连接", dot: "bg-white/35", tone: "text-white/55" };
  })();
  const wtMetric: MetricSegment = (() => {
    const wt = netStats?.wt ?? "off";
    if (syncActive && netChannel === "wt")
      return {
        label: "WT",
        value: snapHz != null ? (isTouch ? `${snapHz}Hz` : `同步中 ${snapHz}Hz`) : "同步中",
        dot: "bg-[#45ddff]",
        tone: "text-[#a5ecff]",
      };
    if (wt === "connecting")
      return { label: "WT", value: "连接中", dot: "bg-[#ffc93c]", tone: "text-[#ffd970]" };
    if (wt === "retry")
      return {
        label: "WT",
        value: isTouch ? "重试" : "重试中·走WS",
        dot: "bg-[#ff9f43]",
        tone: "text-[#ffd3a3]",
      };
    if (wt === "given-up")
      return {
        label: "WT",
        value: isTouch ? "不可用" : "不可用·走WS",
        dot: "bg-[#ff9f43]",
        tone: "text-[#ffd3a3]",
      };
    if (wt === "unsupported")
      return { label: "WT", value: "不支持", dot: "bg-white/35", tone: "text-white/55" };
    // Off: solo online room is standby (gate opens with player 2);
    // local mode never opens it at all.
    return netStatus === "connected"
      ? { label: "WT", value: "待机", dot: "bg-[#ffc93c]", tone: "text-[#ffd970]" }
      : { label: "WT", value: isTouch ? "未开" : "未开启", dot: "bg-white/35", tone: "text-white/55" };
  })();
  const metricSegments: MetricSegment[] = [
    {
      label: "FPS",
      value: fpsValue != null ? String(fpsValue) : "--",
      dot:
        fpsValue == null
          ? "bg-white/35"
          : fpsValue >= 50
            ? "bg-[#b8f135]"
            : fpsValue >= 30
              ? "bg-[#ffc93c]"
              : "bg-red-400",
      tone:
        fpsValue == null
          ? "text-white/55"
          : fpsValue >= 50
            ? "text-[#d8ff8a]"
            : fpsValue >= 30
              ? "text-[#ffd970]"
              : "text-red-300",
    },
    wsMetric,
    wtMetric,
    ...(syncActive && hud?.syncDelayMs != null
      ? [
          {
            label: isTouch ? "" : "延迟",
            value: `~${hud.syncDelayMs}ms`,
            dot: "bg-[#c9a7ff]",
            tone: "text-[#e2ccff]",
          } satisfies MetricSegment,
        ]
      : []),
  ];
  const racers = hud?.racers ?? [];
  // Mobile leaderboard is a slim strip: top 5 + yourself, so it
  // never eats the track view. Desktop keeps up to 8 rows.
  const visibleRacers = (() => {
    const cap = isTouch ? 6 : 8;
    if (racers.length <= cap) return racers.map((r, i) => ({ racer: r, rank: i + 1 }));
    const head = racers.slice(0, cap - 1).map((r, i) => ({ racer: r, rank: i + 1 }));
    const selfIdx = racers.findIndex((r) => r.isSelf);
    return [
      ...head,
      selfIdx >= cap - 1
        ? { racer: racers[selfIdx]!, rank: hud?.rank ?? selfIdx + 1 }
        : { racer: racers[cap - 1]!, rank: cap },
    ];
  })();
  // Gauge cluster values (engine-computed power load +
  // nitro state; needles animate between the 10Hz HUD updates).
  const powerValue = Math.min(1, Math.max(0, hud?.power ?? 0));
  // HUD badge: auto-throttle is armed while driving (not after finish,
  // when the engine stops applying it and the car coasts to a halt).
  const showAutoThrottle = autoThrottleActive && phase !== "finished";
  // Memoized so the 10Hz HUD re-render never rebuilds the lobby list;
  // combined with object reuse in syncLobbyPlayers and memoized rows,
  // a row's DOM only changes when that player actually changes. Self
  // is inserted at their sorted (join-order) position, not prepended,
  // so the host badge and row order stay put as snapshots arrive.
  const lobbyRoster: NetPlayer[] = useMemo(() => {
    const selfName = displayNickname;
    const existing = lobbyPlayers.find((pl) => pl.id === selfId);
    if (existing) {
      if (
        existing.name === selfName &&
        existing.color === color &&
        existing.car === carId &&
        existing.ready === ready
      ) {
        return lobbyPlayers;
      }
      return lobbyPlayers.map((pl) =>
        pl.id === selfId ? { ...pl, name: selfName, color, car: carId, ready } : pl,
      );
    }
    const selfEntry: NetPlayer = {
      id: selfId || "self",
      name: selfName,
      color,
      car: carId,
      x: 0, y: 0, z: 0, heading: 0, speed: 0, lap: 1, progress: 0, boosting: false, drifting: false, ready,
    };
    return sortRoster([...lobbyPlayers, selfEntry]);
  }, [lobbyPlayers, selfId, displayNickname, color, carId, ready]);

  const isHost = netStatus !== "connected" || lobbyRoster[0]?.id === (selfId || "self");
  const notReadyCount = lobbyRoster.filter((pl) => !pl.ready).length;
  const allReady = notReadyCount === 0;
  const canStart = isHost && (netStatus !== "connected" || allReady);

  // Desktop utility buttons: top of the left HUD column. Mobile gets
  // the compact text-button top bar below instead (pause / respawn /
  // camera / fullscreen) — sound & help live in the menu sheet, so
  // nothing extra covers the track while driving.
  const utilityButtons = (
    <>
      {step === "race" && phase !== "finished" && (
        <UtilityButton label={paused ? "继续" : "暂停（Esc）"} onClick={togglePause}>
          <Icon name={paused ? "play" : "pause"} className="h-4 w-4 text-[#ffc93c]" />
          {paused ? "继续" : "暂停"}
        </UtilityButton>
      )}
      {step === "race" && phase !== "finished" && (
        <UtilityButton
          label="复原到赛道中央（R）"
          onClick={() => {
            gameRef.current?.ensureAudio();
            gameRef.current?.respawn();
          }}
        >
          <Icon name="restart" className="h-4 w-4 text-[#45ddff]" />
          复原
        </UtilityButton>
      )}
      {/* No change-car / change-map entries while driving: both are
          pre-race (main interface / waiting lobby) only. */}
      <UtilityButton label="切换视角" onClick={() => gameRef.current?.toggleCamera()}>
        <Icon name="camera" className="h-4 w-4 text-[#45ddff]" />
        视角
      </UtilityButton>
      <UtilityButton
        label={muted ? "打开声音" : "静音"}
        onClick={() => {
          const next = !muted;
          setMuted(next);
          gameRef.current?.ensureAudio();
          gameRef.current?.setMuted(next);
        }}
      >
        <Icon name={muted ? "volumeOff" : "volume"} className="h-4 w-4 text-[#b8f135]" />
        {muted ? "静音中" : "声音"}
      </UtilityButton>
      <UtilityButton label="操作说明" onClick={() => setHelpOpen((v) => !v)}>
        <Icon name="help" className="h-4 w-4 text-white/78" />
        操作
      </UtilityButton>
    </>
  );

  // Mobile top controls are text buttons in one segmented glass bar:
  // 暂停 / 复原 / 视角 / 全屏 as words, no icons to decode mid-race.
  // Compact padding keeps the bar clear of the minimap (left) and
  // leaderboard (right) even on a 360px-wide phone.
  const mobileTopBtn =
    "race-btn race-touch-control flex h-8 items-center justify-center rounded-full px-2 text-[11px] font-black whitespace-nowrap hover:bg-white/10 active:bg-white/16";
  const mobileTopButtons = (
    <div className="race-glass flex items-center gap-0.5 rounded-full p-0.5">
      {step === "race" && phase !== "finished" && (
        <button
          type="button"
          aria-label={paused ? "继续" : "暂停"}
          className={`${mobileTopBtn} text-[#ffc93c]`}
          onClick={togglePause}
        >
          {paused ? "继续" : "暂停"}
        </button>
      )}
      {step === "race" && phase !== "finished" && (
        <button
          type="button"
          aria-label="复原到赛道中央"
          className={`${mobileTopBtn} text-[#45ddff]`}
          onClick={() => {
            gameRef.current?.ensureAudio();
            gameRef.current?.respawn();
          }}
        >
          复原
        </button>
      )}
      <button
        type="button"
        aria-label="切换视角"
        className={`${mobileTopBtn} text-white/90`}
        onClick={() => gameRef.current?.toggleCamera()}
      >
        视角
      </button>
      <button
        type="button"
        aria-label={isFullscreen ? "退出全屏" : "全屏"}
        className={`${mobileTopBtn} text-[#b8f135]`}
        onClick={() => void toggleFullscreen()}
      >
        {isFullscreen ? "退出全屏" : "全屏"}
      </button>
    </div>
  );

  return (
    <div className="race-ui relative h-dvh-safe w-full overflow-hidden bg-[#bfe3f2] text-[#f7f3e8] select-none">
      <div ref={containerRef} className="absolute inset-0" />
      <OverlayBoundary>

      {/* Top-centre stack: mobile text buttons (pause / respawn /
          camera / fullscreen, race only) above the always-on
          key-metrics bar — FPS + WS/WT state + measured sync rate —
          visible in the menu, lobby and race on phone and desktop,
          clear of the minimap (left) and leaderboard (right). */}
      <div className="pt-safe-offset-2 pointer-events-none absolute top-0 left-1/2 z-20 flex -translate-x-1/2 flex-col items-center gap-1 px-1">
        {!menuOpen && isTouch && (
          <div className="pointer-events-auto">{mobileTopButtons}</div>
        )}
        <KeyMetricsBar segments={metricSegments} compact={isTouch} />
      </div>

      {/* Top-left HUD column: garage title in the menu; while driving,
          buttons (desktop) / cockpit (lap, timing, speed, minimap) /
          status strip stack vertically with clear gaps, never overlap. */}
      <div className="pt-safe pointer-events-none absolute top-0 left-0 z-10 flex flex-col items-start gap-2 p-2.5 sm:p-3">
        {menuOpen ? (
          <div className="race-glass race-panel-in w-[min(64vw,14.5rem)] overflow-hidden max-sm:hidden rounded-xl">
            <div className="race-checker h-1 opacity-90" />
            <div className="p-2.5">
              <div className="flex items-center gap-3">
                <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-[#ff6a2b] to-[#e83a1f] text-white shadow-[0_10px_24px_rgba(232,69,44,0.38)]">
                  <Icon name="flag" className="h-4.5 w-4.5" />
                </span>
                <div className="min-w-0">
                  <p className="truncate text-[15px] leading-tight font-black tracking-wide">
                    多人互动赛车
                  </p>
                  <p className="mt-0.5 truncate text-[11px] font-semibold text-white/58">
                    本地单人 · 联机同房竞速 3 圈
                  </p>
                </div>
              </div>
              <div className="mt-2 flex flex-wrap items-center gap-1">
                <ConnectionBadge label={connectionLabel} tone={connectionTone} />
                <span className="race-glass-soft inline-flex items-center gap-1 rounded-full px-2 py-1 text-[11px] font-bold text-white/72">
                  <Icon name={step === "lobby" ? "users" : "car"} className="h-3.5 w-3.5" />
                  {step === "lobby" ? roomLabel : spec.name}
                </span>
              </div>
              <div className="mt-2 hidden sm:block">
                <StatusStatGrid hud={hud} />
                {hud?.mode === "3d" && (
                  <p className="race-num mt-1.5 text-[11px] leading-relaxed font-bold break-words">
                    <span className="text-[#e2ccff]">
                      {hud.backend === "webgpu" ? "WebGPU" : "WebGL"}
                    </span>
                    <span className="text-white/40"> · </span>
                    <span className="text-[#a5ecff]">
                      {hud.physics === "rapier" ? "Rapier物理" : "手写物理"}
                    </span>
                    <span className="text-white/40"> · </span>
                    <span className="text-[#ffd3a3]">
                      画质{QUALITY_TIERS[hud.quality].label}
                    </span>
                    <span className="text-white/78">
                      {` · ${hud.pixelRatio}x · MSAA${hud.msaa ? "开" : "关"}${hud.shadowMap > 0 ? ` · 阴影${hud.shadowMap}` : ""}`}
                    </span>
                  </p>
                )}
              </div>
            </div>
          </div>
        ) : (
          <>
            {!isTouch && (
              <div className="pointer-events-auto flex gap-1.5">{utilityButtons}</div>
            )}
            {isTouch ? (
              /* Mobile cockpit: live track map + one compact line
                 (lap / rank / speed / AUTO-MANUAL tag), with the
                 power-output dial under it in the top-left corner.
                 No nitro dial on mobile, and timing rows / the
                 status card are desktop-only — the track itself is
                 the main view on a phone. */
              <>
              <div className="race-glass race-panel-in w-[5.9rem] overflow-hidden rounded-xl">
                <div className="p-1.5">
                  <p className="race-num flex items-center justify-between text-[11px] leading-none font-black">
                    <span>
                      L{hud?.lap ?? 1}
                      <span className="text-white/45">/{hud?.totalLaps ?? 3}</span>
                    </span>
                    <span className="text-[#ffc93c]">
                      P{hud?.rank ?? 1}
                      <span className="text-[#ffc93c]/55">/{racers.length || 1}</span>
                    </span>
                  </p>
                  <MiniMap racers={racers} mapId={mapId} compact />
                  <p className="race-num mt-1 flex items-center justify-between leading-none">
                    <span className="text-[15px] font-black">
                      {hud?.speedKmh ?? 0}
                      <span className="ml-0.5 text-[8px] font-bold text-white/45">km/h</span>
                    </span>
                    <span
                      className={`rounded px-1 py-0.5 text-[8px] font-black tracking-[0.14em] ${
                        showAutoThrottle
                          ? "bg-[#b8f135] text-[#14240a]"
                          : "bg-white/14 text-white/70"
                      }`}
                    >
                      {showAutoThrottle ? "AUTO" : "MANUAL"}
                    </span>
                  </p>
                </div>
              </div>
              {/* Power output only — the nitro dial is desktop-only. */}
              <div className="flex w-[5.9rem] justify-center">
                <PowerGaugeCluster
                  power={powerValue}
                  boosting={!!hud?.boosting}
                  autoThrottle={showAutoThrottle}
                  compact
                  showNitro={false}
                />
              </div>
              </>
            ) : (
              <>
            <div className="race-glass race-panel-in w-[9.6rem] overflow-hidden rounded-xl sm:w-[11.25rem]">
            <div className="race-checker h-1 opacity-90" />
            <div className="p-2 sm:p-2.5">
              <div className="flex items-stretch gap-1.5">
                <div className="race-glass-soft min-w-0 flex-1 rounded-lg px-2 py-1.5">
                  <p className="text-[10px] font-black tracking-[0.14em] text-white/48">圈数 LAP</p>
                  <p className="race-num mt-0.5 text-base leading-none font-black">
                    {hud?.lap ?? 1}
                    <span className="ml-1 text-xs font-bold text-white/48">/ {hud?.totalLaps ?? 3}</span>
                  </p>
                </div>
                <div className="min-w-0 flex-1 rounded-lg border border-[#ffc93c]/35 bg-[#ffc93c]/14 px-2 py-1.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.14)]">
                  <p className="text-[10px] font-black tracking-[0.14em] text-[#ffd970]/75">名次 RANK</p>
                  <p className="race-num mt-0.5 text-base leading-none font-black text-[#ffc93c]">
                    P{hud?.rank ?? 1}
                    <span className="ml-1 text-xs font-bold text-[#ffc93c]/62">/ {racers.length || 1}</span>
                  </p>
                </div>
              </div>

              <div className="race-num mt-1 grid grid-cols-3 gap-0.5 text-center">
                <div className="rounded-md bg-black/22 px-1 py-1">
                  <p className="text-[9px] font-bold text-white/42">用时</p>
                  <p className="mt-0.5 truncate font-mono text-[10px] font-bold">{formatMs(hud?.raceMs)}</p>
                </div>
                <div className="rounded-md bg-black/22 px-1 py-1">
                  <p className="text-[9px] font-bold text-white/42">上圈</p>
                  <p className="mt-0.5 truncate font-mono text-[10px] font-bold">{formatMs(hud?.lastLapMs)}</p>
                </div>
                <div className="rounded-md bg-black/22 px-1 py-1">
                  <p className="text-[9px] font-bold text-[#b8f135]/62">最佳</p>
                  <p className="mt-0.5 truncate font-mono text-[10px] font-bold text-[#d8ff8a]">{formatMs(hud?.bestLapMs)}</p>
                </div>
              </div>

              <div className="mt-2 flex items-end justify-between gap-1.5">
                <div className="flex items-end gap-1.5">
                  <span className="race-num text-[1.75rem] leading-[0.85] font-black tracking-tight sm:text-[2rem]">
                    {hud?.speedKmh ?? 0}
                  </span>
                  <span className="pb-0.5 text-[10px] leading-tight font-black tracking-wider text-white/48">
                    KM/H
                    <span className="block text-white/36">SPEED</span>
                  </span>
                </div>
                <span
                  className={`mb-0.5 rounded-full px-2 py-1 text-[10px] font-black ${
                    hud?.boosting
                      ? "bg-[#b8f135] text-[#14240a] shadow-[0_0_18px_rgba(184,241,53,0.55)]"
                      : hud?.drifting
                        ? "bg-[#ffc93c] text-[#2a1a05] shadow-[0_0_18px_rgba(255,201,60,0.5)]"
                        : hud?.offTrack
                          ? "bg-[#ff5a2a]/22 text-[#ffb199]"
                          : "bg-white/9 text-white/58"
                  }`}
                >
                  {hud?.boosting
                    ? "氮气释放"
                    : hud?.drifting
                      ? "漂移中"
                      : hud?.offTrack
                        ? "草地减速"
                        : showAutoThrottle
                          ? "AUTO"
                          : "MANUAL"}
                </span>
              </div>
              {/* Power output + nitro live in their own gauge cluster
                  at the bottom-right (see PowerGaugeCluster). */}
              <MiniMap racers={racers} mapId={mapId} />
              </div>
            </div>

            {/* Status card: square panel under the cockpit, bright data. */}
            <StatusCard
              hud={hud}
              tone={connectionTone}
              pulse={syncActive}
              connectionText={
                netStatus === "connected" && syncActive
                  ? `已连接 · ${hud?.humanCount ?? 1} 人 · ${netChannel === "wt" ? "WT" : "WS"}${syncDelayLabel}`
                  : connectionLabel
              }
            />
              </>
            )}
          </>
        )}
      </div>

      {/* Top-right: leaderboard. Mobile is a slim strip — rank
          number + name only, no title, colour dot or lap — so it
          never eats the track view. Desktop keeps the full card. */}
      {!menuOpen && (
        <div className="pt-safe pointer-events-none absolute top-0 right-0 z-10 p-2.5 sm:p-3">
          <div
            className={`race-glass race-panel-in overflow-hidden rounded-xl ${
              isTouch ? "w-[5.2rem]" : "w-[6.6rem] sm:w-40"
            }`}
          >
            {!isTouch && (
              <div className="flex items-center justify-between gap-2 border-b border-white/9 px-1.5 py-1 sm:px-2 sm:py-1.5">
                <p className="flex shrink-0 items-center gap-1 text-[11px] font-black tracking-wide whitespace-nowrap sm:gap-1.5 sm:text-[12px]">
                  <Icon name="trophy" className="h-3.5 w-3.5 text-[#ffc93c]" />
                  排行榜
                </p>
                <span className="hidden min-w-0 flex-1 truncate rounded-full bg-white/8 px-2 py-0.5 text-right text-[10px] font-bold text-white/58 sm:block">
                  {roomLabel} · {hud?.humanCount ?? 1} 人
                </span>
              </div>
            )}
            <ol className={isTouch ? "space-y-px p-1" : "space-y-0.5 p-1 sm:p-1.5"}>
              {visibleRacers.map(({ racer: r, rank }) => (
                <li
                  key={r.id}
                  className={`flex items-center rounded-md leading-tight transition-colors duration-150 ${
                    isTouch
                      ? "min-h-[17px] gap-1 px-0.5 py-0 text-[10px]"
                      : "min-h-[19px] gap-1 px-1 py-0 text-[10px] sm:min-h-[22px] sm:px-1.5 sm:text-[11px]"
                  } ${
                    r.isSelf
                      ? "border border-[#ffc93c]/42 bg-gradient-to-r from-[#ffc93c]/24 to-[#ff5a2a]/14 font-black text-[#fff3c4] shadow-[0_6px_18px_rgba(255,160,40,0.16)]"
                      : "border border-transparent text-white/82"
                  }`}
                >
                  <RankBadge rank={rank} mini={isTouch} />
                  {!isTouch && (
                    <span
                      className="h-2 w-2 shrink-0 rounded-full border border-white/45 shadow-[0_0_0_2px_rgba(255,255,255,0.08)]"
                      style={{ backgroundColor: r.color }}
                    />
                  )}
                  <span className="min-w-0 flex-1 truncate">
                    {r.name}
                    {!isTouch && r.isSelf ? <span className="ml-1 text-[9px] text-[#ffc93c]">你</span> : null}
                    {!isTouch && r.isAI ? <span className="ml-1 hidden rounded bg-white/10 px-1 py-px text-[8px] font-bold text-white/48 sm:inline">AI</span> : null}
                  </span>
                  {!isTouch && (
                    <span className="race-num shrink-0 font-mono text-[10px] font-bold text-white/58">
                      {r.finished ? `✓完赛 ${formatMs(r.finishMs)}` : `L${r.lap}`}
                    </span>
                  )}
                </li>
              ))}
            </ol>
            {!isTouch && racers.length > visibleRacers.length && (
              <p className="border-t border-white/8 px-2 py-1 text-center text-[10px] font-bold text-white/42">
                共 {racers.length} 位车手
              </p>
            )}
          </div>
        </div>
      )}

      {/* Bottom-right: power output + nitro needle gauges, desktop
          only. On mobile the power dial lives in the top-left
          corner under the minimap and there is no nitro dial. */}
      {!menuOpen && !isTouch && (
        <div className="pointer-events-none absolute right-2.5 bottom-safe-offset-3 z-10 sm:right-3">
          <div className="origin-bottom-right max-lg:landscape:scale-[0.74]">
            <PowerGaugeCluster
              power={powerValue}
              boosting={!!hud?.boosting}
              autoThrottle={showAutoThrottle}
              compact={false}
            />
          </div>
        </div>
      )}

      {/* Center: countdown / toast / warnings */}
      {phase === "countdown" && hud?.countdown != null && (
        <div className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center">
          <div className="relative flex h-[min(46vw,12.5rem)] w-[min(46vw,12.5rem)] items-center justify-center">
            <div className="absolute inset-0 rounded-full border border-white/22 bg-[rgba(10,14,24,0.5)] shadow-[0_30px_80px_rgba(3,12,19,0.3),inset_0_1px_0_rgba(255,255,255,0.2)] backdrop-blur-[3px]" />
            <div className="absolute inset-3 rounded-full border border-dashed border-white/24" />
            <div className="race-checker absolute top-5 left-1/2 h-2.5 w-24 -translate-x-1/2 rounded-full opacity-90" />
            <span
              key={hud.countdown}
              className={`race-count-pop race-num relative text-[21vw] leading-none font-black tracking-tight sm:text-[7rem] ${
                hud.countdown === 0 ? "text-[#b8f135]" : "text-[#ffc93c]"
              }`}
            >
              {hud.countdown === 0 ? "GO!" : hud.countdown}
            </span>
            <span className="absolute bottom-7 text-[10px] font-black tracking-[0.28em] text-white/62">
              {hud.countdown === 0 ? "全速出发" : "准备起跑"}
            </span>
          </div>
        </div>
      )}
      {toast && phase !== "countdown" && (
        <div className="pointer-events-none absolute top-[16%] left-1/2 z-30 w-max max-w-[92vw] -translate-x-1/2">
          <span className="race-glass race-toast-in flex items-center gap-1.5 rounded-full py-1.5 pr-3 pl-2 text-[13px] font-black whitespace-nowrap">
            <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-[#b8f135] text-[#14240a]">
              <Icon name="flag" className="h-3.5 w-3.5" />
            </span>
            <span className="truncate">{toast}</span>
          </span>
        </div>
      )}
      {hud?.wrongWay && (
        <div className="pointer-events-none absolute top-[25%] left-1/2 z-30 -translate-x-1/2">
          <span className="race-toast-in flex items-center gap-2 rounded-xl border border-white/35 bg-gradient-to-r from-[#d92f1c] to-[#ff5a2a] px-3 py-1.5 text-base font-black whitespace-nowrap shadow-[0_18px_42px_rgba(217,47,28,0.42)]">
            <Icon name="alert" className="h-5 w-5" />
            逆行！掉头
          </span>
        </div>
      )}
      {hud?.mode === "loading" && (
        <div className="absolute inset-0 z-40 flex items-center justify-center bg-[#bfe3f2]">
          <div className="race-glass race-panel-in w-[min(82vw,17rem)] overflow-hidden rounded-2xl text-center">
            <div className="race-checker h-2" />
            <div className="px-4 py-4">
              <span className="race-spinner mx-auto block h-9 w-9 rounded-full border-[3px] border-white/18 border-t-[#b8f135]" />
              <p className="mt-3 text-[15px] font-black">正在铺赛道…</p>
              <p className="mt-1 text-xs font-semibold text-white/52">加载车辆与多人房间</p>
            </div>
          </div>
        </div>
      )}
      {hud?.mode === "2d" && (
        <div className="race-glass race-panel-in absolute top-[34%] left-1/2 z-30 w-[min(90vw,360px)] -translate-x-1/2 rounded-xl px-3.5 py-3 text-center">
          <p className="flex items-center justify-center gap-2 text-sm font-black">
            <Icon name="alert" className="h-5 w-5 text-[#ffc93c]" />
            WebGPU / WebGL 不可用，已切换 2D 俯视模式
          </p>
          <p className="mt-1.5 text-xs leading-relaxed break-words text-white/62">
            {hud.diagnostic || "浏览器没有给出 GPU 上下文"}。关掉其他 3D 页面后可重试。
          </p>
          <button
            type="button"
            className="race-btn mt-3 rounded-xl bg-gradient-to-r from-[#ffc93c] to-[#ff9f2e] px-4 py-2 text-sm font-black text-[#2a1a05] shadow-[0_10px_24px_rgba(255,160,40,0.3)]"
            onClick={() => void gameRef.current?.retry3d()}
          >
            重试 3D
          </button>
        </div>
      )}

      {/* Emoji + horn: desktop only. On mobile they covered the
          track, so the compact HUD drops them entirely.
          pointerdown (not click) so they fire instantly. */}
      {!menuOpen && !isTouch && (
        <div className="absolute right-3 bottom-safe-offset-56 z-20 flex flex-col gap-2 landscape:right-auto landscape:bottom-safe-offset-3 landscape:left-1/2 landscape:-translate-x-1/2 landscape:flex-row">
          {EMOJIS.map((emoji, i) => (
            <button
              key={emoji}
              type="button"
              aria-label={`发送表情${EMOJI_LABELS[i]}`}
              className="race-glass race-btn race-touch-control flex h-10 w-10 items-center justify-center rounded-full text-lg select-none hover:border-white/32 active:scale-90"
              onPointerDown={(e) => {
                e.preventDefault();
                doEmoji(emoji);
              }}
              onTouchStart={(e) => {
                e.preventDefault();
                doEmoji(emoji);
              }}
              onContextMenu={(e) => e.preventDefault()}
            >
              {emoji}
            </button>
          ))}
          <button
            type="button"
            aria-label="按喇叭"
            className="race-btn race-touch-control flex h-10 w-10 flex-col items-center justify-center rounded-full border border-white/35 bg-gradient-to-br from-[#ffd34d] to-[#ff9f2e] text-[#2a1a05] shadow-[0_12px_28px_rgba(255,160,40,0.36),inset_0_1px_0_rgba(255,255,255,0.55)] select-none active:scale-90"
            onPointerDown={(e) => {
              e.preventDefault();
              doHorn();
            }}
            onTouchStart={(e) => {
              e.preventDefault();
              doHorn();
            }}
            onContextMenu={(e) => e.preventDefault()}
          >
            <Icon name="horn" className="h-4 w-4" />
            <span className="text-[8px] leading-none font-black">喇叭</span>
          </button>
        </div>
      )}

      {!menuOpen && isTouch && (
        <TouchControls gameRef={gameRef} autoThrottle={autoThrottleActive} />
      )}

      {/* Main sheet: three independent panels — garage （选车）,
          map （选地图） and room （开房间/加入房间） — over the main
          interface / lobby.
          The 3D preview is the game scene itself, orbiting the
          player's car behind this sheet. */}
      {menuOpen && !racing && phase !== "finished" && (
        <div className="race-sheet race-panel-in absolute inset-x-2 bottom-safe-offset-3 z-20 mx-auto max-h-[84dvh] w-auto max-w-md touch-pan-y overflow-y-auto overscroll-contain rounded-[1.4rem] md:inset-x-auto md:right-4 md:bottom-4 md:max-h-[calc(100dvh-2rem)] md:w-[22.5rem]">
          <div className="race-checker sticky top-0 z-10 h-[3px] opacity-70" />
          <div className="p-4 pb-6">
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <p className="text-[10px] font-black tracking-[0.3em] text-[#b8f135]/90">
                  {panel === "garage"
                    ? "GARAGE"
                    : panel === "map"
                      ? "MAP"
                      : panel === "room"
                        ? "ROOM"
                        : step === "lobby"
                          ? "LOBBY"
                          : "MAIN"}
                </p>
                <h2 className="mt-1 text-[1.35rem] leading-none font-black tracking-wide">
                  {panel === "garage"
                    ? "选车"
                    : panel === "map"
                      ? "选地图"
                      : panel === "room"
                        ? "开房间 / 加入房间"
                        : step === "lobby"
                          ? "等待大厅"
                          : "准备出发"}
                </h2>
                <p className="mt-1.5 text-[12px] leading-snug font-semibold text-white/52">
                  {panel === "garage"
                    ? step === "lobby"
                      ? "换车不离开房间，选好关掉面板回大厅"
                      : "选座驾和车色，和选地图、开房间互不影响"
                    : panel === "map"
                      ? step === "lobby"
                        ? isHost
                          ? "你是房主，换地图全房间同步"
                          : "只有房主能换地图，你看到的是当前地图"
                        : "先选地图，开房间后房主的地图全房间同步"
                      : panel === "room"
                        ? "输入房间码，和朋友进同一个房间"
                        : step === "lobby"
                          ? "等朋友进来，人齐了点开始"
                          : "默认本地运行不联网，联机时再开房间"}
                </p>
                <span className="mt-2 block sm:hidden">
                  <ConnectionBadge label={connectionLabel} tone={connectionTone} />
                </span>
              </div>
              <div className="flex shrink-0 items-center gap-1.5 pt-0.5">
                {panel !== null && (
                  <button
                    type="button"
                    aria-label={panel === "garage" ? "关闭选车面板" : panel === "map" ? "关闭选地图面板" : "关闭房间面板"}
                    className="race-btn flex h-9 w-9 items-center justify-center rounded-full border border-white/10 bg-white/[0.06] text-white/75 hover:border-white/28 hover:text-white"
                    onClick={() => setPanel(null)}
                  >
                    <Icon name="close" className="h-4.5 w-4.5" />
                  </button>
                )}
                {isTouch && (
                  <UtilityButton
                    iconOnly
                    label={isFullscreen ? "退出全屏" : "全屏"}
                    onClick={() => void toggleFullscreen()}
                  >
                    <Icon
                      name={isFullscreen ? "exitFullscreen" : "fullscreen"}
                      className="h-4.5 w-4.5 text-[#b8f135]"
                    />
                  </UtilityButton>
                )}
                <UtilityButton
                  iconOnly
                  label={muted ? "打开声音" : "静音"}
                  onClick={() => {
                    const next = !muted;
                    setMuted(next);
                    gameRef.current?.ensureAudio();
                    gameRef.current?.setMuted(next);
                  }}
                >
                  <Icon name={muted ? "volumeOff" : "volume"} className={`h-4.5 w-4.5 ${muted ? "text-white/45" : "text-[#b8f135]"}`} />
                </UtilityButton>
                <UtilityButton iconOnly label="操作说明" onClick={() => setHelpOpen((v) => !v)}>
                  <Icon name="help" className="h-4.5 w-4.5 text-white/75" />
                </UtilityButton>
              </div>
            </div>

            {/* Three independent entries: garage / map / room panels
                each toggle open/closed on their own; in the lobby the
                room entry becomes the lobby itself, garage and map
                stay available until the race starts. */}
            <div className="race-seg mt-4 flex items-center gap-1 rounded-2xl p-1" aria-label="主界面入口">
              <button
                type="button"
                aria-pressed={panel === "garage"}
                aria-label="选车"
                className={`race-btn flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-xl px-2 py-1.5 text-[13px] font-black ${
                  panel === "garage"
                    ? "race-seg-active"
                    : "text-white/55 hover:bg-white/[0.07] hover:text-white"
                }`}
                onClick={() => setPanel(panel === "garage" ? null : "garage")}
              >
                <Icon name="car" className="h-4.5 w-4.5 shrink-0" />
                选车
              </button>
              <button
                type="button"
                aria-pressed={panel === "map"}
                aria-label="选地图"
                className={`race-btn flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-xl px-2 py-1.5 text-[13px] font-black ${
                  panel === "map"
                    ? "race-seg-active"
                    : "text-white/55 hover:bg-white/[0.07] hover:text-white"
                }`}
                onClick={() => setPanel(panel === "map" ? null : "map")}
              >
                <Icon name="flag" className="h-4.5 w-4.5 shrink-0" />
                选地图
              </button>
              {step === "lobby" ? (
                <button
                  type="button"
                  aria-pressed={panel === null}
                  aria-label="等待大厅"
                  className={`race-btn flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-xl px-2 py-1.5 text-[13px] font-black ${
                    panel === null
                      ? "race-seg-active"
                      : "text-white/55 hover:bg-white/[0.07] hover:text-white"
                  }`}
                  onClick={() => setPanel(null)}
                >
                  <Icon name="users" className="h-4.5 w-4.5" />
                  等待大厅
                </button>
              ) : (
                <button
                  type="button"
                  aria-pressed={panel === "room"}
                  aria-label="开房间 / 加入房间"
                  className={`race-btn flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-xl px-2 py-1.5 text-[13px] font-black ${
                    panel === "room"
                      ? "race-seg-active"
                      : "text-white/55 hover:bg-white/[0.07] hover:text-white"
                  }`}
                  onClick={() => {
                    setMode("online");
                    setPanel(panel === "room" ? null : "room");
                  }}
                >
                  <Icon name="users" className="h-4.5 w-4.5 shrink-0" />
                  开房间
                </button>
              )}
            </div>

            {step === "home" && panel === null && (
              <div className="mt-4">
                {/* Play mode: local is the default and never connects;
                    online only connects when a room is opened/joined,
                    and sync itself waits for a second player. */}
                <div className="race-seg flex items-center gap-1 rounded-2xl p-1" role="radiogroup" aria-label="运行模式">
                  <button
                    type="button"
                    role="radio"
                    aria-checked={mode === "local"}
                    aria-label="本地模式，单人运行不联网"
                    className={`race-btn flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-xl px-2 py-1.5 text-[13px] font-black ${
                      mode === "local"
                        ? "race-seg-active"
                        : "text-white/55 hover:bg-white/[0.07] hover:text-white"
                    }`}
                    onClick={() => setMode("local")}
                  >
                    <Icon name="gauge" className="h-4.5 w-4.5 shrink-0" />
                    本地模式
                  </button>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={mode === "online"}
                    aria-label="联机模式，开房间或加入房间"
                    className={`race-btn flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-xl px-2 py-1.5 text-[13px] font-black ${
                      mode === "online"
                        ? "race-seg-active"
                        : "text-white/55 hover:bg-white/[0.07] hover:text-white"
                    }`}
                    onClick={() => setMode("online")}
                  >
                    <Icon name="users" className="h-4.5 w-4.5 shrink-0" />
                    联机模式
                  </button>
                </div>
                <p className="mt-2 text-center text-[11px] leading-relaxed font-semibold text-white/45">
                  {mode === "local"
                    ? "本地运行：单人比赛 / 自由练习，不连接服务器"
                    : "联机运行：开房间等朋友，满 2 人才开启同步"}
                </p>
                <div className="mt-3 divide-y divide-white/[0.07] rounded-2xl border border-white/[0.08] bg-white/[0.04] px-3.5 text-[13px] font-bold">
                  <p className="flex items-center gap-2.5 py-2.5">
                    <span
                      className="h-4 w-4 shrink-0 rounded-full border-2 border-white/60"
                      style={{ backgroundColor: color }}
                    />
                    <span className="min-w-0 flex-1 truncate">
                      {spec.name}
                      <span className="ml-1.5 font-semibold text-white/45">
                        {spec.colors.find((c) => c.hex === color)?.name ?? ""}
                      </span>
                    </span>
                    <span className="shrink-0 text-[11px] font-semibold text-white/38">座驾</span>
                  </p>
                  <p className="flex items-center gap-2.5 py-2.5">
                    <Icon name="flag" className="h-4 w-4 shrink-0 text-[#b8f135]" />
                    <span className="min-w-0 flex-1 truncate">
                      {mapCard.name}
                      <span className="ml-1.5 font-semibold text-white/45">{mapCard.desc}</span>
                    </span>
                    <span className="shrink-0 text-[11px] font-semibold text-white/38">地图</span>
                  </p>
                  <p className="flex items-center gap-2.5 py-2.5">
                    <Icon name="users" className="h-4 w-4 shrink-0 text-[#45ddff]" />
                    <span className="min-w-0 flex-1 truncate">
                      {displayNickname}
                      <span className="ml-1.5 font-semibold text-white/45">
                        {mode === "local"
                          ? "本地单人"
                          : roomInput.trim()
                            ? `房间「${roomInput.trim()}」`
                            : "公共房间"}
                      </span>
                    </span>
                    <span className="shrink-0 text-[11px] font-semibold text-white/38">
                      {mode === "local" ? "昵称 · 模式" : "昵称 · 房间"}
                    </span>
                  </p>
                </div>
                {mode === "local" ? (
                  <div className="mt-3 flex gap-2">
                    <button
                      type="button"
                      className="race-primary race-btn flex min-h-12 flex-1 items-center justify-center gap-2 rounded-2xl px-3 py-2.5 text-[15px] font-black tracking-wide text-white"
                      onClick={startLocalRace}
                    >
                      <Icon name="flag" className="h-5 w-5" />
                      开始比赛 · 单人 3 圈
                    </button>
                    <button
                      type="button"
                      className="race-glass-soft race-btn flex min-h-12 items-center justify-center gap-1.5 rounded-2xl px-3 py-2.5 text-[13px] font-black text-white/88 hover:border-[#45ddff]/42 hover:text-white"
                      onClick={freeDrive}
                    >
                      <Icon name="gauge" className="h-5 w-5 text-[#45ddff]" />
                      自由练习
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    className="race-primary race-btn mt-3 flex min-h-12 w-full items-center justify-center gap-2 rounded-2xl px-3 py-2.5 text-[15px] font-black tracking-wide text-white"
                    onClick={() => setPanel("room")}
                  >
                    <Icon name="users" className="h-5 w-5" />
                    开房间 / 加入房间
                  </button>
                )}
                <p className="mt-2.5 text-center text-[11px] leading-relaxed font-semibold text-white/40">
                  {mode === "local"
                    ? "和 AI 同场竞速，全程本地运行"
                    : "开局后不能换车换图，回等待大厅才能换"}
                </p>
              </div>
            )}

            {panel === "map" && (
              <div className="mt-4">
                <div className="flex flex-col gap-1.5" role="radiogroup" aria-label="选择地图">
                  {MAP_CARDS.map((card) => {
                    const selected = mapId === card.id;
                    const locked = step === "lobby" && !isHost;
                    return (
                      <button
                        key={card.id}
                        type="button"
                        role="radio"
                        aria-checked={selected}
                        aria-label={`地图：${card.name}，${card.desc}${locked ? "，只有房主能换地图" : ""}`}
                        disabled={locked}
                        onClick={() => pickMap(card.id)}
                        className={`race-btn flex w-full items-center gap-3 rounded-xl border px-2.5 py-2 text-left ${
                          selected
                            ? "border-[#b8f135]/70 bg-[#b8f135]/14 shadow-[0_0_0_1px_rgba(184,241,53,0.35)]"
                            : "border-white/10 bg-white/[0.055]"
                        } ${locked ? "cursor-not-allowed opacity-55" : "hover:border-white/28"}`}
                      >
                        <MapThumb id={card.id} selected={selected} />
                        <span className="min-w-0 flex-1">
                          <span className="flex items-center gap-1.5">
                            <span className="truncate text-[14px] leading-tight font-black">
                              {card.name}
                            </span>
                            {selected && (
                              <span className="shrink-0 rounded-full bg-[#b8f135]/85 px-1.5 py-px text-[9px] font-black text-[#223a05]">
                                当前地图
                              </span>
                            )}
                          </span>
                          <span className="mt-0.5 block truncate text-[11px] leading-snug font-semibold text-white/48">
                            {card.desc}
                          </span>
                        </span>
                        {selected ? (
                          <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-[#b8f135] text-[#223a05]">
                            <Icon name="check" className="h-4 w-4" />
                          </span>
                        ) : (
                          <span className="h-6 w-6 shrink-0 rounded-full border border-white/22" />
                        )}
                      </button>
                    );
                  })}
                </div>


                <p className="mt-2 text-[11px] leading-relaxed font-semibold text-white/48">
                  {step === "lobby"
                    ? isHost
                      ? "你是房主，换地图会同步给全房间；开局后锁定，回等待大厅才能再换。"
                      : `只有房主能换地图，当前地图是「${mapCard.name}」，房主换图会同步到你这里。`
                    : "先选好地图再开房间：你是房主时这张图会同步给全房间；加入别人的房间则以房主的地图为准。"}
                </p>
                <button
                  type="button"
                  className="race-primary race-btn mt-2 flex min-h-11 w-full items-center justify-center gap-1.5 rounded-xl px-2.5 py-2 text-[15px] font-black tracking-wide text-white"
                  onClick={() => setPanel(null)}
                >
                  <Icon name="check" className="h-5 w-5" />
                  {step === "lobby" ? "完成 · 回等待大厅" : "完成选地图"}
                </button>
              </div>
            )}

            {panel === "garage" && (
              <>
            <div className="mt-3 flex items-center justify-between gap-1.5">
              <button
                type="button"
                aria-label="上一辆车"
                className="race-glass-soft race-btn flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-white hover:border-[#ffc93c]/45 hover:text-[#ffc93c]"
                onClick={() => cycleCar(-1)}
              >
                <Icon name="chevronLeft" className="h-5 w-5" />
              </button>
              <div key={spec.id} className="race-toast-in min-w-0 flex-1 text-center">
                <p className="truncate text-[10px] font-black tracking-[0.18em] text-white/42 uppercase">
                  {spec.brand} · {spec.wheel}轮毂 · {String(carIndex + 1).padStart(2, "0")} / {String(CARS.length).padStart(2, "0")}
                </p>
                <h1 className="mt-0.5 truncate text-[1.15rem] leading-tight font-black sm:text-[1.25rem] tracking-wide">
                  {spec.name}
                </h1>
                <p className="mx-auto mt-0.5 max-w-[17rem] text-[11px] leading-snug font-semibold text-white/58 max-sm:hidden">
                  {spec.tagline}
                </p>
              </div>
              <button
                type="button"
                aria-label="下一辆车"
                className="race-glass-soft race-btn flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-white hover:border-[#ffc93c]/45 hover:text-[#ffc93c]"
                onClick={() => cycleCar(1)}
              >
                <Icon name="chevronRight" className="h-5 w-5" />
              </button>
            </div>

            <div className="max-sm:mt-2 max-sm:grid max-sm:grid-cols-[minmax(0,1fr)_6.25rem] max-sm:items-stretch max-sm:gap-2 sm:contents">
            <div className="race-glass-soft mt-1.5 space-y-1 rounded-xl p-2 max-sm:mt-0 max-sm:flex max-sm:flex-col max-sm:justify-center">
              <PerfBar label="极速" value={spec.perf.top} tone="orange" />
              <PerfBar label="加速" value={spec.perf.accel} tone="amber" />
              <PerfBar label="操控" value={spec.perf.handling} tone="lime" />
            </div>

            <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 max-sm:mt-0 max-sm:flex-col max-sm:items-start max-sm:justify-center max-sm:gap-1.5">
              <span className="text-[12px] font-black">车色</span>
              <div className="flex shrink-0 items-center gap-1.5">
                {spec.colors.map((c) => (
                  <button
                    key={c.hex}
                    type="button"
                    aria-label={`选择车色 ${c.name}`}
                    aria-pressed={color === c.hex}
                    className={`race-btn relative flex aspect-square h-8 w-8 shrink-0 items-center justify-center rounded-full border shadow-[inset_0_2px_5px_rgba(255,255,255,0.35),0_6px_14px_rgba(0,0,0,0.24)] ${
                      color === c.hex
                        ? "border-white ring-1 ring-[#b8f135]"
                        : "border-white/28 hover:border-white/55"
                    }`}
                    style={{ backgroundColor: c.hex }}
                    onClick={() => setColor(c.hex)}
                  >
                    {color === c.hex && (
                      <Icon name="check" className="h-3 w-3 text-white drop-shadow-[0_1px_2px_rgba(0,0,0,0.65)]" />
                    )}
                  </button>
                ))}
              </div>
              <span className="rounded-full bg-white/7 px-1.5 py-0.5 text-[11px] font-bold text-white/62">
                {spec.colors.find((c) => c.hex === color)?.name ?? "自定义"}
              </span>
            </div>
            </div>

            {/* Horizontal snap strip: press-and-drag or wheel/arrows on
                PC, native touch swipe on mobile (touch-pan-x keeps the
                swipe from scrolling the sheet). Drag engages only past
                an 8px threshold, so a plain click always selects. */}
            <div className="relative">
              <div
                ref={carStrip.ref}
                onScroll={carStrip.onScroll}
                className="no-scrollbar -mx-4 mt-2 flex cursor-grab snap-x snap-proximity gap-1.5 overflow-x-auto overscroll-x-contain px-4 pt-1 pb-1 touch-pan-x select-none"
                role="listbox"
                aria-label="车库车型列表"
              >
              {CARS.map((c, i) => {
                const selected = c.id === carId;
                return (
                  <button
                    key={c.id}
                    type="button"
                    role="option"
                    aria-selected={selected}
                    aria-label={`选择${c.name}`}
                    className={`race-btn relative w-20 shrink-0 cursor-pointer snap-start overflow-hidden rounded-xl px-1.5 pt-1.5 pb-1 sm:w-[5.25rem] text-left ${
                      selected
                        ? "border border-[#ff7a2a]/90 bg-gradient-to-b from-[#ff7a2a]/22 via-white/8 to-[#ff5a2a]/12 shadow-[0_8px_20px_rgba(255,120,40,0.22),0_0_0_1px_rgba(255,122,42,0.45),inset_0_1px_0_rgba(255,255,255,0.2)]"
                        : "border border-white/11 bg-white/[0.065] shadow-[inset_0_1px_0_rgba(255,255,255,0.07)] hover:border-white/26 hover:bg-white/10"
                    }`}
                    onClick={() => selectCar(c.id)}
                  >
                    <span className="flex items-center justify-between">
                      <span
                        className="h-2.5 w-2.5 rounded-full border border-white/50"
                        style={{ backgroundColor: selected ? color : c.colors[0]!.hex }}
                      />
                      <span className={`race-num font-mono text-[9px] font-black ${selected ? "text-[#ffc93c]" : "text-white/34"}`}>
                        {String(i + 1).padStart(2, "0")}
                      </span>
                    </span>
                    <CarSilhouette
                      carId={c.id}
                      className={`mt-0.5 h-5 w-full ${selected ? "text-[#ffd970]" : "text-white/54"}`}
                    />
                    <span className={`mt-0.5 block truncate text-[11px] leading-tight ${selected ? "font-black text-white" : "font-bold text-white/86"}`}>
                      {c.name.replace("比亚迪", "")}
                    </span>
                    <span className="mt-0.5 block truncate text-[9px] font-semibold text-white/42 max-sm:hidden">
                      {c.brand.replace("比亚迪 · ", "")}
                    </span>
                    <span className="race-num mt-1 grid grid-cols-3 gap-0.5 text-center font-mono text-[9px] font-bold">
                      <span className="rounded-md bg-black/20 px-0.5 py-0.5 text-[#ffb199]">速{c.perf.top}</span>
                      <span className="rounded-md bg-black/20 px-0.5 py-0.5 text-[#ffd970]">加{c.perf.accel}</span>
                      <span className="rounded-md bg-black/20 px-0.5 py-0.5 text-[#d8ff8a]">控{c.perf.handling}</span>
                    </span>
                    {selected && (
                      <span className="absolute top-2 right-2 flex h-4 w-4 translate-x-1 -translate-y-1 items-center justify-center rounded-full bg-[#b8f135] text-[#14240a] shadow-[0_0_12px_rgba(184,241,53,0.65)]">
                        <Icon name="check" className="h-3 w-3" />
                      </span>
                    )}
                  </button>
                );
              })}
              </div>
              {carStrip.edges.left && (
                <button
                  type="button"
                  aria-label="车型列表向左滚动"
                  className="race-btn absolute top-1/2 -left-1 z-10 hidden h-8 w-8 -translate-y-1/2 items-center justify-center rounded-full border border-white/25 bg-[#0c1b28]/85 text-white shadow-[0_6px_16px_rgba(0,0,0,0.4)] backdrop-blur sm:flex"
                  onClick={() => carStrip.scrollByCards(-1)}
                >
                  <Icon name="chevronLeft" className="h-4.5 w-4.5" />
                </button>
              )}
              {carStrip.edges.right && (
                <button
                  type="button"
                  aria-label="车型列表向右滚动"
                  className="race-btn absolute top-1/2 -right-1 z-10 hidden h-8 w-8 -translate-y-1/2 items-center justify-center rounded-full border border-white/25 bg-[#0c1b28]/85 text-white shadow-[0_6px_16px_rgba(0,0,0,0.4)] backdrop-blur sm:flex"
                  onClick={() => carStrip.scrollByCards(1)}
                >
                  <Icon name="chevronRight" className="h-4.5 w-4.5" />
                </button>
              )}
            </div>

            <div className="mt-1 flex items-center gap-2">
              <span className="shrink-0 text-[12px] font-black">画质</span>
              <div
                className="flex flex-1 gap-0.5 rounded-xl border border-white/10 bg-black/28 p-0.5 shadow-[inset_0_2px_8px_rgba(0,0,0,0.28)]"
                role="group"
                aria-label="画质档位"
              >
                {QUALITY_ORDER.map((tier) => (
                  <button
                    key={tier}
                    type="button"
                    aria-label={`画质${QUALITY_TIERS[tier].label}，${QUALITY_TIERS[tier].desc}`}
                    aria-pressed={quality === tier}
                    className={`race-btn min-h-9 flex-1 rounded-lg px-1 py-0.5 text-center ${
                      quality === tier
                        ? "bg-gradient-to-b from-[#d8ff8a] to-[#9be815] font-black text-[#172b08] shadow-[0_8px_20px_rgba(155,232,21,0.28),inset_0_1px_0_rgba(255,255,255,0.55)]"
                        : "font-bold text-white/68 hover:bg-white/8 hover:text-white"
                    }`}
                    onClick={() => {
                      setQuality(tier);
                      gameRef.current?.setQuality(tier);
                    }}
                  >
                    <span className="block text-[12px] leading-tight">
                      {QUALITY_TIERS[tier].label}
                      {tier === "balanced" ? " · 推荐" : ""}
                    </span>
                    <span
                      className={`race-num mt-0.5 block font-mono text-[8.5px] leading-tight whitespace-nowrap ${
                        quality === tier ? "text-[#36520f]/78" : "text-white/38"
                      }`}
                    >
                      {QUALITY_TIERS[tier].desc}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            {isTouch && (
              <div className="race-glass-soft mt-1.5 flex items-center gap-2 rounded-xl px-2 py-1.5">
                <div className="min-w-0 flex-1">
                  <p className="flex items-center gap-1.5 text-[12px] leading-tight font-black">
                    油门
                    <span
                      className={`rounded px-1.5 py-0.5 text-[9px] font-black tracking-[0.14em] ${
                        autoThrottle
                          ? "bg-[#b8f135] text-[#14240a]"
                          : "bg-white/14 text-white/70"
                      }`}
                    >
                      {autoThrottle ? "AUTO" : "MANUAL"}
                    </span>
                  </p>
                  <p className="mt-0.5 truncate text-[10px] leading-tight font-semibold text-white/48">
                    {autoThrottle
                      ? "免按油门，右手大方向键转向，左手氮气后退"
                      : "显示油门按钮，按住才前进"}
                  </p>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={autoThrottle}
                  aria-label="油门模式开关，AUTO 自动油门，MANUAL 手动油门"
                  className={`race-btn relative h-7 w-12 shrink-0 rounded-full border transition-colors ${
                    autoThrottle
                      ? "border-[#b8f135]/70 bg-gradient-to-r from-[#9be815] to-[#b8f135] shadow-[0_6px_16px_rgba(155,232,21,0.35),inset_0_1px_0_rgba(255,255,255,0.5)]"
                      : "border-white/18 bg-black/36 shadow-[inset_0_2px_6px_rgba(0,0,0,0.4)]"
                  }`}
                  onClick={() => setAutoThrottle((v) => !v)}
                >
                  <span
                    className={`absolute top-1/2 h-5 w-5 -translate-y-1/2 rounded-full bg-white shadow-[0_2px_6px_rgba(0,0,0,0.35)] transition-all ${
                      autoThrottle ? "left-[1.55rem]" : "left-1"
                    }`}
                  />
                </button>
              </div>
            )}

            <div className="mt-2 flex gap-1.5">
              <button
                type="button"
                className="race-primary race-btn flex min-h-11 flex-1 items-center justify-center gap-1.5 rounded-xl px-2.5 py-2 text-[15px] font-black tracking-wide text-white"
                onClick={() => setPanel(null)}
              >
                <Icon name="check" className="h-5 w-5" />
                {step === "lobby" ? "完成换车 · 回等待大厅" : "完成选车"}
              </button>
              {step === "home" && (
                <button
                  type="button"
                  className="race-glass-soft race-btn flex min-h-11 items-center justify-center gap-1 rounded-xl px-2.5 py-2 text-[13px] font-black text-white/88 hover:border-[#45ddff]/42 hover:text-white"
                  onClick={() => {
                    setMode("online");
                    setPanel("room");
                  }}
                >
                  <Icon name="users" className="h-5 w-5 text-[#45ddff]" />
                  开房间
                </button>
              )}
            </div>

            <div className="mt-1.5 border-t border-white/8 pt-1.5 text-center">
              {isTouch ? (
                <p className="text-[11px] leading-relaxed font-semibold text-white/48 max-sm:hidden">
                  {autoThrottleActive
                    ? "横滑选车 · AUTO 油门，右手转向左手氮气/漂移 · 横屏更宽"
                    : "横滑选车 · 右手转向左手油门可同时按 · 横屏更宽"}
                </p>
              ) : (
                <p className="flex flex-wrap items-center justify-center gap-x-2 gap-y-1.5 text-[11px] font-semibold text-white/48">
                  <span>拖拽看车</span>
                  <span><span className="race-keycap">←</span> <span className="race-keycap">→</span> 换车</span>
                  <span><span className="race-keycap">W</span><span className="race-keycap">A</span><span className="race-keycap">S</span><span className="race-keycap">D</span> 驾驶</span>
                  <span><span className="race-keycap">Ctrl</span> 氮气</span>
                  <span><span className="race-keycap">Shift</span> 漂移</span>
                  <span><span className="race-keycap">空格</span> 跳</span>
                  <span><span className="race-keycap">H</span> 喇叭</span>
                </p>
              )}
              <p className="mt-1 text-[10px] leading-snug text-white/40">
                Simon 小车模型 © Bruno Simon (MIT) · 比亚迪/方程豹车型为流线型致敬模型
              </p>
            </div>
              </>
            )}

            {panel === "room" && step === "home" && (
              <div className="mt-4">
                <div className="race-glass-soft flex items-center gap-2 rounded-xl px-2.5 py-2">
                  <span
                    className="h-4 w-4 shrink-0 rounded-full border border-white/50"
                    style={{ backgroundColor: color }}
                  />
                  <span className="min-w-0 flex-1 truncate text-[13px] font-black">
                    {spec.name}
                    <span className="ml-1.5 text-[11px] font-bold text-white/52">
                      {spec.colors.find((c) => c.hex === color)?.name ?? ""}
                    </span>
                  </span>
                  <button
                    type="button"
                    className="race-btn shrink-0 rounded-full bg-white/8 px-2.5 py-1 text-[11px] font-black text-white/82 hover:bg-white/14"
                    onClick={openGarage}
                  >
                    选车
                  </button>
                </div>

            <div className="mt-1.5 grid grid-cols-2 gap-1.5">
              <div>
                <label className="flex items-center justify-between text-[11px] font-black" htmlFor="nickname">
                  昵称
                  <span className="text-[10px] font-semibold text-white/36">可自己改 · 车顶显示</span>
                </label>
                <div className="mt-1 flex items-stretch gap-1.5">
                  <input
                    id="nickname"
                    {...FIELDS.syncPlayer.state.nickname}
                    value={nickname}
                    autoComplete="off"
                    enterKeyHint="done"
                    onChange={(e) => setNickname(e.target.value)}
                    onFocus={(e) => {
                      // Keep the field clear of the on-screen keyboard.
                      const el = e.currentTarget;
                      window.setTimeout(
                        () => el.scrollIntoView({ block: "center", behavior: "smooth" }),
                        300,
                      );
                    }}
                    className="race-input min-w-0 flex-1 rounded-lg px-2 py-1.5 text-[14px] font-bold text-white outline-none placeholder:font-semibold placeholder:text-white/32"
                    placeholder="你的昵称"
                  />
                  <button
                    type="button"
                    aria-label="随机换一个昵称"
                    title="随机换一个昵称"
                    className="race-glass-soft race-btn flex w-9 shrink-0 items-center justify-center rounded-lg text-[#ffc93c] hover:border-[#ffc93c]/50 hover:text-[#ffd75e]"
                    onClick={() => setNickname(randomNickname(nickname.trim()))}
                  >
                    <Icon name="dice" className="h-5 w-5" />
                  </button>
                </div>
              </div>
              <div>
                <label className="flex items-center justify-between text-[11px] font-black" htmlFor="room-code">
                  房间码
                  <span className="text-[10px] font-semibold text-white/36">留空=公共房</span>
                </label>
                <input
                  id="room-code"
                  {...FIELDS.syncPlayer.roomCode}
                  value={roomInput}
                  autoComplete="off"
                  autoCapitalize="none"
                  enterKeyHint="done"
                  onChange={(e) => setRoomInput(e.target.value)}
                  onFocus={(e) => {
                    const el = e.currentTarget;
                    window.setTimeout(
                      () => el.scrollIntoView({ block: "center", behavior: "smooth" }),
                      300,
                    );
                  }}
                  className="race-input race-num mt-1 w-full rounded-lg px-2 py-1.5 font-mono text-[14px] font-bold text-white outline-none placeholder:font-sans placeholder:font-semibold placeholder:text-white/32"
                  placeholder="例如：tuge-888"
                />
              </div>
            </div>

            <p className="mt-1.5 text-[11px] leading-relaxed font-semibold text-white/48">
                  和朋友输入同一个房间码就进同一个房间；留空进公共房间。加入后进入等待大厅，房间满 2 人才开启同步，单人等待不发送同步数据；大厅里也能换车，不用退出房间。
                </p>

                <div className="mt-2 flex gap-1.5">
                  <button
                    type="button"
                    className="race-primary race-btn flex min-h-11 flex-1 items-center justify-center gap-1.5 rounded-xl px-2.5 py-2 text-[15px] font-black tracking-wide text-white"
                    onClick={joinRoom}
                  >
                    <Icon name="users" className="h-5 w-5" />
                    开房间 / 加入房间 · 等待开始
                  </button>
                  <button
                    type="button"
                    className="race-glass-soft race-btn flex min-h-11 items-center justify-center gap-1 rounded-xl px-2.5 py-2 text-[13px] font-black text-white/88 hover:border-[#45ddff]/42 hover:text-white"
                    onClick={freeDrive}
                  >
                    <Icon name="gauge" className="h-5 w-5 text-[#45ddff]" />
                    自由练习
                  </button>
                </div>
              </div>
            )}

            {step === "lobby" && panel === null && (
              <div className="mt-4">
                <div className="flex items-center justify-between gap-2">
                  <p className="flex min-w-0 items-baseline gap-2">
                    <span className="race-num truncate font-mono text-[15px] font-black tracking-wide">
                      {roomCode === "public" ? "公共房间" : roomCode}
                    </span>
                    <span className="shrink-0 text-[11px] font-bold text-white/42">
                      {roomCode === "public" ? "" : "房间码 · "}
                      {lobbyRoster.length} 人
                    </span>
                  </p>
                  <ConnectionBadge label={connectionLabel} tone={connectionTone} />
                </div>

                <ul className="mt-3 space-y-1.5" aria-label="房间玩家列表">
                  {lobbyRoster.map((pl, i) => (
                    <LobbyRow
                      key={pl.id}
                      player={pl}
                      isSelf={pl.id === (selfId || "self")}
                      isHost={i === 0}
                    />
                  ))}
                </ul>

                <div className="mt-3 flex items-center gap-3 rounded-2xl border border-white/[0.08] bg-white/[0.04] p-2.5">
                  <MapThumb id={mapCard.id} selected={false} />
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-[14px] font-black">{mapCard.name}</span>
                    <span className="mt-0.5 block truncate text-[11px] font-semibold text-white/45">
                      {mapCard.desc}
                    </span>
                  </span>
                  <button
                    type="button"
                    className="race-btn shrink-0 rounded-full border border-white/12 bg-white/[0.07] px-3 py-1.5 text-[12px] font-black text-white/85 hover:border-[#b8f135]/50 hover:text-white"
                    onClick={() => setPanel("map")}
                  >
                    {isHost ? "选地图" : "查看地图"}
                  </button>
                </div>

                <p className="mt-3 text-[12px] leading-relaxed font-semibold text-white/48">
                  {netStatus !== "connected"
                    ? "还没连上房间，也可以单人先跑。"
                    : lobbyRoster.length <= 1
                      ? roomCode === "public"
                        ? "等待其他玩家加入…单人等待不发送同步数据，第二人加入后自动开启。点准备后一个人也能开始。"
                        : `把房间码「${roomCode}」告诉朋友，输入同一个房间码就能进来。单人等待不发送同步数据，第二人加入后自动开启。点准备后一个人也能开始。`
                      : allReady
                        ? isHost
                          ? "全员已准备，房主可以开始比赛了！"
                          : "全员已准备，等待房主开始…"
                        : `还有 ${notReadyCount} 人未准备，准备好就点「准备」。`}
                </p>

                <div className="mt-3 flex gap-2">
                  <button
                    type="button"
                    aria-pressed={ready}
                    className={`race-btn flex min-h-12 items-center justify-center gap-1.5 rounded-2xl px-4 py-2.5 text-[15px] font-black ${
                      ready
                        ? "border border-[#b8f135]/80 bg-[#b8f135]/18 text-[#d8ff8a]"
                        : "border border-white/14 bg-white/[0.06] text-white hover:border-[#b8f135]/60"
                    }`}
                    onClick={toggleReady}
                  >
                    <Icon name="check" className="h-5 w-5" />
                    {ready ? "已准备" : "准备"}
                  </button>
                  <button
                    type="button"
                    disabled={!canStart}
                    className={`race-btn flex min-h-12 flex-1 items-center justify-center gap-2 rounded-2xl px-3 py-2.5 text-[16px] font-black tracking-wide ${
                      canStart
                        ? "race-primary text-white"
                        : "cursor-not-allowed border border-white/[0.08] bg-white/[0.05] text-white/35"
                    }`}
                    onClick={requestStart}
                  >
                    <Icon name="flag" className="h-5 w-5" />
                    {netStatus !== "connected"
                      ? "开始比赛 · 单人先跑"
                      : !isHost
                        ? "等待房主开始"
                        : allReady
                          ? "开始比赛 · 3 圈"
                          : `还差 ${notReadyCount} 人准备`}
                  </button>
                </div>
                <div className="mt-2 flex gap-2">
                  <button
                    type="button"
                    className="race-btn flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-xl border border-white/[0.09] bg-white/[0.04] px-3 py-2 text-[13px] font-black text-white/80 hover:border-[#45ddff]/45 hover:text-white"
                    onClick={freeDrive}
                  >
                    <Icon name="gauge" className="h-4.5 w-4.5 text-[#45ddff]" />
                    自由练习
                  </button>
                  <button
                    type="button"
                    className="race-btn flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-xl border border-white/[0.09] bg-white/[0.04] px-3 py-2 text-[13px] font-black text-white/60 hover:border-white/25 hover:text-white"
                    onClick={() => exitToHome("room")}
                  >
                    <Icon name="exit" className="h-4.5 w-4.5" />
                    离开房间
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Finish panel */}
      {phase === "finished" && (
        <div className="pointer-events-none absolute inset-0 z-30 flex items-end justify-center bg-gradient-to-t from-[#07131d]/58 via-transparent to-transparent p-3 pb-safe-offset-24 sm:items-center sm:p-6">
          <div className="race-sheet race-panel-in pointer-events-auto max-h-[84dvh] w-full max-w-[20rem] touch-pan-y overflow-y-auto overscroll-contain rounded-[1.4rem]">
            <div className="race-checker h-1 opacity-90" />
            <div className="p-3">
              <div className="text-center">
                <span className="mx-auto flex h-11 w-11 items-center justify-center rounded-full border border-[#ffe08a]/55 bg-gradient-to-br from-[#ffe08a] via-[#ffc93c] to-[#ff8a2a] text-[#5c3605] shadow-[0_18px_42px_rgba(255,170,40,0.42),inset_0_2px_5px_rgba(255,255,255,0.65)]">
                  <Icon name="trophy" className="h-6 w-6" />
                </span>
                <p className="mt-2 text-[10px] font-black tracking-[0.28em] text-[#b8f135]">RACE COMPLETE</p>
                <h2 className="mt-0.5 text-[1.3rem] leading-tight font-black tracking-wide">
                  完赛！第 {hud?.rank} 名
                </h2>
                <p className="mt-1 text-[12px] font-semibold text-white/52">
                  {spec.name} · {roomLabel}
                </p>
              </div>

              <div className="race-num mt-3 grid grid-cols-3 gap-1.5 text-center">
                <div className="race-glass-soft rounded-xl px-1.5 py-2">
                  <p className="text-[10px] font-black tracking-wider text-white/42">名次</p>
                  <p className="mt-0.5 text-lg leading-none font-black text-[#ffc93c]">P{hud?.rank}</p>
                </div>
                <div className="race-glass-soft rounded-xl px-1.5 py-2">
                  <p className="text-[10px] font-black tracking-wider text-white/42">总用时</p>
                  <p className="mt-0.5 truncate font-mono text-[13px] leading-none font-black">{formatMs(hud?.finishMs)}</p>
                </div>
                <div className="race-glass-soft rounded-xl px-1.5 py-2">
                  <p className="text-[10px] font-black tracking-wider text-[#b8f135]/62">最佳单圈</p>
                  <p className="mt-0.5 truncate font-mono text-[13px] leading-none font-black text-[#d8ff8a]">{formatMs(hud?.bestLapMs)}</p>
                </div>
              </div>

              <ol className="mt-3 space-y-1">
                {racers.map((r, i) => (
                  <li
                    key={r.id}
                    className={`flex min-h-8 items-center gap-1.5 rounded-lg px-2 py-0.5 text-[12px] ${
                      r.isSelf
                        ? "border border-[#ffc93c]/45 bg-gradient-to-r from-[#ffc93c]/24 to-[#ff5a2a]/14 font-black shadow-[0_10px_26px_rgba(255,160,40,0.16)]"
                        : "border border-white/7 bg-white/[0.055] text-white/84"
                    }`}
                  >
                    <RankBadge rank={i + 1} large />
                    <span
                      className="h-3 w-3 shrink-0 rounded-full border border-white/45"
                      style={{ backgroundColor: r.color }}
                    />
                    <span className="min-w-0 flex-1 truncate">
                      {r.name}
                      {r.isSelf ? <span className="ml-1.5 rounded-full bg-[#ffc93c] px-1.5 py-0.5 text-[9px] font-black text-[#2a1a05]">你</span> : null}
                      {r.isAI ? <span className="ml-1.5 rounded bg-white/10 px-1 py-0.5 text-[8px] font-bold text-white/48">AI</span> : null}
                      {r.finished ? <span className="ml-1.5 rounded-full bg-[#b8f135]/85 px-1.5 py-0.5 text-[9px] font-black text-[#223a05]">✓ 已完赛</span> : <span className="ml-1.5 rounded-full bg-white/12 px-1.5 py-0.5 text-[9px] font-bold text-white/55">进行中</span>}
                    </span>
                    <span className="race-num shrink-0 font-mono text-[12px] font-bold text-white/62">
                      {r.finished ? formatMs(r.finishMs) : `第${r.lap}圈进行中`}
                    </span>
                  </li>
                ))}
              </ol>

              <div className="mt-3 flex gap-1.5">
                <button
                  type="button"
                  className="race-primary race-btn flex min-h-11 flex-1 items-center justify-center gap-1.5 rounded-xl px-2.5 py-2 text-[15px] font-black text-white"
                  onClick={mode === "local" ? startLocalRace : backToLobby}
                >
                  <Icon name="flag" className="h-5 w-5" />
                  再来一局
                </button>
                <button
                  type="button"
                  className="race-glass-soft race-btn min-h-11 rounded-xl px-2.5 py-2 text-[13px] font-black text-white/88 hover:border-[#45ddff]/42"
                  onClick={freeDrive}
                >
                  自由驾驶
                </button>
                <button
                  type="button"
                  aria-label="退出比赛，回主界面"
                  className="race-glass-soft race-btn flex min-h-11 items-center justify-center gap-1 rounded-xl px-2.5 py-2 text-[13px] font-black text-[#ffc93c] hover:border-[#ffc93c]/45"
                  onClick={exitToMain}
                >
                  <Icon name="exit" className="h-4.5 w-4.5" />
                  退出
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Pause menu: local freeze only — in multiplayer the room keeps
          racing, only your car stops (clock shifts on resume). */}
      {paused && step === "race" && phase !== "finished" && (
        <div className="absolute inset-0 z-40 flex items-center justify-center bg-[#07131d]/55 p-4 backdrop-blur-[2px]">
          <div className="race-sheet race-panel-in w-full max-w-[19rem] rounded-[1.4rem]">
            <div className="race-checker h-1 opacity-90" />
            <div className="p-4">
              <div className="text-center">
                <span className="mx-auto flex h-11 w-11 items-center justify-center rounded-full border border-[#ffc93c]/55 bg-[#ffc93c]/18 text-[#ffc93c]">
                  <Icon name="pause" className="h-6 w-6" />
                </span>
                <h2 className="mt-2 text-[1.35rem] leading-tight font-black tracking-wide">已暂停</h2>
                <p className="mt-1 text-[12px] font-semibold text-white/55">
                  {practice
                    ? "练习暂停中，计时已停"
                    : mode === "local"
                      ? "本地比赛暂停中，计时已停"
                      : "多人比赛只暂停你自己，其他玩家继续比赛"}
                </p>
              </div>
              <div className="mt-3.5 flex flex-col gap-1.5">
                <button
                  type="button"
                  className="race-primary race-btn flex min-h-11 items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-[15px] font-black text-white"
                  onClick={togglePause}
                >
                  <Icon name="play" className="h-5 w-5" />
                  继续{practice ? "练习" : "比赛"}
                </button>
                <button
                  type="button"
                  className="race-glass-soft race-btn flex min-h-11 items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-[14px] font-black text-white/90"
                  onClick={restartFromPause}
                >
                  <Icon name="restart" className="h-4.5 w-4.5 text-[#45ddff]" />
                  重新开始
                </button>
                {practice && (
                  <button
                    type="button"
                    className="race-glass-soft race-btn flex min-h-11 items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-[14px] font-black text-white/90"
                    onClick={endPractice}
                  >
                    <Icon name="trophy" className="h-4.5 w-4.5 text-[#ffc93c]" />
                    结束练习 · 看结算
                  </button>
                )}
                <button
                  type="button"
                  className="race-glass-soft race-btn flex min-h-11 items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-[14px] font-black text-white/90"
                  onClick={backToLobby}
                >
                  <Icon name="users" className="h-4.5 w-4.5 text-[#b8f135]" />
                  {mode === "local" ? "退出到主界面" : "退出到大厅"}
                </button>
              </div>
              <p className="mt-2.5 text-center text-[11px] font-semibold text-white/42">
                {mode === "local"
                  ? "开局后不能换车换图，退出后才能换 · 按 Esc / P 继续"
                  : "开局后不能换车换图，退出到大厅后才能换 · 按 Esc / P 继续"}
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Practice settlement */}
      {practiceSummary && (
        <div className="absolute inset-0 z-40 flex items-center justify-center bg-[#07131d]/55 p-4 backdrop-blur-[2px]">
          <div className="race-sheet race-panel-in w-full max-w-[19rem] rounded-[1.4rem]">
            <div className="race-checker h-1 opacity-90" />
            <div className="p-4">
              <div className="text-center">
                <span className="mx-auto flex h-11 w-11 items-center justify-center rounded-full border border-[#ffe08a]/55 bg-gradient-to-br from-[#ffe08a] via-[#ffc93c] to-[#ff8a2a] text-[#5c3605]">
                  <Icon name="trophy" className="h-6 w-6" />
                </span>
                <p className="mt-2 text-[10px] font-black tracking-[0.28em] text-[#b8f135]">PRACTICE DONE</p>
                <h2 className="mt-0.5 text-[1.3rem] leading-tight font-black tracking-wide">练习结算</h2>
                <p className="mt-1 text-[12px] font-semibold text-white/52">
                  {spec.name} · {roomLabel}
                </p>
              </div>
              <div className="race-num mt-3 grid grid-cols-2 gap-1.5 text-center">
                <div className="race-glass-soft rounded-xl px-1.5 py-2">
                  <p className="text-[10px] font-black tracking-wider text-white/42">练习时长</p>
                  <p className="mt-0.5 font-mono text-[15px] leading-none font-black">{formatMs(practiceSummary.ms)}</p>
                </div>
                <div className="race-glass-soft rounded-xl px-1.5 py-2">
                  <p className="text-[10px] font-black tracking-wider text-white/42">行驶距离</p>
                  <p className="mt-0.5 font-mono text-[15px] leading-none font-black">
                    {(practiceSummary.distanceM / 1000).toFixed(2)} km
                  </p>
                </div>
                <div className="race-glass-soft rounded-xl px-1.5 py-2">
                  <p className="text-[10px] font-black tracking-wider text-white/42">最高速度</p>
                  <p className="mt-0.5 font-mono text-[15px] leading-none font-black text-[#ffc93c]">
                    {Math.round(practiceSummary.topSpeedKmh)} km/h
                  </p>
                </div>
                <div className="race-glass-soft rounded-xl px-1.5 py-2">
                  <p className="text-[10px] font-black tracking-wider text-[#b8f135]/62">最佳单圈</p>
                  <p className="mt-0.5 font-mono text-[15px] leading-none font-black text-[#d8ff8a]">
                    {formatMs(practiceSummary.bestLapMs)}
                  </p>
                </div>
              </div>
              <div className="mt-3 flex gap-1.5">
                <button
                  type="button"
                  className="race-primary race-btn flex min-h-11 flex-1 items-center justify-center gap-1.5 rounded-xl px-2.5 py-2 text-[15px] font-black text-white"
                  onClick={() => {
                    setPracticeSummary(null);
                    gameRef.current?.parkAtGrid();
                    gameRef.current?.setPreview(false);
                    gameRef.current?.freeDrive();
                  }}
                >
                  <Icon name="restart" className="h-5 w-5" />
                  再练一次
                </button>
                <button
                  type="button"
                  className="race-glass-soft race-btn min-h-11 rounded-xl px-2.5 py-2 text-[13px] font-black text-white/88"
                  onClick={backToLobby}
                >
                  {mode === "local" ? "回主界面" : "回大厅"}
                </button>
                <button
                  type="button"
                  aria-label="退出练习，回主界面"
                  className="race-glass-soft race-btn flex min-h-11 items-center justify-center gap-1 rounded-xl px-2.5 py-2 text-[13px] font-black text-[#ffc93c]"
                  onClick={exitToMain}
                >
                  <Icon name="exit" className="h-4.5 w-4.5" />
                  退出
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Help */}
      {helpOpen && (
        <div className="race-sheet race-panel-in absolute top-2.5 left-2.5 z-40 max-h-[76dvh] w-[min(92vw,20rem)] touch-pan-y overflow-y-auto overscroll-contain rounded-[1.1rem] text-[12px] leading-relaxed sm:top-3 sm:left-3">
          <div className="race-checker h-1 opacity-90" />
          <div className="p-3">
            <div className="flex items-center justify-between gap-3">
              <div>
                <p className="text-[10px] font-black tracking-[0.24em] text-[#b8f135]">CONTROLS</p>
                <p className="mt-0.5 text-[15px] font-black">操作说明</p>
              </div>
              <button
                type="button"
                aria-label="关闭操作说明"
                className="race-glass-soft race-btn flex h-8 w-8 items-center justify-center rounded-full text-white/78 hover:text-white"
                onClick={() => setHelpOpen(false)}
              >
                <Icon name="close" className="h-5 w-5" />
              </button>
            </div>
            <ul className="mt-2 space-y-1 text-white/82">
              {isTouch ? (
                autoThrottleActive ? (
                  <>
                    <HelpRow keys={["AUTO"]} text="自动油门，GO 后全油门，不用按油门；MANUAL 为手动油门" />
                    <HelpRow keys={["◀", "▶"]} text="右下方向键转向" />
                    <HelpRow keys={["氮气"]} text="左下按钮，按住加速；漂移在它左边，后退在漂移上方" />
                    <HelpRow keys={["漂移", "◀ ▶"]} text="按住漂移加方向甩尾过弯，地上留黑色胎痕，全房间都看得见" />
                    <HelpRow keys={["后退"]} text="按住先减速，停稳后倒车，松开自动加速" />
                    <HelpRow keys={["跳"]} text="跳跃" />
                    <HelpRow keys={["顶部按钮"]} text="暂停、复原、视角、全屏都在屏幕顶部" />
                    <HelpRow keys={["拖拽"]} text="转动视角；横屏视野更宽" />
                  </>
                ) : (
                  <>
                    <HelpRow keys={["◀", "▶"]} text="右下大方向键转向，可与油门同时按住" />
                    <HelpRow keys={["油门", "后退"]} text="前进与后退（后退先减速，停稳后倒车）" />
                    <HelpRow keys={["氮气"]} text="按住并同时踩油门加速" />
                    <HelpRow keys={["漂移", "◀ ▶"]} text="按住漂移加方向甩尾过弯，地上留黑色胎痕，全房间都看得见" />
                    <HelpRow keys={["跳"]} text="跳跃" />
                    <HelpRow keys={["顶部按钮"]} text="暂停、复原、视角、全屏都在屏幕顶部" />
                    <HelpRow keys={["拖拽"]} text="转动视角；横屏视野更宽" />
                  </>
                )
              ) : (
                <>
                  <HelpRow keys={["W", "A", "S", "D"]} text="驾驶与转向，也可用方向键" />
                  <HelpRow keys={["Ctrl"]} text="按住氮气加速" />
                  <HelpRow keys={["Shift", "A / D"]} text="按住 Shift 加方向漂移过弯，地上留黑色胎痕，全房间都看得见" />
                  <HelpRow keys={["空格"]} text="跳跃" />
                  <HelpRow keys={["H", "1–4"]} text="喇叭与表情气泡" />
                  <HelpRow keys={["R", "C"]} text="复原落回赛道中央、切换视角" />
                  <HelpRow keys={["拖拽"]} text="转动视角" />
                </>
              )}
            </ul>
            <div className="mt-2 space-y-1 rounded-xl border border-white/8 bg-black/18 p-2.5 text-[11px] leading-relaxed text-white/58">
              <p>撞到其他车会互相弹开，真人碰撞由服务器统一结算冲量，两边效果一致；山地赛道双侧全程护栏、平地弯道外侧护栏，撞上会刮擦减速但不会掉下去，草地也会减速。</p>
              <p>画质在选车面板切换（流畅 / 均衡 / 精致），帧率持续偏低会自动降一档。渲染优先 WebGPU，浏览器不支持时自动切 WebGL，状态栏会标明当前后端。</p>
              <p>物理由 Rapier WASM 驱动（车辆悬挂、车车与障碍物刚体碰撞），该引擎让游戏包体积增加了约 4.2MB；加载失败时自动回退手写物理，状态栏会标明当前物理后端。</p>
              <p>Simon 小车模型缓存在浏览器 IndexedDB 里，每次打开只向服务器确认版本（没变就不重复下载 237KB），模型更新后所有人都会拿到同一版；其他车型是程序化建模、开局已预热。车型与车色走可靠通道同步，大厅里就能看到每个人真实的车。</p>
            </div>
            <button
              type="button"
              className="race-btn mt-2 w-full rounded-lg bg-gradient-to-r from-[#ffc93c] to-[#ff9f2e] px-3 py-2 font-black text-[#2a1a05] shadow-[0_10px_24px_rgba(255,160,40,0.28)]"
              onClick={() => setHelpOpen(false)}
            >
              知道了
            </button>
          </div>
        </div>
      )}
      </OverlayBoundary>
    </div>
  );
}

type IconName =
  | "flag"
  | "users"
  | "trophy"
  | "car"
  | "camera"
  | "volume"
  | "volumeOff"
  | "help"
  | "horn"
  | "rotate"
  | "chevronLeft"
  | "chevronRight"
  | "check"
  | "gauge"
  | "alert"
  | "pause"
  | "play"
  | "restart"
  | "exit"
  | "dice"
  | "fullscreen"
  | "exitFullscreen"
  | "close";

function Icon({ name, className = "h-5 w-5" }: { name: IconName; className?: string }) {
  const paths: Record<IconName, React.ReactNode> = {
    flag: (
      <>
        <path d="M5 21V4" />
        <path d="M5 4h12l-2.5 4L17 12H5" />
      </>
    ),
    users: (
      <>
        <circle cx="9" cy="8" r="3.2" />
        <path d="M3.5 20c.6-3.2 2.6-5 5.5-5s4.9 1.8 5.5 5" />
        <path d="M16 5.4a3.2 3.2 0 0 1 0 5.7M17.8 15.4c1.6.7 2.5 2.2 2.9 4.6" />
      </>
    ),
    trophy: (
      <>
        <path d="M8 4h8v5a4 4 0 0 1-8 0V4Z" />
        <path d="M8 5H4.5a3.5 3.5 0 0 0 3.7 5M16 5h3.5a3.5 3.5 0 0 1-3.7 5" />
        <path d="M12 13v4M8.5 21h7M10 17h4l.7 4H9.3L10 17Z" />
      </>
    ),
    car: (
      <>
        <path d="M4 16l1.4-5.2A2 2 0 0 1 7.3 9.4h9.4a2 2 0 0 1 1.9 1.4L20 16" />
        <path d="M3 16h18v4h-2.2M3 20h2.2M8.5 20h7" />
        <circle cx="7" cy="18" r="1.6" />
        <circle cx="17" cy="18" r="1.6" />
        <path d="M7.2 9.4 9 5.8A1.6 1.6 0 0 1 10.4 5h3.2a1.6 1.6 0 0 1 1.4.8l1.8 3.6" />
      </>
    ),
    camera: (
      <>
        <path d="M4 8h3l1.5-2.5h7L17 8h3a1 1 0 0 1 1 1v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V9a1 1 0 0 1 1-1Z" />
        <circle cx="12" cy="13.5" r="3.4" />
      </>
    ),
    volume: (
      <>
        <path d="M4 9.5v5h3.5L12 19V5L7.5 9.5H4Z" />
        <path d="M15.5 9a4.4 4.4 0 0 1 0 6M18 6.8a7.4 7.4 0 0 1 0 10.4" />
      </>
    ),
    volumeOff: (
      <>
        <path d="M4 9.5v5h3.5L12 19V5L7.5 9.5H4Z" />
        <path d="m16 9.5 5 5M21 9.5l-5 5" />
      </>
    ),
    pause: (
      <>
        <path d="M9 5v14M15 5v14" />
      </>
    ),
    play: (
      <>
        <path d="M7 4.5v15l13-7.5Z" />
      </>
    ),
    restart: (
      <>
        <path d="M20 12a8 8 0 1 1-2.3-5.6M20 3v4h-4" />
      </>
    ),
    exit: (
      <>
        <path d="M14 4h4a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-4" />
        <path d="M10 16l-4-4 4-4M6 12h11" />
      </>
    ),
    help: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M9.7 9.2A2.6 2.6 0 1 1 12 12v1.2" />
        <circle cx="12" cy="17" r="0.6" fill="currentColor" stroke="none" />
      </>
    ),
    horn: (
      <>
        <path d="M4 10v4h3l7 4.5v-13L7 10H4Z" />
        <path d="M17 9.5a4 4 0 0 1 0 5M19.5 7a7.2 7.2 0 0 1 0 10" />
      </>
    ),
    rotate: (
      <>
        <path d="M20 12a8 8 0 1 1-2.3-5.6" />
        <path d="M20 3.8V8h-4.2" />
      </>
    ),
    chevronLeft: <path d="m14.5 5.5-6 6.5 6 6.5" />,
    chevronRight: <path d="m9.5 5.5 6 6.5-6 6.5" />,
    check: <path d="m5 12.5 4.2 4L19 7" />,
    gauge: (
      <>
        <path d="M4.5 19a9 9 0 1 1 15 0" />
        <path d="m12 14 4.2-5.2" />
        <circle cx="12" cy="14" r="1.4" />
        <path d="M6.5 16.5h.01M17.5 16.5h.01M12 7.5h.01" />
      </>
    ),
    alert: (
      <>
        <path d="M12 3.5 22 20H2L12 3.5Z" />
        <path d="M12 9.5v5" />
        <circle cx="12" cy="17.2" r="0.7" fill="currentColor" stroke="none" />
      </>
    ),
    dice: (
      <>
        <rect x="3.5" y="3.5" width="17" height="17" rx="4" />
        <circle cx="8.2" cy="8.2" r="1.35" fill="currentColor" stroke="none" />
        <circle cx="15.8" cy="8.2" r="1.35" fill="currentColor" stroke="none" />
        <circle cx="12" cy="12" r="1.35" fill="currentColor" stroke="none" />
        <circle cx="8.2" cy="15.8" r="1.35" fill="currentColor" stroke="none" />
        <circle cx="15.8" cy="15.8" r="1.35" fill="currentColor" stroke="none" />
      </>
    ),
    fullscreen: (
      <>
        <path d="M4 9V5a1 1 0 0 1 1-1h4M15 4h4a1 1 0 0 1 1 1v4M20 15v4a1 1 0 0 1-1 1h-4M9 20H5a1 1 0 0 1-1-1v-4" />
      </>
    ),
    exitFullscreen: (
      <>
        <path d="M9 4v4a1 1 0 0 1-1 1H4M20 9h-4a1 1 0 0 1-1-1V4M15 20v-4a1 1 0 0 1 1-1h4M4 15h4a1 1 0 0 1 1 1v4" />
      </>
    ),
    close: <path d="m6 6 12 12M18 6 6 18" />,
  };
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
    >
      {paths[name]}
    </svg>
  );
}

interface MetricSegment {
  label: string;
  value: string;
  /** Status dot colour class. */
  dot: string;
  /** Value text colour class. */
  tone: string;
}

/** Always-on key-metrics pill: FPS · WS · WT (+ sync delay while
    position sync runs). One line, tabular numbers, status dots —
    readable at a glance without covering the track. */
function KeyMetricsBar({
  segments,
  compact,
}: {
  segments: MetricSegment[];
  compact: boolean;
}) {
  return (
    <div
      className={`race-glass race-num flex items-center whitespace-nowrap rounded-full ${
        compact ? "gap-1.5 px-2 py-0.5 text-[10px]" : "gap-2.5 px-3 py-1 text-[11px]"
      } font-black`}
      role="status"
      aria-label={`关键指标：${segments.map((s) => `${s.label} ${s.value}`).join("，")}`}
    >
      {segments.map((seg, i) => (
        <span key={`${seg.label}-${i}`} className="flex items-center gap-1">
          {i > 0 && <span className="mr-0.5 h-3 w-px bg-white/16" aria-hidden="true" />}
          <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${seg.dot}`} aria-hidden="true" />
          {seg.label && <span className="tracking-wide text-white/52">{seg.label}</span>}
          <span className={seg.tone}>{seg.value}</span>
        </span>
      ))}
    </div>
  );
}

/** Bright stat cells for the status card: big saturated values on the
    deep-navy sheet so FPS / draw calls / triangles read at a glance
    instead of the old dim 9px mono strip. */
function StatusStatGrid({ hud }: { hud: HudState | null }) {
  const cells: Array<{ value: string; label: string; color: string }> =
    hud?.mode === "2d"
      ? [
          { value: "2D", label: "兜底渲染", color: "text-[#ffc93c]" },
          { value: String(hud.fps), label: "FPS", color: "text-[#b8f135]" },
          { value: "—", label: "三角面", color: "text-[#45ddff]" },
        ]
      : [
          { value: String(hud?.fps ?? 0), label: "FPS", color: "text-[#b8f135]" },
          { value: String(hud?.drawCalls ?? 0), label: "DC", color: "text-[#45ddff]" },
          {
            value: `${((hud?.triangles ?? 0) / 1000).toFixed(0)}k`,
            label: "三角面",
            color: "text-[#ffc93c]",
          },
        ];
  return (
    <div className="race-num grid grid-cols-3 gap-1">
      {cells.map((cell) => (
        <div
          key={cell.label}
          className="rounded-md border border-white/8 bg-black/28 px-1 py-1 text-center"
        >
          <p className={`truncate font-mono text-[14px] leading-none font-black sm:text-[15px] ${cell.color}`}>
            {cell.value}
          </p>
          <p className="mt-1 text-[9px] leading-none font-bold tracking-wider text-white/55">
            {cell.label}
          </p>
        </div>
      ))}
    </div>
  );
}

/** Square status card under the cockpit: connection line, bright
    performance numbers, and backend/physics/quality chips. Detail
    chips hide on short (landscape phone) screens so the card never
    pushes into the driving controls. */
function StatusCard({
  hud,
  connectionText,
  tone,
  pulse,
}: {
  hud: HudState | null;
  connectionText: string;
  tone: string;
  pulse: boolean;
}) {
  const chips: Array<{ text: string; color: string }> =
    hud?.mode === "3d"
      ? [
          {
            text: hud.backend === "webgpu" ? "WebGPU" : "WebGL",
            color: "border-[#c9a7ff]/40 bg-[#c9a7ff]/16 text-[#e2ccff]",
          },
          {
            text: hud.physics === "rapier" ? "Rapier物理" : "手写物理",
            color: "border-[#45ddff]/40 bg-[#45ddff]/14 text-[#a5ecff]",
          },
          {
            text: `画质${QUALITY_TIERS[hud.quality].label}`,
            color: "border-[#ff9f43]/42 bg-[#ff9f43]/16 text-[#ffd3a3]",
          },
          {
            text: `${hud.pixelRatio}x · MSAA${hud.msaa ? "开" : "关"}${hud.shadowMap > 0 ? ` · 阴影${hud.shadowMap}` : ""}`,
            color: "border-white/18 bg-white/9 text-white/88",
          },
          {
            text:
              hud.modelCache === "indexeddb"
                ? "模型缓存·IDB"
                : hud.modelCache === "network"
                  ? "模型已缓存"
                  : hud.modelCache === "unavailable"
                    ? "模型直连"
                    : "模型加载中",
            color: "border-[#b8f135]/40 bg-[#b8f135]/14 text-[#dcffa3]",
          },
        ]
      : [];
  return (
    <div className="race-sheet race-panel-in w-[9.6rem] overflow-hidden rounded-xl sm:w-[11.25rem]">
      <div className="race-checker h-1 opacity-90" />
      <div className="p-2 sm:p-2.5">
        <p className="mb-1.5 flex items-center gap-1.5 text-[11px] leading-tight font-black text-white">
          <span
            className={`h-2 w-2 shrink-0 rounded-full ${tone} ${pulse ? "race-pulse-dot" : ""}`}
          />
          <span className="min-w-0 truncate">{connectionText}</span>
        </p>
        <StatusStatGrid hud={hud} />
        {chips.length > 0 && (
          <div className="mt-1.5 flex flex-wrap gap-1 [@media(max-height:500px)]:hidden">
            {chips.map((chip) => (
              <span
                key={chip.text}
                className={`rounded-md border px-1.5 py-0.5 text-[10px] leading-tight font-black whitespace-nowrap ${chip.color}`}
              >
                {chip.text}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function ConnectionBadge({ label, tone }: { label: string; tone: string }) {
  return (
    <span className="race-glass-soft inline-flex max-w-full items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-black text-white/78">
      <span className={`h-2 w-2 shrink-0 rounded-full ${tone} ${tone.includes("emerald") ? "race-pulse-dot" : ""}`} />
      <span className="truncate">{label}</span>
    </span>
  );
}

/** One lobby row. Memoized on the player object identity, which
    syncLobbyPlayers preserves for unchanged players — snapshots and
    HUD ticks therefore never repaint a stable row's text. */
/** True for light paint colors (white/silver cars) so the avatar
    initial can switch to dark text and stay readable. */
function isLightHex(hex: string): boolean {
  const m = /^#([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return false;
  const n = parseInt(m[1]!, 16);
  const lum =
    0.2126 * ((n >> 16) & 255) + 0.7152 * ((n >> 8) & 255) + 0.0722 * (n & 255);
  return lum > 165;
}

const LobbyRow = memo(function LobbyRow({
  player: pl,
  isSelf,
  isHost,
}: {
  player: NetPlayer;
  isSelf: boolean;
  isHost: boolean;
}) {
  const plCar = carById(resolveCarId(pl.car, "seal"));
  return (
    <li
      className={`flex min-h-[3.25rem] items-center gap-3 rounded-2xl px-3 py-2 ${
        isSelf
          ? "border border-[#ffc93c]/50 bg-gradient-to-r from-[#ffc93c]/[0.16] to-[#ff5a2a]/[0.08]"
          : "border border-white/[0.08] bg-white/[0.04]"
      }`}
    >
      <span
        className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border-2 border-white/55 text-[13px] font-black shadow-[0_4px_10px_rgba(0,0,0,0.35)]"
        style={{
          backgroundColor: pl.color,
          color: isLightHex(pl.color) ? "#22303c" : "#ffffff",
          textShadow: isLightHex(pl.color)
            ? "none"
            : "0 1px 3px rgba(0,0,0,0.55)",
        }}
        aria-hidden="true"
      >
        {pl.name.slice(0, 1)}
      </span>
      <span className="min-w-0 flex-1">
        <span className="flex items-center gap-1.5">
          <span className="truncate text-[14px] leading-tight font-black">{pl.name}</span>
          {isHost && (
            <span className="shrink-0 rounded-full bg-[#ffc93c] px-1.5 py-px text-[9px] font-black text-[#2a1a05]">
              房主
            </span>
          )}
          {isSelf && (
            <span className="shrink-0 rounded-full bg-white/16 px-1.5 py-px text-[9px] font-black text-white/90">
              你
            </span>
          )}
        </span>
        <span className="mt-0.5 block truncate text-[11px] leading-tight font-semibold text-white/45">
          {plCar.name}
        </span>
      </span>
      <CarSilhouette carId={plCar.id} className="h-5 w-12 shrink-0 text-white/45 max-sm:hidden" />
      {pl.ready ? (
        <span className="flex shrink-0 items-center gap-1 rounded-full bg-[#b8f135] py-1 pr-2.5 pl-1.5 text-[11px] font-black text-[#223a05]">
          <Icon name="check" className="h-3.5 w-3.5" />
          已准备
        </span>
      ) : (
        <span className="shrink-0 rounded-full border border-white/12 px-2.5 py-1 text-[11px] font-bold text-white/40">
          未准备
        </span>
      )}
    </li>
  );
});

function RankBadge({
  rank,
  large = false,
  mini = false,
}: {
  rank: number;
  large?: boolean;
  /** Mobile leaderboard strip: smaller number chip. */
  mini?: boolean;
}) {
  const tone =
    rank === 1
      ? "border-[#ffe08a]/70 bg-gradient-to-b from-[#ffe08a] to-[#f5a623] text-[#4a2c04] shadow-[0_5px_14px_rgba(245,166,35,0.34)]"
      : rank === 2
        ? "border-white/65 bg-gradient-to-b from-white to-[#aebbc4] text-[#26343e] shadow-[0_5px_14px_rgba(190,205,215,0.24)]"
        : rank === 3
          ? "border-[#ffb08a]/65 bg-gradient-to-b from-[#e89a68] to-[#a85a32] text-[#fff3e8] shadow-[0_5px_14px_rgba(200,110,60,0.28)]"
          : "border-white/12 bg-white/8 text-white/58";
  return (
    <span
      className={`race-num flex shrink-0 items-center justify-center border font-mono font-black ${tone} ${
        large
          ? "h-5 w-5 rounded-lg text-[11px]"
          : mini
            ? "h-4 w-4 rounded text-[9px]"
            : "h-[18px] w-[18px] rounded-lg text-[9px]"
      }`}
    >
      {rank}
    </span>
  );
}

/** Point on a gauge dial: deg 0 = straight up, clockwise positive. */
function gaugePoint(cx: number, cy: number, r: number, deg: number): [number, number] {
  const rad = (deg * Math.PI) / 180;
  return [cx + r * Math.sin(rad), cy - r * Math.cos(rad)];
}

function gaugeArc(cx: number, cy: number, r: number, startDeg: number, endDeg: number): string {
  const [x1, y1] = gaugePoint(cx, cy, r, startDeg);
  const [x2, y2] = gaugePoint(cx, cy, r, endDeg);
  const large = endDeg - startDeg > 180 ? 1 : 0;
  return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
}

/**
 * One needle dial: 240° sweep (-120°..+120°), tick ring that lights up
 * to the current value, gradient progress arc, red zone, and a needle
 * whose CSS transition (spring overshoot, see theme.css) animates
 * between the 10Hz HUD updates. While `flowing`, animated dashes run
 * along the arc and a pulse ring glows behind the dial.
 */
function GaugeDial({
  value,
  label,
  centerText,
  centerTone,
  gradientId,
  stops,
  flowing,
  needleClassName,
  showNumbers,
  className,
}: {
  value: number;
  label: string;
  centerText: string;
  centerTone: string;
  gradientId: string;
  stops: [string, string, string];
  flowing: boolean;
  needleClassName: string;
  showNumbers: boolean;
  className: string;
}) {
  const cx = 60;
  const cy = 60;
  const r = 46;
  const arcLen = r * ((240 * Math.PI) / 180);
  const v = Math.min(1, Math.max(0, value));
  const needleDeg = -120 + v * 240;
  return (
    <svg
      viewBox="0 0 120 120"
      className={className}
      aria-hidden="true"
      style={{ filter: "drop-shadow(0 6px 14px rgba(3,12,19,0.38))" }}
    >
      <defs>
        <linearGradient id={gradientId} x1="0%" y1="100%" x2="100%" y2="0%">
          <stop offset="0%" stopColor={stops[0]} />
          <stop offset="55%" stopColor={stops[1]} />
          <stop offset="100%" stopColor={stops[2]} />
        </linearGradient>
        <radialGradient id={`${gradientId}-face`} cx="50%" cy="38%" r="72%">
          <stop offset="0%" stopColor="rgba(28,44,60,0.88)" />
          <stop offset="70%" stopColor="rgba(12,22,34,0.86)" />
          <stop offset="100%" stopColor="rgba(7,15,24,0.9)" />
        </radialGradient>
      </defs>
      {/* Circular dial face — the dials float on their own, no panel. */}
      <circle
        cx={cx}
        cy={cy}
        r={57}
        fill={`url(#${gradientId}-face)`}
        stroke="rgba(255,255,255,0.22)"
        strokeWidth="1.2"
      />
      <circle
        cx={cx}
        cy={cy}
        r={53.5}
        fill="none"
        stroke="rgba(255,255,255,0.07)"
        strokeWidth="1"
      />
      {flowing && (
        <circle
          cx={cx}
          cy={cy}
          r={58.6}
          fill="none"
          stroke="#b8f135"
          strokeWidth="1.6"
          className="race-gauge-pulse"
        />
      )}
      {/* Track + red zone + value arc */}
      <path d={gaugeArc(cx, cy, r, -120, 120)} fill="none" stroke="rgba(255,255,255,0.12)" strokeWidth="7" strokeLinecap="round" />
      <path d={gaugeArc(cx, cy, r, 81.6, 120)} fill="none" stroke="rgba(255,90,42,0.5)" strokeWidth="7" strokeLinecap="round" />
      <path
        d={gaugeArc(cx, cy, r, -120, 120)}
        fill="none"
        stroke={`url(#${gradientId})`}
        strokeWidth="7"
        strokeLinecap="round"
        strokeDasharray={arcLen}
        strokeDashoffset={arcLen * (1 - v)}
        className="race-gauge-arc"
        style={flowing ? { filter: "drop-shadow(0 0 6px rgba(184,241,53,0.75))" } : undefined}
      />
      {flowing && (
        <path
          d={gaugeArc(cx, cy, r, -120, 120)}
          fill="none"
          stroke="rgba(255,255,255,0.85)"
          strokeWidth="2.4"
          strokeLinecap="round"
          strokeDasharray="5 15"
          className="race-gauge-flow"
        />
      )}
      {/* Ticks: 13 over the sweep, lit up to the current value */}
      {Array.from({ length: 13 }, (_, i) => {
        const deg = -120 + i * 20;
        const major = i % 3 === 0;
        const [x1, y1] = gaugePoint(cx, cy, major ? 32 : 35, deg);
        const [x2, y2] = gaugePoint(cx, cy, 39, deg);
        const lit = i / 12 <= v + 0.001;
        return (
          <line
            key={i}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={lit ? "#f7f3e8" : "rgba(255,255,255,0.28)"}
            strokeWidth={major ? 2.2 : 1.3}
            strokeLinecap="round"
            className="race-gauge-tick"
          />
        );
      })}
      {showNumbers &&
        ([0, 50, 100] as const).map((n) => {
          const [x, y] = gaugePoint(cx, cy, 25, -120 + (n / 100) * 240);
          return (
            <text
              key={n}
              x={x}
              y={y + 2.5}
              textAnchor="middle"
              fontSize="7.5"
              fontWeight="800"
              fill="rgba(255,255,255,0.45)"
              className="race-num"
            >
              {n}
            </text>
          );
        })}
      {/* Needle + hub */}
      <g
        className={needleClassName}
        style={{ transform: `rotate(${needleDeg}deg)`, transformOrigin: `${cx}px ${cy}px` }}
      >
        <polygon
          points={`${cx},${cy - 41} ${cx + 3.4},${cy} ${cx},${cy + 8} ${cx - 3.4},${cy}`}
          fill="#f7f3e8"
          stroke="rgba(7,19,29,0.45)"
          strokeWidth="0.8"
          strokeLinejoin="round"
        />
        <circle cx={cx} cy={cy - 34} r="2.1" fill={stops[2]} />
      </g>
      <circle cx={cx} cy={cy} r="6.5" fill="#0c1b28" stroke="rgba(255,255,255,0.55)" strokeWidth="1.6" />
      <circle cx={cx} cy={cy} r="2.4" fill={stops[1]} />
      {/* Readout under the hub */}
      <text x={cx} y={87} textAnchor="middle" fontSize="17" fontWeight="900" fill={centerTone} className="race-num">
        {centerText}
      </text>
      <text x={cx} y={101} textAnchor="middle" fontSize={label.length > 4 ? 8.5 : 10} fontWeight="900" letterSpacing="1.5" fill="rgba(255,255,255,0.82)">
        {label}
      </text>
    </svg>
  );
}

/**
 * Instrument cluster: big power-output dial + smaller nitro dial.
 * Desktop shows both at the bottom-right; mobile shows the power
 * dial alone in the top-left corner (showNitro=false). Nitro has
 * no tank in this game (hold to boost), so its needle swings to
 * full while firing and rests at zero otherwise — the swing, flow
 * dashes and pulse ring are the release animation.
 */
function PowerGaugeCluster({
  power,
  boosting,
  autoThrottle,
  compact,
  showNitro = true,
}: {
  power: number;
  boosting: boolean;
  autoThrottle: boolean;
  compact: boolean;
  showNitro?: boolean;
}) {
  const pct = Math.round(power * 100);
  return (
    <div
      role="img"
      aria-label={
        showNitro
          ? `动力输出 ${pct}%，氮气${boosting ? "释放中" : "待命"}，${autoThrottle ? "AUTO" : "MANUAL"}`
          : `动力输出 ${pct}%，${autoThrottle ? "AUTO" : "MANUAL"}`
      }
      className="race-panel-in transition-[filter] duration-300"
      style={
        boosting
          ? { filter: "drop-shadow(0 0 18px rgba(184,241,53,0.45))" }
          : undefined
      }
    >
      <div className="flex items-end gap-1.5">
        <GaugeDial
          value={power}
          label="动力输出"
          centerText={`${pct}%`}
          centerTone={boosting ? "#d8ff8a" : "#ffffff"}
          gradientId="race-gauge-power"
          stops={["#45ddff", "#b8f135", "#ff5a2a"]}
          flowing={boosting}
          needleClassName="race-gauge-needle"
          showNumbers
          className={compact ? "block h-[4.75rem] w-[4.75rem]" : "block h-32 w-32 sm:h-36 sm:w-36"}
        />
        {showNitro && (
          <GaugeDial
            value={boosting ? 0.96 : 0}
            label="氮气"
            centerText={boosting ? "释放中" : "待命"}
            centerTone={boosting ? "#b8f135" : "rgba(255,255,255,0.55)"}
            gradientId="race-gauge-nitro"
            stops={["#2ec4b6", "#b8f135", "#ffc93c"]}
            flowing={boosting}
            needleClassName="race-gauge-needle-nitro"
            showNumbers={false}
            className={compact ? "block h-14 w-14" : "block h-[5.5rem] w-[5.5rem] sm:h-24 sm:w-24"}
          />
        )}
      </div>
    </div>
  );
}

function MiniMap({
  racers,
  mapId,
  compact = false,
}: {
  racers: RacerRow[];
  mapId: MapId;
  compact?: boolean;
}) {
  const geo = MAP_GEO[mapId];
  return (
    <div className={`relative overflow-hidden rounded-xl border border-white/13 bg-[rgba(10,14,24,0.45)] shadow-[inset_0_1px_0_rgba(255,255,255,0.09),inset_0_-18px_30px_rgba(0,0,0,0.22)] ${compact ? "mt-1.5" : "mt-2 max-lg:landscape:hidden"}`}>
      {!compact && (
        <div className="absolute top-1.5 left-2 z-10 flex items-center gap-1 text-[8px] font-black tracking-[0.18em] text-white/42">
          <Icon name="flag" className="h-3 w-3 text-[#ffc93c]" />
          TRACK
        </div>
      )}
      <svg
        viewBox="0 0 100 100"
        className={compact ? "block h-[4.4rem] w-full" : "block h-24 w-full"}
        role="img"
        aria-label="赛道小地图，显示所有车手位置"
      >
        <defs>
          <filter id="race-map-glow" x="-30%" y="-30%" width="160%" height="160%">
            <feGaussianBlur stdDeviation="1.6" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>
        <path d={geo.path} fill="rgba(126,200,80,0.08)" stroke="rgba(255,255,255,0.16)" strokeWidth="7" strokeLinejoin="round" />
        <path d={geo.path} fill="none" stroke="rgba(5,15,22,0.72)" strokeWidth="4.8" strokeLinejoin="round" />
        <path d={geo.path} fill="none" stroke="#f7f3e8" strokeWidth="1.15" strokeDasharray="3.2 2.4" strokeLinejoin="round" opacity="0.82" />
        <circle cx={geo.start[0]} cy={geo.start[1]} r="2.3" fill="#ffc93c" stroke="#07131d" strokeWidth="0.8" />
        {racers
          .filter((r) => !r.isSelf)
          .map((r) => {
            const [x, y] = geo.point(r.x, r.z);
            return (
              <circle
                key={r.id}
                cx={x}
                cy={y}
                r={r.isAI ? 2.15 : 2.55}
                fill={r.color}
                stroke="rgba(255,255,255,0.88)"
                strokeWidth="0.75"
                opacity={r.isAI ? 0.86 : 1}
              />
            );
          })}
        {racers
          .filter((r) => r.isSelf)
          .map((r) => {
            const [x, y] = geo.point(r.x, r.z);
            const deg = (-r.heading * 180) / Math.PI;
            return (
              <g key={r.id} transform={`translate(${x} ${y}) rotate(${deg})`} filter="url(#race-map-glow)">
                <circle r="5.2" fill="rgba(184,241,53,0.18)" stroke="rgba(184,241,53,0.5)" strokeWidth="0.7" />
                <path d="M5.2 0 L-3.6 -3.4 L-1.8 0 L-3.6 3.4 Z" fill="#b8f135" stroke="#07131d" strokeWidth="0.75" strokeLinejoin="round" />
              </g>
            );
          })}
      </svg>
    </div>
  );
}

function CarSilhouette({ carId, className }: { carId: CarId; className?: string }) {
  const body =
    carId === "yangwangu9"
      ? // Convertible supercar: open cockpit, windshield only, wing stays.
        "M2 29 L10 24 Q20 20 30 18 L38 17 L52 17 L56 9 L60 9 L66 17 L82 20 Q93 21 95 26 L95 30 L84 30 A8 8 0 0 0 68 30 L33 30 A8 8 0 0 0 17 30 L3 30 Q1 30 2 29 Z"
      : carId === "shark"
      ? "M3 30 L3 18 L34 18 L38 9 Q39 7 43 7 L64 7 Q68 7 70 11 L76 18 L90 19 Q94 20 94 25 L94 30 L84 30 A8 8 0 0 0 68 30 L34 30 A8 8 0 0 0 18 30 Z"
      : carId === "fangchengbao"
      ? "M8 28 L8 13 Q8 9 13 9 L58 8 Q64 8 68 12 L76 17 L88 19 Q93 20 93 25 L93 30 L84 30 A8 8 0 0 0 68 30 L34 30 A8 8 0 0 0 18 30 L9 30 Q7 30 8 28 Z"
      : carId === "songplus" || carId === "yuanplus"
      ? "M5 25 L9 15 Q10 11 15 10 L27 8 Q34 7 40 11 L49 15 Q58 17 66 19 L82 22 Q90 23 91 27 L91 30 L82 30 A8 8 0 0 0 66 30 L34 30 A8 8 0 0 0 18 30 L6 30 Q3 30 5 25 Z"
      : carId === "simon"
        ? "M14 20 L16 9 Q17 5 22 5 L58 5 Q64 5 68 9 L78 14 L88 16 Q93 17 93 21 L92 24 L84 24 L68 24 L34 24 L18 24 L13 24 Q12 22 14 20 Z"
        : carId === "seagull"
        ? "M6 27 L12 18 Q15 13 23 12 L39 10 Q48 9 55 14 L66 19 Q80 21 88 24 Q93 26 92 30 L83 30 A8 8 0 0 0 67 30 L34 30 A8 8 0 0 0 18 30 L7 30 Q4 30 6 27 Z"
        : carId === "han" || carId === "qinplus"
        ? // Convertibles: open cockpit dip, only the windshield rises.
          "M3 28 L12 21 Q20 18 30 17 L38 16 L52 16 L56 8 L60 8 L66 16 L84 19 Q93 21 94 26 L94 30 L84 30 A8 8 0 0 0 68 30 L33 30 A8 8 0 0 0 17 30 L4 30 Q1 30 3 28 Z"
        : "M3 28 L14 21 Q25 18 35 12 Q43 7 53 9 Q64 11 72 17 L88 21 Q94 23 94 27 L94 30 L84 30 A8 8 0 0 0 68 30 L33 30 A8 8 0 0 0 17 30 L4 30 Q1 30 3 28 Z";
  return (
    <svg aria-hidden="true" viewBox="0 0 96 38" className={className} fill="none">
      <path d={body} fill="currentColor" opacity="0.9" />
      <path
        d={carId === "shark" ? "M42 11 L63 11 L68 17 L40 17 Z" : carId === "fangchengbao" || carId === "songplus" || carId === "yuanplus" ? "M18 13 L29 11 L38 11 L38 17 L16 17 Z M42 11 L51 14 L58 17 L42 17 Z" : carId === "han" || carId === "qinplus" || carId === "yangwangu9" ? "M54 10 L59 10 L64 16 L58 16 Z" : "M31 15 Q39 10 48 11 L56 16 L31 17 Z"}
        fill="#0c1b28"
        opacity="0.72"
      />
      {carId === "yangwangu9" && (
        <>
          <path d="M1 8 H17 L14 12 H3 Z" fill="currentColor" opacity="0.95" />
          <path d="M10 12 L13 21" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
        </>
      )}
      {carId === "shark" && (
        <>
          <path d="M36 18 L36 10 M36 10 L44 10" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" fill="none" />
          <path d="M5 15 H32" stroke="rgba(255,255,255,0.55)" strokeWidth="2" strokeLinecap="round" />
        </>
      )}
      {carId === "fangchengbao" && (
        <>
          <circle cx="6" cy="19" r="6.4" fill="#07131d" stroke="currentColor" strokeWidth="2.4" />
          <path d="M14 6 H58" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />
        </>
      )}
      {carId === "simon" && (
        <path d="M25 23 V29 M76 23 V29" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
      )}
      <circle cx="25" cy="30" r={carId === "simon" ? 7.6 : 6.2} fill="#07131d" stroke="rgba(255,255,255,0.72)" strokeWidth="1.4" />
      <circle cx="76" cy="30" r={carId === "simon" ? 7.6 : 6.2} fill="#07131d" stroke="rgba(255,255,255,0.72)" strokeWidth="1.4" />
      <circle cx="25" cy="30" r="2" fill="rgba(255,255,255,0.78)" />
      <circle cx="76" cy="30" r="2" fill="rgba(255,255,255,0.78)" />
      <path d="M7 24 H18 M78 23 H91" stroke="rgba(255,255,255,0.72)" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  );
}

function HelpRow({ keys, text }: { keys: string[]; text: string }) {
  return (
    <li className="flex items-center gap-2.5 rounded-lg border border-white/7 bg-white/[0.045] px-2.5 py-2">
      <span className="flex w-[8.75rem] shrink-0 flex-wrap gap-1">
        {keys.map((key) => (
          <span key={key} className="race-keycap race-keycap-lg">
            {key}
          </span>
        ))}
      </span>
      <span className="min-w-0 text-[13px] leading-snug font-semibold text-white/76">{text}</span>
    </li>
  );
}

function PerfBar({
  label,
  value,
  tone,
}: {
  label: string;
  value: number;
  tone: "orange" | "amber" | "lime";
}) {
  const filled =
    tone === "orange"
      ? "bg-gradient-to-t from-[#e83a1f] to-[#ff8a3c] shadow-[0_0_10px_rgba(255,106,43,0.42)]"
      : tone === "amber"
        ? "bg-gradient-to-t from-[#f59e0b] to-[#ffd34d] shadow-[0_0_10px_rgba(255,201,60,0.38)]"
        : "bg-gradient-to-t from-[#65a30d] to-[#b8f135] shadow-[0_0_10px_rgba(184,241,53,0.36)]";
  return (
    <div className="flex items-center gap-2 text-[11px]">
      <span className="w-7 shrink-0 font-black text-white/82">{label}</span>
      <div className="flex flex-1 gap-[3px]" aria-label={`${label} ${value} 分，满分 10 分`}>
        {Array.from({ length: 10 }, (_, i) => (
          <span
            key={i}
            className={`race-perf-segment h-1.5 flex-1 rounded-[3px] ${
              i < value ? `${filled} opacity-100` : "bg-white/10 opacity-55"
            }`}
            style={{ transitionDelay: `${i * 28}ms` }}
          />
        ))}
      </div>
      <span className="race-num w-9 shrink-0 text-right font-mono text-[11px] font-black whitespace-nowrap text-white/72">
        {value}
        <span className="text-white/36">/10</span>
      </span>
    </div>
  );
}

function UtilityButton({
  label,
  onClick,
  iconOnly = false,
  children,
}: {
  label: string;
  onClick: () => void;
  /** Sheet header: quiet icon circle. HUD default: labelled glass pill. */
  iconOnly?: boolean;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      className={
        iconOnly
          ? "race-btn flex h-9 w-9 items-center justify-center rounded-full border border-white/10 bg-white/[0.06] text-white/85 hover:border-white/28 hover:text-white"
          : "race-glass race-btn flex min-h-8 items-center gap-1 rounded-full px-2 py-1 text-[11px] font-black whitespace-nowrap text-white/88 hover:border-white/30 hover:text-white"
      }
      onClick={onClick}
    >
      {children}
    </button>
  );
}

function TouchControls({
  gameRef,
  autoThrottle,
}: {
  gameRef: React.RefObject<Game | null>;
  /** Auto-throttle on: no throttle button; nitro is the left thumb's
      big button while the right thumb only steers. */
  autoThrottle: boolean;
}) {
  // Touch Events are attached natively (non-passive) as the primary touch
  // path because Android WebViews are inconsistent about Pointer Events
  // with several fingers. Pointer Events still handle mouse/pen and act
  // as an immediate fallback for touch; MultiTouchTracker aliases both
  // families for one finger to a single source (see game/touchInput.ts).
  //
  // Deliberately no setPointerCapture: capture on a driving button is
  // one of the ways older Android WebViews swallow or misroute the second
  // finger. Window-level end/cancel listeners clean up instead.
  const rootRef = useRef<HTMLDivElement>(null);
  const lastJumpAtRef = useRef(0);
  const [pressed, setPressed] = useState<Partial<Record<keyof InputState, boolean>>>({});
  const trackerRef = useRef<MultiTouchTracker<keyof InputState> | null>(null);
  if (!trackerRef.current) {
    trackerRef.current = new MultiTouchTracker<keyof InputState>((key, on) => {
      gameRef.current?.setInput({ [key]: on });
      setPressed((prev) => (prev[key] === on ? prev : { ...prev, [key]: on }));
    });
  }
  const tracker = trackerRef.current;

  const pressToken = useCallback(
    (key: keyof InputState, token: string) => {
      gameRef.current?.ensureAudio();
      tracker.pressToken(key, token);
    },
    [gameRef, tracker],
  );
  const releaseToken = useCallback((token: string | undefined) => tracker.releaseToken(token), [tracker]);
  const pressFinger = useCallback(
    (key: keyof InputState, kind: TouchSourceKind, id: number, x: number, y: number) => {
      gameRef.current?.ensureAudio();
      return tracker.pressFinger(key, kind, id, x, y);
    },
    [gameRef, tracker],
  );
  const endFinger = useCallback(
    (kind: TouchSourceKind, id: number) => tracker.endFinger(kind, id),
    [tracker],
  );
  const releaseAll = useCallback(() => {
    tracker.releaseAll();
    gameRef.current?.clearInput();
    setPressed({});
  }, [gameRef, tracker]);

  const jumpOnce = useCallback(() => {
    const now = performance.now();
    // Pointer + touch events for one tap land within a few ms; a genuine
    // second tap is slower than this guard.
    if (now - lastJumpAtRef.current < 350) return;
    lastJumpAtRef.current = now;
    gameRef.current?.ensureAudio();
    gameRef.current?.queueJump();
  }, [gameRef]);

  // Native non-passive Touch Events. React attaches touchstart/touchmove
  // at the root as passive listeners, so preventDefault() inside a React
  // onTouchMove cannot stop scrolling, pull-to-refresh or long-press
  // gestures on Android. These listeners can, and they receive every
  // changedTouch by identifier even while another finger holds nitro.
  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const buttons = Array.from(root.querySelectorAll<HTMLButtonElement>("[data-control]"));
    const SLIDE_MARGIN = 34;
    const inside = (el: HTMLElement, x: number, y: number) => {
      const r = el.getBoundingClientRect();
      return (
        x >= r.left - SLIDE_MARGIN &&
        x <= r.right + SLIDE_MARGIN &&
        y >= r.top - SLIDE_MARGIN &&
        y <= r.bottom + SLIDE_MARGIN
      );
    };
    const cleanups: Array<() => void> = [];
    for (const button of buttons) {
      const control = button.dataset.control;
      if (!control) continue;
      const onTouchStart = (e: TouchEvent) => {
        e.preventDefault();
        if (control === "jump") {
          jumpOnce();
          return;
        }
        const key = control as keyof InputState;
        for (const touch of Array.from(e.changedTouches)) {
          pressFinger(key, "touch", touch.identifier, touch.clientX, touch.clientY);
        }
      };
      const onTouchMove = (e: TouchEvent) => {
        e.preventDefault();
        if (control === "jump") return;
        const key = control as keyof InputState;
        for (const touch of Array.from(e.changedTouches)) {
          const token = tracker.tokenFor("touch", touch.identifier);
          if (!token) continue;
          // Sliding a little outside the painted button keeps the input;
          // sliding well away releases it, sliding back re-presses. The
          // touch target stays this button, so no state can get stuck.
          if (inside(button, touch.clientX, touch.clientY)) pressToken(key, token);
          else releaseToken(token);
        }
      };
      const onTouchEnd = (e: TouchEvent) => {
        e.preventDefault();
        if (control === "jump") return;
        for (const touch of Array.from(e.changedTouches)) {
          endFinger("touch", touch.identifier);
        }
      };
      const opts: AddEventListenerOptions = { passive: false };
      button.addEventListener("touchstart", onTouchStart, opts);
      button.addEventListener("touchmove", onTouchMove, opts);
      button.addEventListener("touchend", onTouchEnd, opts);
      button.addEventListener("touchcancel", onTouchEnd, opts);
      cleanups.push(() => {
        button.removeEventListener("touchstart", onTouchStart, opts);
        button.removeEventListener("touchmove", onTouchMove, opts);
        button.removeEventListener("touchend", onTouchEnd, opts);
        button.removeEventListener("touchcancel", onTouchEnd, opts);
      });
    }
    return () => cleanups.forEach((fn) => fn());
    // autoThrottle swaps the right cluster's buttons, so rebind.
  }, [pressFinger, pressToken, releaseToken, endFinger, jumpOnce, tracker, autoThrottle]);

  // Layout swap must not strand a held key whose button just unmounted.
  useEffect(() => {
    tracker.releaseAll();
    setPressed({});
  }, [autoThrottle, tracker]);

  // Window-level cleanup + call/app-switch/lock-screen reset, so a missed
  // end event on a button can never leave nitro or steering stuck on.
  useEffect(() => {
    const onVisibility = () => {
      if (document.visibilityState === "hidden") releaseAll();
    };
    const onPointerEnd = (e: PointerEvent) => endFinger("pointer", e.pointerId);
    const onTouchEnd = (e: TouchEvent) => {
      let known = false;
      for (const touch of Array.from(e.changedTouches)) {
        if (tracker.tokenFor("touch", touch.identifier)) known = true;
        endFinger("touch", touch.identifier);
      }
      if (known) e.preventDefault();
    };
    window.addEventListener("blur", releaseAll);
    window.addEventListener("pagehide", releaseAll);
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("pointerup", onPointerEnd);
    window.addEventListener("pointercancel", onPointerEnd);
    window.addEventListener("touchend", onTouchEnd, { passive: false });
    window.addEventListener("touchcancel", onTouchEnd, { passive: false });
    return () => {
      window.removeEventListener("blur", releaseAll);
      window.removeEventListener("pagehide", releaseAll);
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("pointerup", onPointerEnd);
      window.removeEventListener("pointercancel", onPointerEnd);
      window.removeEventListener("touchend", onTouchEnd);
      window.removeEventListener("touchcancel", onTouchEnd);
      releaseAll();
    };
  }, [releaseAll, endFinger, tracker]);

  const hold = (key: keyof InputState) => ({
    onPointerDown: (e: React.PointerEvent<HTMLButtonElement>) => {
      e.preventDefault();
      // No setPointerCapture here on purpose (see above): each finger is
      // tracked by id, and window pointerup/touchend do the cleanup.
      pressFinger(key, "pointer", e.pointerId, e.clientX, e.clientY);
    },
    onPointerMove: (e: React.PointerEvent<HTMLButtonElement>) => {
      const token = tracker.tokenFor("pointer", e.pointerId);
      if (!token) return;
      // Touch fingers are governed by the native touchmove handler; this
      // branch is the mouse/pen (and pointer-only WebView) slide path.
      if (e.pointerType === "touch" && tracker.tokenFor("touch", e.pointerId)) return;
      const r = e.currentTarget.getBoundingClientRect();
      const inside =
        e.clientX >= r.left - 34 &&
        e.clientX <= r.right + 34 &&
        e.clientY >= r.top - 34 &&
        e.clientY <= r.bottom + 34;
      if (inside) pressToken(key, token);
      else releaseToken(token);
    },
    onPointerUp: (e: React.PointerEvent<HTMLButtonElement>) => {
      e.preventDefault();
      endFinger("pointer", e.pointerId);
    },
    onPointerCancel: (e: React.PointerEvent<HTMLButtonElement>) => {
      endFinger("pointer", e.pointerId);
    },
    onLostPointerCapture: (e: React.PointerEvent<HTMLButtonElement>) => {
      endFinger("pointer", e.pointerId);
    },
    onContextMenu: (e: React.MouseEvent) => e.preventDefault(),
    onDragStart: (e: React.DragEvent) => e.preventDefault(),
  });

  const btn = (key: keyof InputState, extra = "") =>
    `race-btn race-touch-control flex items-center justify-center font-black select-none ${
      pressed[key]
        ? "scale-95 border-[#ffe08a]/80 bg-gradient-to-b from-[#ffe08a] to-[#ff9f2e] text-[#2a1a05] shadow-[0_0_28px_rgba(255,180,50,0.58),inset_0_1px_0_rgba(255,255,255,0.65)]"
        : "race-glass text-white shadow-[0_16px_34px_rgba(3,12,19,0.34),inset_0_1px_0_rgba(255,255,255,0.18)]"
    } ${extra}`;

  // Mobile layout: every operation button is the SAME size.
  // Left thumb cluster is a 2x2 grid — jump + reverse on top,
  // drift + nitro below (drift and reverse swapped from the old
  // layout, so drift sits beside nitro for cornering). Manual
  // mode adds a nitro button up top and the throttle pedal
  // beside drift. Right thumb steers on two equal circles.
  // Landscape flattens the left cluster into one row.
  const btnSize = autoThrottle
    ? "h-[clamp(4.25rem,min(19vw,21vh),5rem)] w-[clamp(4.25rem,min(19vw,21vh),5rem)]"
    : "h-[clamp(3.9rem,min(17.5vw,20vh),4.6rem)] w-[clamp(3.9rem,min(17.5vw,20vh),4.6rem)]";
  const steerBtn = (key: "left" | "right") =>
    `race-btn race-touch-control flex ${btnSize} flex-col items-center justify-center rounded-full border backdrop-blur-md select-none ${
      pressed[key]
        ? "scale-95 border-[#ffe08a]/85 bg-gradient-to-b from-[#ffe08a]/92 to-[#ff9f2e]/92 text-[#2a1a05] shadow-[0_0_34px_rgba(255,180,50,0.6),inset_0_1px_0_rgba(255,255,255,0.65)]"
        : "border-white/32 bg-[rgba(8,16,26,0.40)] text-white shadow-[0_14px_30px_rgba(3,12,19,0.30),inset_0_1px_0_rgba(255,255,255,0.22)]"
    }`;

  return (
    // Bottom padding lifts the thumb clusters clear of the screen's
    // bottom edge (and the shell/browser bar under it) instead of
    // sitting flush against it.
    <div ref={rootRef} className="race-touch-control pointer-events-none absolute inset-x-0 bottom-0 z-30 flex items-end justify-between gap-2 px-2.5 pt-2.5 pb-safe-offset-6 sm:px-3">
      <div
        className={`race-touch-control pointer-events-auto grid gap-2 landscape:flex landscape:items-end ${
          autoThrottle ? "grid-cols-2" : "grid-cols-3"
        }`}
      >
        <button
          type="button"
          aria-label="跳跃"
          data-control="jump"
          className={`race-btn race-touch-control flex ${btnSize} flex-col items-center justify-center rounded-full border border-white/28 bg-[rgba(8,16,26,0.42)] text-white shadow-[0_12px_26px_rgba(3,12,19,0.3),inset_0_1px_0_rgba(255,255,255,0.18)] backdrop-blur-md select-none active:scale-95 active:border-[#ffe08a]/80 active:bg-[#ffc93c] active:text-[#2a1a05]`}
          onPointerDown={(e) => {
            e.preventDefault();
            jumpOnce();
          }}
          onContextMenu={(e) => e.preventDefault()}
          onDragStart={(e) => e.preventDefault()}
        >
          <span className="text-base leading-none font-black">跳</span>
          <span className="mt-1 text-[8px] font-black tracking-widest opacity-55">JUMP</span>
        </button>
        <button
          type="button"
          aria-label="后退"
          aria-pressed={!!pressed.down}
          data-control="down"
          data-pressed={pressed.down ? "true" : undefined}
          className={`${btn("down")} ${btnSize} flex-col rounded-full backdrop-blur-md`}
          {...hold("down")}
        >
          <span className="text-base leading-none">后退</span>
          <span className="mt-1 text-[8px] font-black tracking-widest opacity-55">REVERSE</span>
        </button>
        {!autoThrottle && (
          <button
            type="button"
            aria-label="加速氮气"
            aria-pressed={!!pressed.boost}
            data-control="boost"
            data-pressed={pressed.boost ? "true" : undefined}
            className={`${btn("boost", pressed.boost ? "" : "text-[#d8ff8a]")} ${btnSize} flex-col rounded-full backdrop-blur-md`}
            {...hold("boost")}
          >
            <span className="text-sm leading-none">氮气</span>
            <span className="mt-1 text-[8px] font-black tracking-widest opacity-62">N₂O</span>
          </button>
        )}
        <button
          type="button"
          aria-label="漂移"
          aria-pressed={!!pressed.drift}
          data-control="drift"
          data-pressed={pressed.drift ? "true" : undefined}
          className={`${btn("drift", pressed.drift ? "" : "text-[#ffd970]")} ${btnSize} flex-col rounded-full backdrop-blur-md`}
          {...hold("drift")}
        >
          <span className="text-base leading-none">漂移</span>
          <span className="mt-1 text-[8px] font-black tracking-widest opacity-62">DRIFT</span>
        </button>
        {autoThrottle ? (
          <button
            type="button"
            aria-label="加速氮气"
            aria-pressed={!!pressed.boost}
            data-control="boost"
            data-pressed={pressed.boost ? "true" : undefined}
            className={`race-btn race-touch-control flex ${btnSize} flex-col items-center justify-center rounded-full font-black select-none ${
              pressed.boost
                ? "scale-95 border border-[#ffe08a]/85 bg-gradient-to-b from-[#ffe08a] to-[#ff9f2e] text-[#2a1a05] shadow-[0_0_34px_rgba(255,180,50,0.64),inset_0_1px_0_rgba(255,255,255,0.68)]"
                : "border border-[#d8ff8a]/70 bg-gradient-to-br from-[#b8f135]/92 via-[#7ee83a]/92 to-[#2ec4b6]/92 text-[#12260a] shadow-[0_14px_32px_rgba(120,220,60,0.42),inset_0_1px_0_rgba(255,255,255,0.55),inset_0_-2px_0_rgba(20,60,10,0.25)] backdrop-blur-md"
            }`}
            {...hold("boost")}
          >
            <span className="text-lg leading-none">氮气</span>
            <span className="mt-1 text-[8px] font-black tracking-widest opacity-68">N₂O BOOST</span>
          </button>
        ) : (
          <button
            type="button"
            aria-label="油门"
            aria-pressed={!!pressed.up}
            data-control="up"
            data-pressed={pressed.up ? "true" : undefined}
            className={`race-btn race-touch-control flex ${btnSize} flex-col items-center justify-center rounded-full font-black select-none ${
              pressed.up
                ? "scale-95 border border-[#ffe08a]/85 bg-gradient-to-b from-[#ffe08a] to-[#ff9f2e] text-[#2a1a05] shadow-[0_0_34px_rgba(255,180,50,0.64),inset_0_1px_0_rgba(255,255,255,0.68)]"
                : "race-primary text-white"
            }`}
            {...hold("up")}
          >
            <span className="text-base leading-none">油门</span>
            <span className="mt-1 text-[8px] font-black tracking-widest opacity-68">THROTTLE</span>
          </button>
        )}
      </div>
      {/* Right thumb: steering pair, same size as every other
          operation button, translucent so the road shows through. */}
      <div className="race-touch-control pointer-events-auto flex items-end gap-2">
        <button
          type="button"
          aria-label="左转"
          aria-pressed={!!pressed.left}
          data-control="left"
          data-pressed={pressed.left ? "true" : undefined}
          className={steerBtn("left")}
          {...hold("left")}
        >
          <Icon name="chevronLeft" className="h-9 w-9" />
          <span className="-mt-1 text-[10px] font-black tracking-widest opacity-70">左转</span>
        </button>
        <button
          type="button"
          aria-label="右转"
          aria-pressed={!!pressed.right}
          data-control="right"
          data-pressed={pressed.right ? "true" : undefined}
          className={steerBtn("right")}
          {...hold("right")}
        >
          <Icon name="chevronRight" className="h-9 w-9" />
          <span className="-mt-1 text-[10px] font-black tracking-widest opacity-70">右转</span>
        </button>
      </div>
    </div>
  );
}
