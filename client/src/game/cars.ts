// Vehicle catalog registry.
//
// Cars are JSON data now (see server/src/carConfig.ts for the schema
// and server/src/cars.json for the bundled defaults), not code. This
// module holds the live catalog the game reads:
//
//   1. At startup it is the bundled cars.json defaults, so the garage
//      renders instantly and the public tuziki.com/race build (which
//      has no Space actions endpoint) works exactly as before.
//   2. In the Space, App fetches the SQLite-backed catalog via the
//      listCars action and calls applyCarCatalog(); the garage,
//      physics tuning and procedural shapes then follow whatever the
//      (future) vehicle editor saved server-side.
//
// CARS / WIRE_CARS are mutated in place on apply so every module that
// imported them sees the new catalog without re-importing; listeners
// (App) get notified to re-render and rebuild the preview car.

import catalogJson from "../../../server/src/cars.json";
import type { CarConfig } from "../../../server/src/carConfig";

export type { CarBody, CarColor, CarConfig, CarShape, TrimKit, WheelPattern } from "../../../server/src/carConfig";

/** Garage car id. A plain string since the editor can add cars; the
 *  shipped ids are simon/fangchengbao/shark/seal/han/qinplus/
 *  songplus/yuanplus/seagull/yangwangu9. */
export type CarId = string;

/** Back-compat alias: a car's full JSON config. */
export type CarSpec = CarConfig;

const bundled = catalogJson as unknown as { schemaVersion: number; cars: CarConfig[] };

function sortedByGarage(cars: CarConfig[]): CarConfig[] {
  return [...cars].sort((a, b) => a.sortOrder - b.sortOrder || a.wireIndex - b.wireIndex);
}

/** Live catalog in garage display order. Mutated in place by
 *  applyCarCatalog — never reassign, importers hold this reference. */
export const CARS: CarConfig[] = sortedByGarage(bundled.cars);

/** THE wire table for car identity — the single source of truth every
 *  channel must agree on. Index = the WT datagram `carIdx`; the name
 *  is what WS JSON state / identity events carry and what the Go sync
 *  server stores (its `cars` table MUST match, same order). Three
 *  names are shorter than the garage ids (qin/song/yuan vs
 *  qinplus/songplus/yuanplus) — that mismatch is exactly what used to
 *  desync cars between WT and WS viewers. Derived from each car's
 *  wireIndex/wireName in the JSON config; append-only (the server
 *  enforces it on save), new cars go on the tail. */
export const WIRE_CARS: string[] = [];

let byId = new Map<string, CarConfig>();
let idByWire = new Map<string, string>();
/** Bumps on every catalog swap; model caches key on it so an edited
 *  shape/pattern never serves stale geometry. */
let catalogRevision = 0;
const listeners = new Set<() => void>();

function rebuildIndexes(): void {
  byId = new Map(CARS.map((c) => [c.id, c]));
  idByWire = new Map(CARS.map((c) => [c.wireName, c.id]));
  WIRE_CARS.length = 0;
  for (const car of [...CARS].sort((a, b) => a.wireIndex - b.wireIndex)) {
    // wireIndex is the array position; retired indexes (deleted cars)
    // stay as holes so later cars keep their datagram index.
    WIRE_CARS[car.wireIndex] = car.wireName;
  }
}
rebuildIndexes();

export function carCatalogRevision(): number {
  return catalogRevision;
}

/** Subscribe to catalog swaps (server config applied). Returns an
 *  unsubscribe function. */
export function onCarCatalogChange(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Replace the live catalog with the server (SQLite) one. Returns
 *  true when anything actually changed. A malformed/empty payload is
 *  ignored — the bundled defaults keep the game playable. */
export function applyCarCatalog(cars: CarConfig[]): boolean {
  if (!Array.isArray(cars) || cars.length === 0) return false;
  const ids = new Set<string>();
  const wireIndexes = new Set<number>();
  for (const car of cars) {
    if (!car || typeof car.id !== "string" || !car.shape || !car.perf) return false;
    if (!Array.isArray(car.colors) || car.colors.length === 0) return false;
    if (ids.has(car.id) || wireIndexes.has(car.wireIndex)) return false;
    ids.add(car.id);
    wireIndexes.add(car.wireIndex);
  }
  const next = sortedByGarage(cars);
  if (JSON.stringify(next) === JSON.stringify(CARS)) return false;
  CARS.length = 0;
  CARS.push(...next);
  rebuildIndexes();
  catalogRevision += 1;
  for (const listener of listeners) listener();
  return true;
}

/** Garage id -> wire name for WS JSON (state + identity events). */
export function wireCarName(id: string | null | undefined): string {
  return carById(id).wireName;
}

/** Garage id -> WT datagram carIdx. */
export function wireCarIndex(id: string | null | undefined): number {
  return carById(id).wireIndex;
}

/** WT datagram carIdx -> garage id; null for an index this catalog
 *  does not know (a newer client's car) so the caller can keep the
 *  last known identity instead of silently substituting another car. */
export function carIdFromWireIndex(index: number): CarId | null {
  const wire = WIRE_CARS[index];
  return wire ? (idByWire.get(wire) ?? null) : null;
}

/** Resolve a stored / remote car id. Accepts garage ids, wire names
 *  (qin/song/yuan from the sync server) and the retired Simon
 *  old-school car, which maps to the Fangchengbao Leopard 5 that
 *  replaced it in the garage. Unknown ids (a car this catalog does
 *  not have) fall back instead of breaking rendering. */
export function resolveCarId(
  id: string | null | undefined,
  fallback: CarId = "simon",
): CarId {
  if (id === "simon-old" && byId.has("fangchengbao")) return "fangchengbao";
  if (id && byId.has(id)) return id;
  const viaWire = id ? idByWire.get(id) : undefined;
  if (viaWire) return viaWire;
  if (byId.has(fallback)) return fallback;
  return CARS[0]?.id ?? "simon";
}

export function carById(id: string | null | undefined): CarConfig {
  return byId.get(resolveCarId(id)) ?? CARS[0]!;
}

export function isCarId(id: string): boolean {
  return byId.has(id);
}

/** Physics derived from the 1-10 performance numbers. */
export function carPhysics(spec: CarConfig): {
  topSpeed: number;
  boostSpeed: number;
  accel: number;
  boostAccel: number;
  steerRate: number;
  grip: number;
} {
  const topSpeed = 29 + spec.perf.top * 0.85;
  return {
    topSpeed,
    boostSpeed: topSpeed * 1.32,
    accel: 17 * (0.8 + spec.perf.accel * 0.045),
    boostAccel: 25 * (0.8 + spec.perf.accel * 0.045),
    steerRate: 2.05 * (0.84 + spec.perf.handling * 0.04),
    grip: 6.2 + spec.perf.handling * 0.22,
  };
}
