// IndexedDB cache for downloaded car models (the Simon GLB is the only
// model that ships as bytes — every other car is procedural geometry
// built from code, so there is nothing to cache for them).
//
// Why not rely on the HTTP cache alone: the asset host serves the GLB
// with `Cache-Control: max-age=604800` (7 days), so after the model
// file is replaced, a returning player keeps rendering the OLD car for
// up to a week while a fresh player sees the new one — one of the ways
// "different users see different cars" happened. This cache therefore
// revalidates on every load with a conditional request
// (If-Modified-Since / If-None-Match): unchanged costs one 304 round
// trip and the bytes come from IndexedDB; changed downloads once,
// replaces the entry, and every client converges on the same model.
// Offline or a slow revalidation falls back to the cached bytes, so the
// car still appears instantly with no network at all.
//
// Everything here degrades gracefully: IndexedDB can be unavailable or
// blocked (private mode, partitioned/opaque-origin iframes, quota), and
// any failure simply falls through to a plain network fetch. The cache
// must never be the reason a car fails to load.

export type ModelCacheSource = "indexeddb" | "network" | "unavailable";

export interface ModelBytes {
  bytes: ArrayBuffer;
  /** Where the bytes actually came from this load. */
  source: ModelCacheSource;
  /** True when a stale cached copy was replaced by a newer download. */
  updated: boolean;
}

export interface ModelCacheStats {
  source: ModelCacheSource | "loading";
  sizeBytes: number;
  updated: boolean;
}

const DB_NAME = "race-game-models";
const DB_VERSION = 1;
const STORE = "models";
/** A hung IDB open (some webviews) must not block the model forever. */
const IDB_TIMEOUT_MS = 1000;
/** Revalidation budget: past this, render the cached model and move on. */
const REVALIDATE_TIMEOUT_MS = 1500;
/** Full download budget (237KB GLB; generous for weak mobile links). */
const DOWNLOAD_TIMEOUT_MS = 20000;

interface CacheEntry {
  url: string;
  bytes: ArrayBuffer;
  lastModified: string | null;
  etag: string | null;
  storedAt: number;
}

let stats: ModelCacheStats = { source: "loading", sizeBytes: 0, updated: false };

/** Last load outcome, for the HUD status chip. */
export function modelCacheStats(): ModelCacheStats {
  return stats;
}

function idbAvailable(): boolean {
  try {
    return typeof indexedDB !== "undefined" && indexedDB !== null;
  } catch {
    return false;
  }
}

let dbPromise: Promise<IDBDatabase | null> | null = null;

function openDb(): Promise<IDBDatabase | null> {
  if (!idbAvailable()) return Promise.resolve(null);
  if (!dbPromise) {
    dbPromise = new Promise<IDBDatabase | null>((resolve) => {
      let settled = false;
      const done = (db: IDBDatabase | null) => {
        if (!settled) {
          settled = true;
          resolve(db);
        }
      };
      const timer = setTimeout(() => done(null), IDB_TIMEOUT_MS);
      try {
        const req = indexedDB.open(DB_NAME, DB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(STORE)) {
            db.createObjectStore(STORE, { keyPath: "url" });
          }
        };
        req.onsuccess = () => {
          clearTimeout(timer);
          const db = req.result;
          // Another tab upgrading the DB must not wedge this connection.
          db.onversionchange = () => db.close();
          done(db);
        };
        req.onerror = () => {
          clearTimeout(timer);
          done(null);
        };
        req.onblocked = () => {
          clearTimeout(timer);
          done(null);
        };
      } catch {
        clearTimeout(timer);
        done(null);
      }
    });
    // A failed open may succeed on a later attempt (transient block);
    // only keep the promise while it holds a live database.
    void dbPromise.then((db) => {
      if (!db) dbPromise = null;
    });
  }
  return dbPromise;
}

function idbRequest<T>(run: (store: IDBObjectStore) => IDBRequest<T>): Promise<T | null> {
  return openDb().then(
    (db) =>
      new Promise<T | null>((resolve) => {
        if (!db) {
          resolve(null);
          return;
        }
        let settled = false;
        const done = (value: T | null) => {
          if (!settled) {
            settled = true;
            resolve(value);
          }
        };
        const timer = setTimeout(() => done(null), IDB_TIMEOUT_MS);
        try {
          const tx = db.transaction(STORE, "readwrite");
          const req = run(tx.objectStore(STORE));
          req.onsuccess = () => {
            clearTimeout(timer);
            done(req.result ?? null);
          };
          req.onerror = () => {
            clearTimeout(timer);
            done(null);
          };
          tx.onerror = () => {
            clearTimeout(timer);
            done(null);
          };
        } catch {
          clearTimeout(timer);
          done(null);
        }
      }),
  );
}

function idbGet(url: string): Promise<CacheEntry | null> {
  return idbRequest<CacheEntry>((store) => store.get(url) as IDBRequest<CacheEntry>);
}

async function idbPut(entry: CacheEntry): Promise<void> {
  await idbRequest((store) => store.put(entry));
}

/** Drop a cached model (e.g. bytes that passed the header check but
 *  failed to parse) so the next load fetches a fresh copy. */
export async function evictCachedModel(url: string): Promise<void> {
  await idbRequest((store) => store.delete(url));
}

/** GLB container sanity: magic "glTF", version 2, and the declared
 *  total length must match the actual byte count — a truncated or
 *  HTML-error-page body must never enter (or be served from) the cache. */
export function isValidGlb(bytes: ArrayBuffer): boolean {
  if (bytes.byteLength < 20) return false;
  const view = new DataView(bytes);
  return (
    view.getUint32(0, true) === 0x46546c67 && // "glTF"
    view.getUint32(4, true) === 2 &&
    view.getUint32(8, true) === bytes.byteLength
  );
}

interface FetchResult {
  status: number;
  bytes: ArrayBuffer | null;
  lastModified: string | null;
  etag: string | null;
}

async function fetchModel(
  url: string,
  headers: Record<string, string>,
  timeoutMs: number,
): Promise<FetchResult> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    // no-store: bypass the 7-day HTTP cache entirely — IndexedDB plus
    // our own conditional revalidation is the freshness mechanism, and
    // a heuristically-cached HTTP copy would defeat it.
    const res = await fetch(url, {
      cache: "no-store",
      headers,
      signal: controller.signal,
    });
    const lastModified = res.headers.get("last-modified");
    // ETag is not a CORS-safelisted response header, so cross-origin it
    // may read as null; Last-Modified is safelisted and always there.
    const etag = res.headers.get("etag");
    if (res.status === 304) {
      return { status: 304, bytes: null, lastModified, etag };
    }
    if (!res.ok) {
      return { status: res.status, bytes: null, lastModified, etag };
    }
    const bytes = await res.arrayBuffer();
    return { status: res.status, bytes, lastModified, etag };
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Load a model's bytes, IndexedDB-first with conditional revalidation.
 * Throws only when there is no usable cached copy AND the network fetch
 * fails — the caller's retry loop handles that exactly like a plain
 * download failure. `bypassCache` forces a fresh download (used after a
 * parse failure on cached bytes).
 */
export async function loadModelBytes(
  url: string,
  opts: { bypassCache?: boolean } = {},
): Promise<ModelBytes> {
  const cached = opts.bypassCache ? null : await idbGet(url);
  if (cached && isValidGlb(cached.bytes)) {
    const headers: Record<string, string> = {};
    if (cached.lastModified) headers["If-Modified-Since"] = cached.lastModified;
    if (cached.etag) headers["If-None-Match"] = cached.etag;
    try {
      const res = await fetchModel(url, headers, REVALIDATE_TIMEOUT_MS);
      if (res.status === 200 && res.bytes && isValidGlb(res.bytes)) {
        // Model changed on the server: replace the entry so this and
        // every future load render the same car as everyone else.
        void idbPut({
          url,
          bytes: res.bytes,
          lastModified: res.lastModified,
          etag: res.etag,
          storedAt: Date.now(),
        });
        stats = { source: "network", sizeBytes: res.bytes.byteLength, updated: true };
        return { bytes: res.bytes, source: "network", updated: true };
      }
      // 304 (unchanged), a server error, or a bogus body: the cached
      // copy is the best truth available — serve it.
    } catch {
      // Offline / revalidation timed out: serve the cache.
    }
    stats = { source: "indexeddb", sizeBytes: cached.bytes.byteLength, updated: false };
    return { bytes: cached.bytes, source: "indexeddb", updated: false };
  }
  if (cached) {
    // Corrupt entry: evict so it can never be served again.
    void evictCachedModel(url);
  }
  const res = await fetchModel(url, {}, DOWNLOAD_TIMEOUT_MS);
  if (!res.bytes || !isValidGlb(res.bytes)) {
    stats = { source: "unavailable", sizeBytes: 0, updated: false };
    throw new Error(`model download failed: ${url} (status ${res.status})`);
  }
  const stored = idbAvailable();
  if (stored) {
    void idbPut({
      url,
      bytes: res.bytes,
      lastModified: res.lastModified,
      etag: res.etag,
      storedAt: Date.now(),
    });
  }
  const source: ModelCacheSource = stored ? "network" : "unavailable";
  stats = { source, sizeBytes: res.bytes.byteLength, updated: false };
  return { bytes: res.bytes, source, updated: false };
}
