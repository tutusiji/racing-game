// Dual-channel room sync against the race service on the user's server.
//
// Reliable events always ride the WebSocket:
//   connect  wss://tuziki.com/race-ws?room=<code>&name=<nickname>
//   server -> {t:'welcome', id, color, room, players:[...]}
//   server -> {t:'join', player} / {t:'leave', id}
//   client -> {t:'ready', ready}; server broadcasts {t:'ready', id, ready};
//   snapshot/welcome players also carry `ready`
//   client -> {t:'identity', car, color}; server stores it on the
//             player and broadcasts {t:'identity', id, car, color} to
//             the others. Car model + paint are identity, not position
//             data: they change rarely and must never diverge between
//             viewers, so they ride the reliable channel (sent on
//             welcome/reconnect and on every garage change, even while
//             the bandwidth gate keeps position sync off) and override
//             whatever carIdx/color a position snapshot carries. The
//             60Hz state packets still repeat car/color as a fallback
//             for older servers that do not relay identity.
//   host -> {t:'map', map}; server broadcasts {t:'map', id, map}
//   client -> {t:'start', map}; server broadcasts {t:'start', id, ts, map}
//   to the whole room (sender included) — everyone enters the countdown
//   together on the host-chosen map
//   client -> {t:'emote', e} / {t:'horn'}; server forwards to others
//   client -> {t:'hit', other, nx,nz, vax,vaz, vbx,vbz, pen}
//             human-human contact report; server validates the pair,
//             computes ONE authoritative impulse (equal-mass, same
//             restitution/friction as the client solver), dedupes
//             the pair for 280ms (both drivers report the same hit;
//             first wins) and broadcasts to the whole room:
//   server -> {t:'hit', seq, a, b, dvx, dvz, yawA, yawB, strength, ts}
//             a/b canonical by player id; a takes (-dvx,-dvz)+yawA,
//             b takes (+dvx,+dvz)+yawB. Clients correct their local
//             prediction to this exact impulse. Hits ride WS because
//             they are low-frequency must-not-drop events; a dropped
//             datagram would leave the two drivers diverged.
//   server -> {t:'error', message} then disconnects (e.g. room full)
//
// Position sync (60Hz) prefers WebTransport datagrams (HTTP/3 / QUIC /
// UDP): unreliable by design, so a lost packet is simply superseded by
// the next one instead of head-of-line blocking behind a TCP retransmit.
//   new WebTransport('https://tuziki.com:8443/race')
//   first datagram: 0x00 + UTF-8 JSON {room, playerId}   (hello)
//   state    36B LE: u8 0x01 | u32 seq | f32 x,y,z,heading,speed |
//                    u8 lap | f32 progress | u8 carIdx | u8x3 colorRGB |
//                    u16 flags
//   snapshot  7B header + 35B/player LE: u8 0x02 | u32 seq | u16 count |
//                    per player: u32 id | f32 x,y,z,heading,speed |
//                    u8 lap | f32 progress | u8 carIdx | u8x3 colorRGB |
//                    u16 flags
// Nicknames are not in the binary snapshot; they are resolved from the
// WS-maintained roster table by player id.
// flags bit0 = nitro boosting (exhaust flame on remote cars),
// bit1 = drifting (black tire marks under remote cars); the server
// stores and rebroadcasts flags verbatim, so new bits need no server
// change. The WS JSON state carries the same bits as `flags` plus
// `boosting` / `drifting` booleans.
//
// If WebTransport is unsupported, times out (2.5s), errors, or drops
// mid-race, position sync falls back to the WebSocket transparently:
//   client -> {t:'state', x,y,z,heading,speed,lap,progress,car,color}
//   server -> {t:'snapshot', ts, players:[...]} (60Hz, incl. self)
// While WT is active the WS carries no state/snapshot traffic. A failed
// WT channel retries with exponential backoff (15s doubling, 4min cap)
// and gives up after 5 consecutive failures, staying on WS for the
// session: behind a proxy every failed attempt logs a browser-level
// network error, so unbounded retries flood the console.
//
// WS drops reconnect with exponential backoff; an explicit error (room
// full) stops reconnecting until the user picks another room.
//
// Bandwidth gate: position sync only runs while the room holds more
// than one player. A solo player waiting in the lobby (or racing
// alone) sends no state reports and never opens the WebTransport
// channel — the idle WS carries only the reliable join/leave/ready/
// map/start events, so waiting alone costs ~zero bandwidth on the
// host server. The moment a second player joins, sync (WT upgrade +
// state reports) switches on; when the room drops back to one, it
// switches off again. Local/solo play never connects at all (the
// caller simply never calls connect()).

export interface NetPlayer {
  id: string;
  name: string;
  color: string;
  car: string;
  x: number;
  y: number;
  z: number;
  heading: number;
  speed: number;
  lap: number;
  progress: number;
  /** Nitro active (flags bit0) — remote exhaust flame. */
  boosting: boolean;
  /** Drift engaged (flags bit1) — remote tire marks. */
  drifting: boolean;
  /** Lobby ready state (WS reliable event + snapshot field). */
  ready: boolean;
}

import type { MapId } from "./track";
import type { AuthoritativeHit, HitReport } from "./engine";
import {
  carIdFromWireIndex,
  resolveCarId,
  wireCarIndex,
  wireCarName,
  type CarId,
} from "./cars";

export type { MapId };
export type { AuthoritativeHit, HitReport };
export type NetStatus = "connecting" | "connected" | "reconnecting" | "error" | "closed";

/** Which channel currently carries the position sync. */
export type NetChannel = "wt" | "ws";

/** WebTransport session state for the HUD metrics bar: off (local /
    solo gate closed), connecting, on (carrying positions), retry
    (dropped, WS fallback while the backoff runs), unsupported (no
    WebTransport in this browser), given-up (failure cap reached,
    WS for the rest of the session). */
export type WtState = "off" | "connecting" | "on" | "retry" | "unsupported" | "given-up";

/** Live network metrics for the HUD key-metrics bar (FPS lives in the
    engine HUD). snapHz/sendHz are measured arrival/send rates of the
    position stream (EMA of packet intervals), null when no packet
    has moved recently — never the nominal cadence dressed up as a
    measurement. */
export interface NetStats {
  ws: "open" | "connecting" | "closed";
  channel: NetChannel;
  syncActive: boolean;
  wt: WtState;
  snapHz: number | null;
  sendHz: number | null;
}

export interface NetCallbacks {
  /** receivedAt is the local performance.now() receipt time, used as the
      timestamp for the remote-car interpolation buffer. `map` is null
      when the server did not send one (the Go server's welcome has no
      map field): the caller must then keep its current map — treating
      a missing map as "classic" rebuilt the world under a reconnecting
      driver mid-race on mountain/obstacle, which read as a crash. */
  onWelcome: (selfId: string, color: string, room: string, players: NetPlayer[], receivedAt: number, map: MapId | null) => void;
  onSnapshot: (players: NetPlayer[], receivedAt: number) => void;
  onJoin: (player: NetPlayer) => void;
  onLeave: (id: string) => void;
  onReady: (id: string, ready: boolean) => void;
  /** A player's car model / paint, from the reliable identity channel.
      Fires on join-time announcement and every garage change, in the
      lobby and mid-race alike; `car` is already a garage CarId. */
  onIdentity: (id: string, car: CarId, color: string) => void;
  onMap: (id: string, map: MapId) => void;
  /** map null when the start broadcast carried no valid map: keep the
      locally known room map instead of forcing classic. */
  onStart: (id: string, map: MapId | null) => void;
  onEmote: (id: string, emoji: string) => void;
  onHorn: (id: string) => void;
  /** Server-authoritative human-hit impulse (WS reliable channel). */
  onHit: (hit: AuthoritativeHit) => void;
  onStatus: (status: NetStatus, message?: string) => void;
  /** Fired when position sync switches between WebTransport and WS. */
  onChannel?: (channel: NetChannel) => void;
  /** Fired when the bandwidth gate opens/closes: position sync runs
      only while the room holds more than one player. */
  onSyncActive?: (active: boolean) => void;
}

export interface StateFields {
  x: number;
  y: number;
  z: number;
  heading: number;
  speed: number;
  lap: number;
  progress: number;
  car: string;
  color: string;
  boosting: boolean;
  drifting: boolean;
}

const ENDPOINT = "wss://tuziki.com/race-ws";
const WT_ENDPOINT = "https://tuziki.com:8443/race";
const WT_CONNECT_TIMEOUT_MS = 2500;
/** WT retry backoff: 15s doubling to a 4min cap, and after this many
    consecutive failures WT is given up for the session (WS carries the
    game fine). Every failed attempt logs a browser-level network
    error (e.g. ERR_TUNNEL_CONNECTION_FAILED behind a proxy) that page
    code cannot suppress, so unbounded 15s retries flood the console. */
const WT_RETRY_BASE_MS = 15000;
const WT_RETRY_MAX_MS = 240000;
const WT_MAX_CONSECUTIVE_FAILURES = 5;
/** State send cadence per channel: datagrams go at the server's 60Hz
    snapshot tick; the WS fallback stays at 50Hz to leave headroom
    under any server-side message rate limit. */
const WT_SEND_INTERVAL_MS = 1000 / 60;
const WS_SEND_INTERVAL_MS = 1000 / 50;

/** Car identity on the wire (WT carIdx + WS car name) comes from each
 *  car's wireIndex/wireName in the JSON vehicle config, surfaced as
 *  WIRE_CARS in cars.ts — do not redefine the order here. A second
 *  copy of the table is how WT and WS viewers ended up rendering
 *  different cars for the same player. */

// Minimal WebTransport surface (not in the ES2022 DOM lib yet).
interface WtDatagramWriter {
  write(data: Uint8Array): Promise<void>;
  releaseLock(): void;
}
interface WtDatagramReader {
  read(): Promise<{ done: boolean; value?: Uint8Array }>;
  cancel(): Promise<void>;
  releaseLock(): void;
}
interface WebTransportLike {
  ready: Promise<void>;
  closed: Promise<unknown>;
  datagrams: {
    readable: { getReader(): WtDatagramReader };
    writable: { getWriter(): WtDatagramWriter };
  };
  close(): void;
}
type WebTransportCtor = new (url: string) => WebTransportLike;

function webTransportCtor(): WebTransportCtor | null {
  const ctor = (globalThis as { WebTransport?: WebTransportCtor }).WebTransport;
  return typeof ctor === "function" ? ctor : null;
}

export class RaceNet {
  selfId = "";
  channel: NetChannel = "ws";
  private cb: NetCallbacks;
  private ws: WebSocket | null = null;
  private room = "public";
  private name = "兔哥";
  private intentionalClose = false;
  private stopReconnect = false;
  private attempts = 0;
  private reconnectTimer: number | undefined;
  /** Next scheduled state send (performance.now base). An accumulator
      schedule, not a plain "ms since last send" guard: driven from
      requestAnimationFrame, a guard quantizes 50Hz on a 60Hz display
      down to 30Hz (every other frame), while advancing a deadline by
      the interval each send holds the exact average rate. */
  private nextStateAt = 0;
  private disposed = false;
  /** Bandwidth gate: true only while the room holds >1 player.
      sendState is a no-op and WT stays closed while this is false. */
  private syncActive = false;
  /** Roster by id from WS welcome/join/leave/snapshot; supplies the
      nicknames the binary WT snapshot does not carry. */
  private roster = new Map<string, NetPlayer>();
  /** Own car model + paint, announced over the reliable identity
      channel on welcome/reconnect and on every garage change. Kept
      across reconnects so a dropped socket re-announces itself. */
  private ownIdentity: { car: CarId; color: string } | null = null;
  /** Identity last actually sent on the current WS session, so the
      garage effect firing repeatedly does not spam the room. Reset
      whenever the socket is torn down. */
  private sentIdentity: { car: CarId; color: string } | null = null;
  /** Other players' identities from the reliable channel. These win
      over the carIdx/color repeated in position snapshots: identity
      is must-not-diverge data, snapshots are best-effort. */
  private identityById = new Map<string, { car: CarId; color: string }>();

  // WebTransport state. wtGen invalidates async work from a torn-down
  // session (reconnect, leave, fallback) so stale loops can't revive it.
  private wt: WebTransportLike | null = null;
  private wtWriter: WtDatagramWriter | null = null;
  private wtReader: WtDatagramReader | null = null;
  private wtGen = 0;
  private wtSeq = 0;
  private wtSnapshotSeq = -1;
  private wtPendingWrites = 0;
  private wtRetryTimer: number | undefined;
  /** Consecutive WT connect/drop failures; reset on a successful WT
      session and on a fresh connect() so a new room gets a new chance. */
  private wtFailures = 0;
  /** When the current WT session came up; a session that dies within
      seconds counts toward the failure cap instead of resetting it. */
  private wtUpSince = 0;
  /** Last WT snapshot receipt. The server stops sending datagram
      snapshots when it has not heard from us for 5s and falls back to
      WS snapshots — which this client ignores while channel is "wt".
      Without a watchdog that state freezes every remote car forever;
      sendState() checks this and forces the WS fallback. */
  private wtLastSnapshotAt = 0;
  private wtState: WtState = "off";
  // Measured position-stream rates for the HUD metrics bar: EMA of
  // snapshot arrival / state send intervals (ms), 0 = no stream yet.
  private snapIntervalEma = 0;
  private lastSnapAt = 0;
  private sendIntervalEma = 0;
  private lastSendAt = 0;

  constructor(cb: NetCallbacks) {
    this.cb = cb;
  }

  connect(room: string, name: string): void {
    this.room = room;
    this.name = name;
    this.intentionalClose = false;
    this.stopReconnect = false;
    this.attempts = 0;
    this.wtFailures = 0;
    this.open();
  }

  /** Switch room / nickname: drop the socket and reconnect fresh. */
  reconnectAs(room: string, name: string, force = false): void {
    if (!force && room === this.room && name === this.name && this.ws?.readyState === WebSocket.OPEN) {
      return;
    }
    this.teardownSocket();
    this.connect(room, name);
  }

  /** Leave the room on purpose (back to garage / room picker): no
      reconnect, and the room stops seeing this player. */
  disconnect(): void {
    this.intentionalClose = true;
    window.clearTimeout(this.reconnectTimer);
    this.teardownSocket();
    this.selfId = "";
    this.cb.onStatus("closed");
  }

  dispose(): void {
    this.disposed = true;
    this.intentionalClose = true;
    window.clearTimeout(this.reconnectTimer);
    this.teardownSocket();
  }

  /** True while the WS session (and thus the room seat) is up. The
      caller skips building state fields entirely when this is false. */
  get connected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }

  /** True while position sync is actually running (room has >1
      player). The caller skips building state fields while false, so
      a solo room costs no per-frame work and no packets. */
  get syncing(): boolean {
    return this.syncActive;
  }

  /** Snapshot of the live network metrics; the HUD polls this at 2Hz
      instead of subscribing per packet. */
  stats(): NetStats {
    const now = performance.now();
    const hz = (ema: number, lastAt: number): number | null =>
      ema > 0 && lastAt > 0 && now - lastAt < 1500
        ? Math.round(1000 / ema)
        : null;
    return {
      ws:
        this.ws?.readyState === WebSocket.OPEN
          ? "open"
          : this.ws?.readyState === WebSocket.CONNECTING
            ? "connecting"
            : "closed",
      channel: this.channel,
      syncActive: this.syncActive,
      wt: this.wtState,
      snapHz: hz(this.snapIntervalEma, this.lastSnapAt),
      sendHz: hz(this.sendIntervalEma, this.lastSendAt),
    };
  }

  private noteSnapshot(at: number): void {
    if (this.lastSnapAt > 0) {
      const gap = at - this.lastSnapAt;
      // A >1s gap is a new stream (reconnect / gate reopen), not a
      // 1Hz snapshot rate — restart the EMA instead of dragging it.
      this.snapIntervalEma =
        gap > 1000 || this.snapIntervalEma === 0
          ? gap > 1000
            ? 0
            : gap
          : this.snapIntervalEma * 0.85 + gap * 0.15;
    }
    this.lastSnapAt = at;
  }

  private noteSend(at: number): void {
    if (this.lastSendAt > 0) {
      const gap = at - this.lastSendAt;
      this.sendIntervalEma =
        gap > 1000 || this.sendIntervalEma === 0
          ? gap > 1000
            ? 0
            : gap
          : this.sendIntervalEma * 0.85 + gap * 0.15;
    }
    this.lastSendAt = at;
  }

  /** Network is back / tab visible again: if a reconnect is pending,
      run it now instead of waiting out the backoff (mobile browsers
      suspend timers in the background, so the scheduled retry may be
      far in the future when the player returns). */
  pokeReconnect(): void {
    if (this.disposed || this.intentionalClose || this.stopReconnect) return;
    if (this.ws && this.ws.readyState <= WebSocket.OPEN) return;
    window.clearTimeout(this.reconnectTimer);
    this.open();
  }

  sendState(fields: StateFields): void {
    // Bandwidth gate: alone in the room there is nobody to sync
    // with, so no state packets leave at all.
    if (!this.syncActive) return;
    const now = performance.now();
    // WT watchdog: datagrams silently stopped (NAT rebinding, server
    // WT session expired) but the session object never closed. Fall
    // back to WS so remote cars keep moving; WT retry is scheduled
    // by onWtClosed as usual.
    if (
      this.channel === "wt" &&
      now - this.wtUpSince > 3000 &&
      now - this.wtLastSnapshotAt > 2500
    ) {
      this.onWtClosed(this.wtGen);
    }
    if (now < this.nextStateAt) return;
    const viaWt = this.channel === "wt" && this.wtWriter;
    if (!viaWt && !this.connected) return;
    const interval = viaWt ? WT_SEND_INTERVAL_MS : WS_SEND_INTERVAL_MS;
    // Advance the deadline by one interval; if we fell a full interval
    // behind (tab switch, long frame), restart from now instead of
    // bursting catch-up reports the server would only supersede.
    this.nextStateAt =
      now - this.nextStateAt > interval ? now + interval : this.nextStateAt + interval;
    this.noteSend(now);
    if (viaWt) {
      this.sendStateDatagram(fields);
      return;
    }
    this.ws!.send(
      JSON.stringify({
        t: "state",
        ...fields,
        // Wire name (qin, not qinplus): the server stores this string
        // and looks it up in its car table to build WT snapshots, so
        // it must be the table's spelling, not the garage id.
        car: wireCarName(fields.car),
        flags: (fields.boosting ? 1 : 0) | (fields.drifting ? 2 : 0),
      }),
    );
  }

  /** Ask the server to start the race for the whole room on `map`.
      The start broadcast comes back to everyone, sender included. */
  sendStart(map: MapId): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ t: "start", map }));
    }
  }

  sendReady(ready: boolean): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ t: "ready", ready }));
    }
  }

  /** Announce own car model + paint on the reliable WS channel.
      Stored even while disconnected (the welcome handler re-sends it
      on connect/reconnect) and deduped per session. This is what
      makes the lobby show the right car immediately — before the
      bandwidth gate opens position sync, and regardless of whether
      each viewer happens to be on WT or WS. An older server that does
      not relay identity simply ignores the message; the car/color
      repeated in state packets still covers that case. */
  sendIdentity(car: CarId, color: string): void {
    this.ownIdentity = { car, color };
    if (this.ws?.readyState !== WebSocket.OPEN) return;
    if (this.sentIdentity?.car === car && this.sentIdentity?.color === color) return;
    this.sentIdentity = { car, color };
    this.ws.send(JSON.stringify({ t: "identity", car: wireCarName(car), color }));
  }

  /** Host-only map pick; the server broadcasts it to the room. */
  sendMap(map: MapId): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ t: "map", map }));
    }
  }

  sendEmote(emoji: string): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ t: "emote", e: emoji }));
    }
  }

  sendHorn(): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ t: "horn" }));
    }
  }

  /** Report a predicted human-human contact for the server to
      adjudicate. Reliable WS only — never the WT datagram channel,
      which stays 60Hz positions and may drop packets. A few dozen
      bytes, at most a few per second per pair (engine cooldown), so
      bandwidth impact is negligible next to position sync. */
  sendHit(report: HitReport): void {
    if (this.ws?.readyState !== WebSocket.OPEN) return;
    const other = Number(report.otherId);
    if (!Number.isFinite(other)) return;
    this.ws.send(
      JSON.stringify({
        t: "hit",
        other,
        nx: report.nx,
        nz: report.nz,
        vax: report.vax,
        vaz: report.vaz,
        vbx: report.vbx,
        vbz: report.vbz,
        pen: report.penetration,
      }),
    );
  }

  private setChannel(channel: NetChannel): void {
    if (this.channel === channel) return;
    this.channel = channel;
    this.cb.onChannel?.(channel);
  }

  private setSyncActive(active: boolean): void {
    if (this.syncActive === active) return;
    this.syncActive = active;
    if (!this.disposed) this.cb.onSyncActive?.(active);
  }

  /** Re-evaluate the bandwidth gate from the roster. Opens (WT
      upgrade + state reports) when a second player is present,
      closes (WT torn down, state reports stop) when the room is
      back to one. Only transitions act, so calling this on every
      snapshot is free and never bypasses the WT retry backoff. */
  private updateSyncGate(): void {
    const count =
      this.roster.size + (this.selfId && !this.roster.has(this.selfId) ? 1 : 0);
    const active =
      !!this.selfId && this.ws?.readyState === WebSocket.OPEN && count > 1;
    if (active === this.syncActive) return;
    this.setSyncActive(active);
    if (active) {
      this.nextStateAt = 0; // report immediately, don't wait a cadence
      void this.startWt();
    } else {
      this.teardownWt();
    }
  }

  private teardownSocket(): void {
    this.setSyncActive(false);
    this.teardownWt();
    this.roster.clear();
    // Player ids are per-connection; identities from the old session
    // must not leak onto whoever gets those ids next. Own identity is
    // kept and re-announced on the next welcome.
    this.identityById.clear();
    this.sentIdentity = null;
    if (this.ws) {
      this.ws.onopen = null;
      this.ws.onmessage = null;
      this.ws.onclose = null;
      this.ws.onerror = null;
      try {
        this.ws.close();
      } catch {
        // already closed
      }
      this.ws = null;
    }
  }

  private open(): void {
    if (this.disposed) return;
    window.clearTimeout(this.reconnectTimer);
    this.teardownSocket();
    this.cb.onStatus(this.attempts === 0 ? "connecting" : "reconnecting");
    const url = `${ENDPOINT}?room=${encodeURIComponent(this.room)}&name=${encodeURIComponent(this.name)}`;
    let ws: WebSocket;
    try {
      ws = new WebSocket(url);
    } catch {
      this.scheduleReconnect();
      return;
    }
    this.ws = ws;
    ws.onmessage = (event) => {
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(String(event.data)) as Record<string, unknown>;
      } catch {
        return;
      }
      // One bad message or a throwing UI callback must never take the
      // sync layer down with it — at 60Hz snapshots, an uncaught throw
      // here repeats every frame and the player reads it as a crash.
      try {
        this.dispatch(msg);
      } catch (err) {
        console.error("net message handling failed", msg.t, err);
      }
    };
    ws.onclose = () => {
      if (this.ws === ws) this.ws = null;
      // The WT session is bound to this WS player; it dies with it.
      this.teardownWt();
      if (this.disposed || this.intentionalClose) {
        this.cb.onStatus("closed");
        return;
      }
      if (this.stopReconnect) return;
      this.scheduleReconnect();
    };
    ws.onerror = () => {
      // onclose follows and drives reconnect.
    };
  }

  /** Reliable identity wins over snapshot-carried car/color. */
  private applyIdentity(players: NetPlayer[]): NetPlayer[] {
    for (const p of players) {
      const ident = this.identityById.get(p.id);
      if (ident) {
        p.car = ident.car;
        p.color = ident.color;
      }
    }
    return players;
  }

  private dispatch(msg: Record<string, unknown>): void {
    switch (msg.t) {
      case "welcome": {
        this.selfId = String(msg.id ?? "");
        this.attempts = 0;
        const players = this.applyIdentity(asPlayers(msg.players));
        this.roster = new Map(players.map((p) => [p.id, p]));
        this.cb.onStatus("connected");
        this.cb.onWelcome(
          this.selfId,
          String(msg.color ?? "#e8452c"),
          String(msg.room ?? this.room),
          players,
          performance.now(),
          validMapId(msg.map),
        );
        // Announce car model + paint right away: the server stores it
        // for future joiners' welcome lists and broadcasts it to the
        // room, so nobody has to guess from the join default (Simon)
        // or wait for position sync to open.
        if (this.ownIdentity) {
          this.sendIdentity(this.ownIdentity.car, this.ownIdentity.color);
        }
        // WS session established. Position sync (WT upgrade + state
        // reports) only starts if someone else is already here; a
        // solo lobby stays silent until a second player joins.
        this.updateSyncGate();
        break;
      }
      case "snapshot": {
        const players = this.applyIdentity(asPlayers(msg.players));
        for (const p of players) this.roster.set(p.id, p);
        // A snapshot can reveal players the welcome list missed
        // (e.g. it excluded self); re-check the gate.
        this.updateSyncGate();
        // While WT carries positions, a WS snapshot would double-feed
        // the interpolation buffer; roster names above still refresh.
        if (this.channel !== "wt") {
          const at = performance.now();
          this.noteSnapshot(at);
          this.cb.onSnapshot(players, at);
        }
        break;
      }
      case "join": {
        const [player] = this.applyIdentity(asPlayers([msg.player]));
        if (player) {
          this.roster.set(player.id, player);
          this.cb.onJoin(player);
          // Second player arrived: sync switches on.
          this.updateSyncGate();
        }
        break;
      }
      case "leave": {
        const id = String(msg.id ?? "");
        this.roster.delete(id);
        this.identityById.delete(id);
        this.cb.onLeave(id);
        // Back to one player: sync switches off again.
        this.updateSyncGate();
        break;
      }
      case "ready": {
        const id = String(msg.id ?? "");
        const ready = msg.ready === true;
        const known = this.roster.get(id);
        if (known) known.ready = ready;
        this.cb.onReady(id, ready);
        break;
      }
      case "identity": {
        const id = String(msg.id ?? "");
        if (!id || id === this.selfId) break;
        const car = resolveCarId(typeof msg.car === "string" ? msg.car : null, "seal");
        const color =
          typeof msg.color === "string" && /^#[0-9a-fA-F]{6}$/.test(msg.color)
            ? msg.color
            : (this.roster.get(id)?.color ?? "#888888");
        this.identityById.set(id, { car, color });
        const known = this.roster.get(id);
        if (known) {
          known.car = car;
          known.color = color;
        }
        this.cb.onIdentity(id, car, color);
        break;
      }
      case "map": {
        const map = validMapId(msg.map);
        if (map) this.cb.onMap(String(msg.id ?? ""), map);
        break;
      }
      case "start":
        this.cb.onStart(String(msg.id ?? ""), validMapId(msg.map));
        break;
      case "emote":
        this.cb.onEmote(String(msg.id ?? ""), String(msg.e ?? ""));
        break;
      case "horn":
        this.cb.onHorn(String(msg.id ?? ""));
        break;
      case "hit": {
        const hit: AuthoritativeHit = {
          seq: num(msg.seq),
          aId: String(msg.a ?? ""),
          bId: String(msg.b ?? ""),
          dvx: num(msg.dvx),
          dvz: num(msg.dvz),
          yawA: num(msg.yawA),
          yawB: num(msg.yawB),
          strength: num(msg.strength),
        };
        // A malformed or absurd impulse must never reach physics.
        if (
          hit.aId !== "" &&
          hit.bId !== "" &&
          hit.aId !== hit.bId &&
          Math.hypot(hit.dvx, hit.dvz) <= 40
        ) {
          this.cb.onHit(hit);
        }
        break;
      }
      case "error": {
        // e.g. room full: surface it and do not hammer reconnects.
        this.stopReconnect = true;
        this.setSyncActive(false);
        this.teardownWt();
        this.cb.onStatus("error", String(msg.message ?? "连接被拒绝"));
        break;
      }
      default:
        break;

    }
  }

  private scheduleReconnect(): void {
    if (this.disposed || this.intentionalClose || this.stopReconnect) return;
    this.attempts++;
    this.cb.onStatus("reconnecting");
    const delay = Math.min(8000, 500 * 2 ** Math.min(4, this.attempts)) + Math.random() * 300;
    window.clearTimeout(this.reconnectTimer);
    this.reconnectTimer = window.setTimeout(() => this.open(), delay);
  }

  // ---- WebTransport datagram channel ----

  private async startWt(): Promise<void> {
    const Ctor = webTransportCtor();
    if (!Ctor) {
      this.wtState = "unsupported";
      return;
    }
    // No WT session while alone in the room (bandwidth gate).
    if (this.disposed || this.intentionalClose || !this.selfId || !this.syncActive) return;
    if (this.wt) return;
    this.wtState = "connecting";
    const gen = ++this.wtGen;
    const room = this.room;
    const playerId = this.selfId;
    let wt: WebTransportLike;
    try {
      wt = new Ctor(WT_ENDPOINT);
    } catch {
      this.scheduleWtRetry(gen);
      return;
    }
    this.wt = wt;
    // A close/error at any point after this falls back to WS.
    wt.closed.then(
      () => this.onWtClosed(gen),
      () => this.onWtClosed(gen),
    );
    try {
      await Promise.race([
        wt.ready,
        new Promise<never>((_, reject) =>
          window.setTimeout(() => reject(new Error("wt timeout")), WT_CONNECT_TIMEOUT_MS),
        ),
      ]);
      if (gen !== this.wtGen) return;
      const writer = wt.datagrams.writable.getWriter();
      const reader = wt.datagrams.readable.getReader();
      this.wtWriter = writer;
      this.wtReader = reader;
      // Hello binds this datagram session to the WS player. playerId
      // goes as a number when the server issued a numeric id.
      const numericId = Number(playerId);
      const hello = JSON.stringify({
        room,
        playerId: playerId.trim() !== "" && Number.isFinite(numericId) ? numericId : playerId,
      });
      const helloBytes = new TextEncoder().encode(hello);
      const packet = new Uint8Array(1 + helloBytes.length);
      packet[0] = 0x00;
      packet.set(helloBytes, 1);
      await writer.write(packet);
      if (gen !== this.wtGen) return;
      this.wtSnapshotSeq = -1;
      this.wtPendingWrites = 0;
      this.wtUpSince = performance.now();
      this.wtLastSnapshotAt = this.wtUpSince;
      this.wtState = "on";
      this.setChannel("wt");
      void this.readWtLoop(gen, reader);
    } catch {
      this.onWtClosed(gen);
    }
  }

  private async readWtLoop(gen: number, reader: WtDatagramReader): Promise<void> {
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done || gen !== this.wtGen) return;
        if (!value || value.length < 7 || value[0] !== 0x02) continue;
        const players = this.parseSnapshot(value);
        if (players) {
          this.wtLastSnapshotAt = performance.now();
          this.noteSnapshot(this.wtLastSnapshotAt);
          try {
            this.cb.onSnapshot(players, this.wtLastSnapshotAt);
          } catch (err) {
            console.error("net snapshot handling failed", err);
          }
        }
      }
    } catch {
      this.onWtClosed(gen);
    }
  }

  private parseSnapshot(bytes: Uint8Array): NetPlayer[] | null {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const seq = view.getUint32(1, true);
    // Datagrams can arrive out of order; a stale snapshot would jerk
    // remote cars backwards, so only strictly newer seqs feed the buffer.
    if (this.wtSnapshotSeq >= 0 && ((seq - this.wtSnapshotSeq) | 0) <= 0) return null;
    const count = view.getUint16(5, true);
    if (bytes.length < 7 + count * 35) return null;
    this.wtSnapshotSeq = seq;
    const players: NetPlayer[] = [];
    for (let i = 0; i < count; i++) {
      const off = 7 + i * 35;
      const id = String(view.getUint32(off, true));
      const known = this.roster.get(id);
      const carIdx = view.getUint8(off + 29);
      // Reliable identity first; then the datagram's carIdx via the
      // shared wire table; an unknown index (newer client's car) keeps
      // the last known model instead of substituting a different one.
      const ident = this.identityById.get(id);
      const player: NetPlayer = {
        id,
        name: known?.name ?? "车手",
        color:
          ident?.color ??
          rgbHex(view.getUint8(off + 30), view.getUint8(off + 31), view.getUint8(off + 32)),
        car: ident?.car ?? carIdFromWireIndex(carIdx) ?? known?.car ?? "seal",
        x: view.getFloat32(off + 4, true),
        y: view.getFloat32(off + 8, true),
        z: view.getFloat32(off + 12, true),
        heading: view.getFloat32(off + 16, true),
        speed: view.getFloat32(off + 20, true),
        lap: Math.max(1, view.getUint8(off + 24)),
        progress: view.getFloat32(off + 25, true),
        boosting: (view.getUint16(off + 33, true) & 1) !== 0,
        drifting: (view.getUint16(off + 33, true) & 2) !== 0,
        // Ready rides the reliable WS channel; the binary snapshot
        // must not clobber it back to false at 60Hz.
        ready: known?.ready ?? false,
      };
      // Keep the roster fresh (car/color/position) for the lobby list.
      this.roster.set(id, player);
      players.push(player);
    }
    return players;
  }

  private sendStateDatagram(fields: StateFields): void {
    const writer = this.wtWriter;
    if (!writer) return;
    // Never queue stale positions behind a congested datagram writer:
    // dropping a frame is free, the next one supersedes it.
    if (this.wtPendingWrites > 3) return;
    const buf = new ArrayBuffer(36);
    const view = new DataView(buf);
    view.setUint8(0, 0x01);
    view.setUint32(1, this.wtSeq++ >>> 0, true);
    view.setFloat32(5, fields.x, true);
    view.setFloat32(9, fields.y, true);
    view.setFloat32(13, fields.z, true);
    view.setFloat32(17, fields.heading, true);
    view.setFloat32(21, fields.speed, true);
    view.setUint8(25, Math.min(255, Math.max(0, Math.round(fields.lap))));
    view.setFloat32(26, fields.progress, true);
    view.setUint8(30, wireCarIndex(fields.car));
    const [r, g, b] = hexRgb(fields.color);
    view.setUint8(31, r);
    view.setUint8(32, g);
    view.setUint8(33, b);
    // flags: bit0 nitro, bit1 drifting (remote tire marks).
    view.setUint16(34, (fields.boosting ? 1 : 0) | (fields.drifting ? 2 : 0), true);
    const gen = this.wtGen;
    this.wtPendingWrites++;
    writer.write(new Uint8Array(buf)).then(
      () => {
        this.wtPendingWrites = Math.max(0, this.wtPendingWrites - 1);
      },
      () => {
        this.wtPendingWrites = Math.max(0, this.wtPendingWrites - 1);
        this.onWtClosed(gen);
      },
    );
  }

  /** WT failed or dropped: fall back to WS position sync seamlessly
      and retry WT later while the WS session is still up, with
      exponential backoff and a hard cap on consecutive failures. */
  private onWtClosed(gen: number): void {
    if (gen !== this.wtGen) return;
    // A WT session that stayed up a while was healthy; only then does
    // the consecutive-failure count reset.
    if (this.channel === "wt" && performance.now() - this.wtUpSince > 15000) {
      this.wtFailures = 0;
    }
    this.teardownWt();
    if (this.disposed || this.intentionalClose || this.stopReconnect) return;
    // Only retry while sync is actually wanted (>1 player); a gate
    // close tears WT down on purpose and must not schedule a retry.
    if (this.syncActive && this.ws?.readyState === WebSocket.OPEN && this.selfId) {
      this.scheduleWtRetry(this.wtGen);
    }
  }

  private scheduleWtRetry(gen: number): void {
    this.wtFailures++;
    window.clearTimeout(this.wtRetryTimer);
    if (this.wtFailures >= WT_MAX_CONSECUTIVE_FAILURES) {
      // WT is unreachable from this network (proxy/UDP blocked): stay
      // on WS for the rest of the session instead of logging a failed
      // connection attempt every few seconds.
      this.wtState = "given-up";
      return;
    }
    this.wtState = "retry";
    const delay =
      Math.min(WT_RETRY_MAX_MS, WT_RETRY_BASE_MS * 2 ** (this.wtFailures - 1)) +
      Math.random() * 1000;
    this.wtRetryTimer = window.setTimeout(() => {
      if (gen !== this.wtGen) return;
      if (this.syncActive && this.ws?.readyState === WebSocket.OPEN && this.selfId) {
        void this.startWt();
      }
    }, delay);
  }

  private teardownWt(): void {
    this.wtGen++;
    window.clearTimeout(this.wtRetryTimer);
    // scheduleWtRetry (called right after this on a failure) upgrades
    // this to retry/given-up; a deliberate gate close stays "off".
    this.wtState = "off";
    this.setChannel("ws");
    const reader = this.wtReader;
    const writer = this.wtWriter;
    const wt = this.wt;
    this.wtReader = null;
    this.wtWriter = null;
    this.wt = null;
    this.wtPendingWrites = 0;
    try {
      void reader?.cancel().catch(() => {});
    } catch {
      // already released
    }
    try {
      reader?.releaseLock();
    } catch {
      // already released
    }
    try {
      writer?.releaseLock();
    } catch {
      // already released
    }
    try {
      wt?.close();
    } catch {
      // already closed
    }
  }
}

/** A map id the server actually sent, or null. Unlike resolveMapId
    this never invents "classic" for a missing field. */
function validMapId(value: unknown): MapId | null {
  return value === "classic" || value === "obstacle" || value === "mountain"
    ? value
    : null;
}

function asPlayers(value: unknown): NetPlayer[] {
  if (!Array.isArray(value)) return [];
  const players: NetPlayer[] = [];
  for (const raw of value) {
    if (typeof raw !== "object" || raw === null) continue;
    const p = raw as Record<string, unknown>;
    players.push({
      id: String(p.id ?? ""),
      name: String(p.name ?? "车手"),
      color: typeof p.color === "string" && /^#[0-9a-fA-F]{6}$/.test(p.color) ? p.color : "#888888",
      // Server sends wire names (qin/song/yuan); normalize to the
      // garage CarId here so every downstream consumer sees one form.
      car: resolveCarId(typeof p.car === "string" ? p.car : null, "seal"),
      x: num(p.x),
      y: num(p.y),
      z: num(p.z),
      heading: num(p.heading),
      speed: num(p.speed),
      lap: Math.max(1, Math.round(num(p.lap)) || 1),
      progress: num(p.progress),
      boosting: p.boosting === true || (num(p.flags) & 1) !== 0,
      drifting: p.drifting === true || (num(p.flags) & 2) !== 0,
      ready: p.ready === true,
    });
  }
  return players;
}

function num(value: unknown): number {
  const n = typeof value === "number" ? value : Number(value);
  return Number.isFinite(n) ? n : 0;
}

let hexRgbLast = "";
let hexRgbValue: [number, number, number] = [136, 136, 136];
function hexRgb(hex: string): [number, number, number] {
  if (hex === hexRgbLast) return hexRgbValue;
  const m = /^#([0-9a-fA-F]{6})$/.exec(hex);
  const n = m ? parseInt(m[1]!, 16) : 0x888888;
  hexRgbLast = hex;
  hexRgbValue = [(n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff];
  return hexRgbValue;
}

const rgbHexCache = new Map<number, string>();
function rgbHex(r: number, g: number, b: number): string {
  const key = (r << 16) | (g << 8) | b;
  let hex = rgbHexCache.get(key);
  if (hex === undefined) {
    const part = (v: number) => v.toString(16).padStart(2, "0");
    hex = `#${part(r)}${part(g)}${part(b)}`;
    if (rgbHexCache.size > 64) rgbHexCache.clear();
    rgbHexCache.set(key, hex);
  }
  return hex;
}
