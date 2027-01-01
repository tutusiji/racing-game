// Multi-touch source tracking for the driving buttons.
//
// Each driving key owns a set of source tokens, so throttle can stay held
// while a second finger steers, boosts or brakes, and one finger lifting
// never releases another key. Android WebViews are inconsistent about
// Pointer Events with several fingers, so the UI feeds this tracker from
// both native Touch Events (by identifier) and Pointer Events (by
// pointerId). When both families fire for the same physical finger they
// are aliased to one token: a press can neither double-count nor stick
// after the first end event arrives.

export type TouchSourceKind = "pointer" | "touch";

interface RecentPress<K extends string> {
  key: K;
  kind: TouchSourceKind;
  token: string;
  x: number;
  y: number;
  at: number;
  matched: boolean;
}

export class MultiTouchTracker<K extends string> {
  private sources = new Map<K, Set<string>>();
  private tokenKey = new Map<string, K>();
  private touchAlias = new Map<number, string>();
  private pointerAlias = new Map<number, string>();
  private recent: RecentPress<K>[] = [];

  constructor(
    private onChange: (key: K, pressed: boolean) => void,
    private now: () => number = () => performance.now(),
  ) {}

  isPressed(key: K): boolean {
    return (this.sources.get(key)?.size ?? 0) > 0;
  }

  tokenFor(kind: TouchSourceKind, id: number): string | undefined {
    return kind === "touch" ? this.touchAlias.get(id) : this.pointerAlias.get(id);
  }

  pressToken(key: K, token: string): void {
    let set = this.sources.get(key);
    if (!set) {
      set = new Set();
      this.sources.set(key, set);
    }
    const was = set.size > 0;
    set.add(token);
    this.tokenKey.set(token, key);
    if (!was) this.onChange(key, true);
  }

  releaseToken(token: string | undefined): void {
    if (!token) return;
    const key = this.tokenKey.get(token);
    if (!key) return;
    const set = this.sources.get(key);
    if (!set?.delete(token)) return;
    if (set.size === 0) this.onChange(key, false);
  }

  /** Resolve one physical finger to one source token across the Pointer
      Events and Touch Events families, whichever arrives first. */
  pressFinger(key: K, kind: TouchSourceKind, id: number, x: number, y: number): string {
    const alias = kind === "touch" ? this.touchAlias : this.pointerAlias;
    const existing = alias.get(id);
    if (existing) {
      this.pressToken(key, existing);
      return existing;
    }
    const now = this.now();
    this.recent = this.recent.filter((p) => now - p.at < 1200);
    const twin = this.recent.find(
      (p) =>
        !p.matched &&
        p.key === key &&
        p.kind !== kind &&
        now - p.at < 800 &&
        Math.hypot(p.x - x, p.y - y) < 96,
    );
    if (twin) {
      twin.matched = true;
      alias.set(id, twin.token);
      this.pressToken(key, twin.token);
      return twin.token;
    }
    const token = `${kind}:${id}`;
    alias.set(id, token);
    this.recent.push({ key, kind, token, x, y, at: now, matched: false });
    this.pressToken(key, token);
    return token;
  }

  endFinger(kind: TouchSourceKind, id: number): void {
    const alias = kind === "touch" ? this.touchAlias : this.pointerAlias;
    const token = alias.get(id);
    alias.delete(id);
    this.releaseToken(token);
  }

  releaseAll(): void {
    const held = [...this.sources.entries()].filter(([, set]) => set.size > 0);
    this.sources.clear();
    this.tokenKey.clear();
    this.touchAlias.clear();
    this.pointerAlias.clear();
    this.recent = [];
    for (const [key] of held) this.onChange(key, false);
  }
}
