// Knockable obstacle-course props, Bruno-folio style: every barrier,
// cone, tire, crate and barrel on the obstacle map is a local rigid
// body. Cars shove them with an impulse (light cones fly, tire stacks
// scatter and roll, barriers tip and slide), they tumble under gravity,
// bounce, roll/slide with friction, knock each other, then sleep where
// they land. The simulation is purely local — never synced — so it
// cannot affect multiplayer positions or ranking; each client scatters
// its own copy. A new race / lobby / practice session resets every
// prop to its home slot.
//
// Performance: ~51 props, instanced rendering (one draw call per kind),
// physics only integrates awake props, car/prop checks are broadphased
// by distance, and sleeping props cost one support check per frame.

import * as THREE from "three";
import { OBSTACLES, track } from "./track";

export type PropKind = "barrier" | "cone" | "tire" | "crate" | "barrel";

export interface PropCarInput {
  x: number;
  z: number;
  /** Ground height under the car (airborne cars fly over props). */
  y: number;
  vx: number;
  vz: number;
  heading: number;
  isSelf: boolean;
  /** Self only: scrub a fraction of velocity + a small yaw kick. */
  applyScrub?: (factor: number, yawKick: number) => void;
}

export interface PropImpact {
  kind: PropKind;
  /** Closing speed along the contact normal, m/s. */
  strength: number;
}

interface PropSpec {
  /** Horizontal collision radius (broadphase + sphere kinds). */
  radius: number;
  /** OBB half extents for box kinds; null = sphere/ellipsoid. */
  half: THREE.Vector3 | null;
  mass: number;
  /** Centre height resting upright / lying on its side. */
  restUp: number;
  restSide: number;
  restitution: number;
  /** Ground friction damping rate (1/s). */
  friction: number;
  angularDamp: number;
  /** 0 = slides/tumbles, 1 = rolls like a wheel/ball. */
  roll: number;
  /** Fraction of the car's normal velocity the prop picks up. */
  transfer: number;
  /** Self-car speed scrub on a solid hit. */
  scrub: number;
  /** Upward kick per m/s of impact, and its cap. */
  lift: number;
  liftCap: number;
  spin: number;
}

const SPECS: Record<PropKind, PropSpec> = {
  // Traffic cone: featherweight, flies and bounces.
  cone: {
    radius: 0.45, half: null, mass: 0.18, restUp: 0.53, restSide: 0.3,
    restitution: 0.38, friction: 2.0, angularDamp: 1.5, roll: 0.25,
    transfer: 1.12, scrub: 0.015, lift: 0.24, liftCap: 5, spin: 1.5,
  },
  // Tire: medium, bouncy, rolls a long way once on its edge.
  tire: {
    radius: 0.8, half: null, mass: 1.0, restUp: 0.34, restSide: 0.94,
    restitution: 0.52, friction: 1.35, angularDamp: 0.6, roll: 1,
    transfer: 1.02, scrub: 0.08, lift: 0.13, liftCap: 3.2, spin: 1.1,
  },
  // Wooden crate: medium-light, tumbles and thuds.
  crate: {
    radius: 0.68, half: new THREE.Vector3(0.46, 0.46, 0.46), mass: 0.8,
    restUp: 0.46, restSide: 0.46, restitution: 0.3, friction: 2.4,
    angularDamp: 2.0, roll: 0.1, transfer: 0.98, scrub: 0.05,
    lift: 0.18, liftCap: 4.2, spin: 1.2,
  },
  // Barrel: medium, tips over then rolls.
  barrel: {
    radius: 0.48, half: null, mass: 1.1, restUp: 0.55, restSide: 0.46,
    restitution: 0.42, friction: 1.55, angularDamp: 0.9, roll: 0.85,
    transfer: 0.98, scrub: 0.07, lift: 0.15, liftCap: 3.6, spin: 1.2,
  },
  // Striped barrier board: heavy — tips, slides and scrubs real speed,
  // but never walls the car in.
  barrier: {
    radius: 1.75, half: new THREE.Vector3(0.225, 0.475, 1.7), mass: 3.2,
    restUp: 0.48, restSide: 0.23, restitution: 0.2, friction: 4.2,
    angularDamp: 2.6, roll: 0, transfer: 0.38, scrub: 0.18,
    lift: 0.05, liftCap: 1.2, spin: 0.9,
  },
};

export interface Prop {
  kind: PropKind;
  spec: PropSpec;
  /** OBSTACLES index this prop belongs to, or -1 for extra dressing. */
  group: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  quat: THREE.Quaternion;
  angVel: THREE.Vector3;
  homePos: THREE.Vector3;
  homeQuat: THREE.Quaternion;
  awake: boolean;
  sleepTimer: number;
  /** Instance-colour variant (tire red/cream, barrel paint, crate tint). */
  colorIdx: number;
  seed: number;
  /** Matrix needs re-upload to the InstancedMesh. */
  dirty: boolean;
  selfHitAt: number;
  /** Last velocity impulse from a car (anti-dribble cooldown). */
  lastShoveAt: number;
}

const GRAVITY = 22;
const CAR_CIRCLE_R = 1.02;
const CAR_CIRCLE_OFFSET = 1.35;

// Extra knockable dressing near the road edges (crates/barrels), so
// running wide still finds something to scatter. [frac, lateral, kind,
// ds, dy] — dy stacks crates. Not part of OBSTACLES: AI routeing and
// the map thumbnail keep using the core layout only.
const EXTRAS: Array<[number, number, PropKind, number, number]> = [
  [0.06, 5.0, "crate", 0, 0], [0.06, 5.0, "crate", 0, 0.92], [0.06, 5.1, "barrel", 1.5, 0],
  [0.17, -5.2, "barrel", -0.8, 0], [0.17, -5.2, "barrel", 0.8, 0],
  [0.27, 5.4, "crate", -0.7, 0], [0.27, 5.4, "crate", 0.7, 0],
  [0.34, -5.0, "barrel", 0, 0], [0.34, -5.1, "crate", 1.5, 0],
  [0.45, 5.2, "barrel", -1.5, 0], [0.45, 5.2, "barrel", 0, 0], [0.45, 5.2, "barrel", 1.5, 0],
  [0.55, -5.4, "crate", 0, 0], [0.55, -5.4, "crate", 0, 0.92],
  [0.66, 5.0, "barrel", -0.8, 0], [0.66, 5.0, "barrel", 0.8, 0],
  [0.77, -5.2, "crate", 0, 0], [0.77, -5.1, "barrel", 1.5, 0],
  [0.88, 5.3, "crate", -0.7, 0], [0.88, 5.3, "crate", 0.7, 0], [0.88, 5.2, "barrel", 2.1, 0],
];

const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _v3 = new THREE.Vector3();
const _q1 = new THREE.Quaternion();
const _up = new THREE.Vector3(0, 1, 0);

export class PropField {
  readonly props: Prop[] = [];
  private byKindCache = new Map<PropKind, Prop[]>();
  /** First prop of each OBSTACLES group, for displaced checks. */
  private groupMain = new Map<number, Prop>();
  private lastScrubAt = -1000;

  constructor() {
    let seed = 1;
    const add = (
      kind: PropKind,
      group: number,
      s: number,
      lateral: number,
      y: number,
      colorIdx: number,
    ) => {
      const sm = track.at(s);
      const pos = new THREE.Vector3(sm.x + sm.nx * lateral, y, sm.z + sm.nz * lateral);
      const quat = new THREE.Quaternion().setFromAxisAngle(_up, -sm.heading);
      const prop: Prop = {
        kind,
        spec: SPECS[kind],
        group,
        pos: pos.clone(),
        vel: new THREE.Vector3(),
        quat: quat.clone(),
        angVel: new THREE.Vector3(),
        homePos: pos,
        homeQuat: quat,
        awake: false,
        sleepTimer: 0,
        colorIdx,
        seed: seed++,
        dirty: true,
        selfHitAt: 0,
        lastShoveAt: -1000,
      };
      this.props.push(prop);
      if (group >= 0 && !this.groupMain.has(group)) this.groupMain.set(group, prop);
    };

    OBSTACLES.forEach((o, gi) => {
      if (o.kind === "barrier") {
        add("barrier", gi, o.s, o.lateral, SPECS.barrier.restUp, 0);
      } else if (o.kind === "cone") {
        // A little cluster of three, scattered as one when clipped.
        for (const [ds, dl] of [[0, 0], [-1.6, 1.1], [1.6, -1.1]] as const) {
          add("cone", gi, o.s + ds, o.lateral + dl, SPECS.cone.restUp, 0);
        }
      } else if (o.kind === "tire") {
        for (let level = 0; level < 3; level++) {
          add("tire", gi, o.s, o.lateral, 0.34 + level * 0.6, level % 2);
        }
      }
    });
    let barrelPaint = 0;
    let crateTint = 0;
    for (const [frac, lateral, kind, ds, dy] of EXTRAS) {
      const spec = SPECS[kind];
      const colorIdx =
        kind === "barrel" ? barrelPaint++ % 4 : crateTint++ % 3;
      add(kind, -1, frac * track.length + ds, lateral, spec.restUp + dy, colorIdx);
    }
  }

  byKind(kind: PropKind): Prop[] {
    let list = this.byKindCache.get(kind);
    if (!list) {
      list = this.props.filter((p) => p.kind === kind);
      this.byKindCache.set(kind, list);
    }
    return list;
  }

  /** True once an obstacle group has been knocked clear of its slot —
      AI stops steering around the ghost of it. */
  displaced(group: number): boolean {
    const main = this.groupMain.get(group);
    if (!main) return false;
    const dx = main.pos.x - main.homePos.x;
    const dz = main.pos.z - main.homePos.z;
    return dx * dx + dz * dz > 2.6 * 2.6;
  }

  reset(): void {
    this.lastScrubAt = -1000;
    for (const p of this.props) {
      p.pos.copy(p.homePos);
      p.quat.copy(p.homeQuat);
      p.vel.set(0, 0, 0);
      p.angVel.set(0, 0, 0);
      p.awake = false;
      p.sleepTimer = 0;
      p.dirty = true;
      p.selfHitAt = 0;
      p.lastShoveAt = -1000;
    }
  }

  /** Centre height when resting on the ground at current orientation. */
  private restY(p: Prop): number {
    _v1.set(0, 1, 0).applyQuaternion(p.quat);
    const upright = Math.abs(_v1.y);
    return p.spec.restSide + (p.spec.restUp - p.spec.restSide) * upright;
  }

  private wake(p: Prop): void {
    if (!p.awake) {
      p.awake = true;
      p.sleepTimer = 0;
    }
  }

  /**
   * Advance the field. Cars shove props; awake props integrate,
   * bounce, roll and knock each other. Returns the strongest self-car
   * impact this frame (for sound/toast), or null.
   */
  step(dt: number, cars: PropCarInput[], nowMs: number): PropImpact | null {
    let impact: PropImpact | null = null;
    const sub = 2;
    const sdt = dt / sub;
    for (let i = 0; i < sub; i++) {
      const hit = this.substep(sdt, cars, nowMs);
      if (hit && (!impact || hit.strength > impact.strength)) impact = hit;
    }
    this.supportCheck();
    return impact;
  }

  private substep(dt: number, cars: PropCarInput[], nowMs: number): PropImpact | null {
    let impact: PropImpact | null = null;

    // Cars -> props.
    for (const car of cars) {
      const carSpeed = Math.hypot(car.vx, car.vz);
      const fx = Math.cos(car.heading);
      const fz = Math.sin(car.heading);
      for (const p of this.props) {
        const dx = p.pos.x - car.x;
        const dz = p.pos.z - car.z;
        const reach = p.spec.radius + CAR_CIRCLE_OFFSET + CAR_CIRCLE_R;
        if (dx * dx + dz * dz > reach * reach) continue;
        if (car.y > p.pos.y + p.spec.restUp + 0.9) continue; // jumped over it
        if (p.pos.y > car.y + 1.9) continue; // flying overhead
        // Two body circles (front/rear) against the prop.
        for (const off of [CAR_CIRCLE_OFFSET, -CAR_CIRCLE_OFFSET]) {
          const cx = car.x + fx * off;
          const cz = car.z + fz * off;
          const cy = car.y + 0.5;
          let nx: number;
          let nz: number;
          let penetration: number;
          let contactY = cy;
          if (p.spec.half) {
            // OBB closest point (barrier board / crate).
            _v1.set(cx - p.pos.x, cy - p.pos.y, cz - p.pos.z);
            _q1.copy(p.quat).invert();
            _v1.applyQuaternion(_q1);
            _v2.set(
              clamp(_v1.x, -p.spec.half.x, p.spec.half.x),
              clamp(_v1.y, -p.spec.half.y, p.spec.half.y),
              clamp(_v1.z, -p.spec.half.z, p.spec.half.z),
            );
            _v3.copy(_v2).applyQuaternion(p.quat).add(p.pos);
            contactY = _v3.y;
            const ex = cx - _v3.x;
            const ez = cz - _v3.z;
            const d = Math.hypot(ex, ez);
            if (d >= CAR_CIRCLE_R) continue;
            if (d > 0.001) {
              nx = -ex / d; // from car toward prop: impulse direction
              nz = -ez / d;
            } else {
              nx = fx;
              nz = fz;
            }
            penetration = CAR_CIRCLE_R - d;
          } else {
            const ex = p.pos.x - cx;
            const ez = p.pos.z - cz;
            const d = Math.hypot(ex, ez);
            const minDist = p.spec.radius + CAR_CIRCLE_R;
            if (d >= minDist) continue;
            if (d > 0.001) {
              nx = ex / d;
              nz = ez / d;
            } else {
              nx = fx;
              nz = fz;
            }
            penetration = minDist - d;
            contactY = p.pos.y;
          }
          const hit = this.shove(p, car, nx, nz, penetration, contactY, carSpeed, nowMs);
          if (hit && (!impact || hit.strength > impact.strength)) impact = hit;
          break; // one circle per prop per substep is enough
        }
      }
    }

    // Integrate awake props.
    for (const p of this.props) {
      if (!p.awake) continue;
      p.vel.y -= GRAVITY * dt;
      const drag = p.kind === "cone" ? 0.35 : 0.08;
      const airKeep = Math.exp(-drag * dt);
      p.vel.x *= airKeep;
      p.vel.z *= airKeep;
      p.pos.addScaledVector(p.vel, dt);
      // Orientation: q += 0.5 * omega * q.
      const w = p.angVel;
      _q1.set(w.x, w.y, w.z, 0).multiply(p.quat);
      p.quat.set(
        p.quat.x + 0.5 * dt * _q1.x,
        p.quat.y + 0.5 * dt * _q1.y,
        p.quat.z + 0.5 * dt * _q1.z,
        p.quat.w + 0.5 * dt * _q1.w,
      ).normalize();
      p.dirty = true;

      const rest = this.restY(p);
      const grounded = p.pos.y <= rest + 0.02 && p.vel.y <= 0.6;
      if (p.pos.y < rest) {
        p.pos.y = rest;
        if (p.vel.y < -1.4) {
          p.vel.y = -p.vel.y * p.spec.restitution;
          // Bounce scrubs horizontal speed and adds a tumble kick.
          p.vel.x *= 0.82;
          p.vel.z *= 0.82;
          p.angVel.x += (Math.sin(p.seed * 12.9898) * 0.5) * Math.min(3, -p.vel.y);
          p.angVel.z += (Math.cos(p.seed * 7.233) * 0.5) * Math.min(3, -p.vel.y);
        } else if (p.vel.y < 0) {
          p.vel.y = 0;
        }
      }
      if (grounded) {
        const slow = p.vel.x * p.vel.x + p.vel.z * p.vel.z < 1.44;
        const keep = Math.exp(-(p.spec.friction + (slow ? 3.2 : 0)) * dt);
        p.vel.x *= keep;
        p.vel.z *= keep;
        if (p.spec.roll > 0.05) {
          // Blend angular velocity toward true rolling: omega = (up x v) / r.
          _v1.set(p.vel.z, 0, -p.vel.x).divideScalar(Math.max(0.3, p.spec.radius));
          const blend = Math.min(1, dt * 7) * p.spec.roll;
          p.angVel.lerp(_v1, blend);
        }
        p.angVel.multiplyScalar(Math.exp(-p.spec.angularDamp * dt * (1 - p.spec.roll * 0.7)));
        const speed2 = p.vel.x * p.vel.x + p.vel.z * p.vel.z;
        if (speed2 < 0.05 && p.angVel.lengthSq() < 0.16 && Math.abs(p.vel.y) < 0.1) {
          p.sleepTimer += dt;
          if (p.sleepTimer > 0.35) {
            p.awake = false;
            p.vel.set(0, 0, 0);
            p.angVel.set(0, 0, 0);
          }
        } else {
          p.sleepTimer = 0;
        }
      } else {
        p.sleepTimer = 0;
      }
      // Safety net: never lose a prop under the world.
      const rr = Math.hypot(p.pos.x, p.pos.z);
      if (rr > 245 || p.pos.y < -3) {
        p.pos.copy(p.homePos);
        p.quat.copy(p.homeQuat);
        p.vel.set(0, 0, 0);
        p.angVel.set(0, 0, 0);
        p.awake = false;
      }
    }

    this.propProp(dt);
    return impact;
  }

  /** Apply a car shove to one prop; returns a self impact if solid. */
  private shove(
    p: Prop,
    car: PropCarInput,
    nx: number,
    nz: number,
    penetration: number,
    contactY: number,
    carSpeed: number,
    nowMs: number,
  ): PropImpact | null {
    const spec = p.spec;
    // Deflect the shove sideways by how off-centre the contact is
    // (plus a per-prop jitter), so props squirt off the bumper and
    // scatter instead of being dribbled straight ahead of the car.
    const fx = Math.cos(car.heading);
    const fz = Math.sin(car.heading);
    const lat = (p.pos.x - car.x) * -fz + (p.pos.z - car.z) * fx;
    const deflect = clamp(lat * 0.28, -0.55, 0.55) + Math.sin(p.seed * 12.3) * 0.16;
    const cosD = Math.cos(deflect);
    const sinD = Math.sin(deflect);
    const rnx = nx * cosD - nz * sinD;
    const rnz = nx * sinD + nz * cosD;
    nx = rnx;
    nz = rnz;
    const carVn = car.vx * nx + car.vz * nz;
    const propVn = p.vel.x * nx + p.vel.z * nz;
    const closing = carVn - propVn;
    this.wake(p);
    // Positional push-out so slow cars plough props ahead of them.
    p.pos.x += nx * penetration * 0.75;
    p.pos.z += nz * penetration * 0.75;
    p.dirty = true;
    if (closing > -0.5 && nowMs - p.lastShoveAt > 90) {
      p.lastShoveAt = nowMs;
      const dvn = Math.max(closing, 0) * spec.transfer;
      p.vel.x += nx * dvn;
      p.vel.z += nz * dvn;
      // Tangential sweep: the car body drags the prop sideways too.
      const tx = -nz;
      const tz = nx;
      const carVt = car.vx * tx + car.vz * tz;
      const propVt = p.vel.x * tx + p.vel.z * tz;
      const dvt = (carVt - propVt) * spec.transfer * 0.4;
      p.vel.x += tx * dvt;
      p.vel.z += tz * dvt;
      // Lift + spin from the off-centre contact.
      const impactSpeed = Math.max(0, closing);
      if (impactSpeed > 2.5) {
        p.vel.y = Math.max(p.vel.y, Math.min(spec.liftCap, impactSpeed * spec.lift));
      }
      _v1.set(-nx * spec.radius * 0.7, contactY - p.pos.y, -nz * spec.radius * 0.7);
      _v2.set(nx * dvn, Math.min(2, impactSpeed * 0.12), nz * dvn);
      _v3.crossVectors(_v1, _v2).multiplyScalar(spec.spin / Math.max(0.35, spec.radius));
      // Deterministic per-prop variation so clusters fan out unevenly.
      _v3.y += Math.sin(p.seed * 3.7 + nowMs * 0.001) * impactSpeed * 0.06 * spec.spin;
      p.angVel.add(_v3);
      if (p.angVel.lengthSq() > 196) p.angVel.setLength(14);
      // Wake stack/cluster mates so piles topple together.
      for (const other of this.props) {
        if (other === p || other.awake) continue;
        const dx = other.pos.x - p.pos.x;
        const dz = other.pos.z - p.pos.z;
        const dy = other.pos.y - p.pos.y;
        if (dx * dx + dz * dz < 3.6 && Math.abs(dy) < 1.35) {
          this.wake(other);
          const scatter = Math.sin(other.seed * 7.7) * 0.65;
          const cs = Math.cos(scatter);
          const sn = Math.sin(scatter);
          other.vel.x += (nx * cs - nz * sn) * dvn * 0.45;
          other.vel.z += (nx * sn + nz * cs) * dvn * 0.45;
          if (dy > 0.3) {
            // Top of a stack pops up and tumbles off.
            other.vel.y = Math.max(other.vel.y, 1.2 + impactSpeed * 0.09);
            other.angVel.x += Math.sin(other.seed * 4.3) * impactSpeed * 0.12;
            other.angVel.z += Math.cos(other.seed * 6.1) * impactSpeed * 0.12;
          }
          other.angVel.y += Math.sin(other.seed * 5.1) * impactSpeed * 0.08;
        }
      }
    }
    if (!car.isSelf) return null;
    const strength = Math.max(0, closing);
    if (strength < 1.2 || nowMs - p.selfHitAt < 280) return null;
    p.selfHitAt = nowMs;
    if (nowMs - this.lastScrubAt < 220) return { kind: p.kind, strength };
    this.lastScrubAt = nowMs;
    const scrub = spec.scrub * clamp(strength / 16, 0.25, 1);
    // Yaw kick sign from which side of the nose made contact.
    const side = Math.cos(car.heading) * nz - Math.sin(car.heading) * nx;
    const yawKick = clamp(side * strength * 0.0016 * (spec.mass / 1.2), -0.035, 0.035);
    car.applyScrub?.(scrub, yawKick);
    void carSpeed;
    return { kind: p.kind, strength };
  }

  /** Prop-vs-prop: ellipsoid approximation, mass-weighted exchange.
      Stacked props (mostly-vertical contact) support each other. */
  private propProp(dt: number): void {
    const props = this.props;
    for (let i = 0; i < props.length; i++) {
      const a = props[i]!;
      if (!a.awake) continue;
      for (let j = 0; j < props.length; j++) {
        if (j === i) continue;
        const b = props[j]!;
        // Awake pairs are handled once, from the lower index.
        if (b.awake && j < i) continue;
        const dx = b.pos.x - a.pos.x;
        const dz = b.pos.z - a.pos.z;
        const dy = b.pos.y - a.pos.y;
        const rSum = Math.min(a.spec.radius, 1.1) + Math.min(b.spec.radius, 1.1);
        if (dx * dx + dz * dz > rSum * rSum) continue;
        const hSum = a.spec.restUp + b.spec.restUp;
        if (Math.abs(dy) > hSum) continue;
        const dh = Math.hypot(dx, dz);
        const e = (dh / rSum) ** 2 + (dy / hSum) ** 2;
        if (e >= 1) continue;
        if (Math.abs(dy) > dh * 1.1) {
          // Stacking contact: upper prop rests on the lower one.
          const upper = dy > 0 ? b : a;
          const lower = dy > 0 ? a : b;
          const targetY = lower.pos.y + hSum * 0.92;
          if (upper.pos.y < targetY) {
            upper.pos.y = targetY;
            upper.dirty = true;
            if (upper.vel.y < lower.vel.y) upper.vel.y = lower.vel.y;
            // Friction coupling: the top of the pile rides the bottom.
            const lowerSpeed = Math.hypot(lower.vel.x, lower.vel.z);
            const couple = Math.min(1, dt * 8) * 0.3 * Math.exp(-lowerSpeed * 0.18);
            upper.vel.x += (lower.vel.x - upper.vel.x) * couple;
            upper.vel.z += (lower.vel.z - upper.vel.z) * couple;
            this.wake(upper);
          }
          continue;
        }
        if (dh < 0.001) continue;
        const nx = dx / dh;
        const nz = dz / dh;
        const overlap = rSum - dh;
        const totalMass = a.spec.mass + b.spec.mass;
        const aShare = b.spec.mass / totalMass;
        const bShare = a.spec.mass / totalMass;
        a.pos.x -= nx * overlap * aShare * 0.8;
        a.pos.z -= nz * overlap * aShare * 0.8;
        b.pos.x += nx * overlap * bShare * 0.8;
        b.pos.z += nz * overlap * bShare * 0.8;
        a.dirty = true;
        b.dirty = true;
        const relVn = (b.vel.x - a.vel.x) * nx + (b.vel.z - a.vel.z) * nz;
        if (relVn < 0) {
          const impulse = (-relVn * 1.35 * 2) / totalMass;
          a.vel.x -= nx * impulse * b.spec.mass * 0.5;
          a.vel.z -= nz * impulse * b.spec.mass * 0.5;
          b.vel.x += nx * impulse * a.spec.mass * 0.5;
          b.vel.z += nz * impulse * a.spec.mass * 0.5;
          if (Math.abs(relVn) > 1.6) {
            this.wake(b);
            b.angVel.y += Math.sin(b.seed * 9.3) * Math.abs(relVn) * 0.22 * b.spec.spin;
            if (Math.abs(relVn) > 4 && b.kind === "cone") {
              b.vel.y = Math.max(b.vel.y, Math.abs(relVn) * 0.22);
            }
          }
        }
      }
    }
  }

  /** Sleeping props stacked on others wake when their support leaves. */
  private supportCheck(): void {
    for (const p of this.props) {
      if (p.awake) continue;
      const rest = this.restY(p);
      if (p.pos.y <= rest + 0.15) continue;
      const bottom = p.pos.y - p.spec.restUp;
      let supported = false;
      for (const other of this.props) {
        if (other === p) continue;
        const dx = other.pos.x - p.pos.x;
        const dz = other.pos.z - p.pos.z;
        const reach = (Math.min(p.spec.radius, 1.1) + Math.min(other.spec.radius, 1.1)) * 0.8;
        if (dx * dx + dz * dz > reach * reach) continue;
        const top = other.pos.y + other.spec.restUp;
        if (top > bottom - 0.3 && top < bottom + 0.4) {
          supported = true;
          break;
        }
      }
      if (!supported) this.wake(p);
    }
  }
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}
