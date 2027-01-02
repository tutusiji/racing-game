// Rapier WASM physics backend (DynamicRayCastVehicleController),
// tuned from the rapier-wasm-wu-li-yuan-xing prototype: suspension
// stiffness 30 / compression 0.85 / relaxation 0.9 / travel 0.5 /
// frictionSlip 2.2, engine force with speed-cap taper, brake impulse,
// downforce, jump impulse, dynamic props.
//
// Car-car contact is deliberately NOT solved here. AI / remote cars
// are kinematic bodies (their logical motion is authoritative), and a
// kinematic body is an infinite-mass wall: the self car absorbed the
// whole hit and bounced off while the other car never reacted. So
// collision groups keep other cars out of the chassis' contact set
// (they only shove props), and the engine's equal-mass impulse solver
// (Game.collide) resolves every car-car hit symmetrically, feeding
// the self car's share back through applySelfHit().
//
// The engine keeps its logical state (x/y/z/heading/velocity) as the
// interface for sync, HUD, progress and camera; this module owns the
// rigid bodies and writes the self car's state back each fixed step.
// Loading is dynamic and failure-tolerant: if the WASM module cannot
// load or initialise, loadRapierPhysics() resolves null and the game
// keeps its hand-written arcade physics untouched.
//
// Bundle note: @dimforge/rapier3d-compat embeds the WASM as base64,
// adding roughly 4.2MB raw (~1.5MB gzipped) to the client bundle.

import {
  EMBANKMENT_SHOULDER,
  GUARDRAIL_THICKNESS,
  OBSTACLES,
  ROAD_HALF_WIDTH,
  elevationAt,
  embankmentFlare,
  guardrailSegments,
  track,
  type MapId,
} from "./track";
import type { Prop, PropField, PropKind } from "./props";

type RapierModule = typeof import("@dimforge/rapier3d-compat");
type World = InstanceType<RapierModule["World"]>;
type RigidBody = ReturnType<World["createRigidBody"]>;
type VehicleController = ReturnType<World["createVehicleController"]>;

/** Chassis body origin height above the visual ground origin at rest.
    Measured headlessly with the current suspension tuning: placed at
    0.60 the body bounces up and settles at 0.626 — a visible settle
    hop on every grid placement. Placing at the equilibrium height
    makes startRace/parkAtGrid land exactly at rest: the car simply
    sits on the grid, no drop, no bounce. Only respawn() （复原）
    intentionally drops the car from above the road. */
export const CHASSIS_Y = 0.626;
const GRAVITY = -16;
const WHEEL_RADIUS = 0.46;

// Collision groups (membership in the high 16 bits, filter in the low
// 16). The chassis only touches ground and props; other cars only
// touch props; props touch everything. Car-car hits never reach the
// rigid-body solver — see the header note.
const GROUP_SELF = 0b0001;
const GROUP_OTHER = 0b0010;
const GROUP_PROP = 0b0100;
const GROUP_GROUND = 0b1000;
function groups(member: number, filter: number): number {
  return (member << 16) | filter;
}
const SELF_GROUPS = groups(GROUP_SELF, GROUP_GROUND | GROUP_PROP);
const OTHER_GROUPS = groups(GROUP_OTHER, GROUP_PROP);
const PROP_GROUPS = groups(
  GROUP_PROP,
  GROUP_SELF | GROUP_OTHER | GROUP_PROP | GROUP_GROUND,
);
const GROUND_GROUPS = groups(GROUP_GROUND, GROUP_SELF | GROUP_PROP);
// Wheel raycasts share the chassis' view of the world: ground and
// props are drivable surfaces, other cars are not (a wheel ray hitting
// a kinematic car would jack the suspension up mid-collision).
const WHEEL_RAY_GROUPS = SELF_GROUPS;

export interface RapierDriveInput {
  throttle: boolean;
  brake: boolean;
  boost: boolean;
  /** Shift / touch drift button held: arcade drift (see step()). */
  drift: boolean;
  /** +1 left, -1 right (game convention). */
  steer: number;
  jumpQueued: boolean;
  held: boolean;
  offTrack: boolean;
  /** Car tuning from carPhysics(). */
  topSpeed: number;
  boostSpeed: number;
  accel: number;
  boostAccel: number;
  handling: number;
}

export interface RapierSelfState {
  x: number;
  y: number;
  z: number;
  heading: number;
  velX: number;
  velZ: number;
  vy: number;
  forwardSpeed: number;
  grounded: boolean;
  wheelSpin: number;
  steerAngle: number;
  pitch: number;
  roll: number;
  flipped: boolean;
  /** Arcade drift currently engaged (drives tire marks + HUD). */
  drifting: boolean;
}

export interface RapierPropImpact {
  kind: PropKind;
  strength: number;
}

interface OtherCar {
  body: RigidBody;
  active: boolean;
}

export class RapierPhysics {
  private R: RapierModule;
  private world: World;
  private chassis: RigidBody;
  private vehicle: VehicleController;
  private groundBodies: RigidBody[] = [];
  private propBodies = new Map<Prop, RigidBody>();
  private propPrevSpeed = new Map<Prop, number>();
  private others = new Map<string, OtherCar>();
  private steerAngle = 0;
  private throttleSmooth = 0;
  private jumpCooldown = 0;
  private flipTimer = 0;
  private driftActive = false;
  private mapId: MapId = "classic";
  impacts: RapierPropImpact[] = [];

  private constructor(R: RapierModule) {
    this.R = R;
    this.world = new R.World({ x: 0, y: GRAVITY, z: 0 });
    this.world.timestep = 1 / 60;
    // Self chassis: local forward +x (game heading convention),
    // up +y, axle z. Collider centre dropped for a low centre of mass.
    this.chassis = this.world.createRigidBody(
      R.RigidBodyDesc.dynamic()
        .setTranslation(0, CHASSIS_Y + 0.25, 0)
        .setLinearDamping(0.05)
        .setAngularDamping(0.8)
        .setCcdEnabled(true),
    );
    // Chassis box bottom sits at -0.22 relative to the body origin.
    // It used to reach -0.48, which is exactly ground level once the
    // suspension compresses hard (cornering roll + downforce at
    // speed squeeze the 0.32 rest length to ~0.07, dropping the body
    // origin to ~0.48 above the road): the box bottom then scraped
    // the road trimesh, and on mountain bends — where the ribbon
    // facets twist with the grade — a facet edge caught the box and
    // killed the car's speed in one step. That was the "invisible
    // wall" mid-road. At -0.22 the bottom keeps ~0.19m clearance
    // even fully compressed, while still overlapping the guardrail
    // beam (top ~0.96 above the road) and every prop. Density is
    // raised to keep the chassis mass (and so engine/brake/downforce
    // tuning) unchanged after shrinking the box height.
    this.world.createCollider(
      R.ColliderDesc.cuboid(1.75, 0.26, 0.85)
        .setDensity(123)
        .setFriction(0.5)
        .setRestitution(0.12)
        .setCollisionGroups(SELF_GROUPS)
        .setTranslation(0, 0.04, 0),
      this.chassis,
    );
    this.vehicle = this.world.createVehicleController(this.chassis);
    this.vehicle.setIndexForwardAxis = 0;
    const wheelPos: Array<[number, number]> = [
      [1.35, 0.83],
      [1.35, -0.83],
      [-1.35, 0.83],
      [-1.35, -0.83],
    ];
    for (const [x, z] of wheelPos) {
      this.vehicle.addWheel(
        { x, y: 0.05, z },
        { x: 0, y: -1, z: 0 },
        { x: 0, y: 0, z: 1 },
        0.32,
        WHEEL_RADIUS,
      );
      const i = this.vehicle.numWheels() - 1;
      // Prototype tuning, stiffened/damped a touch for gravity -16
      // (the prototype ran -9.81) so the car settles without bouncing.
      this.vehicle.setWheelSuspensionStiffness(i, 38);
      this.vehicle.setWheelSuspensionCompression(i, 1.1);
      this.vehicle.setWheelSuspensionRelaxation(i, 1.15);
      this.vehicle.setWheelMaxSuspensionTravel(i, 0.5);
      this.vehicle.setWheelFrictionSlip(i, 2.0);
      this.vehicle.setWheelSideFrictionStiffness(i, 0.9);
    }
  }

  static async load(): Promise<RapierPhysics | null> {
    try {
      const R = await Promise.race([
        import("@dimforge/rapier3d-compat"),
        new Promise<never>((_, reject) =>
          setTimeout(() => reject(new Error("rapier load timeout")), 8000),
        ),
      ]);
      await R.init();
      return new RapierPhysics(R);
    } catch (err) {
      console.warn("Rapier physics unavailable, keeping arcade physics", err);
      return null;
    }
  }

  /** Rebuild ground colliders for a map: flat grass plane plus the
      road ribbon as a trimesh (mountain embankment included, skirts
      flared to the grass so wheels never fall through the edge). */
  setMap(map: MapId): void {
    this.mapId = map;
    const R = this.R;
    for (const body of this.groundBodies) this.world.removeRigidBody(body);
    this.groundBodies = [];
    const grass = this.world.createRigidBody(
      R.RigidBodyDesc.fixed().setTranslation(0, -0.5, 0),
    );
    this.world.createCollider(
      R.ColliderDesc.cuboid(320, 0.5, 320)
        .setFriction(1.0)
        .setCollisionGroups(GROUND_GROUPS),
      grass,
    );
    this.groundBodies.push(grass);

    const samples = track.samples;
    // One row per track sample (~1m), matching the visual ribbon so
    // tight switchbacks and steep grades line up with what is drawn.
    const rows = samples.map((_, i) => i);
    // Cross-section matching the visual embankment exactly: flat at
    // road height across the road and shoulder, then the skirt
    // flaring out as it drops below the grass plane. The old section
    // (flat to |lateral| 8, slope to |lateral| 15) reached past the
    // centre of curvature on every tight bend, folding the slope
    // triangles back across the road as an invisible wall; the
    // flare is now clamped per-sample on the inside of a bend
    // (embankmentFlare) so the section can never fold.
    const top = ROAD_HALF_WIDTH + EMBANKMENT_SHOULDER;
    const perRow = 4;
    const verts = new Float32Array(rows.length * perRow * 3);
    rows.forEach((si, r) => {
      const sm = samples[si]!;
      const elev = elevationAt(sm.s, map) + 0.01;
      const stations: Array<[number, number]> = [
        [-(top + embankmentFlare(sm, -1)), -0.6],
        [-top, elev],
        [top, elev],
        [top + embankmentFlare(sm, 1), -0.6],
      ];
      stations.forEach(([lateral, y], k) => {
        verts.set(
          [sm.x + sm.nx * lateral, y, sm.z + sm.nz * lateral],
          (r * perRow + k) * 3,
        );
      });
    });
    const indices: number[] = [];
    for (let r = 0; r < rows.length; r++) {
      const a = r * perRow;
      const b = ((r + 1) % rows.length) * perRow;
      for (let k = 0; k < perRow - 1; k++) {
        // Stations run right-to-left (-lateral to +lateral), so this
        // winding faces up like the visual road ribbon.
        indices.push(a + k, a + k + 1, b + k, b + k, a + k + 1, b + k + 1);
      }
    }
    const road = this.world.createRigidBody(R.RigidBodyDesc.fixed());
    this.world.createCollider(
      R.ColliderDesc.trimesh(verts, new Uint32Array(indices))
        .setFriction(1.0)
        .setCollisionGroups(GROUND_GROUPS),
      road,
    );
    this.groundBodies.push(road);

    if (map === "obstacle") {
      // Fixed ramp wedges: rotated cuboids the wheels ride up and
      // launch off, matching the visual wedge (4.8 long, 1.15 high).
      for (const o of OBSTACLES) {
        if (o.kind !== "ramp") continue;
        const sm = track.at(o.s);
        const cx = sm.x + sm.nx * o.lateral;
        const cz = sm.z + sm.nz * o.lateral;
        const alpha = Math.atan2(1.15, 4.8);
        // Yaw to track heading, then pitch the slab up along travel.
        const yaw = -sm.heading;
        const q = quatMul(
          { x: 0, y: Math.sin(yaw / 2), z: 0, w: Math.cos(yaw / 2) },
          { x: 0, y: 0, z: Math.sin(alpha / 2), w: Math.cos(alpha / 2) },
        );
        const body = this.world.createRigidBody(
          R.RigidBodyDesc.fixed()
            .setTranslation(
              cx + sm.tx * 0.1,
              1.15 / 2 - 0.28,
              cz + sm.tz * 0.1,
            )
            .setRotation(q),
        );
        this.world.createCollider(
          R.ColliderDesc.cuboid(2.55, 0.3, 1.8)
            .setFriction(1.0)
            .setCollisionGroups(GROUND_GROUPS),
          body,
        );
        this.groundBodies.push(body);
      }
    }

    // Guardrail colliders: one fixed cuboid per shared segment
    // (track.ts), pitched with the grade exactly like the visual
    // beams. GROUND groups, so the self chassis and knockable props
    // hit them while kinematic AI/remote cars pass through (their
    // own clients keep them on the road). The collider top sits a
    // little above the upper beam so a hopping car cannot slip over
    // the rail and off the mountain embankment; restitution stays
    // low — a scrape and a scrub, not a pinball bounce. Chassis CCD
    // keeps a 40m/s car from tunnelling the thin beam between steps.
    for (const seg of guardrailSegments(map)) {
      const dx = seg.bx - seg.ax;
      const dz = seg.bz - seg.az;
      const dy = seg.by - seg.ay;
      const horiz = Math.hypot(dx, dz);
      const len = Math.hypot(horiz, dy);
      const yaw = -Math.atan2(dz, dx);
      const pitch = Math.atan2(dy, horiz);
      const q = quatMul(
        { x: 0, y: Math.sin(yaw / 2), z: 0, w: Math.cos(yaw / 2) },
        { x: 0, y: 0, z: Math.sin(pitch / 2), w: Math.cos(pitch / 2) },
      );
      const body = this.world.createRigidBody(
        R.RigidBodyDesc.fixed()
          .setTranslation(
            (seg.ax + seg.bx) / 2,
            (seg.ay + seg.by) / 2 + 0.48,
            (seg.az + seg.bz) / 2,
          )
          .setRotation(q),
      );
      this.world.createCollider(
        R.ColliderDesc.cuboid(len / 2 + 0.05, 0.48, GUARDRAIL_THICKNESS / 2)
          .setFriction(0.35)
          .setRestitution(0.18)
          .setCollisionGroups(GROUND_GROUPS),
        body,
      );
      this.groundBodies.push(body);
    }
  }

  /** (Re)create dynamic bodies for the obstacle props and park them
      at their homes. Called on map switch and every prop reset. */
  syncProps(field: PropField): void {
    const R = this.R;
    for (const body of this.propBodies.values()) {
      this.world.removeRigidBody(body);
    }
    this.propBodies.clear();
    this.propPrevSpeed.clear();
    if (this.mapId !== "obstacle") return;
    for (const prop of field.props) {
      const spec = prop.spec;
      const body = this.world.createRigidBody(
        R.RigidBodyDesc.dynamic()
          .setTranslation(prop.homePos.x, prop.homePos.y, prop.homePos.z)
          .setRotation({
            x: prop.homeQuat.x,
            y: prop.homeQuat.y,
            z: prop.homeQuat.z,
            w: prop.homeQuat.w,
          })
          .setLinearDamping(0.08)
          .setAngularDamping(0.35)
          .setCanSleep(true),
      );
      const desc = propColliderDesc(R, prop.kind);
      desc
        .setDensity(Math.max(8, spec.mass * 55))
        .setFriction(0.85)
        .setRestitution(spec.restitution)
        .setCollisionGroups(PROP_GROUPS);
      this.world.createCollider(desc, body);
      this.propBodies.set(prop, body);
      this.propPrevSpeed.set(prop, 0);
    }
  }

  /** Teleport the self chassis to a logical state (grid, respawn). */
  placeSelf(x: number, y: number, z: number, heading: number): void {
    const yaw = -heading;
    this.chassis.setTranslation({ x, y: y + CHASSIS_Y, z }, true);
    this.chassis.setRotation(
      { x: 0, y: Math.sin(yaw / 2), z: 0, w: Math.cos(yaw / 2) },
      true,
    );
    this.chassis.setLinvel({ x: 0, y: 0, z: 0 }, true);
    this.chassis.setAngvel({ x: 0, y: 0, z: 0 }, true);
    this.steerAngle = 0;
    this.throttleSmooth = 0;
    this.flipTimer = 0;
    this.driftActive = false;
    this.chassis.wakeUp();
  }

  /** Kinematic body for an AI / remote car. It only shoves obstacle
      props (collision groups keep it out of the chassis' contact
      set); car-car hits are the engine's equal-mass solver, so this
      body can never act as an infinite-mass wall against the player. */
  syncOther(
    id: string,
    x: number,
    y: number,
    z: number,
    heading: number,
    active: boolean,
  ): void {
    let other = this.others.get(id);
    if (!other) {
      if (!active) return;
      const R = this.R;
      const body = this.world.createRigidBody(
        R.RigidBodyDesc.kinematicPositionBased().setTranslation(
          x,
          y + CHASSIS_Y,
          z,
        ),
      );
      this.world.createCollider(
        R.ColliderDesc.cuboid(1.8, 0.42, 0.92)
          .setFriction(0.6)
          .setRestitution(0.25)
          .setCollisionGroups(OTHER_GROUPS)
          .setTranslation(0, -0.1, 0),
        body,
      );
      other = { body, active: true };
      this.others.set(id, other);
    }
    if (active !== other.active) {
      other.active = active;
      other.body.setEnabled(active);
    }
    if (!active) return;
    const yaw = -heading;
    other.body.setNextKinematicTranslation({ x, y: y + CHASSIS_Y, z });
    other.body.setNextKinematicRotation({
      x: 0,
      y: Math.sin(yaw / 2),
      z: 0,
      w: Math.cos(yaw / 2),
    });
  }

  /** Feed the self car's share of a car-car hit (from the engine's
      equal-mass solver) into the chassis: a horizontal velocity
      change, a positional separation nudge, and a yaw-rate kick in
      game heading terms (heading grows opposite rotation.y, hence
      the sign flip). Vertical velocity is untouched so a hit never
      launches or grounds the car. */
  applySelfHit(
    dvx: number,
    dvz: number,
    moveX: number,
    moveZ: number,
    yawRate: number,
  ): void {
    if (dvx !== 0 || dvz !== 0) {
      const v = this.chassis.linvel();
      this.chassis.setLinvel({ x: v.x + dvx, y: v.y, z: v.z + dvz }, true);
    }
    if (moveX !== 0 || moveZ !== 0) {
      const t = this.chassis.translation();
      this.chassis.setTranslation(
        { x: t.x + moveX, y: t.y, z: t.z + moveZ },
        true,
      );
    }
    if (yawRate !== 0) {
      const w = this.chassis.angvel();
      this.chassis.setAngvel({ x: w.x, y: w.y - yawRate, z: w.z }, true);
    }
    this.chassis.wakeUp();
  }

  /** One fixed physics step. Returns the self car's logical state. */
  step(dt: number, input: RapierDriveInput, field: PropField): RapierSelfState {
    const vehicle = this.vehicle;
    const speed = vehicle.currentVehicleSpeed();
    const absSpeed = Math.abs(speed);

    // Arcade drift （跑跑卡丁车 style): Shift + steering at speed breaks
    // the rear loose; releasing Shift, slowing down or leaving the
    // ground ends it. Pure friction cuts in the raycast vehicle spin
    // the car or slide it straight (measured headlessly), so drift
    // combines three parts, tuned in the same headless rig: rear
    // grip cut, a yaw-rate servo toward the steered rate, and a
    // velocity-direction assist that rotates the velocity vector
    // toward heading + ~26° of slip at a capped rate. Result: the
    // tail steps out, the car tracks around the corner sideways,
    // and releasing Shift straightens it without a snap-spin.
    if (input.drift && input.steer !== 0 && absSpeed > 9 && this.grounded()) {
      this.driftActive = true;
    }
    if (!input.drift || absSpeed < 6 || !this.grounded() || input.held) {
      this.driftActive = false;
    }
    const drifting = this.driftActive;

    // Steering: smooth toward the target, less lock at speed
    // (prototype curve), handling perf widens the lock a little.
    const maxSteer =
      (0.4 + input.handling * 0.022) * (1 - Math.min(absSpeed / 48, 0.55));
    const targetSteer = input.held ? 0 : input.steer * maxSteer;
    const rate = (Math.abs(targetSteer) > Math.abs(this.steerAngle) ? 3.4 : 4.6) * dt;
    this.steerAngle += clamp(targetSteer - this.steerAngle, -rate, rate);
    vehicle.setWheelSteering(0, this.steerAngle);
    vehicle.setWheelSteering(1, this.steerAngle);

    // Throttle smoothing like the prototype.
    const throttleTarget = input.held ? 0 : input.throttle ? 1 : input.brake ? -1 : 0;
    const tRate = 6 * dt;
    this.throttleSmooth += clamp(
      throttleTarget - this.throttleSmooth,
      -tRate,
      tRate,
    );

    const mass = this.chassis.mass();
    let engine = 0;
    let brake = 0;
    if (input.held) {
      brake = 110;
    } else if (this.throttleSmooth > 0.02) {
      const cap = input.boost ? input.boostSpeed : input.topSpeed;
      const taper = clamp((cap - speed) / 8, 0, 1);
      const accel = input.boost ? input.boostAccel : input.accel;
      engine = (this.throttleSmooth * mass * accel * taper) / 4;
    } else if (this.throttleSmooth < -0.02) {
      if (speed > 1.2) {
        brake = 95 * Math.min(1, -this.throttleSmooth + 0.3);
      } else {
        const taper = clamp((speed + 11) / 5, 0, 1);
        engine = (this.throttleSmooth * mass * 11 * taper) / 4;
      }
    }
    const slip = input.offTrack ? 1.15 : 2.0;
    for (let i = 0; i < 4; i++) {
      vehicle.setWheelEngineForce(i, engine);
      vehicle.setWheelBrake(i, brake);
      const rear = i >= 2;
      vehicle.setWheelFrictionSlip(
        i,
        drifting ? (rear ? 1.1 : 1.8) : slip,
      );
      vehicle.setWheelSideFrictionStiffness(
        i,
        drifting && rear ? 0.55 : 0.9,
      );
    }

    // Jump impulse (prototype m*5.4 at g=9.81; scaled for g=16 and
    // the arcade game's 7.6 m/s launch).
    this.jumpCooldown -= dt;
    if (input.jumpQueued && this.jumpCooldown <= 0 && this.grounded()) {
      this.chassis.applyImpulse({ x: 0, y: mass * 7.4, z: 0 }, true);
      this.jumpCooldown = 0.6;
    }

    // Downforce keeps the car planted at speed (prototype 0.005).
    if (absSpeed > 6 && this.grounded()) {
      const df = mass * 0.005 * absSpeed * absSpeed * dt;
      this.chassis.applyImpulse({ x: 0, y: -df, z: 0 }, true);
    }

    if (drifting) {
      const r = this.chassis.rotation();
      const fwd = rotateVec(r, 1, 0, 0);
      const heading = Math.atan2(fwd.z, fwd.x);
      // Yaw-rate servo: steer left (+1) turns heading down, i.e.
      // angvel.y positive (heading = -rotation.y in this convention).
      const targetYaw =
        input.steer * clamp(absSpeed * 0.045, 0.6, 1.25);
      const w = this.chassis.angvel();
      this.chassis.setAngvel(
        { x: w.x, y: w.y + (targetYaw - w.y) * 0.16, z: w.z },
        true,
      );
      // Velocity-direction assist toward heading + slip angle, with
      // a light speed scrub so long drifts cost pace like the
      // arcade originals.
      const v = this.chassis.linvel();
      const sp = Math.hypot(v.x, v.z);
      if (sp > 3) {
        let velAng = Math.atan2(v.z, v.x);
        const desired = heading + 0.45 * input.steer;
        let diff = desired - velAng;
        while (diff > Math.PI) diff -= 2 * Math.PI;
        while (diff < -Math.PI) diff += 2 * Math.PI;
        velAng += clamp(diff, -1.8 * dt, 1.8 * dt);
        const nsp = sp * Math.exp(-0.08 * dt);
        this.chassis.setLinvel(
          { x: Math.cos(velAng) * nsp, y: v.y, z: Math.sin(velAng) * nsp },
          true,
        );
      }
    }

    vehicle.updateVehicle(dt, undefined, WHEEL_RAY_GROUPS);
    this.world.step();
    this.syncPropTransforms(field);
    return this.readSelf(dt);
  }

  private grounded(): boolean {
    for (let i = 0; i < 4; i++) {
      if (this.vehicle.wheelIsInContact(i)) return true;
    }
    return false;
  }

  private syncPropTransforms(field: PropField): void {
    if (this.propBodies.size === 0) return;
    const self = this.chassis.translation();
    for (const prop of field.props) {
      const body = this.propBodies.get(prop);
      if (!body) continue;
      const t = body.translation();
      const r = body.rotation();
      const moved =
        Math.abs(t.x - prop.pos.x) > 0.001 ||
        Math.abs(t.y - prop.pos.y) > 0.001 ||
        Math.abs(t.z - prop.pos.z) > 0.001;
      if (moved) {
        prop.pos.set(t.x, t.y, t.z);
        prop.quat.set(r.x, r.y, r.z, r.w);
        prop.dirty = true;
        prop.awake = !body.isSleeping();
      }
      // Impact reporting for toast/thud: a prop near the self car
      // suddenly gaining speed was just hit.
      const v = body.linvel();
      const sp = Math.hypot(v.x, v.y, v.z);
      const prev = this.propPrevSpeed.get(prop) ?? 0;
      this.propPrevSpeed.set(prop, sp);
      if (sp - prev > 5 && Math.hypot(t.x - self.x, t.z - self.z) < 4.5) {
        this.impacts.push({ kind: prop.kind, strength: sp - prev + 4 });
      }
    }
  }

  private readSelf(dt: number): RapierSelfState {
    const t = this.chassis.translation();
    const r = this.chassis.rotation();
    const v = this.chassis.linvel();
    // Forward (+x local) and right (+z local) in world space.
    const fwd = rotateVec(r, 1, 0, 0);
    const right = rotateVec(r, 0, 0, 1);
    const up = rotateVec(r, 0, 1, 0);
    const heading = Math.atan2(fwd.z, fwd.x);
    const flipped = up.y < 0.25;
    if (flipped && Math.hypot(v.x, v.z) < 3) {
      this.flipTimer += dt;
      if (this.flipTimer > 1.1) {
        // Auto-right a beached car instead of stranding the player.
        this.placeSelf(t.x, t.y - CHASSIS_Y + 0.6, t.z, heading);
        this.flipTimer = 0;
      }
    } else {
      this.flipTimer = 0;
    }
    return {
      x: t.x,
      y: t.y - CHASSIS_Y,
      z: t.z,
      heading,
      velX: v.x,
      velZ: v.z,
      vy: v.y,
      forwardSpeed: this.vehicle.currentVehicleSpeed(),
      grounded: this.grounded(),
      wheelSpin: this.vehicle.wheelRotation(0) ?? 0,
      steerAngle: this.steerAngle,
      pitch: Math.asin(clamp(fwd.y, -1, 1)),
      roll: Math.asin(clamp(right.y, -1, 1)),
      flipped,
      drifting: this.driftActive,
    };
  }

  /** Drop a departed remote car's kinematic body. Without this every
      leave/reconnect (new player id each time) left an enabled ghost
      body at the car's last spot, accumulating for the whole session. */
  removeOther(id: string): void {
    const other = this.others.get(id);
    if (!other) return;
    this.others.delete(id);
    this.world.removeRigidBody(other.body);
  }

  dispose(): void {
    this.world.free();
  }
}

function propColliderDesc(R: RapierModule, kind: PropKind) {
  switch (kind) {
    case "cone":
      return R.ColliderDesc.cone(0.36, 0.3);
    case "tire":
      return R.ColliderDesc.cylinder(0.3, 0.72);
    case "crate":
      return R.ColliderDesc.cuboid(0.46, 0.46, 0.46);
    case "barrel":
      return R.ColliderDesc.cylinder(0.55, 0.46);
    case "barrier":
      return R.ColliderDesc.cuboid(0.24, 0.48, 1.7);
  }
}

interface Quat {
  x: number;
  y: number;
  z: number;
  w: number;
}

function quatMul(a: Quat, b: Quat): Quat {
  return {
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  };
}

function rotateVec(q: Quat, x: number, y: number, z: number) {
  const ix = q.w * x + q.y * z - q.z * y;
  const iy = q.w * y + q.z * x - q.x * z;
  const iz = q.w * z + q.x * y - q.y * x;
  const iw = -q.x * x - q.y * y - q.z * z;
  return {
    x: ix * q.w + iw * -q.x + iy * -q.z - iz * -q.y,
    y: iy * q.w + iw * -q.y + iz * -q.x - ix * -q.z,
    z: iz * q.w + iw * -q.z + ix * -q.y - iy * -q.x,
  };
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}
