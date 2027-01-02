// Low-poly world building, Bruno-Simon style: flat palette colors, no PBR,
// every repeated prop is one InstancedMesh, grass wind runs in the vertex
// shader, fog hides the edge of the world. The whole static scene is
// roughly three dozen draw calls. Shadows: soft blob discs on the 流畅
// quality tier, a follow-the-player shadow map on 均衡/精致 (the engine
// toggles via World.setShadowMap).

import * as THREE from "three";
import { MeshLambertNodeMaterial } from "three/webgpu";
import { float, instanceIndex, positionLocal, sin, time, vec3 } from "three/tsl";
import { mergeGeometries, mergeVertices } from "three/addons/utils/BufferGeometryUtils.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import {
  EMBANKMENT_SHOULDER,
  GUARDRAIL_THICKNESS,
  OBSTACLES,
  PALETTE,
  ROAD_HALF_WIDTH,
  elevationAt,
  embankmentFlare,
  groundHeightAt,
  guardrailSegments,
  mulberry32,
  slopeAt,
  track,
  type MapId,
} from "./track";
import { CARS, carById, resolveCarId, type CarId } from "./cars";
import { evictCachedModel, loadModelBytes } from "./modelCache";
import type { Prop, PropField, PropKind } from "./props";

function lambert(color: number, flat = true): THREE.MeshLambertMaterial {
  return new THREE.MeshLambertMaterial({ color, flatShading: flat });
}

/** Max texture anisotropy of the live renderer, set by the engine before
    the scene is built. Slanted road/ground textures shimmer badly at the
    old fixed value of 4; flagship GPUs report 16. */
let maxAnisotropy = 8;
export function setMaxAnisotropy(n: number): void {
  maxAnisotropy = Math.max(1, n);
}

/** Soft radial-gradient blob shadow texture, shared by cars and trees.
    A hard-edged circle reads as a jagged polygon at glancing angles; the
    gradient fades to nothing, so there is no silhouette to alias. */
let blobShadowTex: THREE.CanvasTexture | null = null;
function blobShadowTexture(): THREE.CanvasTexture {
  if (blobShadowTex) return blobShadowTex;
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 128;
  const g = canvas.getContext("2d")!;
  const grad = g.createRadialGradient(64, 64, 6, 64, 64, 64);
  grad.addColorStop(0, "rgba(24,44,18,0.62)");
  grad.addColorStop(0.55, "rgba(24,44,18,0.42)");
  grad.addColorStop(0.85, "rgba(24,44,18,0.14)");
  grad.addColorStop(1, "rgba(24,44,18,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 128, 128);
  blobShadowTex = new THREE.CanvasTexture(canvas);
  return blobShadowTex;
}

/** mergeGeometries needs uniform indexing; extrudes are non-indexed, boxes are not. */
function mergeParts(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const normalized = parts.map((g) => (g.index ? g.toNonIndexed() : g));
  const merged = mergeGeometries(normalized);
  if (!merged) throw new Error("geometry merge failed");
  return merged;
}

export interface World {
  update: (timeSec: number) => void;
  /** Toggle the sun shadow map (均衡 1024 / 精致 2048, off on 流畅).
      Tree blob shadows hide while real shadows are on. */
  setShadowMap: (enabled: boolean, mapSize: number) => void;
  /** Keep the shadow camera centred on the player, snapped to a coarse
      grid so shadow edges don't swim as the car moves. */
  followShadow: (x: number, z: number) => void;
  /** Remove the whole world group and free its GPU resources (map switch). */
  dispose: () => void;
}

export function buildWorld(
  scene: THREE.Scene,
  map: MapId = "classic",
  props?: PropField,
): World {
  // Dynamic knockable props (obstacle map): one InstancedMesh per kind,
  // matrices synced from the physics field for dirty props only.
  const propMeshes: Array<{ mesh: THREE.InstancedMesh; list: Prop[] }> = [];
  const propMatrix = new THREE.Matrix4();
  const propScale = new THREE.Vector3(1, 1, 1);
  const root = new THREE.Group();
  scene.add(root);
  const rng = mulberry32(20261231);
  const sky = map === "mountain" ? 0xa8d4ee : PALETTE.sky;
  scene.background = new THREE.Color(sky);
  scene.fog = new THREE.Fog(sky, 150, 440);

  root.add(new THREE.HemisphereLight(0xeaf6ff, 0x6aa84f, 1.05));
  const sun = new THREE.DirectionalLight(0xfff2d8, 1.9);
  sun.position.set(60, 90, 30);
  // Shadow map follows the player (see followShadow): an 84m ortho box
  // keeps texels small enough that PCF-soft edges stay smooth.
  sun.castShadow = false;
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.camera.left = -42;
  sun.shadow.camera.right = 42;
  sun.shadow.camera.top = 42;
  sun.shadow.camera.bottom = -42;
  sun.shadow.camera.near = 20;
  sun.shadow.camera.far = 260;
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.55;
  sun.shadow.radius = 3;
  root.add(sun);
  root.add(sun.target);
  const fill = new THREE.DirectionalLight(0xd8ecff, 0.55);
  fill.position.set(-50, 35, -60);
  root.add(fill);

  // ---- ground -------------------------------------------------------------
  const ground = new THREE.Mesh(
    new THREE.CircleGeometry(470, 72).rotateX(-Math.PI / 2),
    lambert(PALETTE.grass, false),
  );
  ground.receiveShadow = true;
  ground.userData.noCast = true;
  root.add(ground);

  // ---- road ribbon + edges -------------------------------------------------
  const roadColor = map === "mountain" ? 0x7e8288 : PALETTE.dirt;
  root.add(ribbon(0, ROAD_HALF_WIDTH * 2, roadColor, 0.02, map));
  root.add(ribbon(ROAD_HALF_WIDTH - 0.35, 0.7, PALETTE.cream, 0.035, map));
  root.add(ribbon(-ROAD_HALF_WIDTH + 0.35, 0.7, PALETTE.cream, 0.035, map));
  if (map === "mountain") {
    // Embankment: flat grass shoulder past the road edge, then skirts
    // down to the grass plane so the elevated road never floats with
    // a visible gap underneath. Same cross-section as the Rapier
    // road collider, so the visible wall is the wall wheels hit.
    const shoulderAt = ROAD_HALF_WIDTH + EMBANKMENT_SHOULDER / 2;
    root.add(ribbon(shoulderAt, EMBANKMENT_SHOULDER, 0x6d9e4a, 0.018, map));
    root.add(ribbon(-shoulderAt, EMBANKMENT_SHOULDER, 0x6d9e4a, 0.018, map));
    const skirtAt = ROAD_HALF_WIDTH + EMBANKMENT_SHOULDER;
    root.add(skirt(skirtAt, 0x6d9e4a, map));
    root.add(skirt(-skirtAt, 0x6d9e4a, map));
  }

  // Center dashes.
  {
    const dashGeo = new THREE.PlaneGeometry(2.2, 0.45).rotateX(-Math.PI / 2);
    const count = Math.floor(track.length / 7);
    const dashes = new THREE.InstancedMesh(dashGeo, lambert(PALETTE.cream, false), count);
    const dummy = new THREE.Object3D();
    for (let i = 0; i < count; i++) {
      const sm = track.at(i * 7);
      dummy.position.set(sm.x, elevationAt(i * 7, map) + 0.04, sm.z);
      dummy.rotation.order = "YZX";
      dummy.rotation.set(0, -sm.heading, Math.atan(slopeAt(i * 7, map)));
      dummy.updateMatrix();
      dashes.setMatrixAt(i, dummy.matrix);
    }
    dashes.receiveShadow = true;
    dashes.userData.noCast = true;
    root.add(dashes);
  }

  // ---- start line + gantry --------------------------------------------------
  {
    const start = track.at(0);
    const checker = new THREE.Mesh(
      new THREE.PlaneGeometry(2.4, ROAD_HALF_WIDTH * 2).rotateX(-Math.PI / 2),
      new THREE.MeshLambertMaterial({ map: checkerTexture() }),
    );
    checker.position.set(start.x, 0.045, start.z);
    checker.rotation.y = -start.heading;
    checker.receiveShadow = true;
    checker.userData.noCast = true;
    root.add(checker);

    const gantry = new THREE.Group();
    const postGeo = new THREE.CylinderGeometry(0.32, 0.4, 6.4, 7);
    for (const side of [-1, 1]) {
      const post = new THREE.Mesh(postGeo, lambert(PALETTE.woodDark));
      post.position.set(0, 3.2, side * (ROAD_HALF_WIDTH + 1.1));
      gantry.add(post);
    }
    const bannerTex = bannerTexture("起跑线 START");
    const bannerSide = lambert(0x14202b, false);
    // BoxGeometry UVs already read correctly from outside on both ±x
    // faces, so the same texture serves the approach side (-x, seen
    // before the line) and the far side (+x) with no mirroring.
    const banner = new THREE.Mesh(
      new THREE.BoxGeometry(0.5, 1.5, (ROAD_HALF_WIDTH + 1.1) * 2),
      [
        new THREE.MeshLambertMaterial({ map: bannerTex }),
        new THREE.MeshLambertMaterial({ map: bannerTex }),
        bannerSide,
        bannerSide,
        bannerSide,
        bannerSide,
      ],
    );
    banner.position.y = 6.2;
    gantry.add(banner);
    gantry.position.set(start.x, 0, start.z);
    gantry.rotation.y = -start.heading;
    root.add(gantry);
  }

  // ---- checkpoint arches -----------------------------------------------------
  const archColors = [PALETTE.signal, 0x2c7be8, 0xe84fd8];
  for (let k = 1; k <= 3; k++) {
    const sm = track.at((track.length / 4) * k);
    const arch = new THREE.Group();
    const postGeo = new THREE.CylinderGeometry(0.22, 0.28, 5.2, 7);
    for (const side of [-1, 1]) {
      const post = new THREE.Mesh(postGeo, lambert(archColors[k - 1]!));
      post.position.set(0, 2.6, side * (ROAD_HALF_WIDTH + 0.9));
      arch.add(post);
      const flag = new THREE.Mesh(
        new THREE.ConeGeometry(0.55, 1.5, 4),
        lambert(archColors[k - 1]!),
      );
      flag.rotation.z = Math.PI / 2;
      flag.position.set(0.8, 5.0, side * (ROAD_HALF_WIDTH + 0.9));
      arch.add(flag);
    }
    const bar = new THREE.Mesh(
      new THREE.BoxGeometry(0.35, 0.5, (ROAD_HALF_WIDTH + 0.9) * 2),
      lambert(PALETTE.cream),
    );
    bar.position.y = 5.2;
    arch.add(bar);
    arch.position.set(sm.x, elevationAt(sm.s, map), sm.z);
    arch.rotation.y = -sm.heading;
    root.add(arch);
  }

  // ---- guardrails -------------------------------------------------------------
  // Red/cream beams on steel posts, built from the shared segment list
  // (track.ts) so the visual rail, the Rapier colliders and the arcade
  // clamp are the same geometry: mountain both sides full lap, flat
  // maps on the outside of corners. Beams pitch with the road grade;
  // posts stay vertical like real guardrail posts. Two beams (upper
  // red/cream alternating per segment, lower cream) read clearly at
  // speed against grass, dirt and the mountain embankment alike.
  {
    const segments = guardrailSegments(map);
    const beamGeo = new THREE.BoxGeometry(1, 0.3, GUARDRAIL_THICKNESS);
    const beams = new THREE.InstancedMesh(beamGeo, lambert(0xffffff), segments.length * 2);
    const postGeo = new THREE.BoxGeometry(0.16, 0.82, 0.16);
    const posts = new THREE.InstancedMesh(postGeo, lambert(0x5b6b76), segments.length);
    const dummy = new THREE.Object3D();
    const red = new THREE.Color(PALETTE.tireRed);
    const cream = new THREE.Color(PALETTE.cream);
    segments.forEach((seg, i) => {
      const dx = seg.bx - seg.ax;
      const dz = seg.bz - seg.az;
      const dy = seg.by - seg.ay;
      const horiz = Math.hypot(dx, dz);
      const len = Math.hypot(horiz, dy) + 0.08;
      const heading = Math.atan2(dz, dx);
      dummy.rotation.order = "YZX";
      for (let r = 0; r < 2; r++) {
        dummy.position.set(
          (seg.ax + seg.bx) / 2,
          (seg.ay + seg.by) / 2 + (r === 0 ? 0.64 : 0.32),
          (seg.az + seg.bz) / 2,
        );
        dummy.rotation.set(0, -heading, Math.atan2(dy, horiz));
        dummy.scale.set(len, 1, 1);
        dummy.updateMatrix();
        beams.setMatrixAt(i * 2 + r, dummy.matrix);
        beams.setColorAt(
          i * 2 + r,
          r === 0 ? (seg.index % 2 === 0 ? red : cream) : cream,
        );
      }
      dummy.position.set(seg.ax, seg.ay + 0.41, seg.az);
      dummy.rotation.set(0, -heading, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      posts.setMatrixAt(i, dummy.matrix);
    });
    beams.castShadow = true;
    beams.receiveShadow = true;
    posts.castShadow = true;
    posts.receiveShadow = true;
    root.add(beams, posts);
  }

  // ---- fences (outside of the loop, flat maps only) ----------------------------
  // Decorative wooden fence behind the guardrail. Skipped on the
  // mountain map, where it would stand on the embankment skirt and
  // fight the full-length guardrails for the same edge.
  if (map !== "mountain") {
    const spacing = 5.6;
    const count = Math.floor(track.length / spacing);
    const postGeo = new THREE.BoxGeometry(0.2, 1.05, 0.2);
    const posts = new THREE.InstancedMesh(postGeo, lambert(PALETTE.woodDark), count);
    const railGeo = new THREE.BoxGeometry(spacing + 0.15, 0.13, 0.09);
    const rails = new THREE.InstancedMesh(railGeo, lambert(PALETTE.wood), count * 3);
    const dummy = new THREE.Object3D();
    const offset = ROAD_HALF_WIDTH + 2.3;
    for (let i = 0; i < count; i++) {
      const sm = track.at(i * spacing);
      // Outside = away from loop centroid; the normal sign flips per side of
      // the kidney, so pick the side farther from the origin.
      const side = sm.x * sm.nx + sm.z * sm.nz >= 0 ? 1 : -1;
      const px = sm.x + sm.nx * offset * side;
      const pz = sm.z + sm.nz * offset * side;
      dummy.position.set(px, groundHeightAt(sm.s, offset * side, map) + 0.52, pz);
      dummy.rotation.set(0, -sm.heading, 0);
      dummy.updateMatrix();
      posts.setMatrixAt(i, dummy.matrix);
      const next = track.at((i + 1) * spacing);
      const nSide = next.x * next.nx + next.z * next.nz >= 0 ? 1 : -1;
      const mx = (px + next.x + next.nx * offset * nSide) / 2;
      const mz = (pz + next.z + next.nz * offset * nSide) / 2;
      for (let r = 0; r < 3; r++) {
        dummy.position.set(mx, groundHeightAt(sm.s, offset * side, map) + 0.32 + r * 0.3, mz);
        dummy.rotation.set(0, -sm.heading, 0);
        dummy.updateMatrix();
        rails.setMatrixAt(i * 3 + r, dummy.matrix);
      }
    }
    root.add(posts, rails);
  }

  // ---- tire stacks at corner apexes -------------------------------------------
  {
    const spots: Array<{ x: number; z: number; s: number }> = [];
    let lastIdx = -100;
    for (let i = 0; i < track.samples.length; i += 4) {
      const sm = track.samples[i]!;
      if (sm.curvature > 0.42 && i - lastIdx > 40) {
        const side = sm.x * sm.nx + sm.z * sm.nz >= 0 ? 1 : -1;
        const off = ROAD_HALF_WIDTH + 1.5;
        spots.push({ x: sm.x + sm.nx * off * side, z: sm.z + sm.nz * off * side, s: sm.s });
        lastIdx = i;
      }
    }
    const tireGeo = new THREE.TorusGeometry(0.58, 0.3, 10, 18).rotateX(Math.PI / 2);
    const tires = new THREE.InstancedMesh(tireGeo, lambert(0xffffff), spots.length * 3);
    const dummy = new THREE.Object3D();
    const red = new THREE.Color(PALETTE.tireRed);
    const cream = new THREE.Color(PALETTE.cream);
    spots.forEach((spot, i) => {
      for (let level = 0; level < 3; level++) {
        dummy.position.set(spot.x, groundHeightAt(spot.s, ROAD_HALF_WIDTH + 1.5, map) + 0.32 + level * 0.58, spot.z);
        dummy.rotation.set(0, rng() * Math.PI, 0);
        dummy.updateMatrix();
        tires.setMatrixAt(i * 3 + level, dummy.matrix);
        tires.setColorAt(i * 3 + level, level % 2 === 0 ? red : cream);
      }
    });
    root.add(tires);

    // Chevron direction signs on the outside of the same corners.
    const boardGeo = new THREE.BoxGeometry(0.12, 1.0, 1.9);
    const boards = new THREE.InstancedMesh(
      boardGeo,
      new THREE.MeshLambertMaterial({ map: chevronTexture() }),
      spots.length,
    );
    const poleGeo = new THREE.CylinderGeometry(0.09, 0.09, 1.4, 6);
    const poles = new THREE.InstancedMesh(poleGeo, lambert(PALETTE.woodDark), spots.length);
    spots.forEach((spot, i) => {
      const near = track.nearest(spot.x, spot.z, -1).sample;
      const out = Math.atan2(spot.z - near.z, spot.x - near.x);
      dummy.position.set(spot.x + Math.cos(out) * 1.6, groundHeightAt(spot.s, ROAD_HALF_WIDTH + 3, map) + 1.35, spot.z + Math.sin(out) * 1.6);
      dummy.rotation.set(0, -near.heading, 0);
      dummy.updateMatrix();
      boards.setMatrixAt(i, dummy.matrix);
      dummy.position.y = groundHeightAt(spot.s, ROAD_HALF_WIDTH + 3, map) + 0.7;
      dummy.updateMatrix();
      poles.setMatrixAt(i, dummy.matrix);
    });
    root.add(boards, poles);
  }

  // ---- grandstand + flags by the start straight ----------------------------------
  {
    const start = track.at(6);
    const side = start.x * start.nx + start.z * start.nz >= 0 ? 1 : -1;
    const gx = start.x + start.nx * (ROAD_HALF_WIDTH + 13) * side;
    const gz = start.z + start.nz * (ROAD_HALF_WIDTH + 13) * side;
    const stand = new THREE.Group();
    const stepParts: THREE.BufferGeometry[] = [];
    for (let row = 0; row < 5; row++) {
      const step = new THREE.BoxGeometry(16, 0.55, 1.15);
      step.translate(0, 0.6 + row * 0.85, row * 1.12);
      stepParts.push(paintGeo(step, row % 2 === 0 ? 0xe8e2d4 : 0xd8d0bc));
    }
    const backWall = new THREE.BoxGeometry(16, 5.6, 0.4);
    backWall.translate(0, 2.8, 5.6);
    stepParts.push(paintGeo(backWall, 0x2c7be8));
    const roof = new THREE.BoxGeometry(17, 0.28, 7.4);
    roof.applyMatrix4(new THREE.Matrix4().makeRotationX(0.16).setPosition(0, 6.1, 2.6));
    stepParts.push(paintGeo(roof, 0xe8452c));
    for (const px of [-7.6, -2.6, 2.6, 7.6]) {
      const post = new THREE.CylinderGeometry(0.14, 0.14, 6.2, 7);
      post.translate(px, 3.1, -0.6);
      stepParts.push(paintGeo(post, 0x8a9299));
    }
    stand.add(new THREE.Mesh(
      mergeParts(stepParts),
      new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true }),
    ));
    // Crowd: instanced colorful dots on the steps.
    const crowd = new THREE.InstancedMesh(
      new THREE.IcosahedronGeometry(0.3, 0),
      lambert(0xffffff),
      160,
    );
    const dummy = new THREE.Object3D();
    const crowdColors = [0xe8452c, 0xffc93c, 0x2c7be8, 0x37b24d, 0xe84fd8, 0xf5f1e6].map(
      (c) => new THREE.Color(c),
    );
    for (let i = 0; i < 160; i++) {
      const row = Math.floor(rng() * 5);
      dummy.position.set((rng() - 0.5) * 15, 1.25 + row * 0.85, row * 1.12);
      dummy.scale.setScalar(0.8 + rng() * 0.5);
      dummy.rotation.set(0, rng() * Math.PI, 0);
      dummy.updateMatrix();
      crowd.setMatrixAt(i, dummy.matrix);
      crowd.setColorAt(i, crowdColors[Math.floor(rng() * crowdColors.length)]!);
    }
    stand.add(crowd);
    stand.position.set(gx, 0, gz);
    stand.rotation.y = -start.heading + (side > 0 ? Math.PI : 0);
    root.add(stand);

    // Flag poles along both sides of the start straight.
    const flagCount = 14;
    const poles = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.07, 0.09, 5.4, 6),
      lambert(0xf5f1e6),
      flagCount,
    );
    const flagGeo = new THREE.ConeGeometry(0.55, 1.7, 4).rotateZ(-Math.PI / 2);
    flagGeo.scale(1, 0.45, 0.12);
    const flags = new THREE.InstancedMesh(flagGeo, lambert(0xffffff), flagCount);
    for (let i = 0; i < flagCount; i++) {
      const sm = track.at(-26 + Math.floor(i / 2) * 9);
      const fSide = i % 2 === 0 ? 1 : -1;
      const fx = sm.x + sm.nx * (ROAD_HALF_WIDTH + 3.4) * fSide;
      const fz = sm.z + sm.nz * (ROAD_HALF_WIDTH + 3.4) * fSide;
      dummy.position.set(fx, 2.7, fz);
      dummy.scale.setScalar(1);
      dummy.rotation.set(0, 0, 0);
      dummy.updateMatrix();
      poles.setMatrixAt(i, dummy.matrix);
      dummy.position.set(fx + Math.cos(sm.heading) * 0.85, 5.0, fz + Math.sin(sm.heading) * 0.85);
      dummy.rotation.set(0, -sm.heading, 0);
      dummy.updateMatrix();
      flags.setMatrixAt(i, dummy.matrix);
      flags.setColorAt(i, crowdColors[i % crowdColors.length]!);
    }
    root.add(poles, flags);
  }

  // ---- obstacle course: knockable props + ramps (obstacle map only) -------
  if (map === "obstacle") {
    // Ramps stay fixed furniture: wedge profile extruded across 3.6m.
    const dummy = new THREE.Object3D();
    const ramps = OBSTACLES.filter((o) => o.kind === "ramp");
    const wedge = new THREE.Shape();
    wedge.moveTo(-2.4, 0);
    wedge.lineTo(2.4, 0);
    wedge.lineTo(2.4, 1.15);
    wedge.closePath();
    const rampGeo = new THREE.ExtrudeGeometry(wedge, { depth: 3.6, bevelEnabled: false });
    rampGeo.translate(0, 0, -1.8);
    const rampMesh = new THREE.InstancedMesh(rampGeo, lambert(0xffc93c), ramps.length);
    ramps.forEach((o, i) => {
      const sm = track.at(o.s);
      dummy.position.set(sm.x + sm.nx * o.lateral, 0.02, sm.z + sm.nz * o.lateral);
      dummy.rotation.order = "YZX";
      dummy.rotation.set(0, -sm.heading, 0);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      rampMesh.setMatrixAt(i, dummy.matrix);
    });
    root.add(rampMesh);

    // Barriers / cones / tires / crates / barrels are dynamic rigid
    // bodies (see props.ts): one InstancedMesh per kind, matrices
    // synced from the physics field whenever a prop moves.
    if (props) {
      const kinds: PropKind[] = ["barrier", "cone", "tire", "crate", "barrel"];
      for (const kind of kinds) {
        const list = props.byKind(kind);
        if (list.length === 0) continue;
        const mesh = new THREE.InstancedMesh(
          propGeometry(kind),
          propMaterial(kind),
          list.length,
        );
        mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        mesh.frustumCulled = false; // instances scatter far from home
        const m = new THREE.Matrix4();
        const one = new THREE.Vector3(1, 1, 1);
        list.forEach((prop, i) => {
          m.compose(prop.pos, prop.quat, one);
          mesh.setMatrixAt(i, m);
          const tint = propTint(kind, prop.colorIdx);
          if (tint) mesh.setColorAt(i, tint);
          prop.dirty = false;
        });
        if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
        root.add(mesh);
        propMeshes.push({ mesh, list });
      }
    }
  }

  // ---- grass with GPU wind ------------------------------------------------------
  // TSL positionNode instead of onBeforeCompile GLSL: the WebGPU
  // renderer (both its WebGPU and WebGL2 backends) compiles node
  // materials and ignores onBeforeCompile, so the sway is expressed as
  // a node graph that runs identically on either backend. Phase comes
  // from the instance index (golden-angle hash) rather than world
  // position — per-blade shimmer instead of traveling waves, same
  // amplitude/frequency as the old shader.
  {
    const blade = new THREE.BufferGeometry();
    blade.setAttribute(
      "position",
      new THREE.Float32BufferAttribute([-0.1, 0, 0, 0.1, 0, 0, 0, 0.9, 0], 3),
    );
    blade.setAttribute(
      "normal",
      new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3),
    );
    const mat = new MeshLambertNodeMaterial({
      color: 0xffffff,
      side: THREE.DoubleSide,
    });
    const swayPhase = float(instanceIndex).mul(2.399963);
    const sway = sin(time.mul(2.2).add(swayPhase)).mul(positionLocal.y).mul(0.32);
    mat.positionNode = positionLocal.add(vec3(sway, 0, sway.mul(0.6)));
    const COUNT = 15000;
    const grass = new THREE.InstancedMesh(blade, mat, COUNT);
    const dummy = new THREE.Object3D();
    const cA = new THREE.Color(PALETTE.grassDark);
    const cB = new THREE.Color(0x9ede6a);
    const tmp = new THREE.Color();
    let placed = 0;
    let guard = 0;
    while (placed < COUNT && guard++ < COUNT * 6) {
      const r = Math.sqrt(rng()) * 305;
      const a = rng() * Math.PI * 2;
      const x = Math.cos(a) * r;
      const z = Math.sin(a) * r;
      if (track.coarseDist(x, z) < ROAD_HALF_WIDTH + 0.7) continue;
      dummy.position.set(x, 0, z);
      dummy.rotation.set(0, rng() * Math.PI, 0);
      const s = 0.75 + rng() * 0.9;
      dummy.scale.set(s, s * (0.8 + rng() * 0.7), s);
      dummy.updateMatrix();
      grass.setMatrixAt(placed, dummy.matrix);
      tmp.copy(cA).lerp(cB, rng());
      grass.setColorAt(placed, tmp);
      placed++;
    }
    grass.count = placed;
    grass.userData.noCast = true;
    root.add(grass);
  }

  // ---- trees, flowers, rocks -----------------------------------------------------
  const treeBlobs = scatterProps(root, rng, map);

  // ---- giant cartoon NPCs flanking the road ----
  const npcs = placeNpcs(root, rng, map);

  // ---- hills ring + clouds ---------------------------------------------------------
  {
    const hillGeo = new THREE.ConeGeometry(1, 1, 7);
    const hills = new THREE.InstancedMesh(hillGeo, lambert(0xffffff), 16);
    const dummy = new THREE.Object3D();
    const cA = new THREE.Color(PALETTE.hill);
    const cB = new THREE.Color(PALETTE.hillFar);
    for (let i = 0; i < 16; i++) {
      const a = (i / 16) * Math.PI * 2 + rng() * 0.25;
      const r = 355 + rng() * 65;
      const w = 72 + rng() * 56;
      const h = (34 + rng() * 30) * (map === "mountain" ? 1.7 : 1);
      dummy.position.set(Math.cos(a) * r, h / 2 - 1, Math.sin(a) * r);
      dummy.scale.set(w, h, w);
      dummy.rotation.set(0, rng() * Math.PI, 0);
      dummy.updateMatrix();
      hills.setMatrixAt(i, dummy.matrix);
      hills.setColorAt(i, i % 2 === 0 ? cA : cB);
    }
    hills.userData.noCast = true;
    root.add(hills);
  }
  const clouds = new THREE.Group();
  {
    const puffGeo = new THREE.IcosahedronGeometry(1, 0);
    const puffs = new THREE.InstancedMesh(puffGeo, lambert(PALETTE.cloud), 16 * 5);
    const dummy = new THREE.Object3D();
    let idx = 0;
    for (let c = 0; c < 16; c++) {
      const a = rng() * Math.PI * 2;
      const r = 60 + rng() * 270;
      const cx = Math.cos(a) * r;
      const cz = Math.sin(a) * r;
      const cy = 62 + rng() * 26;
      for (let p = 0; p < 5; p++) {
        dummy.position.set(cx + (rng() - 0.5) * 9, cy + (rng() - 0.5) * 1.6, cz + (rng() - 0.5) * 5);
        const s = 3.6 + rng() * 3.6;
        dummy.scale.set(s, s * 0.55, s * 0.8);
        dummy.rotation.set(0, rng() * Math.PI, 0);
        dummy.updateMatrix();
        puffs.setMatrixAt(idx++, dummy.matrix);
      }
    }
    puffs.userData.noCast = true;
    clouds.add(puffs);
    root.add(clouds);
  }

  // Everything solid casts + receives once the shadow map is on; flat
  // receivers and far/transparent scenery opted out via userData.noCast.
  scene.traverse((node) => {
    if (node instanceof THREE.Mesh && !node.userData.noCast) {
      node.castShadow = true;
      node.receiveShadow = true;
    }
  });

  return {
    update(timeSec: number) {
      clouds.rotation.y = timeSec * 0.004;
      for (const npc of npcs) {
        npc.group.position.y =
          npc.baseY + npc.hover + Math.sin(timeSec * 1.7 + npc.phase) * npc.bobAmp;
        npc.group.rotation.z = Math.sin(timeSec * 1.25 + npc.phase) * 0.028;
        if (npc.spin) npc.spin.rotation.x = timeSec * 7;
      }
      // Sync knockable prop matrices; sleeping props cost nothing.
      for (const { mesh, list } of propMeshes) {
        let changed = false;
        for (let i = 0; i < list.length; i++) {
          const prop = list[i]!;
          if (!prop.dirty) continue;
          prop.dirty = false;
          changed = true;
          propMatrix.compose(prop.pos, prop.quat, propScale);
          mesh.setMatrixAt(i, propMatrix);
        }
        if (changed) mesh.instanceMatrix.needsUpdate = true;
      }
    },
    setShadowMap(enabled: boolean, mapSize: number) {
      sun.castShadow = enabled;
      if (enabled && sun.shadow.mapSize.x !== mapSize) {
        sun.shadow.mapSize.set(mapSize, mapSize);
        sun.shadow.map?.dispose();
        sun.shadow.map = null;
      }
      treeBlobs.visible = !enabled;
    },
    followShadow(x: number, z: number) {
      const sx = Math.round(x * 4) / 4;
      const sz = Math.round(z * 4) / 4;
      sun.position.set(sx + 68, 104, sz + 34);
      sun.target.position.set(sx, 0, sz);
    },
    dispose() {
      scene.remove(root);
      root.traverse((node) => {
        if (node instanceof THREE.InstancedMesh) node.dispose();
        if (node instanceof THREE.Sprite) {
          node.material.map?.dispose();
          node.material.dispose();
        }
        if (node instanceof THREE.Mesh || node instanceof THREE.Points) {
          node.geometry.dispose();
          const mats = Array.isArray(node.material) ? node.material : [node.material];
          for (const mat of mats) {
            const m = mat as THREE.MeshLambertMaterial;
            m.map?.dispose();
            m.dispose();
          }
        }
      });
      sun.shadow.map?.dispose();
    },
  };
}

function ribbon(
  offset: number,
  width: number,
  color: number,
  y: number,
  map: MapId = "classic",
): THREE.Mesh {
  const samples = track.samples;
  const n = samples.length;
  const positions = new Float32Array(n * 2 * 3);
  const normals = new Float32Array(n * 2 * 3);
  const indices: number[] = [];
  for (let i = 0; i < n; i++) {
    const sm = samples[i]!;
    const elev = elevationAt(sm.s, map) + y;
    const lx = sm.x + sm.nx * (offset - width / 2);
    const lz = sm.z + sm.nz * (offset - width / 2);
    const rx = sm.x + sm.nx * (offset + width / 2);
    const rz = sm.z + sm.nz * (offset + width / 2);
    positions.set([lx, elev, lz, rx, elev, rz], i * 6);
    normals.set([0, 1, 0, 0, 1, 0], i * 6);
    const a = i * 2;
    const b = ((i + 1) % n) * 2;
    indices.push(a, a + 1, b, b, a + 1, b + 1);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  geo.setIndex(indices);
  const mat = lambert(color, false);
  mat.side = THREE.DoubleSide;
  const mesh = new THREE.Mesh(geo, mat);
  mesh.receiveShadow = true;
  mesh.userData.noCast = true;
  return mesh;
}

/** Vertical embankment wall from the road edge down past the grass
    plane, slightly flared outward at the base. */
function skirt(offset: number, color: number, map: MapId): THREE.Mesh {
  const samples = track.samples;
  const n = samples.length;
  const positions = new Float32Array(n * 2 * 3);
  const normals = new Float32Array(n * 2 * 3);
  const indices: number[] = [];
  const side = Math.sign(offset) || 1;
  for (let i = 0; i < n; i++) {
    const sm = samples[i]!;
    const elev = elevationAt(sm.s, map);
    const tx = sm.x + sm.nx * offset;
    const tz = sm.z + sm.nz * offset;
    // Flare clamped on the inside of bends, matching the collider:
    // an unclamped base would fold across the road at tight apexes.
    const bx = sm.x + sm.nx * (offset + side * embankmentFlare(sm, side));
    const bz = sm.z + sm.nz * (offset + side * embankmentFlare(sm, side));
    positions.set([tx, elev + 0.02, tz, bx, -0.6, bz], i * 6);
    normals.set([sm.nx * side, 0.35, sm.nz * side, sm.nx * side, 0.35, sm.nz * side], i * 6);
    const a = i * 2;
    const b = ((i + 1) % n) * 2;
    indices.push(a, a + 1, b, b, a + 1, b + 1);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  geo.setIndex(indices);
  const mat = lambert(color, false);
  mat.side = THREE.DoubleSide;
  const mesh = new THREE.Mesh(geo, mat);
  mesh.receiveShadow = true;
  mesh.userData.noCast = true;
  return mesh;
}

function scatterProps(scene: THREE.Object3D, rng: () => number, map: MapId = "classic"): THREE.InstancedMesh {
  const dummy = new THREE.Object3D();
  const pickSpot = (minRoadDist: number, maxR: number): { x: number; z: number } | null => {
    for (let tries = 0; tries < 24; tries++) {
      const r = Math.sqrt(rng()) * maxR;
      const a = rng() * Math.PI * 2;
      const x = Math.cos(a) * r;
      const z = Math.sin(a) * r;
      if (track.coarseDist(x, z) >= minRoadDist) return { x, z };
    }
    return null;
  };

  // Trees: shared spots for trunk / canopy / blob shadow.
  const treeSpots: Array<{ x: number; z: number; s: number; pine: boolean }> = [];
  for (let i = 0; i < 440; i++) {
    const spot = pickSpot(ROAD_HALF_WIDTH + 4.5, 325);
    if (spot) treeSpots.push({ ...spot, s: 0.8 + rng() * 0.9, pine: rng() < (map === "mountain" ? 0.78 : 0.32) });
  }
  const roundTrees = treeSpots.filter((t) => !t.pine);
  const pines = treeSpots.filter((t) => t.pine);

  const trunks = new THREE.InstancedMesh(
    new THREE.CylinderGeometry(0.2, 0.34, 1.7, 8),
    lambert(PALETTE.woodDark),
    treeSpots.length,
  );
  const shadows = new THREE.InstancedMesh(
    new THREE.PlaneGeometry(3.9, 3.9).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({
      map: blobShadowTexture(),
      transparent: true,
      opacity: 0.62,
      depthWrite: false,
    }),
    treeSpots.length,
  );
  shadows.userData.noCast = true;
  treeSpots.forEach((t, i) => {
    dummy.position.set(t.x, 0.85 * t.s, t.z);
    dummy.scale.setScalar(t.s);
    dummy.rotation.set(0, rng() * Math.PI, 0);
    dummy.updateMatrix();
    trunks.setMatrixAt(i, dummy.matrix);
    dummy.position.set(t.x + 0.5, 0.03, t.z + 0.4);
    dummy.scale.setScalar(t.s);
    dummy.rotation.set(0, 0, 0);
    dummy.updateMatrix();
    shadows.setMatrixAt(i, dummy.matrix);
  });
  shadows.renderOrder = 1;
  scene.add(trunks, shadows);

  const leafA = new THREE.Color(PALETTE.leaf);
  const leafB = new THREE.Color(PALETTE.leafLight);
  const tmp = new THREE.Color();

  const canopies = new THREE.InstancedMesh(
    new THREE.IcosahedronGeometry(1.55, 1),
    lambert(0xffffff),
    roundTrees.length * 2,
  );
  roundTrees.forEach((t, i) => {
    dummy.position.set(t.x, 2.7 * t.s, t.z);
    dummy.scale.set(t.s, t.s * 1.12, t.s);
    dummy.rotation.set(0, rng() * Math.PI, 0);
    dummy.updateMatrix();
    canopies.setMatrixAt(i * 2, dummy.matrix);
    canopies.setColorAt(i * 2, tmp.copy(leafA).lerp(leafB, rng()));
    dummy.position.set(t.x + 0.4 * t.s, 3.9 * t.s, t.z - 0.2 * t.s);
    dummy.scale.setScalar(t.s * 0.68);
    dummy.updateMatrix();
    canopies.setMatrixAt(i * 2 + 1, dummy.matrix);
    canopies.setColorAt(i * 2 + 1, tmp.copy(leafA).lerp(leafB, rng()));
  });
  scene.add(canopies);

  const pineCones = new THREE.InstancedMesh(
    new THREE.ConeGeometry(1.35, 3.6, 9),
    lambert(0xffffff),
    pines.length,
  );
  pines.forEach((t, i) => {
    dummy.position.set(t.x, 3.1 * t.s, t.z);
    dummy.scale.setScalar(t.s);
    dummy.rotation.set(0, rng() * Math.PI, 0);
    dummy.updateMatrix();
    pineCones.setMatrixAt(i, dummy.matrix);
    pineCones.setColorAt(i, tmp.copy(leafA).lerp(leafB, rng() * 0.5));
  });
  scene.add(pineCones);

  // Flowers.
  const flowerColors = [0xff5d8f, 0xffc93c, 0xffffff, 0xe84fd8, 0xff8a3c].map(
    (c) => new THREE.Color(c),
  );
  const flowers = new THREE.InstancedMesh(
    new THREE.IcosahedronGeometry(0.17, 0),
    lambert(0xffffff),
    950,
  );
  let placed = 0;
  for (let i = 0; i < 950; i++) {
    const spot = pickSpot(ROAD_HALF_WIDTH + 1.1, 295);
    if (!spot) continue;
    dummy.position.set(spot.x, 0.38, spot.z);
    dummy.scale.setScalar(0.8 + rng() * 0.7);
    dummy.rotation.set(0, rng() * Math.PI, 0);
    dummy.updateMatrix();
    flowers.setMatrixAt(placed, dummy.matrix);
    flowers.setColorAt(placed, flowerColors[Math.floor(rng() * flowerColors.length)]!);
    placed++;
  }
  flowers.count = placed;
  flowers.userData.noCast = true;
  scene.add(flowers);

  // Rocks.
  const rocks = new THREE.InstancedMesh(
    new THREE.DodecahedronGeometry(0.65, 1),
    lambert(PALETTE.rock),
    260,
  );
  placed = 0;
  for (let i = 0; i < 260; i++) {
    const spot = pickSpot(ROAD_HALF_WIDTH + 2.2, 315);
    if (!spot) continue;
    dummy.position.set(spot.x, 0.22, spot.z);
    dummy.scale.set(0.6 + rng() * 1.3, 0.5 + rng() * 0.8, 0.6 + rng() * 1.3);
    dummy.rotation.set(rng() * 0.6, rng() * Math.PI, rng() * 0.6);
    dummy.updateMatrix();
    rocks.setMatrixAt(placed++, dummy.matrix);
  }
  rocks.count = placed;
  scene.add(rocks);
  return shadows;
}


// ---- giant cartoon NPCs ------------------------------------------------------
// Oversized mascot statues flanking the road on every map: procedural
// low-poly figures (merged vertex-colored parts, one mesh each) with a
// name plate, a soft blob shadow and a gentle idle bob/sway. They face
// slightly toward oncoming cars so drivers meet them face-first.

interface NpcAnimator {
  group: THREE.Group;
  baseY: number;
  phase: number;
  hover: number;
  bobAmp: number;
  spin: THREE.Object3D | null;
}

type Parts = THREE.BufferGeometry[];

/** Push one transformed, painted primitive into a merge list. */
function part(
  parts: Parts,
  geo: THREE.BufferGeometry,
  color: number,
  x = 0, y = 0, z = 0,
  rx = 0, ry = 0, rz = 0,
  sx = 1, sy = 1, sz = 1,
): void {
  geo.scale(sx, sy, sz);
  if (rx) geo.rotateX(rx);
  if (ry) geo.rotateY(ry);
  if (rz) geo.rotateZ(rz);
  geo.translate(x, y, z);
  parts.push(paintGeo(geo, color));
}

const box = (w: number, h: number, d: number) => new THREE.BoxGeometry(w, h, d);
const sph = (r: number) => new THREE.SphereGeometry(r, 14, 10);
const cyl = (rt: number, rb: number, h: number, seg = 12) =>
  new THREE.CylinderGeometry(rt, rb, h, seg);
const cone = (r: number, h: number, seg = 12) => new THREE.ConeGeometry(r, h, seg);
const tor = (r: number, t: number, arc = Math.PI * 2) =>
  new THREE.TorusGeometry(r, t, 10, 24, arc);

/** Arm: tapered cylinder from shoulder, angled by rz (sign = side),
    with a sphere hand at the end. Returns nothing; appends to parts. */
function arm(
  parts: Parts, sleeve: number, hand: number,
  sx: number, sy: number, rz: number, len = 4.2, r = 0.72,
): void {
  const dx = Math.sin(rz) * len;
  const dy = -Math.cos(rz) * len;
  part(parts, cyl(r * 0.82, r, len), sleeve, sx + dx / 2, sy + dy / 2, 0, 0, 0, rz);
  part(parts, sph(r * 1.08), hand, sx + dx, sy + dy, 0);
}

/** Two dark eyes with white glints on a face centred (0, y, z). */
function eyes(parts: Parts, y: number, z: number, gap: number, r = 0.34, color = 0x1c2430): void {
  for (const s of [-1, 1]) {
    part(parts, sph(r), color, s * gap, y, z, 0, 0, 0, 1, 1.25, 0.55);
    part(parts, sph(r * 0.36), 0xffffff, s * gap + r * 0.3, y + r * 0.45, z + r * 0.4);
  }
}

interface NpcBuild {
  parts: Parts;
  height: number;
  /** Extra unmerged mesh (glowing eyes, spinning wheels). */
  extra?: THREE.Object3D;
  hover?: number;
}

function buildNaruto(): NpcBuild {
  const p: Parts = [];
  const orange = 0xf07d18, blue = 0x2456a6, skin = 0xf6c89a, hair = 0xf7d038;
  for (const s of [-1, 1]) {
    part(p, cyl(0.92, 1.02, 4.4), orange, s * 1.15, 2.5, 0);
    part(p, box(1.5, 0.85, 2.5), blue, s * 1.15, 0.45, 0.45);
  }
  part(p, sph(1), orange, 0, 7.1, 0, 0, 0, 0, 2.65, 3.1, 2.0);
  part(p, cyl(1.55, 1.95, 1.15), blue, 0, 9.55, 0);
  part(p, box(0.42, 4.6, 0.3), 0x2b2b33, 0, 7.0, 1.92);
  part(p, cyl(0.85, 0.85, 0.24), 0xe8452c, 0, 8.15, 1.95, Math.PI / 2);
  arm(p, orange, skin, -2.45, 8.9, 0.55);
  arm(p, orange, skin, 2.45, 8.9, -2.65); // waving arm up
  part(p, sph(2.3), skin, 0, 11.9, 0);
  // Spiky blond hair: cones fanned over the crown.
  for (let i = 0; i < 11; i++) {
    const a = (i / 10 - 0.5) * 2.2;
    part(p, cone(0.78, 2.5, 7), hair,
      Math.sin(a) * 1.85, 13.7 + Math.cos(a) * 0.75, -Math.abs(Math.sin(a)) * 0.5,
      -0.25, 0, -a * 0.95);
  }
  part(p, cone(0.8, 2.7, 7), hair, 0, 14.6, 0.35, 0.35);
  // Forehead protector: blue band + steel plate.
  part(p, cyl(2.38, 2.38, 1.0, 20), blue, 0, 12.85, 0);
  part(p, box(2.5, 0.92, 0.34), 0xb9c4cc, 0, 12.85, 2.18);
  part(p, cyl(0.3, 0.3, 0.14), 0x5a6672, 0, 12.85, 2.4, Math.PI / 2);
  eyes(p, 11.75, 2.08, 0.85, 0.36, 0x2456a6);
  for (const s of [-1, 1]) {
    for (let i = 0; i < 3; i++) {
      part(p, box(0.95, 0.13, 0.12), 0x8a5a34, s * 1.62, 11.15 - i * 0.34, 1.72, 0, s * 0.5, s * -0.12);
    }
  }
  part(p, box(0.85, 0.22, 0.2), 0xb06a3c, 0, 10.55, 2.12);
  return { parts: p, height: 15.6 };
}

function buildBugs(): NpcBuild {
  const p: Parts = [];
  const grey = 0x9aa3ad, white = 0xf7f4ec, pink = 0xf2a7bb;
  for (const s of [-1, 1]) {
    part(p, sph(1), grey, s * 1.25, 0.55, 1.15, 0, 0, 0, 1.05, 0.55, 2.3);
    part(p, cyl(0.8, 0.95, 3.4), grey, s * 1.25, 2.4, 0);
  }
  part(p, sph(1), grey, 0, 6.0, 0, 0, 0, 0, 2.45, 3.5, 2.05);
  part(p, sph(1), white, 0, 5.7, 1.05, 0, 0, 0, 1.7, 2.85, 1.25);
  arm(p, grey, white, -2.3, 8.2, 0.7, 4.0, 0.6);
  arm(p, grey, white, 2.3, 8.2, -1.15, 4.0, 0.6);
  // Carrot in the raised hand.
  part(p, cone(0.55, 2.6, 10), 0xf07d18, 5.6, 7.6, 0.3, Math.PI * 0.82, 0, -0.5);
  part(p, cone(0.5, 1.3, 8), 0x37b24d, 6.15, 8.9, 0.3, 0, 0, -0.45);
  part(p, sph(2.25), grey, 0, 10.9, 0);
  part(p, sph(1), white, 0, 10.15, 1.55, 0, 0, 0, 1.55, 1.05, 1.05);
  part(p, sph(0.42), pink, 0, 10.95, 2.42);
  part(p, box(0.95, 0.95, 0.3), white, 0, 9.25, 2.05);
  part(p, box(0.12, 0.95, 0.32), 0xc9c2b2, 0, 9.25, 2.06);
  for (const s of [-1, 1]) {
    part(p, sph(1), white, s * 0.72, 11.55, 1.78, 0, 0, 0, 0.52, 0.95, 0.5);
    part(p, sph(0.3), 0x1c2430, s * 0.72, 11.7, 2.18, 0, 0, 0, 1, 1.3, 0.6);
    // Long ears with pink inners.
    part(p, sph(1), grey, s * 1.05, 15.1, -0.15, -0.1, 0, s * -0.16, 0.62, 3.3, 0.34);
    part(p, sph(1), pink, s * 1.02, 15.0, 0.16, -0.1, 0, s * -0.16, 0.36, 2.7, 0.18);
  }
  return { parts: p, height: 18.2 };
}

function buildMario(): NpcBuild {
  const p: Parts = [];
  const red = 0xe03428, blue = 0x2456c8, skin = 0xf6c89a, brown = 0x6b4423;
  for (const s of [-1, 1]) {
    part(p, sph(1), brown, s * 1.35, 0.62, 0.85, 0, 0, 0, 1.25, 0.68, 2.15);
    part(p, cyl(1.0, 1.1, 2.9), blue, s * 1.35, 2.5, 0);
  }
  part(p, sph(1), blue, 0, 5.2, 0, 0, 0, 0, 2.8, 3.0, 2.4);
  part(p, sph(1), red, 0, 7.9, 0, 0, 0, 0, 2.65, 2.15, 2.15);
  for (const s of [-1, 1]) {
    part(p, box(0.95, 2.5, 0.35), blue, s * 1.35, 7.5, 1.95, 0.12);
    part(p, cyl(0.42, 0.42, 0.22), 0xffc93c, s * 1.35, 6.65, 2.32, Math.PI / 2);
  }
  arm(p, red, 0xffffff, -2.55, 8.6, 0.65, 3.9, 0.85);
  arm(p, red, 0xffffff, 2.55, 8.6, -2.8, 3.9, 0.85); // fist pump
  part(p, sph(2.45), skin, 0, 11.0, 0);
  for (const s of [-1, 1]) {
    part(p, box(0.55, 1.7, 1.1), brown, s * 2.28, 10.9, 0.35);
    part(p, sph(0.72), skin, s * 2.5, 10.7, 0, 0, 0, 0, 0.45, 1, 1);
  }
  part(p, sph(0.88), skin, 0, 10.75, 2.3);
  part(p, sph(1), brown, 0, 10.05, 2.05, 0, 0, 0, 1.65, 0.5, 0.75);
  eyes(p, 11.55, 2.12, 0.82, 0.4, 0x2456c8);
  // Cap: dome + brim + white badge.
  part(p, sph(1), red, 0, 12.35, -0.15, 0, 0, 0, 2.62, 1.65, 2.62);
  part(p, cyl(1.85, 1.95, 0.34, 20), red, 0, 11.95, 1.95, 0.1, 0, 0, 1.15, 1, 1);
  part(p, cyl(0.78, 0.78, 0.2), 0xffffff, 0, 12.75, 2.42, Math.PI / 2 - 0.35);
  part(p, box(0.62, 0.72, 0.14), red, 0, 12.78, 2.56, -0.35);
  return { parts: p, height: 14.1 };
}

function buildUltraman(): NpcBuild {
  const p: Parts = [];
  const silver = 0xd7dde2, red = 0xd92b2b;
  for (const s of [-1, 1]) {
    part(p, cyl(0.95, 1.1, 5.2), silver, s * 1.25, 3.1, 0);
    part(p, box(1.15, 3.4, 0.4), red, s * 1.25, 3.3, 0.92);
    part(p, box(1.6, 0.95, 2.7), red, s * 1.25, 0.5, 0.5);
  }
  part(p, sph(1), silver, 0, 8.9, 0, 0, 0, 0, 2.75, 3.7, 2.05);
  part(p, sph(1), red, 0, 9.3, 1.35, 0, 0, 0, 2.25, 2.9, 1.0);
  part(p, sph(1), silver, 0, 10.6, 1.95, 0, 0, 0, 1.15, 1.5, 0.55);
  part(p, sph(0.58), 0x54e0ff, 0, 10.35, 2.42);
  part(p, tor(0.62, 0.16), 0xffc93c, 0, 10.35, 2.4);
  // Specium pose: left arm horizontal, right arm raised.
  arm(p, silver, silver, -2.6, 11.2, 1.5, 4.6, 0.78);
  arm(p, silver, silver, 2.6, 11.2, -2.95, 4.6, 0.78);
  part(p, cyl(0.92, 0.92, 1.3), red, -6.4, 11.35, 0, 0, 0, Math.PI / 2);
  part(p, cyl(0.92, 0.92, 1.3), red, 2.85, 14.6, 0);
  part(p, sph(1), silver, 0, 14.3, 0, 0, 0, 0, 1.95, 2.45, 2.05);
  part(p, box(0.38, 2.0, 2.9), silver, 0, 16.35, -0.25, -0.22);
  for (const s of [-1, 1]) {
    part(p, cyl(0.62, 0.62, 0.4), silver, s * 1.95, 14.1, 0, 0, 0, Math.PI / 2);
  }
  part(p, box(0.95, 0.18, 0.2), 0x8a949c, 0, 13.05, 1.92);
  // Glowing almond eyes as an unlit extra mesh.
  const eyeParts: Parts = [];
  for (const s of [-1, 1]) {
    part(eyeParts, sph(1), 0xfff3b0, s * 0.88, 14.65, 1.72, 0, s * 0.35, s * -0.3, 0.62, 0.95, 0.4);
  }
  const eyeMesh = new THREE.Mesh(
    mergeParts(eyeParts),
    new THREE.MeshBasicMaterial({ vertexColors: true }),
  );
  eyeMesh.userData.noCast = true;
  return { parts: p, height: 17.4, extra: eyeMesh };
}

function buildWukong(): NpcBuild {
  const p: Parts = [];
  const fur = 0x8a5a2e, skin = 0xf2b98a, yellow = 0xf2b81e, red = 0xd92b2b;
  for (const s of [-1, 1]) {
    part(p, cyl(0.9, 1.0, 3.6), yellow, s * 1.15, 2.3, 0);
    part(p, box(1.45, 0.85, 2.5), 0x2b2b33, s * 1.15, 0.45, 0.45);
  }
  // Tiger-skin skirt + belt.
  part(p, cyl(2.25, 3.15, 2.5, 16), 0xe8862a, 0, 5.2, 0);
  for (let i = 0; i < 7; i++) {
    const a = (i / 6 - 0.5) * 2.4;
    part(p, box(0.55, 1.15, 0.22), 0x3a2a1a,
      Math.sin(a) * 2.85, 4.9, Math.cos(a) * 2.85, 0.25, a, 0.2);
  }
  part(p, cyl(2.45, 2.45, 0.75, 16), 0x6b4423, 0, 6.55, 0);
  part(p, sph(1), yellow, 0, 8.3, 0, 0, 0, 0, 2.5, 2.6, 1.95);
  part(p, tor(1.7, 0.5), red, 0, 10.15, 0, Math.PI / 2 - 0.25);
  arm(p, fur, skin, -2.4, 9.3, 0.6, 4.1, 0.68);
  arm(p, fur, skin, 2.4, 9.3, -0.95, 4.1, 0.68);
  // Golden-banded staff planted beside him.
  part(p, cyl(0.34, 0.34, 13.5, 10), 0x7c2d1e, 5.35, 6.75, 0.6);
  part(p, cyl(0.5, 0.5, 1.7, 10), 0xffc93c, 5.35, 12.9, 0.6);
  part(p, cyl(0.5, 0.5, 1.7, 10), 0xffc93c, 5.35, 0.85, 0.6);
  // Curling tail.
  part(p, cyl(0.42, 0.5, 3.4), fur, -2.6, 3.4, -2.2, 0.7, 0, 0.65);
  part(p, cyl(0.36, 0.42, 3.0), fur, -4.3, 5.6, -2.6, 0.25, 0, 0.25);
  part(p, sph(0.55), skin, -4.75, 7.2, -2.75);
  // Head: peach face, fur cap, golden circlet.
  part(p, sph(2.15), skin, 0, 11.9, 0);
  part(p, sph(1), fur, 0, 12.75, -0.55, 0, 0, 0, 2.2, 1.85, 2.2);
  part(p, sph(1), skin, 0, 11.15, 1.55, 0, 0, 0, 1.35, 0.95, 1.0);
  part(p, sph(0.4), 0xd98a5a, 0, 11.55, 2.42);
  for (const s of [-1, 1]) {
    part(p, sph(0.78), fur, s * 2.15, 11.9, 0, 0, 0, 0, 0.42, 1, 1);
    part(p, sph(0.48), skin, s * 2.42, 11.9, 0, 0, 0, 0, 0.3, 1, 1);
  }
  part(p, tor(2.02, 0.3), 0xffc93c, 0, 12.95, 0.25, Math.PI / 2 - 0.38);
  eyes(p, 12.25, 1.92, 0.78, 0.36, 0x8a4b12);
  part(p, box(0.9, 0.2, 0.2), 0x8a4b3c, 0, 10.7, 2.3);
  return { parts: p, height: 15.0 };
}

function buildBajie(): NpcBuild {
  const p: Parts = [];
  const robe = 0x2e4a52, skin = 0xf2b8a0, pink = 0xe89a8a;
  for (const s of [-1, 1]) {
    part(p, cyl(1.05, 1.2, 3.2), 0x3a3f4a, s * 1.4, 2.0, 0);
    part(p, box(1.6, 0.8, 2.6), 0x22242c, s * 1.4, 0.42, 0.5);
  }
  part(p, sph(1), robe, 0, 6.1, 0, 0, 0, 0, 3.45, 3.7, 2.95);
  part(p, sph(1), skin, 0, 7.6, 2.15, 0, 0, 0, 1.9, 2.5, 1.15);
  part(p, tor(3.15, 0.34), 0xc9a86a, 0, 5.15, 0, Math.PI / 2, 0, 0, 1, 1, 0.86);
  arm(p, robe, skin, -3.1, 8.6, 0.75, 4.2, 0.95);
  arm(p, robe, skin, 3.1, 8.6, -0.85, 4.2, 0.95);
  // Nine-tooth rake held upright.
  part(p, cyl(0.3, 0.3, 12.5, 10), 0x6b4423, 6.1, 6.25, 0.7, 0, 0, -0.1);
  part(p, box(3.4, 0.55, 0.4), 0x9aa3ad, 6.72, 12.65, 0.7, 0, 0, -0.1);
  for (let i = 0; i < 9; i++) {
    part(p, box(0.2, 1.15, 0.24), 0xc7d0d8, 5.25 + i * 0.37, 13.45, 0.7, 0, 0, -0.1);
  }
  // Pig head: snout, droopy ears, topknot.
  part(p, sph(2.35), skin, 0, 11.2, 0);
  part(p, cyl(1.0, 1.12, 1.05, 16), pink, 0, 10.75, 2.15, Math.PI / 2);
  for (const s of [-1, 1]) {
    part(p, sph(0.27), 0x8a4b42, s * 0.42, 10.85, 2.72, 0, 0, 0, 1, 1.25, 0.5);
    part(p, sph(1), pink, s * 2.35, 11.7, -0.1, 0, 0, s * 0.5, 0.5, 2.0, 1.35);
    part(p, box(0.95, 0.26, 0.24), 0x4a3428, s * 0.88, 12.35, 2.05, 0, s * 0.25, s * 0.18);
  }
  eyes(p, 11.85, 2.08, 0.88, 0.32);
  part(p, sph(0.72), 0x2b2b33, 0, 13.65, -0.2);
  part(p, cyl(1.15, 1.35, 0.7, 14), 0x3a3f4a, 0, 13.15, -0.15);
  return { parts: p, height: 14.6 };
}

function buildNezha(): NpcBuild {
  const p: Parts = [];
  const skin = 0xf8cfa8, red = 0xe03428, gold = 0xffc93c;
  for (const s of [-1, 1]) {
    part(p, cyl(0.78, 0.9, 2.6), red, s * 1.05, 3.6, 0);
    part(p, cyl(0.62, 0.7, 2.2), skin, s * 1.05, 1.7, 0);
    part(p, tor(0.78, 0.2), gold, s * 1.05, 0.85, 0, Math.PI / 2);
  }
  part(p, sph(1), skin, 0, 6.3, 0, 0, 0, 0, 2.15, 2.5, 1.7);
  part(p, sph(1), red, 0, 7.6, 0, 0, 0, 0, 2.3, 1.9, 1.85);
  part(p, tor(1.55, 0.34), gold, 0, 9.15, 0, Math.PI / 2 - 0.2);
  arm(p, skin, skin, -2.15, 8.5, 0.85, 3.8, 0.58);
  arm(p, skin, skin, 2.15, 8.5, -1.7, 3.8, 0.58);
  // Universe ring in the left hand.
  part(p, tor(1.15, 0.24), gold, -4.6, 6.4, 0.4, 0.3, 0.4);
  // Fire-tipped spear in the raised right hand.
  part(p, cyl(0.26, 0.26, 11.5, 10), 0xb02a20, 5.6, 9.6, 0.4, 0, 0, -0.32);
  part(p, cone(0.55, 2.0, 10), 0xd7dde2, 7.45, 15.15, 0.4, 0, 0, -0.32);
  part(p, cone(0.62, 1.5, 10), red, 6.95, 14.15, 0.4, Math.PI, 0, -0.32);
  // Red armillary sash flowing behind the shoulders.
  part(p, tor(3.4, 0.52), red, 0, 8.6, -1.5, 0.5, 0, 0, 1.15, 1, 0.4);
  part(p, box(0.95, 4.6, 0.28), red, -3.9, 6.2, -1.3, 0.15, 0, 0.42);
  part(p, box(0.95, 4.2, 0.28), red, 3.9, 6.5, -1.3, 0.15, 0, -0.5);
  // Head: twin buns, forehead dot.
  part(p, sph(2.2), skin, 0, 11.3, 0);
  part(p, sph(1), 0x22242c, 0, 12.15, -0.5, 0, 0, 0, 2.25, 1.8, 2.25);
  for (const s of [-1, 1]) {
    part(p, sph(0.95), 0x22242c, s * 1.85, 13.15, -0.1);
    part(p, cone(0.42, 1.5, 8), red, s * 2.35, 13.9, -0.1, 0, 0, s * -0.7);
  }
  eyes(p, 11.5, 1.98, 0.8, 0.4);
  part(p, sph(0.3), red, 0, 12.35, 2.02, 0, 0, 0, 1, 1, 0.5);
  part(p, box(0.8, 0.2, 0.2), 0xb06a4c, 0, 10.55, 2.05);
  // Wind-fire wheels: separate spinning group under the feet.
  const wheelParts: Parts = [];
  for (const s of [-1, 1]) {
    part(wheelParts, tor(1.45, 0.42), 0xf07d18, s * 1.05, 0, 0, 0, Math.PI / 2);
    part(wheelParts, cone(0.85, 1.9, 10), 0xffc93c, s * 1.05, 0, -1.15, -Math.PI / 2 - 0.5);
    part(wheelParts, sph(0.5), gold, s * 1.05, 0, 0);
  }
  const wheels = new THREE.Mesh(
    mergeParts(wheelParts),
    new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true }),
  );
  wheels.position.y = -0.1;
  return { parts: p, height: 14.2, extra: wheels, hover: 2.6 };
}

function buildPikachu(): NpcBuild {
  const p: Parts = [];
  const yellow = 0xf7cf2e, brown = 0x8a5a2e;
  for (const s of [-1, 1]) {
    part(p, sph(1), yellow, s * 1.7, 0.55, 1.5, 0, 0, 0, 1.15, 0.55, 2.1);
    arm(p, yellow, yellow, s * 2.85, 6.4, s * 0.95, 3.0, 0.62);
  }
  part(p, sph(1), yellow, 0, 4.6, 0, 0, 0, 0, 3.15, 3.6, 2.8);
  part(p, sph(3.0), yellow, 0, 8.9, 0);
  for (const s of [-1, 1]) {
    // Long ears with black tips.
    part(p, cone(0.95, 4.6, 10), yellow, s * 3.1, 12.6, -0.2, 0, 0, s * -0.62, 1, 1, 0.55);
    part(p, cone(0.52, 2.0, 10), 0x22242c, s * 4.35, 14.15, -0.2, 0, 0, s * -0.62, 1, 1, 0.55);
    part(p, sph(0.95), 0xe03428, s * 2.72, 8.15, 1.85, 0, s * 0.55, 0, 0.55, 1, 1);
    part(p, box(0.3, 2.2, 1.5), brown, s * 3.05, 5.4, -0.6, 0, 0, s * 0.25);
  }
  eyes(p, 9.55, 2.72, 1.05, 0.46);
  part(p, sph(0.2), 0x8a4b3c, 0, 8.85, 2.98);
  part(p, tor(0.55, 0.13, Math.PI), 0x8a4b3c, 0, 8.45, 2.88, 0.25, 0, Math.PI);
  // Lightning tail zigzagging up behind.
  part(p, box(1.5, 0.65, 0.5), brown, 2.9, 2.6, -2.4, 0, -0.5, 0.5);
  part(p, box(2.6, 1.15, 0.55), yellow, 4.3, 4.3, -2.7, 0, -0.4, 0.85);
  part(p, box(3.4, 1.5, 0.6), yellow, 5.1, 7.0, -2.8, 0, -0.35, -0.35);
  return { parts: p, height: 15.2 };
}

function buildDoraemon(): NpcBuild {
  const p: Parts = [];
  const blue = 0x2a9fd8, white = 0xf7f4ec, red = 0xe03428;
  for (const s of [-1, 1]) {
    part(p, sph(1), white, s * 1.55, 0.6, 1.0, 0, 0, 0, 1.35, 0.62, 2.15);
  }
  part(p, sph(1), blue, 0, 5.0, 0, 0, 0, 0, 3.1, 3.4, 2.75);
  part(p, sph(1), white, 0, 4.8, 1.55, 0, 0, 0, 2.25, 2.6, 1.5);
  part(p, cyl(1.35, 1.35, 0.3, 20), white, 0, 4.15, 2.95, Math.PI / 2, 0, 0, 1, 0.78, 1);
  part(p, tor(1.35, 0.13, Math.PI), 0xb9c4cc, 0, 4.15, 3.05, 0, 0, Math.PI, 1, 0.78, 1);
  arm(p, blue, white, -2.95, 7.2, 0.8, 3.6, 0.78);
  arm(p, blue, white, 2.95, 7.2, -2.7, 3.6, 0.78); // waving
  part(p, tor(2.35, 0.42), red, 0, 8.35, 0.35, Math.PI / 2 - 0.3);
  part(p, sph(0.72), 0xffc93c, 0, 7.55, 2.75);
  part(p, box(1.0, 0.18, 0.2), 0xb8860b, 0, 7.72, 3.32);
  // Big round head, white face.
  part(p, sph(3.15), blue, 0, 11.3, 0);
  part(p, sph(1), white, 0, 10.95, 1.65, 0, 0, 0, 2.65, 2.35, 1.55);
  for (const s of [-1, 1]) {
    part(p, sph(1), white, s * 0.62, 12.55, 2.72, 0, 0, 0, 0.58, 0.92, 0.5);
    part(p, sph(0.3), 0x1c2430, s * 0.5, 12.45, 3.12, 0, 0, 0, 1, 1.3, 0.6);
    for (let i = 0; i < 3; i++) {
      part(p, cyl(0.055, 0.055, 2.3, 6), 0x3a3f4a,
        s * 2.35, 11.35 - i * 0.55, 2.55, 0, 0, Math.PI / 2 + s * (i - 1) * 0.16);
    }
  }
  part(p, sph(0.62), red, 0, 11.75, 3.18);
  part(p, tor(1.35, 0.13, Math.PI), 0x3a3f4a, 0, 10.55, 3.02, 0.15, 0, Math.PI);
  return { parts: p, height: 14.6 };
}

// No name plates over the NPCs (user request): the figures stand on
// their own without floating labels.
const NPC_CAST: Array<() => NpcBuild> = [
  buildNaruto,
  buildMario,
  buildWukong,
  buildUltraman,
  buildBugs,
  buildNezha,
  buildBajie,
  buildPikachu,
  buildDoraemon,
];

/** Place the cast along both sides of the road, alternating sides,
    facing oncoming traffic. Returns animators for world.update. */
function placeNpcs(root: THREE.Object3D, rng: () => number, map: MapId): NpcAnimator[] {
  const animators: NpcAnimator[] = [];
  const spacing = 58;
  const count = Math.floor(track.length / spacing);
  const shadowMat = new THREE.MeshBasicMaterial({
    map: blobShadowTexture(),
    transparent: true,
    opacity: 0.5,
    depthWrite: false,
  });
  for (let i = 0; i < count; i++) {
    const s = 70 + i * spacing;
    const sm = track.at(s);
    let side = i % 2 === 0 ? 1 : -1;
    let px = 0, pz = 0, placed = false;
    // Prefer the alternating side; if another leg of the circuit passes
    // too close (hairpin infield), try the other side, then skip.
    for (const trySide of [side, -side]) {
      const off = ROAD_HALF_WIDTH + 10.5;
      px = sm.x + sm.nx * off * trySide;
      pz = sm.z + sm.nz * off * trySide;
      if (track.coarseDist(px, pz) > ROAD_HALF_WIDTH + 7.5) {
        side = trySide;
        placed = true;
        break;
      }
    }
    if (!placed) continue;
    const build = NPC_CAST[i % NPC_CAST.length]!;
    const built = build();
    const group = new THREE.Group();
    const body = new THREE.Mesh(
      mergeParts(built.parts),
      new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true }),
    );
    group.add(body);
    if (built.extra) group.add(built.extra);
    const scale = 0.94 + rng() * 0.2;
    group.scale.setScalar(scale);
    const baseY = groundHeightAt(s, (ROAD_HALF_WIDTH + 10.5) * side, map);
    group.position.set(px, baseY, pz);
    // Face the road a little upstream so approaching drivers see the face.
    const look = track.at(s - 18);
    group.rotation.y = Math.atan2(look.x - px, look.z - pz);
    const shadow = new THREE.Mesh(new THREE.PlaneGeometry(10.5, 10.5).rotateX(-Math.PI / 2), shadowMat);
    shadow.position.set(px, baseY + 0.05, pz);
    shadow.renderOrder = 1;
    shadow.userData.noCast = true;
    root.add(shadow);
    root.add(group);
    animators.push({
      group,
      baseY,
      phase: rng() * Math.PI * 2,
      hover: built.hover ?? 0,
      bobAmp: built.hover ? 0.55 : 0.3,
      spin: built.extra && built.hover ? built.extra : null,
    });
  }
  return animators;
}

// ---- canvas textures -----------------------------------------------------------

function canvasTexture(w: number, h: number, draw: (g: CanvasRenderingContext2D) => void) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const g = canvas.getContext("2d")!;
  draw(g);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

function checkerTexture(): THREE.CanvasTexture {
  return canvasTexture(128, 512, (g) => {
    const cell = 32;
    for (let y = 0; y < 512 / cell; y++) {
      for (let x = 0; x < 128 / cell; x++) {
        g.fillStyle = (x + y) % 2 === 0 ? "#1c1c22" : "#f5f1e6";
        g.fillRect(x * cell, y * cell, cell, cell);
      }
    }
  });
}

function bannerTexture(text: string): THREE.CanvasTexture {
  return canvasTexture(1024, 128, (g) => {
    g.fillStyle = "#14202b";
    g.fillRect(0, 0, 1024, 128);
    g.fillStyle = "#ffc93c";
    g.fillRect(0, 0, 1024, 10);
    g.fillRect(0, 118, 1024, 10);
    g.fillStyle = "#f5f1e6";
    g.font = "bold 64px system-ui, sans-serif";
    g.textAlign = "center";
    g.textBaseline = "middle";
    g.fillText(text, 512, 68);
  });
}

// ---- knockable prop visuals --------------------------------------------------
// One merged geometry per kind, centred on the physics body centre so
// instance matrices are pure pos+quat. Vertex colours carry the detail;
// instance colour tints tires/barrels/crates.

function propGeometry(kind: PropKind): THREE.BufferGeometry {
  switch (kind) {
    case "barrier":
      return new THREE.BoxGeometry(0.45, 0.95, 3.4);
    case "tire":
      return new THREE.TorusGeometry(0.62, 0.32, 10, 18).rotateX(Math.PI / 2);
    case "cone": {
      const base = new THREE.BoxGeometry(0.74, 0.09, 0.74);
      base.translate(0, -0.485, 0);
      const body = new THREE.ConeGeometry(0.42, 1.05, 10);
      const band = new THREE.CylinderGeometry(0.175, 0.275, 0.24, 10);
      band.translate(0, 0.02, 0);
      return mergeParts([
        paintGeo(base, 0xd94f16),
        paintGeo(body, 0xff6a2a),
        paintGeo(band, 0xf5f1e6),
      ]);
    }
    case "crate": {
      const parts: THREE.BufferGeometry[] = [
        paintGeo(new THREE.BoxGeometry(0.92, 0.92, 0.92), 0xb07a45),
      ];
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
          const post = new THREE.BoxGeometry(0.13, 0.97, 0.13);
          post.translate(sx * 0.42, 0, sz * 0.42);
          parts.push(paintGeo(post, 0x7c5334));
        }
      }
      for (const sy of [-1, 1]) {
        const rim = new THREE.BoxGeometry(0.97, 0.13, 0.97);
        rim.translate(0, sy * 0.42, 0);
        parts.push(paintGeo(rim, 0x8a5f38));
      }
      return mergeParts(parts);
    }
    case "barrel": {
      const parts: THREE.BufferGeometry[] = [
        paintGeo(new THREE.CylinderGeometry(0.46, 0.46, 1.1, 12), 0xffffff),
      ];
      for (const sy of [-1, 1]) {
        const rib = new THREE.TorusGeometry(0.465, 0.045, 6, 16).rotateX(Math.PI / 2);
        rib.translate(0, sy * 0.32, 0);
        parts.push(paintGeo(rib, 0xb9c0c6));
      }
      const lid = new THREE.CylinderGeometry(0.4, 0.4, 0.06, 12);
      lid.translate(0, 0.55, 0);
      parts.push(paintGeo(lid, 0xd8dde2));
      return mergeParts(parts);
    }
  }
}

function propMaterial(kind: PropKind): THREE.Material {
  if (kind === "barrier") {
    return new THREE.MeshLambertMaterial({ map: chevronTexture() });
  }
  if (kind === "tire") return lambert(0xffffff);
  return new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true });
}

const PROP_TINTS: Partial<Record<PropKind, number[]>> = {
  tire: [PALETTE.tireRed, PALETTE.cream],
  barrel: [0x2c7be8, 0xe8452c, 0xffc93c, 0x22a8a8],
  crate: [0xffffff, 0xf2e2cc, 0xe6d3b8],
};

function propTint(kind: PropKind, colorIdx: number): THREE.Color | null {
  const tints = PROP_TINTS[kind];
  if (!tints) return null;
  return new THREE.Color(tints[colorIdx % tints.length]!);
}

function chevronTexture(): THREE.CanvasTexture {
  return canvasTexture(256, 128, (g) => {
    g.fillStyle = "#f5f1e6";
    g.fillRect(0, 0, 256, 128);
    g.strokeStyle = "#e8452c";
    g.lineWidth = 26;
    g.lineCap = "round";
    for (const cx of [62, 140]) {
      g.beginPath();
      g.moveTo(cx - 34, 24);
      g.lineTo(cx + 30, 64);
      g.lineTo(cx - 34, 104);
      g.stroke();
    }
  });
}

// ---- cars ------------------------------------------------------------------------
//
// Two model families share one CarVisual contract:
//  - Simon car: Bruno Simon's folio-2025 GLB (MIT) only — the yellow
//    tall off-roader with the roll cage. Loaded once, merged by material
//    and cloned per instance; preloaded when the engine is constructed
//    so it is ready before the garage preview. There is deliberately no
//    procedural stand-in: the car stays hidden until the GLB lands (and
//    the load retries), so it never flashes a different-looking car and
//    then swaps. The GLB ships one wheelContainer; only its
//    wheelCylinder (tire + rim) spins — wheelGuard and wheelSuspension
//    stay static, following body/steering only.
//  - BYD / Fangchengbao cars: streamlined procedural bodies. Each model is
//    a spline-curved side profile (arc roof, flowing hood, rounded tail)
//    extruded across the width with a generous bevel, flank-tapered and
//    smooth-shaded, plus fender haunches, capsule bumpers/light bars and
//    trim merged into one vertex-colored mesh. The Fangchengbao keeps a
//    harder silhouette with smaller corner radii. Geometries are cached
//    and shared; smooth shading + shared materials keep draw calls flat.

export interface CarVisual {
  group: THREE.Group;
  body: THREE.Group;
  spinNodes: Array<{ node: THREE.Object3D; sign: number }>;
  frontPivots: THREE.Object3D[];
  shadow: THREE.Mesh;
  shadowScale: { x: number; z: number };
  setName: (name: string, colorHex: string) => void;
  setNameVisible: (visible: boolean) => void;
  setBubble: (text: string | null) => void;
  setColor: (colorHex: string) => void;
  /** Nitro exhaust flame on/off; fades in/out in updateFlame. */
  setBoosting: (on: boolean) => void;
  /** Advance flame flicker/particles; call every rendered frame. */
  updateFlame: (nowMs: number) => void;
  dispose: () => void;
}

interface ShapeParams {
  length: number;
  width: number;
  clearance: number;
  bodyTop: number;
  hoodY: number;
  noseDrop: number;
  cabinFront: number;
  cabinRear: number;
  roofY: number;
  rearGlass: number;
  roofRails: boolean;
  offroad?: boolean;
  pickup?: boolean;
  wheelR: number;
  wheelbase: number;
  nameY: number;
  /** Exhaust/flame height override (the Simon GLB tail sits high). */
  exhaustY?: number;
}

const SHAPES: Record<CarId, ShapeParams> = {
  // Simon GLB dimensions only (shadow / name plate / exhaust placement);
  // the model itself is the GLB, never a procedural build.
  simon: { length: 3.55, width: 1.94, clearance: 0.74, bodyTop: 1.34, hoodY: 1.28, noseDrop: 0.1, cabinFront: 0.62, cabinRear: -0.95, roofY: 1.98, rearGlass: 0.3, roofRails: false, wheelR: 0.53, wheelbase: 2.35, nameY: 3.05, exhaustY: 1.62 },
  // 方程豹豹5: boxy hard-core off-roader, high clearance, big tires.
  fangchengbao: { length: 4.05, width: 1.95, clearance: 0.36, bodyTop: 1.1, hoodY: 1.06, noseDrop: 0.04, cabinFront: 0.92, cabinRear: -1.62, roofY: 1.74, rearGlass: 0.12, roofRails: true, offroad: true, wheelR: 0.52, wheelbase: 2.65, nameY: 2.6 },
  // BYD 海豹: sleek fastback sedan at normal ride height.
  seal: { length: 4.05, width: 1.96, clearance: 0.2, bodyTop: 0.86, hoodY: 0.82, noseDrop: 0.3, cabinFront: 0.68, cabinRear: -1.35, roofY: 1.36, rearGlass: 0.95, roofRails: false, wheelR: 0.44, wheelbase: 2.62, nameY: 2.15 },
  // BYD 汉: longest + most formal three-box sedan, long hood, short deck.
  han: { length: 4.3, width: 1.86, clearance: 0.2, bodyTop: 0.9, hoodY: 0.88, noseDrop: 0.14, cabinFront: 0.95, cabinRear: -1.15, roofY: 1.46, rearGlass: 0.42, roofRails: false, wheelR: 0.43, wheelbase: 2.85, nameY: 2.3 },
  // BYD 秦PLUS: shortest + narrowest, upright cabin-forward family car.
  qinplus: { length: 3.72, width: 1.68, clearance: 0.21, bodyTop: 0.88, hoodY: 0.82, noseDrop: 0.18, cabinFront: 0.85, cabinRear: -0.92, roofY: 1.47, rearGlass: 0.38, roofRails: false, wheelR: 0.39, wheelbase: 2.42, nameY: 2.3 },
  // BYD 宋PLUS: tall mid-size SUV, near-vertical tail, roof rails.
  songplus: { length: 3.94, width: 1.88, clearance: 0.26, bodyTop: 1.05, hoodY: 1.01, noseDrop: 0.13, cabinFront: 0.95, cabinRear: -1.58, roofY: 1.63, rearGlass: 0.18, roofRails: true, wheelR: 0.46, wheelbase: 2.55, nameY: 2.45 },
  // BYD 元PLUS: compact crossover SUV.
  yuanplus: { length: 3.65, width: 1.8, clearance: 0.24, bodyTop: 1.0, hoodY: 0.96, noseDrop: 0.14, cabinFront: 0.9, cabinRear: -1.38, roofY: 1.55, rearGlass: 0.3, roofRails: true, wheelR: 0.44, wheelbase: 2.35, nameY: 2.38 },
  // BYD 海鸥: short two-box hatchback, tall for its length.
  seagull: { length: 3.1, width: 1.66, clearance: 0.2, bodyTop: 0.9, hoodY: 0.84, noseDrop: 0.18, cabinFront: 0.7, cabinRear: -1.18, roofY: 1.46, rearGlass: 0.22, roofRails: false, wheelR: 0.39, wheelbase: 2.0, nameY: 2.3 },
  // 仰望U9: low, wide electric supercar — the only car with a rear wing.
  // 方程豹鲨鱼 SHARK: boxy double-cab pickup, open cargo bed behind
  // the cab, high clearance and big tires like the Leopard 5.
  shark: { length: 4.45, width: 2.0, clearance: 0.34, bodyTop: 1.12, hoodY: 1.08, noseDrop: 0.05, cabinFront: 0.85, cabinRear: -0.55, roofY: 1.78, rearGlass: 0.14, roofRails: true, pickup: true, wheelR: 0.52, wheelbase: 2.9, nameY: 2.65 },
  yangwangu9: { length: 4.2, width: 2.02, clearance: 0.16, bodyTop: 0.82, hoodY: 0.78, noseDrop: 0.28, cabinFront: 0.72, cabinRear: -1.05, roofY: 1.26, rearGlass: 0.72, roofRails: false, wheelR: 0.45, wheelbase: 2.78, nameY: 2.2 },
};

function extrudedProfile(
  points: Array<[number, number]>,
  depth: number,
  bevel = 0.09,
): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  points.forEach(([x, y], i) => {
    if (i === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  });
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel * 0.92,
    bevelSegments: 4,
    curveSegments: 8,
  });
  geo.translate(0, 0, -depth / 2);
  return geo;
}

/** Sample a Catmull-Rom spline through side-profile control points so
    hood / roof / tail read as continuous arcs, not polygon segments. */
function splineProfile(
  control: Array<[number, number]>,
  samples = 42,
): Array<[number, number]> {
  const curve = new THREE.SplineCurve(
    control.map(([x, y]) => new THREE.Vector2(x, y)),
  );
  return curve.getPoints(samples).map((v) => [v.x, v.y] as [number, number]);
}

/** Weld duplicated vertices and recompute normals: smooth shading over
    the curved shell instead of flat facets. */
function smoothGeo(geo: THREE.BufferGeometry): THREE.BufferGeometry {
  const merged = mergeVertices(geo, 1e-4);
  merged.computeVertexNormals();
  return merged;
}

function paintGeo(geo: THREE.BufferGeometry, color: number): THREE.BufferGeometry {
  const c = new THREE.Color(color);
  const count = geo.getAttribute("position").count;
  const colors = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) colors.set([c.r, c.g, c.b], i * 3);
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return geo;
}

interface ProceduralGeos {
  body: THREE.BufferGeometry;
  cabin: THREE.BufferGeometry;
  trim: THREE.BufferGeometry;
  /** Tire + rim only: the only part that spins around the axle. */
  wheelPair: THREE.BufferGeometry;
  /** Suspension arms, shock, tie rod, caliper, mudflap: never spins;
      front pair only follows the steering pivot. */
  wheelStaticPair: THREE.BufferGeometry;
}

const proceduralCache = new Map<CarId, ProceduralGeos>();

/** Sculpt an extruded profile: taper the flanks toward the top and ends so
 *  the body reads as a lofted shell, not a slab. Flat shading keeps facets. */
function taperFlanks(
  geo: THREE.BufferGeometry,
  y0: number,
  y1: number,
  topTaper: number,
  length: number,
  endTaper: number,
): THREE.BufferGeometry {
  const pos = geo.getAttribute("position");
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const t = Math.min(1, Math.max(0, (y - y0) / Math.max(0.01, y1 - y0)));
    const endT = Math.min(1, Math.max(0, (Math.abs(x) - length * 0.32) / (length * 0.18)));
    pos.setZ(i, pos.getZ(i) * (1 - topTaper * t * t) * (1 - endTaper * endT * endT));
  }
  pos.needsUpdate = true;
  return geo;
}

function proceduralGeos(carId: CarId): ProceduralGeos {
  const cached = proceduralCache.get(carId);
  if (cached) return cached;
  const s = SHAPES[carId];
  const tail = -s.length / 2;
  const nose = s.length / 2;
  const isOffroad = !!s.offroad;
  const isPickup = !!s.pickup;
  const isChunky = isOffroad || isPickup;
  const isSimon = carId === "simon";
  // 比亚迪汉 + 秦PLUS + 仰望U9 are convertibles: no roof panel, no glass
  // cabin — just a raked windshield over an open cockpit
  // (seats/dashboard in trim, sized from each car's cabin parameters).
  const isConvertible = carId === "han" || carId === "qinplus" || carId === "yangwangu9";
  const isSuv = isChunky || carId === "songplus" || carId === "yuanplus";
  const isSeagull = carId === "seagull";

  // Body: spline-curved side profile (rounded tail, flowing deck and
  // hood arc, rolled nose) extruded across the width with a generous
  // bevel, flank-tapered and smooth-shaded — a streamlined shell, not
  // a faceted slab. The off-roader keeps tighter corner radii.
  const bevel = isChunky ? 0.045 : 0.1;
  const bodyTopCurve = splineProfile(
    [
      [tail + 0.06, s.clearance + 0.18],
      [tail - 0.01, s.bodyTop - 0.24],
      [tail + 0.05, s.bodyTop - 0.05],
      [tail + 0.36, s.bodyTop + 0.015],
      [s.cabinRear + s.rearGlass * 0.45, s.bodyTop + 0.035],
      [-0.2, s.hoodY + 0.05],
      [0.45, s.hoodY + 0.035],
      [nose - 0.95, s.hoodY + 0.01],
      [nose - 0.52, s.hoodY - s.noseDrop * 0.42],
      [nose - 0.18, s.hoodY - s.noseDrop * 0.82],
      [nose - 0.02, s.hoodY - s.noseDrop - 0.1],
      [nose - 0.01, s.clearance + 0.3],
    ],
    isChunky ? 26 : 44,
  );
  const bodyMain = smoothGeo(
    taperFlanks(
      extrudedProfile(
        [
          [tail + 0.14, s.clearance],
          ...bodyTopCurve,
          [nose - 0.1, s.clearance + 0.1],
          [nose - 0.38, s.clearance],
        ],
        s.width - 0.24,
        bevel,
      ),
      s.clearance,
      s.bodyTop,
      isChunky ? 0.03 : 0.15,
      s.length,
      isChunky ? 0.02 : 0.12,
    ),
  );
  const bodyParts: THREE.BufferGeometry[] = [bodyMain];
  // Roof panel in body color over the glass cabin.
  const roofFront = s.cabinFront - 0.62;
  const roofRear = s.cabinRear + s.rearGlass;
  const roofLen = roofFront - roofRear;
  const roofCx = (roofFront + roofRear) / 2;
  const roof = smoothGeo(
    extrudedProfile(
      [
        [roofRear - 0.08, s.roofY - 0.055],
        ...splineProfile(
          [
            [roofRear - 0.05, s.roofY - 0.01],
            [roofRear + roofLen * 0.28, s.roofY + 0.045],
            [roofCx, s.roofY + 0.06],
            [roofFront - roofLen * 0.28, s.roofY + 0.04],
            [roofFront + 0.06, s.roofY - 0.015],
          ],
          20,
        ),
        [roofFront + 0.09, s.roofY - 0.055],
      ],
      s.width - 0.52,
      isChunky ? 0.04 : 0.07,
    ),
  );
  if (!isConvertible) bodyParts.push(roof); // 敞篷：no roof panel
  // Fender haunches: flattened ellipsoid brows sitting above each tire
  // crown, behind the tire's outer face, so the full wheel disc stays
  // visible and reads clearly against the flank.
  for (const wx of [s.wheelbase / 2, -s.wheelbase / 2]) {
    for (const side of [-1, 1]) {
      const haunch = new THREE.SphereGeometry(1, 18, 12);
      haunch.scale(s.wheelR * 1.55, s.wheelR * 0.62, 0.15);
      haunch.translate(wx, s.wheelR + 0.36, side * (s.width / 2 - 0.15));
      bodyParts.push(haunch);
    }
  }
  // Rounded capsule bumpers front and rear.
  for (const [bx, by] of [
    [nose - 0.14, s.clearance + 0.24],
    [tail + 0.12, s.clearance + 0.26],
  ] as const) {
    const bumper = new THREE.CapsuleGeometry(0.17, s.width - 0.62, 4, 12).rotateX(Math.PI / 2);
    bumper.scale(1.25, 0.92, 1);
    bumper.translate(bx, by, 0);
    bodyParts.push(bumper);
  }
  // Shark-fin antenna (the U9 keeps a clean roof; the convertibles
  // have no roof to mount one on).
  if (carId !== "yangwangu9" && !isConvertible) {
    const fin = new THREE.ConeGeometry(0.09, 0.24, 4);
    fin.scale(1.8, 1, 0.5);
    fin.translate(roofRear + 0.22, s.roofY + 0.14, 0);
    bodyParts.push(fin);
  }
  if (isPickup) {
    // Cargo bed walls in body color: side rails + tailgate top rail
    // framing the dark bed floor added in the trim kit below.
    const bedFront = s.cabinRear - 0.12;
    const bedLen = bedFront - tail;
    for (const side of [-1, 1]) {
      const wall = new THREE.BoxGeometry(bedLen, 0.3, 0.14);
      wall.translate(tail + bedLen / 2, s.bodyTop + 0.1, side * (s.width / 2 - 0.1));
      bodyParts.push(wall);
      // Body-color mirror caps (the photo truck wears orange mirrors).
      const cap = new THREE.SphereGeometry(1, 14, 10);
      cap.scale(0.16, 0.11, 0.12);
      cap.translate(s.cabinFront - 0.2, s.bodyTop + 0.22, side * (s.width / 2 + 0.12));
      bodyParts.push(cap);
      // Body-color I-bars inside the grille ends.
      const ibar = new THREE.BoxGeometry(0.1, 0.34, 0.16);
      ibar.translate(nose - 0.02, s.hoodY - 0.42, side * s.width * 0.31);
      bodyParts.push(ibar);
    }
    const gate = new THREE.BoxGeometry(0.14, 0.3, s.width - 0.2);
    gate.translate(tail + 0.07, s.bodyTop + 0.1, 0);
    bodyParts.push(gate);
    const bedHead = new THREE.BoxGeometry(0.14, 0.3, s.width - 0.2);
    bedHead.translate(bedFront, s.bodyTop + 0.1, 0);
    bodyParts.push(bedHead);
  }
  const body = mergeParts(bodyParts);

  // Glass cabin: spline arc from rear glass over the roof to the
  // windshield, tapered and smooth-shaded like the body shell.
  // Convertibles keep only the raked windshield panel of that arc.
  const cabinMidY = (s.bodyTop + s.roofY) / 2;
  const shieldBaseX = s.cabinFront - 0.07;
  const shieldTopX = s.cabinFront - 0.43;
  const shieldBaseY = s.bodyTop - 0.06;
  const shieldTopY = s.bodyTop + 0.44;
  const cabin = isConvertible
    ? smoothGeo(
        taperFlanks(
          extrudedProfile(
            [
              [shieldBaseX, shieldBaseY],
              [shieldTopX, shieldTopY],
              [shieldTopX - 0.08, shieldTopY],
              [shieldBaseX - 0.1, shieldBaseY],
            ],
            s.width - 0.5,
            0.02,
          ),
          s.bodyTop,
          shieldTopY,
          0.16,
          s.length,
          0,
        ),
      )
    : smoothGeo(
    taperFlanks(
      extrudedProfile(
        [
          [s.cabinRear, s.bodyTop - 0.06],
          ...splineProfile(
            [
              [s.cabinRear + 0.02, s.bodyTop + 0.02],
              [s.cabinRear + s.rearGlass * 0.45, cabinMidY],
              [s.cabinRear + s.rearGlass * 0.85, s.roofY - 0.09],
              [roofRear + 0.14, s.roofY - 0.01],
              [roofCx, s.roofY + 0.015],
              [roofFront - 0.08, s.roofY - 0.015],
              [s.cabinFront - 0.32, cabinMidY + 0.07],
              [s.cabinFront - 0.08, s.bodyTop + 0.1],
              [s.cabinFront + 0.01, s.bodyTop - 0.03],
            ],
            isChunky ? 24 : 40,
          ),
        ],
        s.width - 0.44,
        isChunky ? 0.04 : 0.085,
      ),
      s.bodyTop,
      s.roofY,
      isChunky ? 0.1 : 0.32,
      s.length,
      0.05,
    ),
  );

  // Trim + lights + details: one vertex-colored mesh.
  const trimParts: THREE.BufferGeometry[] = [];
  const addTrim = (
    w: number, h: number, d: number,
    x: number, y: number, z: number,
    color: number, rotZ = 0,
  ) => {
    const g = new THREE.BoxGeometry(w, h, d);
    if (rotZ) g.applyMatrix4(new THREE.Matrix4().makeRotationZ(rotZ));
    g.translate(x, y, z);
    trimParts.push(paintGeo(g, color));
  };
  const dark = 0x1c2126;
  const chrome = 0xc9d2da;
  const addCapsuleBar = (len: number, r: number, x: number, y: number, z: number, color: number) => {
    const g = new THREE.CapsuleGeometry(r, len, 4, 10).rotateX(Math.PI / 2);
    g.translate(x, y, z);
    trimParts.push(paintGeo(g, color));
  };
  const addEllipsoid = (
    sx: number, sy: number, sz: number,
    x: number, y: number, z: number, color: number,
  ) => {
    const g = new THREE.SphereGeometry(1, 16, 12);
    g.scale(sx, sy, sz);
    g.translate(x, y, z);
    trimParts.push(paintGeo(g, color));
  };
  // Full-width light bars (BYD signature) + headlight clusters.
  addCapsuleBar(s.width * 0.72, 0.05, nose - 0.06, s.hoodY - 0.13, 0, 0xdff4ff);
  addCapsuleBar(s.width * 0.76, 0.055, tail + 0.01, s.bodyTop - 0.15, 0, 0xff2e2e);
  addTrim(0.06, 0.045, s.width * 0.86, tail + 0.03, s.bodyTop - 0.05, 0, chrome);
  const lampScale = isSeagull ? 1.5 : 1;
  for (const side of [-1, 1]) {
    addEllipsoid(0.11, 0.075 * lampScale, 0.2 * lampScale, nose - 0.15, s.hoodY - 0.14, side * s.width * 0.33, 0xbfe6ff);
    addTrim(0.1, 0.05, 0.3, nose - 0.1, s.hoodY - 0.24, side * s.width * 0.34, 0xfff3b0);
    addEllipsoid(0.09, 0.065, 0.18, tail + 0.04, s.bodyTop - 0.16, side * s.width * 0.34, 0xd81f26);
  }
  addTrim(0.08, 0.2, s.width * 0.58, nose - 0.04, s.clearance + 0.27, 0, dark); // grille / intake
  addTrim(0.07, 0.05, s.width * 0.62, nose - 0.05, s.clearance + 0.42, 0, chrome); // grille chrome lip
  addTrim(0.34, 0.1, s.width * 0.78, nose - 0.2, s.clearance + 0.02, 0, isSuv ? 0x9aa3ab : dark); // front lip / skid plate
  addTrim(0.5, 0.1, s.width * 0.72, tail + 0.24, s.clearance + 0.05, 0, isSuv ? 0x9aa3ab : dark); // rear diffuser / skid
  addTrim(0.05, 0.17, 0.52, tail - 0.01, s.bodyTop - 0.42, 0, 0xf4f6f8); // rear plate
  addTrim(0.05, 0.15, 0.46, nose + 0.005, s.clearance + 0.3, 0, 0xf4f6f8); // front plate
  // Sunroof glass inset (convertibles have no roof to inset it in).
  if (!isConvertible) {
    addTrim(roofLen * 0.62, 0.045, s.width - 0.66, (roofFront + roofRear) / 2, s.roofY + 0.055, 0, 0x16222c);
  }
  for (const side of [-1, 1]) {
    const flankZ = side * (s.width / 2 - 0.015);
    // BYD Han: no black side skirt — between its long wheelbase tires
    // the dark bar read as a connecting rod linking the wheels.
    if (!isSimon && carId !== "han") {
      addTrim(s.wheelbase - s.wheelR * 2.2, 0.15, 0.07, 0, s.clearance + 0.04, flankZ, dark); // side skirt, between the wheels only
    }
    // Clean flank: no waistline strip, door cuts, handles, window
    // sill or pillar lines — the side stays one smooth surface.
    // Mirror: stalk + housing + glass.
    addTrim(0.07, 0.05, 0.16, s.cabinFront - 0.2, s.bodyTop + 0.13, side * (s.width / 2 + 0.02), dark);
    addEllipsoid(0.14, 0.085, 0.1, s.cabinFront - 0.2, s.bodyTop + 0.2, side * (s.width / 2 + 0.1), dark);
    addTrim(0.03, 0.11, 0.14, s.cabinFront - 0.32, s.bodyTop + 0.2, side * (s.width / 2 + 0.1), 0x9fc6dd);
    // Charge port flap.
    const port = new THREE.CylinderGeometry(0.09, 0.09, 0.04, 10).rotateX(Math.PI / 2);
    port.translate(tail + 0.55, s.bodyTop - 0.3, flankZ + side * 0.02);
    trimParts.push(paintGeo(port, dark));
    // Wheel arch trim: a dark ring just outside the tire face framing
    // the whole wheel disc.
    for (const wx of [s.wheelbase / 2, -s.wheelbase / 2]) {
      const arch = new THREE.TorusGeometry(s.wheelR + 0.08, isChunky ? 0.1 : 0.055, 10, 24, Math.PI);
      arch.translate(wx, s.wheelR, side * (s.width / 2 + 0.02));
      trimParts.push(paintGeo(arch, dark));
    }
    if (s.roofRails) {
      addTrim(roofLen + 0.12, 0.06, 0.07, (roofFront + roofRear) / 2, s.roofY + 0.11, side * (s.width / 2 - 0.3), 0x3a4046);
      for (const rx of [roofRear + 0.1, roofFront - 0.1]) {
        addTrim(0.09, 0.09, 0.07, rx, s.roofY + 0.05, side * (s.width / 2 - 0.3), 0x3a4046);
      }
    }
  }
  // ---- Per-model face identity (real BYD design cues) --------------------
  if (carId === "seal") {
    // Ocean-X teardrop headlights sweeping back over wide fenders,
    // closed EV nose, full-width tail bar over a finned diffuser.
    for (const side of [-1, 1]) {
      addEllipsoid(0.42, 0.06, 0.14, nose - 0.38, s.hoodY - 0.08, side * s.width * 0.36, 0xbfe6ff);
      addEllipsoid(0.26, 0.045, 0.1, nose - 0.72, s.hoodY - 0.03, side * s.width * 0.4, 0xdff4ff);
      // Deep side skirt blade emphasises the low, wide stance.
      addTrim(s.wheelbase + 0.2, 0.12, 0.1, 0, s.clearance + 0.02, side * (s.width / 2 - 0.01), dark);
    }
    addCapsuleBar(s.width * 0.56, 0.045, nose - 0.08, s.clearance + 0.28, 0, dark);
    addCapsuleBar(s.width * 0.84, 0.065, tail + 0.01, s.bodyTop - 0.13, 0, 0xff2e2e);
    for (let i = -2; i <= 2; i++) {
      addTrim(0.36, 0.18, 0.04, tail + 0.18, 0.14, i * 0.28, dark, 0.25);
    }
  } else if (carId === "han") {
    // Dragon-face chrome brow + tall vertical-slat grille, formal
    // trunk deck with chrome edge and a thick full-width tail bar.
    addCapsuleBar(s.width * 0.84, 0.055, nose - 0.04, s.hoodY - 0.07, 0, chrome);
    for (let i = -5; i <= 5; i++) {
      addTrim(0.05, 0.4, 0.055, nose - 0.05, s.clearance + 0.38, i * 0.12, chrome);
    }
    // Trunk deck slab + chrome lip over the tail bar.
    addTrim(0.72, 0.07, s.width * 0.8, tail + 0.38, s.bodyTop + 0.03, 0, chrome);
    addCapsuleBar(s.width * 0.86, 0.07, tail + 0.01, s.bodyTop - 0.14, 0, 0xff2e2e);
    addCapsuleBar(s.width * 0.86, 0.035, tail + 0.02, s.bodyTop - 0.27, 0, chrome);
  } else if (carId === "qinplus") {
    // Dragon Face: oversized framed grille dominating the narrow nose,
    // headlights fused into its top corners, upright short tail.
    addTrim(0.08, 0.52, s.width * 0.74, nose - 0.05, s.clearance + 0.4, 0, 0x232a31);
    for (let i = -5; i <= 5; i++) {
      addTrim(0.045, 0.46, 0.05, nose - 0.015, s.clearance + 0.4, i * 0.105, chrome);
    }
    addCapsuleBar(s.width * 0.78, 0.05, nose - 0.04, s.clearance + 0.68, 0, chrome);
    for (const side of [-1, 1]) {
      addEllipsoid(0.16, 0.07, 0.17, nose - 0.16, s.hoodY - 0.1, side * s.width * 0.38, 0xdff4ff);
    }
    // Short upright trunk: chrome strip + compact tail bar.
    addTrim(0.4, 0.06, s.width * 0.72, tail + 0.22, s.bodyTop + 0.02, 0, chrome);
    addCapsuleBar(s.width * 0.74, 0.055, tail + 0.01, s.bodyTop - 0.15, 0, 0xff2e2e);
  } else if (carId === "songplus") {
    // Plump SUV: silver skid plate, chunkier light signature.
    addTrim(0.12, 0.22, s.width * 0.7, nose - 0.1, s.clearance + 0.14, 0, 0xb9c2ca);
    addCapsuleBar(s.width * 0.78, 0.06, tail + 0.01, s.bodyTop - 0.12, 0, 0xff2e2e);
  } else if (carId === "yuanplus") {
    // Crossover cladding: thick arch trim.
    for (const side of [-1, 1]) {
      for (const wx of [s.wheelbase / 2, -s.wheelbase / 2]) {
        const clad = new THREE.TorusGeometry(s.wheelR + 0.12, 0.09, 10, 22, Math.PI);
        clad.translate(wx, s.wheelR, side * (s.width / 2 - 0.02));
        trimParts.push(paintGeo(clad, 0x2c333a));
      }
    }
  } else if (carId === "seagull") {
    // Cute two-box: big round lamps, smile intake.
    for (const side of [-1, 1]) {
      addEllipsoid(0.1, 0.13, 0.16, nose - 0.12, s.hoodY - 0.12, side * s.width * 0.32, 0xeaf7ff);
    }
    addCapsuleBar(s.width * 0.46, 0.05, nose - 0.06, s.clearance + 0.26, 0, dark);
  }
  if (isConvertible) {
    // Open cockpit for the 汉 / 秦PLUS / U9 convertibles: dark tub sunk into
    // the beltline, cognac seats, dashboard + screen, steering wheel,
    // A-pillars framing the windshield, speedster humps on the rear
    // deck. All sized from the car's cabin parameters.
    const seat = 0xa06a42;
    const cockpitFront = s.cabinFront - 0.27;
    const cockpitRear = s.cabinRear - 0.05;
    const tubLen = cockpitFront - cockpitRear;
    const tubCx = (cockpitFront + cockpitRear) / 2;
    const seatZ = s.width * 0.23;
    const seatW = s.width * 0.3;
    addTrim(tubLen, 0.1, s.width - 0.4, tubCx, s.bodyTop + 0.02, 0, 0x1a1e24); // cockpit tub
    for (const side of [-1, 1]) {
      // Door-top rail along the cockpit opening.
      addTrim(tubLen, 0.09, 0.09, tubCx, s.bodyTop + 0.08, side * (s.width / 2 - 0.22), dark);
      // A-pillar up the windshield edge + speedster hump behind.
      const pillarLen = Math.hypot(shieldBaseX - shieldTopX, shieldTopY - shieldBaseY) + 0.04;
      const pillarTilt = Math.atan2(shieldBaseX - shieldTopX, shieldTopY - shieldBaseY);
      addTrim(
        0.07, pillarLen, 0.07,
        (shieldBaseX + shieldTopX) / 2, (shieldBaseY + shieldTopY) / 2,
        side * (s.width / 2 - 0.28), dark, pillarTilt,
      );
      addEllipsoid(0.28, 0.09, 0.24, cockpitRear - 0.14, s.bodyTop + 0.05, side * seatZ, 0x23282e);
    }
    addCapsuleBar(s.width - 0.56, 0.035, shieldTopX - 0.04, shieldTopY + 0.01, 0, dark); // windshield header
    // Dashboard + centre screen.
    addTrim(0.32, 0.16, s.width - 0.52, cockpitFront - 0.08, s.bodyTop + 0.1, 0, 0x23282e);
    addTrim(0.05, 0.2, 0.52, cockpitFront - 0.22, s.bodyTop + 0.24, 0, 0x9fd8e8, -0.2);
    // Front seats: cushion, reclined backrest, headrest.
    const cushionX = cockpitFront - 0.62;
    for (const side of [-1, 1]) {
      addTrim(0.52, 0.12, seatW, cushionX, s.bodyTop + 0.06, side * seatZ, seat);
      addTrim(0.14, 0.54, seatW, cushionX - 0.3, s.bodyTop + 0.18, side * seatZ, seat, 0.22);
      addTrim(0.12, 0.17, seatW * 0.62, cushionX - 0.4, s.bodyTop + 0.46, side * seatZ, seat, 0.22);
    }
    if (carId === "yangwangu9") {
      // Two-seat supercar: no rear bench — a vented engine deck fills
      // the space behind the seats, under the wing.
      addTrim(0.9, 0.08, s.width - 0.72, cockpitRear + 0.42, s.bodyTop + 0.04, 0, 0x14181d);
      for (let i = 0; i < 4; i++) {
        addTrim(0.07, 0.05, s.width - 0.92, cockpitRear + 0.16 + i * 0.19, s.bodyTop + 0.09, 0, 0x2c333a);
      }
    } else {
      // Rear bench + headrests.
      addTrim(0.45, 0.12, s.width - 0.62, cockpitRear + 0.38, s.bodyTop + 0.06, 0, seat);
      addTrim(0.13, 0.48, s.width - 0.62, cockpitRear + 0.14, s.bodyTop + 0.2, 0, seat, 0.18);
      for (const side of [-1, 1]) {
        addTrim(0.11, 0.16, 0.3, cockpitRear + 0.08, s.bodyTop + 0.48, side * seatZ, seat, 0.18);
      }
    }
    // Centre console + steering wheel on its column (driver side).
    addTrim(0.7, 0.14, 0.24, cushionX, s.bodyTop + 0.08, 0, dark);
    addTrim(0.3, 0.06, 0.06, cockpitFront - 0.18, s.bodyTop + 0.2, seatZ, dark, -0.3);
    const wheel = new THREE.TorusGeometry(0.17, 0.028, 8, 20).rotateY(Math.PI / 2);
    wheel.applyMatrix4(
      new THREE.Matrix4()
        .makeRotationZ(0.35)
        .setPosition(cockpitFront - 0.34, s.bodyTop + 0.28, seatZ),
    );
    trimParts.push(paintGeo(wheel, dark));
  }
  if (carId === "yangwangu9") {
    // 仰望U9 signature kit (from the reference photos): sharp C-shaped
    // LED headlights wrapping the front corners, deep side intakes,
    // carbon splitter/diffuser, and the big
    // swan-neck rear wing — the only wing in the garage.
    const carbon = 0x14181d;
    for (const side of [-1, 1]) {
      const flankZ = side * (s.width / 2 - 0.015);
      // C-light: top brow sweeping back, vertical drop, lower return.
      addEllipsoid(0.4, 0.05, 0.1, nose - 0.36, s.hoodY - 0.07, side * s.width * 0.36, 0xeaf7ff);
      addTrim(0.07, 0.34, 0.09, nose - 0.14, s.hoodY - 0.26, side * s.width * 0.44, 0xbfe6ff, 0.18);
      addEllipsoid(0.3, 0.045, 0.09, nose - 0.3, s.clearance + 0.3, side * s.width * 0.38, 0xdff4ff);
      // Deep side intake behind the door feeding the rear motor
      // (panel only — no door cut line on the clean flank).
      addTrim(0.62, 0.3, 0.08, -0.92, s.bodyTop - 0.3, flankZ + side * 0.01, carbon, -0.22);
      // Carbon side skirt blade.
      addTrim(s.wheelbase + 0.3, 0.13, 0.12, 0, s.clearance + 0.01, flankZ + side * 0.03, carbon);
    }
    // Wide black front intake + splitter, full-width tail light is
    // already in the shared trim; add the diffuser fins below it.
    addTrim(0.1, 0.3, s.width * 0.78, nose - 0.06, s.clearance + 0.22, 0, carbon);
    addTrim(0.55, 0.06, s.width * 0.9, nose - 0.22, 0.045, 0, carbon);
    for (let i = -2; i <= 2; i++) {
      addTrim(0.42, 0.24, 0.045, tail + 0.2, 0.16, i * 0.3, carbon, 0.3);
    }
    // Big carbon rear wing on swan-neck struts, with endplates and a
    // smaller lower flap — track-spec like the reference photos.
    const wingY = s.bodyTop + 0.56;
    const wing = new THREE.CapsuleGeometry(0.1, s.width * 0.86, 4, 10).rotateX(Math.PI / 2);
    wing.scale(2.3, 0.34, 1);
    wing.applyMatrix4(
      new THREE.Matrix4().makeRotationZ(0.17).setPosition(tail + 0.14, wingY, 0),
    );
    trimParts.push(paintGeo(wing, carbon));
    const flap = new THREE.CapsuleGeometry(0.07, s.width * 0.8, 4, 10).rotateX(Math.PI / 2);
    flap.scale(1.7, 0.36, 1);
    flap.applyMatrix4(
      new THREE.Matrix4().makeRotationZ(0.3).setPosition(tail + 0.02, wingY - 0.17, 0),
    );
    trimParts.push(paintGeo(flap, carbon));
    for (const side of [-1, 1]) {
      // Swan-neck strut: rises from the deck and hooks over the wing.
      const strut = new THREE.BoxGeometry(0.09, 0.72, 0.07);
      strut.applyMatrix4(
        new THREE.Matrix4()
          .makeRotationZ(-0.42)
          .setPosition(tail + 0.38, s.bodyTop + 0.26, side * s.width * 0.24),
      );
      trimParts.push(paintGeo(strut, carbon));
      const endPlate = new THREE.BoxGeometry(0.62, 0.36, 0.045);
      endPlate.applyMatrix4(
        new THREE.Matrix4()
          .makeRotationZ(0.17)
          .setPosition(tail + 0.12, wingY - 0.04, side * s.width * 0.5),
      );
      trimParts.push(paintGeo(endPlate, carbon));
    }
  }
  if (isOffroad) {
    // 方程豹豹5 signature kit: square lamps + light bar, slatted grille,
    // chunky bumpers, roof rack basket, side steps, rear spare tire.
    for (const side of [-1, 1]) {
      addTrim(0.14, 0.24, 0.42, nose - 0.1, s.hoodY - 0.16, side * s.width * 0.34, 0xdff4ff);
      addTrim(0.08, 0.34, 0.07, nose - 0.06, s.hoodY - 0.22, side * s.width * 0.47, 0xfff3b0);
      addTrim(0.12, 0.3, 0.34, tail + 0.04, s.bodyTop - 0.2, side * s.width * 0.36, 0xd81f26);
      // Side step + brackets, protruding past the flank. The step spans
      // only the gap between the tires (with clearance at both ends) —
      // a wheelbase-length board would run across both wheel discs.
      addTrim(s.wheelbase - s.wheelR * 2 - 0.3, 0.09, 0.26, 0, s.clearance - 0.04, side * (s.width / 2 + 0.09), dark);
      for (const bx of [0.48, -0.48]) {
        addTrim(0.12, 0.16, 0.18, bx, s.clearance + 0.05, side * (s.width / 2 + 0.02), dark);
      }
    }
    for (let i = -2; i <= 2; i++) {
      addTrim(0.07, 0.36, 0.08, nose - 0.03, s.hoodY - 0.34, i * 0.19, chrome);
    }
    addTrim(0.24, 0.3, s.width * 0.96, nose - 0.1, s.clearance + 0.16, 0, dark);
    addTrim(0.22, 0.3, s.width * 0.96, tail + 0.08, s.clearance + 0.16, 0, dark);
    addTrim(0.1, 0.12, 0.5, nose + 0.02, s.clearance + 0.1, 0, 0x9aa3ab); // front skid plate
    // Roof rack basket: perimeter rails + crossbars over the roof rails.
    const rackY = s.roofY + 0.19;
    for (const side of [-1, 1]) {
      addTrim(roofLen + 0.24, 0.06, 0.07, (roofFront + roofRear) / 2, rackY, side * (s.width / 2 - 0.3), dark);
    }
    for (let i = 0; i < 5; i++) {
      const rx = roofRear + 0.06 + (roofLen - 0.12) * (i / 4);
      addTrim(0.08, 0.05, s.width - 0.52, rx, rackY - 0.02, 0, 0x3a4046);
    }
    addTrim(0.07, 0.06, s.width - 0.52, roofFront + 0.1, rackY, 0, dark);
    addTrim(0.07, 0.06, s.width - 0.52, roofRear - 0.1, rackY, 0, dark);
    // Externally mounted spare tire on the tailgate.
    const spare = new THREE.TorusGeometry(0.4, 0.17, 10, 22).rotateY(Math.PI / 2);
    spare.translate(tail - 0.18, 1.04, 0.18);
    trimParts.push(paintGeo(spare, 0x1e1e24));
    const spareHub = new THREE.CylinderGeometry(0.25, 0.25, 0.3, 14).rotateZ(Math.PI / 2);
    spareHub.translate(tail - 0.18, 1.04, 0.18);
    trimParts.push(paintGeo(spareHub, 0x3a4046));
    const spareCap = new THREE.CylinderGeometry(0.11, 0.11, 0.34, 10).rotateZ(Math.PI / 2);
    spareCap.translate(tail - 0.18, 1.04, 0.18);
    trimParts.push(paintGeo(spareCap, chrome));
    addTrim(0.16, 0.16, 0.3, tail - 0.02, 1.04, 0.18, dark); // spare carrier
    // Rear access ladder beside the spare.
    for (const lz of [-0.62, -0.34]) {
      addTrim(0.06, 1.05, 0.06, tail - 0.08, 1.0, lz, 0x3a4046);
    }
    for (let i = 0; i < 4; i++) {
      addTrim(0.06, 0.06, 0.34, tail - 0.08, 0.62 + i * 0.26, -0.48, 0x3a4046);
    }
  }
  if (isPickup) {
    // 方程豹鲨鱼 SHARK signature kit (from the user's photo): full-width
    // light bar over a wide black grille with the silver triple-diamond
    // badge, square stacked headlights, black lower bumper with a wide
    // silver skid plate, open cargo bed with roll bar, side steps.
    // Wide black grille panel + horizontal slats.
    addTrim(0.1, 0.42, s.width * 0.72, nose - 0.05, s.hoodY - 0.42, 0, 0x14181d);
    for (let i = 0; i < 3; i++) {
      addTrim(0.04, 0.045, s.width * 0.66, nose + 0.005, s.hoodY - 0.56 + i * 0.14, 0, 0x2c333a);
    }
    // Silver triple-diamond badge, centre of the grille.
    for (const dz of [-0.34, 0, 0.34]) {
      const diamond = new THREE.BoxGeometry(0.07, 0.3, 0.3);
      diamond.applyMatrix4(
        new THREE.Matrix4().makeRotationX(Math.PI / 4).setPosition(nose + 0.02, s.hoodY - 0.42, dz),
      );
      trimParts.push(paintGeo(diamond, chrome));
    }
    for (const side of [-1, 1]) {
      // Square stacked headlight cluster wrapping the corner.
      addTrim(0.14, 0.44, 0.4, nose - 0.1, s.hoodY - 0.34, side * s.width * 0.42, 0xd7dde2);
      addTrim(0.08, 0.3, 0.28, nose - 0.04, s.hoodY - 0.34, side * s.width * 0.42, 0x39424c);
      addTrim(0.06, 0.12, 0.2, nose + 0.005, s.hoodY - 0.27, side * s.width * 0.42, 0xeaf7ff);
      addTrim(0.06, 0.1, 0.2, nose + 0.005, s.hoodY - 0.45, side * s.width * 0.42, 0xfff3b0);
      // Vertical tail lamps on the bed corners.
      addTrim(0.1, 0.42, 0.24, tail + 0.03, s.bodyTop - 0.18, side * s.width * 0.42, 0xd81f26);
      // Side step between the tires only (same rule as the Leopard 5).
      addTrim(s.wheelbase - s.wheelR * 2 - 0.3, 0.09, 0.26, 0, s.clearance - 0.04, side * (s.width / 2 + 0.09), dark);
      for (const bx of [0.55, -0.55]) {
        addTrim(0.12, 0.16, 0.18, bx, s.clearance + 0.05, side * (s.width / 2 + 0.02), dark);
      }
    }
    // Black lower bumper band + wide silver skid plate + black plate.
    addTrim(0.26, 0.34, s.width * 0.98, nose - 0.12, s.clearance + 0.18, 0, 0x1a1e24);
    addTrim(0.3, 0.16, s.width * 0.8, nose - 0.1, s.clearance - 0.06, 0, 0xc9d2da);
    addTrim(0.06, 0.24, 0.62, nose + 0.02, s.clearance + 0.16, 0, 0x0e1116);
    addTrim(0.24, 0.3, s.width * 0.96, tail + 0.08, s.clearance + 0.16, 0, 0x1a1e24);
    // Open cargo bed: dark ribbed floor inside the body-color walls.
    const bedFront = s.cabinRear - 0.12;
    const bedLen = bedFront - tail;
    addTrim(bedLen - 0.24, 0.08, s.width - 0.42, tail + bedLen / 2, s.bodyTop + 0.02, 0, 0x23282e);
    for (let i = 0; i < 5; i++) {
      addTrim(0.09, 0.05, s.width - 0.5, tail + 0.35 + i * (bedLen - 0.7) / 4, s.bodyTop + 0.08, 0, 0x31383f);
    }
    // Roll bar （龙门架） behind the cab.
    for (const side of [-1, 1]) {
      const post = new THREE.CylinderGeometry(0.06, 0.06, 0.85, 8);
      post.applyMatrix4(
        new THREE.Matrix4().makeRotationZ(0.18).setPosition(bedFront - 0.05, s.bodyTop + 0.5, side * (s.width / 2 - 0.22)),
      );
      trimParts.push(paintGeo(post, dark));
    }
    const rollTop = new THREE.CylinderGeometry(0.06, 0.06, s.width - 0.4, 8).rotateX(Math.PI / 2);
    rollTop.translate(bedFront - 0.13, s.bodyTop + 0.92, 0);
    trimParts.push(paintGeo(rollTop, dark));
    // Tailgate handle strip.
    addTrim(0.06, 0.09, 0.7, tail - 0.02, s.bodyTop - 0.12, 0, chrome);
  }
  const trim = mergeParts(trimParts);

  // Spinning wheel pair: tire, sidewall ring, brake disc, rim, cap.
  // Nothing else belongs in here — suspension linkage lives in the
  // static pair below so it can never rotate with the wheel.
  const wheelParts: THREE.BufferGeometry[] = [];
  const tireWidth = isChunky || isSimon ? 0.44 : 0.34;
  for (const side of [-1, 1]) {
    // Tire outer face sits proud of the body flank so the whole wheel
    // disc is visible, never buried behind the shell.
    const z = side * (s.width / 2 - 0.12);
    const tire = new THREE.CylinderGeometry(s.wheelR, s.wheelR, tireWidth, isChunky ? 18 : 20).rotateX(Math.PI / 2);
    tire.translate(0, 0, z);
    wheelParts.push(paintGeo(tire, 0x1e1e24));
    if (isChunky || isSimon) {
      // Chunky all-terrain tread blocks around the circumference.
      for (let i = 0; i < 14; i++) {
        const tread = new THREE.BoxGeometry(0.17, 0.09, tireWidth + 0.04);
        tread.translate(0, s.wheelR + 0.015, 0);
        tread.applyMatrix4(new THREE.Matrix4().makeRotationZ((i / 14) * Math.PI * 2));
        tread.translate(0, 0, z);
        wheelParts.push(paintGeo(tread, 0x26262e));
      }
    }
    const sidewall = new THREE.TorusGeometry(s.wheelR * 0.8, s.wheelR * 0.17, 8, 22);
    sidewall.translate(0, 0, z + side * (tireWidth / 2 - 0.04));
    wheelParts.push(paintGeo(sidewall, 0x363c44));
    const disc = new THREE.CylinderGeometry(s.wheelR * 0.52, s.wheelR * 0.52, tireWidth - 0.06, 16).rotateX(Math.PI / 2);
    disc.translate(0, 0, z);
    wheelParts.push(paintGeo(disc, 0xaab3bb));
    const rimLip = new THREE.TorusGeometry(s.wheelR * 0.64, 0.045, 6, 22);
    rimLip.translate(0, 0, z + side * (tireWidth / 2 + 0.01));
    wheelParts.push(paintGeo(rimLip, isOffroad ? 0x8a7a5c : 0xe8edf2));
    // Wheel design per model: seal aero disc, han fine multi-spoke,
    // qin/song twin-five, yuan turbine, seagull four-petal, bao chunky.
    const spokeSpec: Record<string, { count: number; twin: boolean; width: number; aero?: boolean }> = {
      seal: { count: 5, twin: false, width: 0.3, aero: true },
      han: { count: 12, twin: false, width: 0.08 },
      qinplus: { count: 5, twin: true, width: 0.21 },
      songplus: { count: 5, twin: true, width: 0.19 },
      yuanplus: { count: 5, twin: false, width: 0.26 },
      seagull: { count: 4, twin: false, width: 0.3 },
      fangchengbao: { count: 6, twin: false, width: 0.24 },
      simon: { count: 5, twin: true, width: 0.17 },
      yangwangu9: { count: 5, twin: false, width: 0.2 },
      shark: { count: 6, twin: false, width: 0.26 },
    };
    const specW = spokeSpec[carId] ?? spokeSpec.simon!;
    if (specW.aero) {
      const aeroDisc = new THREE.CylinderGeometry(s.wheelR * 0.62, s.wheelR * 0.62, 0.05, 24).rotateX(Math.PI / 2);
      aeroDisc.translate(0, 0, z + side * (tireWidth / 2 - 0.03));
      wheelParts.push(paintGeo(aeroDisc, 0x2c333a));
    }
    for (let i = 0; i < specW.count; i++) {
      for (const off of specW.twin ? [-0.16, 0.16] : [0]) {
        const spoke = new THREE.BoxGeometry(s.wheelR * 1.1, s.wheelR * specW.width, 0.12);
        spoke.translate(s.wheelR * 0.28, 0, 0);
        spoke.applyMatrix4(
          new THREE.Matrix4().makeRotationZ((i / specW.count) * Math.PI * 2 + off + (carId === "yuanplus" ? 0.35 : 0)),
        );
        spoke.translate(0, 0, z + side * (tireWidth / 2));
        wheelParts.push(paintGeo(spoke, isOffroad ? 0x6b5a43 : 0xe8edf2));
      }
    }
    const cap = new THREE.CylinderGeometry(s.wheelR * 0.22, s.wheelR * 0.22, tireWidth + 0.08, 12).rotateX(Math.PI / 2);
    cap.translate(0, 0, z);
    wheelParts.push(paintGeo(cap, isOffroad ? 0xa08a64 : 0xf2f5f8));
  }
  const wheelPair = mergeParts(wheelParts);

  // Static wheel pair: upper/lower suspension arms, shock absorber, tie
  // rod, brake caliper and mudflap. Rendered outside the spin node; the
  // front pair sits in the steering pivot so it only yaws with steering.
  const staticParts: THREE.BufferGeometry[] = [];
  const addStatic = (
    w: number, h: number, d: number,
    x: number, y: number, z: number,
    color: number,
  ) => {
    const g = new THREE.BoxGeometry(w, h, d);
    g.translate(x, y, z);
    staticParts.push(paintGeo(g, color));
  };
  for (const side of [-1, 1]) {
    const z = side * (s.width / 2 - 0.12);
    const innerZ = z - side * 0.2;
    // BYD Han: no exposed black suspension linkage beside the tires
    // (arms / tie rod / shock below) — clean wheel faces only.
    if (carId !== "han") {
      addStatic(0.13, 0.09, 0.46, 0.02, -0.1, innerZ, 0x2c333a); // lower arm
      addStatic(0.11, 0.07, 0.42, 0.0, s.wheelR * 0.42, innerZ, 0x2c333a); // upper arm
      addStatic(0.52, 0.05, 0.06, -0.3, 0.02, innerZ, 0x454e57); // tie rod
    }
    addStatic(0.17, 0.22, 0.2, -s.wheelR * 0.44, s.wheelR * 0.2, z, 0xc93a2e); // caliper, behind the spokes
    addStatic(0.05, 0.36, tireWidth + 0.06, -s.wheelR - 0.1, -s.wheelR * 0.32, z, 0x1c2126); // mudflap
    if (isSimon) {
      // Tall exposed linkage struts from hub up into the raised body,
      // like the GLB buggy's suspension.
      const strutTop = s.clearance - s.wheelR + 0.3;
      const strutH = strutTop + 0.1;
      for (const sx of [0.15, -0.15]) {
        addStatic(0.13, strutH, 0.13, sx, strutTop - strutH / 2, innerZ + side * 0.04, 0x2c333a);
      }
      addStatic(0.44, 0.09, 0.1, 0, strutTop - 0.18, innerZ + side * 0.04, 0x454e57); // cross brace
    }
    if (carId !== "han") {
      const shock = new THREE.CylinderGeometry(0.045, 0.045, s.wheelR * 1.25, 8);
      shock.applyMatrix4(new THREE.Matrix4().makeRotationX(side * 0.42));
      shock.translate(-0.14, s.wheelR * 0.48, innerZ);
      staticParts.push(paintGeo(shock, isOffroad ? 0xd8542e : 0x3a4046));
      const spring = new THREE.TorusGeometry(0.085, 0.028, 6, 12).rotateX(Math.PI / 2);
      spring.translate(-0.14, s.wheelR * 0.62, innerZ - side * 0.05);
      staticParts.push(paintGeo(spring, 0x59636c));
    }
  }
  const wheelStaticPair = mergeParts(staticParts);

  const geos = { body, cabin, trim, wheelPair, wheelStaticPair };
  proceduralCache.set(carId, geos);
  return geos;
}

// ---- Rim face patterns -------------------------------------------------------
// Every car wears its own procedurally drawn rim face: a canvas texture on
// a disc just outside the spokes, parented into the spin node so the
// pattern rotates with the wheel and stays readable at speed. Ten cars,
// ten faces: sharingan tomoe, rinnegan rings, pentagram, swirl vortex,
// honeycomb, blade spokes, snowflake, taiji, gear, shark teeth.

type WheelPattern =
  | "pentagram"
  | "gear"
  | "swirl"
  | "taiji"
  | "rinnegan"
  | "honeycomb"
  | "blade"
  | "snowflake"
  | "sharingan"
  | "sharkfin";

const WHEEL_PATTERN: Record<CarId, WheelPattern> = {
  simon: "pentagram",
  fangchengbao: "gear",
  seal: "swirl",
  han: "taiji",
  qinplus: "rinnegan",
  songplus: "honeycomb",
  yuanplus: "blade",
  seagull: "snowflake",
  yangwangu9: "sharingan",
  shark: "sharkfin",
};

function drawWheelPattern(g: CanvasRenderingContext2D, pattern: WheelPattern): void {
  const C = 128;
  const disc = (x: number, y: number, r: number, fill: string | CanvasGradient) => {
    g.beginPath();
    g.arc(x, y, r, 0, Math.PI * 2);
    g.fillStyle = fill;
    g.fill();
  };
  const ring = (r: number, w: number, stroke: string) => {
    g.beginPath();
    g.arc(C, C, r, 0, Math.PI * 2);
    g.lineWidth = w;
    g.strokeStyle = stroke;
    g.stroke();
  };
  const radial = (inner: string, outer: string) => {
    const gr = g.createRadialGradient(C, C, 8, C, C, C);
    gr.addColorStop(0, inner);
    gr.addColorStop(1, outer);
    return gr;
  };
  const spoke = (count: number, draw: (i: number) => void) => {
    for (let i = 0; i < count; i++) {
      g.save();
      g.translate(C, C);
      g.rotate((i / count) * Math.PI * 2);
      draw(i);
      g.restore();
    }
  };

  // Shared rim base under every face.
  disc(C, C, C, radial("#3a4149", "#14181d"));

  switch (pattern) {
    case "sharingan": {
      // 写轮眼: red iris, black ring + pupil, three tomoe.
      disc(C, C, 114, radial("#e01a22", "#7a060d"));
      ring(88, 8, "#16090b");
      disc(C, C, 27, "#16090b");
      spoke(3, () => {
        g.translate(0, -58);
        g.rotate(Math.PI / 2);
        g.fillStyle = "#16090b";
        g.beginPath();
        g.arc(0, 0, 16, 0, Math.PI * 2);
        g.fill();
        g.beginPath();
        g.moveTo(9, -13);
        g.quadraticCurveTo(36, -8, 32, 24);
        g.quadraticCurveTo(17, 8, 1, 15);
        g.closePath();
        g.fill();
      });
      break;
    }
    case "rinnegan": {
      // 轮回眼: lavender iris, concentric rings; dots so rotation reads.
      disc(C, C, 114, radial("#cbbfdd", "#8d7ba8"));
      for (const r of [96, 74, 52, 32]) ring(r, 7, "#4a3a63");
      spoke(6, () => disc(0, -85, 7, "#4a3a63"));
      disc(C, C, 15, "#3a2c50");
      break;
    }
    case "pentagram": {
      disc(C, C, 114, radial("#232c4a", "#10162a"));
      ring(98, 6, "#f5c518");
      g.beginPath();
      for (let i = 0; i <= 5; i++) {
        const a = -Math.PI / 2 + (i * 4 * Math.PI) / 5;
        const x = C + Math.cos(a) * 86;
        const y = C + Math.sin(a) * 86;
        if (i === 0) g.moveTo(x, y);
        else g.lineTo(x, y);
      }
      g.lineWidth = 10;
      g.lineJoin = "round";
      g.strokeStyle = "#f5c518";
      g.stroke();
      disc(C, C, 14, "#f5c518");
      disc(C, C, 6, "#10162a");
      break;
    }
    case "swirl": {
      // 旋风涡纹: six curved turbine blades over deep teal.
      disc(C, C, 114, radial("#0e5a6d", "#07303d"));
      spoke(6, (i) => {
        g.beginPath();
        g.moveTo(0, 0);
        g.quadraticCurveTo(54, -40, 98, -8);
        g.quadraticCurveTo(50, 18, 0, 0);
        g.fillStyle = i % 2 ? "rgba(127,231,220,0.92)" : "rgba(232,255,251,0.95)";
        g.fill();
      });
      disc(C, C, 21, "#e8fffb");
      disc(C, C, 10, "#0e5a6d");
      break;
    }
    case "honeycomb": {
      disc(C, C, 114, radial("#4a3208", "#241a04"));
      g.save();
      g.beginPath();
      g.arc(C, C, 112, 0, Math.PI * 2);
      g.clip();
      const hr = 21;
      const hex = (x: number, y: number, fill: string | null) => {
        g.beginPath();
        for (let i = 0; i < 6; i++) {
          const a = (i / 6) * Math.PI * 2 + Math.PI / 6;
          const px = x + Math.cos(a) * hr;
          const py = y + Math.sin(a) * hr;
          if (i === 0) g.moveTo(px, py);
          else g.lineTo(px, py);
        }
        g.closePath();
        if (fill) {
          g.fillStyle = fill;
          g.fill();
        }
        g.lineWidth = 5;
        g.strokeStyle = "#ffb703";
        g.stroke();
      };
      for (let row = -4; row <= 4; row++) {
        for (let col = -4; col <= 4; col++) {
          const x = C + col * hr * 1.74 + (row % 2 ? hr * 0.87 : 0);
          const y = C + row * hr * 1.5;
          hex(x, y, row === 0 && col === 0 ? "#ffb703" : "rgba(255,183,3,0.13)");
        }
      }
      g.restore();
      break;
    }
    case "blade": {
      // 刀锋辐条: five swept silver blades, red hub ring.
      disc(C, C, 114, radial("#2c333a", "#12161b"));
      spoke(5, () => {
        g.beginPath();
        g.moveTo(12, -14);
        g.lineTo(100, -32);
        g.lineTo(108, -2);
        g.lineTo(28, 17);
        g.closePath();
        g.fillStyle = "#dfe6ee";
        g.fill();
        g.beginPath();
        g.moveTo(88, -27);
        g.lineTo(100, -32);
        g.lineTo(108, -2);
        g.lineTo(96, -4);
        g.closePath();
        g.fillStyle = "#c8102e";
        g.fill();
      });
      disc(C, C, 25, "#1a1f26");
      ring(25, 4, "#c8102e");
      disc(C, C, 8, "#dfe6ee");
      break;
    }
    case "snowflake": {
      disc(C, C, 114, radial("#1d4e6b", "#0d2c40"));
      g.lineCap = "round";
      spoke(6, () => {
        g.strokeStyle = "#eaf7ff";
        g.lineWidth = 9;
        g.beginPath();
        g.moveTo(0, -16);
        g.lineTo(0, -100);
        g.stroke();
        g.lineWidth = 7;
        for (const y of [-56, -80]) {
          g.beginPath();
          g.moveTo(0, y);
          g.lineTo(-23, y - 21);
          g.moveTo(0, y);
          g.lineTo(23, y - 21);
          g.stroke();
        }
        disc(0, -104, 7, "#bfe6ff");
      });
      disc(C, C, 17, "#bfe6ff");
      disc(C, C, 8, "#1d4e6b");
      break;
    }
    case "taiji": {
      disc(C, C, 114, "#f4f1e8");
      g.beginPath();
      g.arc(C, C, 104, -Math.PI / 2, Math.PI / 2);
      g.closePath();
      g.fillStyle = "#20242a";
      g.fill();
      disc(C, C - 52, 52, "#20242a");
      disc(C, C + 52, 52, "#f4f1e8");
      disc(C, C - 52, 13, "#f4f1e8");
      disc(C, C + 52, 13, "#20242a");
      ring(104, 5, "#20242a");
      break;
    }
    case "sharkfin": {
      // 鲨齿: deep-sea disc, white teeth ring pointing in, silver
      // shark fin sweeping across the hub.
      disc(C, C, 116, radial("#1e5a7a", "#0b2c42"));
      spoke(18, () => {
        g.fillStyle = "#f4f8fa";
        g.beginPath();
        g.moveTo(-13, -116);
        g.lineTo(13, -116);
        g.lineTo(0, -82);
        g.closePath();
        g.fill();
      });
      ring(80, 6, "#9fd4e8");
      // Fin: curved triangle rising from the lower hub.
      g.fillStyle = "#d7dee6";
      g.beginPath();
      g.moveTo(C - 52, C + 44);
      g.quadraticCurveTo(C - 6, C - 66, C + 40, C - 58);
      g.quadraticCurveTo(C + 14, C - 6, C + 30, C + 44);
      g.closePath();
      g.fill();
      g.fillStyle = "#f04a24";
      disc(C, C + 44, 15, "#f04a24");
      break;
    }
    case "gear": {
      // 齿轮: twelve teeth, lightening holes, orange hub.
      spoke(12, () => {
        g.fillStyle = "#9aa7b4";
        g.fillRect(-13, -117, 26, 32);
      });
      disc(C, C, 97, radial("#c3ccd6", "#7d8896"));
      ring(97, 5, "#5c6672");
      spoke(5, () => disc(0, -58, 17, "#20262e"));
      disc(C, C, 31, "#2c333a");
      spoke(5, () => disc(0, -21, 5, "#d7dee6"));
      disc(C, C, 13, "#ff7a2a");
      break;
    }
  }

  // Polished lip ring over the face edge, same on every car.
  ring(120, 11, "#d7dee6");
  ring(113, 3, "rgba(255,255,255,0.35)");
}

const wheelPatternMats = new Map<CarId, THREE.MeshStandardMaterial>();

function wheelPatternMaterial(carId: CarId): THREE.MeshStandardMaterial {
  let mat = wheelPatternMats.get(carId);
  if (mat) return mat;
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  drawWheelPattern(canvas.getContext("2d")!, WHEEL_PATTERN[carId]);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  mat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.32, metalness: 0.25 });
  wheelPatternMats.set(carId, mat);
  return mat;
}

const wheelPatternGeos = new Map<CarId, THREE.BufferGeometry>();

/** Pattern discs for both wheels of one axle, in wheel-pair space (hub at
    origin), sitting just outside the spoke faces. */
function wheelPatternPairGeo(carId: CarId): THREE.BufferGeometry {
  let geo = wheelPatternGeos.get(carId);
  if (geo) return geo;
  const s = SHAPES[carId];
  const tireWidth = s.offroad || carId === "simon" ? 0.44 : 0.34;
  const discs: THREE.BufferGeometry[] = [];
  for (const side of [-1, 1]) {
    const d = new THREE.CircleGeometry(s.wheelR * 0.66, 36);
    if (side < 0) d.rotateY(Math.PI);
    d.translate(0, 0, side * (s.width / 2 - 0.12) + side * (tireWidth / 2 + 0.062));
    discs.push(d);
  }
  geo = mergeParts(discs);
  wheelPatternGeos.set(carId, geo);
  return geo;
}

// ---- Simon GLB templates -----------------------------------------------------------

const simonTemplates = new Map<CarId, Promise<THREE.Group>>();

function prepGeo(geo: THREE.BufferGeometry, matrix: THREE.Matrix4): THREE.BufferGeometry {
  const g = geo.clone();
  g.applyMatrix4(matrix);
  for (const name of Object.keys(g.attributes)) {
    if (name !== "position" && name !== "normal" && name !== "uv") g.deleteAttribute(name);
  }
  if (!g.getAttribute("uv")) {
    const count = g.getAttribute("position").count;
    g.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(count * 2), 2));
  }
  if (!g.getAttribute("normal")) g.computeVertexNormals();
  return g;
}

interface MergedPart {
  geo: THREE.BufferGeometry;
  material: THREE.Material;
  painted: boolean;
}

function mergeByMaterial(parts: MergedPart[]): THREE.Mesh[] {
  const groups = new Map<string, MergedPart[]>();
  for (const part of parts) {
    const key = `${part.material.uuid}|${part.painted ? "painted" : "plain"}`;
    const list = groups.get(key) ?? [];
    list.push(part);
    groups.set(key, list);
  }
  const meshes: THREE.Mesh[] = [];
  for (const list of groups.values()) {
    const first = list[0]!;
    const mesh = new THREE.Mesh(mergeParts(list.map((p) => p.geo)), first.material);
    mesh.userData.painted = first.painted;
    meshes.push(mesh);
  }
  return meshes;
}

function buildSimonTemplate(root: THREE.Object3D, targetLength: number, carId: CarId): THREE.Group {
  root.updateMatrixWorld(true);
  let chassis: THREE.Object3D | null = null;
  let wheelContainer: THREE.Object3D | null = null;
  root.traverse((node) => {
    if (!chassis && node.name.startsWith("chassis")) chassis = node;
    if (!wheelContainer && node.name.startsWith("wheelContainer")) wheelContainer = node;
  });
  if (!chassis || !wheelContainer) throw new Error("Simon GLB missing chassis/wheel nodes");
  const chassisNode: THREE.Object3D = chassis;
  const wheelNode: THREE.Object3D = wheelContainer;

  const inner = new THREE.Group();
  const chassisParts: MergedPart[] = [];
  chassisNode.traverse((node) => {
    if (node instanceof THREE.Mesh) {
      const geo = prepGeo(node.geometry, node.matrixWorld);
      // Original tall-buggy proportions, body settled just a touch
      // lower to meet the slightly shortened linkage (see below).
      geo.translate(0, -0.15, 0);
      chassisParts.push({
        geo,
        material: node.material as THREE.Material,
        painted: node.name.startsWith("bodyPainted"),
      });
    }
  });
  for (const mesh of mergeByMaterial(chassisParts)) inner.add(mesh);

  // One wheel assembly in the GLB -> mirror into a pair, reuse front/rear.
  // The raw GLB is a tall buggy on stilts and stays that way; only the
  // middle linkage is shortened a little.
  // Only the tire + rim (wheel / wheelPainted under wheelCylinder) may
  // spin. wheelGuard (mudguard) and wheelSuspension (linkage) are static:
  // they follow the body and, at the front, the steering yaw — never the
  // wheel's rotation around its axle.
  const invWheel = new THREE.Matrix4().copy(wheelNode.matrixWorld).invert();
  const spinParts: MergedPart[] = [];
  const staticParts: MergedPart[] = [];
  wheelNode.traverse((node) => {
    if (node instanceof THREE.Mesh) {
      const local = new THREE.Matrix4().multiplyMatrices(invWheel, node.matrixWorld);
      const base = prepGeo(node.geometry, local);
      if (node.name.startsWith("wheelSuspension")) {
        // Linkage spans y 0.47..1.48 in wheel-local units. Shorten it
        // just a little (x0.85, anchored at the hub end) and settle the
        // chassis by the same 0.15 units so the strut still meets it.
        base.translate(0, -0.468, 0);
        base.scale(1, 0.85, 1);
        base.translate(0, 0.468, 0);
      }
      const left = base.clone();
      left.translate(0, 0, -0.699);
      const right = base.clone();
      right.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI));
      right.translate(0, 0, 0.699);
      const painted = node.name.startsWith("wheelPainted");
      const spins = painted || /^wheel(\.|$)/.test(node.name);
      const bucket = spins ? spinParts : staticParts;
      bucket.push({ geo: left, material: node.material as THREE.Material, painted });
      bucket.push({ geo: right, material: node.material as THREE.Material, painted });
    }
  });
  const spinMeshes = mergeByMaterial(spinParts);
  const staticMeshes = mergeByMaterial(staticParts);
  // Rim face pattern discs over the GLB wheels, sized from the spin
  // geometry itself so they land on the outer tire faces; they join
  // spinMeshes so the rear clone gets them too.
  {
    const spinBox = new THREE.Box3();
    for (const mesh of spinMeshes) {
      mesh.geometry.computeBoundingBox();
      if (mesh.geometry.boundingBox) spinBox.union(mesh.geometry.boundingBox);
    }
    const size = spinBox.getSize(new THREE.Vector3());
    const center = spinBox.getCenter(new THREE.Vector3());
    const discR = (Math.min(size.x, size.y) / 2) * 0.64;
    const discs: THREE.BufferGeometry[] = [];
    for (const side of [-1, 1]) {
      const d = new THREE.CircleGeometry(discR, 36);
      if (side < 0) d.rotateY(Math.PI);
      d.translate(center.x, center.y, side * (size.z / 2 + 0.012));
      discs.push(d);
    }
    const patternMesh = new THREE.Mesh(mergeParts(discs), wheelPatternMaterial(carId));
    patternMesh.userData.painted = false;
    spinMeshes.push(patternMesh);
  }
  const cloneMeshes = (meshes: THREE.Mesh[]) =>
    meshes.map((mesh) => {
      const copy = new THREE.Mesh(mesh.geometry, mesh.material);
      copy.userData.painted = mesh.userData.painted;
      return copy;
    });
  const wheelY = wheelNode.position.y;
  const wheelX = Math.abs(wheelNode.position.x);

  const steerPivot = new THREE.Group();
  steerPivot.name = "steerPivot";
  steerPivot.position.set(wheelX, wheelY, 0);
  const spinFront = new THREE.Group();
  spinFront.name = "spinFront";
  for (const mesh of spinMeshes) spinFront.add(mesh);
  steerPivot.add(spinFront);
  const staticFront = new THREE.Group();
  staticFront.name = "wheelStaticFront";
  for (const mesh of staticMeshes) staticFront.add(mesh);
  steerPivot.add(staticFront);
  inner.add(steerPivot);

  const rearGroup = new THREE.Group();
  rearGroup.name = "rearWheelGroup";
  rearGroup.position.set(-wheelX, wheelY, 0);
  const spinRear = new THREE.Group();
  spinRear.name = "spinRear";
  for (const mesh of cloneMeshes(spinMeshes)) spinRear.add(mesh);
  rearGroup.add(spinRear);
  const staticRear = new THREE.Group();
  staticRear.name = "wheelStaticRear";
  for (const mesh of cloneMeshes(staticMeshes)) staticRear.add(mesh);
  rearGroup.add(staticRear);
  inner.add(rearGroup);

  // Normalize: target length, centered on x/z, wheels on the ground.
  const box = new THREE.Box3().setFromObject(inner);
  const size = box.getSize(new THREE.Vector3());
  inner.scale.setScalar(targetLength / size.x);
  const scaled = new THREE.Box3().setFromObject(inner);
  inner.position.set(
    -(scaled.min.x + scaled.max.x) / 2,
    -scaled.min.y,
    -(scaled.min.z + scaled.max.z) / 2,
  );
  const template = new THREE.Group();
  template.add(inner);
  return template;
}

function loadSimonTemplate(carId: CarId): Promise<THREE.Group> {
  let pending = simonTemplates.get(carId);
  if (!pending) {
    const spec = carById(carId);
    const url = spec.glb!;
    // Bytes come through the IndexedDB model cache (conditional
    // revalidation on every load, so a replaced model file reaches
    // every player instead of hiding behind the host's 7-day HTTP
    // cache). If cached bytes ever fail to parse, evict them and
    // refetch once before giving up to the caller's retry loop.
    pending = (async () => {
      const loader = new GLTFLoader();
      const first = await loadModelBytes(url);
      try {
        const gltf = await loader.parseAsync(first.bytes, "");
        return buildSimonTemplate(gltf.scene, spec.length, carId);
      } catch (err) {
        // Only cached bytes get the evict-and-refetch treatment; a
        // fresh download that fails to parse is a real error for the
        // caller's retry loop, not a cache problem.
        if (first.source !== "indexeddb") throw err;
        await evictCachedModel(url);
        const { bytes } = await loadModelBytes(url, { bypassCache: true });
        const gltf = await loader.parseAsync(bytes, "");
        return buildSimonTemplate(gltf.scene, spec.length, carId);
      }
    })();
    // A failed load may succeed later (network back); don't cache rejection.
    pending.catch(() => simonTemplates.delete(carId));
    simonTemplates.set(carId, pending);
  }
  return pending;
}

/** Start fetching the Simon GLB early (engine construction) so the
    garage preview shows the real car immediately instead of waiting
    on the network after the player picks it. With the IndexedDB cache
    warm this is a 304 revalidation plus a local read. */
export function preloadSimonCar(): void {
  void loadSimonTemplate("simon").catch(() => undefined);
}

/** Warm every car model up front: the Simon GLB via the IndexedDB
    cache, and the procedural cars' shared geometries / wheel patterns
    built during idle time. A remote player spawning mid-race then
    never pays a first-build hitch (or a model download) at the exact
    moment their car should appear — the visual is ready the frame
    their identity is known. */
export function preloadCarModels(): void {
  preloadSimonCar();
  const warm = () => {
    for (const spec of CARS) {
      if (spec.glb) continue;
      proceduralGeos(spec.id);
      wheelPatternMaterial(spec.id);
      wheelPatternPairGeo(spec.id);
    }
  };
  const ric = (
    window as unknown as {
      requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => void;
    }
  ).requestIdleCallback;
  if (ric) ric(warm, { timeout: 3000 });
  else window.setTimeout(warm, 600);
}

// ---- createCar ---------------------------------------------------------------------

let shadowGeo: THREE.BufferGeometry | null = null;

// Nitro flame shared geometry: unit cone (tip +y, scaled per layer) and
// the exhaust pipe every car wears whether boosting or not.
let flameConeGeo: THREE.BufferGeometry | null = null;
let exhaustGeo: THREE.BufferGeometry | null = null;
let exhaustMat: THREE.Material | null = null;
const FLAME_PARTICLES = 28;

export function createCar(colorHex: string, rawCarId: CarId = "seal"): CarVisual {
  const carId = resolveCarId(rawCarId, "seal");
  const spec = carById(carId);
  const shape = SHAPES[carId];
  const group = new THREE.Group();
  const body = new THREE.Group();
  group.add(body);
  const model = new THREE.Group();
  body.add(model);

  let currentColor = colorHex;
  let disposed = false;
  const instanceMats = new Set<THREE.Material>();
  const paintMats: Array<THREE.MeshLambertMaterial | THREE.MeshStandardMaterial> = [];
  const spinNodes: CarVisual["spinNodes"] = [];
  const frontPivots: THREE.Object3D[] = [];

  const clearModel = () => {
    model.clear();
    spinNodes.length = 0;
    frontPivots.length = 0;
    paintMats.length = 0;
    for (const mat of instanceMats) mat.dispose();
    instanceMats.clear();
  };

  const buildProcedural = () => {
    clearModel();
    const geos = proceduralGeos(carId);
    const bodyMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(currentColor),
      roughness: 0.27,
      metalness: 0.14,
      flatShading: false,
    });
    const cabinMat = new THREE.MeshStandardMaterial({
      color: 0x16222c,
      roughness: 0.16,
      metalness: 0.35,
      transparent: true,
      opacity: 0.92,
      flatShading: false,
    });
    const trimMat = new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: false });
    const wheelMat = new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: false });
    instanceMats.add(bodyMat).add(cabinMat).add(trimMat).add(wheelMat);
    paintMats.push(bodyMat);
    model.add(new THREE.Mesh(geos.body, bodyMat));
    model.add(new THREE.Mesh(geos.cabin, cabinMat));
    model.add(new THREE.Mesh(geos.trim, trimMat));
    // Front: steering pivot yaws the whole assembly; only the tire/rim
    // mesh inside spins. Suspension linkage + mudflap stay static.
    const pivot = new THREE.Group();
    pivot.name = "steerPivot";
    pivot.position.set(shape.wheelbase / 2, shape.wheelR, 0);
    const frontWheels = new THREE.Mesh(geos.wheelPair, wheelMat);
    frontWheels.name = "spinFront";
    pivot.add(frontWheels);
    const frontStatic = new THREE.Mesh(geos.wheelStaticPair, wheelMat);
    frontStatic.name = "wheelStaticFront";
    pivot.add(frontStatic);
    model.add(pivot);
    const rearGroup = new THREE.Group();
    rearGroup.name = "rearWheelGroup";
    rearGroup.position.set(-shape.wheelbase / 2, shape.wheelR, 0);
    const rearWheels = new THREE.Mesh(geos.wheelPair, wheelMat);
    rearWheels.name = "spinRear";
    rearGroup.add(rearWheels);
    const rearStatic = new THREE.Mesh(geos.wheelStaticPair, wheelMat);
    rearStatic.name = "wheelStaticRear";
    rearGroup.add(rearStatic);
    model.add(rearGroup);
    // Rim face pattern discs ride inside the spin nodes, so the face
    // rotates with the tire.
    const patternGeo = wheelPatternPairGeo(carId);
    const patternMat = wheelPatternMaterial(carId);
    frontWheels.add(new THREE.Mesh(patternGeo, patternMat));
    rearWheels.add(new THREE.Mesh(patternGeo, patternMat));
    if (carId === "fangchengbao") {
      // The tailgate spare wears the same gear face.
      const spareFace = new THREE.Mesh(
        new THREE.CircleGeometry(0.25, 32).rotateY(-Math.PI / 2),
        patternMat,
      );
      spareFace.position.set(-shape.length / 2 - 0.36, 1.04, 0.18);
      model.add(spareFace);
    }
    spinNodes.push({ node: frontWheels, sign: 1 }, { node: rearWheels, sign: 1 });
    frontPivots.push(pivot);
    model.traverse((node) => {
      if (node instanceof THREE.Mesh) node.castShadow = true;
    });
  };

  if (!spec.glb) {
    buildProcedural();
  } else {
    // Simon is GLB-only: no procedural stand-in is ever built, so the
    // car cannot flash one version and then swap to another. The body
    // (model + exhaust/flame) stays hidden until the GLB lands; the
    // shadow and name plate still mark its place. A failed load
    // retries with backoff instead of substituting a different car.
    body.visible = false;
    const load = (attempt: number): void => {
      loadSimonTemplate(carId)
        .then((template) => {
          if (disposed) return;
          clearModel();
          const instance = template.clone(true);
          instance.traverse((node) => {
            if (node instanceof THREE.Mesh) node.castShadow = true;
            if (node instanceof THREE.Mesh && node.userData.painted) {
              const mat = (node.material as THREE.MeshStandardMaterial).clone();
              mat.color.set(currentColor);
              node.material = mat;
              instanceMats.add(mat);
              paintMats.push(mat);
            }
          });
          model.add(instance);
          const steer = instance.getObjectByName("steerPivot");
          const spinF = instance.getObjectByName("spinFront");
          const spinR = instance.getObjectByName("spinRear");
          if (steer) frontPivots.push(steer);
          if (spinF) spinNodes.push({ node: spinF, sign: 1 });
          if (spinR) spinNodes.push({ node: spinR, sign: 1 });
          body.visible = true;
        })
        .catch((err) => {
          if (disposed) return;
          if (attempt < 4) {
            setTimeout(() => {
              if (!disposed) load(attempt + 1);
            }, 800 * (attempt + 1));
          } else {
            console.warn(`Simon GLB load failed for ${carId} after retries`, err);
          }
        });
    };
    load(0);
  }

  if (!shadowGeo) shadowGeo = new THREE.PlaneGeometry(2, 2).rotateX(-Math.PI / 2);
  const shadow = new THREE.Mesh(
    shadowGeo,
    new THREE.MeshBasicMaterial({
      map: blobShadowTexture(),
      transparent: true,
      depthWrite: false,
    }),
  );
  shadow.position.y = 0.04;
  const shadowScale = { x: shape.length / 2 + 0.3, z: shape.width / 2 + 0.25 };
  shadow.scale.set(shadowScale.x, 1, shadowScale.z);
  shadow.renderOrder = 2;
  group.add(shadow);

  // Name plate sprite.
  const nameCanvas = document.createElement("canvas");
  nameCanvas.width = 384;
  nameCanvas.height = 96;
  const nameTex = new THREE.CanvasTexture(nameCanvas);
  nameTex.colorSpace = THREE.SRGBColorSpace;
  nameTex.anisotropy = maxAnisotropy;
  const nameSprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: nameTex, transparent: true, depthWrite: false }),
  );
  nameSprite.scale.set(2.7, 0.68, 1);
  nameSprite.position.y = shape.nameY;
  group.add(nameSprite);

  // Speech / emoji bubble sprite.
  const bubbleCanvas = document.createElement("canvas");
  bubbleCanvas.width = 192;
  bubbleCanvas.height = 192;
  const bubbleTex = new THREE.CanvasTexture(bubbleCanvas);
  bubbleTex.colorSpace = THREE.SRGBColorSpace;
  bubbleTex.anisotropy = maxAnisotropy;
  const bubbleSprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: bubbleTex, transparent: true, depthWrite: false }),
  );
  bubbleSprite.scale.set(1.45, 1.45, 1);
  bubbleSprite.position.y = shape.nameY + 1.15;
  bubbleSprite.visible = false;
  group.add(bubbleSprite);

  // ---- Nitro exhaust flame -------------------------------------------------
  // Twin exhaust pipes at the tail (always visible) + layered additive
  // cones (orange outer, blue mid, pale core) and a small particle jet,
  // shown only while boosting. Parented to `body`, not `model`, so
  // clearModel can never delete it, and it follows body
  // roll as well as the car's heading/pitch. Local axes: +x nose, -x tail.
  if (!flameConeGeo) flameConeGeo = new THREE.ConeGeometry(1, 1, 10, 1, true);
  if (!exhaustGeo) exhaustGeo = new THREE.CylinderGeometry(0.07, 0.08, 0.28, 10);
  if (!exhaustMat) {
    exhaustMat = new THREE.MeshStandardMaterial({
      color: 0x2b2f36,
      roughness: 0.45,
      metalness: 0.7,
    });
  }
  const tailX = -shape.length / 2;
  const exhaustY = shape.exhaustY ?? shape.clearance + 0.15;
  const exhaustZ = shape.width * 0.3;
  const flameMats = [
    new THREE.MeshBasicMaterial({
      color: 0xff7a2a, transparent: true, opacity: 0.5,
      blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
    }),
    new THREE.MeshBasicMaterial({
      color: 0x2ea8ff, transparent: true, opacity: 0.75,
      blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
    }),
    new THREE.MeshBasicMaterial({
      color: 0xd8f4ff, transparent: true, opacity: 0.9,
      blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
    }),
  ];
  const flameBaseOpacity = flameMats.map((m) => m.opacity);
  // [length, radius] per layer, longest/orange outermost.
  const flameLayers: Array<[number, number]> = [
    [1.25, 0.19],
    [0.85, 0.125],
    [0.5, 0.07],
  ];
  const flameGroups: THREE.Group[] = [];
  for (const side of [-1, 1]) {
    const pipe = new THREE.Mesh(exhaustGeo, exhaustMat);
    pipe.rotation.z = Math.PI / 2;
    pipe.position.set(tailX + 0.03, exhaustY, side * exhaustZ);
    body.add(pipe);
    const flame = new THREE.Group();
    flame.position.set(tailX - 0.1, exhaustY, side * exhaustZ);
    flameLayers.forEach(([len, radius], i) => {
      const cone = new THREE.Mesh(flameConeGeo!, flameMats[i]!);
      cone.rotation.z = Math.PI / 2; // cone tip (+y) -> -x, pointing back
      cone.position.x = -len / 2;
      cone.scale.set(radius, len, radius);
      cone.renderOrder = 6;
      flame.add(cone);
    });
    flame.visible = false;
    body.add(flame);
    flameGroups.push(flame);
  }
  // Particle jet: sparks stream backwards from both pipes in car-local
  // space, blue at birth cooling to orange. One Points draw per car,
  // updated only while the flame is visible.
  const particlePos = new Float32Array(FLAME_PARTICLES * 3);
  const particleCol = new Float32Array(FLAME_PARTICLES * 3);
  const particleVel = new Float32Array(FLAME_PARTICLES * 3);
  const particleLife = new Float32Array(FLAME_PARTICLES);
  const spawnParticle = (i: number, randomAge: boolean) => {
    const side = i % 2 === 0 ? -1 : 1;
    particlePos[i * 3] = tailX - 0.12;
    particlePos[i * 3 + 1] = exhaustY + (Math.random() - 0.5) * 0.07;
    particlePos[i * 3 + 2] = side * exhaustZ + (Math.random() - 0.5) * 0.07;
    particleVel[i * 3] = -(6.5 + Math.random() * 4.5);
    particleVel[i * 3 + 1] = (Math.random() - 0.35) * 1.1;
    particleVel[i * 3 + 2] = (Math.random() - 0.5) * 1.4;
    particleLife[i] = randomAge ? Math.random() * 0.24 : 0.16 + Math.random() * 0.14;
    const blue = Math.random() < 0.55;
    particleCol[i * 3] = blue ? 0.35 : 1;
    particleCol[i * 3 + 1] = blue ? 0.75 : 0.5;
    particleCol[i * 3 + 2] = blue ? 1 : 0.16;
  };
  for (let i = 0; i < FLAME_PARTICLES; i++) spawnParticle(i, true);
  const particleGeo = new THREE.BufferGeometry();
  particleGeo.setAttribute("position", new THREE.BufferAttribute(particlePos, 3));
  particleGeo.setAttribute("color", new THREE.BufferAttribute(particleCol, 3));
  const particleMat = new THREE.PointsMaterial({
    size: 0.15,
    vertexColors: true,
    transparent: true,
    opacity: 0.9,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    sizeAttenuation: true,
  });
  const flameParticles = new THREE.Points(particleGeo, particleMat);
  flameParticles.renderOrder = 7;
  flameParticles.visible = false;
  flameParticles.frustumCulled = false;
  body.add(flameParticles);

  let boosting = false;
  let flameIntensity = 0; // 0..1, eased toward boosting for pop-free on/off
  let flameLastAt = 0;
  const flamePhase = Math.random() * Math.PI * 2;

  return {
    group,
    body,
    spinNodes,
    frontPivots,
    shadow,
    shadowScale,
    setName(name, color) {
      const g = nameCanvas.getContext("2d")!;
      g.clearRect(0, 0, 384, 96);
      g.font = "bold 44px system-ui, sans-serif";
      const w = Math.min(360, g.measureText(name).width + 64);
      const x = (384 - w) / 2;
      g.fillStyle = "rgba(20,32,43,0.72)";
      g.beginPath();
      g.roundRect(x, 14, w, 68, 34);
      g.fill();
      g.fillStyle = color;
      g.beginPath();
      g.arc(x + 34, 48, 15, 0, Math.PI * 2);
      g.fill();
      g.fillStyle = "#f5f1e6";
      g.textAlign = "center";
      g.textBaseline = "middle";
      g.fillText(name, 384 / 2 + 16, 50, w - 70);
      nameTex.needsUpdate = true;
    },
    setNameVisible(visible) {
      nameSprite.visible = visible;
    },
    setBubble(text) {
      if (!text) {
        bubbleSprite.visible = false;
        return;
      }
      const g = bubbleCanvas.getContext("2d")!;
      g.clearRect(0, 0, 192, 192);
      g.fillStyle = "rgba(255,255,255,0.95)";
      g.beginPath();
      g.arc(96, 84, 72, 0, Math.PI * 2);
      g.fill();
      g.beginPath();
      g.moveTo(78, 142);
      g.lineTo(114, 142);
      g.lineTo(92, 182);
      g.closePath();
      g.fill();
      g.fillStyle = "#14202b";
      g.textAlign = "center";
      g.textBaseline = "middle";
      const isEmoji = [...text].length <= 2 && !/[\u4e00-\u9fff]/.test(text);
      g.font = isEmoji ? "88px system-ui, sans-serif" : "bold 54px system-ui, sans-serif";
      g.fillText(text, 96, 90);
      bubbleTex.needsUpdate = true;
      bubbleSprite.visible = true;
    },
    setColor(color) {
      currentColor = color;
      for (const mat of paintMats) mat.color.set(color);
    },
    setBoosting(on) {
      boosting = on;
    },
    updateFlame(nowMs) {
      const dt = flameLastAt ? Math.min(0.05, (nowMs - flameLastAt) / 1000) : 0.016;
      flameLastAt = nowMs;
      // Fast attack, slightly softer release: flame is gone ~90ms after
      // the nitro button is released, with no one-frame pop either way.
      const rate = boosting ? 14 : 11;
      flameIntensity += ((boosting ? 1 : 0) - flameIntensity) * Math.min(1, rate * dt);
      if (!boosting && flameIntensity < 0.02) flameIntensity = 0;
      const visible = flameIntensity > 0.02;
      for (const flame of flameGroups) flame.visible = visible;
      flameParticles.visible = visible;
      if (!visible) return;
      const t = nowMs / 1000;
      flameGroups.forEach((flame, gi) => {
        // Two incommensurate sines per pipe: length flickers like a real
        // jet instead of pulsing in lockstep across every car.
        const flicker =
          0.88 +
          0.16 * Math.sin(t * 47 + flamePhase + gi * 2.1) +
          0.1 * Math.sin(t * 83 + flamePhase * 1.7 + gi * 4.3);
        flame.scale.set(
          Math.max(0.05, flicker * flameIntensity),
          flameIntensity * (1.06 - 0.12 * flicker),
          flameIntensity * (1.06 - 0.12 * flicker),
        );
      });
      flameMats.forEach((mat, i) => {
        mat.opacity = flameBaseOpacity[i]! * flameIntensity;
      });
      particleMat.opacity = 0.9 * flameIntensity;
      for (let i = 0; i < FLAME_PARTICLES; i++) {
        particleLife[i]! -= dt;
        if (particleLife[i]! <= 0) {
          if (boosting) spawnParticle(i, false);
          else particlePos[i * 3 + 1] = -10; // park dead sparks underground
          continue;
        }
        particlePos[i * 3]! += particleVel[i * 3]! * dt;
        particlePos[i * 3 + 1]! += particleVel[i * 3 + 1]! * dt;
        particlePos[i * 3 + 2]! += particleVel[i * 3 + 2]! * dt;
      }
      particleGeo.attributes.position!.needsUpdate = true;
      particleGeo.attributes.color!.needsUpdate = true;
    },
    dispose() {
      disposed = true;
      for (const mat of flameMats) mat.dispose();
      particleMat.dispose();
      particleGeo.dispose();
      for (const mat of instanceMats) mat.dispose();
      (shadow.material as THREE.Material).dispose();
      nameTex.dispose();
      bubbleTex.dispose();
      (nameSprite.material as THREE.Material).dispose();
      (bubbleSprite.material as THREE.Material).dispose();
    },
  };
}
