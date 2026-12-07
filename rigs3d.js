/* The camera rigs of the paper in 3D, with their virtual cameras. Same scene as the release video
   (cars, frusta and the split into virtual cameras), drawn on demand: nothing runs while the figure is still. */
import * as THREE from 'three';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

const D2R = Math.PI / 180;
const INK = 0x475569, BLUE = 0x2563EB, CAR = 0xE3E9EF, GLASS = 0x5C7688, TYRE = 0x1E293B;
const IMGW = 1.5;                                          // width of every image plane (m): the depth of a frustum is its focal length
const TH = 20 * D2R, TV = Math.atan(Math.tan(TH) / 2);     // half field of view of a virtual camera (40 deg wide; the demo below uses the 44.4 deg of the training config)
const DVF = 1.15;                                          // distance of the virtual image planes (m), the same for every camera
const GX = 11, GZ = 10;                                    // spacing of the rigs: forward, lateral (m)

/* [name, [length, width, centre forward of the origin, lateral], cameras [x forward, y left, yaw deg, horizontal fov deg], {car height, camera height, body}]
   x, y, yaw and fov come from the calibration files. The camera heights are approximate, except for nuScenes. */
const RIGS = [
  ['nuPlan', [5.176, 2.022, 1.461, 0], [[-0.49, 0.01, 179.7, 72.2], [1.66, -0.01, -0.2, 72.2], [1.64, 0.14, 54.9, 72.2], [1.30, 0.64, 111.6, 72.2], [-0.49, 0.54, 140.9, 72.2], [1.63, -0.16, -55.2, 72.2], [1.27, -0.63, -111.7, 72.2], [-0.49, -0.51, -141.2, 72.2]], { h: 1.5, z: 1.62 }],
  ['Argoverse 2', [4.869, 1.852, 1.339, 0], [[1.63, 0, 0.2, 47.1], [1.54, 0.2, 45.2, 62.6], [1.55, -0.2, -44.9, 62.6], [1.30, 0.27, 99.3, 62.6], [1.31, -0.27, -99.1, 62.6], [1.10, 0.12, 153.2, 62.6], [1.10, -0.13, -153, 62.6], [1.62, 0.25, 0, 62.6], [1.63, -0.25, 0.5, 62.5]], { h: 1.45, z: 1.62 }],
  ['Waymo', [5.176, 2.022, 1.461, 0], [[1.54, -0.02, 0.2, 50], [1.50, 0.09, 44.7, 50], [1.49, -0.10, -44.6, 50], [1.43, 0.12, 89.9, 50], [1.43, -0.12, -90, 50.1]], { h: 1.75, z: 2.1, type: 'van' }],
  ['KITTI-360', [4.775, 1.82, 1.387, -0.32], [[1.58, 0, 0, 103.7], [1.60, -0.60, 1.2, 103.7]], { h: 1.45, z: 1.55, aspect: 1408 / 376 }],
  ['nuScenes', [4.084, 1.73, 1.385, 0], [[1.72, 0, 0, 65.1], [1.58, 0.5, 55.3, 64.9], [1.58, -0.5, -57.6, 65], [1.05, 0.48, 108.6, 65], [1.06, -0.47, -112.5, 65.2], [0.06, 0.01, 179.5, 90.1]], { h: 1.56, z: 1.5 }],
  ['NCore', [5.207, 2.121, 1.397, 0], [[1.89, -0.04, -0.1, 119.5], [2.57, 0.92, 67, 119.6], [2.55, -0.93, -66.8, 119.7], [2.10, 1.03, 152, 69.5], [2.07, -1.01, -151.8, 69.4], [1.84, -0.10, 0.1, 28.6], [0.16, 0.31, 179.9, 29.3]], { h: 1.5, z: 1.55 }],
  ['PandaSet', [5.176, 2.022, 1.461, 0], [[0.88, 0, -1.6, 52], [1.57, 0.62, 55.9, 91.8], [1.50, -0.62, -59.6, 91.8], [0.60, 0.54, 89.7, 91.8], [0.60, -0.69, -90.4, 92.3], [-0.22, 0, 179.9, 91.5]], { h: 1.6, z: 1.85, type: 'van' }],
  ['PCCR Rig 1', [5.176, 2.022, 0, 0], [[2.36, 0, 0, 65], [1.09, -0.99, -41, 65], [-0.22, -0.74, -90, 65], [-1.57, -0.99, -135, 65], [-2.44, 0, 180, 65], [-1.63, 0.99, 135, 65], [-0.20, 0.78, 90, 65], [1.23, 0.95, 43, 65]], { h: 1.7, z: 1.2, type: 'van' }],
  ['PCCR Rig 9', [6.0, 2.55, 1.1, 0], [[3.98, 0, 0, 120], [3.46, 0, 0, 75], [3.32, -1.56, -67.5, 75], [3.62, -1.40, -142.5, 75], [1.76, 0, 180, 75], [3.66, 1.38, 140.5, 75], [3.36, 1.52, 65, 75]], { h: 3.1, z: 2.6, type: 'truck' }],
];

/* ---------- cars ---------- */
function extrude(pts, width, color, opts = {}) {
  const s = new THREE.Shape(pts.map(([x, y]) => new THREE.Vector2(x, y)));
  const b = opts.bevel ?? 0.07;
  const g = new THREE.ExtrudeGeometry(s, { depth: width - 2 * b, bevelEnabled: true, bevelThickness: b, bevelSize: b, bevelSegments: 3, curveSegments: 4 });
  g.translate(0, 0, -(width - 2 * b) / 2);
  const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color, roughness: opts.rough ?? 0.6, metalness: 0.0 }));
  m.castShadow = true; return m;
}
function makeCar(L, Wd, Hc, type) {
  const g = new THREE.Group(), a = L / 2;
  const wheels = (xs, r) => xs.forEach((x) => [-1, 1].forEach((s) => {
    const w = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 0.26, 28), new THREE.MeshStandardMaterial({ color: TYRE, roughness: 0.9 }));
    w.rotation.x = Math.PI / 2; w.position.set(x, r, s * (Wd / 2 - 0.15)); w.castShadow = true; g.add(w);
  }));
  if (type === 'truck') {
    g.add(extrude([[a - 1.9, 0.5], [a - 1.9, Hc - 0.5], [a - 1.5, Hc - 0.35], [a - 0.25, Hc - 0.35], [a - 0.05, Hc - 1.3], [a, 1.0], [a, 0.5]], Wd - 0.1, CAR));
    g.add(extrude([[a - 1.45, Hc - 1.45], [a - 1.45, Hc - 0.5], [a - 0.3, Hc - 0.5], [a - 0.1, Hc - 1.45]], Wd - 0.06, GLASS, { bevel: 0.03, rough: 0.25 }));
    g.add(extrude([[-a, 0.75], [-a, Hc], [a - 2.0, Hc], [a - 2.0, 0.75]], Wd, 0xEDF1F5));
    wheels([a - 1.0, -a + 1.3], 0.48);
  } else {
    const van = type === 'van', belt = van ? 1.02 : 0.92;
    g.add(extrude([[-a + 0.08, 0.28], [-a, 0.6], [-a + 0.04, belt], [a * 0.5, belt], [a - 0.22, belt - 0.14], [a, 0.62], [a - 0.06, 0.28]], Wd, CAR));
    const r0 = van ? -a + 0.12 : -a + 0.55, r1 = van ? -a + 0.32 : -a * 0.52, f1 = van ? a * 0.2 : a * 0.1, f0 = van ? a * 0.6 : a * 0.5;
    const y0 = belt - 0.04, yg = Hc - 0.13, k = (yg - y0) / (Hc - y0), o = 0.035;
    g.add(extrude([[r0, y0], [r1, Hc], [f1, Hc], [f0, y0]], Wd - 0.24, CAR, { bevel: 0.06 }));
    g.add(extrude([[r0 - o, y0 + 0.05], [r0 + (r1 - r0) * k - o, yg], [f0 + (f1 - f0) * k + o, yg], [f0 + o, y0 + 0.05]], Wd - 0.19, GLASS, { bevel: 0.06, rough: 0.25 }));
    wheels([a * 0.6, -a * 0.58], 0.34);
  }
  return g;
}

/* ---------- geometry of one rig, in the rig frame ---------- */
const e2t = (x, y, z) => new THREE.Vector3(x, z, -y);     // ego (x forward, y left, z up) -> three (X forward, Y up, Z right)
function camPose(x, y, z, yaw) {                           // level camera looking along yaw (deg, counter-clockwise from forward)
  const m = new THREE.Matrix4().makeRotationY(yaw * D2R - Math.PI / 2); m.setPosition(e2t(x, y, z)); return m;
}
function rotYP(psi, phi) {                                 // virtual -> source camera (x right, y down, z forward)
  const c = Math.cos(psi), s = Math.sin(psi), c2 = Math.cos(phi), s2 = Math.sin(phi);
  return [[c, s * s2, s * c2], [0, c2, -s2], [-s, c * s2, c * c2]];
}
function fanCentres(lo, hi, half) {                        // centres of the virtual cameras that cover [lo, hi]
  const n = Math.max(1, Math.ceil(((hi - lo) / 2 - 0.05 * D2R) / half));
  return n === 1 ? [(lo + hi) / 2] : Array.from({ length: n }, (_, i) => lo + half + (hi - half - lo - half) * i / (n - 1));
}
function fatLines(n, color, width, mats) {
  const g = new LineSegmentsGeometry(); g.setPositions(new Float32Array(6 * n));
  const m = new LineMaterial({ color, linewidth: width, transparent: true, opacity: 1 }); mats.push(m);
  const l = new LineSegments2(g, m); l.frustumCulled = false; return l;
}
const setSeg = (line, arr) => { const d = line.geometry.attributes.instanceStart.data; d.array.set(arr); d.needsUpdate = true; };
function fill(n, color) {
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(9 * n), 3));
  const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false }));
  m.frustumCulled = false; return m;
}

function buildRig([name, [L, Wd, cf, cl], cams, o], mats) {
  const root = new THREE.Group();
  const body = makeCar(L, Wd, o.h, o.type); body.position.copy(e2t(cf, cl, 0)); root.add(body);
  const rays = [], border = [], sides = [], planes = [], PA = [], PB = [], pts = [];
  const push = (arr, ...vs) => vs.forEach((v) => arr.push(v.x, v.y, v.z));
  cams.forEach(([x, y, yaw, fov]) => {
    const M = camPose(x, y, o.z, yaw), d = IMGW / (2 * Math.tan(fov * D2R / 2)), w = IMGW / 2, h = IMGW / (o.aspect || 16 / 9) / 2;
    const apex = new THREE.Vector3().applyMatrix4(M);
    const c = [[-w, -h], [w, -h], [w, h], [-w, h]].map(([a, b]) => new THREE.Vector3(a, b, -d).applyMatrix4(M));
    c.forEach((p, i) => { push(rays, apex, p); push(border, p, c[(i + 1) % 4]); push(sides, apex, p, c[(i + 1) % 4]); pts.push(p.clone()); });
    push(planes, c[0], c[1], c[2], c[0], c[2], c[3]);
    const hf = Math.atan(w / d), vf = Math.atan(h / d);
    fanCentres(-vf, vf, TV).forEach((phi, r) => fanCentres(-hf, hf, TH).forEach((psi, q) => {
      const R = rotYP(psi, phi), k = DVF * (1 + 0.012 * ((r + q) % 2));
      const a = [], b = [];
      [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([sx, sy]) => {
        const X = sx * Math.tan(TH), Y = sy * Math.tan(TV);
        const vx = R[0][0] * X + R[0][1] * Y + R[0][2], vy = R[1][0] * X + R[1][1] * Y + R[1][2], vz = R[2][0] * X + R[2][1] * Y + R[2][2];
        a.push(new THREE.Vector3(d * vx / vz, -d * vy / vz, -d * 0.995).applyMatrix4(M));       // on the image plane of the camera
        b.push(new THREE.Vector3(k * vx, -k * vy, -k * vz).applyMatrix4(M));                    // on the image plane of the virtual camera
      });
      PA.push(a); PB.push(b); b.forEach((p) => pts.push(p.clone()));
    }));
  });
  const a = L / 2;
  for (const sx of [-a, a]) for (const sy of [-Wd / 2, Wd / 2]) for (const z of [0, o.h]) pts.push(e2t(cf + sx, cl + sy, z));
  const box = pts.slice(-8);
  const mk = (arr, color, width) => { const l = fatLines(arr.length / 6, color, width, mats); setSeg(l, arr); root.add(l); return l; };
  const mf = (arr, color) => { const m = fill(arr.length / 9, color); m.geometry.attributes.position.array.set(arr); root.add(m); return m; };
  const nRays = mk(rays, INK, 1.3), nBorder = mk(border, INK, 1.8), nSides = mf(sides, INK), nPlanes = mf(planes, INK);
  const n = PA.length, vBorder = fatLines(4 * n, BLUE, 1.3, mats), vFill = fill(2 * n, BLUE); root.add(vFill, vBorder);
  const seg = new Float32Array(24 * n), tri = vFill.geometry.attributes.position.array, P = [0, 1, 2, 3].map(() => new THREE.Vector3());
  function morph(m) {                                       // m = 0: the cameras, m = 1: their virtual cameras
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < 4; j++) P[j].lerpVectors(PA[i][j], PB[i][j], m);
      for (let j = 0; j < 4; j++) { const p = P[j], q = P[(j + 1) % 4]; seg.set([p.x, p.y, p.z, q.x, q.y, q.z], 24 * i + 6 * j); }
      [0, 1, 2, 0, 2, 3].forEach((j, t) => tri.set([P[j].x, P[j].y, P[j].z], 18 * i + 3 * t));
    }
    setSeg(vBorder, seg); vFill.geometry.attributes.position.needsUpdate = true;
    const out = 1 - Math.min(1, m / 0.6), inn = Math.min(1, Math.max(0, (m - 0.15) / 0.6));
    nRays.material.opacity = 0.25 + 0.6 * out; nBorder.material.opacity = 0.9 * out; nBorder.visible = out > 0.01;
    nSides.material.opacity = 0.05 * out; nPlanes.material.opacity = 0.16 * out;
    vBorder.material.opacity = 0.95 * inn; vBorder.visible = inn > 0.01; vFill.material.opacity = 0.16 * inn;
  }
  return { name, root, morph, pts, box, nCam: cams.length, nVirt: n };
}

/* ---------- the figure ---------- */
export function init(el) {
  const canvas = el.querySelector('canvas'), labels = el.querySelector('.labels');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });   // throws without WebGL: the caller shows the flat figure
  renderer.setClearColor(0xffffff); renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(26, 16 / 9, 1, 600);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xDDE4EA, 2.1));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(-18, 40, -22); sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -30, right: 30, top: 30, bottom: -30, near: 1, far: 120 });
  sun.shadow.bias = -0.0004; sun.shadow.radius = 4; scene.add(sun);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new THREE.ShadowMaterial({ opacity: 0.14 }));
  ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);

  const mats = [], bounds = [];
  const rigs = RIGS.map((r, i) => {
    const rig = buildRig(r, mats); rig.root.position.set((1 - Math.floor(i / 3)) * GX, 0, (i % 3 - 1) * GZ); scene.add(rig.root);
    rig.root.updateMatrixWorld(true);
    rig.pts.forEach((p) => p.applyMatrix4(rig.root.matrixWorld)); bounds.push(...rig.pts);
    rig.el = document.createElement('div'); rig.el.className = 'lab'; labels.appendChild(rig.el);
    rig.morph(0); return rig;
  });
  const bb = new THREE.Box3().setFromPoints(bounds), tgt = bb.getCenter(new THREE.Vector3()); tgt.y = 0.9;

  let w = 0, h = 0, az = null, elv = 48 * D2R, m = 0, mTo = 0, dirty = true, raf = 0;
  const v = new THREE.Vector3(), dir = new THREE.Vector3();
  const pan = new THREE.Vector3(), eye = new THREE.Vector3(), up = new THREE.Vector3();
  function aim(R) { eye.copy(tgt).add(pan); camera.position.copy(eye).addScaledVector(dir, R); camera.lookAt(eye); camera.updateMatrixWorld(); }
  function fit(side, top, bot) {                            // the closest camera that keeps every rig and its label in view
    let lo = 12, hi = 400;
    for (let i = 0; i < 18; i++) {
      const R = (lo + hi) / 2; aim(R);
      let ok = true;
      for (const p of bounds) { v.copy(p).project(camera); if (Math.abs(v.x) > side || v.y > top || v.y < bot) { ok = false; break; } }
      if (ok) hi = R; else lo = R;
    }
    aim(hi); return hi;
  }
  function frame() {
    dir.set(Math.cos(elv) * Math.cos(az), Math.sin(elv), Math.cos(elv) * Math.sin(az));
    const side = 1 - 2 * 14 / w, top = 1 - 2 * 8 / h, bot = -1 + 2 * 40 / h;
    pan.set(0, 0, 0);
    for (let k = 0; k < 3; k++) {                           // centre the rigs vertically, then move closer
      const R = fit(side, top, bot); let y0 = 1, y1 = -1;
      for (const p of bounds) { v.copy(p).project(camera); y0 = Math.min(y0, v.y); y1 = Math.max(y1, v.y); }
      up.setFromMatrixColumn(camera.matrixWorld, 1);
      pan.addScaledVector(up, ((y0 + y1) / 2 - (top + bot) / 2) * R * Math.tan(camera.fov * D2R / 2));
    }
    fit(side, top, bot);
  }
  function draw() {
    raf = 0;
    if (Math.abs(mTo - m) > 1e-3) { m += Math.sign(mTo - m) * Math.min(Math.abs(mTo - m), 1 / 54); dirty = true; const e = m * m * (3 - 2 * m); rigs.forEach((r) => r.morph(e)); }
    if (!dirty || !w) return;
    dirty = false; frame(); renderer.render(scene, camera);
    for (const r of rigs) {
      let x0 = 1, x1 = -1, y0 = 1;
      for (const p of r.box) { v.copy(p).project(camera); x0 = Math.min(x0, v.x); x1 = Math.max(x1, v.x); y0 = Math.min(y0, v.y); }
      r.el.innerHTML = `<b>${r.name}</b>${m > 0.5 ? r.nVirt + (w < 520 ? ' views' : ' virtual cameras') : r.nCam + ' cameras'}`;
      const half = r.el.offsetWidth / 2 + 2, x = Math.min(w - half, Math.max(half, ((x0 + x1) / 4 + 0.5) * w));
      r.el.style.transform = `translate(-50%, 0) translate(${x}px, ${(0.5 - y0 / 2) * h + 3}px)`;
    }
    if (Math.abs(mTo - m) > 1e-3) ask();
  }
  const ask = () => { if (!raf) raf = requestAnimationFrame(draw); };
  const touch = () => { dirty = true; ask(); };
  function resize() {
    const r = el.getBoundingClientRect(); if (!r.width) return;
    w = r.width; h = r.height; if (az === null) az = (w > h ? 248 : 208) * D2R;   // the long side of the grid along the long side of the figure
    renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2)); renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix(); mats.forEach((lm) => lm.resolution.set(w, h)); touch();
  }
  new ResizeObserver(resize).observe(el); resize();

  let drag = null;
  canvas.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY, az, elv, mouse: e.pointerType === 'mouse' }; canvas.setPointerCapture(e.pointerId); el.classList.add('drag'); });
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return;
    az = drag.az + (e.clientX - drag.x) * 0.45 * D2R;
    if (drag.mouse) elv = Math.min(72 * D2R, Math.max(16 * D2R, drag.elv + (e.clientY - drag.y) * 0.3 * D2R));
    touch();
  });
  const end = () => { drag = null; el.classList.remove('drag'); };
  canvas.addEventListener('pointerup', end); canvas.addEventListener('pointercancel', end);
  canvas.addEventListener('keydown', (e) => {
    const k = { ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, 5], ArrowDown: [0, -5] }[e.key]; if (!k) return;
    e.preventDefault(); az += k[0] * D2R; elv = Math.min(72 * D2R, Math.max(16 * D2R, elv + k[1] * D2R)); touch();
  });
  return { setVirtual(on) { mTo = on ? 1 : 0; ask(); }, set(o) { if (o.m != null) { m = mTo = o.m; rigs.forEach((r) => r.morph(m)); } if (o.az != null) az = o.az * D2R; if (o.el != null) elv = o.el * D2R; touch(); } };
}
