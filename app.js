(() => {
'use strict';
const $ = (s) => document.querySelector(s);
const D2R = Math.PI / 180;
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const redraws = [];  // canvases repaint when the theme changes

/* ---------- the rigs seen from above, to scale: shown when the 3D figure cannot run (x forward, y left, yaw, horizontal FOV; from the calibration files) ---------- */
const RIGS = [
  ['nuPlan', [5.176, 2.022, 1.461, 0], [[-0.49, 0.01, 179.7, 72.2], [1.66, -0.01, -0.2, 72.2], [1.64, 0.14, 54.9, 72.2], [1.30, 0.64, 111.6, 72.2], [-0.49, 0.54, 140.9, 72.2], [1.63, -0.16, -55.2, 72.2], [1.27, -0.63, -111.7, 72.2], [-0.49, -0.51, -141.2, 72.2]]],
  ['nuScenes', [4.084, 1.73, 1.385, 0], [[1.72, 0, 0.6, 65.1], [1.58, 0.5, 55.3, 64.9], [1.58, -0.5, -57.6, 65], [1.05, 0.48, 108.6, 65], [1.06, -0.47, -112.5, 65.2], [0.06, 0.01, 179.5, 90.1]]],
  ['Argoverse 2', [4.869, 1.852, 1.339, 0], [[1.63, 0, 0.2, 47.1], [1.54, 0.2, 45.2, 62.6], [1.55, -0.2, -44.9, 62.6], [1.30, 0.27, 99.3, 62.6], [1.31, -0.27, -99.1, 62.6], [1.10, 0.12, 153.2, 62.6], [1.10, -0.13, -153, 62.6], [1.62, 0.25, 0, 62.6], [1.63, -0.25, 0.5, 62.5]]],
  ['Waymo', [5.176, 2.022, 1.461, 0], [[1.54, -0.02, 0.2, 50], [1.50, 0.09, 44.7, 50], [1.49, -0.10, -44.6, 50], [1.43, 0.12, 89.9, 50], [1.43, -0.12, -90, 50.1]]],
  ['KITTI-360', [4.775, 1.82, 1.387, -0.32], [[1.58, 0, 2.2, 103.7], [1.60, -0.60, 1.2, 103.7]]],
  ['NCore', [5.207, 2.121, 1.397, 0], [[1.89, -0.04, -0.1, 119.5], [2.57, 0.92, 67, 119.6], [2.55, -0.93, -66.8, 119.7], [2.10, 1.03, 152, 69.5], [2.07, -1.01, -151.8, 69.4], [1.84, -0.10, 0.1, 28.6], [0.16, 0.31, 179.9, 29.3]]],
  ['PandaSet', [5.176, 2.022, 1.461, 0], [[0.88, 0, -1.6, 52], [1.57, 0.62, 55.9, 91.8], [1.50, -0.62, -59.6, 91.8], [0.60, 0.54, 89.7, 91.8], [0.60, -0.69, -90.4, 92.3], [-0.22, 0, 179.9, 91.5]]],
  ['PCCR Rig 1', [5.176, 2.022, 0, 0], [[2.36, 0, 0, 65], [1.09, -0.99, -41, 65], [-0.22, -0.74, -90, 65], [-1.57, -0.99, -135, 65], [-2.44, 0, 180, 65], [-1.63, 0.99, 135, 65], [-0.20, 0.78, 90, 65], [1.23, 0.95, 43, 65]]],
  ['PCCR Rig 9', [6.0, 2.55, 1.1, 0], [[3.98, 0, 0, 120], [3.46, 0, 0, 75], [3.32, -1.56, -67.5, 75], [3.62, -1.40, -142.5, 75], [1.76, 0, 180, 75], [3.66, 1.38, 140.5, 75], [3.36, 1.52, 65, 75]]],
];
function drawRigs() {
  const IMG = 1.5;  // metres: the image width, the same for every camera
  $('#rigs').innerHTML = RIGS.map(([name, [L, W, cf, cl], cams]) => {
    const tri = cams.map(([x, y, yaw, fov]) => {
      const a = (90 + yaw) * D2R, d = IMG / (2 * Math.tan(fov * D2R / 2));
      const px = -y, py = -(x - cf), dx = Math.cos(a), dy = -Math.sin(a);
      const cx = px + d * dx, cy = py + d * dy, ex = -dy * IMG / 2, ey = dx * IMG / 2;
      const p = (v) => v.toFixed(2);
      return `<path d="M${p(px)},${p(py)}L${p(cx + ex)},${p(cy + ey)}L${p(cx - ex)},${p(cy - ey)}z" fill="var(--ink)" fill-opacity=".16"/>` +
             `<path d="M${p(cx + ex)},${p(cy + ey)}L${p(cx - ex)},${p(cy - ey)}" stroke="var(--ink)" stroke-width=".11" stroke-linecap="round" fill="none"/>`;
    }).join('');
    const w = W / 1.9, l = L / 4.7;
    return `<div class="rig"><svg viewBox="-3.5 -4.5 7 8.2" aria-hidden="true">` +
      `<rect x="${-cl - W / 2}" y="${-L / 2}" width="${W}" height="${L}" rx=".35" fill="var(--car)" stroke="var(--muted)" stroke-width=".05"/>` +
      `<path d="M${-cl - .75 * w},${-.6 * l}H${-cl + .75 * w}L${-cl + .6 * w},${-1.2 * l}H${-cl - .6 * w}z" fill="var(--muted)" fill-opacity=".55"/>` +
      tri + `</svg><b>${name}</b>${cams.length} cameras</div>`;
  }).join('');
}

/* ---------- teaser video: 16:9 on wide screens, 4:5 on phones, with chapter buttons ---------- */
function teaser() {
  const v = $('#teaser'), tall = matchMedia('(max-width: 640px)'), btns = [...document.querySelectorAll('#chapters button')];
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) v.removeAttribute('autoplay');
  function pick() {
    const k = tall.matches ? 'tall' : 'wide'; if (v.dataset.k === k) return;
    const t = v.currentTime || 0; v.dataset.k = k; v.parentNode.classList.toggle('tall', k === 'tall');
    v.poster = `assets/teaser_${k}.jpg`; v.src = `assets/teaser_${k}.mp4`;
    if (t) v.addEventListener('loadedmetadata', () => { v.currentTime = t; }, { once: true });
  }
  const mark = () => { let c = 0; btns.forEach((b, i) => { if (v.currentTime >= +b.dataset.t - 0.05) c = i; }); btns.forEach((b, i) => b.setAttribute('aria-pressed', String(i === c))); };
  $('#chapters').addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; v.currentTime = +b.dataset.t; mark(); v.play().catch(() => {}); });
  v.addEventListener('timeupdate', mark); tall.addEventListener('change', pick); pick(); mark();
}

/* ---------- virtual cameras: real homographies of a wide pinhole image ---------- */
function virtualCameras() {
  const fovIn = $('#vcFov'), nat = $('#vcNative'), til = $('#vcTiles'), foot = $('#vcFoot');
  const nctx = nat.getContext('2d'), tctx = til.getContext('2d'), fctx = foot.getContext('2d');
  const WORLD_HFOV = 89.4, SW = 1200, SH = 675;         // the wide source, resampled to 1200 x 675
  const fW = (SW / 2) / Math.tan(WORLD_HFOV * D2R / 2);  // its focal length (px)
  const FC = 549.4, VW = 448, VH = 224;                 // canonical view: 448 x 224 px at a focal length of 549.4 px
  const TH = Math.atan(VW / 2 / FC) / D2R, TV = Math.atan(VH / 2 / FC) / D2R;  // its half field of view (22.2 x 11.5 deg)
  const TW = 900, THH = 506, GAP = 8, TOL = 0.05;
  const TILE_W = Math.floor((TW - 2 * GAP) / 3 / 2) * 2, TILE_H = TILE_W / 2;  // size of a view on the canvas, the same in every layout (up to 3 x 3)
  const fT = FC * TILE_W / VW;                           // focal length of every view on the canvas (px)
  til.width = TW; til.height = THH;
  let src = null, mean = [128, 128, 128], img = new Image();

  function layout(fov) {
    const vfov = 2 * Math.atan(Math.tan(fov * D2R / 2) * 9 / 16) / D2R;
    // the views keep their size: their number covers the field of view, the outer ones end at the image edge, so they overlap
    const nc = Math.max(1, Math.ceil((fov / 2 - TOL) / TH)), nr = Math.max(1, Math.ceil((vfov / 2 - TOL) / TV));
    const centres = (n, half, t) => { const reach = Math.max(0, half - t); return Array.from({ length: n }, (_, i) => (n === 1 ? 0 : -reach + 2 * reach * i / (n - 1)) * D2R); };
    const psis = centres(nc, fov / 2, TH), phis = centres(nr, vfov / 2, TV), tiles = [];
    for (let r = 0; r < nr; r++) for (let c = 0; c < nc; c++) tiles.push({ r, c, psi: psis[c], phi: -phis[r] });
    return { nc, nr, w: TILE_W, h: TILE_H, tiles, vfov, psis };
  }
  // direction, in the real camera, of the ray through (x, y, 1) of a virtual camera turned by yaw psi and pitch phi
  function ray(x, y, cp, sp, cy, sy) {
    const y1 = y * cp - sp, z1 = y * sp + cp;
    return [x * cy + z1 * sy, y1, -x * sy + z1 * cy];
  }
  // top view: the field of view of the camera and the horizontal extent of its virtual cameras
  function drawTop(fov, L) {
    const R = 92, r = 80, pt = (a, rad) => `${(rad * Math.sin(a)).toFixed(1)},${(-rad * Math.cos(a)).toFixed(1)}`, hf = fov * D2R / 2;
    let s = `<path d="M0,0L${pt(-hf, R)}A${R},${R} 0 0 1 ${pt(hf, R)}z" fill="var(--ink)" fill-opacity=".08" stroke="var(--line)" stroke-width=".8"/>`;
    for (const psi of L.psis) {
      const t = TH * D2R, d = r * Math.cos(t);
      const e = (sg) => `${(d * Math.sin(psi) + sg * r * Math.sin(t) * Math.cos(psi)).toFixed(1)},${(-d * Math.cos(psi) + sg * r * Math.sin(t) * Math.sin(psi)).toFixed(1)}`;
      s += `<path d="M0,0L${e(-1)}L${e(1)}z" fill="var(--ours)" fill-opacity=".16" stroke="var(--ours)" stroke-width=".7" stroke-dasharray="2.5 2"/>` +
           `<path d="M${e(-1)}L${e(1)}" stroke="var(--ours)" stroke-width="2.4" stroke-linecap="round"/>`;
    }
    $('#vcTop').innerHTML = s + `<circle r="3" fill="var(--ink)" stroke="var(--bg)" stroke-width="1"/>`;
  }
  function draw() {
    const fov = +fovIn.value, half = Math.tan(fov * D2R / 2), L = layout(fov);
    $('#vcFovOut').textContent = fov + '°';
    $('#vcFocalN').textContent = Math.round(224 / half) + ' px';
    $('#vcCount').textContent = L.tiles.length === 1 ? '1 virtual camera' : `${L.nc} × ${L.nr} overlapping views`;
    drawTop(fov, L);
    document.querySelectorAll('#vcPresets button').forEach((b) => b.setAttribute('aria-pressed', String(+b.dataset.fov === fov)));
    if (!src) return;
    // left: the camera = a centred crop of the wide image, resized to the input
    const cw = 2 * fW * half * (img.naturalWidth / SW), ch = cw * 9 / 16;
    nctx.imageSmoothingQuality = 'high';
    nctx.drawImage(img, (img.naturalWidth - cw) / 2, (img.naturalHeight - ch) / 2, cw, ch, 0, 0, nat.width, nat.height);
    // inset: where the virtual cameras look, on the image
    const IN = 0.74, nw = foot.width * IN, nh = foot.height * IN, blue = css('--ours');
    fctx.clearRect(0, 0, foot.width, foot.height);
    fctx.globalAlpha = 0.8; fctx.drawImage(nat, (foot.width - nw) / 2, (foot.height - nh) / 2, nw, nh); fctx.globalAlpha = 1;
    fctx.lineWidth = 4; fctx.lineJoin = 'round'; fctx.strokeStyle = blue; fctx.fillStyle = blue;
    for (const t of L.tiles) {
      const cp = Math.cos(t.phi), sp = Math.sin(t.phi), cy = Math.cos(t.psi), sy = Math.sin(t.psi);
      const hx = L.w / 2 / fT, hy = L.h / 2 / fT;
      fctx.beginPath();
      [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]].forEach(([x, y], i) => {
        const d = ray(x, y, cp, sp, cy, sy);
        const u = foot.width / 2 + nw / 2 * d[0] / d[2] / half, v = foot.height / 2 + nw / 2 * d[1] / d[2] / half;
        i ? fctx.lineTo(u, v) : fctx.moveTo(u, v);
      });
      fctx.closePath(); fctx.globalAlpha = 0.07; fctx.fill(); fctx.globalAlpha = 1; fctx.stroke();
    }
    // right: every virtual view, rendered through its homography at one fixed focal length
    tctx.clearRect(0, 0, TW, THH);
    const gw = L.nc * L.w + (L.nc - 1) * GAP, gh = L.nr * L.h + (L.nr - 1) * GAP;
    const ox = Math.round((TW - gw) / 2), oy = Math.round((THH - gh) / 2);
    const out = tctx.createImageData(L.w, L.h), o = out.data, s = src.data;
    const lim = fW * half, limV = lim * 9 / 16;  // half extent of the camera inside the wide image (px)
    for (const t of L.tiles) {
      const cp = Math.cos(t.phi), sp = Math.sin(t.phi), cy = Math.cos(t.psi), sy = Math.sin(t.psi);
      let k = 0;
      for (let j = 0; j < L.h; j++) {
        const y = (j + 0.5 - L.h / 2) / fT;
        for (let i = 0; i < L.w; i++, k += 4) {
          const d = ray((i + 0.5 - L.w / 2) / fT, y, cp, sp, cy, sy);
          const u = fW * d[0] / d[2], v = fW * d[1] / d[2];
          if (d[2] <= 0 || u < -lim || u > lim || v < -limV || v > limV) { o[k] = mean[0]; o[k + 1] = mean[1]; o[k + 2] = mean[2]; o[k + 3] = 255; continue; }
          const fx = Math.min(SW - 1.001, Math.max(0, u + SW / 2 - 0.5)), fy = Math.min(SH - 1.001, Math.max(0, v + SH / 2 - 0.5));
          const x0 = fx | 0, y0 = fy | 0, ax = fx - x0, ay = fy - y0, p = (y0 * SW + x0) * 4, q = p + SW * 4;
          for (let c = 0; c < 3; c++)
            o[k + c] = (s[p + c] * (1 - ax) + s[p + 4 + c] * ax) * (1 - ay) + (s[q + c] * (1 - ax) + s[q + 4 + c] * ax) * ay;
          o[k + 3] = 255;
        }
      }
      tctx.putImageData(out, ox + t.c * (L.w + GAP), oy + t.r * (L.h + GAP));
    }
  }
  img.onload = () => {
    const c = document.createElement('canvas'); c.width = SW; c.height = SH;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.imageSmoothingQuality = 'high'; g.drawImage(img, 0, 0, SW, SH);
    src = g.getImageData(0, 0, SW, SH);
    let a = [0, 0, 0], n = 0;
    for (let i = 0; i < src.data.length; i += 4 * 97, n++) for (let ch = 0; ch < 3; ch++) a[ch] += src.data[i + ch];
    mean = a.map((v) => Math.round(v / n));
    draw();
  };
  img.src = 'assets/world.jpg';
  fovIn.addEventListener('input', draw);
  $('#vcPresets').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { fovIn.value = b.dataset.fov; draw(); } });
  redraws.push(draw); draw();
}

/* ---------- spider plots (numbers of Tables 1-4 and of the closed-loop figure of the paper) ---------- */
function spider(o) {
  const N = o.labels.length, R = 100, f1 = (v) => v.toFixed(1);
  const ang = (i) => (90 - i * 360 / N) * D2R;
  const pt = (i, v) => { const r = (Math.max(o.lo, v) - o.lo) / (o.hi - o.lo) * R, a = ang(i); return [(r * Math.cos(a)).toFixed(1), (-r * Math.sin(a)).toFixed(1)]; };
  const ring = (v) => 'M' + o.labels.map((_, i) => pt(i, v).join(',')).join('L') + 'z';
  const poly = (vals, col) => `<path d="M${vals.map((v, i) => pt(i, v).join(',')).join('L')}z" fill="var(${col})" fill-opacity=".14" stroke="var(${col})" stroke-width="1.8" stroke-linejoin="round"/>` +
    vals.map((v, i) => { const [x, y] = pt(i, v); return `<circle cx="${x}" cy="${y}" r="2.6" fill="var(${col})"/>`; }).join('');
  let s = o.rings.map((v) => `<path d="${ring(v)}" fill="none" stroke="var(--muted)" stroke-width=".7" stroke-dasharray="2 2.5"/>`).join('');
  s += o.labels.map((_, i) => { const [x, y] = pt(i, o.hi); return `<path d="M0,0L${x},${y}" stroke="var(--muted)" stroke-width=".6" stroke-opacity=".7"/>`; }).join('');
  s += poly(o.base, '--base') + poly(o.ours, '--ours');
  const ha = (90 - (o.ringSide || 0.5) * 360 / N) * D2R, k = Math.cos(Math.PI / N);
  s += o.rings.map((v) => { const r = (v - o.lo) / (o.hi - o.lo) * R * k; return `<text class="ring" x="${(r * Math.cos(ha)).toFixed(1)}" y="${(-r * Math.sin(ha) + 3.5).toFixed(1)}" text-anchor="middle">${v}</text>`; }).join('');
  s += o.labels.map((l, i) => {
    const a = ang(i), cx = Math.cos(a), sy = Math.sin(a), x = (R + 9) * cx, y = -(R + 9) * sy;
    const anchor = cx > 0.25 ? 'start' : cx < -0.25 ? 'end' : 'middle';
    const tag = o.tags && o.tags[i], dy = sy > 0.5 ? -3 : sy < -0.5 ? 12 : 4;
    const tip = `${l}: ${o.names[0]} ${f1(o.base[i])}, ${o.names[1]} ${f1(o.ours[i])}`;
    return `<g data-tip="${tip}"><path class="hit" d="M0,0L${(1.25 * R * Math.cos(a - Math.PI / N)).toFixed(1)},${(-1.25 * R * Math.sin(a - Math.PI / N)).toFixed(1)}L${(1.25 * R * Math.cos(a + Math.PI / N)).toFixed(1)},${(-1.25 * R * Math.sin(a + Math.PI / N)).toFixed(1)}z"/>` +
      `<text class="ax${i ? '' : ' b'}" x="${x.toFixed(1)}" y="${(y + dy).toFixed(1)}" text-anchor="${anchor}">${l}${tag ? `<tspan class="tag" dx="4">${tag}</tspan>` : ''}</text></g>`;
  }).join('');
  const m = o.mean ? `<div class="mean">${o.mean[0]}<i></i>${f1(o.mean[1])}<i class="o"></i>${f1(o.mean[2])}</div>` : '';
  return `<div class="sp"><b>${o.title}</b>${o.who ? `<span class="who">${o.who}</span>` : ''}` +
    `<svg viewBox="${o.box}" role="img" aria-label="${o.title}. ${o.who || ''}">${s}</svg>${m}</div>`;
}
function results() {
  const R17 = ['nuPlan', 'R1', 'R1-f', 'R1-r', 'R1-t', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'R9', 'WOD', 'KITTI-360', 'PandaSet', 'nuScenes'];
  const box = '-178 -132 356 262';
  $('#spiders').innerHTML = [
    { title: 'BEV segmentation, IoU', who: 'PointBeV and LoRD-L', names: ['PointBeV', 'LoRD-L'], lo: 10, hi: 45, rings: [20, 30, 40], box, ringSide: -0.5,
      labels: ['nuScenes', 'KITTI-360', 'AV2', 'nuPlan', 'WOD', 'PandaSet', 'NCore'],
      base: [38.7, 32.1, 31.0, 33.7, 30.1, 21.3, 16.3], ours: [43.6, 40.4, 38.7, 38.4, 34.6, 32.7, 30.1], mean: ['Mean over unseen rigs', 27.4, 35.8] },
    { title: '3D detection, mAP', who: 'BEVDet and LoRD-L', names: ['BEVDet', 'LoRD-L'], lo: 0, hi: 35, rings: [10, 20, 30], box,
      labels: ['R1', 'R1-c6', 'R1-c10', 'R1-f', 'R1-r', 'R1-t', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'R9'],
      base: [23.8, 21.5, 27.1, 0.5, 25.5, 21.1, 1.0, 8.6, 24.6, 0.0, 7.5, 11.5, 6.0, 4.9], ours: [31.9, 30.7, 34.0, 29.8, 31.0, 32.7, 25.7, 29.0, 32.1, 21.4, 25.3, 28.1, 24.6, 20.0], mean: ['Mean over unseen rigs', 12.3, 28.0] },
    { title: 'Open-loop planning, EPDMS', who: 'baseline planner and LoRD-S', names: ['baseline', 'LoRD-S'], lo: 50, hi: 95, rings: [60, 70, 80, 90], box,
      labels: ['nuPlan', 'nuScenes', 'AV2', 'WOD'], base: [93.7, 80.3, 73.7, 60.0], ours: [94.1, 87.6, 79.6, 82.4], mean: ['Mean over unseen rigs', 71.3, 83.2] },
    { title: 'Closed-loop planning, score', who: 'baseline planner and LoRD-S', names: ['baseline', 'LoRD-S'], lo: 40, hi: 95, rings: [50, 70, 90], box, labels: R17,
      base: [88.3, 80.1, 69.5, 79.8, 84.6, 57.9, 82.5, 79.6, 75.2, 79.7, 73.3, 75.0, 80.2, 84.8, 68.2, 85.8, 89.3],
      ours: [86.5, 80.5, 81.0, 78.3, 82.5, 80.1, 86.0, 80.0, 85.9, 86.7, 83.8, 86.0, 87.0, 86.9, 86.7, 87.1, 87.3], mean: ['Mean over the 17 rigs', 78.5, 84.3] },
  ].map(spider).join('');
}

/* ---------- ablations: LoRD-S against the variant without one component ---------- */
function ablations() {
  const labels = ['nuScenes', 'AV2', 'KITTI-360', 'nuPlan', 'WOD', 'PandaSet', 'NCore'];
  const tags = ['', '', 'f', 'h', 'f, h', 'f, h', 'f, h'];
  const full = [39.9, 35.9, 39.0, 36.3, 31.4, 30.2, 27.2];
  $('#ablSpiders').innerHTML = [
    ['Without virtual cameras', [36.6, 23.3, 5.6, 30.3, 15.9, 11.6, 10.2], 16.2],
    ['Without pose augmentation', [37.5, 27.8, 33.4, 26.4, 14.4, 19.4, 16.7], 23.0],
    ['Without vertical novel views', [39.3, 34.5, 38.4, 30.6, 24.3, 24.6, 25.2], 29.6],
    ['Without pretraining', [32.7, 28.4, 26.7, 28.8, 25.1, 23.6, 20.6], 25.5],
  ].map(([title, base, m]) => spider({ title, names: ['without', 'LoRD-S'], lo: 0, hi: 45, rings: [15, 30], box: '-178 -132 356 262', ringSide: -0.5,
    labels, tags, base, ours: full, mean: ['Unseen rigs', m, 33.3] })).join('');
}

/* ---------- tooltips ---------- */
function tooltips() {
  const tip = $('#tip');
  const show = (e) => { const d = e.target.closest && e.target.closest('[data-tip]'); if (!d) return;
    tip.textContent = d.dataset.tip; tip.hidden = false;
    tip.style.left = Math.min(innerWidth - 130, Math.max(130, e.clientX)) + 'px'; tip.style.top = e.clientY + 'px'; };
  const hide = () => { tip.hidden = true; };
  document.addEventListener('pointermove', (e) => (e.target.closest && e.target.closest('[data-tip]') ? show(e) : hide()));
  document.addEventListener('pointerleave', hide); addEventListener('scroll', hide, { passive: true });
}

/* ---------- closed-loop replay ---------- */
function replay(D) {
  const map = $('#rpMap'), g = map.getContext('2d'), time = $('#rpTime'), play = $('#rpPlay');
  const X0 = -5, X1 = 27, S = map.width / (X1 - X0), Y1 = 18;
  const px = ([x, y]) => [(x - X0) * S, (Y1 - y) * S];
  const ORDER = [['drivor', '--rose'], ['vrdrive', '--amber'], ['ours', '--ours']];
  const strips = {}; let loaded = 0, raf = 0, t = 5;
  const poly = (pts) => { pts.forEach((p, i) => { const [x, y] = px(p); i ? g.lineTo(x, y) : g.moveTo(x, y); }); };
  const lerp = (ts, vals, at) => {
    let i = 0; while (i < ts.length - 2 && ts[i + 1] < at) i++;
    const a = Math.min(1, Math.max(0, (at - ts[i]) / (ts[i + 1] - ts[i] || 1)));
    return vals[i].map((v, k) => v + (vals[i + 1][k] - v) * a);
  };
  const box = (c, yaw, [L, W]) => { const co = Math.cos(yaw), si = Math.sin(yaw);
    return [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([a, b]) => [c[0] + a * L / 2 * co - b * W / 2 * si, c[1] + a * L / 2 * si + b * W / 2 * co]); };
  function draw() {
    g.clearRect(0, 0, map.width, map.height);
    g.fillStyle = css('--road'); g.beginPath();
    for (const r of D.roads) { poly(r.ext); g.closePath(); for (const h of r.holes) { poly(h); g.closePath(); } }
    g.fill('evenodd');
    g.strokeStyle = css('--frame'); g.lineWidth = 2; g.lineJoin = g.lineCap = 'round';
    for (const e of D.edges) { g.beginPath(); poly(e); g.stroke(); }
    g.fillStyle = css('--base'); g.strokeStyle = css('--line'); g.lineWidth = 1;
    for (const a of D.actors) {
      if (t < a.t[0] - 0.3 || t > a.t[a.t.length - 1] + 0.3) continue;
      const p = a.t.length > 1 ? lerp(a.t, a.xy.map((v, i) => [v[0], v[1], a.yaw[i]]), t) : [...a.xy[0], a.yaw[0]];
      g.beginPath(); poly(box(p, p[2], a.size)); g.closePath(); g.fill(); g.stroke();
    }
    g.strokeStyle = css('--ink'); g.lineWidth = 2.5; g.setLineDash([9, 7]); g.beginPath(); poly(D.recorded); g.stroke(); g.setLineDash([]);
    for (const [name, col] of ORDER) {
      const M = D.models[name], c = css(col), stop = Math.min(t, M.fail_t == null ? 9 : M.fail_t);
      const n = M.t.filter((v) => v <= stop + 1e-6).length, cur = lerp(M.t, M.path, stop), pts = M.path.slice(0, n).concat([cur]);
      g.lineWidth = 9; g.strokeStyle = css('--frame'); g.beginPath(); poly(pts); g.stroke();
      g.lineWidth = 5; g.strokeStyle = c; g.beginPath(); poly(pts); g.stroke();
      const ctr = [cur[0] + D.ego.offset * Math.cos(cur[2]), cur[1] + D.ego.offset * Math.sin(cur[2])];
      g.beginPath(); poly(box(ctr, cur[2], D.ego.size)); g.closePath();
      g.globalAlpha = 0.22; g.fillStyle = c; g.fill(); g.globalAlpha = 1; g.lineWidth = 3; g.stroke();
      const failed = M.fail_t != null && t >= M.fail_t - 1e-6;
      if (failed) { const [x, y] = px(ctr); g.lineWidth = 8; g.strokeStyle = css('--frame'); cross(x, y); g.lineWidth = 4.5; g.strokeStyle = c; cross(x, y); }
      // the frame this driver received at that time
      const cv = $('#rpCam_' + name), cg = cv.getContext('2d'), [fw, fh] = M.frame;
      let k = 0; while (k < M.frame_t.length - 1 && M.frame_t[k + 1] <= stop + 0.03) k++;
      if (strips[name].complete) cg.drawImage(strips[name], 0, k * fh + 42, fw, 200, 0, 0, cv.width, cv.height);
      const em = cv.parentNode.querySelector('em'); em.hidden = !failed; if (failed) em.textContent = `${M.reason} at ${M.fail_t.toFixed(1)} s`;
    }
    g.fillStyle = css('--ink'); g.beginPath(); poly(box([D.ego.offset, 0], 0, D.ego.size)); g.closePath(); if (t > 0.3) g.globalAlpha = 0.28; g.fill(); g.globalAlpha = 1;
    g.font = `26px ${css('--font')}`; g.fillStyle = css('--line'); g.textBaseline = 'middle';
    g.strokeStyle = css('--ink'); g.lineWidth = 2.5; g.setLineDash([9, 7]); g.beginPath(); g.moveTo(24, 34); g.lineTo(84, 34); g.stroke(); g.setLineDash([]);
    g.fillText('recorded drive', 96, 35);
    $('#rpTimeOut').textContent = t.toFixed(1) + ' s';
  }
  function cross(x, y) { g.beginPath(); g.moveTo(x - 13, y - 13); g.lineTo(x + 13, y + 13); g.moveTo(x + 13, y - 13); g.lineTo(x - 13, y + 13); g.stroke(); }
  const END = 5, HOLD = 1.4;                            // length of a rollout (s), pause on its last frame before the loop restarts
  let want = !matchMedia('(prefers-reduced-motion: reduce)').matches, seen = false;   // want: the reader has not paused; seen: the figure is on screen
  function stop() { cancelAnimationFrame(raf); raf = 0; play.textContent = 'Play'; }
  function run() {
    if (raf) return;
    const start = performance.now() - (t >= END ? 0 : t) * 1000; play.textContent = 'Pause';
    const step = (now) => { t = Math.min(END, ((now - start) / 1000) % (END + HOLD)); time.value = t; draw(); raf = requestAnimationFrame(step); };
    raf = requestAnimationFrame(step);
  }
  play.addEventListener('click', () => { want = !raf; want ? run() : stop(); });
  time.addEventListener('input', () => { want = false; stop(); t = +time.value; draw(); });
  if ('IntersectionObserver' in window)
    new IntersectionObserver(([e]) => { seen = e.isIntersecting; seen && want ? run() : stop(); }, { threshold: 0.25 }).observe($('#rpFig'));
  document.addEventListener('visibilitychange', () => { document.hidden ? stop() : (seen && want && run()); });
  for (const [name] of ORDER) { const im = new Image(); im.onload = () => { if (++loaded === 3) draw(); }; im.src = `assets/replay_${name}.jpg`; strips[name] = im; }
  redraws.push(draw); draw();
}

teaser(); drawRigs(); virtualCameras(); results(); ablations(); tooltips();
fetch('assets/replay.json').then((r) => r.json()).then(replay).catch(() => { $('#rpFig').hidden = true; });
const again = () => redraws.forEach((f) => f());
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', again);
new MutationObserver(again).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
})();
