"""
AeroLab - 3D airflow viewer

Builds one self-contained HTML page (Three.js) containing:
  * a generic fighter-style model (nose into the wind, pitched up by alpha)
  * a rake of smooth STREAMLINES traced through the flow field, with tracer
    dots drifting along them (tracer speed = local air speed)
  * WINGTIP VORTICES from a horseshoe-vortex lift model
  * optional wing surface-pressure shading, lift/drag arrows, alpha reference

HOW THE FLOW IS MODELED  (illustrative - this is NOT CFD)
  1. Uniform free stream at the chosen airspeed, tilted by angle of attack.
  2. Blockage: dipole flow along the fuselage, sized from each aircraft's body.
  3. Lift: a swept horseshoe vortex (Biot-Savart law). Its bound part makes
     upwash ahead of the wing, downwash behind it and faster flow over the top.
     Its trailing legs ARE the wingtip vortices.
     Strength comes from the real lift coefficient:  L = rho * V * Gamma * b'
  4. Solid surfaces: a signed-distance model of fuselage, wings, tailplanes and
     fin. Where the flow would run into a surface, the velocity component
     pointing into it is removed so streamlines slide around the aircraft.
  Color shows local speed relative to the free stream (Bernoulli idea).
"""
import json

from data.shapes import SHAPES

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body { margin:0; background:#070b14; overflow:hidden; color:#e6edf7;
    font-family: Inter, system-ui, -apple-system, "Segoe UI", sans-serif; }
  #wrap { position:relative; width:100%; height:__HEIGHT__px; overflow:hidden;
    background: radial-gradient(ellipse at 50% 38%, #12203b 0%, #0a1222 55%, #070b14 100%); }
  canvas { display:block; }
  .glass { position:absolute; background:rgba(10,17,32,0.80); border:1px solid #1d2a45;
    border-radius:12px; padding:10px 14px; font-size:12px; line-height:1.55;
    backdrop-filter: blur(6px); }
  .mono { font-family: "JetBrains Mono", ui-monospace, Consolas, monospace; }
  #hud { top:12px; left:12px; pointer-events:none; min-width:190px; }
  #hud .t { font-weight:700; letter-spacing:.08em; color:#22d3ee; font-size:11px; margin-bottom:4px; }
  #hud .n { font-size:15px; font-weight:600; margin-bottom:6px; }
  #hud .r { display:flex; justify-content:space-between; gap:18px; color:#9fb0cc; }
  #hud .r b { color:#e6edf7; font-weight:600; }
  #ctl { top:12px; right:12px; width:178px; }
  .gt { font-size:10px; letter-spacing:.12em; color:#6f819f; margin:8px 0 4px 0; font-weight:600; }
  .gt:first-child { margin-top:0; }
  .row { display:flex; gap:4px; flex-wrap:wrap; }
  .btn { background:#111c33; color:#c5d2e8; border:1px solid #23314f; border-radius:7px;
    padding:3px 9px; font-size:11px; cursor:pointer; font-family:inherit; }
  .btn:hover { border-color:#22d3ee; color:#fff; }
  .btn.on { background:#0e3a4a; border-color:#22d3ee; color:#fff; }
  label.chk { display:flex; align-items:center; gap:7px; cursor:pointer; color:#c5d2e8; margin:2px 0; }
  label.chk input { accent-color:#22d3ee; margin:0; }
  label.sl { display:block; color:#c5d2e8; margin-top:4px; }
  label.sl input { width:100%; accent-color:#22d3ee; }
  #legend { bottom:12px; left:12px; width:230px; pointer-events:none; }
  #legend .bar { height:9px; border-radius:5px; margin:4px 0 2px 0; }
  #legend .lab { display:flex; justify-content:space-between; font-size:10px; color:#8aa0c2; }
  #legend .ttl { color:#c5d2e8; font-size:11px; }
  #legend .keys { margin-top:7px; font-size:11px; color:#c5d2e8; }
  .k { display:inline-block; width:9px; height:9px; border-radius:2px; margin:0 4px 0 8px; vertical-align:middle; }
  .k:first-child { margin-left:0; }
  #note { bottom:12px; right:12px; font-size:10.5px; color:#6f819f; pointer-events:none; max-width:210px; text-align:right; }
  #err { display:none; top:50%; left:50%; transform:translate(-50%,-50%); color:#fca5a5;
    border-color:#7f1d1d; max-width:70%; text-align:center; font-size:13px; }
  #loading { top:50%; left:50%; transform:translate(-50%,-50%); color:#8aa0c2; font-size:12px; }
  #ctl { max-height:calc(100% - 44px); overflow:auto; }
  @media (max-width:900px) { #note { display:none; } }
  @media (max-width:720px) { #legend { display:none; } #ctl { width:138px; } #hud { min-width:0; max-width:45%; font-size:11px; }
    #hud .r { gap:8px; } }
  @media (max-width:440px) { #hud { display:none; } }
</style>
</head>
<body>
<div id="wrap">
  <div id="loading" class="glass">Computing streamlines&hellip;</div>
  <div id="hud" class="glass"></div>
  <div id="ctl" class="glass">
    <div class="gt">VIEW</div>
    <div class="row" id="views">
      <button class="btn on" data-v="persp">3D</button><button class="btn" data-v="side">Side</button><button class="btn" data-v="top">Top</button><button class="btn" data-v="front">Front</button>
    </div>
    <div class="gt">LAYERS</div>
    <label class="chk"><input type="checkbox" id="c_stream" checked><span>Streamlines</span></label>
    <label class="chk"><input type="checkbox" id="c_anim" checked><span>Flow tracers</span></label>
    <label class="chk"><input type="checkbox" id="c_vort" checked><span>Wingtip vortices</span></label>
    <label class="chk"><input type="checkbox" id="c_boost"><span>Emphasize vortices</span></label>
    <label class="chk"><input type="checkbox" id="c_press" checked><span>Wing pressure</span></label>
    <label class="chk"><input type="checkbox" id="c_force" checked><span>Lift &amp; drag arrows</span></label>
    <label class="chk"><input type="checkbox" id="c_ref" checked><span>Angle of attack</span></label>
    <div class="gt">MOTION</div>
    <label class="sl">Flow speed <input type="range" id="s_speed" min="0.2" max="2.5" step="0.1" value="1"></label>
    <label class="chk"><input type="checkbox" id="c_orbit"><span>Auto-orbit</span></label>
  </div>
  <div id="legend" class="glass">
    <div class="ttl">Local air speed (streamlines)</div>
    <div class="bar" style="background:linear-gradient(90deg,#5b3df5,#12d6c9,#ffe14d)"></div>
    <div class="lab"><span>slower</span><span>faster</span></div>
    <div id="presskey">
      <div class="ttl" style="margin-top:7px">Wing pressure (illustrative)</div>
      <div class="bar" style="background:linear-gradient(90deg,#2563eb,#6b7a90,#ef4444)"></div>
      <div class="lab"><span>suction</span><span>pressure</span></div>
    </div>
    <div class="keys"><span class="k" style="background:#38bdf8"></span>wind<span class="k" style="background:#facc15"></span>lift<span class="k" style="background:#f97316"></span>drag<span class="k" style="background:#f472b6"></span>vortex</div>
  </div>
  <div id="note" class="glass">Illustrative flow model, not CFD. Drag to rotate, scroll to zoom.</div>
  <div id="err" class="glass"></div>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
(function () {
'use strict';
const P = __PARAMS__;
const $ = function (id) { return document.getElementById(id); };
function fail(msg) { $('loading').style.display = 'none'; const e = $('err'); e.style.display = 'block'; e.textContent = msg; }
if (typeof THREE === 'undefined' || !THREE.OrbitControls) {
  fail('Could not load the 3D library (Three.js). Check your internet connection, then refresh the page.');
  return;
}

setTimeout(function () {                   // let the loading note paint before the heavy math
const DEG = Math.PI / 180;
const alpha = P.alpha * DEG, ca = Math.cos(alpha), sa = Math.sin(alpha);
const KV = 0.03;                          // visual units per (m/s)
const U = Math.max(P.V, 1) * KV;          // free-stream speed, visual units / s
const XMAX = 14;                          // streamlines end here (world x)

// ======================================================================
//  FLOW MODEL  (aircraft body frame: nose toward -x, up = +y, right wing = +z)
// ======================================================================
const SH = P.shape;
function planes(poly) {                    // outward half-planes of a convex polygon
  let cx = 0, cy = 0;
  poly.forEach(function (p) { cx += p[0] / poly.length; cy += p[1] / poly.length; });
  const out = [];
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    let nx = b[1] - a[1], ny = -(b[0] - a[0]);
    const l = Math.sqrt(nx * nx + ny * ny); nx /= l; ny /= l;
    if ((cx - a[0]) * nx + (cy - a[1]) * ny > 0) { nx = -nx; ny = -ny; }
    out.push([nx, ny, a[0], a[1]]);
  }
  return out;
}
// the lifting surfaces are extended to the centreline for the distance function
function toCentre(poly) {
  const root = Math.min.apply(null, poly.map(function (p) { return p[1]; }));
  return poly.map(function (p) { return [p[0], p[1] === root ? 0 : p[1]]; });
}
const WPL = SH.wings.map(function (w, i) { return planes(i ? w : toCentre(w)); });
const TPL = SH.tails.map(planes);
const FPL = SH.fins.map(function (f) {
  const c = f.cant * DEG;
  return { pl: planes(f.poly), y: f.y, z: f.z, c: Math.cos(c), s: Math.sin(c) };
});
function sd2(pl, u, v) {
  let d = -1e9;
  for (let i = 0; i < pl.length; i++) {
    const e = pl[i], t = e[0] * (u - e[2]) + e[1] * (v - e[3]);
    if (t > d) { d = t; }
  }
  return d;
}
function extr(d2, d3) {
  const a = d2 > 0 ? d2 : 0, b = d3 > 0 ? d3 : 0;
  return Math.sqrt(a * a + b * b) + Math.min(Math.max(d2, d3), 0);
}
let HW = 0, HH = 0, YC = 0;
function smooth(st, i, k, t) {            // monotone cubic: smooth, without overshoot
  const a = st[i], b = st[i + 1], h = b[0] - a[0], d = (b[k] - a[k]) / h;
  function slope(j) {
    if (j <= 0 || j >= st.length - 1) { return d; }
    const l = (st[j][k] - st[j - 1][k]) / (st[j][0] - st[j - 1][0]);
    const r = (st[j + 1][k] - st[j][k]) / (st[j + 1][0] - st[j][0]);
    return l * r <= 0 ? 0 : 2 * l * r / (l + r);
  }
  const m0 = slope(i) * h, m1 = slope(i + 1) * h, t2 = t * t, t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * a[k] + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * b[k] + (t3 - t2) * m1;
}
function section(st, x) {                  // interpolate a body cross-section
  let i = 0;
  while (i < st.length - 2 && x > st[i + 1][0]) { i++; }
  let t = (x - st[i][0]) / (st[i + 1][0] - st[i][0]); t = t < 0 ? 0 : (t > 1 ? 1 : t);
  HW = Math.max(smooth(st, i, 1, t), 0.01); HH = Math.max(smooth(st, i, 2, t), 0.01); YC = smooth(st, i, 3, t);
}
function sdBody(b, x, y, z) {
  const first = b.st[0][0], last = b.st[b.st.length - 1][0];
  const xc = x < first ? first : (x > last ? last : x);
  section(b.st, xc);
  const dy = y - YC, dz = Math.abs(z) - b.z;
  const q = Math.sqrt(dy * dy / (HH * HH) + dz * dz / (HW * HW));
  const d = (q - 1) * Math.min(HW, HH);
  if (x === xc) { return d; }
  const e = Math.max(d, 0);
  return Math.sqrt((x - xc) * (x - xc) + e * e);
}
function sdf(x, y, z) {                    // approximate signed distance to the aircraft
  const az = Math.abs(z);
  let d = 1e9, i;
  for (i = 0; i < SH.bodies.length; i++) { d = Math.min(d, sdBody(SH.bodies[i], x, y, z)); }
  for (i = 0; i < WPL.length; i++) { d = Math.min(d, extr(sd2(WPL[i], x, az), Math.abs(y) - 0.07)); }
  for (i = 0; i < TPL.length; i++) { d = Math.min(d, extr(sd2(TPL[i], x, az), Math.abs(y) - 0.06)); }
  for (i = 0; i < FPL.length; i++) {
    const f = FPL[i], dy = y - f.y, dz = az - f.z;
    const h = dy * f.c + dz * f.s, w = -dy * f.s + dz * f.c;
    d = Math.min(d, extr(sd2(f.pl, x, h), Math.abs(w) - 0.05));
  }
  return d;
}
let NX = 0, NY = 0, NZ = 0;
function sdfNormal(x, y, z) {
  const e = 0.03;
  NX = sdf(x + e, y, z) - sdf(x - e, y, z);
  NY = sdf(x, y + e, z) - sdf(x, y - e, z);
  NZ = sdf(x, y, z + e) - sdf(x, y, z - e);
  const l = Math.sqrt(NX * NX + NY * NY + NZ * NZ) || 1;
  NX /= l; NY /= l; NZ /= l;
}

// blockage: dipoles along the fuselage
const DIPS = [-4, -3, -2, -1, 0, 1, 2, 3, 4, 4.8].map(function (x) {
  let area = 0;
  SH.bodies.forEach(function (b) {
    if (x >= b.st[0][0] && x <= b.st[b.st.length - 1][0]) { section(b.st, x); area += HW * HH * (b.z > 0 ? 2 : 1); }
  });
  return [x, Math.max(Math.min(Math.sqrt(area), 1.0), 0.1)];
});
const ND = DIPS.length, DIP_K = 0.3;

// lift: swept horseshoe vortex.  Gamma from L = rho V Gamma b'  ->  Gamma = CL V S / (2 b')
const MAIN = SH.wings[0];
const BS = Math.max.apply(null, MAIN.map(function (p) { return p[1]; }));
const tipXs = MAIN.filter(function (p) { return p[1] === BS; }).map(function (p) { return p[0]; });
const TIPX = Math.min.apply(null, tipXs) + 0.5 * (Math.max.apply(null, tipXs) - Math.min.apply(null, tipXs));
const SVIS = 22, CORE2 = 0.16;
const GAM_BASE = 0.5 * P.cl * U * SVIS / (2 * BS);
let GAM = GAM_BASE;
const FAR = 300;
const TIPR = [TIPX, 0, BS], TIPL = [TIPX, 0, -BS], ROOT = [TIPX - 1.6, 0, 0];
const HS = [
  [TIPR[0] + FAR * ca, TIPR[1] + FAR * sa, TIPR[2], TIPR[0], TIPR[1], TIPR[2]],
  [TIPR[0], TIPR[1], TIPR[2], ROOT[0], ROOT[1], ROOT[2]],
  [ROOT[0], ROOT[1], ROOT[2], TIPL[0], TIPL[1], TIPL[2]],
  [TIPL[0], TIPL[1], TIPL[2], TIPL[0] + FAR * ca, TIPL[1] + FAR * sa, TIPL[2]]
];
let BX = 0, BY = 0, BZ = 0;
function biotSavart(s, px, py, pz, G) {    // finite straight vortex segment with a viscous core
  const r0x = s[3] - s[0], r0y = s[4] - s[1], r0z = s[5] - s[2];
  const r1x = px - s[0], r1y = py - s[1], r1z = pz - s[2];
  const r2x = px - s[3], r2y = py - s[4], r2z = pz - s[5];
  const cx = r1y * r2z - r1z * r2y, cy = r1z * r2x - r1x * r2z, cz = r1x * r2y - r1y * r2x;
  const c2 = cx * cx + cy * cy + cz * cz;
  const l0 = Math.sqrt(r0x * r0x + r0y * r0y + r0z * r0z);
  const l1 = Math.sqrt(r1x * r1x + r1y * r1y + r1z * r1z) + 1e-9;
  const l2 = Math.sqrt(r2x * r2x + r2y * r2y + r2z * r2z) + 1e-9;
  const dot = r0x * (r1x / l1 - r2x / l2) + r0y * (r1y / l1 - r2y / l2) + r0z * (r1z / l1 - r2z / l2);
  const k = G / (4 * Math.PI) * dot / (c2 + CORE2 * l0 * l0);
  BX += k * cx; BY += k * cy; BZ += k * cz;
}

const D0 = 0.06, D1 = 1.1;                 // surface-slip distances
let VX = 0, VY = 0, VZ = 0;
function fieldBody(x, y, z) {
  let vx = U * ca, vy = U * sa, vz = 0;
  for (let s = 0; s < ND; s++) {
    const dx = x - DIPS[s][0], dy = y, dz = z, a = DIPS[s][1];
    let r2 = dx * dx + dy * dy + dz * dz;
    if (r2 < a * a) { r2 = a * a; }
    const r = Math.sqrt(r2), r3 = r2 * r, r5 = r3 * r2;
    const f = U * a * a * a * 0.5 * DIP_K;
    const edx = ca * dx + sa * dy;
    vx += f * (ca / r3 - 3 * edx * dx / r5);
    vy += f * (sa / r3 - 3 * edx * dy / r5);
    vz += f * (-3 * edx * dz / r5);
  }
  BX = 0; BY = 0; BZ = 0;
  for (let i = 0; i < 4; i++) { biotSavart(HS[i], x, y, z, GAM); }
  vx += BX; vy += BY; vz += BZ;
  const d = sdf(x, y, z);                  // slide along surfaces instead of entering them
  if (d < D1) {
    sdfNormal(x, y, z);
    const vn = vx * NX + vy * NY + vz * NZ;
    if (vn < 0) {
      let w = 1;
      if (d > D0) { const t = (d - D0) / (D1 - D0); w = 1 - t * t * (3 - 2 * t); }
      vx -= vn * NX * w; vy -= vn * NY * w; vz -= vn * NZ * w;
    }
  }
  VX = vx; VY = vy; VZ = vz;
}

function trace(sx, sy, sz, h, maxSteps) {  // arclength-stepped midpoint integration
  const pts = [sx, sy, sz], sp = [];
  let x = sx, y = sy, z = sz, n = 1;
  for (let i = 0; i < maxSteps; i++) {
    fieldBody(x, y, z);
    let m = Math.sqrt(VX * VX + VY * VY + VZ * VZ);
    sp.push(m / U);
    if (m / U < 0.07) { break; }
    fieldBody(x + 0.5 * h * VX / m, y + 0.5 * h * VY / m, z + 0.5 * h * VZ / m);
    m = Math.sqrt(VX * VX + VY * VY + VZ * VZ);
    if (m < 1e-6) { break; }
    x += h * VX / m; y += h * VY / m; z += h * VZ / m;
    const d = sdf(x, y, z);
    if (d < 0.04) { sdfNormal(x, y, z); x += NX * (0.04 - d); y += NY * (0.04 - d); z += NZ * (0.04 - d); }
    pts.push(x, y, z); n++;
    if (ca * x + sa * y > XMAX || Math.abs(y) > 10 || Math.abs(z) > 10) { break; }
  }
  while (sp.length < n) { sp.push(sp.length ? sp[sp.length - 1] : 1); }
  return { pts: new Float32Array(pts), sp: new Float32Array(sp), n: n, h: h };
}

// ---- streamline rake (seeded upstream, in a plane perpendicular to the wind).
// Deliberately sparse: a few clean rows read like smoke in a wind tunnel.
const mainLines = [];
(function () {
  const ys = [-1.7, -1.0, -0.45, 0.45, 1.0, 1.7];
  for (let zi = -6; zi <= 5; zi++) {               // 12 spanwise stations, none on the symmetry plane
    for (let yi = 0; yi < ys.length; yi++) {
      const xw = -10.5, yw = ys[yi], zw = (zi + 0.5) * 0.9;
      const L = trace(ca * xw - sa * yw, sa * xw + ca * yw, zw, 0.12, 260);
      if (L.n > 8) { mainLines.push(L); }
    }
  }
})();

// ---- wingtip vortex streamlines (rings around each trailing vortex)
function vortexLines(gain) {
  const out = [];
  GAM = GAM_BASE * gain;
  [1, -1].forEach(function (sgn) {
    const cx = TIPR[0] + 1.9 * ca, cy = 1.9 * sa, cz = sgn * BS;
    [0.22, 0.45, 0.72].forEach(function (rad) {
      for (let a = 0; a < 8; a++) {
        const th = a / 8 * 2 * Math.PI, c = Math.cos(th), s = Math.sin(th);
        const L = trace(cx + rad * c * (-sa), cy + rad * c * ca, cz + rad * s, 0.1, 210);
        if (L.n > 8) { out.push(L); }
      }
    });
  });
  GAM = GAM_BASE;
  return out;
}

// ======================================================================
//  COLORS
// ======================================================================
let CR = 0, CG = 0, CB = 0;
function cmapSpeed(r) {                    // slow indigo -> cyan -> fast yellow
  let t = (r - 0.86) / 0.32; t = t < 0 ? 0 : (t > 1 ? 1 : t);
  if (t < 0.5) { const u = t * 2; CR = 0.36 + (0.07 - 0.36) * u; CG = 0.24 + (0.84 - 0.24) * u; CB = 0.96 + (0.79 - 0.96) * u; }
  else { const u = (t - 0.5) * 2; CR = 0.07 + (1.0 - 0.07) * u; CG = 0.84 + (0.88 - 0.84) * u; CB = 0.79 + (0.30 - 0.79) * u; }
}
function cmapVortex(r) {                   // pink -> white with swirl speed
  let t = (r - 0.9) / 0.9; t = t < 0 ? 0 : (t > 1 ? 1 : t);
  CR = 0.96 + 0.04 * t; CG = 0.45 + 0.55 * t; CB = 0.71 + 0.29 * t;
}

// ======================================================================
//  THREE.JS SCENE
// ======================================================================
const wrap = $('wrap');
const W = function () { return wrap.clientWidth || window.innerWidth; };
const H = function () { return wrap.clientHeight || window.innerHeight; };
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
} catch (e) {
  fail('WebGL is not available in this browser, so the 3D view cannot start. Try Chrome or Edge, and make sure hardware acceleration is on.');
  return;
}
renderer.setClearColor(0x000000, 0);
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(W(), H());
wrap.insertBefore(renderer.domElement, wrap.firstChild);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, W() / H(), 0.1, 400);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.autoRotateSpeed = 1.2;
const VIEWS = {
  persp: [-9, 6.5, 15.5], side: [1.5, 0.5, 26], top: [1.5, 27, 0.01], front: [-26, 1.5, 0.01]
};
function setView(name) {
  const p = VIEWS[name];
  camera.position.set(p[0], p[1], p[2]);
  controls.target.set(1, 0, 0);
  controls.update();
}
setView('persp');

scene.add(new THREE.HemisphereLight(0xcfe3ff, 0x1a2540, 0.75));
const key = new THREE.DirectionalLight(0xffffff, 0.85); key.position.set(6, 12, 9); scene.add(key);
const rim = new THREE.DirectionalLight(0x38bdf8, 0.45); rim.position.set(-8, 3, -10); scene.add(rim);
const grid = new THREE.GridHelper(70, 70, 0x1a2a4a, 0x111c33);
grid.position.y = -5.2;
grid.material.transparent = true; grid.material.opacity = 0.55;
scene.add(grid);

// ---- aircraft
const plane = new THREE.Group();
plane.rotation.z = -alpha;                 // nose up by alpha; the wind blows toward +x
scene.add(plane);
const matBody = new THREE.MeshStandardMaterial({ color: 0xa9b6ca, metalness: 0.25, roughness: 0.45, side: THREE.DoubleSide });
const matGlass = new THREE.MeshStandardMaterial({ color: 0x0c2a4d, metalness: 0.5, roughness: 0.2 });
const matDark = new THREE.MeshStandardMaterial({ color: 0x2a3446, metalness: 0.4, roughness: 0.6 });
const matTrim = new THREE.MeshStandardMaterial({ color: 0x8795ad, metalness: 0.3, roughness: 0.5, side: THREE.DoubleSide });
const matMetal = new THREE.MeshStandardMaterial({ color: 0x4b5568, metalness: 0.7, roughness: 0.4, side: THREE.DoubleSide });
const panelMat = new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.7 });

function addMesh(geom, mat) {
  const m = new THREE.Mesh(geom, mat);
  plane.add(m);
  return m;
}
// ---- mesh helpers: every part is a "loft" through a list of closed rings
function loft(rings, colors) {
  const NR = rings[0].length, pos = [], idx = [];
  rings.forEach(function (r) { r.forEach(function (v) { pos.push(v[0], v[1], v[2]); }); });
  for (let i = 0; i + 1 < rings.length; i++) {
    for (let j = 0; j < NR; j++) {
      const p = i * NR + j, q = i * NR + (j + 1) % NR;
      idx.push(p, q, p + NR, q, q + NR, p + NR);
    }
  }
  [0, rings.length - 1].forEach(function (i) {          // end caps
    const c = [0, 0, 0];
    rings[i].forEach(function (v) { c[0] += v[0] / NR; c[1] += v[1] / NR; c[2] += v[2] / NR; });
    const n = pos.length / 3;
    pos.push(c[0], c[1], c[2]);
    for (let j = 0; j < NR; j++) {
      const p = i * NR + j, q = i * NR + (j + 1) % NR;
      if (i === 0) { idx.push(n, q, p); } else { idx.push(n, p, q); }
    }
  });
  let vol = 0;                                          // make every face point outward
  for (let t = 0; t < idx.length; t += 3) {
    const a = 3 * idx[t], b = 3 * idx[t + 1], c = 3 * idx[t + 2];
    vol += pos[a] * (pos[b + 1] * pos[c + 2] - pos[b + 2] * pos[c + 1])
         - pos[a + 1] * (pos[b] * pos[c + 2] - pos[b + 2] * pos[c])
         + pos[a + 2] * (pos[b] * pos[c + 1] - pos[b + 1] * pos[c]);
  }
  if (vol < 0) { for (let t = 0; t < idx.length; t += 3) { const k = idx[t + 1]; idx[t + 1] = idx[t + 2]; idx[t + 2] = k; } }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}
function ellipseRing(x, yc, zc, hh, hw, power, n) {
  const out = [], e = 2 / power;
  for (let j = 0; j < n; j++) {
    const a = 2 * Math.PI * j / n, c = Math.cos(a), s = Math.sin(a);
    out.push([x, yc + hh * Math.sign(s) * Math.pow(Math.abs(s), e), zc + hw * Math.sign(c) * Math.pow(Math.abs(c), e)]);
  }
  return out;
}
function bodyGeometry(b, side) {
  const x0 = b.st[0][0], x1 = b.st[b.st.length - 1][0], rings = [];
  for (let i = 0; i <= 90; i++) {
    const x = x0 + (x1 - x0) * i / 90;
    section(b.st, x);
    rings.push(ellipseRing(x, YC, side * b.z, HH, HW, b.power, 48));
  }
  return loft(rings);
}
SH.bodies.forEach(function (b) {
  (b.z > 0 ? [1, -1] : [1]).forEach(function (s) { addMesh(bodyGeometry(b, s), matBody, false); });
});
const cn = SH.canopy;                       // teardrop: [x, y, half length, height, half width]
(function () {
  const rings = [];
  for (let i = 0; i <= 40; i++) {
    const t = i / 40, r = Math.pow(Math.max(Math.sin(Math.PI * Math.pow(t, 0.75)), 0), 0.7);
    rings.push(ellipseRing(cn[0] - cn[2] + 2 * cn[2] * t, cn[1] - 0.12, 0, Math.max(cn[3] * r, 0.004),
                           Math.max(cn[4] * r, 0.004), 2, 28));
  }
  addMesh(loft(rings), matGlass, false);
})();
SH.intakes.forEach(function (k) {          // rounded inlet lip: [x, y, z, length, height, width]
  (k[2] > 0 ? [1, -1] : [1]).forEach(function (s) {
    const hh = k[4] / 2, hw = k[5] / 2, z = s * k[2], x = k[0];
    addMesh(loft([ellipseRing(x - 0.16, k[1], z, hh * 0.86, hw * 0.86, 3.5, 32), ellipseRing(x - 0.08, k[1], z, hh * 0.99, hw * 0.99, 3.5, 32),
                  ellipseRing(x + 0.45, k[1], z, hh * 0.96, hw * 0.96, 3.2, 32)]), matTrim, false);
    addMesh(loft([ellipseRing(x - 0.175, k[1], z, hh * 0.72, hw * 0.72, 3.5, 32),
                  ellipseRing(x - 0.12, k[1], z, hh * 0.70, hw * 0.70, 3.5, 32)]), matDark, false);
  });
});
SH.nozzles.forEach(function (n) {          // exhaust: [x, y, z, radius]
  (n[2] > 0 ? [1, -1] : [1]).forEach(function (s) {
    const r = n[3], z = s * n[2], x = n[0] - 0.3, flat = SH.flat_nozzles;
    const hh = flat ? r * 0.55 : r, hw = flat ? r * 1.15 : r, pw = flat ? 5 : 2;
    addMesh(loft([ellipseRing(x, n[1], z, hh, hw, pw, 32), ellipseRing(x + 0.3, n[1], z, hh * 0.97, hw * 0.97, pw, 32),
                  ellipseRing(x + 0.62, n[1], z, hh * 0.82, hw * 0.82, pw, 32)]), matMetal, false);
    addMesh(loft([ellipseRing(x + 0.5, n[1], z, hh * 0.64, hw * 0.64, pw, 24),
                  ellipseRing(x + 0.635, n[1], z, hh * 0.66, hw * 0.66, pw, 24)]), matDark, false);
    if (!flat) {                            // nozzle petals
      for (let i = 0; i < 12; i++) {
        const a = i / 12 * 2 * Math.PI;
        const g = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(x + 0.18, n[1] + hh * 1.005 * Math.sin(a), z + hw * 1.005 * Math.cos(a)),
          new THREE.Vector3(x + 0.62, n[1] + hh * 0.83 * Math.sin(a), z + hw * 0.83 * Math.cos(a))]);
        plane.add(new THREE.Line(g, panelMat));
      }
    }
  });
});

function chordAt(poly, z) {                 // leading and trailing edge x at span station z
  const xs = [];
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    if (a[1] !== b[1] && (z - a[1]) * (z - b[1]) <= 0) { xs.push(a[0] + (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1])); }
  }
  return [Math.min.apply(null, xs), Math.max.apply(null, xs)];
}
function spanStations(poly) {
  const zs = poly.map(function (p) { return p[1]; }).sort(function (a, b) { return a - b; });
  const lo = zs[0], hi = zs[zs.length - 1], eps = (hi - lo) * 1e-3, out = [];
  for (let i = 0; i <= 16; i++) { out.push(lo + eps + (hi - lo - 2 * eps) * i / 16); }
  zs.forEach(function (z) { if (z > lo + eps && z < hi - eps) { out.push(z); } });
  return out.sort(function (a, b) { return a - b; });
}
const NF = 22;                              // points per airfoil surface
function airfoilRing(le, te, tc) {          // NACA 4-digit thickness form, [x, y] pairs
  const c = Math.max(te - le, 0.02), up = [], lo = [];
  for (let i = 0; i <= NF; i++) {
    const x = 0.5 * (1 - Math.cos(Math.PI * i / NF));
    const y = 5 * tc * c * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1036 * x * x * x * x);
    up.push([le + x * c, y, x, 1]); lo.push([le + x * c, -y, x, -1]);
  }
  return up.reverse().concat(lo.slice(1, NF));
}
// a lifting surface: airfoil sections stacked along the span of a planform polygon
function surfaceRings(poly, tc, place) {
  return spanStations(poly).map(function (z) {
    const c = chordAt(poly, z);
    return airfoilRing(c[0], c[1], tc).map(function (q) { return place(q[0], q[1], z); });
  });
}
// wing pressure shading: illustrative pattern (suction on top), scaled by CL
function shadeWing(rings) {
  const marks = airfoilRing(0, 1, 0.06), neutral = [], press = [];
  const g = 0.3 + 0.7 * Math.min(Math.abs(P.cl) / 1.6, 1), sgn = P.cl >= 0 ? 1 : -1;
  const b0 = 0.55, b1 = 0.61, b2 = 0.70;
  function colour(xi, side) {
    let v = side > 0 ? -sgn * g * (0.15 + Math.pow(1 - xi, 1.3)) : sgn * g * (0.1 + 0.55 * Math.pow(1 - xi, 0.8));
    v = Math.max(-1, Math.min(1, v));
    const a = Math.abs(v), t = v < 0 ? [0.15, 0.40, 1.0] : [1.0, 0.25, 0.20];
    neutral.push(b0, b1, b2);
    press.push(b0 + (t[0] - b0) * a, b1 + (t[1] - b1) * a, b2 + (t[2] - b2) * a);
  }
  rings.forEach(function () { marks.forEach(function (q) { colour(q[2], q[3]); }); });
  colour(0.5, 1); colour(0.5, 1);           // the two cap centres
  return { neutral: new Float32Array(neutral), press: new Float32Array(press) };
}
function toRoot(poly, z) {                  // run the root into the fuselage so there is no gap
  const root = Math.min.apply(null, poly.map(function (p) { return p[1]; }));
  return poly.map(function (p) { return [p[0], p[1] === root ? Math.min(z, root) : p[1]]; });
}
const wingMeshes = [];
[1, -1].forEach(function (side) {
  const rings = surfaceRings(toRoot(MAIN, 0.4), 0.055, function (x, y, z) { return [x, y, side * z]; });
  const wg = loft(rings), shade = shadeWing(rings);
  wg.setAttribute('color', new THREE.BufferAttribute(shade.press.slice(), 3));
  wingMeshes.push({ geom: wg, shade: shade });
  addMesh(wg, new THREE.MeshStandardMaterial({ color: 0xffffff, vertexColors: true, metalness: 0.2, roughness: 0.55, side: THREE.DoubleSide }), false);
  // control-surface hinge line
  const hinge = spanStations(MAIN).map(function (z) {
    const c = chordAt(MAIN, z);
    return new THREE.Vector3(c[0] + 0.76 * (c[1] - c[0]), 0.012 + 0.022 * (c[1] - c[0]), side * z);
  });
  plane.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(hinge), panelMat));
  SH.wings.slice(1).forEach(function (w) {
    addMesh(loft(surfaceRings(w, 0.028, function (x, y, z) { return [x, y, side * z]; })), matBody, false);
  });
  SH.tails.forEach(function (w) {
    addMesh(loft(surfaceRings(toRoot(w, w[0][1] - 0.25), 0.045, function (x, y, z) { return [x, y, side * z]; })), matTrim, false);
  });
});
SH.fins.forEach(function (f) {
  (f.z > 0 ? [1, -1] : [1]).forEach(function (side) {
    const c = Math.cos(side * f.cant * DEG), s = Math.sin(side * f.cant * DEG);
    const flip = f.poly.some(function (p) { return p[1] < 0; });     // ventral fin
    const poly = f.poly.map(function (p) { return [p[0], flip ? -p[1] : p[1]]; });
    if (!flip) {                              // sink the root into the fuselage
      const top = Math.max.apply(null, poly.map(function (p) { return p[1]; }));
      poly.forEach(function (p, i) {
        if (p[1] !== 0) { return; }
        const upper = f.poly.filter(function (q) { return q[1] === top; });
        const xs = upper.map(function (q) { return q[0]; });
        const first = i === 0, tx = first ? Math.min.apply(null, xs) : Math.max.apply(null, xs);
        poly[i] = [p[0] - (tx - p[0]) * 0.35 / top, -0.35];
      });
    }
    const rings = surfaceRings(poly, 0.045, function (x, w, h) {
      const hh = flip ? -h : h;
      return [x, f.y + hh * c - w * s, side * f.z + hh * s + w * c];
    });
    addMesh(loft(rings), matTrim, false);
  });
});
(SH.rails || []).forEach(function (r) {     // wingtip missile: [x, z, length]
  [1, -1].forEach(function (side) {
    const rings = [];
    [[0, 0.004], [0.07, 0.065], [0.15, 0.075], [0.96, 0.075], [1, 0.05]].forEach(function (q) {
      rings.push(ellipseRing(r[0] + q[0] * r[2], 0, side * r[1], q[1], q[1], 2, 16));
    });
    addMesh(loft(rings), matTrim, false);
    [0.12, 0.86].forEach(function (at) {
      const x = r[0] + at * r[2];
      addMesh(loft(surfaceRings([[x, 0.05], [x + 0.2, 0.24], [x + 0.3, 0.24], [x + 0.3, 0.05]], 0.05,
        function (px, y, z) { return [px, y, side * (r[1] + z)]; })), matTrim, false);
    });
  });
});

// ---- soft round sprite for tracer dots
function makeSprite() {
  const c = document.createElement('canvas'); c.width = 64; c.height = 64;
  const g = c.getContext('2d');
  const gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.35, 'rgba(255,255,255,0.65)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
const spriteTex = makeSprite();

// ---- static streamline geometry
function lineGeometry(list, cmap, bright) {
  let total = 0;
  list.forEach(function (L) { total += (L.n - 1) * 2; });
  const pos = new Float32Array(total * 3), col = new Float32Array(total * 3);
  let pi = 0;
  list.forEach(function (L) {
    const len = (L.n - 1) * L.h;
    for (let i = 0; i < L.n - 1; i++) {
      for (let e = 0; e < 2; e++) {
        const k = i + e, s = k * L.h;
        pos[pi * 3] = L.pts[3 * k]; pos[pi * 3 + 1] = L.pts[3 * k + 1]; pos[pi * 3 + 2] = L.pts[3 * k + 2];
        cmap(L.sp[k]);
        const f = bright * Math.min(1, s / 2.5) * Math.min(1, (len - s) / 3.5);
        col[pi * 3] = CR * f; col[pi * 3 + 1] = CG * f; col[pi * 3 + 2] = CB * f;
        pi++;
      }
    }
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  return g;
}
function lineObject(list, cmap, bright, opacity) {
  const o = new THREE.LineSegments(lineGeometry(list, cmap, bright), new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity: opacity, blending: THREE.AdditiveBlending, depthWrite: false }));
  o.frustumCulled = false;
  return o;
}

// ---- tracer dots that drift along the streamlines at the local air speed
function makeTracers(list, perLine, trail, spacing, cmap, size) {
  const items = [];
  list.forEach(function (L) {
    const len = (L.n - 1) * L.h;
    for (let k = 0; k < perLine; k++) { items.push({ L: L, len: len, s: (k + Math.random()) / perLine * len }); }
  });
  const count = Math.max(items.length * trail, 1);
  const pos = new Float32Array(count * 3), col = new Float32Array(count * 3);
  const g = new THREE.BufferGeometry();
  const pa = new THREE.BufferAttribute(pos, 3), cb = new THREE.BufferAttribute(col, 3);
  pa.setUsage(THREE.DynamicDrawUsage); cb.setUsage(THREE.DynamicDrawUsage);
  g.setAttribute('position', pa); g.setAttribute('color', cb);
  const pts = new THREE.Points(g, new THREE.PointsMaterial({
    size: size, map: spriteTex, vertexColors: true, transparent: true, depthWrite: false,
    blending: THREE.AdditiveBlending, sizeAttenuation: true }));
  pts.frustumCulled = false;
  let SX = 0, SY = 0, SZ = 0, SR = 1;
  function sample(L, s) {
    let idx = s / L.h, i0 = Math.floor(idx);
    if (i0 < 0) { i0 = 0; idx = 0; }
    if (i0 > L.n - 2) { i0 = L.n - 2; idx = L.n - 1; }
    const f = idx - i0, a = 3 * i0, b = a + 3;
    SX = L.pts[a] + (L.pts[b] - L.pts[a]) * f;
    SY = L.pts[a + 1] + (L.pts[b + 1] - L.pts[a + 1]) * f;
    SZ = L.pts[a + 2] + (L.pts[b + 2] - L.pts[a + 2]) * f;
    SR = L.sp[i0] + (L.sp[i0 + 1] - L.sp[i0]) * f;
  }
  function update(dt) {
    let o = 0;
    for (let q = 0; q < items.length; q++) {
      const it = items[q];
      sample(it.L, it.s);
      it.s += SR * U * dt;
      if (it.s >= it.len) { it.s -= it.len; }
      for (let j = 0; j < trail; j++) {
        const sj = it.s - j * spacing;
        if (sj < 0) { pos[o * 3] = 0; pos[o * 3 + 1] = -50; pos[o * 3 + 2] = 0; col[o * 3] = 0; col[o * 3 + 1] = 0; col[o * 3 + 2] = 0; o++; continue; }
        sample(it.L, sj);
        cmap(SR);
        const tail = Math.pow(1 - j / trail, 1.5);
        const f = tail * Math.min(1, sj / 2.5) * Math.min(1, (it.len - sj) / 3.5);
        const wmix = 0.5;
        pos[o * 3] = SX; pos[o * 3 + 1] = SY; pos[o * 3 + 2] = SZ;
        col[o * 3] = (CR + (1 - CR) * wmix) * f; col[o * 3 + 1] = (CG + (1 - CG) * wmix) * f; col[o * 3 + 2] = (CB + (1 - CB) * wmix) * f;
        o++;
      }
    }
    pa.needsUpdate = true; cb.needsUpdate = true;
  }
  update(0);
  return { points: pts, update: update };
}

// ---- layers
const gStream = new THREE.Group(), gTrace = new THREE.Group(), gVortex = new THREE.Group();
plane.add(gStream); plane.add(gTrace); plane.add(gVortex);
gStream.add(lineObject(mainLines, cmapSpeed, 0.55, 0.8));
const mainTracers = makeTracers(mainLines, 4, 10, 0.22, cmapSpeed, 0.24);
gTrace.add(mainTracers.points);

let vortexTracers = null, vortexParts = [];
function buildVortex(gain) {
  vortexParts.forEach(function (o) { gVortex.remove(o); if (o.geometry) { o.geometry.dispose(); } });
  vortexParts = [];
  const vl = vortexLines(gain);
  const lo = lineObject(vl, cmapVortex, 0.85, 0.95);
  gVortex.add(lo); vortexParts.push(lo);
  // thin bright cores along each trailing leg
  [1, -1].forEach(function (sgn) {
    const g = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(TIPR[0], TIPR[1], sgn * BS),
      new THREE.Vector3(TIPR[0] + 20 * ca, TIPR[1] + 20 * sa, sgn * BS)]);
    const l = new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0xf9a8d4, transparent: true, opacity: 0.35 }));
    gVortex.add(l); vortexParts.push(l);
  });
  vortexTracers = makeTracers(vl, 2, 8, 0.2, cmapVortex, 0.24);
  gVortex.add(vortexTracers.points); vortexParts.push(vortexTracers.points);
}
buildVortex(1);

// ---- labels, arrows, alpha reference (world frame)
function label(text, color, scale) {
  const c = document.createElement('canvas'); c.width = 320; c.height = 80;
  const g = c.getContext('2d');
  g.font = '600 30px Inter, system-ui, sans-serif'; g.fillStyle = color;
  g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, 160, 40);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthTest: false }));
  sp.scale.set(scale * 4, scale, 1); sp.renderOrder = 20;
  return sp;
}
const gForce = new THREE.Group(), gRef = new THREE.Group();
scene.add(gForce); scene.add(gRef);
try {
  const wind = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(-15, 4.8, 0), 4.5, 0x38bdf8, 0.8, 0.45);
  gRef.add(wind);
  const wl = label('WIND  ' + P.V + ' m/s', '#7dd3fc', 0.9); wl.position.set(-12.7, 6.0, 0); gRef.add(wl);
  const mkDash = function (a, b, color) {
    const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(a[0], a[1], a[2]), new THREE.Vector3(b[0], b[1], b[2])]);
    const l = new THREE.Line(g, new THREE.LineDashedMaterial({ color: color, dashSize: 0.4, gapSize: 0.25 }));
    l.computeLineDistances(); return l;
  };
  gRef.add(mkDash([-10, 0, 0], [12, 0, 0], 0x38bdf8));
  const cl = mkDash([-10, 0, 0], [12, 0, 0], 0xf97316); plane.add(cl); gRef.userData.plane = cl;
  const arc = [];
  for (let i = 0; i <= 24; i++) { const th = alpha * i / 24; arc.push(new THREE.Vector3(-7.5 * Math.cos(th), 7.5 * Math.sin(th), 0)); }
  const ag = new THREE.BufferGeometry().setFromPoints(arc);
  gRef.add(new THREE.Line(ag, new THREE.LineBasicMaterial({ color: 0xfbbf24 })));
  const al = label('\u03b1 = ' + P.alpha.toFixed(1) + '\u00b0', '#fbbf24', 0.8);
  al.position.set(-9.6 * Math.cos(alpha / 2) - 0.6, 9.6 * Math.sin(alpha / 2) + 0.9, 0); gRef.add(al);

  const Lh = Math.min(Math.max(Math.abs(P.cl) / 1.6 * 4, 0.35), 5.5);
  const Dh = Math.max(Lh / Math.max(Math.abs(P.ld), 0.2), 0.18);
  const sign = P.cl >= 0 ? 1 : -1;
  const la = new THREE.ArrowHelper(new THREE.Vector3(0, sign, 0), new THREE.Vector3(1.5, 0, 0), Lh, 0xfacc15, Math.min(0.55, Lh * 0.5), 0.32);
  const da = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(1.5, 0, 0), Dh, 0xf97316, Math.min(0.45, Dh * 0.6), 0.28);
  [la, da].forEach(function (a) {
    a.line.material.depthTest = false; a.cone.material.depthTest = false; a.line.renderOrder = 10; a.cone.renderOrder = 10;
    gForce.add(a);
  });
  const ll = label('LIFT  ' + P.lift_kn.toFixed(0) + ' kN', '#facc15', 0.75); ll.position.set(1.5, sign * (Lh + 0.9), 0); gForce.add(ll);
  const dl = label('DRAG  ' + P.drag_kn.toFixed(0) + ' kN', '#fb923c', 0.75); dl.position.set(1.5 + Dh + 2.6, 0.2, 0); gForce.add(dl);
} catch (e) { /* labels and arrows are optional */ }

// ---- HUD
$('hud').innerHTML =
  '<div class="t">AEROLAB &middot; AIRFLOW</div><div class="n">' + P.name + '</div>' +
  '<div class="r"><span>Airspeed</span><b class="mono">' + P.V + ' m/s</b></div>' +
  '<div class="r"><span>Mach</span><b class="mono">' + P.mach.toFixed(2) + '</b></div>' +
  '<div class="r"><span>Angle of attack</span><b class="mono">' + P.alpha.toFixed(1) + '&deg;</b></div>' +
  '<div class="r"><span>C<sub>L</sub></span><b class="mono">' + P.cl.toFixed(3) + '</b></div>' +
  '<div class="r"><span>L/D</span><b class="mono">' + P.ld.toFixed(2) + '</b></div>';

// ---- controls
const state = { speed: 1 };
function bindCheck(id, fn) { $(id).addEventListener('change', function (e) { fn(e.target.checked); }); }
bindCheck('c_stream', function (v) { gStream.visible = v; });
bindCheck('c_anim', function (v) { gTrace.visible = v; if (vortexTracers) { vortexTracers.points.visible = v; } });
bindCheck('c_vort', function (v) { gVortex.visible = v; });
bindCheck('c_boost', function (v) { buildVortex(v ? 2.5 : 1); vortexTracers.points.visible = $('c_anim').checked; });
bindCheck('c_press', function (v) {
  wingMeshes.forEach(function (w) {
    w.geom.attributes.color.array.set(v ? w.shade.press : w.shade.neutral);
    w.geom.attributes.color.needsUpdate = true;
  });
  $('presskey').style.display = v ? 'block' : 'none';
});
bindCheck('c_force', function (v) { gForce.visible = v; });
bindCheck('c_ref', function (v) { gRef.visible = v; if (gRef.userData.plane) { gRef.userData.plane.visible = v; } });
bindCheck('c_orbit', function (v) { controls.autoRotate = v; });
$('s_speed').addEventListener('input', function (e) { state.speed = parseFloat(e.target.value); });
const viewBtns = document.querySelectorAll('#views .btn');
viewBtns.forEach(function (b) {
  b.addEventListener('click', function () {
    viewBtns.forEach(function (x) { x.classList.remove('on'); });
    b.classList.add('on'); setView(b.getAttribute('data-v'));
  });
});
if (!wingMeshes.length) { $('presskey').style.display = 'none'; $('c_press').disabled = true; }

// ---- main loop
$('loading').style.display = 'none';
let last = performance.now();
function animate(now) {
  requestAnimationFrame(animate);
  let dt = (now - last) / 1000; last = now;
  if (!(dt > 0)) { dt = 0.016; }
  dt = Math.min(dt, 0.05) * state.speed;
  if (gTrace.visible) { mainTracers.update(dt); }
  if (gVortex.visible && vortexTracers && vortexTracers.points.visible) { vortexTracers.update(dt); }
  controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);
window.addEventListener('resize', function () {
  renderer.setSize(W(), H()); camera.aspect = W() / H(); camera.updateProjectionMatrix();
});
/*TESTHOOK*/
}, 40);
})();
</script>
</body>
</html>
"""


def build_airflow_html(params: dict, height: int = 700) -> str:
    """Return the full HTML page for the 3D airflow view."""
    params = dict(params, shape=SHAPES[params["name"]])
    return (HTML_TEMPLATE
            .replace("__PARAMS__", json.dumps(params))
            .replace("__HEIGHT__", str(int(height))))
