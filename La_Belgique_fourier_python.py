# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 15:47:58 2026

@author: lamth
"""

import json
from pathlib import Path
import numpy as np

FALLBACK = np.array([
    [2.54, 51.09], [2.85, 51.23], [3.23, 51.37], [3.65, 51.30],
    [4.05, 51.38], [4.48, 51.48], [4.95, 51.45], [5.48, 51.25],
    [5.82, 50.85], [6.15, 50.65], [6.42, 50.32], [6.12, 49.95],
    [5.85, 49.55], [5.48, 49.52], [5.15, 49.75], [4.72, 49.92],
    [4.22, 50.08], [3.75, 50.28], [3.22, 50.52], [2.85, 50.78],
    [2.54, 51.09],
])

p = Path("BEL_10m.geo.json")
if p.exists():
    feat = json.loads(p.read_text(encoding="utf-8"))
    g = feat["geometry"]
    ring = g["coordinates"][0] if g["type"] == "Polygon" else max((poly[0] for poly in g["coordinates"]), key=len)
    coords = np.asarray(ring, dtype=float)[:, :2]
    if not np.allclose(coords[0], coords[-1]):
        coords = np.vstack([coords, coords[0]])
else:
    coords = FALLBACK

seg = np.hypot(*np.diff(coords, axis=0).T)
s = np.concatenate([[0.0], np.cumsum(seg)])
su = np.linspace(0.0, s[-1], 2048, endpoint=False)
bx, by = np.interp(su, s, coords[:, 0]), np.interp(su, s, coords[:, 1])

def modes_1d(sig, max_k=300):
    n = len(sig)
    spec = np.fft.rfft(sig) / n
    dc = float(np.real(spec[0]))
    mags = np.abs(spec)
    mags[0] = 0.0
    idx = np.argsort(-mags)[:min(max_k, len(spec) - 1)]
    c = 2.0 * spec[idx]
    return {"dc": dc, "modes": idx.astype(int).tolist(), "re": np.real(c).tolist(), "im": np.imag(c).tolist()}

payload = {
    "bx": bx.tolist(),
    "by": by.tolist(),
    "cosScale": float(np.cos(np.deg2rad(np.mean(by)))),
    "xFourier": modes_1d(bx),
    "yFourier": modes_1d(by),
    "maxK": 300,
    "defaultK": 25,
    "loopSeconds": 4.0,
}

html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>La Belgique — Split Fourier Epicycles</title>
<style>
body{margin:0;background:#0b0d10;color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;display:flex;flex-direction:column;align-items:center;padding:18px}
.controls{display:flex;flex-wrap:wrap;gap:16px;align-items:center;justify-content:center;background:#141820;border:1px solid #262c38;border-radius:10px;padding:12px 18px;margin-bottom:14px;max-width:780px;width:100%;box-sizing:border-box}
label{font-size:14px;color:#cbd5e1}
input[type="range"]{width:220px;accent-color:#facc15;cursor:pointer}
button{background:#1e2533;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:13px}
button:hover{background:#2b3548}
canvas{background:#0b0d10;border-radius:12px;max-width:100%;height:auto}
</style>
</head>
<body>
<div class="controls">
<label for="kSlider">Harmonics (K): <strong id="kValue">__DK__</strong></label>
<input id="kSlider" type="range" min="1" max="__MK__" value="__DK__" />
<button id="playBtn">⏸ Pause</button>
<button id="restartBtn">↺ Restart</button>
</div>
<canvas id="scene" width="780" height="1080"></canvas>
<script>
const DATA = __DATA__;
const canvas = document.getElementById("scene"), ctx = canvas.getContext("2d");
const kSlider = document.getElementById("kSlider"), kValue = document.getElementById("kValue");
const playBtn = document.getElementById("playBtn"), restartBtn = document.getElementById("restartBtn");
let currentK = DATA.defaultK, playing = true, t = 0.0, traced = [], lastTime = performance.now();
const meanXPhys = DATA.bx.reduce((a, x) => a + x * DATA.cosScale, 0) / DATA.bx.length;
const meanYLat = DATA.by.reduce((a, b) => a + b, 0) / DATA.by.length;
const denomSq = DATA.bx.reduce((a, x, i) => {
  const dx = x * DATA.cosScale - meanXPhys, dy = DATA.by[i] - meanYLat;
  return a + dx * dx + dy * dy;
}, 0);
let errorPct = 0;

function eval1D(f, k, tv) {
  let v = f.dc;
  for (let i = 0; i < k; i++) {
    const ang = 2 * Math.PI * f.modes[i] * tv;
    v += f.re[i] * Math.cos(ang) - f.im[i] * Math.sin(ang);
  }
  return v;
}

function evalJoints(f, k, tv, xs, ys) {
  let cx = 0, cy = 0;
  const pts = [[0, 0]];
  for (let i = 0; i < k; i++) {
    const ang = 2 * Math.PI * f.modes[i] * tv;
    const pr = f.re[i] * Math.cos(ang) - f.im[i] * Math.sin(ang);
    const pi = f.re[i] * Math.sin(ang) + f.im[i] * Math.cos(ang);
    cx += pr * xs; cy += pi * ys;
    pts.push([cx, cy]);
  }
  return pts;
}

function recomputeError(k) {
  const n = DATA.bx.length;
  let num = 0;
  for (let i = 0; i < n; i++) {
    const ti = i / n;
    const dx = DATA.bx[i] * DATA.cosScale - eval1D(DATA.xFourier, k, ti) * DATA.cosScale;
    const dy = DATA.by[i] - eval1D(DATA.yFourier, k, ti);
    num += dx * dx + dy * dy;
  }
  errorPct = denomSq > 0 ? 100 * Math.sqrt(num / denomSq) : 0;
}

function resetTrace() { t = 0.0; traced = []; }
recomputeError(currentK);
kSlider.addEventListener("input", () => { currentK = +kSlider.value; kValue.textContent = currentK; recomputeError(currentK); resetTrace(); });
playBtn.addEventListener("click", () => { playing = !playing; playBtn.textContent = playing ? "⏸ Pause" : "▶ Play"; lastTime = performance.now(); });
restartBtn.addEventListener("click", resetTrace);

const pxPerDeg = 145;
function mapToPx(lon, lat) {
  return [canvas.width * 0.54 + (lon * DATA.cosScale - meanXPhys) * pxPerDeg, canvas.height * 0.56 - (lat - meanYLat) * pxPerDeg];
}

function drawFrame(now) {
  const dt = Math.min((now - lastTime) / 1000, 0.05);
  lastTime = now;
  if (playing) { t += dt / DATA.loopSeconds; if (t >= 1.0) { t -= 1.0; traced = []; } }

  ctx.fillStyle = "#0b0d10"; ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#f8fafc"; ctx.font = "bold 34px sans-serif"; ctx.textAlign = "left"; ctx.fillText("La Belgique", 42, 74);
  ctx.fillStyle = "#94a3b8"; ctx.font = "18px sans-serif"; ctx.fillText("drawn with Fourier epicycles", 42, 104);
  ctx.fillStyle = "#f8fafc"; ctx.font = "bold 30px sans-serif"; ctx.textAlign = "right"; ctx.fillText("N = " + currentK, canvas.width - 42, 74);
  ctx.fillStyle = "#94a3b8"; ctx.font = "17px sans-serif"; ctx.fillText("error " + errorPct.toFixed(2) + "%", canvas.width - 42, 103);

  ctx.strokeStyle = "#2b313c"; ctx.lineWidth = 2; ctx.beginPath();
  DATA.bx.forEach((lon, i) => { const [px, py] = mapToPx(lon, DATA.by[i]); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
  ctx.closePath(); ctx.stroke();

  const [penX, penY] = mapToPx(eval1D(DATA.xFourier, currentK, t), eval1D(DATA.yFourier, currentK, t));

  const yWheel = [155, canvas.height * 0.56];
  let yRad = 0;
  for (let i = 0; i < currentK; i++) yRad += Math.hypot(DATA.yFourier.re[i], DATA.yFourier.im[i]) * pxPerDeg;
  ctx.strokeStyle = "#272b33"; ctx.lineWidth = 1.5; ctx.beginPath();
  ctx.arc(yWheel[0], yWheel[1], Math.max(yRad, 6), 0, 2 * Math.PI); ctx.stroke();

  const yJ = evalJoints(DATA.yFourier, currentK, t, pxPerDeg, pxPerDeg);
  ctx.strokeStyle = "#2dd4bf"; ctx.lineWidth = 2; ctx.beginPath();
  yJ.forEach(([pr, pi], idx) => { const px = yWheel[0] + pi, py = yWheel[1] - pr; idx ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
  ctx.stroke();
  const yTipX = yWheel[0] + yJ[yJ.length - 1][1], yTipY = yWheel[1] - yJ[yJ.length - 1][0];

  const xWheel = [canvas.width * 0.54, 285];
  let xRad = 0;
  for (let i = 0; i < currentK; i++) xRad += Math.hypot(DATA.xFourier.re[i], DATA.xFourier.im[i]) * DATA.cosScale * pxPerDeg;
  ctx.strokeStyle = "#272b33"; ctx.lineWidth = 1.5; ctx.beginPath();
  ctx.arc(xWheel[0], xWheel[1], Math.max(xRad, 6), 0, 2 * Math.PI); ctx.stroke();

  const xJ = evalJoints(DATA.xFourier, currentK, t, DATA.cosScale * pxPerDeg, DATA.cosScale * pxPerDeg);
  ctx.strokeStyle = "#facc15"; ctx.lineWidth = 2; ctx.beginPath();
  xJ.forEach(([pr, pi], idx) => { const px = xWheel[0] + pr, py = xWheel[1] - pi; idx ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
  ctx.stroke();
  const xTipX = xWheel[0] + xJ[xJ.length - 1][0], xTipY = xWheel[1] - xJ[xJ.length - 1][1];

  ctx.save(); ctx.setLineDash([5, 5]); ctx.strokeStyle = "rgba(148,163,184,0.55)"; ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.moveTo(yTipX, yTipY); ctx.lineTo(penX, yTipY); ctx.lineTo(penX, penY);
  ctx.moveTo(xTipX, xTipY); ctx.lineTo(xTipX, penY); ctx.lineTo(penX, penY);
  ctx.stroke(); ctx.restore();

  traced.push([penX, penY]);
  if (traced.length > 1) {
    ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 3; ctx.beginPath();
    traced.forEach(([px, py], idx) => idx ? ctx.lineTo(px, py) : ctx.moveTo(px, py));
    ctx.stroke();
  }
  ctx.fillStyle = "#ffffff"; ctx.beginPath(); ctx.arc(penX, penY, 5.5, 0, 2 * Math.PI); ctx.fill();

  ctx.textAlign = "left";
  ctx.font = "bold 18px sans-serif"; ctx.fillStyle = "#facc15"; ctx.fillText("x(t)", 44, canvas.height - 68);
  ctx.fillStyle = "#cbd5e1"; ctx.font = "16px sans-serif"; ctx.fillText(currentK + " arms, cosine + sine", 92, canvas.height - 68);
  ctx.font = "bold 18px sans-serif"; ctx.fillStyle = "#2dd4bf"; ctx.fillText("y(t)", 44, canvas.height - 38);
  ctx.fillStyle = "#cbd5e1"; ctx.font = "16px sans-serif"; ctx.fillText(currentK + " arms, cosine + sine", 92, canvas.height - 38);

  requestAnimationFrame(drawFrame);
}
requestAnimationFrame(drawFrame);
</script>
</body>
</html>"""

out = html.replace("__DK__", str(payload["defaultK"])).replace("__MK__", str(payload["maxK"])).replace("__DATA__", json.dumps(payload))
Path("belgium_split_epicycles.html").write_text(out, encoding="utf-8")
print("Wrote 4.0s HTML successfully.")
