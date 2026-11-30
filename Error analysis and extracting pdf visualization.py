# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 20:33:26 2026

@author: lamth
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

FALLBACK = np.array([
    [2.54, 51.09], [2.85, 51.23], [3.23, 51.37], [3.65, 51.30], [4.05, 51.38],
    [4.48, 51.48], [4.95, 51.45], [5.48, 51.25], [5.82, 50.85], [6.15, 50.65],
    [6.42, 50.32], [6.12, 49.95], [5.85, 49.55], [5.48, 49.52], [5.15, 49.75],
    [4.72, 49.92], [4.22, 50.08], [3.75, 50.28], [3.22, 50.52], [2.85, 50.78],
    [2.54, 51.09],
])


def load_border(path_str="BEL.geojson", n=2048):
    p = Path(path_str)
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8"))
        feat = raw["features"][0] if isinstance(raw, dict) and raw.get("type") == "FeatureCollection" else raw
        g = feat["geometry"]
        ring = g["coordinates"][0] if g["type"] == "Polygon" else max((poly[0] for poly in g["coordinates"]), key=len)
        coords = np.asarray(ring, dtype=float)[:, :2]
        if not np.allclose(coords[0], coords[-1]):
            coords = np.vstack([coords, coords[0]])
    else:
        coords = FALLBACK
    d = np.diff(coords, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
    su = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.interp(su, s, coords[:, 0]), np.interp(su, s, coords[:, 1])


def top_modes(sig, max_k=300):
    spec = np.fft.rfft(sig) / len(sig)
    dc = float(np.real(spec[0]))
    mags = np.abs(spec)
    mags[0] = 0.0
    idx = np.argsort(-mags)[:min(max_k, len(spec) - 1)]
    return dc, idx, 2.0 * spec[idx]


def recon_1d(dc, idx, coeffs, k, t):
    out = np.full_like(t, dc, dtype=float)
    for j in range(k):
        ang = 2.0 * np.pi * idx[j] * t
        out += np.real(coeffs[j]) * np.cos(ang) - np.imag(coeffs[j]) * np.sin(ang)
    return out


def main():
    max_k = 300
    bx, by = load_border("BEL.geojson")
    cos_s = float(np.cos(np.deg2rad(np.mean(by))))
    xp, yp = bx * cos_s, by

    xdc, xidx, xc = top_modes(xp, max_k)
    ydc, yidx, yc = top_modes(yp, max_k)
    k_cap = min(max_k, len(xidx))
    ks = np.arange(1, k_cap + 1)
    t = np.linspace(0.0, 1.0, len(bx), endpoint=False)
    denom = float(np.sqrt(np.sum((xp - np.mean(xp)) ** 2 + (yp - np.mean(yp)) ** 2)))

    # Analysis 1: Relative approximation error across K = 1..300
    errs = np.array([
        100.0 * np.sqrt(np.sum((xp - recon_1d(xdc, xidx, xc, int(k), t)) ** 2 +
                               (yp - recon_1d(ydc, yidx, yc, int(k), t)) ** 2)) / denom
        for k in ks
    ])

    # Analysis 2: Ranked harmonic amplitudes & cumulative amplitude share
    amps = np.sqrt(np.abs(xc[:k_cap]) ** 2 + np.abs(yc[:k_cap]) ** 2)
    cum_share = 100.0 * np.cumsum(amps) / np.sum(amps)

    limit_k = min(300, k_cap)
    print("Analysis 1 (Relative Error, 100 rows, step = 3):")
    for k in range(3, limit_k + 1, 3):
        print(f"  K={k:3d}: error = {errs[k - 1]:.4f}%")

    print("\nAnalysis 2 (Cumulative Amplitude Share, 100 rows, step = 3):")
    for k in range(3, limit_k + 1, 3):
        print(f"  Top {k:3d}: {cum_share[k - 1]:.4f}% (mode #{xidx[k - 1]}/{yidx[k - 1]}, amp={amps[k - 1]:.4f})")

    # --- PDF 1: Error Curve + Early-K Zoom Inset ---
    fig1, ax1 = plt.subplots(figsize=(8, 4.8))
    ax1.plot(ks, errs, lw=2, color="#0f766e", label="Relative error (%)")
    for mk in [3, 15, 60, 300]:
        if mk <= k_cap:
            ax1.scatter([mk], [errs[mk - 1]], color="#dc2626", zorder=5, s=28)
            ax1.annotate(f"K={mk}: {errs[mk - 1]:.2f}%", (mk, errs[mk - 1]),
                         textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax1.set_title("La Belgique: Border Reconstruction Error vs. Harmonics (K = 1..300)")
    ax1.set_xlabel("Number of Harmonics (K)")
    ax1.set_ylabel("Relative Error (%)")
    ax1.grid(True, alpha=0.3)

    ax_ins = ax1.inset_axes([0.45, 0.42, 0.50, 0.48])
    zoom_n = min(50, k_cap)
    ax_ins.plot(ks[:zoom_n], errs[:zoom_n], lw=1.8, color="#0f766e")
    ax_ins.set_title("Zoom: First 50 Harmonics", fontsize=9)
    ax_ins.grid(True, alpha=0.3)
    ax_ins.tick_params(labelsize=8)
    fig1.tight_layout()
    fig1.savefig("fig1_error_convergence.pdf")
    plt.close(fig1)

    # --- PDF 2: Two-Panel Amplitude Spectrum & Cumulative Share ---
    fig2, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    ax_top.bar(ks, amps, width=0.85, color="#d97706", alpha=0.85)
    ax_top.set_yscale("log")
    ax_top.set_ylabel("Amplitude (log scale)")
    ax_top.set_title("La Belgique: Ranked Harmonic Amplitudes & Cumulative Share")
    ax_top.grid(True, which="both", alpha=0.25)

    ax_bot.plot(ks, cum_share, lw=2, color="#1d4ed8")
    for target in [90.0, 99.0]:
        ax_bot.axhline(target, ls="--", lw=1, color="#64748b", alpha=0.8)
        hit = np.argmax(cum_share >= target)
        if cum_share[hit] >= target:
            ax_bot.annotate(f"{target:.0f}% at K={ks[hit]}", (ks[hit], target),
                            textcoords="offset points", xytext=(8, -12), fontsize=8, color="#1e3a8a")
    ax_bot.set_xlabel("Harmonic Rank (sorted from strongest to weakest)")
    ax_bot.set_ylabel("Cumulative Share (%)")
    ax_bot.set_ylim(min(50.0, float(cum_share[0]) - 5.0), 102)
    ax_bot.grid(True, alpha=0.3)

    fig2.tight_layout()
    fig2.savefig("fig2_harmonic_energy.pdf")
    plt.close(fig2)
    print("\nSaved detailed fig1_error_convergence.pdf and fig2_harmonic_energy.pdf")


if __name__ == "__main__":
    main()