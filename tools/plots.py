#!/usr/bin/env python3
"""Figures for the lunar TRN study, from the CSV files written by build/monte_carlo.

Usage:  ./build/monte_carlo 500 results  &&  python3 tools/plots.py results
Writes PNGs to docs/.
"""
import csv
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
OUT = ROOT / "docs"
OUT.mkdir(exist_ok=True)

BG, PANEL, FG, MUTED, GRID = "#07111D", "#0B1826", "#DCE6F0", "#8FA3B8", "#22344A"
AMBER, CYAN, RED, GREY = "#F2A900", "#4CC3E8", "#E8604C", "#7F93A8"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID, "axes.labelcolor": FG,
    "xtick.color": FG, "ytick.color": FG, "text.color": FG, "font.size": 10.5, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.facecolor": BG, "legend.edgecolor": GRID,
    "legend.labelcolor": FG, "savefig.facecolor": BG,
})


def load(name):
    with open(RES / name) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if k != "case" else 0 for r in rows]) if k != "case"
            else np.array([r[k] for r in rows]) for k in rows[0]}


def terrain(x, y):
    tp = 2 * np.pi
    return (40 * np.sin(tp * x / 3500) * np.cos(tp * y / 2700) + 25 * np.sin(tp * (x + y) / 1800)
            + 15 * np.cos(tp * x / 900))


stats = {c: load(f"stats_{c}.csv") for c in ("imu", "imu_alt", "imu_alt_trn")}
land = load("landing.csv")
nom = load("nominal.csv")
cr = load("craters.csv")
N_RUNS = int(land["run"].max()) + 1


def ellipse(xy, nsig=3.0, n=200):
    c = np.cov(xy.T)
    w, v = np.linalg.eigh(c)
    th = np.linspace(0, 2 * np.pi, n)
    pts = (v @ np.diag(nsig * np.sqrt(w)) @ np.vstack([np.cos(th), np.sin(th)])).T
    return pts + xy.mean(0)


# ---------------------------------------------------------------- 1. descent overview
fig = plt.figure(figsize=(13, 5.2))
ax = fig.add_axes([0.06, 0.13, 0.52, 0.76])
xs = np.linspace(-15000, 1500, 800)
ax.fill_between(xs / 1e3, -400, terrain(xs, 0), color="#1A2A3C", lw=0)
ax.plot(xs / 1e3, terrain(xs, 0), color=GREY, lw=1)
used = nom["n_craters"] > 0
ax.plot(nom["x"] / 1e3, nom["z"], color=FG, lw=1.4, zorder=3)
ax.scatter(nom["x"][used] / 1e3, nom["z"][used], s=14, color=AMBER, zorder=4, label="crater images used (1 Hz)")
ax.scatter(nom["x"][~used] / 1e3, nom["z"][~used], s=10, color=CYAN, zorder=4, label="IMU + altimeter only")
for k in range(0, len(nom["t"]), 20):  # camera field of view
    if not used[k]:
        continue
    x0, z0 = nom["x"][k], nom["z"][k]
    half = (z0 - terrain(x0, 0)) * np.tan(np.radians(20))
    ax.plot([x0 / 1e3, (x0 - half) / 1e3], [z0, terrain(x0 - half, 0)], color=AMBER, lw=0.6, alpha=0.5)
    ax.plot([x0 / 1e3, (x0 + half) / 1e3], [z0, terrain(x0 + half, 0)], color=AMBER, lw=0.6, alpha=0.5)
    ax.annotate(f"t = {nom['t'][k]:.0f} s", (x0 / 1e3, z0), xytext=(4, 8), textcoords="offset points",
                color=MUTED, fontsize=8.5)
ax.plot(0, terrain(0, 0), marker="v", color=RED, ms=9, zorder=5, label="landing site")
ax.set_xlim(-15, 1.5)
ax.set_ylim(-400, 6800)
ax.set_xlabel("downrange [km]")
ax.set_ylabel("altitude [m]")
ax.set_title("Powered descent: 6 km to 60 m above the site in 190 s", color=FG, fontsize=11.5, loc="left")
ax.legend(loc="upper right", fontsize=9)

bx = fig.add_axes([0.64, 0.13, 0.33, 0.76])
bx.scatter(cr["x"] / 1e3, cr["y"] / 1e3, s=3, color=GREY, alpha=0.7, label="crater catalog (1500)")
bx.plot(nom["x"] / 1e3, nom["y"] / 1e3, color=FG, lw=1.2)
for k in range(0, len(nom["t"]), 20):
    if not used[k]:
        continue
    h = nom["z"][k] - terrain(nom["x"][k], 0)
    half = h * np.tan(np.radians(20)) / 1e3
    bx.add_patch(plt.Rectangle((nom["x"][k] / 1e3 - half, -half), 2 * half, 2 * half, fill=False,
                               ec=AMBER, lw=0.8, alpha=0.8))
bx.plot(0, 0, marker="v", color=RED, ms=8)
bx.set_xlim(-16, 2)
bx.set_ylim(-4, 4)
bx.set_aspect("equal")
bx.set_xlabel("downrange [km]")
bx.set_ylabel("crossrange [km]")
bx.set_title("Crater map and camera footprints", color=FG, fontsize=11.5, loc="left")
bx.legend(loc="lower left", fontsize=8.5, markerscale=3)
fig.savefig(OUT / "descent_overview.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 2. navigation error, TRN case
s = stats["imu_alt_trn"]
tr = load("traces_imu_alt_trn.csv")
fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
lims = (16, 16, 3)
for j, (key, lab) in enumerate((("x", "downrange"), ("y", "crossrange"), ("z", "altitude"))):
    a = axs[j]
    win = s["n_craters"] > 0
    t_on, t_off = s["t"][win].min(), s["t"][win].max()
    a.axvspan(t_on, t_off, color=AMBER, alpha=0.07, lw=0)
    for run in range(40):
        m = (tr["run"] == run) & (tr["t"] >= 1)
        a.plot(tr["t"][m], tr["e" + key][m], color=CYAN, lw=0.5, alpha=0.35)
    t = s["t"]
    m = t >= 1
    a.plot(t[m], 3 * s["sig_" + key][m], color=AMBER, lw=2, label="filter ±3σ (mean of $\\sqrt{P}$)")
    a.plot(t[m], -3 * s["sig_" + key][m], color=AMBER, lw=2)
    a.plot(t[m], 3 * s["rms_" + key][m], color=FG, lw=1.2, ls="--", label=f"Monte Carlo ±3σ ({N_RUNS} runs)")
    a.plot(t[m], -3 * s["rms_" + key][m], color=FG, lw=1.2, ls="--")
    a.set_ylim(-lims[j], lims[j])
    a.set_ylabel(f"{lab} error [m]")
    if j == 0:
        a.legend(loc="lower left", fontsize=9, ncol=2)
        a.text(t_off - 2, lims[j] * 0.8, "crater images matched", color=AMBER, fontsize=9, ha="right")
        a.set_title("Navigation error with crater TRN: 40 sample runs and 3σ envelopes",
                    color=FG, fontsize=11.5, loc="left")
axs[-1].set_xlabel("time from start of powered descent [s]")
fig.tight_layout()
fig.savefig(OUT / "position_error.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 3. landing dispersion
fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.8), gridspec_kw={"width_ratios": [1.15, 1]})
cases = [("imu_alt", "IMU + altimeter", GREY), ("imu_alt_trn", "IMU + altimeter + crater TRN", AMBER)]
for c, lab, col in cases:
    m = land["case"] == c
    xy = np.c_[land["dx"][m], land["dy"][m]]
    s3 = 3 * xy.std(0)
    ax.scatter(xy[:, 0], xy[:, 1], s=6, color=col, alpha=0.6, label=f"{lab}: 3σ ±{s3[0]:.0f} m / ±{s3[1]:.0f} m")
    e = ellipse(xy)
    ax.plot(e[:, 0], e[:, 1], color=col, lw=1.6)
ax.plot(0, 0, marker="+", color=RED, ms=14, mew=2)
ax.set_aspect("equal")
ax.set_xlim(-1800, 1800)
ax.set_ylim(-1800, 1800)
ax.set_xlabel("downrange miss [m]")
ax.set_ylabel("crossrange miss [m]")
ax.set_title(f"Where {N_RUNS} landers end up (ellipses: 3σ)", color=FG, fontsize=11.5, loc="left")
ax.legend(loc="upper left", fontsize=9, markerscale=2.5)

m = land["case"] == "imu_alt_trn"
xy = np.c_[land["dx"][m], land["dy"][m]]
r = np.hypot(xy[:, 0], xy[:, 1])
bx.scatter(xy[:, 0], xy[:, 1], s=9, color=AMBER, alpha=0.75)
e = ellipse(xy)
bx.plot(e[:, 0], e[:, 1], color=AMBER, lw=1.8, label="3σ ellipse")
p99 = np.percentile(r, 99)
th = np.linspace(0, 2 * np.pi, 200)
bx.plot(p99 * np.cos(th), p99 * np.sin(th), color=FG, lw=1, ls="--", label=f"99% of landings within {p99:.1f} m")
bx.plot(0, 0, marker="+", color=RED, ms=14, mew=2)
bx.set_aspect("equal")
bx.set_xlim(-20, 20)
bx.set_ylim(-20, 20)
bx.set_xlabel("downrange miss [m]")
bx.set_ylabel("crossrange miss [m]")
bx.set_title("Zoom on the crater-TRN landings", color=FG, fontsize=11.5, loc="left")
bx.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "landing_dispersion.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 4. filter consistency (NEES)
def chi2_ppf_wh(p_z, k):  # Wilson-Hilferty approximation of the chi-square quantile
    return k * (1 - 2 / (9 * k) + p_z * np.sqrt(2 / (9 * k))) ** 3

k = 9 * N_RUNS
lo, hi = chi2_ppf_wh(-1.95996, k) / N_RUNS, chi2_ppf_wh(1.95996, k) / N_RUNS
fig, ax = plt.subplots(figsize=(11, 4.3))
for c, lab, col in (("imu_alt_trn", "IMU + altimeter + crater TRN", AMBER), ("imu_alt", "IMU + altimeter", GREY)):
    t = stats[c]["t"]
    ax.plot(t[1:], stats[c]["anees"][1:], color=col, lw=1.8, label=lab)
ax.axhspan(lo, hi, color=CYAN, alpha=0.15, lw=0)
ax.axhline(9, color=CYAN, lw=1, ls="--")
ax.text(60, lo - 1.1, f"95% band for a consistent 9-state filter, {N_RUNS} runs: [{lo:.2f}, {hi:.2f}]",
        color=CYAN, fontsize=9)
ax.set_ylim(0, 20)
ax.set_xlabel("time from start of powered descent [s]")
ax.set_ylabel("average NEES")
ax.set_title("Filter consistency: average normalized estimation error squared (9 expected)",
             color=FG, fontsize=11.5, loc="left")
ax.legend(loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "nees.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- summary numbers for the README
print(f"runs per case: {N_RUNS}")
for c in ("imu", "imu_alt", "imu_alt_trn"):
    m = land["case"] == c
    xy = np.c_[land["dx"][m], land["dy"][m]]
    print(f"{c:12s} 3sig dx {3*xy[:,0].std():8.1f}  dy {3*xy[:,1].std():8.1f}  dz {3*land['dz'][m].std():7.2f}  "
          f"p99 horiz {np.percentile(np.hypot(xy[:,0], xy[:,1]), 99):8.1f}  vz {land['vz'][m].mean():.3f}")
print(f"NEES band [{lo:.2f}, {hi:.2f}]; TRN ANEES median {np.median(stats['imu_alt_trn']['anees'][1:]):.2f}")
