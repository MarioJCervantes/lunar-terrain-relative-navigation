#!/usr/bin/env python3
"""Animated overview of one descent (docs/descent.gif): the lander, its camera field of view and the
matched craters on the left; horizontal navigation uncertainty (filter 3-sigma) with and without
crater TRN on the right. Usage: python3 tools/animate.py results
"""
import csv
import io
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
BG, PANEL, FG, MUTED, GRID = "#07111D", "#0B1826", "#DCE6F0", "#8FA3B8", "#22344A"
AMBER, CYAN, RED, GREY = "#F2A900", "#4CC3E8", "#E8604C", "#7F93A8"


def load(name):
    with open(RES / name) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def terrain(x, y):
    tp = 2 * np.pi
    return (40 * np.sin(tp * x / 3500) * np.cos(tp * y / 2700) + 25 * np.sin(tp * (x + y) / 1800)
            + 15 * np.cos(tp * x / 900))


nom, cr = load("nominal.csv"), load("craters.csv")
trn, alt = load("stats_imu_alt_trn.csv"), load("stats_imu_alt.csv")
h_trn = 3 * np.hypot(trn["sig_x"], trn["sig_y"]) / np.sqrt(2)
h_alt = 3 * np.hypot(alt["sig_x"], alt["sig_y"]) / np.sqrt(2)

plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID,
                     "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "text.color": FG,
                     "font.size": 9, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5})
xs = np.linspace(-15000, 1500, 600)
frames = []
idx = list(range(0, len(nom["t"]), 2)) + [len(nom["t"]) - 1] * 6
for k in idx:
    fig = plt.figure(figsize=(8.4, 3.6), dpi=90)
    ax = fig.add_axes([0.07, 0.15, 0.52, 0.72])
    ax.fill_between(xs / 1e3, -400, terrain(xs, 0), color="#1A2A3C", lw=0)
    ax.plot(xs / 1e3, terrain(xs, 0), color=GREY, lw=0.8)
    ax.plot(nom["x"][: k + 1] / 1e3, nom["z"][: k + 1], color=FG, lw=1.2)
    x0, z0, n = nom["x"][k], nom["z"][k], int(nom["n_craters"][k])
    if n > 0:
        half = (z0 - terrain(x0, 0)) * np.tan(np.radians(20))
        ax.fill([x0 / 1e3, (x0 - half) / 1e3, (x0 + half) / 1e3], [z0, terrain(x0 - half, 0), terrain(x0 + half, 0)],
                color=AMBER, alpha=0.18, lw=0)
        near = np.abs(cr["x"] - x0) < half
        near &= np.abs(cr["y"]) < half
        ax.scatter(cr["x"][near] / 1e3, cr["z"][near], s=10, color=AMBER, zorder=4)
    ax.plot(x0 / 1e3, z0, marker="o", color=AMBER if n else CYAN, ms=7, zorder=5)
    ax.plot(0, terrain(0, 0), marker="v", color=RED, ms=7)
    ax.set_xlim(-15, 1.5)
    ax.set_ylim(-400, 6800)
    ax.set_xlabel("downrange [km]")
    ax.set_ylabel("altitude [m]")
    status = f"{n} craters matched" if n else "below crater range: IMU + altimeter"
    ax.set_title(f"t = {nom['t'][k]:5.0f} s   altitude {z0:5.0f} m   {status}", loc="left", fontsize=9.5,
                 color=AMBER if n else CYAN)

    bx = fig.add_axes([0.68, 0.15, 0.29, 0.72])
    t = trn["t"]
    bx.semilogy(t, h_alt, color=GREY, lw=0.8, alpha=0.35)
    bx.semilogy(t, h_trn, color=AMBER, lw=0.8, alpha=0.35)
    bx.semilogy(t[: k + 1], h_alt[: k + 1], color=GREY, lw=1.8, label="IMU + altimeter")
    bx.semilogy(t[: k + 1], h_trn[: k + 1], color=AMBER, lw=1.8, label="+ crater TRN")
    bx.set_xlim(0, 192)
    bx.set_ylim(1, 3000)
    bx.set_xlabel("time [s]")
    bx.set_ylabel("horizontal 3σ [m]")
    bx.set_title("What the lander knows", loc="left", fontsize=9.5)
    bx.legend(loc="center right", fontsize=8, facecolor=BG, edgecolor=GRID, labelcolor=FG)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=64))
out = ROOT / "docs" / "descent.gif"
frames[0].save(out, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=True)
print(out, len(frames), "frames")
