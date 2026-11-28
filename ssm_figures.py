"""
Explanatory images of the surrogate safety measures (for the 'Surrogate safety measures' slide).

  ssm1.png  TTC: two road users on crossing paths, projected at constant speed until they collide
  ssm2.png  TET: a real TTC curve from SinD 8_2_1 (pair V420-V421), time below the 1 s threshold shaded
  ssm3.png  PET: first road user leaves the conflict zone, second one arrives; PET = t2 - t1

Same size and header style as method_figures.py.  Output: outputs_method/
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

from its_common import BASE, BLUE, ORANGE, INK, INK2, RED, style

OUT = BASE / "outputs_method"
ROAD, LINE = "#e6e6e6", "#ffffff"
PAIR = ("V420", "V421")


def header(fig, title, cap=""):
    fig.text(0.01, 0.95, title, fontsize=15, color=INK, va="center")
    if cap:
        fig.text(0.99, 0.95, cap, fontsize=12, color=INK, va="center", ha="right")


def scene(fig):
    ax = fig.add_axes([0, 0, 1, 0.9])
    ax.set_xlim(-16, 16); ax.set_ylim(-11.2, 11.2); ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-16, -4), 32, 8, color=ROAD, zorder=0))
    ax.add_patch(Rectangle((-4, -11.2), 8, 22.4, color=ROAD, zorder=0))
    ax.plot([-16, 16], [0, 0], color=LINE, lw=2, ls=(0, (4, 4)), zorder=1)
    ax.plot([0, 0], [-11.2, 11.2], color=LINE, lw=2, ls=(0, (4, 4)), zorder=1)
    return ax


def car(ax, x, y, ang, col, ghost=False, alpha=1.0):
    L, W = 4.4, 1.9
    t = matplotlib.transforms.Affine2D().rotate_deg_around(x, y, ang) + ax.transData
    kw = dict(fill=False, ec=col, lw=2, ls="--") if ghost else dict(fc=col, ec="white", lw=1.5, alpha=alpha)
    ax.add_patch(Rectangle((x - L / 2, y - W / 2), L, W, transform=t, zorder=4, **kw))


def arrow(ax, p, q, col, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18, color=col, lw=2, ls=ls, zorder=5))


def ttc():
    fig = plt.figure(figsize=(7, 4.9))
    ax = scene(fig)
    ya, xb = -2, 2                       # lanes (right-hand traffic)
    va, vb, t = 10.0, 5.0, 1.3           # m/s, s
    xa0, yb0 = xb - va * t, ya - vb * t  # positions now; both reach the conflict point after t s
    ax.plot([xa0 + 2.2, xb], [ya, ya], color=BLUE, lw=2, ls=":", zorder=3)
    ax.plot([xb, xb], [yb0 + 2.2, ya], color=ORANGE, lw=2, ls=":", zorder=3)
    car(ax, xa0, ya, 0, BLUE); car(ax, xb, yb0, 90, ORANGE)
    car(ax, xb, ya, 0, BLUE, ghost=True); car(ax, xb, ya, 90, ORANGE, ghost=True)
    arrow(ax, (xa0 - 1.5, ya + 1.6), (xa0 + 2.5, ya + 1.6), BLUE)
    arrow(ax, (xb + 1.6, yb0 - 1.2), (xb + 1.6, yb0 + 2.5), ORANGE)
    ax.text(xa0 - 2.2, ya + 2.4, "10 m/s", color=INK, fontsize=11)
    ax.text(xb + 2.4, yb0, "5 m/s", color=INK, fontsize=11)
    ax.scatter([xb], [ya], s=260, marker="*", color=RED, zorder=6)
    ax.text(xb + 3, ya + 1.6, "predicted collision", color=INK, fontsize=11)
    ax.text(-15.5, 9.3, "constant speed and direction  →  time until collision", fontsize=11, color=INK2)
    header(fig, "TTC  Time to collision", f"here: TTC = {t:.1f} s")
    fig.savefig(OUT / "ssm1.png", dpi=200, facecolor="white"); plt.close(fig)


def tet():
    t = pd.read_csv(BASE / "outputs_ttc" / "ttc_frames.csv")
    d = t[(t["id_a"] == PAIR[0]) & (t["id_b"] == PAIR[1])].sort_values("timestamp_ms_a")
    s = d["timestamp_ms_a"].to_numpy() / 1000
    s = s - s[0]
    y = d["ttc"].to_numpy()
    # break the line where frames are missing (TTC > 5 s is not stored)
    br = np.r_[False, np.diff(s) > 0.15]
    s2, y2 = [], []
    for si, yi, b in zip(s, y, br):
        if b:
            s2.append(np.nan); y2.append(np.nan)
        s2.append(si); y2.append(yi)
    s2, y2 = np.array(s2), np.array(y2)
    dt = np.median(np.diff(s))
    tet_s = (y < 1).sum() * dt
    fig = plt.figure(figsize=(7, 4.9))
    ax = fig.add_axes([0.1, 0.13, 0.86, 0.72])
    ax.plot(s2, y2, color=BLUE, lw=2.5)
    ax.axhline(1, color=RED, lw=1.5, ls="--")
    ax.fill_between(s2, y2, 1, where=np.nan_to_num(y2, nan=9) < 1, color=RED, alpha=0.25, interpolate=True)
    ax.text(s2[~np.isnan(s2)].max(), 1.08, "threshold 1 s", color=RED, fontsize=11, ha="right", va="bottom")
    ax.set_xlabel("time (s)", color=INK2); ax.set_ylabel("TTC (s)", color=INK2)
    ax.set_ylim(0, 5)
    style(ax)
    header(fig, "TET  Time exposed below threshold", f"real pair (2 bicycles): TET = {tet_s:.1f} s")
    fig.savefig(OUT / "ssm2.png", dpi=200, facecolor="white"); plt.close(fig)
    return tet_s


def pet():
    fig = plt.figure(figsize=(7, 4.9))
    ax = scene(fig)
    ya, xb = -2, 2
    ax.add_patch(Rectangle((xb - 1.3, ya - 1.3), 2.6, 2.6, fc=RED, alpha=0.25, ec=RED, lw=1.5, zorder=2))
    ax.text(xb - 1.3, ya + 1.7, "conflict zone", color=RED, fontsize=11, ha="right")
    # A already passed (trail), B arriving
    for k, a in zip(range(4), (0.15, 0.25, 0.4, 1.0)):
        car(ax, -9 + 5.5 * k, ya, 0, BLUE, alpha=a)
    car(ax, xb, -6.8, 90, ORANGE)
    arrow(ax, (xb + 1.6, -9.5), (xb + 1.6, -5.8), ORANGE)
    ax.annotate("t₁: blue car leaves the zone", xy=(xb + 1.3, ya + 0.6), xytext=(4.5, 4.5), fontsize=11, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.annotate("t₂: orange car enters the zone", xy=(xb - 1.0, ya - 1.3), xytext=(-15.5, -9.5), fontsize=11, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.text(-15.5, 9.3, "measured afterwards, no prediction", fontsize=11, color=INK2)
    header(fig, "PET  Post-encroachment time", "PET = t₂ − t₁")
    fig.savefig(OUT / "ssm3.png", dpi=200, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ttc(); print("TET", tet()); pet()
