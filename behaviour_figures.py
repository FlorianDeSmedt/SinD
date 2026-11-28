"""
Explanatory images of the behaviour analyses (for the 'Behaviour analyses' slide).

  beh1.png  Gap acceptance: a waiting rider rejects a short gap and accepts a long one
  beh2.png  Herding: departure inside / outside the few seconds after a leader went on red
  beh3.png  Conflict types by manoeuvre: left turn vs oncoming, crossing paths, same approach
  beh4.png  Hotspot map: critical PET conflicts on the aerial photo (real data, 8_2_1)

Same size and header style as method_figures.py / ssm_figures.py.  Output: outputs_method/
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

from its_common import BASE, BLUE, ORANGE, AQUA, GREY, INK, INK2, RED, GREEN
import method_figures as mf
from ssm_figures import header, scene, car, arrow

OUT = BASE / "outputs_method"


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)


def timeline_axes(fig):
    ax = fig.add_axes([0.03, 0.08, 0.94, 0.78])
    ax.set_xlim(-0.5, 16); ax.set_ylim(-3, 4.2)
    ax.axis("off")
    ax.annotate("", xy=(15.8, 0), xytext=(-0.3, 0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5))
    ax.text(15.8, -0.6, "time", color=INK2, fontsize=11, ha="right")
    return ax


def gap():
    fig = plt.figure(figsize=(7, 4.9))
    ax = timeline_axes(fig)
    passes = [0.8, 2.8, 5.8, 13.3]          # crossing vehicles passing the rider's path
    for p in passes:
        ax.add_patch(Rectangle((p - 0.25, 0.15), 0.5, 1.0, fc=BLUE, ec="white"))
    ax.text(passes[0] - 0.3, 1.45, "crossing traffic", color=BLUE, fontsize=11)
    # gaps
    for a, b, ok in ((0.8, 2.8, False), (2.8, 5.8, False), (5.8, 13.3, True)):
        y = -0.8
        col = GREEN if ok else RED
        ax.annotate("", xy=(b - 0.3, y), xytext=(a + 0.3, y), arrowprops=dict(arrowstyle="<->", color=col, lw=2))
        ax.text((a + b) / 2, y - 0.75, f"{b - a:g} s", color=col, fontsize=11, ha="center")
        ax.text((a + b) / 2, y - 1.45, "accepted" if ok else "rejected", color=col, fontsize=11, ha="center")
    # rider
    ax.add_patch(Rectangle((0.2, 2.5), 5.8, 0.5, fc=ORANGE, alpha=0.3, ec="none"))
    ax.text(0.3, 3.3, "two-wheeler waits at the red light", color=INK, fontsize=11)
    ax.annotate("goes", xy=(6.4, 1.2), xytext=(6.2, 2.75), fontsize=11, color=INK,
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.5))
    header(fig, "Gap acceptance", "critical gap: accepted 50% of the time")
    save(fig, "beh1.png")


def herding():
    fig = plt.figure(figsize=(7, 4.9))
    ax = timeline_axes(fig)
    ax.add_patch(Rectangle((0, -0.15), 15.5, 0.3, fc=RED, alpha=0.25, ec="none"))
    ax.text(0.1, -0.75, "red light", color=RED, fontsize=11)
    lead = 5.0
    ax.add_patch(Rectangle((lead, 0.15), 3.0, 2.3, fc=ORANGE, alpha=0.15, ec="none"))
    ax.text(lead + 1.5, 2.65, "3 s after a leader", color=INK, fontsize=11, ha="center")
    ax.plot([lead, lead], [0, 2.2], color=INK, lw=2)
    ax.text(lead, -0.75, "leader goes", color=INK, fontsize=11, ha="center")
    for x, inside in ((6.6, True), (11.5, False)):
        ax.scatter([x], [1.2], s=180, color=ORANGE if inside else GREY, edgecolor="white", zorder=4)
    ax.text(6.6, 1.65, "follower?", color=INK, fontsize=11, ha="center")
    ax.text(11.5, 1.65, "goes alone", color=INK2, fontsize=11, ha="center")
    ax.text(0.1, -2.2, "compare: departures per minute of waiting,  inside vs outside the window",
            color=INK, fontsize=11)
    header(fig, "Herding", "do riders follow someone across?")
    save(fig, "beh2.png")


def conflict_types():
    fig = plt.figure(figsize=(7, 4.9))
    ax = scene(fig)
    # left turn vs oncoming: from S turning left (to W) vs straight from N
    a = np.linspace(0, np.pi / 2, 40)
    xs = np.r_[1.0, 1.0, -4 + 5.0 * np.cos(a), -16]
    ys = np.r_[-11.2, -4, -4 + 5.0 * np.sin(a), 1.0]
    ax.plot(xs, ys, color=ORANGE, lw=3)
    arrow(ax, (-12, 1.0), (-15.5, 1.0), ORANGE)
    ax.plot([-1.5, -1.5], [11.2, -8], color=ORANGE, lw=3, ls=(0, (2, 1.5)))
    arrow(ax, (-1.5, -7), (-1.5, -10.5), ORANGE)
    # crossing paths: from W straight vs from S straight
    ax.plot([-16, 12], [-2.4, -2.4], color=BLUE, lw=3)
    arrow(ax, (11, -2.4), (15.5, -2.4), BLUE)
    ax.plot([3.0, 3.0], [-11.2, 8], color=BLUE, lw=3, ls=(0, (2, 1.5)))
    arrow(ax, (3.0, 7), (3.0, 10.5), BLUE)
    # same approach: two riders side by side from E
    ax.plot([16, 6], [1.6, 1.6], color=AQUA, lw=3)
    ax.plot([16, 6], [3.0, 3.0], color=AQUA, lw=3, ls=(0, (2, 1.5)))
    arrow(ax, (7, 1.6), (5, 1.6), AQUA); arrow(ax, (7, 3.0), (5, 3.0), AQUA)
    for y, lab, c in ((9.3, "left turn vs oncoming", ORANGE), (7.9, "crossing paths", BLUE), (6.5, "same approach", AQUA)):
        ax.plot([-15.5, -13.8], [y, y], color=c, lw=4)
        ax.text(-13.3, y, lab, color=INK, fontsize=11, va="center")
    header(fig, "Conflict types by manoeuvre", "from origin + movement of both")
    save(fig, "beh3.png")


def hotspots():
    c = pd.read_csv(BASE / "outputs_hotspots" / "conflicts_classified.csv")
    c = c[(c["measure"] == "PET") & c["critical"]]
    fig, ax = mf.canvas("Hotspot map")
    cols = {"Left turn vs oncoming": ORANGE, "Crossing paths": BLUE, "Same approach": AQUA, "Other": GREY}
    for t, col in cols.items():
        d = c[c["ctype"] == t]
        ax.scatter(d["x"], d["y"], s=36, color=col, edgecolor="white", lw=0.8, zorder=3, label=t)
    ax.legend(loc="lower left", fontsize=10, frameon=True, facecolor="white", edgecolor="none")
    mf.caption(fig, f"{len(c)} critical conflicts (PET < 1.5 s)")
    save(fig, "beh4.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    gap(); herding(); conflict_types(); hotspots()
