"""
Step-by-step images of the metadata reconstruction (for the 'Method' slide).  SinD Tianjin 8_2_1.

  1 trajectories   2 Lanelet2 map   3 origin -> destination -> movement
  4 stop line + light state at the crossing   5 resulting label (red-light runners)

Outputs (outputs_method/): step1.png ... step5.png, all the same size and extent.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from its_common import (BASE, TWO_WHEEL, load_veh, load_ped, load_lights, load_v4, light_state, red_start,
                        aerial, BLUE, ORANGE, GREY, INK, RED)

sys.path.insert(0, str(BASE / "SinD_Tianjin_core_v4_GETEST" / "Tianjin_core_v4"))
from geometry_legacy_v3 import read_map  # noqa: E402

OUT = BASE / "outputs_method"
MAP = BASE / "SinD_Tianjin_core_v4_GETEST" / "Tianjin_core_v4" / "tianjin_lanelets_uitgebreid.osm"
STOP = BASE / "analysis_outputs" / "lanelet_audit" / "tianjin_core_v4" / "stoplijnen_en_virtuele_lijnen.csv"
XL, YL = (-12, 46), (-14, 42)
STATE = {0: ("RED", RED), 1: ("GREEN", "#008a17"), 3: ("YELLOW", "#f2a600")}


def canvas(title):
    global YL
    fig = plt.figure(figsize=(7, 4.9))
    ax = fig.add_axes([0, 0, 1, 0.9])
    aerial(ax, alpha=0.6)
    e = ax.images[0].get_extent()
    YL = (max(-14, e[2]) + 0.3, min(42, e[3]) - 0.3)
    ax.set_xlim(*XL); ax.set_ylim(*YL)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.01, 0.95, title, fontsize=15, color=INK, va="center")
    return fig, ax


def caption(fig, text):
    fig.text(0.99, 0.95, text, fontsize=12, color=INK, va="center", ha="right")


def save(fig, n):
    fig.savefig(OUT / f"step{n}.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    veh, ped, L = load_veh(), load_ped(), load_lights()
    pv, ev = load_v4()
    kind = veh.groupby("track_id")["agent_type"].first()

    # 1 trajectories
    fig, ax = canvas("1  Trajectories (10 Hz)")
    for tid, g in veh.groupby("track_id"):
        c = ORANGE if kind[tid] in TWO_WHEEL else BLUE
        ax.plot(g["x"], g["y"], color=c, lw=0.5, alpha=0.5)
    for _, g in ped.groupby("track_id"):
        ax.plot(g["x"], g["y"], color="#555555", lw=0.5, alpha=0.5)
    for lab, c in (("cars, buses, trucks", BLUE), ("two-wheelers", ORANGE), ("pedestrians", "#555555")):
        ax.plot([], [], color=c, lw=2, label=lab)
    ax.legend(loc="lower left", fontsize=10, frameon=True, facecolor="white", edgecolor="none")
    save(fig, 1)

    # 2 lanelet map
    lanes, _ = read_map(MAP)
    fig, ax = canvas("2  HD map (Lanelet2)")
    for ln in lanes:
        if ln.role == "crosswalk":
            continue
        x, y = ln.poly.exterior.xy if hasattr(ln.poly, "exterior") else ([], [])
        col = BLUE if ln.role.startswith("approach") else ORANGE
        ax.plot(x, y, color=col, lw=0.6, alpha=0.8)
    ax.plot([], [], color=BLUE, lw=2, label="approach / exit lanes")
    ax.plot([], [], color=ORANGE, lw=2, label="paths through the intersection")
    ax.legend(loc="lower left", fontsize=10, frameon=True, facecolor="white", edgecolor="none")
    save(fig, 2)

    # example: a two-wheeler that ran red going straight, with a clean track
    cand = pv[(pv["signal_status"] == "suspected_red_light_violation") & (pv["movement"] == "straight")
              & pv["agent_type"].isin(TWO_WHEEL)]
    ex_ev = ev[(ev["event_type"] == "red_light_running_candidate") & ev["track_id"].isin(cand["track_id"])]
    ex_ev = ex_ev.assign(rs=[ (r.t - red_start(L, r.signal_id, r.t)) for r in ex_ev.itertuples()])
    ex = ex_ev.sort_values("rs").iloc[len(ex_ev) // 2]           # one crossing mid-red
    tid = ex["track_id"]
    g = veh[veh["track_id"] == tid]
    meta = pv.set_index("track_id").loc[tid]
    # 3 origin -> destination -> movement
    fig, ax = canvas("3  Origin → destination → movement")
    arms = {"N": (24, YL[1] - 3), "S": (11, YL[0] + 3), "E": (42, 21), "W": (-8, 14)}
    for a, (x, y) in arms.items():
        ax.text(x, y, a, fontsize=18, color="white", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.3", fc=INK, ec="none"))
    ax.plot(g["x"], g["y"], color=ORANGE, lw=3)
    ax.annotate("", xy=g[["x", "y"]].iloc[-1], xytext=g[["x", "y"]].iloc[-8],
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=3, mutation_scale=22))
    caption(fig, f"{meta['agent_type']}:  {meta['origin']} → {meta['destination']} = {meta['movement']}")
    save(fig, 3)

    # 4 stop line + light state
    st = pd.read_csv(STOP)
    st = st[st["type"] == "physical"]
    fig, ax = canvas("4  Stop line → light state")
    for _, r in st.iterrows():
        ax.plot([r.x1, r.x2], [r.y1, r.y2], color="white", lw=4, solid_capstyle="butt")
        ax.plot([r.x1, r.x2], [r.y1, r.y2], color=INK, lw=2, solid_capstyle="butt")
    ax.plot(g["x"], g["y"], color=ORANGE, lw=3)
    ax.scatter([ex["x_m"]], [ex["y_m"]], s=160, color=ORANGE, edgecolor=INK, lw=2, zorder=5)
    s = int(light_state(L, ex["signal_id"], ex["t"])[0])
    lab, col = STATE.get(s, (str(s), GREY))
    caption(fig, f"light {int(ex['signal_id'])}:  {lab}  ({ex['rs']:.0f} s into red)")
    save(fig, 4)

    # 5 label: red-light runners
    red = set(pv.loc[pv["signal_status"] == "suspected_red_light_violation", "track_id"])
    fig, ax = canvas(f"5  Label: red-light runners ({len(red)})")
    for t, gg in veh.groupby("track_id"):
        if t not in red:
            ax.plot(gg["x"], gg["y"], color="#555555", lw=0.5, alpha=0.45)
    for t, gg in veh.groupby("track_id"):
        if t in red:
            ax.plot(gg["x"], gg["y"], color=RED, lw=0.7, alpha=0.75)
    ax.plot([], [], color=RED, lw=2, label="red-light running")
    ax.plot([], [], color="#555555", lw=2, label="other vehicles")
    ax.legend(loc="lower left", fontsize=10, frameon=True, facecolor="white", edgecolor="none")
    save(fig, 5)
    print("example track", tid, dict(meta[["agent_type", "origin", "destination", "movement"]]), "light", lab, round(ex["rs"], 1))


if __name__ == "__main__":
    main()
