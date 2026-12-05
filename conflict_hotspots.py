"""
Conflict types and hotspot map  (SinD Tianjin 8_2_1).

Every PET conflict (vehicle-vehicle) and every critical TTC pair is classified by the two road users'
movements (origin / destination / movement from the v4 classifier) and by road-user pair, then put on
the aerial photo. Standard output of conflict studies (e.g. FHWA SSAM: rear-end / crossing / lane change).

Conflict types
  Left turn vs oncoming   origins on opposite arms, one of them turns left
  Crossing paths          origins on perpendicular arms
  Same approach           same origin arm (side-by-side, merging, cutting in)
  Other                   opposite arms without a left turn, U-turns, unknown movement
Critical: PET < 1 s, TTC < 1 s.

Outputs (outputs_hotspots/): conflicts_classified.csv, type_summary.csv, hotspots.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import fisher_exact

from its_common import (BASE, TWO_WHEEL, load_veh, load_v4, aerial, style,
                        BLUE, ORANGE, AQUA, VIOLET, GREY, INK, INK2)

OUT = BASE / "outputs_hotspots"
PET_CRIT, TTC_CRIT = 1.0, 1.0
OPP = {("N", "S"), ("S", "N"), ("E", "W"), ("W", "E")}
TYPES = ["Left turn vs oncoming", "Crossing paths", "Same approach", "Other"]
TCOL = {"Left turn vs oncoming": ORANGE, "Crossing paths": BLUE, "Same approach": AQUA, "Other": GREY}


def ctype(oa, ob, ma, mb):
    if not isinstance(oa, str) or not isinstance(ob, str):
        return "Other"
    if oa == ob:
        return "Same approach"
    if (oa, ob) in OPP:
        return "Left turn vs oncoming" if "left" in (ma, mb) else "Other"
    return "Crossing paths"


def upair(a, b):
    tw = lambda x: "two-wheeler" if x in TWO_WHEEL else ("pedestrian" if x == "pedestrian" else "car/bus/truck")
    s = sorted([tw(a), tw(b)])
    return " – ".join(s)


def main():
    OUT.mkdir(exist_ok=True)
    veh = load_veh()
    pv, ev = load_v4()
    info = pv.set_index("track_id")[["origin", "destination", "movement", "signal_status"]]
    red = set(pv.loc[pv["signal_status"] == "suspected_red_light_violation", "track_id"])

    # ---- PET conflicts with location = second road user's position when it enters the conflict zone
    pet = pd.read_csv(BASE / "outputs_pet" / "pet_conflicts_8_2_1_max5s.csv")
    pos = veh.set_index(["track_id"])
    xs, ys = [], []
    for _, r in pet.iterrows():
        g = pos.loc[r["second_track_id"]]
        i = np.argmin(np.abs(g["t"].to_numpy() - r["t_second_enter_sec"]))
        xs.append(g["x"].to_numpy()[i]); ys.append(g["y"].to_numpy()[i])
    pet["x"], pet["y"] = xs, ys
    a, b = pet["first_track_id"], pet["second_track_id"]
    pet["ctype"] = [ctype(info["origin"].get(i), info["origin"].get(j), info["movement"].get(i), info["movement"].get(j))
                    for i, j in zip(a, b)]
    pet["users"] = [upair(x, y) for x, y in zip(pet["first_agent_type"], pet["second_agent_type"])]
    pet["red_runner_involved"] = a.isin(red) | b.isin(red)
    pet["critical"] = pet["pet_sec"] < PET_CRIT
    pet["measure"] = "PET"

    # ---- TTC critical pairs (incl. pedestrians), location = midpoint at minimum TTC
    ttc = pd.read_csv(BASE / "outputs_ttc" / "ttc_frames.csv")
    tp = ttc.loc[ttc.groupby(["id_a", "id_b"])["ttc"].idxmin()].copy()
    num = lambda s: pd.to_numeric(s.str[1:], errors="coerce")
    tp["ia"], tp["ib"] = num(tp["id_a"]), num(tp["id_b"])
    isv = lambda s: s.str.startswith("V")
    tp["ctype"] = [ctype(info["origin"].get(i) if va else None, info["origin"].get(j) if vb else None,
                         info["movement"].get(i) if va else None, info["movement"].get(j) if vb else None)
                   if (va and vb) else "Vehicle – pedestrian"
                   for i, j, va, vb in zip(tp["ia"], tp["ib"], isv(tp["id_a"]), isv(tp["id_b"]))]
    tp["users"] = [upair(x, y) for x, y in zip(tp["agent_type_a"], tp["agent_type_b"])]
    tp["x"], tp["y"] = (tp["x_a"] + tp["x_b"]) / 2, (tp["y_a"] + tp["y_b"]) / 2
    tp["critical"] = tp["ttc"] < TTC_CRIT
    tp["red_runner_involved"] = (isv(tp["id_a"]) & tp["ia"].isin(red)) | (isv(tp["id_b"]) & tp["ib"].isin(red))
    tp["measure"] = "TTC"

    keep = ["measure", "ctype", "users", "x", "y", "critical", "red_runner_involved"]
    allc = pd.concat([pet[keep + ["pet_sec"]], tp[keep + ["ttc"]]], ignore_index=True)
    allc.to_csv(OUT / "conflicts_classified.csv", index=False)

    # ---- summaries
    def summ(d, by):
        g = d.groupby(by)["critical"].agg(conflicts="size", critical="sum")
        g["pct_critical"] = (100 * g["critical"] / g["conflicts"]).round(1)
        g["share_of_all_critical"] = (100 * g["critical"] / g["critical"].sum()).round(1)
        return g.sort_values("critical", ascending=False)
    s1 = summ(pet, "ctype"); s2 = summ(pet, "users"); s3 = summ(pet, ["ctype", "users"])
    print("=== PET by conflict type\n", s1.to_string())
    print("\n=== PET by road-user pair\n", s2.to_string())
    print("\n=== PET by type x users (top)\n", s3.head(8).to_string())
    print("\n=== TTC < 1 s by type\n", tp[tp.critical].groupby("ctype").size().to_string())
    print("\n=== TTC < 1 s by users\n", tp[tp.critical].groupby("users").size().to_string())
    # is left-turn-vs-oncoming more often critical than the rest?
    lt = pet["ctype"] == "Left turn vs oncoming"
    t = [[(lt & pet.critical).sum(), (lt & ~pet.critical).sum()], [(~lt & pet.critical).sum(), (~lt & ~pet.critical).sum()]]
    print(f"\nleft turn vs oncoming critical share {100*pet[lt].critical.mean():.1f}% vs rest {100*pet[~lt].critical.mean():.1f}%  Fisher p={fisher_exact(t)[1]:.3f}")
    print(f"critical PET conflicts involving a red-light runner: {pet[pet.critical].red_runner_involved.mean()*100:.0f}% "
          f"(all PET conflicts: {pet.red_runner_involved.mean()*100:.0f}%)")
    pd.concat({"by_type": s1, "by_users": s2}).to_csv(OUT / "type_summary.csv")
    plot(pet, tp, s1)


def plot(pet, tp, s1):
    plt.rcParams.update({"font.size": 10})
    fig = plt.figure(figsize=(15, 8))
    ax = fig.add_axes([0.0, 0.06, 0.56, 0.86])
    aerial(ax, alpha=0.55)
    c = pet[pet["critical"]]
    for t in TYPES:
        d = c[c["ctype"] == t]
        ax.scatter(d["x"], d["y"], s=46, color=TCOL[t], edgecolor="white", linewidth=1.2, zorder=3, label=f"{t} (PET)")
    d = tp[tp["critical"]]
    ax.scatter(d["x"], d["y"], s=70, marker="D", facecolor="none", edgecolor="#191919", linewidth=1.6, zorder=4,
               label="TTC < 1 s (any pair)")
    ax.set_xlim(-12, 46); ax.set_ylim(-14, 42)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Where critical conflicts happen (PET < 1 s dots, TTC < 1 s diamonds)",
                 loc="left", color=INK, fontsize=12)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", loc="lower left", fontsize=9)

    a2 = fig.add_axes([0.64, 0.12, 0.34, 0.74])
    s = s1.reindex(TYPES).fillna(0)
    y = np.arange(len(s))[::-1]
    a2.barh(y, s["critical"], color=[TCOL[t] for t in s.index], height=0.6, edgecolor="white", linewidth=2)
    for yi, (t, r) in zip(y, s.iterrows()):
        a2.text(r["critical"] + 1, yi, f"{int(r['critical'])}  ({r['pct_critical']:.0f}% of its {int(r['conflicts'])} conflicts)",
                va="center", color=INK, fontsize=10)
    a2.set_yticks(y, s.index, color=INK)
    a2.set_xlabel("Critical PET conflicts (< 1 s)")
    a2.set_xlim(0, s["critical"].max() * 1.9)
    a2.set_title("Conflict types", loc="left", color=INK, fontsize=12)
    style(a2)
    fig.suptitle("Conflict hotspots and types  (SinD Tianjin 8_2_1)", x=0.01, ha="left", color=INK, fontsize=13)
    fig.savefig(OUT / "hotspots.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
