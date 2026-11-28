"""
Right turn on red (RTOR) vs right turn on green: conflicts with pedestrians and two-wheelers (SinD 8_2_1).

In China a right turn on red is allowed (yielding to others). Does it create more conflicts with
vulnerable road users (VRU: pedestrians and two-wheelers) than a right turn on green?

Per right-turning vehicle (v4 events 'right_turn_on_red' and 'green_crossing' with movement 'right'):
  * Its footprint (rotated rectangle) from 3 s before to 10 s after the stop line.
  * For every pedestrian / two-wheeler point within -15 s..+20 s: if the point lies inside the footprint
    of the vehicle at some frame (expanded by the VRU radius), the time difference between the VRU being
    there and the vehicle being there is an encroachment time. PET of the pair = smallest such difference.
  * Also the minimum TTC with any VRU during the turn (from compute_ttc.py's ttc_frames.csv).
Critical: PET < 1.5 s, TTC < 1.5 s.

Outputs (outputs_right_turn/): turns.csv, pairs.csv, right_turn.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, mannwhitneyu

from its_common import (BASE, TWO_WHEEL, load_veh, load_ped, load_v4, BLUE, ORANGE, GREY, INK, INK2, style)

OUT = BASE / "outputs_right_turn"
PET_CRIT, TTC_CRIT = 1.5, 1.5
R_PED, R_TW = 0.4, 0.6
TW_BEFORE, TW_AFTER = 3.0, 10.0
MOTOR = {"car", "bus", "truck"}


def turn_pets(g, t_c, vrus):
    """PET between one turning vehicle and each VRU. vrus: list of (id, kind, t, x, y, radius, vx, vy).
    Encroachments where a MOVING VRU (> 0.5 m/s) travels in nearly the same direction as the vehicle
    (heading difference < 25 deg) are following, not conflicts, and are skipped (as in compute_pet.py)."""
    m = (g["t"] >= t_c - TW_BEFORE) & (g["t"] <= t_c + TW_AFTER)
    v = g[m]
    if len(v) < 5:
        return []
    tv = v["t"].to_numpy()
    cx, cy = v["x"].to_numpy(), v["y"].to_numpy()
    c, s = np.cos(v["yaw_rad"].to_numpy()), np.sin(v["yaw_rad"].to_numpy())
    hl, hw = v["length"].to_numpy() / 2, v["width"].to_numpy() / 2
    out = []
    yaw = v["yaw_rad"].to_numpy()
    for vid, kind, t, x, y, r, vx, vy in vrus:
        w = (t >= t_c - 15) & (t <= t_c + 20)
        if w.sum() == 0:
            continue
        tp, px, py = t[w], x[w], y[w]
        hv, sv = np.arctan2(vy[w], vx[w]), np.hypot(vx[w], vy[w])
        if np.min(np.hypot(px[:, None] - cx[None, :], py[:, None] - cy[None, :])) > 8:
            continue
        dx, dy = px[:, None] - cx[None, :], py[:, None] - cy[None, :]      # (points, vehicle frames)
        lx, ly = c[None, :] * dx + s[None, :] * dy, -s[None, :] * dx + c[None, :] * dy
        inside = (np.abs(lx) <= hl[None, :] + r) & (np.abs(ly) <= hw[None, :] + r)
        dang = np.degrees(np.abs((hv[:, None] - yaw[None, :] + np.pi) % (2 * np.pi) - np.pi))
        inside &= ~((sv[:, None] > 0.5) & (dang < 25))
        if not inside.any():
            continue
        dt = np.abs(tp[:, None] - tv[None, :])
        pet = dt[inside].min()
        i, j = np.unravel_index(np.where(inside, dt, np.inf).argmin(), dt.shape)
        out.append(dict(vru_id=vid, vru_kind=kind, pet=pet, vru_first=tp[i] < tv[j], x=px[i], y=py[i]))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    veh, ped = load_veh(), load_ped()
    pv, ev = load_v4()
    rt = ev[(ev["movement"] == "right") & ev["event_type"].isin(["right_turn_on_red", "green_crossing"])]
    rt = rt.sort_values("t").groupby("track_id").first().reset_index()
    rt["phase"] = np.where(rt["event_type"] == "right_turn_on_red", "Red", "Green")
    rt["turner"] = np.where(rt["agent_type"].isin(MOTOR), "car/bus/truck", "two-wheeler")
    print(pd.crosstab(rt["turner"], rt["phase"]))

    by_id = dict(tuple(veh.groupby("track_id")))
    vru = [(f"P{pid}", "pedestrian", g["t"].to_numpy(), g["x"].to_numpy(), g["y"].to_numpy(), R_PED,
            g["vx"].to_numpy(), g["vy"].to_numpy())
           for pid, g in ped.groupby("track_id")]
    vru += [(f"V{tid}", "two-wheeler", g["t"].to_numpy(), g["x"].to_numpy(), g["y"].to_numpy(), R_TW,
             g["vx"].to_numpy(), g["vy"].to_numpy())
            for tid, g in by_id.items() if g["agent_type"].iloc[0] in TWO_WHEEL]

    ttc = pd.read_csv(BASE / "outputs_ttc" / "ttc_frames.csv")
    kind_of = {v[0]: v[1] for v in vru}

    pairs, turns = [], []
    for _, r in rt.iterrows():
        tid = r["track_id"]
        res = [p for p in turn_pets(by_id[tid], r["t"], vru) if p["vru_id"] != f"V{tid}"]
        for p in res:
            p.update(track_id=tid, phase=r["phase"], turner=r["turner"])
        pairs += res
        # TTC with VRUs during the turn window
        me = f"V{tid}"
        w = ttc[((ttc["id_a"] == me) | (ttc["id_b"] == me))
                & (ttc["timestamp_ms_a"] / 1000 >= r["t"] - TW_BEFORE) & (ttc["timestamp_ms_a"] / 1000 <= r["t"] + TW_AFTER)]
        other = np.where(w["id_a"] == me, w["id_b"], w["id_a"])
        w = w[[kind_of.get(o) is not None for o in other]]
        pets = [p["pet"] for p in res]
        turns.append(dict(track_id=tid, phase=r["phase"], turner=r["turner"], agent_type=r["agent_type"],
                          n_vru_conflicts=len(res), min_pet=min(pets) if pets else np.nan,
                          crit_pet=any(p < PET_CRIT for p in pets),
                          crit_pet_ped=any(p["pet"] < PET_CRIT and p["vru_kind"] == "pedestrian" for p in res),
                          crit_pet_tw=any(p["pet"] < PET_CRIT and p["vru_kind"] == "two-wheeler" for p in res),
                          min_ttc=w["ttc"].min() if len(w) else np.nan,
                          crit_ttc=bool(len(w) and w["ttc"].min() < TTC_CRIT)))
    pairs, turns = pd.DataFrame(pairs), pd.DataFrame(turns)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    turns.to_csv(OUT / "turns.csv", index=False)

    rows = []
    for who in ["car/bus/truck", "two-wheeler"]:
        for ph in ["Green", "Red"]:
            d = turns[(turns.turner == who) & (turns.phase == ph)]
            rows.append(dict(turner=who, phase=ph, n=len(d), conflicts_per_turn=d.n_vru_conflicts.mean(),
                             pct_crit_pet=100 * d.crit_pet.mean(), pct_crit_ped=100 * d.crit_pet_ped.mean(),
                             pct_crit_tw=100 * d.crit_pet_tw.mean(), pct_crit_ttc=100 * d.crit_ttc.mean(),
                             median_min_pet=d.min_pet.median()))
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary.csv", index=False)
    print(summ.round(2).to_string(index=False))
    for who in ["car/bus/truck", "two-wheeler"]:
        g = turns[(turns.turner == who) & (turns.phase == "Green")]
        rd = turns[(turns.turner == who) & (turns.phase == "Red")]
        for col in ["crit_pet", "crit_pet_ped", "crit_pet_tw", "crit_ttc"]:
            t = [[rd[col].sum(), (~rd[col]).sum()], [g[col].sum(), (~g[col]).sum()]]
            print(f"  {who:14s} {col:13s} red {rd[col].mean()*100:5.1f}% vs green {g[col].mean()*100:5.1f}%  Fisher p={fisher_exact(t)[1]:.3f}")
        print(f"  {who:14s} VRU conflicts per turn red {rd.n_vru_conflicts.mean():.2f} vs green {g.n_vru_conflicts.mean():.2f}"
              f"  MW p={mannwhitneyu(rd.n_vru_conflicts, g.n_vru_conflicts).pvalue:.3f}")
    cp = pairs[pairs.pet < PET_CRIT]
    print("\ncritical pairs by phase x VRU kind:\n", pd.crosstab([cp.turner, cp.phase], cp.vru_kind))
    print("who passed first in critical pairs (VRU first = vehicle came right after):\n",
          pd.crosstab(cp.phase, cp.vru_first))
    plot(summ, turns)


def plot(summ, turns):
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax, who in zip(axes, ["car/bus/truck", "two-wheeler"]):
        s = summ[summ.turner == who].set_index("phase")
        metrics = [("pct_crit_ped", "Critical conflict\nwith a pedestrian"),
                   ("pct_crit_tw", "Critical conflict\nwith a two-wheeler"),
                   ("pct_crit_pet", "Any critical\nVRU conflict")]
        x = np.arange(len(metrics))
        for k, (ph, col) in enumerate((("Green", BLUE), ("Red", ORANGE))):
            vals = [s.loc[ph, m] for m, _ in metrics]
            ax.bar(x + (k - 0.5) * 0.36, vals, width=0.34, color=col, edgecolor="white", linewidth=2,
                   label=f"Right turn on {ph.lower()} (n={int(s.loc[ph, 'n'])})")
            for xi, v in zip(x, vals):
                ax.text(xi + (k - 0.5) * 0.36, v + 1, f"{v:.0f}%", ha="center", color=INK, fontsize=10)
        ax.set_xticks(x, [l for _, l in metrics], color=INK)
        ax.set_ylabel("% of right-turning vehicles (PET < 1.5 s)")
        ax.set_ylim(0, max(summ[["pct_crit_ped", "pct_crit_tw", "pct_crit_pet"]].max().max() * 1.3, 10))
        ax.set_title(f"Turning {who}s" if who == "two-wheeler" else "Turning cars, buses and trucks",
                     loc="left", color=INK, fontsize=12)
        ax.legend(frameon=False, loc="upper left")
        style(ax)
    fig.suptitle("Right turn on red vs on green: critical conflicts with pedestrians and two-wheelers  (SinD Tianjin 8_2_1)",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "right_turn.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
