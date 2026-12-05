"""
WHEN in the signal cycle do red-light running and critical conflicts happen?  (recording 8_2_1)

Signal plan (from TrafficLight_8_2_1.csv): 60 s cycle; per direction 26 s green, 3 s yellow, 1 s all-red,
then ~30 s red while the crossing direction runs.

  A. Red-light runners (v4 'red_light_running_candidate'): seconds since their light turned red, and
     seconds until it turns green again -> late entries (start of red) vs early starts ("jumping the green")
     vs crossing in the middle of red.
  B. Conflicts (PET < 1 s and TTC < 1 s) by seconds since the most recent green onset of ANY direction:
     is the first part of a phase (queue discharge meeting the last crossers) over-represented?

Outputs (outputs_signal_timing/): red_runner_timing.csv, conflict_timing.csv, signal_timing.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chisquare, fisher_exact

BASE = Path(__file__).resolve().parent
LIGHTS = BASE / "Data" / "Tianjin" / "8_2_1" / "TrafficLight_8_2_1.csv"
EVENTS = BASE / "analysis_outputs" / "lanelet_audit" / "tianjin_core_v4" / "gebeurtenissen.csv"
PET_FILE = BASE / "outputs_pet" / "pet_conflicts_8_2_1_max5s.csv"
TTC_FRAMES = BASE / "outputs_ttc" / "ttc_frames.csv"
OUT = BASE / "outputs_signal_timing"

EDGE_S = 3.0   # "start of red" / "end of red" window
PET_CRIT, TTC_CRIT = 1.0, 1.0
TWO_WHEEL = {"bicycle", "motorcycle", "tricycle"}

C1, C2, C3, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"


def light_changes():
    L = pd.read_csv(LIGHTS)
    L["t"] = L["timestamp(ms)"] / 1000
    return L


def red_runner_timing(L):
    ev = pd.read_csv(EVENTS, encoding="utf-8-sig")
    r = ev[ev["event_type"] == "red_light_running_candidate"].copy()
    rows = []
    for _, e in r.iterrows():
        col = f"Traffic light {int(e['signal_id'])}"
        t = e["start_ms"] / 1000
        s, st = L["t"].to_numpy(), L[col].to_numpy()
        i = np.searchsorted(s, t, side="right") - 1
        j = i
        while j > 0 and st[j - 1] == 0:      # walk back to the start of this red period
            j -= 1
        k = i + 1
        while k < len(st) and st[k] == 0:    # walk forward to the next non-red state
            k += 1
        if st[i] != 0 or k >= len(st):
            continue
        rows.append(dict(track_id=e["track_id"], agent_type=e["agent_type"], movement=e["movement"],
                         since_red=t - s[j], until_green=s[k] - t))
    d = pd.DataFrame(rows)
    d["phase_part"] = np.select([d["since_red"] <= EDGE_S, d["until_green"] <= EDGE_S],
                                ["start of red (<=3 s)", "end of red (<=3 s before green)"], "middle of red")
    d["group"] = np.where(d["agent_type"].isin(TWO_WHEEL), "two-wheeler", d["agent_type"])
    return d


def green_onsets(L):
    """times at which any light turns green (state 1)."""
    on = []
    for c in [c for c in L.columns if c.startswith("Traffic light")]:
        st = L[c].to_numpy()
        on += list(L["t"].to_numpy()[1:][(st[1:] == 1) & (st[:-1] != 1)])
    return np.unique(np.round(on, 1))


def since_onset(t, on):
    i = np.searchsorted(on, t, side="right") - 1
    return np.where(i >= 0, t - on[np.clip(i, 0, None)], np.nan)


def conflict_timing(L):
    on = green_onsets(L)
    pet = pd.read_csv(PET_FILE)
    pet["t"] = pet["t_second_enter_sec"]
    pet["since_green"] = since_onset(pet["t"].to_numpy(), on)
    pet["critical"] = pet["pet_sec"] < PET_CRIT

    ttc = pd.read_csv(TTC_FRAMES)
    idx = ttc.groupby(["id_a", "id_b"])["ttc"].idxmin()
    tp = ttc.loc[idx].copy()                      # one row per pair, at its minimum TTC (< 5 s)
    tp["t"] = tp["timestamp_ms_a"] / 1000
    tp["since_green"] = since_onset(tp["t"].to_numpy(), on)
    tp["critical"] = tp["ttc"] < TTC_CRIT
    return pet, tp


def main():
    OUT.mkdir(exist_ok=True)
    L = light_changes()
    rr = red_runner_timing(L)
    pet, tp = conflict_timing(L)
    rr.to_csv(OUT / "red_runner_timing.csv", index=False)

    print(f"Red-light runners with timing: {len(rr)}")
    tab = pd.crosstab(rr["group"], rr["phase_part"], margins=True)
    print(tab)
    print("\nseconds since red, median by group:\n", rr.groupby("group")["since_red"].median().round(1))
    # uniform-in-red null: share of a ~31 s red that lies in each window
    red_len = (rr["since_red"] + rr["until_green"]).median()
    exp = np.array([EDGE_S, EDGE_S, red_len - 2 * EDGE_S]) / red_len
    obs = rr["phase_part"].value_counts().reindex(["start of red (<=3 s)", "end of red (<=3 s before green)",
                                                   "middle of red"]).fillna(0).to_numpy()
    print(f"red length ~{red_len:.1f} s; expected share if random {np.round(exp*100,1)}; observed {np.round(100*obs/obs.sum(),1)}"
          f"  chi2 p={chisquare(obs, exp * obs.sum()).pvalue:.2g}")

    bins = np.arange(0, 31, 3)
    rows = []
    for name, d in (("PET", pet), ("TTC", tp)):
        d = d.dropna(subset=["since_green"])
        d = d[d["since_green"] < 30]
        d["bin"] = pd.cut(d["since_green"], bins, right=False)
        g = d.groupby("bin", observed=False)["critical"].agg(["size", "sum"])
        g["pct_critical"] = 100 * g["sum"] / g["size"]
        g["measure"] = name
        rows.append(g.reset_index())
        early = d["since_green"] < 6
        a, b = d.loc[early, "critical"], d.loc[~early, "critical"]
        print(f"\n{name}: critical share first 6 s of a phase {100*a.mean():.1f}% (n={len(a)}) vs rest "
              f"{100*b.mean():.1f}% (n={len(b)})  Fisher p={fisher_exact([[a.sum(), len(a)-a.sum()], [b.sum(), len(b)-b.sum()]])[1]:.3f}")
        print(f"{name}: share of ALL conflicts in first 6 s: {100*early.mean():.1f}% (time share 20%)")
    ct = pd.concat(rows)
    ct.to_csv(OUT / "conflict_timing.csv", index=False)
    plot(rr, ct)


def plot(rr, ct):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.8))

    # A: when do red runners enter? histogram of seconds since red, by group
    bins = np.arange(0, 33, 2)
    groups = [("two-wheeler", C2), ("car", C1)]
    data = [rr.loc[rr["group"] == g, "since_red"] for g, _ in groups]
    a1.hist(data, bins=bins, stacked=True, color=[c for _, c in groups], edgecolor="white", linewidth=1.5,
            label=[f"{g}s (n={len(d)})" for (g, _), d in zip(groups, data)])
    a1.axvspan(0, 3, color=GREY, alpha=0.12, lw=0)
    a1.axvspan(28, 31, color=GREY, alpha=0.12, lw=0)
    a1.text(1.5, a1.get_ylim()[1] * 0.97, "start\nof red", ha="center", va="top", color=INK2, fontsize=9)
    a1.text(29.5, a1.get_ylim()[1] * 0.97, "last 3 s\nbefore green", ha="center", va="top", color=INK2, fontsize=9)
    a1.set_xlabel("Seconds after their light turned red (red lasts ~31 s)")
    a1.set_ylabel("Red-light runners")
    a1.set_xlim(0, 31)
    a1.set_title("Red-light runners cross throughout the whole red phase", loc="left", color=INK, fontsize=12)
    a1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)

    # B: share of conflicts that is critical, by seconds since a green onset
    for name, c in (("PET", C1), ("TTC", C2)):
        d = ct[ct["measure"] == name]
        x = np.arange(len(d))
        a2.plot(x, d["pct_critical"], marker="o", ms=7, lw=2, color=c,
                label=f"{name}: % of conflicts critical ({'PET < 1 s' if name == 'PET' else 'TTC < 1 s'})")
    labels = [f"{int(i.left)}-{int(i.right)}" for i in ct[ct['measure'] == 'PET']["bin"]]
    a2.set_xticks(range(len(labels)), labels)
    a2.set_xlabel("Seconds since a phase turned green")
    a2.set_ylabel("% of conflicts that are critical")
    a2.set_title("How critical are conflicts over the phase?", loc="left", color=INK, fontsize=12)
    a2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
    a2.grid(axis="y", color="#eeeeee")
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Signal-cycle timing (SinD Tianjin 8_2_1, 60 s cycle)", x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "signal_timing.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
