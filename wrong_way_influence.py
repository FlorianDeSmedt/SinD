"""
Influence of wrong-way riders on the TTC and PET results (recording 8_2_1).

Two questions:
  1. ATTRIBUTION  - what share of the (critical) conflicts involves a wrong-way rider, compared with
                    their share of the traffic? And: does it happen DURING the wrong-way episode?
  2. REMOVAL      - if we drop every wrong-way rider and recompute the summary metrics, how much do
                    they change? (Mechanical sensitivity check, NOT a what-if: in reality these riders
                    would still be there, riding the right way.)

Needs
  * analysis_outputs/lanelet_audit/tianjin_core_v4/per_voertuig.csv     (wrong_way_status, v4)
  * analysis_outputs/lanelet_audit/tianjin_core_v4/gebeurtenissen.csv   (wrong-way episode start/end)
  * outputs_ttc/ttc_frames.csv            (compute_ttc.py; pair-frames with TTC < 5 s)
  * outputs_pet/pet_conflicts_8_2_1.csv   (compute_pet.py)

Outputs (outputs_wrongway/)
  summary.csv, wrong_way_influence.png

Time below threshold (TET) is counted per agent on UNIQUE frames, so a moment with two critical
partners counts once (compute_ttc.py counts it twice).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
V4 = BASE / "analysis_outputs" / "lanelet_audit" / "tianjin_core_v4"
TTC_FRAMES = BASE / "outputs_ttc" / "ttc_frames.csv"
PET_FILE = BASE / "outputs_pet" / "pet_conflicts_8_2_1.csv"
OUT_DIR = BASE / "outputs_wrongway"

TTC_CRIT = 1.0        # s
PET_CRIT = 1.5        # s
FRAME_DT = 0.1001     # s
EPISODE_MARGIN = 1.0  # s, a conflict counts as "during wrong-way riding" within +/- this margin

# colours (reference palette, light mode)
C_ALL, C_WITHOUT, C_REF = "#257de0", "#f47230", "#8a8a8a"
INK, INK2 = "#191919", "#666666"


def load():
    veh = pd.read_csv(V4 / "per_voertuig.csv", encoding="utf-8-sig")
    ww_ids = set(veh.loc[veh["wrong_way_status"] == "wrong_way_detected", "track_id"])
    ev = pd.read_csv(V4 / "gebeurtenissen.csv", encoding="utf-8-sig")
    ep = ev.loc[ev["event_type"] == "wrong_way_candidate", ["track_id", "start_ms", "end_ms"]]

    ttc = pd.read_csv(TTC_FRAMES)
    for s in ("a", "b"):
        ttc[f"ww_{s}"] = ttc[f"id_{s}"].str.startswith("V") & \
            ttc[f"id_{s}"].str[1:].astype(int).isin(ww_ids)
    ttc["ww_any"] = ttc["ww_a"] | ttc["ww_b"]

    pet = pd.read_csv(PET_FILE)
    pet["ww_first"] = pet["first_track_id"].isin(ww_ids)
    pet["ww_second"] = pet["second_track_id"].isin(ww_ids)
    pet["ww_any"] = pet["ww_first"] | pet["ww_second"]
    return veh, ww_ids, ep, ttc, pet


def in_episode(track_ids, t_ms, ep):
    """True where vehicle track_ids[i] is inside one of its wrong-way episodes at time t_ms[i] (+/- margin)."""
    m = EPISODE_MARGIN * 1000
    out = np.zeros(len(track_ids), bool)
    by_id = {k: g[["start_ms", "end_ms"]].to_numpy() for k, g in ep.groupby("track_id")}
    for i, (tid, t) in enumerate(zip(track_ids, t_ms)):
        for s, e in by_id.get(tid, ()):
            if s - m <= t <= e + m:
                out[i] = True
                break
    return out


def ttc_during_episode(ttc, ep):
    hit = np.zeros(len(ttc), bool)
    for s in ("a", "b"):
        rows = ttc[f"ww_{s}"].to_numpy()
        ids = ttc.loc[rows, f"id_{s}"].str[1:].astype(int).to_numpy()
        hit[rows] |= in_episode(ids, ttc.loc[rows, "timestamp_ms_a"].to_numpy(), ep)
    return hit


def pet_during_episode(pet, ep):
    hit = np.zeros(len(pet), bool)
    for role, tcol in (("first", "t_first_exit_sec"), ("second", "t_second_enter_sec")):
        rows = pet[f"ww_{role}"].to_numpy()
        hit[rows] |= in_episode(pet.loc[rows, f"{role}_track_id"].to_numpy(),
                                pet.loc[rows, tcol].to_numpy() * 1000, ep)
    return hit


def tet_per_agent(frames):
    """Seconds below TTC_CRIT per agent, unique frames only."""
    crit = frames[frames["ttc"] < TTC_CRIT]
    long = pd.concat([crit[["id_a", "frame_id"]].rename(columns={"id_a": "id"}),
                      crit[["id_b", "frame_id"]].rename(columns={"id_b": "id"})])
    return long.drop_duplicates().groupby("id").size() * FRAME_DT


def metrics(ttc, pet, n_agents):
    pairs = ttc.groupby(["id_a", "id_b"])["ttc"].min()
    tet = tet_per_agent(ttc)
    return {
        "TTC: pairs with min TTC < 1 s": int((pairs < TTC_CRIT).sum()),
        "TTC: agents with any time < 1 s": int((tet > 0).sum()),
        "TTC: total time < 1 s (agent-seconds)": round(float(tet.sum()), 1),
        "TTC: share of agents with any time < 1 s (%)": round(100 * (tet > 0).sum() / n_agents, 2),
        "PET: conflicts": len(pet),
        "PET: conflicts < 1.5 s": int((pet["pet_sec"] < PET_CRIT).sum()),
        "PET: share < 1.5 s (%)": round(100 * (pet["pet_sec"] < PET_CRIT).mean(), 2),
        "PET: median (s)": round(float(pet["pet_sec"].median()), 2),
    }


def main():
    OUT_DIR.mkdir(exist_ok=True)
    veh, ww_ids, ep, ttc, pet = load()
    ttc["during"] = ttc_during_episode(ttc, ep)
    pet["during"] = pet_during_episode(pet, ep)

    # ------------------------------------------------------------------ 1. attribution
    n_veh, n_ww = len(veh), len(ww_ids)
    pairs = ttc.groupby(["id_a", "id_b"]).agg(ttc=("ttc", "min"), ww=("ww_any", "first"))
    crit_pairs = ttc[ttc["ttc"] < TTC_CRIT].groupby(["id_a", "id_b"])["during"].any()
    vv = pairs.reset_index()
    vv = vv[vv["id_a"].str.startswith("V") & vv["id_b"].str.startswith("V")]
    # if wrong-way riders were "ordinary", the share of vehicle-vehicle pairs involving one would be ~ 1-(1-f)^2
    f = n_ww / n_veh
    attribution = pd.DataFrame([
        ("Share of vehicles", 100 * f, None),
        ("Expected share of vehicle pairs\n(if they mixed like everyone else)", 100 * (1 - (1 - f) ** 2), None),
        ("TTC: all conflict pairs (< 5 s)", 100 * pairs["ww"].mean(), None),
        ("TTC: critical pairs (< 1 s)", 100 * pairs.loc[pairs["ttc"] < TTC_CRIT, "ww"].mean(),
         100 * crit_pairs.sum() / (pairs["ttc"] < TTC_CRIT).sum()),
        ("PET: all conflicts", 100 * pet["ww_any"].mean(), None),
        ("PET: critical conflicts (< 1.5 s)", 100 * pet.loc[pet["pet_sec"] < PET_CRIT, "ww_any"].mean(),
         100 * pet.loc[pet["pet_sec"] < PET_CRIT, "during"].mean()),
    ], columns=["measure", "pct_involving_ww", "pct_during_ww_episode"])

    # ------------------------------------------------------------------ 2. removal
    n_agents_all = n_veh + ttc.loc[ttc["id_b"].str.startswith("P"), "id_b"].nunique()
    before = metrics(ttc, pet, n_agents_all)
    after = metrics(ttc[~ttc["ww_any"]], pet[~pet["ww_any"]], n_agents_all - n_ww)
    removal = pd.DataFrame({"with_wrong_way": before, "without_wrong_way": after})
    removal["change_pct"] = (100 * (removal["without_wrong_way"] / removal["with_wrong_way"] - 1)).round(1)

    # the other road users only: how much of THEIR critical exposure comes from wrong-way partners?
    tet_all = tet_per_agent(ttc)
    tet_wo = tet_per_agent(ttc[~ttc["ww_any"]])
    others = [i for i in tet_all.index if not (i.startswith("V") and int(i[1:]) in ww_ids)]
    others_lost = (tet_all.reindex(others).sum() - tet_wo.reindex(others).fillna(0).sum()) / tet_all.reindex(others).sum()

    attribution.to_csv(OUT_DIR / "attribution.csv", index=False)
    removal.to_csv(OUT_DIR / "removal.csv")
    print(f"Wrong-way riders: {n_ww} of {n_veh} vehicles ({100*f:.1f}%) "
          f"{veh.loc[veh['track_id'].isin(ww_ids), 'agent_type'].value_counts().to_dict()}")
    print("\n--- attribution (%) ---\n", attribution.round(1).to_string(index=False))
    print("\n--- removal ---\n", removal.to_string())
    print(f"\nShare of OTHER road users' time < 1 s TTC that is caused by a wrong-way partner: {100*others_lost:.1f}%")

    plot(attribution, removal, f, others_lost)


def plot(attr, rem, f, others_lost):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "font.family": "sans-serif"})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1.15, 1]})

    # ---- left: attribution
    rows = attr.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(rows))
    is_ref = rows["pct_during_ww_episode"].isna() & rows["measure"].str.contains("Share|Expected")
    a1.barh(y, rows["pct_involving_ww"], height=0.6, color=[C_REF if r else C_ALL for r in is_ref],
            edgecolor="white", linewidth=2)
    dur = rows["pct_during_ww_episode"]
    a1.barh(y[dur.notna()], dur[dur.notna()], height=0.6, color=C_WITHOUT, edgecolor="white", linewidth=2)
    for yi, v, d in zip(y, rows["pct_involving_ww"], dur):
        a1.text(v + 0.6, yi, f"{v:.0f}%", va="center", color=INK, fontsize=10)
        if pd.notna(d) and d > 3:
            a1.text(d / 2, yi, f"{d:.0f}%", va="center", ha="center", color="white", fontsize=9, fontweight="bold")
    a1.axvline(100 * (1 - (1 - f) ** 2), color=C_REF, ls="--", lw=1)
    a1.set_yticks(y, rows["measure"], color=INK)
    a1.set_xlabel("% involving a wrong-way rider")
    a1.set_xlim(0, max(rows["pct_involving_ww"]) * 1.2)
    a1.set_title("Are wrong-way riders over-represented in conflicts?", loc="left", color=INK, fontsize=12, pad=10)
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color=C_REF, label="Reference (traffic share)"),
                       Patch(color=C_ALL, label="Conflict involves a wrong-way rider"),
                       Patch(color=C_WITHOUT, label="...and happens DURING the wrong-way episode")],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False, fontsize=9)
    for s in ("top", "right"):
        a1.spines[s].set_visible(False)

    # ---- right: removal
    keys = ["TTC: pairs with min TTC < 1 s", "TTC: total time < 1 s (agent-seconds)",
            "PET: conflicts < 1.5 s", "PET: share < 1.5 s (%)", "PET: median (s)"]
    labels = ["TTC: critical pairs\n(< 1 s)", "TTC: total time < 1 s\n(agent-seconds)",
              "PET: critical conflicts\n(< 1.5 s)", "PET: share critical\n(%)", "PET: median (s)"]
    r = rem.loc[keys]
    idx = (100 * r["without_wrong_way"] / r["with_wrong_way"]).to_numpy()
    y2 = np.arange(len(keys))[::-1]
    a2.barh(y2 + 0.18, [100] * len(keys), height=0.34, color=C_ALL, edgecolor="white", linewidth=2,
            label="All road users")
    a2.barh(y2 - 0.18, idx, height=0.34, color=C_WITHOUT, edgecolor="white", linewidth=2,
            label="Wrong-way riders removed")
    for yi, k, v in zip(y2, keys, idx):
        b, a = r.loc[k, "with_wrong_way"], r.loc[k, "without_wrong_way"]
        a2.text(101.5, yi + 0.18, f"{b:g}", va="center", color=INK, fontsize=9)
        a2.text(v + 1.5, yi - 0.18, f"{a:g}  ({v - 100:+.0f}%)", va="center", color=INK, fontsize=9)
    a2.set_yticks(y2, labels, color=INK)
    a2.set_xlim(0, 135)
    a2.set_xlabel("Index (with wrong-way riders = 100)")
    a2.set_title("What changes if we remove them?", loc="left", color=INK, fontsize=12, pad=10)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9)
    for s in ("top", "right"):
        a2.spines[s].set_visible(False)

    fig.suptitle("Influence of wrong-way riders on TTC and PET  (SinD Tianjin 8_2_1, wrong-way = v4 detection)",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.text(0.01, 0.01,
             f"Wrong-way riders: {100*f:.0f}% of vehicles. {100*others_lost:.0f}% of the other road users' "
             f"time below 1 s TTC is with a wrong-way partner. 'During' = within {EPISODE_MARGIN:.0f} s of a "
             "detected wrong-way episode. Removal is a sensitivity check, not a what-if.",
             color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(OUT_DIR / "wrong_way_influence.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
