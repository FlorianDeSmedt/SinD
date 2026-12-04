"""
Influence of wrong-way riders on the TTC, TET, and PET results.

Needs:
- analysis_outputs/lanelet_audit/tianjin_core_v4/per_voertuig.csv
- analysis_outputs/lanelet_audit/tianjin_core_v4/gebeurtenissen.csv
- outputs_ttc/ttc_frames.csv
- outputs_pet/pet_conflicts_8_2_1.csv (or pet_conflicts_8_2_1_max5s.csv)

Outputs (outputs_wrongway/):
- wrong_way_influence.png
- wrong_way_vehicle_summary.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
V4 = BASE / "analysis_outputs" / "lanelet_audit" / "tianjin_core_v4"
TTC_FRAMES = BASE / "outputs_ttc" / "ttc_frames.csv"
PET_FILE = BASE / "outputs_pet" / "pet_conflicts_8_2_1.csv"
PET_FILE_FALLBACK = BASE / "outputs_pet" / "pet_conflicts_8_2_1_max5s.csv"
OUT_DIR = BASE / "outputs_wrongway"

CRIT_SEC = 1.0        # Unified 1.0 s critical threshold for TTC, TET, and PET
FRAME_DT = 0.1001     # s (10 Hz trajectory sampling)
EPISODE_MARGIN = 1.0  # s (+/- margin around detected wrong-way episode)


def in_episode(track_ids, t_ms, ep):
    """True where vehicle track_ids[i] is inside one of its wrong-way episodes at time t_ms[i]."""
    m = EPISODE_MARGIN * 1000.0
    out = np.zeros(len(track_ids), dtype=bool)
    by_id = {k: g[["start_ms", "end_ms"]].to_numpy() for k, g in ep.groupby("track_id")}
    for i, (tid, t) in enumerate(zip(track_ids, t_ms)):
        for s, e in by_id.get(tid, ()):
            if s - m <= t <= e + m:
                out[i] = True
                break
    return out


def build_vehicle_table() -> pd.DataFrame:
    veh = pd.read_csv(V4 / "per_voertuig.csv", encoding="utf-8-sig")
    ev = pd.read_csv(V4 / "gebeurtenissen.csv", encoding="utf-8-sig")
    ep = ev.loc[ev["event_type"] == "wrong_way_candidate", ["track_id", "start_ms", "end_ms"]]

    veh["is_ww"] = veh["wrong_way_status"] == "wrong_way_detected"

    # --- 1. TTC & TET per vehicle (unique frames below CRIT_SEC) ---
    ttc = pd.read_csv(TTC_FRAMES)
    crit_ttc = ttc[ttc["ttc"] < CRIT_SEC].copy()

    for s in ("a", "b"):
        is_v = crit_ttc[f"id_{s}"].str.startswith("V")
        ids = crit_ttc.loc[is_v, f"id_{s}"].str[1:].astype(int).to_numpy()
        dur = np.zeros(len(crit_ttc), dtype=bool)
        dur[is_v] = in_episode(ids, crit_ttc.loc[is_v, "timestamp_ms_a"].to_numpy(), ep)
        crit_ttc[f"dur_{s}"] = dur

    long_ttc = pd.concat([
        crit_ttc[["id_a", "frame_id", "dur_a"]].rename(columns={"id_a": "id", "dur_a": "during"}),
        crit_ttc[["id_b", "frame_id", "dur_b"]].rename(columns={"id_b": "id", "dur_b": "during"}),
    ], ignore_index=True)
    long_ttc = long_ttc[long_ttc["id"].str.startswith("V")].copy()
    long_ttc["track_id"] = long_ttc["id"].str[1:].astype(int)

    tet_any = long_ttc.drop_duplicates(["track_id", "frame_id"]).groupby("track_id").size() * FRAME_DT
    tet_dur = (
        long_ttc[long_ttc["during"]]
        .drop_duplicates(["track_id", "frame_id"])
        .groupby("track_id")
        .size()
        * FRAME_DT
    )

    veh["tet_sec"] = veh["track_id"].map(tet_any).fillna(0.0)
    veh["tet_during_sec"] = veh["track_id"].map(tet_dur).fillna(0.0)
    veh["crit_ttc_any"] = (veh["tet_sec"] > 0).astype(float) * 100.0
    veh["crit_ttc_during"] = (veh["tet_during_sec"] > 0).astype(float) * 100.0

    # --- 2. PET per vehicle ---
    pet_path = PET_FILE if PET_FILE.exists() else PET_FILE_FALLBACK
    pet = pd.read_csv(pet_path)
    crit_pet = pet[pet["pet_sec"] < CRIT_SEC].copy()

    crit_pet["dur_first"] = in_episode(
        crit_pet["first_track_id"].to_numpy(),
        crit_pet["t_first_exit_sec"].to_numpy() * 1000.0,
        ep,
    )
    crit_pet["dur_second"] = in_episode(
        crit_pet["second_track_id"].to_numpy(),
        crit_pet["t_second_enter_sec"].to_numpy() * 1000.0,
        ep,
    )

    pet_any_ids = set(crit_pet["first_track_id"]).union(set(crit_pet["second_track_id"]))
    pet_dur_ids = set(crit_pet.loc[crit_pet["dur_first"], "first_track_id"]).union(
        set(crit_pet.loc[crit_pet["dur_second"], "second_track_id"])
    )

    veh["crit_pet_any"] = veh["track_id"].isin(pet_any_ids).astype(float) * 100.0
    veh["crit_pet_during"] = veh["track_id"].isin(pet_dur_ids).astype(float) * 100.0
    return veh


def plot_clean_wrongway(veh: pd.DataFrame):
    OUT_DIR.mkdir(exist_ok=True)
    plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "axes.edgecolor": "black"})

    norm = veh[~veh["is_ww"]]
    ww = veh[veh["is_ww"]]
    all_v = veh

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=300, gridspec_kw={"width_ratios": [1.35, 1]})

    # =========================================================================
    # PANEL 1: Share of vehicles in critical conflicts (TTC < 1.0 s & PET < 1.0 s)
    # =========================================================================
    metrics_left = ["Critical TTC (< 1.0 s)", "Critical PET (< 1.0 s)"]
    groups_left = [
        ("Normal-way vehicles", norm, ["crit_ttc_any", "crit_pet_any"], "#7f8c9a"),
        ("Wrong-way (whole trajectory)", ww, ["crit_ttc_any", "crit_pet_any"], "#2b7bba"),
        ("Wrong-way (during wrong-way episode)", ww, ["crit_ttc_during", "crit_pet_during"], "#e67e22"),
    ]

    x1 = np.arange(len(metrics_left))
    w1 = 0.25
    offsets1 = [-w1, 0.0, w1]
    max_y1 = 0.0

    for idx_g, (label, df_g, cols, color) in enumerate(groups_left):
        n = len(df_g)
        for idx_m, col in enumerate(cols):
            val = df_g[col].mean()
            se = df_g[col].std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
            px = x1[idx_m] + offsets1[idx_g]

            ax1.bar(px, val, width=w1 * 0.9, color=color, alpha=0.95, zorder=3)
            ax1.errorbar(px, val, yerr=se, fmt="none", ecolor="black", elinewidth=1.3, capsize=3.5, zorder=4)
            ax1.annotate(
                f"{val:.1f}%\n(n={n})",
                xy=(px, val + se),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#222222",
            )
            max_y1 = max(max_y1, val + se)

    ax1.set_xticks(x1)
    ax1.set_xticklabels(metrics_left, fontsize=11.5)
    ax1.set_ylabel("Share of Vehicles Involved (%)", fontsize=11.5)
    ax1.set_title("Critical Conflict Rate (< 1.0 s)", fontsize=13, weight="bold", pad=14)
    ax1.set_ylim(0, max_y1 * 1.25 if max_y1 > 0 else 1.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        handles=[Patch(facecolor=c, label=lbl) for lbl, _, _, c in groups_left],
        loc="upper left",
        frameon=False,
        fontsize=9.5,
    )

    # =========================================================================
    # PANEL 2: Overall Intersection Safety Level (TET < 1.0 s)
    # =========================================================================
    groups_right = [
        ("All Traffic\n(with wrong-way)", all_v, "tet_sec", "#2b7bba"),
        ("Normal-Way Only\n(wrong-way removed)", norm, "tet_sec", "#7f8c9a"),
        ("Wrong-Way Riders\n(during episode)", ww, "tet_during_sec", "#e67e22"),
    ]

    x2 = np.arange(len(groups_right))
    max_y2 = 0.0
    for idx_g, (label, df_g, col, color) in enumerate(groups_right):
        n = len(df_g)
        val = df_g[col].mean()
        se = df_g[col].std(ddof=1) / np.sqrt(n) if n > 1 else 0.0

        ax2.bar(x2[idx_g], val, width=0.52, color=color, alpha=0.95, zorder=3)
        ax2.errorbar(x2[idx_g], val, yerr=se, fmt="none", ecolor="black", elinewidth=1.3, capsize=3.5, zorder=4)
        ax2.annotate(
            f"{val:.3f} s\n(n={n})",
            xy=(x2[idx_g], val + se),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#222222",
        )
        max_y2 = max(max_y2, val + se)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([g[0] for g in groups_right], fontsize=10.5)
    ax2.set_ylabel("Mean TET < 1.0 s per Vehicle (seconds)", fontsize=11.5)
    ax2.set_title("Mean Critical Exposure (TET < 1.0 s)", fontsize=13, weight="bold", pad=14)
    ax2.set_ylim(0, max_y2 * 1.28 if max_y2 > 0 else 1.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Wrong-Way Driving Safety Analysis",
        fontsize=14.5,
        weight="bold",
        y=0.99,
    )
    fig.text(
        0.01,
        0.01,
        "Whiskers: +/- 1 standard error. 'During wrong-way episode' counts conflicts within +/- 1.0 s of a detected wrong-way event.",
        fontsize=9,
        color="#444444",
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    out_path = OUT_DIR / "wrong_way_influence.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved '{out_path}'")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    veh = build_vehicle_table()

    summary = (
        veh.groupby("is_ww")[["crit_ttc_any", "crit_ttc_during", "crit_pet_any", "crit_pet_during", "tet_sec", "tet_during_sec"]]
        .agg(["count", "mean", "sem"])
        .round(3)
    )
    summary.to_csv(OUT_DIR / "wrong_way_vehicle_summary.csv")
    print(summary.to_string())

    plot_clean_wrongway(veh)


if __name__ == "__main__":
    main()