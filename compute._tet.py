import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from its_common import own_labels

TTC_AGENT_CSV = os.path.join("outputs_ttc", "ttc_per_agent.csv")
OUTPUT_DIR = "outputs_ttc"
CRITICAL_TTC_SEC = 1.0  # Matches TTC < 1.0 s and PET < 1.0 s


def load_tet_with_labels() -> pd.DataFrame:
    ttc_df = pd.read_csv(TTC_AGENT_CSV)
    # Keep vehicles only (exclude pedestrians 'P...')
    veh_ttc = ttc_df[ttc_df["kind"] == "vehicle"].copy()
    veh_ttc["track_id"] = veh_ttc["id"].str.replace("^V", "", regex=True).astype(int)

    labels_df = own_labels()
    df = labels_df[["track_id", "agent_type", "own_violation"]].rename(
        columns={"agent_type": "vehicle_type", "own_violation": "violation"}
    ).copy()
    df["violation"] = df["violation"].fillna("No violation of traffic lights")

    col_tet = f"time_below_{CRITICAL_TTC_SEC}s"
    df = df.merge(veh_ttc[["track_id", col_tet]], on="track_id", how="left")
    df["tet_sec"] = df[col_tet].fillna(0.0)
    return df


def plot_tet_bar_chart(df_veh: pd.DataFrame, exposed_only: bool = True):
    modes = ["car", "motorcycle", "bicycle", "tricycle", "truck", "bus"]
    all_categories = modes + ["all vehicles"]
    violations = [
        ("No violation of traffic lights", "No violation", "#7f8c9a"),
        ("red-light running", "Red-light running", "#d63031"),
        ("yellow-light running", "Yellow-light running", "#e1a900"),
    ]

    crit_tag = f"{CRITICAL_TTC_SEC:.1f}".replace(".", "_")

    if exposed_only:
        data_source = df_veh[df_veh["tet_sec"] > 0].copy()
        y_label = f"Mean TET (seconds spent with TTC < {CRITICAL_TTC_SEC:.1f} s)"
        title_text = f"Mean Time Exposed TTC (TET < {CRITICAL_TTC_SEC:.1f} s) for Exposed Vehicles (Own Labels)"
        filename = f"tet_mean_exposed_bar_crit{crit_tag}s.png"
    else:
        data_source = df_veh.copy()
        y_label = f"Mean TET across all vehicles (seconds with TTC < {CRITICAL_TTC_SEC:.1f} s)"
        title_text = f"Mean Time Exposed TTC (TET < {CRITICAL_TTC_SEC:.1f} s) Across All Vehicles (Own Labels)"
        filename = f"tet_mean_all_bar_crit{crit_tag}s.png"

    plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "axes.edgecolor": "black"})
    fig, ax = plt.subplots(figsize=(14, 6.8), dpi=300)

    x = np.arange(len(all_categories))
    bar_width = 0.25
    offsets = [-bar_width, 0.0, bar_width]
    max_top = 0.0

    for idx_v, (viol_raw, viol_label, color) in enumerate(violations):
        for idx_m, mode in enumerate(all_categories):
            if mode == "all vehicles":
                sub = data_source[data_source["violation"] == viol_raw]["tet_sec"].dropna()
            else:
                sub = data_source[
                    (data_source["vehicle_type"] == mode) &
                    (data_source["violation"] == viol_raw)
                ]["tet_sec"].dropna()

            n = len(sub)
            if n == 0:
                continue

            mean_val = sub.mean()
            se_val = sub.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
            pos_x = x[idx_m] + offsets[idx_v]
            is_small = n < 10

            ax.bar(
                pos_x,
                mean_val,
                width=bar_width * 0.92,
                color=color,
                alpha=0.42 if is_small else 0.95,
                hatch="//" if is_small else None,
                edgecolor=color if is_small else "none",
                linewidth=0.8,
                zorder=3,
            )

            if n > 1 and se_val > 0:
                ax.errorbar(
                    pos_x,
                    mean_val,
                    yerr=se_val,
                    fmt="none",
                    ecolor="black",
                    elinewidth=1.3,
                    capsize=3.5,
                    capthick=1.3,
                    zorder=4,
                )

            label_y = mean_val + se_val
            ax.annotate(
                f"n={n}",
                xy=(pos_x, label_y),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#222222",
            )
            max_top = max(max_top, label_y)

    ax.axvline(len(modes) - 0.5, color="#555555", linestyle=":", linewidth=1.2, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(all_categories, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.set_title(title_text, fontsize=14, pad=14)
    ax.set_ylim(0, max_top * 1.18 if max_top > 0 else 1.0)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

    legend_handles = [Patch(facecolor=c, label=lbl, alpha=0.95) for _, lbl, c in violations]
    ax.legend(handles=legend_handles, loc="upper left", frameon=False, fontsize=11.5)

    fig.text(
        0.01,
        0.01,
        "Hatched/faded bars: fewer than 10 vehicles in the group. Whiskers: +/- 1 standard error.",
        fontsize=9.5,
        color="#444444",
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    out_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved '{out_path}'")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df_veh = load_tet_with_labels()

    # Save summary table
    summary = (
        df_veh.groupby(["vehicle_type", "violation"])["tet_sec"]
        .agg(
            total_n="count",
            exposed_n=lambda x: (x > 0).sum(),
            mean_tet_all="mean",
            mean_tet_exposed=lambda x: x[x > 0].mean() if (x > 0).any() else 0.0,
            max_tet="max",
        )
        .round(3)
    )
    summary.to_csv(os.path.join(OUTPUT_DIR, "tet_summary_by_violation.csv"))
    print(summary.to_string())

    plot_tet_bar_chart(df_veh, exposed_only=True)
    plot_tet_bar_chart(df_veh, exposed_only=False)


if __name__ == "__main__":
    main()