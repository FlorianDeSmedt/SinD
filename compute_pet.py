import os
import shutil
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
from shapely.geometry import Polygon
from shapely.affinity import rotate, translate
from shapely.ops import unary_union

from its_common import own_labels

# --- CONFIGURATION ---
TRACKS_PATH = os.path.join("Data", "Tianjin", "8_2_1", "Veh_smoothed_tracks.csv")
META_PATH = os.path.join("Data", "Tianjin", "8_2_1", "Veh_tracks_meta.csv")
OUTPUT_DIR = "outputs_pet"

INCLUDE_FOLLOWING_VEHICLES = False   # False = crossing/turning conflicts only
CROSSING_ANGLE_THRESHOLD_DEG = 25.0  # Angle cutoff for 'following' vs 'crossing'

MIN_PET_SEC = -0.5           # Filter out stationary/waiting overlaps
MAX_PET_SEC = 5.0            # Standard 5.0 s interaction window
CRITICAL_PET_SEC = 1.0       # Single critical threshold (matched to TTC < 1.0 s)
MIN_SPEED_MPS = 0.5          # Minimum average speed (m/s) in conflict zone


def create_vehicle_polygon(x: float, y: float, length: float, width: float, yaw_rad: float) -> Polygon:
    hl = length / 2.0
    hw = width / 2.0
    box = Polygon([(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)])
    rotated = rotate(box, yaw_rad, origin=(0, 0), use_radians=True)
    return translate(rotated, xoff=x, yoff=y)


def circular_mean(angles_rad) -> float:
    a = np.asarray(angles_rad, dtype=float)
    return math.atan2(np.sin(a).mean(), np.cos(a).mean())


def angle_diff_deg(rad1: float, rad2: float) -> float:
    diff = abs((rad1 - rad2 + math.pi) % (2 * math.pi) - math.pi)
    return math.degrees(diff)


def load_data():
    print("Loading smoothed tracks, metadata, and team's own traffic-light labels...")
    tracks = pd.read_csv(TRACKS_PATH)
    meta = pd.read_csv(META_PATH)
    labels_df = own_labels()

    tracks["t_sec"] = tracks["timestamp_ms"] / 1000.0
    tracks["speed"] = np.hypot(tracks["vx"], tracks["vy"])

    # Merge CrossType from original meta + own_violation from its_common.own_labels()
    meta_cross = meta[["trackId", "CrossType"]].rename(columns={"trackId": "track_id"})
    tracks = tracks.merge(meta_cross, on="track_id", how="left")
    tracks = tracks.merge(labels_df[["track_id", "own_violation"]], on="track_id", how="left")
    tracks["own_violation"] = tracks["own_violation"].fillna("No violation of traffic lights")

    return tracks, labels_df


def precompute_trajectories(tracks: pd.DataFrame) -> dict:
    print("Precomputing 2D oriented vehicle footprints...")
    veh_data = {}

    for tid, df in tracks.groupby("track_id"):
        df = df.sort_values("t_sec").reset_index(drop=True)
        times = df["t_sec"].to_numpy()
        xs = df["x"].to_numpy()
        ys = df["y"].to_numpy()
        yaws = df["yaw_rad"].to_numpy()
        speeds = df["speed"].to_numpy()
        lengths = df["length"].to_numpy()
        widths = df["width"].to_numpy()

        polys = [
            create_vehicle_polygon(x, y, l, w, yaw)
            for x, y, l, w, yaw in zip(xs, ys, lengths, widths, yaws)
        ]
        swept_area = unary_union(polys)

        veh_data[tid] = {
            "track_id": tid,
            "agent_type": df["agent_type"].iloc[0],
            "violation": df["own_violation"].iloc[0],
            "cross_type": df["CrossType"].iloc[0],
            "t_start": times[0],
            "t_end": times[-1],
            "times": times,
            "yaws": yaws,
            "speeds": speeds,
            "polys": polys,
            "swept_area": swept_area,
            "bounds": swept_area.bounds,
        }
    return veh_data


def bboxes_overlap(b1, b2) -> bool:
    return not (b1[2] < b2[0] or b1[0] > b2[2] or b1[3] < b2[1] or b1[1] > b2[3])


def compute_pair_pet(v1: dict, v2: dict):
    if v1["t_end"] + MAX_PET_SEC < v2["t_start"] or v2["t_end"] + MAX_PET_SEC < v1["t_start"]:
        return None

    if not bboxes_overlap(v1["bounds"], v2["bounds"]):
        return None

    conflict_zone = v1["swept_area"].intersection(v2["swept_area"])
    if conflict_zone.is_empty or conflict_zone.area < 0.05:
        return None

    idx1 = [i for i, p in enumerate(v1["polys"]) if p.intersects(conflict_zone)]
    idx2 = [i for i, p in enumerate(v2["polys"]) if p.intersects(conflict_zone)]

    if not idx1 or not idx2:
        return None

    if np.mean([v1["speeds"][i] for i in idx1]) < MIN_SPEED_MPS:
        return None
    if np.mean([v2["speeds"][i] for i in idx2]) < MIN_SPEED_MPS:
        return None

    # circular mean: an arithmetic mean of angles near +-pi (westbound traffic) gives ~0 and a fake 180 deg difference
    mean_yaw1 = circular_mean([v1["yaws"][i] for i in idx1])
    mean_yaw2 = circular_mean([v2["yaws"][i] for i in idx2])
    heading_diff = angle_diff_deg(mean_yaw1, mean_yaw2)

    is_following = heading_diff < CROSSING_ANGLE_THRESHOLD_DEG
    if is_following and not INCLUDE_FOLLOWING_VEHICLES:
        return None

    t1_enter, t1_exit = v1["times"][idx1[0]], v1["times"][idx1[-1]]
    t2_enter, t2_exit = v2["times"][idx2[0]], v2["times"][idx2[-1]]

    if t1_enter <= t2_enter:
        first, second = v1, v2
        t_first_exit, t_second_enter = t1_exit, t2_enter
    else:
        first, second = v2, v1
        t_first_exit, t_second_enter = t2_exit, t1_enter

    pet = t_second_enter - t_first_exit

    if pet < MIN_PET_SEC or pet > MAX_PET_SEC:
        return None

    simultaneous_in_intersection = max(v1["t_start"], v2["t_start"]) <= min(v1["t_end"], v2["t_end"])

    return {
        "first_track_id": first["track_id"],
        "first_agent_type": first["agent_type"],
        "first_violation": first["violation"],
        "second_track_id": second["track_id"],
        "second_agent_type": second["agent_type"],
        "second_violation": second["violation"],
        "interaction_type": "following" if is_following else "crossing",
        "pet_sec": round(pet, 3),
        "t_first_exit_sec": round(t_first_exit, 3),
        "t_second_enter_sec": round(t_second_enter, 3),
        "heading_diff_deg": round(heading_diff, 1),
        "simultaneous_presence": simultaneous_in_intersection,
    }


def get_min_pet_per_vehicle(df_pet: pd.DataFrame) -> pd.DataFrame:
    v_first = df_pet[["first_track_id", "first_agent_type", "first_violation", "pet_sec"]].rename(
        columns={"first_track_id": "track_id", "first_agent_type": "agent_type", "first_violation": "violation"}
    )
    v_second = df_pet[["second_track_id", "second_agent_type", "second_violation", "pet_sec"]].rename(
        columns={"second_track_id": "track_id", "second_agent_type": "agent_type", "second_violation": "violation"}
    )
    all_encounters = pd.concat([v_first, v_second], ignore_index=True)
    return (
        all_encounters.sort_values("pet_sec")
        .groupby("track_id", as_index=False)
        .first()
    )


def classify_pair_regime(row) -> str:
    v1, v2 = row["first_violation"], row["second_violation"]
    if v1 == "red-light running" or v2 == "red-light running":
        return "Red-light runner involved"
    elif v1 == "yellow-light running" or v2 == "yellow-light running":
        return "Yellow-light runner involved"
    else:
        return "Both compliant (Green)"


def save_summary_csvs(df_pet: pd.DataFrame):
    df_pet.to_csv(os.path.join(OUTPUT_DIR, "pet_conflicts_8_2_1_max5s.csv"), index=False)

    min_pet_df = get_min_pet_per_vehicle(df_pet)
    min_pet_df.to_csv(os.path.join(OUTPUT_DIR, "min_pet_per_vehicle_max5s.csv"), index=False)

    summary_type = (
        df_pet.groupby("second_agent_type")["pet_sec"]
        .agg(
            count="count",
            mean_pet="mean",
            median_pet="median",
            min_pet="min",
            pct_critical=lambda x: (x < CRITICAL_PET_SEC).mean() * 100,
        )
        .round(3)
    )
    summary_type.to_csv(os.path.join(OUTPUT_DIR, "pet_by_agent_type_max5s.csv"))

    summary_violation = (
        df_pet.groupby(["second_violation", "second_agent_type"])["pet_sec"]
        .agg(
            count="count",
            mean_pet="mean",
            median_pet="median",
            min_pet="min",
            pct_critical=lambda x: (x < CRITICAL_PET_SEC).mean() * 100,
        )
        .round(3)
    )
    summary_violation.to_csv(os.path.join(OUTPUT_DIR, "pet_by_violation_and_type_max5s.csv"))

    summary_interaction = (
        df_pet.groupby(["interaction_type", "second_agent_type"])["pet_sec"]
        .agg(count="count", mean_pet="mean", median_pet="median", min_pet="min")
        .round(3)
    )
    summary_interaction.to_csv(os.path.join(OUTPUT_DIR, "pet_by_interaction_type_max5s.csv"))

    # Overall pairwise conflict summary CSV
    pairs_summary = (
        df_pet.groupby(["first_agent_type", "second_agent_type"])["pet_sec"]
        .agg(
            total_encounters="count",
            critical_encounters=lambda x: (x < CRITICAL_PET_SEC).sum(),
            pct_critical=lambda x: (x < CRITICAL_PET_SEC).mean() * 100,
            mean_pet="mean",
            min_pet="min",
        )
        .reset_index()
        .sort_values(by=["critical_encounters", "total_encounters"], ascending=False)
        .round(2)
    )
    pairs_summary.to_csv(os.path.join(OUTPUT_DIR, "pet_conflict_pairs_summary_max5s.csv"), index=False)

    # Critical pairwise conflict summary broken down by violation regime
    crit = df_pet[df_pet["pet_sec"] < CRITICAL_PET_SEC].copy()
    if not crit.empty:
        crit["conflict_regime"] = crit.apply(classify_pair_regime, axis=1)
        crit_by_viol = (
            crit.groupby(["conflict_regime", "first_agent_type", "second_agent_type"])["pet_sec"]
            .agg(critical_count="count", mean_pet="mean", min_pet="min")
            .reset_index()
            .sort_values(by=["conflict_regime", "critical_count"], ascending=[True, False])
            .round(3)
        )
        crit_by_viol.to_csv(os.path.join(OUTPUT_DIR, "pet_critical_pairs_by_violation.csv"), index=False)


def plot_distribution_and_exposure_suite(df_pet: pd.DataFrame, labels_df: pd.DataFrame):
    sns.set_theme(style="whitegrid", context="talk")
    crit_tag = f"{CRITICAL_PET_SEC:.1f}".replace(".", "_")

    # 1. Boxplot: All encounters by Vehicle Type
    order_types = df_pet["second_agent_type"].value_counts().index
    plt.figure(figsize=(11, 6))
    sns.boxplot(
        data=df_pet,
        x="second_agent_type",
        y="pet_sec",
        hue="second_agent_type",
        order=order_types,
        palette="Set2",
        showfliers=False,
        legend=False,
    )
    sns.stripplot(
        data=df_pet,
        x="second_agent_type",
        y="pet_sec",
        order=order_types,
        color="black",
        alpha=0.25,
        size=4,
        jitter=True,
    )
    plt.axhline(CRITICAL_PET_SEC, color="red", linestyle="--", linewidth=1.5, label=f"Critical PET threshold ({CRITICAL_PET_SEC:.1f} s)")
    plt.title(f"PET Distribution by Vehicle Type (Window <= {MAX_PET_SEC:.1f} s, Crit = {CRITICAL_PET_SEC:.1f} s)", pad=35)
    plt.xlabel("Encroaching Vehicle Type")
    plt.ylabel("PET (seconds)")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"pet_boxplot_by_vehicle_max5s_crit{crit_tag}s.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Boxplot: Green vs. Yellow vs. Red-Light Running (using own_labels)
    violation_map = {
        "No violation of traffic lights": "Compliant (Green)",
        "yellow-light running": "Yellow-Light Running",
        "red-light running": "Red-Light Running",
    }
    palette_3 = {
        "Compliant (Green)": "#4daf4a",
        "Yellow-Light Running": "#ffbf00",
        "Red-Light Running": "#e41a1c",
    }
    hue_order_3 = ["Compliant (Green)", "Yellow-Light Running", "Red-Light Running"]
    top_modes = ["car", "motorcycle", "bicycle", "tricycle"]

    df_sig = df_pet[
        (df_pet["second_agent_type"].isin(top_modes)) &
        (df_pet["second_violation"].isin(violation_map.keys()))
    ].copy()
    df_sig["Signal Behavior"] = df_sig["second_violation"].replace(violation_map)

    plt.figure(figsize=(13, 6))
    sns.boxplot(
        data=df_sig,
        x="second_agent_type",
        y="pet_sec",
        hue="Signal Behavior",
        order=top_modes,
        hue_order=hue_order_3,
        palette=palette_3,
    )
    plt.axhline(CRITICAL_PET_SEC, color="black", linestyle="--", linewidth=1.5, label=f"Critical PET threshold ({CRITICAL_PET_SEC:.1f} s)")
    plt.title(f"PET by Signal Behavior [Own Labels] (Window <= {MAX_PET_SEC:.1f} s, Crit = {CRITICAL_PET_SEC:.1f} s)", pad=42)
    plt.xlabel("Encroaching Vehicle Type")
    plt.ylabel("PET (seconds)")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=4, frameon=True, fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"pet_boxplot_signal_violation_max5s_crit{crit_tag}s.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Minimum (Closest) PET per Unique Vehicle (Side-by-side boxplot)
    min_pet_per_veh = get_min_pet_per_vehicle(df_pet)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    order_min = min_pet_per_veh["agent_type"].value_counts().index
    sns.boxplot(
        ax=axes[0],
        data=min_pet_per_veh,
        x="agent_type",
        y="pet_sec",
        hue="agent_type",
        order=order_min,
        palette="Set2",
        showfliers=False,
        legend=False,
    )
    sns.stripplot(
        ax=axes[0],
        data=min_pet_per_veh,
        x="agent_type",
        y="pet_sec",
        order=order_min,
        color="black",
        alpha=0.35,
        size=5,
        jitter=True,
    )
    axes[0].axhline(CRITICAL_PET_SEC, color="red", linestyle="--", linewidth=1.5, label=f"Critical threshold ({CRITICAL_PET_SEC:.1f} s)")
    axes[0].set_title(f"Closest PET per Vehicle (Window <= {MAX_PET_SEC:.1f} s)", pad=35)
    axes[0].set_xlabel("Vehicle Type")
    axes[0].set_ylabel("Minimum PET per Vehicle (seconds)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), frameon=True)

    df_min_sub = min_pet_per_veh[
        (min_pet_per_veh["agent_type"].isin(top_modes)) &
        (min_pet_per_veh["violation"].isin(violation_map.keys()))
    ].copy()
    df_min_sub["Signal Behavior"] = df_min_sub["violation"].replace(violation_map)

    sns.boxplot(
        ax=axes[1],
        data=df_min_sub,
        x="agent_type",
        y="pet_sec",
        hue="Signal Behavior",
        order=top_modes,
        hue_order=hue_order_3,
        palette=palette_3,
    )
    axes[1].axhline(CRITICAL_PET_SEC, color="black", linestyle="--", linewidth=1.5, label=f"Critical threshold ({CRITICAL_PET_SEC:.1f} s)")
    axes[1].set_title(f"Closest PET by Signal Behavior [Own Labels] (<= {MAX_PET_SEC:.1f} s)", pad=35)
    axes[1].set_xlabel("Vehicle Type")
    axes[1].set_ylabel("")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=4, frameon=True, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"pet_min_per_vehicle_max5s_crit{crit_tag}s.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Dataset Vehicle Counts & Exposure Bar Chart (using own_labels)
    labels_copy = labels_df.copy()
    labels_copy["Signal Behavior"] = labels_copy["own_violation"].fillna("No violation of traffic lights").replace(violation_map)

    total_by_mode = labels_copy["agent_type"].value_counts()
    mode_order = total_by_mode.index.tolist()

    any_conflict_counts = min_pet_per_veh["agent_type"].value_counts()
    crit_conflict_counts = min_pet_per_veh[min_pet_per_veh["pet_sec"] < CRITICAL_PET_SEC]["agent_type"].value_counts()

    exposure_df = pd.DataFrame({
        "Vehicle Type": mode_order,
        "Total in Dataset": [total_by_mode.get(m, 0) for m in mode_order],
        f"Had Encounter (<={MAX_PET_SEC:.1f}s)": [any_conflict_counts.get(m, 0) for m in mode_order],
        f"Critical PET (<{CRITICAL_PET_SEC:.1f}s)": [crit_conflict_counts.get(m, 0) for m in mode_order],
    })
    exposure_df.to_csv(os.path.join(OUTPUT_DIR, "dataset_vehicle_exposure_max5s.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    melted_exp = exposure_df.melt(id_vars="Vehicle Type", var_name="Category", value_name="Vehicle Count")
    sns.barplot(
        ax=axes[0],
        data=melted_exp,
        x="Vehicle Type",
        y="Vehicle Count",
        hue="Category",
        palette=["#4c72b0", "#dd8452", "#c44e52"],
    )
    for container in axes[0].containers:
        axes[0].bar_label(container, fontsize=9, padding=2)
    axes[0].set_title(f"Total Vehicles vs. Conflict Exposure (<= {MAX_PET_SEC:.1f} s, Crit < {CRITICAL_PET_SEC:.1f} s)", pad=38)
    axes[0].set_xlabel("Vehicle Type")
    axes[0].set_ylabel("Number of Unique Vehicles")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=True, fontsize=9.5)

    labels_sub = labels_copy[
        (labels_copy["agent_type"].isin(top_modes)) &
        (labels_copy["Signal Behavior"].isin(hue_order_3))
    ]
    sns.countplot(
        ax=axes[1],
        data=labels_sub,
        x="agent_type",
        hue="Signal Behavior",
        order=top_modes,
        hue_order=hue_order_3,
        palette=palette_3,
    )
    for container in axes[1].containers:
        axes[1].bar_label(container, fontsize=9, padding=2)
    axes[1].set_title("Total Dataset Vehicles by Signal Behavior [Own Labels]", pad=38)
    axes[1].set_xlabel("Vehicle Type")
    axes[1].set_ylabel("Number of Unique Vehicles")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=True, fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"vehicle_counts_and_conflicts_max5s_crit{crit_tag}s.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_conflict_matrix(df_pet: pd.DataFrame):
    """
    2-panel heatmap showing pairwise crossing interactions (First Exiting vs. Second Entering):
    Left: Total encounters (PET <= 5.0 s)
    Right: Critical encounters (PET < 1.0 s)
    """
    sns.set_theme(style="white", context="talk")
    crit_tag = f"{CRITICAL_PET_SEC:.1f}".replace(".", "_")
    modes = ["car", "motorcycle", "bicycle", "tricycle", "truck", "bus"]

    total_mat = (
        pd.crosstab(df_pet["first_agent_type"], df_pet["second_agent_type"])
        .reindex(index=modes, columns=modes, fill_value=0)
    )
    df_crit = df_pet[df_pet["pet_sec"] < CRITICAL_PET_SEC]
    crit_mat = (
        pd.crosstab(df_crit["first_agent_type"], df_crit["second_agent_type"])
        .reindex(index=modes, columns=modes, fill_value=0)
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), dpi=300)

    sns.heatmap(
        total_mat,
        ax=axes[0],
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar_kws={"label": "Number of Encounters"},
        linewidths=0.8,
        linecolor="white",
    )
    axes[0].set_title(f"All Crossing Encounters (PET <= {MAX_PET_SEC:.1f} s, N={len(df_pet)})", fontsize=13.5, pad=14)
    axes[0].set_xlabel("Second Vehicle (Entering Conflict Zone)", fontsize=11.5)
    axes[0].set_ylabel("First Vehicle (Exiting Conflict Zone)", fontsize=11.5)
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].tick_params(axis="y", rotation=0)

    sns.heatmap(
        crit_mat,
        ax=axes[1],
        annot=True,
        fmt="d",
        cmap="Reds",
        cbar_kws={"label": "Critical Conflicts"},
        linewidths=0.8,
        linecolor="white",
    )
    axes[1].set_title(f"Critical Near-Misses (PET < {CRITICAL_PET_SEC:.1f} s, N={len(df_crit)})", fontsize=13.5, pad=14)
    axes[1].set_xlabel("Second Vehicle (Entering Conflict Zone)", fontsize=11.5)
    axes[1].set_ylabel("First Vehicle (Exiting Conflict Zone)", fontsize=11.5)
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].tick_params(axis="y", rotation=0)

    plt.suptitle("Pairwise Crossing Conflict Matrix by Vehicle Type", fontsize=15.5, y=1.02)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"pet_conflict_matrix_max5s_crit{crit_tag}s.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved '{out_path}'")


def plot_violation_conflict_matrices(df_pet: pd.DataFrame):
    """
    3-panel heatmap showing critical near-misses (PET < CRITICAL_PET_SEC) broken down by
    signal violation involvement: Both compliant vs. Red-light runner involved vs. Yellow-light runner involved.
    """
    sns.set_theme(style="white", context="talk")
    crit_tag = f"{CRITICAL_PET_SEC:.1f}".replace(".", "_")
    crit = df_pet[df_pet["pet_sec"] < CRITICAL_PET_SEC].copy()
    if crit.empty:
        return

    crit["conflict_regime"] = crit.apply(classify_pair_regime, axis=1)

    modes = ["car", "motorcycle", "bicycle", "tricycle"]
    regimes = [
        ("Both compliant (Green)", "Blues"),
        ("Red-light runner involved", "Reds"),
        ("Yellow-light runner involved", "Oranges"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19, 6), dpi=300)

    for ax, (reg_name, cmap) in zip(axes, regimes):
        sub = crit[crit["conflict_regime"] == reg_name]
        mat = (
            pd.crosstab(sub["first_agent_type"], sub["second_agent_type"])
            .reindex(index=modes, columns=modes, fill_value=0)
        )
        sns.heatmap(
            mat,
            ax=ax,
            annot=True,
            fmt="d",
            cmap=cmap,
            cbar=False,
            linewidths=0.8,
            linecolor="white",
        )
        ax.set_title(f"{reg_name}\n(Critical PET < {CRITICAL_PET_SEC:.1f} s, N={len(sub)})", fontsize=12.5, pad=12)
        ax.set_xlabel("Second Vehicle (Entering)", fontsize=11)
        ax.set_ylabel("First Vehicle (Exiting)" if ax == axes[0] else "", fontsize=11)
        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)

    plt.suptitle(f"Who Is at Risk? Critical Crossing Pairs (PET < {CRITICAL_PET_SEC:.1f} s) by Signal Violation", fontsize=15, y=1.03)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"pet_critical_pairs_by_violation_crit{crit_tag}s.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved '{out_path}'")


def plot_full_role_matrix(df_pet: pd.DataFrame):
    """
    Clean presentation-ready heatmap showing exact Vehicle Type + Signal Role pairs
    for all critical crossing near-misses (PET < CRITICAL_PET_SEC).
    """
    sns.set_theme(style="white", context="talk")
    crit_tag = f"{CRITICAL_PET_SEC:.1f}".replace(".", "_")
    crit = df_pet[df_pet["pet_sec"] < CRITICAL_PET_SEC].copy()
    if crit.empty:
        return

    vmap = {
        "No violation of traffic lights": "Green",
        "red-light running": "Red",
        "yellow-light running": "Yellow",
    }
    crit["First Role"] = crit["first_agent_type"].str.capitalize() + " (" + crit["first_violation"].map(vmap) + ")"
    crit["Second Role"] = crit["second_agent_type"].str.capitalize() + " (" + crit["second_violation"].map(vmap) + ")"

    # Save exact role-pair counts to CSV
    role_pairs_csv = (
        crit.groupby(["First Role", "Second Role"])["pet_sec"]
        .agg(critical_count="count", mean_pet="mean", min_pet="min")
        .reset_index()
        .sort_values(by=["critical_count", "mean_pet"], ascending=[False, True])
        .round(3)
    )
    role_pairs_csv.to_csv(os.path.join(OUTPUT_DIR, f"pet_full_role_pairs_crit{crit_tag}s.csv"), index=False)

    ordered_roles = [
        "Car (Green)", "Car (Yellow)", "Car (Red)",
        "Motorcycle (Green)", "Motorcycle (Yellow)", "Motorcycle (Red)",
        "Bicycle (Green)", "Bicycle (Yellow)", "Bicycle (Red)",
        "Tricycle (Green)", "Tricycle (Yellow)", "Tricycle (Red)",
    ]
    present = set(crit["First Role"]).union(set(crit["Second Role"]))
    roles = [r for r in ordered_roles if r in present]

    mat = pd.crosstab(crit["First Role"], crit["Second Role"]).reindex(index=roles, columns=roles, fill_value=0)
    # Hide '0' strings so non-zero conflict counts pop out cleanly on the slide
    annot_mat = mat.map(lambda v: str(v) if v > 0 else "")

    fig, ax = plt.subplots(figsize=(12.5, 9.8), dpi=300)
    sns.heatmap(
        mat,
        ax=ax,
        annot=annot_mat,
        fmt="",
        cmap="Reds",
        linewidths=1.0,
        linecolor="#eeeeee",
        cbar_kws={"label": f"Critical Near-Misses (PET < {CRITICAL_PET_SEC:.1f} s)", "shrink": 0.82},
        annot_kws={"size": 12, "weight": "bold"},
    )

    # Add dashed separator lines between vehicle mode blocks (Car | Motorcycle | Bicycle | Tricycle)
    for idx in range(1, len(roles)):
        prev_mode = roles[idx - 1].split(" ")[0]
        curr_mode = roles[idx].split(" ")[0]
        if prev_mode != curr_mode:
            ax.axhline(idx, color="#333333", linestyle="--", linewidth=1.3)
            ax.axvline(idx, color="#333333", linestyle="--", linewidth=1.3)

    ax.set_title(
        f"Critical Crossing Conflicts (PET < {CRITICAL_PET_SEC:.1f} s, N={len(crit)}): Vehicle & Signal Role Pairs",
        fontsize=14,
        weight="bold",
        pad=16,
    )
    ax.set_xlabel("Second Vehicle Entering Conflict Zone (Encroaching)", fontsize=12, labelpad=10)
    ax.set_ylabel("First Vehicle Exiting Conflict Zone", fontsize=12, labelpad=10)
    ax.tick_params(axis="x", rotation=35, labelsize=10.5)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.tick_params(axis="y", rotation=0, labelsize=10.5)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"pet_full_role_matrix_crit{crit_tag}s.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved '{out_path}'")


def plot_grouped_bar_chart(
    df_pet: pd.DataFrame,
    labels_df: pd.DataFrame,
    mode_metric: str = "critical_share"
):
    """
    Uniform-width grouped bar chart with hatched bars for n < 10, sample size labels (n=...),
    and ±1 standard error whiskers using the team's own_labels() classification.
    """
    min_pet_per_veh = get_min_pet_per_vehicle(df_pet)

    df_veh = labels_df[["track_id", "agent_type", "own_violation"]].rename(
        columns={"agent_type": "vehicle_type", "own_violation": "violation"}
    ).copy()
    df_veh["violation"] = df_veh["violation"].fillna("No violation of traffic lights")
    df_veh = df_veh.merge(min_pet_per_veh[["track_id", "pet_sec"]], on="track_id", how="left")
    df_veh["pct_critical_pet"] = (df_veh["pet_sec"] < CRITICAL_PET_SEC).astype(float) * 100.0

    modes = ["car", "motorcycle", "bicycle", "tricycle", "truck", "bus"]
    all_categories = modes + ["all vehicles"]
    violations = [
        ("No violation of traffic lights", "No violation", "#7f8c9a"),
        ("red-light running", "Red-light running", "#d63031"),
        ("yellow-light running", "Yellow-light running", "#e1a900"),
    ]

    crit_tag = f"{CRITICAL_PET_SEC:.1f}".replace(".", "_")

    if mode_metric == "critical_share":
        data_source = df_veh
        metric_col = "pct_critical_pet"
        y_label = f"% of vehicles with PET < {CRITICAL_PET_SEC:.1f} s at least once"
        title_text = f"Share of Vehicles Below {CRITICAL_PET_SEC:.1f} s PET at Least Once (Own Labels, Window <= {MAX_PET_SEC:.1f} s)"
        filename = f"pet_critical_share_bar_max5s_crit{crit_tag}s.png"
    else:
        data_source = df_veh.dropna(subset=["pet_sec"])
        metric_col = "pet_sec"
        y_label = "Mean closest (minimum) PET per vehicle (seconds)"
        title_text = f"Mean Closest PET per Vehicle (Own Labels, Window <= {MAX_PET_SEC:.1f} s)"
        filename = "pet_mean_min_bar_max5s.png"

    plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "axes.edgecolor": "black"})
    fig, ax = plt.subplots(figsize=(14, 6.8), dpi=300)

    x = np.arange(len(all_categories))
    bar_width = 0.25
    offsets = [-bar_width, 0.0, bar_width]
    max_top = 0.0

    for idx_v, (viol_raw, viol_label, color) in enumerate(violations):
        for idx_m, mode in enumerate(all_categories):
            if mode == "all vehicles":
                sub = data_source[data_source["violation"] == viol_raw][metric_col].dropna()
            else:
                sub = data_source[
                    (data_source["vehicle_type"] == mode) &
                    (data_source["violation"] == viol_raw)
                ][metric_col].dropna()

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
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tracks, labels_df = load_data()
    veh_data = precompute_trajectories(tracks)

    track_ids = sorted(veh_data.keys())
    n = len(track_ids)
    print(f"Evaluating pairwise crossing conflicts across {n} vehicles (Window <= {MAX_PET_SEC} s, Crit < {CRITICAL_PET_SEC} s)...")

    results = []
    for i in range(n):
        v1 = veh_data[track_ids[i]]
        for j in range(i + 1, n):
            v2 = veh_data[track_ids[j]]
            res = compute_pair_pet(v1, v2)
            if res is not None:
                results.append(res)

    df_pet_5s = pd.DataFrame(results)
    if df_pet_5s.empty:
        print("No crossing conflicts found within the specified thresholds.")
        return

    save_summary_csvs(df_pet_5s)
    plot_distribution_and_exposure_suite(df_pet_5s, labels_df)
    plot_conflict_matrix(df_pet_5s)
    plot_violation_conflict_matrices(df_pet_5s)
    plot_full_role_matrix(df_pet_5s)
    plot_grouped_bar_chart(df_pet_5s, labels_df, mode_metric="critical_share")
    plot_grouped_bar_chart(df_pet_5s, labels_df, mode_metric="mean_min_pet")

    print(f"\nDone! Generated {len(df_pet_5s)} crossing conflict events (<= {MAX_PET_SEC} s) using own_labels().")
    print(f"All clean files saved to '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()