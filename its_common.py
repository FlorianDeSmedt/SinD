"""Shared loaders and helpers for the behaviour / conflict analyses on SinD Tianjin 8_2_1."""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
REC = BASE / "Data" / "Tianjin" / "8_2_1"
V4 = BASE / "analysis_outputs" / "lanelet_audit" / "tianjin_core_v4"
AERIAL = BASE / "tianjin_clean_aerial.jpg"

TWO_WHEEL = {"bicycle", "motorcycle", "tricycle"}
CROSS_EVENTS = {"green_crossing", "red_light_running_candidate", "yellow_crossing", "right_turn_on_red",
                "red_crossing_near_phase_transition", "red_crossing_movement_unknown",
                "red_stop_line_only", "right_turn_on_yellow"}          # the last two only exist in v5 labels

# reference palette (light mode)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY, INK, INK2 = "#8a8a8a", "#191919", "#666666"


def load_veh():
    v = pd.read_csv(REC / "Veh_smoothed_tracks.csv")
    v["t"] = v["timestamp_ms"] / 1000.0
    v["speed"] = np.hypot(v["vx"], v["vy"])
    return v.sort_values(["track_id", "t"]).reset_index(drop=True)


def load_ped():
    p = pd.read_csv(REC / "Ped_smoothed_tracks.csv")
    p["t"] = p["timestamp_ms"] / 1000.0
    p["speed"] = np.hypot(p["vx"], p["vy"])
    return p.sort_values(["track_id", "t"]).reset_index(drop=True)


def load_lights():
    L = pd.read_csv(REC / "TrafficLight_8_2_1.csv")
    L["t"] = L["timestamp(ms)"] / 1000.0
    return L.sort_values("t").reset_index(drop=True)


def light_state(L, signal_id, t):
    """State (0 red, 1 green, 3 yellow) of 'Traffic light <signal_id>' at time(s) t."""
    t = np.atleast_1d(t)
    i = np.searchsorted(L["t"].to_numpy(), t, side="right") - 1
    return L[f"Traffic light {int(signal_id)}"].to_numpy()[np.clip(i, 0, None)]


def red_start(L, signal_id, t):
    """Start time of the red period that contains time t (NaN if not red)."""
    s, st = L["t"].to_numpy(), L[f"Traffic light {int(signal_id)}"].to_numpy()
    i = np.searchsorted(s, t, side="right") - 1
    if i < 0 or st[i] != 0:
        return np.nan
    while i > 0 and st[i - 1] == 0:
        i -= 1
    return s[i]


def load_v4():
    veh = pd.read_csv(V4 / "per_voertuig.csv", encoding="utf-8-sig")
    ev = pd.read_csv(V4 / "gebeurtenissen.csv", encoding="utf-8-sig")
    ev["t"] = ev["start_ms"] / 1000.0
    return veh, ev


NO_VIOL, RED_VIOL, YELLOW_VIOL = "No violation of traffic lights", "red-light running", "yellow-light running"


def own_labels():
    """OUR traffic-light labels per vehicle (from the v4 reconstruction), with the same category names as
    SinD's Signal_Violation_Behavior so scripts can switch without other changes.
      red-light running    signal_status == suspected_red_light_violation
      yellow-light running a 'yellow_crossing' event in gebeurtenissen.csv (and not red)
      No violation ...     everything else (incl. legal right turn on red and phase-change review cases)
    Columns: track_id, agent_type, own_violation, wrong_way, sind_violation (SinD's label, for comparison only).
    """
    veh, ev = load_v4()
    yellow = set(ev.loc[ev["event_type"] == "yellow_crossing", "track_id"])
    red = veh["signal_status"].eq("suspected_red_light_violation")
    lab = np.where(red, RED_VIOL, np.where(veh["track_id"].isin(yellow), YELLOW_VIOL, NO_VIOL))
    return pd.DataFrame({"track_id": veh["track_id"], "agent_type": veh["agent_type"], "own_violation": lab,
                         "wrong_way": veh["wrong_way_status"].eq("wrong_way_detected"),
                         "sind_violation": veh["meta_Signal_Violation_Behavior"]})


def crossings(ev):
    """One stop-line crossing per vehicle (first signal crossing)."""
    c = ev[ev["event_type"].isin(CROSS_EVENTS)].sort_values("t")
    return c.groupby("track_id").first().reset_index()


def aerial(ax, alpha=0.85):
    """Draw the calibrated aerial photo in ground metres (calibration from replay_tracks.py)."""
    import matplotlib.image as mpimg
    img = mpimg.imread(AERIAL)
    h, w = img.shape[:2]
    k = w / 2576.0
    S, U, V = 35.05, 725.7, 1322.0          # px/m and origin on the 2576 px reference image
    h_ref = h / k
    ax.imshow(img, extent=[-U / S, (2576 - U) / S, (V - h_ref) / S, V / S], alpha=alpha, zorder=0)
    ax.set_aspect("equal")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=INK2)
