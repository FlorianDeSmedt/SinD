"""
Collects all results of the SinD Tianjin 8_2_1 project into one Excel workbook:

  results_excel/SinD_8_2_1_results.xlsx   every result table, one sheet each, with a README sheet, a Key_results
                                          sheet that holds every number on the slides (with n, p-value and source
                                          sheet), and Differences_with_SinD with empty columns to fill in after
                                          checking the video (work in a copy: rerunning this script overwrites it)

Every per-road-user sheet uses OUR OWN labels (its_common.own_labels); SinD's label is shown only for comparison.
Run the analysis scripts first; this script only reads their outputs.
"""
import json

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy.stats import fisher_exact, mannwhitneyu

from its_common import BASE, CROSS_EVENTS, RED_VIOL, YELLOW_VIOL, load_lights, load_v4, own_labels

OUT = BASE / "results_excel"
V4 = BASE / "analysis_outputs" / "lanelet_audit" / "tianjin_core_v4"
PET_CRIT = 1.0   # same as compute_pet.py CRITICAL_PET_SEC and TTC
SHORT = {RED_VIOL: "red", YELLOW_VIOL: "yellow"}
STATE = {0: "red", 1: "green", 3: "yellow"}


# ---------------------------------------------------------------- labels
def labels():
    veh, _ = load_v4()
    lab = own_labels()
    yn = {True: "yes", False: "no"}
    df = pd.DataFrame({
        "track_id": lab["track_id"],
        "agent_type": lab["agent_type"],
        "origin": veh["origin"].values,
        "destination": veh["destination"].values,
        "movement": veh["movement"].values,
        "own_label": lab["own_violation"].map(SHORT).fillna("none"),
        "wrong_way": lab["wrong_way"].map(yn),
        "right_turn_on_red": veh["signal_status"].eq("right_turn_on_red_exempt").map(yn).values,
        "uncertain": veh["signal_status"].isin(["transition_red_review_required", "not_assessable_crossing_not_observed",
                                                "not_assessable_no_origin"]).map(yn).values,
        "sind_label": lab["sind_violation"].map(SHORT).fillna("none"),
        "v4_signal_status": veh["signal_status"].values,
    })
    df["same_as_sind"] = (df["own_label"] == df["sind_label"]).map(yn)
    return df


def with_label(df, id_col, prefix=""):
    """Replace any old violation column by our own label (and SinD's, for comparison)."""
    lab = LAB.set_index("track_id")
    df = df.copy()
    df[f"{prefix}own_label"] = df[id_col].map(lab["own_label"])
    df[f"{prefix}sind_label"] = df[id_col].map(lab["sind_label"])
    return df


def pet_with_type():
    """All PET conflicts with our labels of both road users, plus conflict type and location from
    conflict_hotspots.py (its PET rows are the same conflicts in the same order; checked on pet_sec)."""
    p = pd.read_csv(BASE / "outputs_pet" / "pet_conflicts_8_2_1_max5s.csv")
    p = with_label(with_label(p, "first_track_id", "first_"), "second_track_id", "second_")
    p = p.drop(columns=["first_violation", "second_violation"])
    h = pd.read_csv(BASE / "outputs_hotspots" / "conflicts_classified.csv")
    h = h[h["measure"] == "PET"].reset_index(drop=True)
    assert len(h) == len(p) and (h["pet_sec"].round(3) == p["pet_sec"].round(3)).all(), "hotspot rows out of sync"
    p["conflict_type"] = h["ctype"]
    p["red_runner_involved"] = h["red_runner_involved"]
    p["critical"] = p["pet_sec"] < PET_CRIT
    p["x_m"], p["y_m"] = h["x"].round(2), h["y"].round(2)
    return p


# ---------------------------------------------------------------- differences with SinD
def phase_info(L, signal_id, t):
    """Light state at t, how long it has been in that state, the previous state, and time to the next change."""
    s = L["t"].to_numpy()
    st = L[f"Traffic light {int(signal_id)}"].to_numpy()
    i = max(np.searchsorted(s, t, side="right") - 1, 0)
    j = i
    while j > 0 and st[j - 1] == st[i]:
        j -= 1
    k = i + 1
    while k < len(st) and st[k] == st[i]:
        k += 1
    prev = STATE.get(st[j - 1], "?") if j > 0 else "?"
    nxt = STATE.get(st[k], "?") if k < len(st) else "?"
    return STATE.get(st[i], "?"), t - s[j], prev, (s[k] - t) if k < len(s) else np.nan, nxt


def mmss(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def explain(r):
    o, s = r["own_label"], r["sind_label"]
    since = r["seconds_in_state"]
    if o == "red" and s == "none":
        jump = " (left just before green: 'jumping the light')" if r["seconds_to_next_change"] <= 4 else ""
        return (f"Crossed {since:.1f} s into red, {r['seconds_to_next_change']:.1f} s before green{jump}; "
                f"SinD has no violation")
    if o == "none" and s == "red" and since <= 2:
        return (f"Crossed {since:.1f} s after the light turned red: v4 treats the first moment of red as a phase "
                f"transition and marks it 'uncertain' instead of red; SinD counts it as red-light running")
    if o == "none" and s == "red":
        return (f"Crossed {since:.1f} s into red, but at that moment ANOTHER light changed; v4's transition check "
                f"reacts to any light, so it marked this 'uncertain'. Probably a real red-light runner (v4 too cautious)")
    if o == "yellow" and s == "red":
        return (f"Crossed on yellow, only {r['seconds_to_next_change']:.2f} s before red (at the moment of the change);"
                f" SinD counts it as red-light running")
    if o == "yellow" and s == "none":
        return f"Crossed on yellow, {r['seconds_to_next_change']:.1f} s before red; SinD has no violation"
    return ""


def differences(ev, L):
    d = LAB[LAB["same_as_sind"] == "no"]
    cr = ev[ev["event_type"].isin(CROSS_EVENTS)].sort_values("t")
    rows = []
    for _, r in d.iterrows():
        c = cr[cr["track_id"] == r["track_id"]]
        # the crossing that explains our label: first red crossing if we say red, else the first crossing
        if r["own_label"] == "red":
            c = c[c["event_type"] == "red_light_running_candidate"]
        elif r["own_label"] == "yellow":
            c = c[c["event_type"] == "yellow_crossing"]
        elif r["sind_label"] == "red":
            c = c[c["signal_state"] == "red"]
        c = c.iloc[0]
        state, since, prev, to_next, nxt = phase_info(L, c["signal_id"], c["t"])
        all_ev = ev.loc[ev["track_id"] == r["track_id"]].sort_values("t")["event_type"]
        rows.append({
            "difference": f"ours {r['own_label']} / SinD {r['sind_label']}",
            "track_id": r["track_id"], "agent_type": r["agent_type"],
            "origin": r["origin"], "destination": r["destination"], "movement": r["movement"],
            "own_label": r["own_label"], "sind_label": r["sind_label"],
            "crossing_time_s": round(c["t"], 2), "crossing_time_mm_ss": mmss(c["t"]),
            "signal_id": int(c["signal_id"]), "light_at_crossing": state,
            "seconds_in_state": round(since, 2), "previous_state": prev,
            "seconds_to_next_change": round(to_next, 2), "next_state": nxt,
            "phase_stable": c["phase_stable"], "x_m": round(c["x_m"], 1), "y_m": round(c["y_m"], 1),
            "wrong_way": r["wrong_way"], "v4_signal_status": r["v4_signal_status"],
            "all_v4_events": ", ".join(dict.fromkeys(all_ev)),
        })
    df = pd.DataFrame(rows)
    df["likely_reason"] = df.apply(explain, axis=1)
    df["video_checked_by"] = ""
    df["who_is_right (ours / SinD / unclear)"] = ""
    df["notes"] = ""
    order = ["ours red / SinD none", "ours none / SinD red", "ours yellow / SinD red", "ours yellow / SinD none"]
    df["_o"] = df["difference"].map({k: i for i, k in enumerate(order)})
    return df.sort_values(["_o", "crossing_time_s"]).drop(columns="_o")


def uncertain_cases(ev, L):
    """Road users whose traffic-light label v4 could not decide; all count as 'none' in own_labels()."""
    veh, _ = load_v4()
    unknown_move = set(ev.loc[ev["event_type"] == "red_crossing_movement_unknown", "track_id"])
    kind = {"transition_red_review_required": "red near phase change",
            "not_assessable_crossing_not_observed": "no stop-line crossing seen",
            "not_assessable_no_origin": "origin unknown"}
    u = veh[veh["signal_status"].isin(kind) | veh["track_id"].isin(unknown_move)]
    diff_ids = set(LAB.loc[LAB["same_as_sind"] == "no", "track_id"])
    cr = ev[ev["event_type"].isin(CROSS_EVENTS)].sort_values("t")
    rows = []
    for _, v in u.iterrows():
        k = "red, movement unknown" if v["track_id"] in unknown_move else kind[v["signal_status"]]
        c = cr[cr["track_id"] == v["track_id"]]
        pick = {"red near phase change": "red_crossing_near_phase_transition",
                "red, movement unknown": "red_crossing_movement_unknown"}.get(k)
        if pick:
            c = c[c["event_type"] == pick]
        row = {"uncertainty": k, "track_id": v["track_id"], "agent_type": v["agent_type"],
               "origin": v["origin"], "destination": v["destination"], "movement": v["movement"],
               "own_label": "none (uncertain)", "sind_label": LAB.set_index("track_id").at[v["track_id"], "sind_label"],
               "also_in_Differences_with_SinD": "yes" if v["track_id"] in diff_ids else "no",
               "in_video_from_mm_ss": mmss(v["start_ms"] / 1000), "in_video_until_mm_ss": mmss(v["end_ms"] / 1000)}
        if len(c):
            c = c.iloc[0]
            state, since, prev, to_next, nxt = phase_info(L, c["signal_id"], c["t"])
            row.update({"crossing_time_s": round(c["t"], 2), "crossing_time_mm_ss": mmss(c["t"]),
                        "signal_id": int(c["signal_id"]), "light_at_crossing": state,
                        "seconds_in_state": round(since, 2), "seconds_to_next_change": round(to_next, 2),
                        "next_state": nxt})
        if k == "red near phase change" and row.get("seconds_in_state", 99) <= 2:
            why = (f"Crossed {row['seconds_in_state']:.1f} s after the light turned red. v4 treats the first moment of "
                   "red as uncertain. Check: was the light still yellow when the front crossed the stop line?")
        elif k == "red near phase change":
            why = (f"Crossed {row['seconds_in_state']:.1f} s into red, but at that moment ANOTHER light changed; v4's "
                   "transition check reacts to any light. Probably a real red-light runner.")
        elif k == "red, movement unknown":
            why = ("Crossed on red, but v4 cannot tell where it went (track ends in the intersection or a U-turn). "
                   "Check: right turn (allowed) or straight/left (red-light running)?")
        elif k == "origin unknown":
            why = ("v4 cannot tell which approach it came from (track starts inside the intersection or at the edge of "
                   "the video), so no traffic light can be assigned. Check where it really came from.")
        else:
            why = ("v4 never sees it cross a stop line (U-turn, parked, or only briefly in view). "
                   "Check whether it crossed a stop line at all.")
        row["why_uncertain"] = why
        rows.append(row)
    df = pd.DataFrame(rows)
    df["video_checked_by"] = ""
    df["verdict (red / not red / unclear)"] = ""
    df["notes"] = ""
    order = ["red near phase change", "red, movement unknown", "origin unknown", "no stop-line crossing seen"]
    df["_o"] = df["uncertainty"].map({k: i for i, k in enumerate(order)})
    return df.sort_values(["_o", "track_id"]).drop(columns="_o")


# ---------------------------------------------------------------- key results (every number on the slides)
def wrong_way():
    """Tidy version of outputs_wrongway/wrong_way_vehicle_summary.csv (wrong_way_influence.py, threshold 1 s)."""
    w = pd.read_csv(BASE / "outputs_wrongway" / "wrong_way_vehicle_summary.csv", header=[0, 1], index_col=0)
    w.index = w.index.map({"False": "other road users", "True": "wrong-way riders", False: "other road users",
                           True: "wrong-way riders"})
    out = pd.DataFrame({
        "road_users": w[("crit_ttc_any", "count")].astype(int),
        "%_with_critical_TTC_<1s": w[("crit_ttc_any", "mean")].round(1),
        "%_with_critical_PET_<1s": w[("crit_pet_any", "mean")].round(1),
        "mean_TET_<1s_s": w[("tet_sec", "mean")].round(3),
    })
    out.index.name = "group"
    return out.dropna()


def fisher(a, n_a, b, n_b):
    return fisher_exact([[a, n_a - a], [b, n_b - b]])[1]


def key_results():
    R = []

    def add(slide, topic, statement, value, n="", p="", test="", sheet=""):
        R.append(dict(slide=slide, topic=topic, statement=statement, value=value, n=n,
                      p_value=("" if p == "" else "< 0.001" if p < 0.001 else round(p, 3)), test=test, source_sheet=sheet))

    lab = LAB
    ct = pd.crosstab(lab["own_label"], lab["sind_label"])
    add(10, "Labels", "Red-light runners, our labels", int((lab.own_label == "red").sum()), 611, sheet="Own_labels")
    add(10, "Labels", "Red-light runners, SinD labels", int((lab.sind_label == "red").sum()), 611, sheet="Own_labels")
    add(10, "Labels", "Red-light runners in both", int(ct.loc["red", "red"]), sheet="Label_comparison")
    add(10, "Labels", "Red only in SinD / only in ours",
        f"{int(ct['red'].sum() - ct.loc['red', 'red'])} / {int(ct.loc['red'].sum() - ct.loc['red', 'red'])}",
        sheet="Label_comparison")
    add(10, "Labels", "Yellow-light runners, our labels", int((lab.own_label == "yellow").sum()), 611, sheet="Own_labels")
    add(10, "Labels", "SinD's yellow-light runners that are also yellow in ours",
        f"{int(ct.loc['yellow', 'yellow'])} of {int(ct['yellow'].sum())}", sheet="Label_comparison")
    add(10, "Labels", "Wrong-way riders", f"{int((lab.wrong_way == 'yes').sum())} "
        f"({100 * (lab.wrong_way == 'yes').mean():.0f}%)", 611, sheet="Own_labels")
    add(10, "Labels", "Right turn on red (allowed)", int((lab.right_turn_on_red == "yes").sum()), sheet="Own_labels")

    red = lab[lab.own_label == "red"]
    add(15, "Who", "Red-light runners that are two-wheelers",
        f"{int(red.agent_type.isin(['bicycle', 'motorcycle', 'tricycle']).sum())} of {len(red)}", sheet="Labels_by_type")
    for t in ["motorcycle", "bicycle", "tricycle", "car"]:
        s = lab[lab.agent_type == t]
        k = int((s.own_label == "red").sum())
        add(15, "Who", f"Share of {t}s running red", f"{100 * k / len(s):.1f}% ({k}/{len(s)})", len(s),
            sheet="Labels_by_type")

    t = pd.read_csv(BASE / "outputs_ttc" / "ttc_per_agent.csv")
    t = t[t["kind"] == "vehicle"].merge(lab[["track_id", "own_label"]], left_on="track_num", right_on="track_id")
    t["any"] = t["time_below_1.0s"] > 0
    b, c = t[t.agent_type == "bicycle"], t[t.agent_type == "car"]
    add(19, "Danger", "Bicycles with TTC < 1 s at least once vs cars",
        f"{100 * b['any'].mean():.1f}% ({b['any'].sum()}/{len(b)}) vs {100 * c['any'].mean():.1f}% "
        f"({c['any'].sum()}/{len(c)})", p=fisher(b['any'].sum(), len(b), c['any'].sum(), len(c)),
        test="Fisher exact", sheet="TTC_per_road_user")
    for ty in ["bicycle", "motorcycle"]:
        s = t[t.agent_type == ty]
        a, n = s[s.own_label == "red"]["any"], s[s.own_label == "none"]["any"]
        add(19, "Danger", f"{ty.capitalize()}s with TTC < 1 s: red-light runners vs no violation",
            f"{100 * a.mean():.1f}% ({a.sum()}/{len(a)}) vs {100 * n.mean():.1f}% ({n.sum()}/{len(n)})",
            p=fisher(a.sum(), len(a), n.sum(), len(n)), test="Fisher exact", sheet="TTC_per_road_user")

    p = pd.read_csv(BASE / "outputs_pet" / "pet_conflicts_8_2_1_max5s.csv")
    p = with_label(p, "second_track_id", "second_")
    r, c = p[p.second_own_label == "red"].pet_sec, p[p.second_own_label == "none"].pet_sec
    add(19, "Danger", "PET median: red-light runner enters second vs no violation",
        f"{r.median():.1f} s vs {c.median():.1f} s", f"{len(r)} / {len(c)} conflicts",
        mannwhitneyu(r, c).pvalue, "Mann-Whitney U", "PET_conflicts")
    add(19, "Danger", "Share of PET conflicts < 1 s: red-light runner vs no violation",
        f"{100 * (r < PET_CRIT).mean():.1f}% vs {100 * (c < PET_CRIT).mean():.1f}%", f"{len(r)} / {len(c)} conflicts",
        fisher((r < PET_CRIT).sum(), len(r), (c < PET_CRIT).sum(), len(c)), "Fisher exact", "PET_conflicts")

    w = wrong_way()
    n_w, n_o = w.loc["wrong-way riders", "road_users"], w.loc["other road users", "road_users"]
    for col, lab_ in (("%_with_critical_PET_<1s", "PET"), ("%_with_critical_TTC_<1s", "TTC")):
        a, b = round(w.loc["wrong-way riders", col] * n_w / 100), round(w.loc["other road users", col] * n_o / 100)
        add(20, "Wrong way", f"Road users with a critical {lab_} (< 1 s): wrong-way riders vs others",
            f"{w.loc['wrong-way riders', col]:.0f}% ({a}/{n_w}) vs {w.loc['other road users', col]:.0f}% ({b}/{n_o})",
            p=fisher(a, n_w, b, n_o), test="Fisher exact", sheet="Wrong_way")

    q = pet_with_type()
    lt = q.conflict_type == "Left turn vs oncoming"
    add(21, "Where", "Critical (PET < 1 s): left turn vs oncoming vs all other conflicts",
        f"{100 * q[lt].critical.mean():.0f}% vs {100 * q[~lt].critical.mean():.0f}%",
        f"{lt.sum()} / {(~lt).sum()} conflicts", fisher(q[lt].critical.sum(), lt.sum(), q[~lt].critical.sum(),
                                                         (~lt).sum()), "Fisher exact", "PET_conflicts")
    add(21, "Where", "Conflicts involving a red-light runner: all / critical",
        f"{100 * q.red_runner_involved.mean():.0f}% / {100 * q[q.critical].red_runner_involved.mean():.0f}%",
        f"{len(q)} / {int(q.critical.sum())} conflicts", sheet="PET_conflicts")
    add(21, "Where", "Critical PET conflicts (dots on the hotspot map)", int(q.critical.sum()), sheet="PET_conflicts")
    return pd.DataFrame(R)


# ---------------------------------------------------------------- writing
def write(path, sheets, readme):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=isinstance(df.index, pd.MultiIndex) or df.index.name is not None)
        head = PatternFill("solid", fgColor="1F4E78")
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = head
                c.alignment = Alignment(wrap_text=True, vertical="top")
            if ws.max_row > 1:
                ws.auto_filter.ref = ws.dimensions
            for i, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 300)), 1):
                w = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, w + 2), 70)
        rm = xw.book["README"]
        for row in rm.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    print("written", path)


def main():
    global LAB
    OUT.mkdir(exist_ok=True)
    LAB = labels()
    _, ev = load_v4()
    L = load_lights()

    diff = differences(ev, L)
    lab_cmp = pd.crosstab(LAB["own_label"], LAB["sind_label"], margins=True, margins_name="total")
    lab_cmp.index.name, lab_cmp.columns.name = "own_label \\ sind_label", None
    by_type = pd.crosstab(LAB["agent_type"], LAB["own_label"], margins=True, margins_name="total")
    by_type["red_%"] = (100 * by_type["red"] / by_type["total"]).round(1)
    by_type["yellow_%"] = (100 * by_type["yellow"] / by_type["total"]).round(1)
    sind_t = pd.crosstab(LAB["agent_type"], LAB["sind_label"], margins=True, margins_name="total")
    by_type["sind_red"] = sind_t["red"]
    by_type["sind_red_%"] = (100 * sind_t["red"] / sind_t["total"]).round(1)
    by_type.columns.name = None

    events = ev.drop(columns=["t"]).merge(LAB[["track_id", "own_label"]], on="track_id", how="left")
    events.insert(7, "time_s", (events["start_ms"] / 1000).round(2))

    r = lambda *p: pd.read_csv(BASE.joinpath(*p))
    ttc_agent = r("outputs_ttc", "ttc_per_agent.csv")
    veh = ttc_agent["kind"] == "vehicle"
    ttc_agent.loc[veh, "own_label"] = ttc_agent.loc[veh, "track_num"].map(LAB.set_index("track_id")["own_label"])
    pet = pet_with_type()
    types = r("outputs_hotspots", "type_summary.csv")
    types.columns = ["grouping", "group"] + list(types.columns[2:])
    cfg = json.loads((V4 / "config_actief.json").read_text())
    settings = pd.DataFrame({"parameter": list(cfg), "value": list(cfg.values())})

    sheets = {
        "Key_results": key_results(),
        "Own_labels": LAB,
        "Label_comparison": lab_cmp,
        "Labels_by_type": by_type,
        "Differences_with_SinD": diff,
        "Uncertain_cases": uncertain_cases(ev, L),
        "Stopline_events": events,
        "TTC_per_road_user": ttc_agent,
        "TTC_by_type_violation": r("outputs_ttc", "violation_analysis", "summary_by_type_and_violation.csv"),
        "PET_conflicts": pet,
        "Conflict_types": types,
        "Wrong_way": wrong_way(),
        "Validation_v4": pd.read_csv(V4 / "validatierapport.csv"),
        "Settings_v4": settings,
    }
    about = {
        "Key_results": "Every number on the slides, with n, p-value, test and the sheet it comes from. Start here when you get a question.",
        "Own_labels": "One row per road user (611): our label (none/red/yellow), wrong way, right turn on red, uncertain, and SinD's label for comparison.",
        "Label_comparison": "Our label x SinD's label (counts). The diagonal agrees.",
        "Labels_by_type": "Our labels per vehicle type, counts and %; SinD's red share alongside.",
        "Uncertain_cases": "The 27 road users whose traffic-light label v4 could not decide (they count as 'none' in every analysis): 8 red crossings near a phase change, 6 red crossings with unknown movement (could be an allowed right turn), 6 with unknown origin, 7 without an observed stop-line crossing. With video times, the stop-line crossing if there is one, why it is uncertain and what to check. The last three columns are empty, to fill in after checking the video (work in a COPY of this file).",
        "Differences_with_SinD": "The road users where SinD and we disagree, with the stop-line crossing (time, light, seconds into the phase) and a likely reason. Times in seconds and mm:ss from the start of the recording, to find them in the replay/video. The last three columns are empty, to fill in after checking the video: work in a COPY of this file, because rerunning build_results_excel.py overwrites it.",
        "Stopline_events": "All v4 detections (790): every stop-line crossing (green/yellow/red), wait at red, wrong-way stretch, with time, place and light. The evidence behind Own_labels.",
        "Red_runner_timing": "For each red-light runner: seconds since red started and until green.",
        "TTC_per_road_user": "Per road user (V = vehicle, P = pedestrian): minimum TTC, partner at that moment, and time spent below 1 / 1.5 / 3 s (TET).",
        "TTC_per_pair": "Per pair of road users: minimum TTC and the situation at that moment.",
        "TTC_frames": "Every frame with TTC < 5 s (10 Hz). Column 'overlap' = the two bounding boxes overlap (the hitbox issue).",
        "TTC_by_type_violation": "Time below 1 s TTC per vehicle type x our label (mean, share with any time below 1 s).",
        "TTC_all_violations": "Same, per violation type (red, yellow, wrong way), compared with what the vehicle-type mix would predict.",
        "PET_conflicts": "All crossing conflicts with PET up to 5 s: who entered first/second, our labels of both, PET, critical if < 1 s, conflict type, whether a red-light runner is involved, and the position (x, y in m) used for the hotspot map.",
        "PET_min_per_road_user": "Lowest PET per road user.",
        "Conflicts_classified": "PET and TTC conflicts with conflict type and position: the data of the hotspot map.",
        "Conflict_types": "Conflicts and critical share per conflict type and per road-user combination.",
        "Gap_critical_gap": "Critical gap: Raff and logit (with 95% CI), number of accepted and rejected gaps.",
        "Gap_gaps": "Every gap a two-wheeler red-light runner let pass (accepted = 0) or took (accepted = 1).",
        "Gap_riders": "Per two-wheeler red-light runner: waited or not, gaps rejected, the gap taken, and the random-moment comparison.",
        "Herding_summary": "Do runners leave more often just after another runner? Rate ratio and binomial p-value for 2/3/5 s windows.",
        "Herding_departures": "Each departure on red and whether another runner left in the previous 2/3/5 s.",
        "Right_turn_summary": "Right turns on red vs on green: conflicts with VRUs and critical shares.",
        "Right_turn_turns": "Per right-turning vehicle: conflicts with VRUs, minimum PET and TTC.",
        "Right_turn_pairs": "Each right turner - VRU pair with its PET.",
        "Wrong_way": "Wrong-way riders vs all other road users: share with a critical TTC / PET (< 1 s) at least once, and mean TET < 1 s (from wrong_way_influence.py).",
        "Wrong_way_removal": "How TTC/PET results change if wrong-way riders are left out.",
        "Validation_v4": "What the v4 reconstruction checked, and what is assumed or NOT validated.",
        "Settings_v4": "All thresholds used by the v4 reconstruction (e.g. standing still = < 0.4 m/s for 1.2 s).",
    }
    readme = pd.DataFrame([
        {"sheet": "(about)", "contents": "SinD Tianjin recording 8_2_1 (public 20-minute sample). All labels are OUR OWN "
         "reconstruction (v4); SinD's labels appear only for comparison. Built by build_results_excel.py from the analysis "
         "outputs; rerun it after rerunning an analysis. Labels: red = crossed the stop line on a stable red; yellow = "
         "crossed on yellow (not a violation in v4, reported separately); right turn on red is allowed and not counted. "
         "TTC critical < 1 s, PET critical < 1 s (PET conflicts counted up to 5 s)."}] +
        [{"sheet": k, "contents": about[k]} for k in sheets])
    write(OUT / "SinD_8_2_1_results.xlsx", sheets, readme)


if __name__ == "__main__":
    main()
