"""Traffic-light labels v5 for SinD Tianjin 8_2_1: measured at the PAINTED stop line.

Why v5 (see the label audit, Dec 2026):
  * v4 used the end of the approach lanelet as stop line. That is the near edge of the crosswalk, 2.1-2.7 m past the
    painted stop line that is in the SinD map (type=stop_line).
  * v4 estimated the vehicle front from the velocity direction; at a standstill (> 3 s) it fell back to the centre,
    which created a second, false "crossing" (track 140).
  * v4's +-350 ms phase margin looked at changes of ANY light, so 7 crossings in the middle of red became "uncertain".
  * v4 had no way to tell real red-light runners from road users who crept over the stop line on red and waited.

Rules (all times from the vehicle's OWN light, i.e. the light of its approach arm):
  front           most advanced corner of the bounding box (x, y, yaw_rad, length, width)
  decision moment front passes the painted stop line (inbound); the light state then decides red / yellow / green
  entering        front passes the FAR edge of the crosswalk = really entering the junction
  close to a change   within +-0.35 s of a change of the own light (at the stop line or at entering) the road user
                      gets the benefit of the doubt: the milder of the two lights counts (green > yellow > red).
                      Column benefit_of_doubt records it, e.g. "stop line: yellow or red -> yellow".
  right turns     exempt on red (legal in China) and on yellow

signal_category per vehicle:
  red_light_running                  stop line on red AND entered the junction on red
  stop_line_only_waited_before_crosswalk   red at stop line, stood still between stop line and crosswalk, entered on green
  stop_line_only_waited_on_crosswalk       red at stop line, stood still on the crosswalk, entered on green
  stop_line_only_rolled_in_on_green        red at stop line, no stop, entered the junction once green
  red_at_stop_line_never_entered     red at stop line, never entered the junction (turned around / track ends)
  yellow_light_running               stop line on yellow (not right)
  right_turn_exempt                  right turn on red or yellow
  no_violation                       stop line on green
  not_assessable                     no stop-line crossing observed (no origin arm, or track starts past the line)

Inputs : Data/Tianjin/8_2_1/*, the Lanelet2 map of v4, v4's per_voertuig.csv (OD) and gebeurtenissen.csv
         (wrong-way and waiting events are taken over unchanged).
Outputs: analysis_outputs/lanelet_audit/tianjin_core_v5/
           per_voertuig.csv, gebeurtenissen.csv  same format as v4, so every analysis script can read them
           own_labels_per_vehicle.csv            same columns as v4 + signal_category, t_stop_line_s, t_enter_s
           stop_lines_v5.csv                     the lines used
Run from the SinD folder: python signal_labels_v5.py
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
REC = BASE / "Data" / "Tianjin" / "8_2_1"
V4DIR = BASE / "SinD_Tianjin_core_v4_GETEST" / "Tianjin_core_v4"
OSM = V4DIR / "tianjin_lanelets_uitgebreid.osm"
V4 = BASE / "analysis_outputs" / "lanelet_audit" / "tianjin_core_v4"
OUT = BASE / "analysis_outputs" / "lanelet_audit" / "tianjin_core_v5"

sys.path.insert(0, str(V4DIR))
from geometry_legacy_v3 import read_map, INWARD, DEFAULT_LIGHTS, METERS, LIGHT_CODES  # noqa: E402

MARGIN_S = 0.35          # same margin as v4, but around changes of the OWN light only
STOP_SPEED = 0.3         # m/s: standing still
STOP_MIN_S = 1.0         # s of standing still to count as "waited"
UPSTREAM_M = 0.3         # front must have been at least this far before the line to count a crossing
HEADING_COS = 0.5        # box heading within 60 deg of the inbound direction
LATERAL_EXTRA_M = 1.0    # lateral tolerance beyond the crosswalk ends
DT = 0.1


# ---------------------------------------------------------------- map: painted stop lines and crosswalks
def load_lines():
    root = ET.parse(OSM).getroot()
    nodes = {n.get("id"): (float(n.get("lon")) * METERS, float(n.get("lat")) * METERS) for n in root.iter("node")}
    stops = []
    for w in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in w.iter("tag")}
        if tags.get("type") == "stop_line":
            stops.append(np.array([nodes[nd.get("ref")] for nd in w.iter("nd")]))
    lanes, _ = read_map(OSM)
    cross = {z.name[0]: z.poly for z in lanes if z.role == "crosswalk"}       # 'S_crosswalk' -> 'S'
    lines = {}
    for arm, poly in cross.items():
        n = np.asarray(INWARD[arm], float)
        p = np.array([-n[1], n[0]])
        xy = np.asarray(poly.exterior.coords)
        st, lat = xy @ n, xy @ p
        # the painted stop line of this arm: the one just upstream of this crosswalk
        cands = [s for s in stops if abs((s @ p).mean() - lat.mean()) < 15 and (s @ n).mean() < st.min()]
        s = min(cands, key=lambda s: st.min() - (s @ n).mean())
        lines[arm] = dict(normal=n, perp=p, stop=float((s @ n).mean()), zebra_near=float(st.min()),
                          zebra_far=float(st.max()), lat_min=float(lat.min()) - LATERAL_EXTRA_M,
                          lat_max=float(lat.max()) + LATERAL_EXTRA_M)
    return lines


# ---------------------------------------------------------------- own-light timeline
def load_lights():
    L = pd.read_csv(REC / "TrafficLight_8_2_1.csv")
    t = L["timestamp(ms)"].to_numpy() / 1000
    own = {}
    for arm, k in DEFAULT_LIGHTS.items():
        s = L[f"Traffic light {k}"].to_numpy()
        keep = np.r_[True, s[1:] != s[:-1]]          # only the changes of THIS light
        own[arm] = (t[keep], s[keep])
    return own


def light_at(own, arm, t):
    """state, seconds since the last own change, seconds until the next one"""
    tt, ss = own[arm]
    i = int(np.searchsorted(tt, t, side="right") - 1)
    since = t - tt[i] if i > 0 else np.inf
    until = tt[i + 1] - t if i + 1 < len(tt) else np.inf
    return LIGHT_CODES.get(int(ss[i]), "unknown"), since, until


LENIENCY = {"green": 0, "yellow": 1, "red": 2}      # benefit of the doubt: the lowest counts


def lenient_state(own, arm, t):
    """Light at t, with the benefit of the doubt: within MARGIN_S of a change of the own light the milder of the
    two states counts. Returns (state used, state measured, text for benefit_of_doubt or '')."""
    st, since, until = light_at(own, arm, t)
    cands = [st]
    if since < MARGIN_S:
        cands.append(light_at(own, arm, t - since - 1e-3)[0])
    if until < MARGIN_S:
        cands.append(light_at(own, arm, t + until + 1e-3)[0])
    cands = [c for c in cands if c in LENIENCY] or [st]
    used = min(cands, key=LENIENCY.get)
    doubt = ""
    if len(set(cands)) > 1:
        both = sorted(set(cands), key=LENIENCY.get)
        doubt = f"{' or '.join(both)} -> {used}"
    return used, st, doubt


# ---------------------------------------------------------------- geometry per track
def front_station(g, length, width, n):
    """station along n of the most advanced box corner, and that corner's x, y"""
    c, s = np.cos(g.yaw_rad.to_numpy()), np.sin(g.yaw_rad.to_numpy())
    x, y = g.x.to_numpy(), g.y.to_numpy()
    cx = np.array([x + a * length / 2 * c - b * width / 2 * s for a in (1, -1) for b in (1, -1)])
    cy = np.array([y + a * length / 2 * s + b * width / 2 * c for a in (1, -1) for b in (1, -1)])
    st = cx * n[0] + cy * n[1]
    k = st.argmax(axis=0)
    idx = np.arange(len(x))
    return st[k, idx], cx[k, idx], cy[k, idx]


def first_crossing(t, front, level, ok):
    """first time the front passes `level` from below, at samples where ok; None if it was never seen upstream"""
    below = front < level - UPSTREAM_M
    if not below.any():
        return None
    for i in range(1, len(t)):
        if ok[i] and front[i - 1] < level <= front[i] and below[:i].any():
            f = (level - front[i - 1]) / (front[i] - front[i - 1])
            return i, t[i - 1] + f * (t[i] - t[i - 1])
    return None


def heading_movement(g):
    sp = np.hypot(g.vx, g.vy).to_numpy()
    m = np.where(sp > 1.0)[0]
    if len(m) < 6:
        return "unknown"
    yaw = g.yaw_rad.to_numpy()
    d = np.degrees((yaw[m[-1]] - yaw[m[0]] + np.pi) % (2 * np.pi) - np.pi)
    return "straight" if abs(d) < 35 else "left" if 50 < d < 140 else "right" if -140 < d < -50 else "unknown"


def classify(g, length, width, arm_hint, movement, lines, own):
    t = g.timestamp_ms.to_numpy() / 1000
    sp = np.hypot(g.vx, g.vy).to_numpy()
    res = dict(signal_category="not_assessable")
    found = []
    for arm, ln in lines.items():
        n = ln["normal"]
        front, fx, fy = front_station(g, length, width, n)
        lat = g.x.to_numpy() * ln["perp"][0] + g.y.to_numpy() * ln["perp"][1]
        hd = np.cos(g.yaw_rad.to_numpy()) * n[0] + np.sin(g.yaw_rad.to_numpy()) * n[1]
        ok = (lat >= ln["lat_min"]) & (lat <= ln["lat_max"]) & (hd > HEADING_COS)
        c = first_crossing(t, front, ln["stop"], ok)
        if c:
            found.append((arm, c, front, fx, fy))
    if not found:
        return res
    pick = [f for f in found if f[0] == arm_hint] or sorted(found, key=lambda f: f[1][1])
    arm, (i, ts), front, fx, fy = pick[0]
    ln = lines[arm]
    _, since, until = light_at(own, arm, ts)
    st, st_measured, doubt_line = lenient_state(own, arm, ts)
    k = np.where((t >= ts) & (front >= ln["zebra_far"]))[0]
    te = t[k[0]] if len(k) else np.nan
    res.update(arm=arm, t_stop=ts, x=fx[i], y=fy[i], state=st, state_measured=st_measured, since=since, until=until,
               t_enter=te, signal_id=DEFAULT_LIGHTS[arm])
    e_state, _, doubt_enter = lenient_state(own, arm, te) if te == te else ("never", "never", "")
    res["enter_state"] = e_state
    # where did it stand still between the stop line and entering the junction?
    seg = (t >= ts) & (t < (te if te == te else np.inf)) & (sp < STOP_SPEED)
    waited = ""
    if seg.sum() * DT >= STOP_MIN_S:
        waited = "before_crosswalk" if np.median(front[seg]) < ln["zebra_near"] else "on_crosswalk"
    res["waited"] = waited
    right = movement == "right"
    if st == "green":
        cat = "no_violation"
    elif right:
        cat = "right_turn_exempt"
    elif st == "yellow":
        cat = "yellow_light_running"
    elif e_state == "never":
        cat = "red_at_stop_line_never_entered"
    elif e_state == "red":
        cat = "red_light_running"
    elif waited:
        cat = f"stop_line_only_waited_{waited}"
    else:
        cat = "stop_line_only_rolled_in_on_green"
    res["signal_category"] = cat
    # which light decision got the benefit of the doubt (only the one that decided the category)
    doubt = f"stop line: {doubt_line}" if doubt_line else ""
    if not doubt and doubt_enter and st == "red" and not right:
        doubt = f"entering: {doubt_enter}"
    res["benefit_of_doubt"] = doubt
    return res


# ---------------------------------------------------------------- v4-compatible outputs
EVENT_TYPE = {  # signal_category -> v4 event type of the stop-line crossing
    "red_light_running": "red_light_running_candidate",
    "yellow_light_running": "yellow_crossing",
    "no_violation": "green_crossing",
}
STATUS = {
    "red_light_running": "suspected_red_light_violation",
    "not_assessable": "not_assessable_crossing_not_observed",
    "right_turn_exempt": "right_turn_on_red_exempt",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = load_lines()
    own = load_lights()
    pd.DataFrame([dict(arm=a, stop_line=v["stop"], crosswalk_near=v["zebra_near"], crosswalk_far=v["zebra_far"],
                       lateral_min=v["lat_min"], lateral_max=v["lat_max"], normal=tuple(v["normal"]))
                  for a, v in lines.items()]).to_csv(OUT / "stop_lines_v5.csv", index=False)

    tr = pd.read_csv(REC / "Veh_smoothed_tracks.csv")
    meta = pd.read_csv(REC / "Veh_tracks_meta.csv").set_index("trackId")
    pv = pd.read_csv(V4 / "per_voertuig.csv", encoding="utf-8-sig").set_index("track_id")
    ev4 = pd.read_csv(V4 / "gebeurtenissen.csv", encoding="utf-8-sig")

    rows, events = [], []
    for tid, g in tr.groupby("track_id"):
        g = g.sort_values("timestamp_ms")
        p = pv.loc[tid]
        mv = p.movement if p.movement in ("left", "straight", "right") else heading_movement(g)
        r = classify(g, float(meta.loc[tid, "length"]), float(meta.loc[tid, "width"]),
                     p.origin if isinstance(p.origin, str) else "", mv, lines, own)
        r.update(track_id=tid, movement_used=mv)
        rows.append(r)
        if "t_stop" in r:
            et = EVENT_TYPE.get(r["signal_category"])
            if r["signal_category"] == "right_turn_exempt":
                et = "right_turn_on_red" if r["state"] == "red" else "green_crossing" if r["state"] == "green" else "right_turn_on_yellow"
            elif r["signal_category"].startswith(("stop_line_only", "red_at_stop_line")):
                et = "red_stop_line_only"
            events.append(dict(
                event_type=et, detector="signal_v5", track_id=tid, origin=r["arm"], destination=p.destination,
                movement=mv, start_ms=round(r["t_stop"] * 1000, 2), end_ms=round(r["t_stop"] * 1000, 2),
                x_m=round(r["x"], 3), y_m=round(r["y"], 3), signal_id=r["signal_id"], signal_state=r["state"],
                phase_stable=bool(r["since"] >= MARGIN_S and r["until"] >= MARGIN_S),
                gate_kind="painted_stop_line_sind_map", reference_point="box_front_corner_from_yaw",
                interpretation=r["signal_category"],
                evidence=f"enter_junction_state={r['enter_state']};waited={r['waited']};"
                         f"measured_state={r['state_measured']};benefit_of_doubt={r['benefit_of_doubt']}",
                agent_type=g.agent_type.iloc[0]))
    lab = pd.DataFrame(rows).set_index("track_id")

    # per_voertuig.csv: v4 table with the signal columns replaced
    out = pv.copy()
    cat = lab.signal_category.reindex(out.index)
    out["signal_status"] = cat.map(STATUS).fillna("crossing_observed_no_illegal_red_detected")
    out["red_violation_candidates"] = (cat == "red_light_running").astype(int)
    out["red_transition_review_count"] = (lab.benefit_of_doubt.reindex(out.index).fillna("") != "").astype(int)
    out["right_turn_on_red_count"] = ((cat == "right_turn_exempt") & (lab.state.reindex(out.index) == "red")).astype(int)
    out["signal_category"] = cat
    viol = (cat == "red_light_running") | (out.wrong_way_status == "wrong_way_detected")
    out["overall_classification"] = np.where(viol, "suspected_violation", out["overall_classification"])
    out.reset_index().to_csv(OUT / "per_voertuig.csv", index=False, encoding="utf-8-sig")

    # gebeurtenissen.csv: v4 events without its signal crossings + the v5 stop-line crossings
    keep = ev4[ev4.detector != "signal"]
    pd.concat([keep, pd.DataFrame(events)], ignore_index=True).sort_values(["track_id", "start_ms"]).to_csv(
        OUT / "gebeurtenissen.csv", index=False, encoding="utf-8-sig")

    # own_labels_per_vehicle.csv: same columns as v4 + the new ones
    own_label = np.select([cat == "red_light_running", cat == "yellow_light_running"], ["red", "yellow"], "none")
    sind = meta.Signal_Violation_Behavior.reindex(out.index).map(
        {"red-light running": "red", "yellow-light running": "yellow"}).fillna("none")
    ol = pd.DataFrame({
        "track_id": out.index, "agent_type": out.agent_type, "origin": out.origin, "destination": out.destination,
        "movement": out.movement, "own_label": own_label,
        "wrong_way": np.where(out.wrong_way_status == "wrong_way_detected", "yes", "no"),
        "right_turn_on_red": np.where(out.right_turn_on_red_count > 0, "yes", "no"),
        "uncertain": np.where(cat == "not_assessable", "yes", "no"),
        "sind_label": sind, "same_as_sind": np.where(own_label == sind, "yes", "no"),
        "signal_category": cat,
        "benefit_of_doubt": lab.benefit_of_doubt.reindex(out.index).fillna(""),
        "t_stop_line_s": lab.t_stop.reindex(out.index).round(2) if "t_stop" in lab else np.nan,
        "t_enter_s": lab.t_enter.reindex(out.index).round(2) if "t_enter" in lab else np.nan,
    })
    ol.to_csv(OUT / "own_labels_per_vehicle.csv", index=False, encoding="utf-8-sig")

    print("signal_category:")
    print(cat.value_counts().to_string())
    print()
    print("benefit of the doubt (light changed within %.2f s):" % MARGIN_S)
    print(ol[ol.benefit_of_doubt != ""].groupby(["signal_category", "benefit_of_doubt"]).size().to_string())
    print("\nown label vs SinD:")
    print(pd.crosstab(ol.own_label, ol.sind_label, margins=True))
    print("\nwritten to", OUT)


if __name__ == "__main__":
    main()
