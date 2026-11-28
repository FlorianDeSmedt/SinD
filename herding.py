"""
Herding: do waiting two-wheelers go on red right after someone else from their approach did?  (SinD 8_2_1)

Literature on red-light running in China reports a conformity effect (riders follow others across).
Test (a rate ratio, so the time spent in each situation is accounted for):
  * Riders AT RISK: two-wheelers standing still (< 0.5 m/s) within 12 m of their stop line, during red.
  * LEADER WINDOW: the W seconds after another road user from the SAME approach went on red
    (left the stop line, or left their stop past it, while the light was red).
  * Departure rate inside leader windows vs outside = departures / waiting time in each situation.
    Under "no herding" the rates are equal; tested with an exact binomial test conditional on the total.

Outputs (outputs_herding/): waiting_frames.csv, departures.csv, herding.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest

from its_common import (BASE, TWO_WHEEL, load_veh, load_lights, load_v4, crossings, light_state,
                        BLUE, ORANGE, GREY, INK, INK2, style)

OUT = BASE / "outputs_herding"
NEAR_M, STOP_SPEED, LOOKBACK = 12.0, 0.5, 40.0
WINDOWS = (2.0, 3.0, 5.0)
MAIN_W = 3.0


def go_time(g, cross_pt, t_c):
    """Moment the vehicle sets off for the last time near its stop line (t_c if it never stopped)."""
    t, xy, spd = g["t"].to_numpy(), g[["x", "y"]].to_numpy(), g["speed"].to_numpy()
    near = (t >= t_c - LOOKBACK) & (t <= t_c + 15) & (np.hypot(*(xy - cross_pt).T) <= NEAR_M)
    st = near & (spd < STOP_SPEED)
    return (t[np.nonzero(st)[0][-1]], True) if st.any() else (t_c, False)


def main():
    OUT.mkdir(exist_ok=True)
    veh, L = load_veh(), load_lights()
    pv, ev = load_v4()
    cr = crossings(ev)
    cr = cr[cr["movement"] != "right"]                      # right turn on red is allowed: not a 'red decision'
    by_id = dict(tuple(veh.groupby("track_id")))

    # leaders: every red-light runner (any vehicle type) and the moment it set off on red
    lead = []
    for _, r in cr[cr["event_type"] == "red_light_running_candidate"].iterrows():
        tg, _ = go_time(by_id[r["track_id"]], np.array([r["x_m"], r["y_m"]]), r["t"])
        if light_state(L, r["signal_id"], tg)[0] == 0:
            lead.append(dict(track_id=r["track_id"], origin=r["origin"], t_go=tg, agent_type=r["agent_type"]))
    lead = pd.DataFrame(lead)

    # riders at risk: waiting two-wheelers, frame by frame, during red, until they leave
    frames, deps = [], []
    for _, r in cr[cr["agent_type"].isin(TWO_WHEEL)].iterrows():
        g = by_id[r["track_id"]]
        cp = np.array([r["x_m"], r["y_m"]])
        tg, stopped = go_time(g, cp, r["t"])
        if not stopped:
            continue
        t, xy, spd = g["t"].to_numpy(), g[["x", "y"]].to_numpy(), g["speed"].to_numpy()
        w = (t >= r["t"] - LOOKBACK) & (t <= tg) & (np.hypot(*(xy - cp).T) <= NEAR_M) & (spd < STOP_SPEED)
        w &= light_state(L, r["signal_id"], t) == 0
        if not w.any():
            continue
        tw = t[w]
        others = lead[(lead["origin"] == r["origin"]) & (lead["track_id"] != r["track_id"])]["t_go"].to_numpy()
        f = pd.DataFrame(dict(track_id=r["track_id"], t=tw))
        for W in WINDOWS:
            f[f"in_{W:g}"] = [(((ti - others) > 0.2) & ((ti - others) <= W)).any() for ti in tw]
        frames.append(f)
        red_dep = (r["event_type"] == "red_light_running_candidate") and light_state(L, r["signal_id"], tg)[0] == 0
        if red_dep:
            d = dict(track_id=r["track_id"], agent_type=r["agent_type"], t_go=tg)
            for W in WINDOWS:
                d[f"in_{W:g}"] = (((tg - others) > 0.2) & ((tg - others) <= W)).any()
            deps.append(d)
    frames = pd.concat(frames, ignore_index=True)
    deps = pd.DataFrame(deps)
    frames.to_csv(OUT / "waiting_frames.csv", index=False)
    deps.to_csv(OUT / "departures.csv", index=False)

    dt = 0.1001
    print(f"waiting two-wheelers during red: {frames.track_id.nunique()}  ({len(frames)*dt:.0f} s of waiting)")
    print(f"of whom left on red: {len(deps)}")
    res = []
    for W in WINDOWS:
        E_in = frames[f"in_{W:g}"].sum() * dt
        E_out = (~frames[f"in_{W:g}"]).sum() * dt
        d_in = int(deps[f"in_{W:g}"].sum())
        d_out = len(deps) - d_in
        rr = (d_in / E_in) / (d_out / E_out) if d_out and E_in else np.nan
        p = binomtest(d_in, len(deps), E_in / (E_in + E_out), alternative="greater").pvalue
        res.append(dict(window_s=W, wait_in_s=E_in, wait_out_s=E_out, dep_in=d_in, dep_out=d_out,
                        rate_in_per_min=60 * d_in / E_in, rate_out_per_min=60 * d_out / E_out,
                        rate_ratio=rr, p_value=p, share_time_in=E_in / (E_in + E_out), share_dep_in=d_in / len(deps)))
    res = pd.DataFrame(res)
    res.to_csv(OUT / "herding_summary.csv", index=False)
    print(res.round(3).to_string(index=False))
    plot(res)


def plot(res):
    r = res[res["window_s"] == MAIN_W].iloc[0]
    plt.rcParams.update({"font.size": 10})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1, 1.1]})
    a1.bar([0, 1], [r["rate_out_per_min"], r["rate_in_per_min"]], color=[BLUE, ORANGE], width=0.6,
           edgecolor="white", linewidth=2)
    for x, v, n in ((0, r["rate_out_per_min"], f"{int(r['dep_out'])} departures in {r['wait_out_s']:.0f} s"),
                    (1, r["rate_in_per_min"], f"{int(r['dep_in'])} departures in {r['wait_in_s']:.0f} s")):
        a1.text(x, v * 1.02, f"{v:.1f} / min\n{n}", ha="center", va="bottom", color=INK, fontsize=10)
    a1.set_xticks([0, 1], ["No one from my approach\njust went on red",
                           f"Someone from my approach went\non red in the last {MAIN_W:g} s"], color=INK)
    a1.set_ylabel("Departures on red per minute of waiting")
    a1.set_ylim(0, r["rate_in_per_min"] * 1.35)
    a1.set_title(f"{r['rate_ratio']:.1f}× more departures right after a leader (p = {r['p_value']:.2g}; only {int(r['dep_in'] + r['dep_out'])} departures)",
                 loc="left", color=INK, fontsize=12)
    style(a1)

    x = np.arange(len(res))
    a2.bar(x - 0.18, 100 * res["share_time_in"], width=0.34, color=BLUE, edgecolor="white", linewidth=2,
           label="% of waiting time inside a leader window")
    a2.bar(x + 0.18, 100 * res["share_dep_in"], width=0.34, color=ORANGE, edgecolor="white", linewidth=2,
           label="% of red departures inside a leader window")
    for i, rr in res.iterrows():
        a2.text(i + 0.18, 100 * rr["share_dep_in"] + 1, f"×{rr['rate_ratio']:.1f}", ha="center", color=INK, fontsize=10)
    a2.set_xticks(x, [f"{w:g} s window" for w in res["window_s"]], color=INK)
    a2.set_ylabel("%")
    a2.set_title("Robust to the window length", loc="left", color=INK, fontsize=12)
    a2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    style(a2)
    fig.suptitle("Herding: do two-wheelers follow someone else across on red?  (SinD Tianjin 8_2_1)",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "herding.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
