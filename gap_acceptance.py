"""
Gap acceptance of two-wheelers who run the red light  (SinD Tianjin 8_2_1).

Question: red-light runners seem to wait for a gap in the crossing traffic. How large a gap do they need?
This is the classic critical-gap problem from capacity analysis (Raff 1950; logit models).

Method, per two-wheeler that crossed the stop line on red (v4 'red_light_running_candidate'):
  1. Its PATH = its own trajectory from the stop line through the intersection (max 10 s / 35 m).
  2. CONFLICTING PASSAGES = every other vehicle from another approach that crosses this path while moving
     (> 1 m/s, heading difference > 30 deg). For each passage at point p we know the other vehicle's time
     T and the rider's own travel time from the stop line to p, d(p). The "stop-line-equivalent" time
     T' = T - d(p) is the moment the rider would have had to leave the stop line to meet that vehicle at p.
  3. GAPS = intervals between consecutive T'. Rejected: gaps entirely inside the waiting period at the
     stop line during red. Accepted: the gap that contains the moment the rider actually left.
  4. Critical gap: Raff's method (accepted CDF = 1 - rejected CDF) and a logit P(accept | gap) = 0.5.

Outputs (outputs_gap_acceptance/): gaps.csv, riders.csv, gap_acceptance.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.optimize import minimize
from scipy.stats import norm

from its_common import (BASE, TWO_WHEEL, load_veh, load_lights, load_v4, crossings, red_start,
                        BLUE, ORANGE, GREY, INK, INK2, style)

OUT = BASE / "outputs_gap_acceptance"
PATH_MAX_S, PATH_MAX_M = 10.0, 35.0
NEAR_STOPLINE_M = 12.0
STOP_SPEED = 0.5
MIN_HEADING_DIFF = 30.0
MIN_OTHER_SPEED = 1.0
WINDOW_S = 40.0
GAP_CAP = 20.0     # an accepted gap with no vehicle after it within the window is capped here


def seg_intersections(P, Q):
    """All intersections between polyline P (n,2) and polyline Q (m,2).
    Returns (i, s, j, u): segment i of P at fraction s, segment j of Q at fraction u."""
    p0, p1 = P[:-1], P[1:]
    q0, q1 = Q[:-1], Q[1:]
    d = p1 - p0
    e = q1 - q0
    w = q0[None, :, :] - p0[:, None, :]
    den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / den
        u = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / den
    ok = (np.abs(den) > 1e-12) & (s >= 0) & (s <= 1) & (u >= 0) & (u <= 1)
    i, j = np.nonzero(ok)
    return i, s[i, j], j, u[i, j]


def rider_gaps(rid, g, others, cross_pt, t_c, t_red0, t_red1):
    g = g.sort_values("t")
    t, xy, spd = g["t"].to_numpy(), g[["x", "y"]].to_numpy(), g["speed"].to_numpy()

    # 1. decision moment: end of the last stop (speed < 0.5 m/s) near the stop line, before OR after it
    #    (most riders who stop do so past the stop line, in the crosswalk); riders who never stop decide
    #    "on the fly" when they cross the stop line.
    d_sl = np.hypot(*(xy - cross_pt).T)
    near = (t >= t_c - WINDOW_S) & (t <= t_c + 15) & (d_sl <= NEAR_STOPLINE_M)
    stopped = near & (spd < STOP_SPEED)
    if stopped.any():
        idx = np.nonzero(stopped)[0]
        brk = np.nonzero(np.diff(t[idx]) > 1.0)[0]
        first = idx[brk[-1] + 1] if len(brk) else idx[0]
        t_go, t_arr = t[idx[-1]], max(t[first], t_red0)
        waited = max(t_go - t_arr, 0.0)
        where = "before stop line" if t_go < t_c else "past stop line"
    else:
        t_go, t_arr, waited, where = t_c, t_c, 0.0, "no stop"

    # path from the decision moment onwards
    m = (t >= t_go) & (t <= t_go + PATH_MAX_S) & (np.hypot(*(xy - xy[np.searchsorted(t, t_go)]).T) <= PATH_MAX_M)
    P, tP = xy[m], t[m]
    if len(P) < 5:
        return None
    t_c = t_go          # from here on, all times are relative to the decision moment

    # 2. conflicting passages
    lo, hi = P.min(0) - 2, P.max(0) + 2
    Tp = []
    for oid, o in others:
        if oid == rid:
            continue
        ot, oxy = o["t"], o["xy"]
        mo = (ot >= min(t_arr, t_red0) - 5) & (ot <= max(t_c, t_red1) + WINDOW_S)
        if mo.sum() < 2:
            continue
        Q, tQ, vQ = oxy[mo], ot[mo], o["speed"][mo]
        if (Q.max(0) < lo).any() or (Q.min(0) > hi).any():
            continue
        i, s, j, u = seg_intersections(P, Q)
        for ii, ss, jj, uu in zip(i, s, j, u):
            dP = P[ii + 1] - P[ii]
            dQ = Q[jj + 1] - Q[jj]
            ang = np.degrees(np.arccos(np.clip(np.dot(dP, dQ) / (np.linalg.norm(dP) * np.linalg.norm(dQ) + 1e-12), -1, 1)))
            if ang < MIN_HEADING_DIFF or vQ[jj] < MIN_OTHER_SPEED:
                continue
            T_other = tQ[jj] + uu * (tQ[jj + 1] - tQ[jj])
            d_rider = (tP[ii] + ss * (tP[ii + 1] - tP[ii])) - t_c     # rider's travel time decision point -> p
            Tp.append(T_other - d_rider)
    Tp = np.sort(np.array(Tp))
    if len(Tp):   # one vehicle crossing the path in several places counts once per 0.3 s
        Tp = Tp[np.r_[True, np.diff(Tp) > 0.3]]

    # 3. gaps (in stop-line-equivalent time)
    rows = []
    for a, b in zip(Tp[:-1], Tp[1:]):
        if a >= t_arr and b <= t_c:
            rows.append(dict(track_id=rid, gap=b - a, accepted=0))
    before = Tp[Tp <= t_c]
    after = Tp[Tp > t_c]
    if len(before) and before[-1] >= t_c - WINDOW_S:
        acc = (after[0] if len(after) else t_c + GAP_CAP) - before[-1]
        rows.append(dict(track_id=rid, gap=min(acc, GAP_CAP), accepted=1))
    lag = (after[0] - t_c) if len(after) else np.nan
    # null model: the lag the rider would have had when leaving at a random moment of the same red phase
    grid = np.arange(t_red0, t_red1, 0.5)
    k = np.searchsorted(Tp, grid, side="right")
    rnd = np.where(k < len(Tp), Tp[np.clip(k, 0, len(Tp) - 1)] - grid, np.nan) if len(Tp) else np.full(len(grid), np.nan)
    rnd = rnd[~np.isnan(rnd)]
    return rows, dict(track_id=rid, waited_s=waited, stop=where, n_rejected=sum(r["accepted"] == 0 for r in rows),
                      lag_s=lag, n_passages=len(Tp),
                      rand_lag_lt2=np.mean(rnd < 2) if len(rnd) else np.nan,
                      rand_lag_med=np.median(rnd) if len(rnd) else np.nan)


def logit_fit(x, y):
    """Logistic regression y ~ a + b*x by maximum likelihood. Returns (a, b, p-value of b)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    def nll(w):
        z = w[0] + w[1] * x
        return np.sum(np.logaddexp(0, z) - y * z)
    w = minimize(nll, [0.0, 0.1], method="BFGS").x
    p = 1 / (1 + np.exp(-(w[0] + w[1] * x)))
    X = np.c_[np.ones_like(x), x]
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    z = w[1] / np.sqrt(cov[1, 1])
    return w[0], w[1], 2 * norm.sf(abs(z))


def raff(acc, rej):
    """Raff's critical gap: t where F_acc(t) = 1 - F_rej(t)."""
    acc, rej = np.sort(acc), np.sort(rej)
    F = lambda x, a: np.searchsorted(a, x, side="right") / len(a)
    f = lambda x: F(x, acc) - (1 - F(x, rej))
    xs = np.linspace(0, GAP_CAP, 2001)
    v = np.array([f(x) for x in xs])
    k = np.nonzero(v >= 0)[0][0]
    return xs[k]


def main():
    OUT.mkdir(exist_ok=True)
    veh = load_veh()
    L = load_lights()
    pv, ev = load_v4()
    cr = crossings(ev)
    origin = pv.set_index("track_id")["origin"]

    runners = cr[(cr["event_type"] == "red_light_running_candidate") & cr["agent_type"].isin(TWO_WHEEL)]
    tracks = {tid: dict(t=g["t"].to_numpy(), xy=g[["x", "y"]].to_numpy(), speed=g["speed"].to_numpy())
              for tid, g in veh.groupby("track_id")}
    by_id = dict(tuple(veh.groupby("track_id")))

    gaps, riders = [], []
    for _, r in runners.iterrows():
        rid = r["track_id"]
        others = [(oid, o) for oid, o in tracks.items() if origin.get(oid) != r["origin"]]
        t0 = red_start(L, r["signal_id"], r["t"])
        col = L[f"Traffic light {int(r['signal_id'])}"].to_numpy()
        k = np.searchsorted(L["t"].to_numpy(), r["t"], side="right")
        while k < len(L) and col[k] == 0:
            k += 1
        t1 = L["t"].to_numpy()[k] if k < len(L) else r["t"] + 30
        res = rider_gaps(rid, by_id[rid], others, np.array([r["x_m"], r["y_m"]]), r["t"], t0, t1)
        if res is None:
            continue
        rows, info = res
        info.update(agent_type=r["agent_type"], movement=r["movement"])
        gaps += rows
        riders.append(info)
    gaps = pd.DataFrame(gaps)
    riders = pd.DataFrame(riders)
    gaps = gaps.merge(riders[["track_id", "agent_type"]], on="track_id")
    gaps.to_csv(OUT / "gaps.csv", index=False)
    riders.to_csv(OUT / "riders.csv", index=False)

    acc = gaps.loc[gaps["accepted"] == 1, "gap"].to_numpy()
    rej = gaps.loc[gaps["accepted"] == 0, "gap"].to_numpy()
    print(f"red-running two-wheelers analysed: {len(riders)}")
    print(riders["stop"].value_counts().to_string())
    print("waited (s) for those who stopped:", riders.loc[riders.stop != "no stop", "waited_s"].describe().round(1).to_dict())
    print(f"gaps: {len(acc)} accepted, {len(rej)} rejected (from {gaps.loc[gaps.accepted==0,'track_id'].nunique()} riders)")
    print(f"accepted gap median {np.median(acc):.1f} s | rejected gap median {np.median(rej):.1f} s")

    tc_raff = raff(acc, rej)
    a, b, pval = logit_fit(gaps["gap"], gaps["accepted"])
    tc_logit = -a / b
    # bootstrap by rider for a CI
    rng = np.random.default_rng(1)
    ids = gaps["track_id"].unique()
    boot = []
    for _ in range(500):
        s = gaps.set_index("track_id").loc[rng.choice(ids, len(ids))].reset_index()
        if s["accepted"].nunique() < 2:
            continue
        try:
            pa, pb, _ = logit_fit(s["gap"], s["accepted"])
            boot.append(-pa / pb)
        except Exception:
            pass
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"critical gap: Raff {tc_raff:.1f} s | logit {tc_logit:.1f} s (95% CI {lo:.1f}-{hi:.1f}), slope p={pval:.2g}")
    for t in ("bicycle", "motorcycle"):
        s = gaps[gaps["agent_type"] == t]
        if s["accepted"].nunique() == 2 and (s["accepted"] == 0).sum() >= 5:
            pa, pb, _ = logit_fit(s["gap"], s["accepted"])
            print(f"  {t}: logit critical gap {-pa/pb:.1f} s  (n accepted {int(s.accepted.sum())}, rejected {int((s.accepted==0).sum())})")
    lag = riders["lag_s"].dropna()
    print(f"lag after leaving stop line (time until next conflicting vehicle reaches their path): median {lag.median():.1f} s, "
          f"< 2 s for {100*(lag<2).mean():.0f}%")
    ok = riders.dropna(subset=["lag_s", "rand_lag_lt2"])
    print(f"CHOICE TEST (n={len(ok)}): actual lag < 2 s for {100*(ok.lag_s<2).mean():.0f}% of riders; "
          f"leaving at a random moment of the same red: {100*ok.rand_lag_lt2.mean():.0f}% expected. "
          f"Median actual lag {ok.lag_s.median():.1f} s vs random {ok.rand_lag_med.median():.1f} s")
    from scipy.stats import wilcoxon
    print("  paired test actual vs random median lag: p=%.2g" % wilcoxon(ok.lag_s.clip(upper=GAP_CAP), ok.rand_lag_med).pvalue)
    pd.Series(dict(raff=tc_raff, logit=tc_logit, ci_lo=lo, ci_hi=hi, n_acc=len(acc), n_rej=len(rej),
                   n_riders=len(riders))).to_csv(OUT / "critical_gap.csv")
    plot(acc, rej, tc_raff, a, b, tc_logit, lo, hi)


def plot(acc, rej, tc_raff, a, b, tc_logit, lo, hi):
    plt.rcParams.update({"font.size": 10})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6))
    xs = np.linspace(0, GAP_CAP, 400)
    Fa = np.searchsorted(np.sort(acc), xs, side="right") / len(acc)
    Fr = np.searchsorted(np.sort(rej), xs, side="right") / len(rej)
    a1.plot(xs, Fa, color=ORANGE, lw=2, label=f"Accepted gaps (n={len(acc)}): share ≤ t")
    a1.plot(xs, 1 - Fr, color=BLUE, lw=2, label=f"Rejected gaps (n={len(rej)}): share > t")
    a1.axvline(tc_raff, color=GREY, ls="--", lw=1)
    a1.text(tc_raff + 0.3, 0.92, f"Raff critical gap\n≈ {tc_raff:.1f} s", color=INK, fontsize=10)
    a1.set_xlabel("Gap in crossing traffic (s)")
    a1.set_ylabel("Cumulative share")
    a1.set_title("Raff's method", loc="left", color=INK, fontsize=12)
    a1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
    style(a1)

    p = 1 / (1 + np.exp(-(a + b * xs)))
    a2.plot(xs, p, color=INK, lw=2, label="Logit model")
    jit = np.random.default_rng(0).uniform(-0.03, 0.03, len(acc) + len(rej))
    a2.scatter(acc, 1 + jit[:len(acc)], s=22, color=ORANGE, alpha=0.7, edgecolor="white", lw=0.5, label="Accepted gap")
    a2.scatter(rej, 0 + jit[len(acc):], s=22, color=BLUE, alpha=0.7, edgecolor="white", lw=0.5, label="Rejected gap")
    a2.axvspan(lo, hi, color=GREY, alpha=0.15, lw=0)
    a2.axvline(tc_logit, color=GREY, ls="--", lw=1)
    a2.text(tc_logit + 0.3, 0.55, f"50% point ≈ {tc_logit:.1f} s\n95% CI {lo:.1f}–{hi:.1f} s", color=INK, fontsize=10)
    a2.set_xlabel("Gap in crossing traffic (s)")
    a2.set_ylabel("Probability the gap is accepted")
    a2.set_title("Logit model", loc="left", color=INK, fontsize=12)
    a2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    style(a2)
    fig.suptitle("How large a gap do two-wheelers need to run the red light?  (SinD Tianjin 8_2_1)",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "gap_acceptance.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
