"""
Writes ONE overview file with our own labels per road user (SinD Tianjin 8_2_1):
    analysis_outputs/lanelet_audit/tianjin_core_v4/own_labels_per_vehicle.csv

Combines the two v4 outputs (via its_common.own_labels):
  - red-light running and wrong-way riding: per_voertuig.csv
  - yellow-light running: gebeurtenissen.csv (event_type == yellow_crossing); v4 does not count yellow as a violation
SinD's own label is added only for comparison.
"""
import pandas as pd

from its_common import own_labels, load_v4, RED_VIOL, YELLOW_VIOL

OUT = "analysis_outputs/lanelet_audit/tianjin_core_v4/own_labels_per_vehicle.csv"

veh, _ = load_v4()
lab = own_labels()
short = {RED_VIOL: "red", YELLOW_VIOL: "yellow"}

df = pd.DataFrame({
    "track_id": lab["track_id"],
    "agent_type": lab["agent_type"],
    "origin": veh["origin"].values,
    "destination": veh["destination"].values,
    "movement": veh["movement"].values,
    "own_label": lab["own_violation"].map(short).fillna("none"),
    "wrong_way": lab["wrong_way"].map({True: "yes", False: "no"}),
    "right_turn_on_red": veh["signal_status"].eq("right_turn_on_red_exempt").map({True: "yes", False: "no"}).values,
    "uncertain": veh["signal_status"].isin(["transition_red_review_required", "not_assessable_crossing_not_observed",
                                                "not_assessable_no_origin"]).map({True: "yes", False: "no"}).values,
    "sind_label": lab["sind_violation"].map(short).fillna("none"),
})
df["same_as_sind"] = (df["own_label"] == df["sind_label"]).map({True: "yes", False: "no"})
df.to_csv(OUT, index=False, encoding="utf-8-sig")

# Same labels in the meta format replay_tracks.py reads (--meta): trackId, class, Signal_Violation_Behavior.
# Red / yellow get a red / orange outline in the video; the other columns are ignored by the replay.
REPLAY_META = "Veh_tracks_meta_own_labels.csv"
pd.DataFrame({
    "trackId": lab["track_id"],
    "class": lab["agent_type"],
    "Signal_Violation_Behavior": lab["own_violation"],
    "wrong_way": df["wrong_way"],
    "uncertain": df["uncertain"],
}).to_csv(REPLAY_META, index=False)
print(f"Written: {REPLAY_META} (for replay_tracks.py --meta)")

print(f"Written: {OUT} ({len(df)} road users)")
print(pd.crosstab(df["own_label"], df["sind_label"], margins=True))
print(df["wrong_way"].value_counts().to_dict(), "| right turn on red:", (df["right_turn_on_red"] == "yes").sum())
