"""Step 2b — matched reassignment check (same category and priority).

FINDINGS.md flags a key question: is reassignment a cause of long elapsed time,
or just a symptom of harder categories and priorities?

This script compares reassigned vs never-reassigned incidents *within* identical
(category, priority) pairs — and repeats the check at the stricter
(category, subcategory, priority) level — plus a dose-response breakdown by
reassignment count (0, 1, 2, 3+ hops).

Produces:
  data/reassignment_matched.csv
  data/reassignment_check_metrics.json
  charts/reassignment_matched.png
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
inc = pd.read_csv(BASE / "data" / "incidents.csv", parse_dates=["opened_at", "resolved_at", "closed_at"])
os.makedirs(BASE / "data", exist_ok=True)
os.makedirs(BASE / "charts", exist_ok=True)

# Same resolved effort universe as 02_economics.py
eff = inc[inc["resolution_h"].notna() & (inc["resolution_h"] >= 0)].copy()
eff["reassigned"] = eff["reassignment_count"].fillna(0) > 0
eff["reassignment_count"] = eff["reassignment_count"].fillna(0).astype(int)
eff["made_sla_bool"] = eff["made_sla"].astype(str).str.lower() == "true"


def matched_table(df: pd.DataFrame, keys: list[str], min_per_side: int) -> pd.DataFrame:
    rows = []
    for grp_vals, sub in df.groupby(keys, dropna=False):
        if not isinstance(grp_vals, tuple):
            grp_vals = (grp_vals,)
        no_r = sub[~sub["reassigned"]]
        yes_r = sub[sub["reassigned"]]
        if len(no_r) < min_per_side or len(yes_r) < min_per_side:
            continue
        med_no = float(no_r["resolution_h"].median())
        med_yes = float(yes_r["resolution_h"].median())
        sla_no = float(no_r["made_sla_bool"].mean() * 100)
        sla_yes = float(yes_r["made_sla_bool"].mean() * 100)
        row = {k: v for k, v in zip(keys, grp_vals)}
        row.update({
            "total_tickets": int(len(sub)),
            "n_not_reassigned": int(len(no_r)),
            "n_reassigned": int(len(yes_r)),
            "reassigned_pct": round(len(yes_r) / len(sub) * 100, 1),
            "median_h_not_reassigned": round(med_no, 2),
            "median_h_reassigned": round(med_yes, 2),
            "median_diff_h": round(med_yes - med_no, 2),
            "sla_not_reassigned_pct": round(sla_no, 1),
            "sla_reassigned_pct": round(sla_yes, 1),
            "sla_drop_pp": round(sla_no - sla_yes, 1),
        })
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("total_tickets", ascending=False).reset_index(drop=True)
    return out


cat_pri = matched_table(eff, ["category", "priority"], min_per_side=20)
sub_pri = matched_table(eff, ["category", "subcategory", "priority"], min_per_side=15)

cat_pri.to_csv(BASE / "data" / "reassignment_matched.csv", index=False)

# Dose-response by reassignment count (0, 1, 2, 3+)
eff["hops"] = pd.cut(
    eff["reassignment_count"],
    bins=[-1, 0, 1, 2, 999],
    labels=["0", "1", "2", "3+"],
)
dose = []
for hop_label in ["0", "1", "2", "3+"]:
    sub = eff[eff["hops"] == hop_label]
    dose.append({
        "reassignments": hop_label,
        "tickets": int(len(sub)),
        "share_of_tickets_pct": round(len(sub) / len(eff) * 100, 1),
        "share_of_effort_pct": round(sub["resolution_h"].sum() / eff["resolution_h"].sum() * 100, 1),
        "median_h": round(float(sub["resolution_h"].median()), 2),
        "sla_met_pct": round(float(sub["made_sla_bool"].mean() * 100), 1),
    })

# Weighted summary across matched (category, priority) strata
w = cat_pri["total_tickets"]
metrics = {
    "resolved_incidents": int(len(eff)),
    "category_priority_strata": {
        "min_per_side": 20,
        "matched_strata": int(len(cat_pri)),
        "covered_tickets": int(cat_pri["total_tickets"].sum()),
        "covered_share_pct": round(cat_pri["total_tickets"].sum() / len(eff) * 100, 1),
        "strata_reassigned_slower": int((cat_pri["median_diff_h"] > 0).sum()),
        "strata_sla_lower_when_reassigned": int((cat_pri["sla_drop_pp"] > 0).sum()),
        "weighted_median_h_not_reassigned": round(float(np.average(cat_pri["median_h_not_reassigned"], weights=w)), 2),
        "weighted_median_h_reassigned": round(float(np.average(cat_pri["median_h_reassigned"], weights=w)), 2),
        "weighted_median_diff_h": round(float(np.average(cat_pri["median_diff_h"], weights=w)), 2),
        "weighted_sla_not_reassigned_pct": round(float(np.average(cat_pri["sla_not_reassigned_pct"], weights=w)), 1),
        "weighted_sla_reassigned_pct": round(float(np.average(cat_pri["sla_reassigned_pct"], weights=w)), 1),
        "weighted_sla_drop_pp": round(float(np.average(cat_pri["sla_drop_pp"], weights=w)), 1),
    },
    "subcategory_priority_strata": {
        "min_per_side": 15,
        "matched_strata": int(len(sub_pri)),
        "covered_tickets": int(sub_pri["total_tickets"].sum()),
        "covered_share_pct": round(sub_pri["total_tickets"].sum() / len(eff) * 100, 1),
        "strata_reassigned_slower": int((sub_pri["median_diff_h"] > 0).sum()),
        "strata_sla_lower_when_reassigned": int((sub_pri["sla_drop_pp"] > 0).sum()),
        "weighted_median_h_not_reassigned": round(float(np.average(sub_pri["median_h_not_reassigned"], weights=sub_pri["total_tickets"])), 2),
        "weighted_median_h_reassigned": round(float(np.average(sub_pri["median_h_reassigned"], weights=sub_pri["total_tickets"])), 2),
        "weighted_sla_drop_pp": round(float(np.average(sub_pri["sla_drop_pp"], weights=sub_pri["total_tickets"])), 1),
    },
    "dose_response": dose,
}

with open(BASE / "data" / "reassignment_check_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))

# Chart: two-panel figure — (left) top 10 matched (category, priority) median hours,
# (right) dose-response by reassignment count (median hours + SLA met %)
top10 = cat_pri.head(10).iloc[::-1].copy()
top10["label"] = top10["category"] + " (" + top10["priority"].str.replace(r"^\d+\s*-\s*", "", regex=True) + ")"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.35, 1]})

# Left panel: paired horizontal bars
y = np.arange(len(top10))
h = 0.36
ax1.barh(y - h / 2, top10["median_h_not_reassigned"], height=h, color="#2ca05a", label="Never reassigned")
ax1.barh(y + h / 2, top10["median_h_reassigned"], height=h, color="#c0392b", label="Reassigned (1+)")
for i, (_, r) in enumerate(top10.iterrows()):
    ax1.text(r["median_h_reassigned"] + 2, i + h / 2, f"{r['median_h_reassigned']:.0f} h", va="center", fontsize=8.5)
    ax1.text(r["median_h_not_reassigned"] + 2, i - h / 2, f"{r['median_h_not_reassigned']:.1f} h", va="center", fontsize=8.5)

ax1.set_yticks(y)
ax1.set_yticklabels(top10["label"], fontsize=9)
ax1.set_xlabel("Median elapsed hours (same category & priority)")
ax1.set_title("Top 10 matched pairs: reassigned vs not", fontsize=11)
ax1.set_xlim(0, top10["median_h_reassigned"].max() * 1.18)
ax1.legend(loc="lower right", frameon=True)
ax1.grid(axis="x", linestyle="--", alpha=0.35)

# Right panel: dose-response
hop_labels = [d["reassignments"] for d in dose]
hop_meds = [d["median_h"] for d in dose]
hop_slas = [d["sla_met_pct"] for d in dose]
colors = ["#2ca05a", "#f39c12", "#e67e22", "#c0392b"]

bars = ax2.bar(hop_labels, hop_meds, color=colors, width=0.55)
for bar, med, sla in zip(bars, hop_meds, hop_slas):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        med + 3,
        f"{med:.0f} h\n({sla:.0f}% SLA)",
        ha="center",
        va="bottom",
        fontsize=8.5,
    )

ax2.set_xlabel("Number of reassignments")
ax2.set_ylabel("Median elapsed hours")
ax2.set_title("Each extra hand-off adds time and drops SLA", fontsize=11)
ax2.set_ylim(0, max(hop_meds) * 1.24)
ax2.grid(axis="y", linestyle="--", alpha=0.35)

fig.suptitle("Matched reassignment check (UCI 498, 24,918 incidents)", fontsize=12.5, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(BASE / "charts" / "reassignment_matched.png", dpi=150)
plt.close(fig)
print("Saved charts/reassignment_matched.png")
