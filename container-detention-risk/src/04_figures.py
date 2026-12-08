"""
04_figures.py  -  Figures for the report (saved to figures/).
Run after 01-03:  python 04_figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import precision_recall_curve, average_precision_score

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold"})
NAVY, TEAL, GREY, ORANGE, LIGHT = "#1f3b5a", "#2a9d8f", "#9aa5b1", "#e07a1f", "#d9e2ec"

c = pd.concat([pd.read_csv("train_features.csv"), pd.read_csv("test_features.csv")], ignore_index=True)
s = pd.read_csv("scored_test_tiers.csv")
res = pd.read_csv("model_results.csv")
rule = pd.read_csv("rule_results.csv")

# ---- Figure 2: exceedance by free-time band and port (P1) ----
band = pd.cut(c.actual_free_days, [-999, 10, 14, 17, 999], labels=["≤10", "11–14", "15–17", ">17"])
ports = ["BRISBANE", "FREMANTLE", "SYDNEY", "MELBOURNE"]
tab = c[c.port_grp.isin(ports)].groupby([band, "port_grp"], observed=False).exceed.mean().unstack()[ports] * 100
fig, ax = plt.subplots(figsize=(6.4, 3.0))
w = 0.2
cols = [GREY, LIGHT, TEAL, NAVY]
for i, p in enumerate(ports):
    ax.bar(np.arange(len(tab)) + (i - 1.5) * w, tab[p], w, label=p.title(), color=cols[i], edgecolor="white")
ax.set_xticks(range(len(tab))); ax.set_xticklabels(tab.index)
ax.set_xlabel("Actual free days (detention start minus wharf availability)")
ax.set_ylabel("Containers exceeding free time (%)")
ax.axvline(1.5, color="black", lw=0.6, ls="--")
ax.text(1.45, ax.get_ylim()[1] * 0.92, "thin slack (≤14 days)", ha="right", fontsize=8)
ax.text(1.55, ax.get_ylim()[1] * 0.92, "thick slack", ha="left", fontsize=8)
ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
plt.tight_layout(); plt.savefig("figures/fig2_band_port.png", dpi=220); plt.close()

# ---- Figure 3: precision-recall curves ----
fig, ax = plt.subplots(figsize=(6.4, 3.2))
y = s.exceed.values
curves = [("p_arr_random", "Arrival – random forest", NAVY, "-"),
          ("p_arr_free", "Arrival – free time only", NAVY, ":"),
          ("p_dep_random", "Departure – random forest", ORANGE, "-"),
          ("p_dep_free", "Departure – free time only", ORANGE, ":")]
for col, lab, colr, ls in curves:
    pr, rc, _ = precision_recall_curve(y, s[col])
    ax.plot(rc, pr, color=colr, ls=ls, lw=1.6, label=f"{lab} (PR-AUC {average_precision_score(y, s[col]):.2f})")
ax.axhline(y.mean(), color=GREY, lw=0.8)
ax.text(0.99, y.mean() + 0.01, f"base rate {y.mean():.1%}", ha="right", fontsize=8, color="dimgray")
ax.set_xlabel("Recall (share of late containers flagged)"); ax.set_ylabel("Precision")
ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig("figures/fig3_pr_curves.png", dpi=220); plt.close()

# ---- Figure 4: warning lead time vs precision ----
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for _, r in rule.iterrows():
    ax.scatter(r.lead_days, r.precision * 100, color=GREY, s=50, zorder=3)
    ax.annotate(f"Countdown rule, {int(r.k_days)} days\n(recall 100%)", (r.lead_days, r.precision * 100),
                textcoords="offset points", xytext=(6, -4), fontsize=7)
for _, r in res[res.model != "Logistic regression"].iterrows():
    colr = NAVY if r.point == "Arrival" else ORANGE
    mk = "o" if r.model == "Random forest" else "s"
    ax.scatter(r.median_lead_days, r.precision_top10 * 100, color=colr, marker=mk, s=50, zorder=3)
    off = (6, -16) if (r.point == "Arrival" and r.model == "Free time only") else (6, 2)
    ax.annotate(f"{r.point} – {r.model.lower()}\n(top 10%, recall {r.recall_top10:.0%})",
                (r.median_lead_days, r.precision_top10 * 100), textcoords="offset points", xytext=off, fontsize=7)
ax.set_xlabel("Median warning lead time before detention starts (days)")
ax.set_ylabel("Precision of flags (%)"); ax.set_xlim(0, 58); ax.set_ylim(0, 55)
plt.tight_layout(); plt.savefig("figures/fig4_lead_precision.png", dpi=220); plt.close()

# ---- Figure 5: risk tiers ----
t = pd.read_csv("tiers.csv", index_col=0)
fig, ax = plt.subplots(figsize=(6.4, 2.6))
metrics = [("share_containers", "Containers"), ("share_exceed", "Late containers"), ("share_days", "Container-days over free time")]
left = np.zeros(3)
for tier, colr in [("High", NAVY), ("Medium", TEAL), ("Low", LIGHT)]:
    vals = np.array([t.loc[tier, m] for m, _ in metrics]) * 100
    ax.barh([l for _, l in metrics], vals, left=left, color=colr, label=tier, edgecolor="white")
    for i, v in enumerate(vals):
        if v > 6:
            ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if tier != "Low" else "black")
    left += vals
ax.invert_yaxis(); ax.set_xlabel("Share of test-period total (%)"); ax.set_xlim(0, 100)
ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.3))
plt.tight_layout(); plt.savefig("figures/fig5_tiers.png", dpi=220); plt.close()

# ---- Figure 1: theoretical framework ----
fig, ax = plt.subplots(figsize=(8.6, 4.4)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.2)
def box(x, y, w, h, title, body, fc, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec="none"))
    ax.text(x + 0.15, y + h - 0.2, title, fontsize=8.5, fontweight="bold", color=tc, va="top")
    ax.text(x + 0.15, y + h - (0.75 if "\n" in title else 0.5), body, fontsize=7.6, color=tc, va="top", linespacing=1.35)
box(0.1, 4.0, 9.8, 2.15, "THEORY — why exceedance happens\n(Galbraith 1974; Bode & Wagner 2015; Ansoff 1975)",
    "Slack = free days  ×  Uncertainty = transport provider, port, carrier, customer history, schedule slip\n"
    "P1: uncertainty raises exceedance most where slack is thin (≤14 days)\n"
    "Timing: weak signals at departure, stronger signals at arrival  →  score twice", NAVY)
box(0.1, 2.05, 4.8, 1.85, "METHOD — how risk is estimated",
    "Shmueli & Koppius (2011): out-of-sample prediction\nHe & Garcia (2009): recall, PR-AUC under 5% events\n"
    "Baryannis et al. (2019): logistic vs random forest\nP2: model beats free time and countdown rule", TEAL)
box(5.1, 2.05, 4.8, 1.85, "PROCESS — how risk is acted on",
    "Fan & Stevenson (2018); ISO 31000:2018\nIdentify → Assess → Treat → Monitor\n"
    "Likelihood × impact (days) → High / Medium / Low tiers\nP3: graduated treatments by tier and time point", "#4a6b8a")
box(0.1, 0.0, 9.8, 1.85, "WHALE CONTEXT — objectives and outputs", "Obj 1 drivers within free-time bands  →  Obj 2 departure and arrival scores  →\n"
    "Obj 3 risk tiers (dashboard)  →  Obj 4 treatments, KPIs, retraining\n"
    "Constraints: SME resources, no tariff data, 27% missing contract type,\ncharges passed to customers (retention risk)",
    LIGHT, "black")
for x in [2.5, 7.5]:
    ax.annotate("", xy=(x, 3.95), xytext=(x, 4.1), arrowprops=dict(arrowstyle="-|>", color="black"))
    ax.annotate("", xy=(x, 1.85), xytext=(x, 2.05), arrowprops=dict(arrowstyle="-|>", color="black"))
plt.savefig("figures/fig1_framework.png", dpi=220, bbox_inches="tight"); plt.close()
print("figures written")
