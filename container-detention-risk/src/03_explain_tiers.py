"""
03_explain_tiers.py  -  Proposition test (P1), drivers, robustness checks and risk tiers (Objective 3).

Input : containers.csv, train_features.csv, test_features.csv, scored_test.csv (from 01 and 02)
Output: printed tables, tiers.csv, importance.csv, figures/*.png
Run   : python 03_explain_tiers.py
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

exec(open("02_model.py").read().split("# ---------- Time-based split ----------")[0])  # reuse features
os.makedirs("figures", exist_ok=True)

# ---------- Unpenalised logit with standard errors (no statsmodels needed) ----------
from sklearn.linear_model import LogisticRegression as _LR
class Logit:
    def __init__(self, X, y):
        X = X.astype(float); self.cols = list(X.columns)
        m = _LR(penalty=None, max_iter=5000, tol=1e-10).fit(X.values, y.values)
        self.params = pd.Series(np.r_[m.intercept_, m.coef_.ravel()], index=["const"] + self.cols)
        A = np.c_[np.ones(len(X)), X.values]; p = m.predict_proba(X.values)[:, 1]
        cov = np.linalg.pinv(A.T @ (A * (p * (1 - p))[:, None]))
        self.bse = pd.Series(np.sqrt(np.diag(cov)), index=self.params.index)
        yv = y.values; self.llf = np.sum(yv * np.log(p) + (1 - yv) * np.log(1 - p))
        self.k = A.shape[1]
        z = self.params / self.bse; self.pvalues = 2 * stats.norm.sf(np.abs(z))
    def table(self):
        return pd.DataFrame({"OR": np.exp(self.params), "lo": np.exp(self.params - 1.96 * self.bse),
                             "hi": np.exp(self.params + 1.96 * self.bse), "p": self.pvalues})
def dummies(df, col, ref):
    d = pd.get_dummies(df[col], prefix=col, dtype=float)
    return d.drop(columns=f"{col}_{ref}")

pd.set_option("display.width", 200)

# ---------- 1. Contract type: raw vs adjusted (Mantel-Haenszel over actual free days x port) ----------
d = c[c.contract.isin(["NAC", "FAK"])]
t = pd.crosstab(d.contract, d.exceed)
raw_or = (t.loc["FAK", 1] * t.loc["NAC", 0]) / (t.loc["FAK", 0] * t.loc["NAC", 1])
num = den = 0.0
for _, g in d.groupby(["actual_free_days", "port"]):
    n = len(g)
    a = ((g.contract == "FAK") & (g.exceed == 1)).sum(); b = ((g.contract == "FAK") & (g.exceed == 0)).sum()
    cc = ((g.contract == "NAC") & (g.exceed == 1)).sum(); dd = ((g.contract == "NAC") & (g.exceed == 0)).sum()
    num += a * dd / n; den += b * cc / n
print(f"Contract type FAK vs NAC: raw OR {raw_or:.2f}, MH-adjusted OR {num/den:.2f}")

# ---------- 2. P1: does uncertainty matter more where slack is thin? ----------
c["thin_slack"] = (c.actual_free_days <= 14).astype(int)
c["prov_risk"] = c["prov_hist_arr"] * 100          # per percentage point of provider's prior rate
P = dummies(c, "port_grp", "BRISBANE")
X0 = pd.concat([c[["actual_free_days", "prov_risk"]], P], axis=1)
inter = pd.concat([c[["thin_slack"]], P.mul(c.thin_slack, axis=0).add_suffix("_x_thin"),
                   (c.prov_risk * c.thin_slack).rename("prov_risk_x_thin")], axis=1)
m0 = Logit(X0, c.exceed); m1 = Logit(pd.concat([X0, inter], axis=1), c.exceed)
lr = 2 * (m1.llf - m0.llf); dfree = m1.k - m0.k
print(f"P1 likelihood-ratio test (slack x uncertainty interactions): chi2={lr:.1f}, df={dfree:.0f}, "
      f"p={stats.chi2.sf(lr, dfree):.4f}")
print(m1.table().round(3).tail(7).to_string())
for band, g in c.groupby("thin_slack"):
    mb = Logit(pd.concat([g[["actual_free_days", "prov_risk"]], dummies(g, "port_grp", "BRISBANE")], axis=1), g.exceed)
    t = mb.table().loc["prov_risk"]
    print(f"  thin_slack={band}: OR per +1pp provider prior rate = {t.OR:.3f} (95% CI {t.lo:.3f}-{t.hi:.3f}, p={t.p:.4f})")
    print(mb.table().round(3).filter(like="port", axis=0).to_string())
# spread of exceedance across ports/providers within each band
for band, g in c.groupby("thin_slack"):
    pr = g.groupby("port_grp").exceed.mean(); pv = g.groupby("provider").filter(lambda x: len(x) >= 100).groupby("provider").exceed.mean()
    print(f"  band thin={band}: port range {pr.min():.3f}-{pr.max():.3f}, provider range {pv.min():.3f}-{pv.max():.3f}")

# ---------- 3. Drivers: permutation importance of the arrival random forest (test set, PR-AUC) ----------
train = c[c["ETA Date"] < "2025-10-01"].copy(); test = c[c["ETA Date"] >= "2025-10-01"].copy()
imp_rows = []
for point, (cat, num) in {"Departure": (CAT_DEP, NUM_DEP), "Arrival": (CAT_ARR, NUM_ARR)}.items():
    rf = models(cat, num)["Random forest"].fit(train[cat + num], train.exceed)
    pi = permutation_importance(rf, test[cat + num], test.exceed, scoring="average_precision",
                                n_repeats=20, random_state=SEED, n_jobs=-1)
    for f, mu, sd in zip(cat + num, pi.importances_mean, pi.importances_std):
        imp_rows.append(dict(point=point, feature=f, drop_in_pr_auc=mu, sd=sd))
imp = pd.DataFrame(imp_rows).sort_values(["point", "drop_in_pr_auc"], ascending=[True, False])
print(imp.groupby("point").head(6).round(4).to_string(index=False))
imp.to_csv("importance.csv", index=False)

# Logistic regression odds ratios at arrival (interpretable reference model)
cc_ = c.assign(free_gap_f=c.free_gap.fillna(0), cust_risk=c.cust_hist_arr * 100,
               eta_slip_days_f=c.eta_slip_days.fillna(0), booked_missing=c.booked_free_days.isna().astype(int))
Xl = pd.concat([cc_[["actual_free_days", "free_gap_f", "booked_missing", "prov_risk", "cust_risk",
                     "eta_slip_days_f", "size40"]], dummies(cc_, "port_grp", "BRISBANE")], axis=1)
orr = Logit(Xl, cc_.exceed).table().round(3)
print(orr.to_string())
orr.to_csv("logit_odds_ratios.csv")

# ---------- 4. Robustness ----------
def quick_rf_prauc(tr, te, cat, num):
    m = models(cat, num)["Random forest"].fit(tr[cat + num], tr.exceed)
    return average_precision_score(te.exceed, m.predict_proba(te[cat + num])[:, 1]), te.exceed.mean()
top_cust = c.customer.value_counts().index[0]
print("Largest account:", f"{(c.customer==top_cust).mean():.1%} of containers,",
      f"{c[c.customer==top_cust].exceed.sum()/c.exceed.sum():.1%} of exceedances")
for label, tr, te in [("Excluding largest account", train[train.customer != top_cust], test[test.customer != top_cust]),
                      ("Known contract type only", train[train.contract != "Unknown"], test[test.contract != "Unknown"])]:
    for point, (cat, num) in {"Departure": (CAT_DEP, NUM_DEP), "Arrival": (CAT_ARR, NUM_ARR)}.items():
        pr, base = quick_rf_prauc(tr, te, cat, num)
        print(f"  {label:28s} {point:9s} PR-AUC {pr:.3f} (base rate {base:.3f}, lift {pr/base:.1f}x)")
cat_np = [x for x in CAT_DEP if x != "provider"]; num_np = [x for x in NUM_DEP if x != "prov_hist_dep"]
pr, base = quick_rf_prauc(train, test, cat_np, num_np)
print(f"  Departure without transport provider: PR-AUC {pr:.3f}")
# Clock sensitivity: free days counted from vessel ETA instead of wharf availability
c2 = c.copy(); c2["actual_free_days"] = (c2["Detention Start Date"] - c2["ETA Date"]).dt.days
pr, base = quick_rf_prauc(c2[c2["ETA Date"] < "2025-10-01"], c2[c2["ETA Date"] >= "2025-10-01"], CAT_ARR, NUM_ARR)
print(f"  Arrival with ETA-based clock: PR-AUC {pr:.3f}")

# ---------- 5. Risk tiers (Objective 3) on the test period ----------
s = pd.read_csv("scored_test.csv")
# expected overrun days given exceedance, by actual free-time band, estimated on TRAINING data only
band = lambda x: pd.cut(x, [-999, 10, 14, 999], labels=["<=10", "11-14", ">14"])
cond = train[train.exceed == 1].groupby(band(train[train.exceed == 1].actual_free_days), observed=False).overrun_days.mean()
s["exp_overrun"] = s["p_arr_random"] * band(s.actual_free_days).map(cond).astype(float)
q = s["exp_overrun"].rank(pct=True)
s["tier"] = np.select([q > 0.95, q > 0.80], ["High", "Medium"], "Low")
tiers = s.groupby("tier").agg(containers=("exceed", "size"), exceed=("exceed", "sum"),
                              rate=("exceed", "mean"), overrun_days=("overrun_days", "sum")).reindex(["High", "Medium", "Low"])
tiers["share_containers"] = tiers.containers / tiers.containers.sum()
tiers["share_exceed"] = tiers.exceed / tiers.exceed.sum()
tiers["share_days"] = tiers.overrun_days / tiers.overrun_days.sum()
print("\nRisk tiers (arrival RF x expected overrun), test period\n", tiers.round(3).to_string())
tiers.to_csv("tiers.csv")
s.to_csv("scored_test_tiers.csv", index=False)
# departure tiers for comparison
qd = s["p_dep_random"].rank(pct=True)
s["tier_dep"] = np.select([qd > 0.95, qd > 0.80], ["High", "Medium"], "Low")
td = s.groupby("tier_dep").agg(containers=("exceed", "size"), exceed=("exceed", "sum"), rate=("exceed", "mean"),
                               overrun_days=("overrun_days", "sum")).reindex(["High", "Medium", "Low"])
td["share_exceed"] = td.exceed / td.exceed.sum(); td["share_days"] = td.overrun_days / td.overrun_days.sum()
print("Departure tiers\n", td.round(3).to_string())
td.to_csv("tiers_departure.csv")
print("\nTier mix of largest account (arrival):", s[s.customer == top_cust].tier.value_counts(normalize=True).round(3).to_dict())
