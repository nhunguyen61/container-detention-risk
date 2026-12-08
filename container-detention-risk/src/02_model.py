"""
02_model.py  -  Objective 2: score each container at departure and at arrival, compare a logistic
regression with a random forest on a time-based holdout, and benchmark against (a) free time alone
and (b) a reconstruction of Whale's countdown exception rule.

Input : containers.csv (from 01_build.py)
Output: results printed to screen, model_results.csv, scored_test.csv, rule_results.csv
Run   : python 02_model.py
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import average_precision_score, roc_auc_score

SEED = 42
c = pd.read_csv("containers.csv", parse_dates=["ETA Date", "ETD Date", "Available Wharf Date",
                                                 "Detention Start Date", "Dehire Date"])
c = c.dropna(subset=["actual_free_days", "ETD Date"]).reset_index(drop=True)

# Booked free days of 0 denote a missing entry (97% of them have no contract type) -> treat as missing
c["booked_free_days"] = c["booked_free_days"].where(c["booked_free_days"] > 0)

# ---------- Leak-free history features ----------
# Prior exceedance rate of the same customer / provider, using ONLY containers already dehired
# before the scoring moment. Smoothed towards the overall training rate (m = 20 pseudo-containers).
def history_rate(df, key, score_col, m=20):
    out = np.full(len(df), np.nan)
    prior = df["exceed"].mean()
    for _, g in df.groupby(key):
        done = g.sort_values("Dehire Date")
        t_done = done["Dehire Date"].values
        cum_exc = np.concatenate([[0], np.cumsum(done["exceed"].values)])
        idx = np.searchsorted(t_done, g[score_col].values, side="left")   # dehired strictly before
        n_prev, e_prev = idx, cum_exc[idx]
        out[g.index] = (e_prev + m * prior) / (n_prev + m)
    return out

for when, col in [("dep", "ETD Date"), ("arr", "Available Wharf Date")]:
    c[f"cust_hist_{when}"] = history_rate(c, "customer", col)
    c[f"prov_hist_{when}"] = history_rate(c, "provider", col)

c["free_gap"] = c["booked_free_days"] - c["actual_free_days"]

# ---------- Feature sets ----------
CAT_DEP = ["contract", "carrier", "origin_country", "port_grp", "provider"]
NUM_DEP = ["booked_free_days", "size40", "containers_on_job", "etd_delay_days", "Transit Time",
           "eta_month", "cust_hist_dep", "prov_hist_dep"]
CAT_ARR = CAT_DEP + ["wharf_dow"]
NUM_ARR = ["actual_free_days", "free_gap", "size40", "containers_on_job", "etd_delay_days",
           "Transit Time", "eta_month", "eta_slip_days", "wharf_lag_days", "cust_hist_arr", "prov_hist_arr"]

def prep(cat, num):
    return ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30))]), cat),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), num)])

def models(cat, num):
    return {
        "Logistic regression": Pipeline([("p", prep(cat, num)),
                                         ("m", LogisticRegression(C=1.0, max_iter=3000))]),
        "Random forest": Pipeline([("p", prep(cat, num)),
                                   ("m", RandomForestClassifier(n_estimators=500, min_samples_leaf=20,
                                                                max_features="sqrt", n_jobs=-1,
                                                                random_state=SEED))]),
    }

# ---------- Time-based split ----------
train = c[c["ETA Date"] < "2025-10-01"].copy()
test = c[c["ETA Date"] >= "2025-10-01"].copy()
print(f"Train {len(train)} ({train.exceed.sum()} exceed, {train.exceed.mean():.2%}) | "
      f"Test {len(test)} ({test.exceed.sum()} exceed, {test.exceed.mean():.2%})")

def recall_precision_at(y, p, thr):
    flag = p >= thr
    tp = (flag & (y == 1)).sum()
    return tp / max(y.sum(), 1), tp / max(flag.sum(), 1), int(flag.sum())

def thr_for_recall(y, p, target=0.80):
    s = np.sort(p[y == 1])[::-1]
    return s[int(np.ceil(target * len(s))) - 1]

rows, scored = [], test[["Job Number", "customer", "port", "provider", "contract", "actual_free_days",
                          "booked_free_days", "exceed", "overrun_days", "ETA Date", "ETD Date",
                          "Available Wharf Date", "Detention Start Date"]].copy()
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)

specs = {
    "Departure": (CAT_DEP, NUM_DEP, "ETD Date"),
    "Arrival": (CAT_ARR, NUM_ARR, "Available Wharf Date"),
}
for point, (cat, num, tcol) in specs.items():
    # Free-time-only benchmark: booked free days at departure, actual free days at arrival
    ft = ["booked_free_days"] if point == "Departure" else ["actual_free_days"]
    all_models = {"Free time only": Pipeline([("p", prep([], ft)),
                                              ("m", LogisticRegression(max_iter=3000))])}
    all_models.update(models(cat, num))
    for name, mdl in all_models.items():
        X_tr, X_te = train[cat + num], test[cat + num]
        oof = cross_val_predict(mdl, X_tr, train.exceed, cv=skf, method="predict_proba")[:, 1]
        thr = thr_for_recall(train.exceed.values, oof, 0.80)          # threshold fixed on training data
        mdl.fit(X_tr, train.exceed)
        p = mdl.predict_proba(X_te)[:, 1]
        rec, prec, nflag = recall_precision_at(test.exceed.values, p, thr)
        k = int(round(0.10 * len(test)))                                 # top-10% workload
        top = np.argsort(-p)[:k]
        rec10 = test.exceed.values[top].sum() / test.exceed.sum()
        prec10 = test.exceed.values[top].mean()
        lead = (test["Detention Start Date"] - test[tcol]).dt.days
        rows.append(dict(point=point, model=name,
                         pr_auc=average_precision_score(test.exceed, p),
                         roc_auc=roc_auc_score(test.exceed, p),
                         recall_at_thr=rec, precision_at_thr=prec, flags_at_thr=nflag,
                         recall_top10=rec10, precision_top10=prec10,
                         median_lead_days=float(lead.median())))
        scored[f"p_{point[:3].lower()}_{name.split()[0].lower()}"] = p

res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))
res.to_csv("model_results.csv", index=False)

# ---------- Whale's countdown rule, reconstructed ----------
# Rule: a container is flagged when it is still not dehired k days before its detention start date.
rule = []
for k in [3, 5, 7]:
    flag = test["Dehire Date"] > (test["Detention Start Date"] - pd.Timedelta(days=k))
    tp = (flag & (test.exceed == 1)).sum()
    rule.append(dict(k_days=k, recall=tp / test.exceed.sum(), precision=tp / flag.sum(),
                     flags=int(flag.sum()), lead_days=k))
rule = pd.DataFrame(rule)
print("\nWhale countdown rule (test period)\n", rule.round(3).to_string(index=False))
rule.to_csv("rule_results.csv", index=False)

# ---------- Cost of earliness: bootstrap CI for PR-AUC (arrival minus departure), random forest ----------
rng = np.random.default_rng(SEED)
y = test.exceed.values
pa, pd_ = scored["p_arr_random"].values, scored["p_dep_random"].values
la, ld = scored["p_arr_logistic"].values, scored["p_dep_logistic"].values
diffs, diffs_lr = [], []
for _ in range(1000):
    i = rng.integers(0, len(y), len(y))
    if y[i].sum() == 0:
        continue
    diffs.append(average_precision_score(y[i], pa[i]) - average_precision_score(y[i], pd_[i]))
    diffs_lr.append(average_precision_score(y[i], la[i]) - average_precision_score(y[i], ld[i]))
print("\nPR-AUC gain from waiting until arrival (RF): %.3f  95%% CI [%.3f, %.3f]"
      % (np.mean(diffs), *np.percentile(diffs, [2.5, 97.5])))
print("PR-AUC gain from waiting until arrival (LR): %.3f  95%% CI [%.3f, %.3f]"
      % (np.mean(diffs_lr), *np.percentile(diffs_lr, [2.5, 97.5])))

scored.to_csv("scored_test.csv", index=False)
train.to_csv("train_features.csv", index=False)
test.to_csv("test_features.csv", index=False)
