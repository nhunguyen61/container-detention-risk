# Seeing Detention Coming: A Two-Stage Early-Warning Score for Container Detention Risk

Predicting which import containers will be returned late, **weeks before** detention charges start, using only a freight forwarder's own operational records.

> Master of Business Analytics capstone (MBAS906, University of Wollongong, 2026), completed with an Australian freight forwarder as industry partner.

![Precision-recall curves](figures/fig3_pr_curves.png)

---

## The business problem

When an imported container is not returned empty within its **free time**, the shipping line charges **detention** for every extra day. Across **11,221 containers** (Jan 2025 – Jan 2026):

- **5.3%** exceeded free time, adding up to **4,991 container-days** of detention
- One customer account held **22%** of containers but **41%** of late returns
- The forwarder's existing exception report flagged containers only **3–7 days** before charges began, often too late to act

The data was there. The warning just arrived too late.

## Research question

> To what extent can the forwarder predict, **at vessel departure** and again **at arrival**, which containers will exceed their free time, and how much accuracy does the earlier warning cost?

## Approach

| Step | What I did |
|---|---|
| Data preparation | Linked booking and container extracts; rebuilt the true free-time clock (`detention start − wharf availability`); found that booked free time matched the real clock in only 44% of cases |
| Confounding check | Mantel–Haenszel odds ratio showed the apparent contract-type effect (OR 4.74) was mostly free time in disguise (adjusted OR **1.12**) |
| Theory test | Logistic regression with slack × uncertainty interactions (information processing theory) |
| Two scoring points | **Departure** model (booking information only) and **arrival** model (adds the actual clock, arrival slip, wharf timing) |
| Models | Logistic regression vs random forest, trained on Jan–Sep 2025, tested on Oct 2025 – Jan 2026 (time-based holdout) |
| Leakage control | Excluded everything recorded after the moment to act (gate-out, delivery, dehire); customer/provider history computed only from containers already returned |
| Evaluation | Precision-recall AUC (only ~6% of containers are late), benchmarked against **free time alone** and the forwarder's **countdown rule** |
| Prioritisation | Risk tiers = predicted probability × expected overrun days |

## Key results (holdout period: 3,578 containers, 234 late)

| Scoring point | Model | PR-AUC | ROC-AUC | Median warning |
|---|---|---|---|---|
| Departure | Free time only | 0.140 | 0.734 | 44 days |
| Departure | Random forest | **0.214** | 0.779 | 44 days |
| Arrival | Free time only | 0.231 | 0.772 | 18 days |
| Arrival | Random forest | **0.338** | 0.804 | 18 days |
| — | Random baseline | 0.065 | 0.500 | — |

- **Cost of earliness:** scoring at departure lowers PR-AUC by 0.125 (95% bootstrap CI 0.090–0.162) but gives **26 more days** of warning.
- **Risk tiers:** a High tier of just **5% of containers** contained **36% of late containers** and **62% of overrun days**.
- **Countdown rule:** catches every late container, but only 3–7 days ahead. Re-ranking its 7-day flags with the model puts 53% of all late containers in the top 30%.
- **Strongest signals:** actual free days, then the transport provider's track record.

![Risk tiers](figures/fig5_tiers.png)

## Recommendations to the business

1. **Tiered, two-stage process:** score at departure to *plan* (transport capacity, free-time extensions by account) and at arrival to *act* (same-day action on High-tier containers).
2. **Data and governance:** make free time and contract type mandatory at booking, build a provider scorecard, monitor High-tier precision monthly and retrain quarterly.

## Repository structure

```
container-detention-risk/
├── src/
│   ├── 01_build.py           # cohort, outcome and derived features
│   ├── 02_model.py           # departure/arrival models, benchmarks, bootstrap
│   ├── 03_explain_tiers.py   # contract-type adjustment, P1 test, importance, robustness, tiers
│   └── 04_figures.py         # report figures
├── figures/                  # output charts
├── data/                     # (empty, data is confidential, see data/README.md)
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
cd src
python 01_build.py ../data/your_dataset.xlsx
python 02_model.py
python 03_explain_tiers.py
python 04_figures.py
```

Random seed is fixed (42), so results are reproducible.

## Limitations

- Only returned containers are observed (right-censoring in the final month)
- No tariff data, so impact is in container-days, not dollars
- The base rate drifted from 3% to 7% across 2025, so the model needs recalibration
- One firm, 13 months; the study predicts risk but does not test whether interventions prevent overruns

## Tools

Python (pandas, scikit-learn, SciPy, matplotlib) · Power BI (dashboard prototype)

## Note on data

The partner's data was provided under a confidentiality agreement and is **not included**. Customer and provider identifiers were desensitised by the partner.

---

**Author:** Nguyen Thi Chau Nhu (Julie), Master of Business Analytics, University of Wollongong
