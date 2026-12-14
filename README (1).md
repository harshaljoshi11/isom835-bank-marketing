# Who Should the Bank Call First? Predicting Term-Deposit Subscribers

**Harshal Joshi** · ISOM 835 Predictive Analytics and Machine Learning · Suffolk University, Sawyer Business School · Fall 2026

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/harshaljoshi11/isom835-bank-marketing/blob/main/Harshal_notebook.ipynb)

## Summary

A bank's phone campaigns for term deposits succeed on only about 1 call in 9. This project builds a leak-proof model that scores every client **before** a campaign by their chance of opening a term deposit, then turns those scores into a call list with a dollar value attached.

On 9,043 held-out clients, a tuned gradient-boosting model ranks subscribers **3.7 times better than chance** (PR-AUC 0.428 vs 0.117). **47.8% of its top 10% subscribe, compared with 11.7% for a random list.** Under the stated assumptions ($100 per new deposit, $5 per call), calling only clients with at least a 5% chance of saying yes earns **$65,635 vs $60,585 for calling everyone, with 39% fewer calls**, while still reaching 88% of subscribers.

## Objectives

1. Frame a real decision: the campaign manager chooses whom to call, and in what order, within a call budget.
2. Build a leak-proof pipeline and beat the naive baseline on held-out data.
3. Validate the model the way it would be used: on future campaigns, not just on a random split.
4. Turn the scores into a decision rule with profit under stated assumptions.
5. Explain the model and show where it fails (SHAP, calibration, error rates by slice, model card).

## Dataset

- **Source:** [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), loaded from OpenML (ID 1461) with `fetch_openml`. No download or login is needed.
- **Rows:** 45,211 calls from a Portuguese bank's phone campaigns, May 2008 – November 2010.
- **Target:** whether the client subscribed to a term deposit (11.7% yes).
- **Leak removed:** `duration` (call length), because it is only known after the call ends.

## Approach and key results

| Step | What I did | Result |
|---|---|---|
| Baseline | "Nobody subscribes" | 88.3% accurate, finds 0 subscribers; PR-AUC 0.117 |
| First model | Logistic regression in a `ColumnTransformer` + `Pipeline` | Test PR-AUC 0.380 |
| Tuned model | `HistGradientBoostingClassifier`, 3 hyperparameters tuned with `RandomizedSearchCV` inside 5-fold stratified CV | CV PR-AUC 0.457 · **test PR-AUC 0.428** (95% range 0.399–0.463) · ROC-AUC 0.794 |
| Later-period test | Train on the earliest 80% of calls, test on the latest 20% | PR-AUC 0.519 vs 0.316 random; the subscribe rate shifted from 6.7% to 31.6% |
| Calibration | Isotonic `CalibratedClassifierCV` | Brier score 0.083 (vs 0.103 guessing the average) |
| Decision | Call if the calibrated chance of yes is ≥ cost ÷ value (5%) | **+$5,050 vs calling everyone, with 3,490 fewer calls** |
| Trust | SHAP (global + 3 cases), sliced error rates, model card | Worst slice: unknown contact channel (64% of subscribers missed) |

## Visualizations

All charts are in [`visualizations/`](visualizations/):

| File | What it shows |
|---|---|
| `pr_curve.png` | Precision-recall of both models against a random list |
| `calibration.png` | Calibration before and after isotonic recalibration |
| `profit_curve.png` | Profit as the call list grows, with the break-even rule marked |
| `shap_global.png` | Which features move the score most |
| `shap_confident_positive.png`, `shap_confident_negative.png`, `shap_ambiguous.png` | Three individual clients explained |

## Repository contents

| File | Description |
|---|---|
| `Harshal_notebook.ipynb` | Full analysis, runs top to bottom with outputs, ends with the model card |
| `Harshal_memo.pdf` | Two-page memo to the campaign manager |
| `visualizations/` | Charts from the notebook |
| `README.md` | This file |

## Tools

Python · pandas · NumPy · scikit-learn (pipelines, `RandomizedSearchCV`, `HistGradientBoostingClassifier`, `CalibratedClassifierCV`) · SHAP · Matplotlib · Google Colab

## How to run

1. Click the **Open in Colab** badge at the top, or open `Harshal_notebook.ipynb` in Google Colab or Jupyter.
2. **Runtime → Run all.** The data downloads from OpenML automatically, and SHAP installs in its own cell.
3. The hyperparameter search is capped at 10 combinations × 5 folds, about 1–2 minutes on Colab.
4. To test other business assumptions, change `VALUE_PER_SUBSCRIBER` and `COST_PER_CALL` in Section 7 and re-run.

## Limitations

- Dollar values are assumptions ($100 per deposit, $5 per call) that the bank should confirm. A sensitivity table in the notebook covers other values.
- Campaign conditions shifted strongly over time, so probabilities should be recalibrated on recent calls before each campaign.
- The model uses age and job. The model card includes a fairness note on age-based targeting.

---
*AI-use note: I used Claude (an AI assistant) to help structure the analysis, draft code and write documentation. I reviewed every result and can explain every step.*
