# 2–3 minute walkthrough outline

Use this outline if the assessment portal also requests a Loom link.

1. **Problem and data (20–30 seconds):** Show the repository and explain that the development data covers January–October, while the unlabeled validation set contains 12,000 November–December loads.
2. **Validation (35–45 seconds):** Open `validation_metrics.csv` and explain the six May–October expanding-window folds. Point out pooled MAE selection, the median baseline, and the 90th-percentile absolute error alongside RMSE.
3. **Model and features (30–40 seconds):** Briefly show `run_solution.py`: route and location features, calendar and market signals, imputation, one-hot encoding, and unseen-category handling.
4. **Error review (20–30 seconds):** Show `validation_error_slices.csv` and point out performance by distance, equipment, and whether a pickup-delivery pair appeared in training. Mention the negative weights and how they are treated transparently in the report.
5. **Deliverables (25–35 seconds):** Show `validation_predictions.csv`, then the fixed December chart and the chart page in `model_report.pdf`. Explain that the supplied scorer confirms output structure and valid rates, not prediction accuracy.
6. **Close (10 seconds):** State the main limitation: final validation labels are not supplied, so historical forward holdouts are the available estimate of generalization.
