# 2–3 minute walkthrough outline

Use this outline if the assessment portal also requests a Loom link.

1. **Problem and data (20–30 seconds):** Show the repository and explain that the development data covers January–October, while the unlabeled validation set contains 12,000 November–December loads.
2. **Validation (35–45 seconds):** Open `validation_metrics.csv` and explain the August, September, and October expanding-window folds. Point out the median baseline and how absolute-error Histogram Gradient Boosting compares with squared-error loss and Random Forest.
3. **Model and features (30–40 seconds):** Briefly show `run_solution.py`: route and location features, calendar and market signals, imputation, one-hot encoding, and unseen-category handling.
4. **Deliverables (30–40 seconds):** Show `validation_predictions.csv`, then the fixed December chart and the chart page in `model_report.pdf`. Mention that the provided scorer confirmed both prediction files.
5. **Close (10 seconds):** State the main limitation: final validation labels are not supplied, so the two historical month holdouts are the available estimate of generalization.
