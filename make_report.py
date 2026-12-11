"""Create the submission PDF from recorded validation metrics and scorer chart."""
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd


def add_text_page(pdf: PdfPages, title: str, sections: list[tuple[str, str]]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    fig.text(0.09, 0.94, title, fontsize=22, fontweight="bold", color="#064A56", va="top")
    y = 0.87
    for heading, paragraph in sections:
        fig.text(0.09, y, heading, fontsize=13, fontweight="bold", color="#064A56", va="top")
        y -= 0.035
        wrapped = "\n".join(textwrap.wrap(paragraph, width=95))
        fig.text(0.09, y, wrapped, fontsize=10.4, color="#263238", va="top", linespacing=1.45)
        y -= 0.035 * (wrapped.count("\n") + 1) + 0.04
    fig.text(0.09, 0.04, "Freight Rate Prediction Challenge | Reproducible candidate submission", fontsize=8, color="#607D8B")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    metrics = pd.read_csv(root / "validation_metrics.csv")
    chart_path = root / "scorer_results" / "candidate_december.png"
    with PdfPages(root / "model_report.pdf") as pdf:
        add_text_page(pdf, "Freight Rate Prediction", [
            ("Objective and data", "Predict posted_rate for 12,000 unlabeled loads. The labeled development file contains 48,000 loads from January through October 2025. The separate validation file covers November and December 2025. load_id was excluded from modeling because it is an identifier."),
            ("Validation design", "I used expanding-window, forward-in-time validation to mirror deployment. Three folds validate on August, September, and October; each fold trains only on earlier months (January–July, January–August, and January–September, respectively). No future rows enter training. This checks month-to-month generalization and avoids the leakage risk of a random row split."),
            ("Feature preparation", "Features include lane endpoints, coordinates, distance, equipment, weight, market_index, quote_signal, calendar trend and seasonality, geodesic distance, road-to-geodesic ratio, and weight per mile. Missing numeric values are median-imputed; missing categories use the most frequent value. One-hot encoding ignores categories not seen in a training fold, which accommodates new cities."),
        ])
        add_text_page(pdf, "Modeling and Reproduction", [
            ("Model selection", "Absolute-error and squared-error Histogram Gradient Boosting and a depth-limited Random Forest were compared with a training-median baseline using mean absolute error across all three folds. A small forward-validation sweep favored Histogram Gradient Boosting with absolute-error loss, 15 leaves, and 120 boosting iterations. It was refit on all January–October labeled data before predicting the supplied validation rows and fixed December scenario."),
            ("Reproducibility", "Run python run_solution.py, then run the provided score.py command shown in README.md. validation_metrics.csv records the fold results. The final validation_predictions.csv has only load_id and predicted_rate in template order."),
            ("December scenario", "The fixed scenario provides route names and load details, but no coordinates or market signals. City coordinates are looked up from labeled loads; absent market signals are imputed by the fitted preprocessing pipeline. The resulting 31 daily predictions are passed through the provided scorer to create the chart."),
        ])

        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis("off")
        fig.suptitle("Forward Validation Results", x=0.09, y=0.94, ha="left", fontsize=22, fontweight="bold", color="#064A56")
        display = metrics.copy()
        display["month"] = display["month"].map({8: "August", 9: "September", 10: "October"})
        display["model"] = display["model"].map({
            "hist_gradient_boosting_absolute": "HGB absolute loss",
            "hist_gradient_boosting_squared": "HGB squared loss",
            "random_forest": "Random Forest",
            "training_median_baseline": "Median baseline",
        })
        display = display.rename(columns={"month": "Holdout", "model": "Model", "mae": "MAE ($)", "rmse": "RMSE ($)", "mape_pct": "MAPE (%)", "bias": "Bias ($)"})
        for col in ["MAE ($)", "RMSE ($)", "MAPE (%)", "Bias ($)"]:
            display[col] = display[col].map(lambda v: f"{v:,.2f}")
        table = ax.table(cellText=display.values, colLabels=display.columns, loc="upper left", bbox=[0.04, 0.56, 0.92, 0.30], cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor("#064A56")
                cell.set_text_props(color="white", weight="bold")
            else:
                cell.set_facecolor("#EDF3F4" if row % 2 else "white")
        chosen = metrics[metrics["model"] != "training_median_baseline"].groupby("model")["mae"].mean().idxmin()
        chosen_label = {
            "hist_gradient_boosting_absolute": "HGB absolute loss",
            "hist_gradient_boosting_squared": "HGB squared loss",
            "random_forest": "Random Forest",
        }[chosen]
        mean_mae = metrics.groupby("model")["mae"].mean()
        score_summary = (
            f"Mean MAE across all three months (dollars): HGB absolute {mean_mae['hist_gradient_boosting_absolute']:,.2f}; "
            f"HGB squared {mean_mae['hist_gradient_boosting_squared']:,.2f}; "
            f"Random Forest {mean_mae['random_forest']:,.2f}; median baseline {mean_mae['training_median_baseline']:,.2f}."
        )
        ax.text(0.06, 0.51, f"Selected final model: {chosen_label}", transform=ax.transAxes, fontsize=12, fontweight="bold", color="#064A56")
        ax.text(0.06, 0.45, score_summary + " The median baseline predicts one constant rate per fold.", transform=ax.transAxes, fontsize=9.5, wrap=True, va="top", color="#263238")
        ax.text(0.06, 0.34, "Metric definitions", transform=ax.transAxes, fontsize=13, fontweight="bold", color="#064A56")
        ax.text(0.06, 0.30, "MAE is average absolute dollar error; RMSE gives large errors extra weight; MAPE is average absolute percentage error; bias is prediction minus actual.", transform=ax.transAxes, fontsize=9.5, wrap=True, va="top", color="#263238")
        ax.text(0.06, 0.20, "Scope and limitations", transform=ax.transAxes, fontsize=13, fontweight="bold", color="#064A56")
        ax.text(0.06, 0.16, "Three temporal checks provide a stronger estimate than a single holdout, but only ten labeled months are available. Performance may shift with seasonality or market conditions beyond this sample. The supplied validation labels are not available to the candidate; final performance on those rows must be scored by the assessment owner.", transform=ax.transAxes, fontsize=9.5, wrap=True, va="top", color="#263238")
        fig.text(0.09, 0.04, "Freight Rate Prediction Challenge | Forward validation", fontsize=8, color="#607D8B")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        if not chart_path.exists():
            raise FileNotFoundError(f"Run score.py first; expected {chart_path}")
        image = plt.imread(chart_path)
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.imshow(image)
        ax.axis("off")
        fig.suptitle("Fixed December Prediction Chart", x=0.05, y=0.97, ha="left", fontsize=20, fontweight="bold", color="#064A56")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    print(f"Created {root / 'model_report.pdf'}")


if __name__ == "__main__":
    main()
