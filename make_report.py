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
            ("Validation design", "I used expanding-window, forward-in-time validation to mirror deployment. The first fold trains on January–August and validates on September. The second trains on January–September and validates on October. No future rows enter either training fold. This tests month-to-month generalization and avoids the optimistic leakage risk of a random row split."),
            ("Feature preparation", "Features include lane endpoints, coordinates, distance, equipment, weight, market_index, quote_signal, calendar trend and seasonality, geodesic distance, road-to-geodesic ratio, and weight per mile. Missing numeric values are median-imputed; missing categories use the most frequent value. One-hot encoding ignores categories not seen in a training fold, which accommodates new cities."),
            ("Model selection", "Histogram Gradient Boosting and a depth-limited Random Forest were compared with a training-median baseline using September and October mean absolute error. The lower-MAE learned model was selected, then refit on all January–October labeled data before predicting the supplied validation rows and the fixed December scenario."),
            ("Reproducibility", "Run python run_solution.py, then run the provided score.py command shown in README.md. validation_metrics.csv records the fold results. The final validation_predictions.csv has only load_id and predicted_rate in template order."),
        ])

        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis("off")
        fig.suptitle("Forward Validation Results", x=0.09, y=0.94, ha="left", fontsize=22, fontweight="bold", color="#064A56")
        display = metrics.copy()
        display["month"] = display["month"].map({9: "September", 10: "October"})
        display = display.rename(columns={"month": "Holdout", "model": "Model", "mae": "MAE ($)", "rmse": "RMSE ($)", "mape_pct": "MAPE (%)", "bias": "Bias ($)"})
        for col in ["MAE ($)", "RMSE ($)", "MAPE (%)", "Bias ($)"]:
            display[col] = display[col].map(lambda v: f"{v:,.2f}")
        table = ax.table(cellText=display.values, colLabels=display.columns, loc="upper left", bbox=[0.04, 0.66, 0.92, 0.19], cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor("#064A56")
                cell.set_text_props(color="white", weight="bold")
            else:
                cell.set_facecolor("#EDF3F4" if row % 2 else "white")
        chosen = metrics[metrics["model"] != "training_median_baseline"].groupby("model")["mae"].mean().idxmin()
        ax.text(0.06, 0.59, f"Selected final model: {chosen}", transform=ax.transAxes, fontsize=12, fontweight="bold", color="#064A56")
        ax.text(0.06, 0.52, "Metrics are computed on unseen calendar months. The training-median baseline predicts one constant rate per fold and provides a simple reference point. MAE is average absolute dollar error; RMSE gives larger errors extra weight; MAPE is average absolute percentage error; bias is prediction minus actual.", transform=ax.transAxes, fontsize=10, wrap=True, va="top", color="#263238")
        ax.text(0.06, 0.40, "Scope and limitations", transform=ax.transAxes, fontsize=13, fontweight="bold", color="#064A56")
        ax.text(0.06, 0.36, "The September and October folds provide two temporal checks, but only ten labeled months are available. Performance can shift with seasonality or market conditions beyond this sample. The supplied validation labels are not available to the candidate; final performance on those rows must be scored by the assessment owner.", transform=ax.transAxes, fontsize=10, wrap=True, va="top", color="#263238")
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
