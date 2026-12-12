"""Create the freight assessment report as a consistent A4-landscape PDF."""
from __future__ import annotations

import calendar
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties


SIZE = (11.69, 8.27)
PAPER = "#F3F6F4"
WHITE = "#FFFFFF"
INK = "#1B3033"
MUTED = "#596D6D"
HAIRLINE = "#CBD6D2"
PINE = "#174B4A"
TEAL = "#3D8280"
ORANGE = "#D8753B"
PALE_TEAL = "#E5EFEC"
PALE_ORANGE = "#F5E9DF"
SERIF = "Charter"
SANS = "Avenir Next"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": SANS,
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": HAIRLINE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def frame(pdf: PdfPages, title: str, page: int, subtitle: str = "") -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=SIZE, facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    fig.text(0.058, 0.965, "Spotter  /  Freight rate assessment", fontsize=8.5,
             color=PINE, va="top", fontweight="medium")
    fig.text(0.058, 0.91, title, fontsize=25, color=INK, va="top",
             fontproperties=FontProperties(family=SERIF, size=25, weight="bold"))
    if subtitle:
        fig.text(0.06, 0.858, subtitle, fontsize=9.2, color=MUTED, va="top")
    fig.add_artist(plt.Line2D([0.058, 0.942], [0.826, 0.826], color=HAIRLINE, linewidth=0.8))
    fig.add_artist(plt.Line2D([0.058, 0.942], [0.064, 0.064], color=HAIRLINE, linewidth=0.7))
    fig.text(0.058, 0.036, "Freight rate prediction  ·  Candidate analysis", fontsize=7.4,
             color=MUTED, va="center")
    fig.text(0.942, 0.036, f"{page:02d}  /  05", fontsize=7.4,
             color=MUTED, va="center", ha="right")
    return fig, ax


def section(fig: plt.Figure, x: float, y: float, title: str, body: str,
            width: float, size: float = 9.1, color: str = INK) -> None:
    fig.text(x, y, title, fontsize=10.4, fontweight="bold", color=PINE, va="top")
    wrapped = textwrap.fill(body, width=max(28, int(width * 130)))
    fig.text(x, y - 0.036, wrapped, fontsize=size, color=color, va="top",
             linespacing=1.42, ha="left")


def data_table(ax: plt.Axes, rows: list[list[str]], columns: list[str],
               widths: list[float] | None = None, size: float = 9.0,
               height: float = 1.45, selected_rows: set[int] | None = None) -> None:
    table = ax.table(cellText=rows, colLabels=columns, cellLoc="left",
                     colWidths=widths, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(size)
    table.scale(1, height)
    selected_rows = selected_rows or set()
    for (row, _), cell in table.get_celld().items():
        cell.PAD = 0.012
        if row == 0:
            cell.visible_edges = "closed"
            cell.set_linewidth(0.45)
            cell.set_edgecolor(PINE)
            cell.set_facecolor(PINE)
            cell.set_alpha(1)
            cell.set_text_props(color=WHITE, weight="bold")
        else:
            cell.visible_edges = "closed"
            cell.set_linewidth(0.25)
            cell.set_edgecolor(HAIRLINE)
            cell.set_facecolor(PALE_TEAL if row in selected_rows else (WHITE if row % 2 else PAPER))
            cell.set_alpha(1)
            cell.set_text_props(color=INK, weight="medium" if row in selected_rows else "normal")


def report() -> None:
    setup_style()
    root = Path(__file__).resolve().parent
    folds = pd.read_csv(root / "validation_metrics.csv")
    holdout = pd.read_csv(root / "holdout_predictions.csv")
    slices = pd.read_csv(root / "validation_error_slices.csv")
    train = pd.read_csv(root / "data" / "train_test.csv", parse_dates=["date"])
    validation = pd.read_csv(root / "data" / "validation.csv", parse_dates=["date"])
    chart_path = root / "scorer_results" / "candidate_december.png"
    if not chart_path.exists():
        raise FileNotFoundError(f"Run score.py first; expected {chart_path}")

    months = sorted(folds["month"].unique())
    counts = train["date"].dt.month.value_counts().reindex(months).astype(float)
    summary = folds.groupby("model").apply(lambda group: pd.Series({
        "mae": np.average(group["mae"], weights=group["month"].map(counts)),
        "rmse": np.sqrt(np.average(group["rmse"] ** 2, weights=group["month"].map(counts))),
        "mape": np.average(group["mape_pct"], weights=group["month"].map(counts)),
        "bias": np.average(group["bias"], weights=group["month"].map(counts)),
    }))
    selected = summary.drop(index="training_median_baseline")["mae"].idxmin()
    err = holdout["predicted"] - holdout["actual"]
    selected_mae = float(np.abs(err).mean())
    selected_rmse = float(np.sqrt(np.mean(err ** 2)))
    selected_p90 = float(np.quantile(np.abs(err), 0.90))
    baseline_mae = float(summary.loc["training_median_baseline", "mae"])
    lift = (1 - selected_mae / baseline_mae) * 100
    names = {
        "hist_gradient_boosting_absolute": "Histogram Gradient Boosting · absolute loss",
        "hist_gradient_boosting_squared": "Histogram Gradient Boosting · squared loss",
        "random_forest": "Random Forest",
        "training_median_baseline": "Training median",
    }
    unseen_cities = sorted(
        (set(validation["pickup"]) | set(validation["delivery"]))
        - (set(train["pickup"]) | set(train["delivery"]))
    )
    dev_lanes = set(zip(train["pickup"], train["delivery"]))
    score_lanes = list(zip(validation["pickup"], validation["delivery"]))
    new_lane_rows = sum(lane not in dev_lanes for lane in score_lanes)
    new_lane_count = len(set(score_lanes) - dev_lanes)
    market_shift = validation["market_index"].mean() / train["market_index"].mean() - 1

    with PdfPages(root / "model_report.pdf") as pdf:
        # Cover: the expanding-window validation is the visual motif.
        fig, _ = frame(pdf, "Freight rate prediction", 1,
                       "A time-forward evaluation of posted load rates  /  2025 development data")
        fig.text(0.06, 0.75, "A clear gain over baseline; longer hauls remain the main source of error.",
                 fontproperties=FontProperties(family=SERIF, size=16), color=INK, va="top")
        fig.text(0.06, 0.655, "SELECTED MODEL · POOLED MAE", fontsize=7.8, color=MUTED, fontweight="bold")
        fig.text(0.06, 0.585, f"USD {selected_mae:,.2f}",
                 fontproperties=FontProperties(family=SERIF, size=32, weight="bold"), color=PINE)
        fig.text(0.34, 0.608, f"{lift:.1f}% lower MAE than the median baseline", fontsize=9.5, color=TEAL)
        fig.text(0.34, 0.575, f"P90 absolute error USD {selected_p90:,.2f}   /   RMSE USD {selected_rmse:,.2f}",
                 fontsize=8.5, color=MUTED)

        fig.text(0.06, 0.48, "Forward validation", fontsize=10.5, color=PINE, fontweight="bold")
        # Timeline: training history grows; each orange marker is a future-month holdout.
        ax = fig.add_axes([0.06, 0.355, 0.87, 0.095])
        ax.set_xlim(0.5, 10.5)
        ax.set_ylim(-0.2, 1.0)
        ax.axis("off")
        ax.plot([1, 10], [0.35, 0.35], color=HAIRLINE, linewidth=2)
        for month in range(1, 11):
            held = month in months
            ax.scatter(month, 0.35, s=48 if held else 30,
                       color=ORANGE if held else TEAL, zorder=3,
                       edgecolor=PAPER, linewidth=0.6)
            ax.text(month, -0.03, calendar.month_abbr[month], ha="center", va="top",
                    fontsize=7.2, color=INK if held else MUTED)
        ax.text(1, 0.83, "EARLIER TRAINING MONTHS", fontsize=7, color=MUTED, fontweight="bold")
        ax.text(5, 0.83, "HOLDOUT MONTHS", fontsize=7, color=ORANGE, fontweight="bold")

        section(fig, 0.06, 0.275, "Selection", 
                f"{names[selected]} won among three fixed model configurations by pooled MAE. Each fold trains on earlier months only; the selected model is refit on all 48,000 labeled rows.", 0.40, 8.7)
        section(fig, 0.53, 0.275, "Scope", 
                "The scoring file contains 12,000 unlabeled November–December loads. Historical holdouts are the available estimate; final-set accuracy cannot be measured by the candidate.", 0.40, 8.7)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: sparse comparison table plus monthly selected-model trace.
        fig, _ = frame(pdf, "Validation performance", 2,
                       "Three fixed learned-model configurations, plus a median baseline for context.")
        labels = [names[key] for key in summary.index]
        rows = [[label, f"{summary.loc[key, 'mae']:,.2f}",
                 f"{summary.loc[key, 'rmse']:,.2f}", f"{summary.loc[key, 'mape']:.2f}%",
                 f"{summary.loc[key, 'bias']:+,.2f}"] for key, label in zip(summary.index, labels)]
        ax = fig.add_axes([0.06, 0.54, 0.88, 0.22])
        ax.axis("off")
        data_table(ax, rows,
                   ["Model", "Pooled MAE · USD", "Pooled RMSE · USD", "MAPE", "Bias · USD"],
                   widths=[0.39, 0.17, 0.19, 0.11, 0.14], size=8.7, height=1.5,
                   selected_rows={1 + list(summary.index).index(selected)})
        fig.text(0.06, 0.475,
                 "The comparison is consistent across the six held-out months. June is the hardest selected-model fold; all six beat the constant-rate baseline by a wide margin.",
                 fontsize=8.6, color=MUTED)

        ax = fig.add_axes([0.085, 0.13, 0.38, 0.29])
        selected_month = folds[folds["model"] == selected].sort_values("month")
        baseline_month = folds[folds["model"] == "training_median_baseline"].sort_values("month")
        xs = np.arange(len(months))
        ax.plot(xs, selected_month["mae"], color=PINE, marker="o", linewidth=2.2, markersize=5)
        ax.set_xticks(xs, [calendar.month_abbr[m] for m in months])
        ax.set_ylabel("MAE · USD", fontsize=8.2)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=HAIRLINE, linewidth=0.65)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(HAIRLINE)
        ax.tick_params(axis="both", labelsize=8, colors=MUTED, length=0)
        ax.set_title("Selected model", loc="left", fontsize=9.5, color=PINE, fontweight="bold")
        ax.set_ylim(0, max(selected_month["mae"]) * 1.3)

        ax = fig.add_axes([0.54, 0.13, 0.38, 0.29])
        ax.plot(xs, baseline_month["mae"], color=ORANGE, marker="s", linewidth=1.8, markersize=4)
        ax.set_xticks(xs, [calendar.month_abbr[m] for m in months])
        ax.set_ylabel("MAE · USD", fontsize=8.2)
        ax.set_ylim(0, max(baseline_month["mae"]) * 1.3)
        ax.grid(axis="y", color=HAIRLINE, linewidth=0.65)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(HAIRLINE)
        ax.tick_params(axis="both", labelsize=8, colors=MUTED, length=0)
        ax.set_title("Median baseline", loc="left", fontsize=9.5, color=ORANGE, fontweight="bold")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 3: error profile; trip distance carries the central finding.
        fig, _ = frame(pdf, "Where error accumulates", 3,
                       "Out-of-time predictions from the selected model, grouped by operating segment.")
        distance = slices[slices["segment_type"] == "distance_band"].sort_values("mae")
        ax = fig.add_axes([0.075, 0.18, 0.43, 0.56])
        bars = ax.barh(distance["segment"], distance["mae"], color=TEAL, height=0.58)
        bars[-1].set_color(ORANGE)
        ax.set_xlabel("Mean absolute error · USD", fontsize=8)
        ax.grid(axis="x", color=HAIRLINE, linewidth=0.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(HAIRLINE)
        ax.tick_params(axis="both", labelsize=8, colors=MUTED, length=0)
        ax.set_xlim(0, float(distance["mae"].max()) * 1.25)
        for bar, value in zip(bars, distance["mae"]):
            ax.text(value + 5, bar.get_y() + bar.get_height() / 2,
                    f"{value:,.0f}", fontsize=8, va="center", color=INK)
        fig.text(0.075, 0.77, "MAE rises with trip length", fontsize=11.2,
                 color=PINE, fontweight="bold")

        equipment = slices[slices["segment_type"] == "equipment"]
        equipment_rows = [[r.segment, f"{int(r.rows):,}", f"{r.mae:,.1f}",
                           f"{r.p90_abs_error:,.1f}", f"{r.bias:+,.1f}"]
                          for r in equipment.itertuples(index=False)]
        fig.text(0.56, 0.75, "Equipment", fontsize=11.2, color=PINE, fontweight="bold")
        ax = fig.add_axes([0.55, 0.53, 0.39, 0.18])
        ax.axis("off")
        data_table(ax, equipment_rows, ["Type", "N", "MAE", "P90", "Bias"],
                   [0.34, 0.15, 0.17, 0.17, 0.17], size=8, height=1.35)

        lane = slices[slices["segment_type"] == "lane_seen_in_training"].copy()
        lane["segment"] = lane["segment"].map({"True": "Seen", "False": "Unseen"})
        lane_rows = [[r.segment, f"{int(r.rows):,}", f"{r.mae:,.1f}",
                      f"{r.p90_abs_error:,.1f}", f"{r.bias:+,.1f}"]
                     for r in lane.itertuples(index=False)]
        fig.text(0.56, 0.42, "Lane familiarity", fontsize=11.2, color=PINE, fontweight="bold")
        ax = fig.add_axes([0.55, 0.235, 0.39, 0.16])
        ax.axis("off")
        data_table(ax, lane_rows, ["Lane", "N", "MAE", "P90", "Bias"],
                   [0.34, 0.15, 0.17, 0.17, 0.17], size=8, height=1.35)
        fig.text(0.56, 0.17,
                 "Long-haul bias is negative, so the model underpredicts on average. Only 205 historical holdout rows are unseen lanes; that comparison is less certain.",
                 fontsize=8.2, color=MUTED, va="top", wrap=True)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 4: a clean audit ledger rather than boxed warning cards.
        fig, _ = frame(pdf, "Data conditions and limits", 4,
                       "Observed properties of the supplied files that affect interpretation and follow-up.")
        audit_rows = [
            ["Weight", "292 negative / 300 missing", "145 negative / 165 missing", "Missing values imputed. Confirm negative-weight meaning before changing."],
            ["Lane coverage", f"{len(dev_lanes):,} unique development lanes", f"{new_lane_rows:,} loads / {new_lane_count:,} unseen lanes", "Coordinates help; only 205 holdout loads use unseen lanes."],
            ["City coverage", "64 development cities", f"{len(unseen_cities)} unseen cities", "Allentown · Charlotte · Chicago · Jackson\nKnoxville · Laredo · Norfolk · San Diego"],
            ["Market signal", f"Mean index {train['market_index'].mean():.2f}", f"Mean index {validation['market_index'].mean():.2f} ({abs(market_shift) * 100:.1f}% lower)", "Monitor performance by market_index once labels are available."],
            ["Target tail", f"99th percentile USD {train['posted_rate'].quantile(.99):,.0f}", f"Maximum USD {train['posted_rate'].max():,.0f}", "RMSE greatly exceeds MAE; inspect large residuals and their business impact."],
        ]
        ax = fig.add_axes([0.06, 0.37, 0.88, 0.38])
        ax.axis("off")
        data_table(ax, audit_rows,
                   ["Signal", "Development", "Scoring file", "Interpretation"],
                   [0.14, 0.21, 0.22, 0.43], size=8.1, height=1.9)
        fig.text(0.06, 0.30, "What the scorer confirms", fontsize=10.5,
                 color=PINE, fontweight="bold")
        fig.text(0.06, 0.257,
                 "Schema, IDs, dates, fixed December inputs, and positive rates. It does not measure prediction accuracy; November–December labels are not supplied to candidates.",
                 fontsize=8.7, color=INK)
        fig.text(0.06, 0.19, "Next analysis", fontsize=10.5, color=PINE, fontweight="bold")
        fig.text(0.06, 0.147,
                 "Investigate long-distance residuals and run a documented sensitivity analysis for negative weights after their source is understood. Avoid claiming final-set accuracy before labels are released.",
                 fontsize=8.7, color=INK)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 5: scenario chart supplied by the assessment scorer.
        fig, _ = frame(pdf, "December scenario", 5,
                       "Lexington to Fort Wayne  /  360 miles  /  Dry Van  /  32,000 lb  /  date varies")
        image = plt.imread(chart_path)
        ax = fig.add_axes([0.065, 0.15, 0.87, 0.64])
        ax.imshow(image)
        ax.axis("off")
        fig.text(0.065, 0.105,
                 "Reproduce with the three commands in README.md: run_solution.py, score.py, make_report.py.",
                 fontsize=7.8, color=MUTED)
        pdf.savefig(fig)
        plt.close(fig)

    print(f"Created {root / 'model_report.pdf'}")


if __name__ == "__main__":
    report()
