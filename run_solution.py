"""Train, evaluate, and generate the required freight-rate prediction files."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def make_features(
    frame: pd.DataFrame,
    city_coordinates: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Construct route, geometry, calendar, and market features without IDs."""
    x = frame.drop(columns=["load_id", "posted_rate"], errors="ignore").copy()
    dates = pd.to_datetime(x.pop("date"), errors="coerce")
    if dates.isna().any():
        raise ValueError("Found invalid dates")
    x["month"] = dates.dt.month
    x["day_of_week"] = dates.dt.dayofweek
    x["day_of_year"] = dates.dt.dayofyear
    x["day_index"] = (dates - pd.Timestamp("2025-01-01")).dt.days
    x["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    x["month_sin"] = np.sin(2 * np.pi * x["month"] / 12)
    x["month_cos"] = np.cos(2 * np.pi * x["month"] / 12)
    x["weekend"] = (x["day_of_week"] >= 5).astype(int)

    # The scorer's December scenario has route names but no coordinates or
    # market signals. Look up coordinates from labeled loads; missing market
    # signals remain NaN and are imputed from the development data.
    if city_coordinates is not None:
        for city_column, lat_column, lon_column in (
            ("pickup", "pickup_lat", "pickup_lon"),
            ("delivery", "delivery_lat", "delivery_lon"),
        ):
            if lat_column not in x:
                x[lat_column] = x[city_column].map(lambda city: city_coordinates.get(city, (np.nan, np.nan))[0])
            if lon_column not in x:
                x[lon_column] = x[city_column].map(lambda city: city_coordinates.get(city, (np.nan, np.nan))[1])
    for column in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index", "quote_signal"):
        if column not in x:
            x[column] = np.nan

    # Geodesic distance helps when a location is unseen in the training period.
    lat1, lat2 = np.radians(x["pickup_lat"]), np.radians(x["delivery_lat"])
    dlat = lat2 - lat1
    dlon = np.radians(x["delivery_lon"] - x["pickup_lon"])
    haversine = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    x["geodesic_miles"] = 3958.8 * 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    x["road_to_geo_ratio"] = x["distance"] / x["geodesic_miles"].clip(lower=1)
    x["weight_per_mile"] = x["weight"] / x["distance"].clip(lower=1)
    return x


def make_model(kind: str, seed: int = 42):
    estimator = {
        "hist_gradient_boosting_absolute": HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=120, max_leaf_nodes=15, l2_regularization=5.0,
            learning_rate=0.08, random_state=seed,
        ),
        "hist_gradient_boosting_squared": HistGradientBoostingRegressor(
            loss="squared_error", max_iter=120, max_leaf_nodes=15, l2_regularization=5.0,
            learning_rate=0.08, random_state=seed,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=40, max_depth=14, min_samples_leaf=8, max_features=0.85,
            n_jobs=4, random_state=seed,
        ),
    }[kind]
    return estimator


def build_pipeline(features: pd.DataFrame, kind: str) -> Pipeline:
    categories = features.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric = [column for column in features.columns if column not in categories]
    transformer = ColumnTransformer(
        [
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), categories),
            ("numeric", SimpleImputer(strategy="median"), numeric),
        ],
        remainder="drop",
    )
    return Pipeline([("features", transformer), ("model", make_model(kind))])


def metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual.to_numpy()
    absolute_error = np.abs(error)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "p90_abs_error": float(np.quantile(absolute_error, 0.90)),
        "mape_pct": float(np.mean(np.abs(error / actual.to_numpy())) * 100),
        "bias": float(np.mean(error)),
    }


def temporal_validation(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare fixed models on sequential May–October holdouts."""
    feature_frame = make_features(train)
    rows = []
    predictions = []
    candidates = (
        "hist_gradient_boosting_absolute",
        "hist_gradient_boosting_squared",
        "random_forest",
    )
    for month in range(5, 11):
        fit_mask = train["date"].dt.month < month
        test_mask = train["date"].dt.month == month
        training_lanes = set(zip(train.loc[fit_mask, "pickup"], train.loc[fit_mask, "delivery"]))
        for kind in candidates:
            model = build_pipeline(feature_frame.loc[fit_mask], kind)
            model.fit(feature_frame.loc[fit_mask], train.loc[fit_mask, "posted_rate"])
            pred = model.predict(feature_frame.loc[test_mask])
            rows.append({"month": month, "model": kind, **metrics(train.loc[test_mask, "posted_rate"], pred)})
            predictions.append(pd.DataFrame({
                "month": month,
                "model": kind,
                "load_id": train.loc[test_mask, "load_id"].to_numpy(),
                "date": train.loc[test_mask, "date"].to_numpy(),
                "actual": train.loc[test_mask, "posted_rate"].to_numpy(),
                "predicted": pred,
                "pickup": train.loc[test_mask, "pickup"].to_numpy(),
                "delivery": train.loc[test_mask, "delivery"].to_numpy(),
                "equipment": train.loc[test_mask, "equipment"].to_numpy(),
                "distance": train.loc[test_mask, "distance"].to_numpy(),
                "lane_seen_in_training": [
                    (pickup, delivery) in training_lanes
                    for pickup, delivery in zip(
                        train.loc[test_mask, "pickup"], train.loc[test_mask, "delivery"]
                    )
                ],
            }))
        baseline = np.full(test_mask.sum(), train.loc[fit_mask, "posted_rate"].median())
        rows.append({
            "month": month,
            "model": "training_median_baseline",
            **metrics(train.loc[test_mask, "posted_rate"], baseline),
        })
        predictions.append(pd.DataFrame({
            "month": month,
            "model": "training_median_baseline",
            "load_id": train.loc[test_mask, "load_id"].to_numpy(),
            "date": train.loc[test_mask, "date"].to_numpy(),
            "actual": train.loc[test_mask, "posted_rate"].to_numpy(),
            "predicted": baseline,
            "pickup": train.loc[test_mask, "pickup"].to_numpy(),
            "delivery": train.loc[test_mask, "delivery"].to_numpy(),
            "equipment": train.loc[test_mask, "equipment"].to_numpy(),
            "distance": train.loc[test_mask, "distance"].to_numpy(),
            "lane_seen_in_training": [
                (pickup, delivery) in training_lanes
                for pickup, delivery in zip(
                    train.loc[test_mask, "pickup"], train.loc[test_mask, "delivery"]
                )
            ],
        }))
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def error_slices(holdout: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Summarize selected-model errors by useful business-facing segments."""
    selected = holdout[holdout["model"] == model_name].copy()
    selected["absolute_error"] = np.abs(selected["predicted"] - selected["actual"])
    selected["distance_band"] = pd.cut(
        selected["distance"],
        bins=[0, 250, 500, 1000, 1500, 2500, np.inf],
        labels=["0–250", "251–500", "501–1,000", "1,001–1,500", "1,501–2,500", ">2,500"],
        include_lowest=True,
    )
    rows = []
    for column in ("distance_band", "equipment", "lane_seen_in_training"):
        for segment, group in selected.groupby(column, observed=True):
            error = group["predicted"].to_numpy() - group["actual"].to_numpy()
            rows.append({
                "segment_type": column,
                "segment": str(segment),
                "rows": len(group),
                "mae": float(np.mean(np.abs(error))),
                "rmse": float(np.mean(error ** 2) ** 0.5),
                "p90_abs_error": float(np.quantile(np.abs(error), 0.90)),
                "bias": float(np.mean(error)),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    data, output = args.data_dir, args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(data / "train_test.csv", parse_dates=["date"])
    validation = pd.read_csv(data / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(data / "validation_predictions_template.csv")
    december = pd.read_csv(data / "december_chart_inputs.csv", parse_dates=["date"])
    city_coordinates = {}
    for city_col, lat_col, lon_col in (
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ):
        coords = train[[city_col, lat_col, lon_col]].dropna().groupby(city_col)[[lat_col, lon_col]].median()
        city_coordinates.update({city: (row[lat_col], row[lon_col]) for city, row in coords.iterrows()})

    print("Temporal holdout metrics (May through October):")
    report, holdout_predictions = temporal_validation(train)
    print(report.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    pooled = holdout_predictions.assign(
        absolute_error=lambda frame: np.abs(frame["actual"] - frame["predicted"])
    ).groupby("model")["absolute_error"].mean()
    summary = pooled.drop(index="training_median_baseline")
    selected = str(summary.idxmin())
    print(f"Selected model by pooled holdout MAE: {selected}")
    holdout_predictions[holdout_predictions["model"] == selected].to_csv(
        output / "holdout_predictions.csv", index=False
    )
    error_slices(holdout_predictions, selected).to_csv(output / "validation_error_slices.csv", index=False)

    final_features = make_features(train)
    final_model = build_pipeline(final_features, selected)
    final_model.fit(final_features, train["posted_rate"])
    validation_pred = final_model.predict(make_features(validation))
    if len(template) != len(validation) or not template["load_id"].equals(validation["load_id"]):
        raise ValueError("Prediction template IDs/order do not match validation.csv")
    if not np.isfinite(validation_pred).all() or (validation_pred <= 0).any():
        raise ValueError("Model generated invalid or non-positive validation predictions")
    template["predicted_rate"] = validation_pred
    template[["load_id", "predicted_rate"]].to_csv(output / "validation_predictions.csv", index=False)

    december_pred = final_model.predict(make_features(december, city_coordinates))
    if not np.isfinite(december_pred).all() or (december_pred <= 0).any():
        raise ValueError("Model generated invalid or non-positive December predictions")
    december["predicted_rate"] = december_pred
    december.to_csv(data / "december_chart_inputs.csv", index=False, date_format="%Y-%m-%d")
    report.to_csv(output / "validation_metrics.csv", index=False)
    print(f"Pooled holdout MAE: ${summary[selected]:,.2f}")
    print(f"Wrote {len(template):,} validation predictions and {len(december)} December predictions.")


if __name__ == "__main__":
    main()
