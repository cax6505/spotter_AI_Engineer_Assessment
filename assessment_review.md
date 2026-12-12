# Assessment Review

## Result

The selected absolute-error Histogram Gradient Boosting model achieved **$119.80 pooled MAE** on 28,890 out-of-time predictions across six expanding-window folds from May through October. Its pooled RMSE was **$633.15**, the 90th-percentile absolute error was **$164.01**, and the average bias was **-$51.17**. The model improved on the training-median baseline by **89.6% MAE**. The reported validation is historical; November–December labels are not available to candidates.

## Why this model

Three fixed learned-model configurations were compared: absolute-error Histogram Gradient Boosting, squared-error Histogram Gradient Boosting, and Random Forest. Candidate selection uses pooled MAE so each held-out load contributes equally. Hyperparameters were fixed; this is a focused model comparison, not an exhaustive search.

## What the error review shows

- MAE grows with trip distance: about **$29** for loads up to 250 miles and **$275** above 2,500 miles.
- The model underpredicts on average in the longer-distance segments. The 1,501–2,500-mile group has about **-$77 bias**; the group above 2,500 miles has about **-$155 bias**.
- Error metrics are reported separately by equipment and by whether the lane appeared in that fold's training data. Only 205 historical holdout rows use unseen lanes, so that slice is small.
- RMSE is much higher than MAE, which signals a small set of large misses that deserve review.

## Data risks to disclose

- There are **292 negative weights** and **300 missing weights** in training, plus **145 negative** and **165 missing** weights in the scoring file. Negative values were preserved rather than silently corrected.
- The scoring file contains **eight city names** absent from development data and **1,461 loads** on lanes not observed in development data.
- Mean `market_index` is **14.4% lower** in the scoring set than in development data.
- The supplied scorer validates schema, IDs, required dates, and positive prediction values. It does not calculate predictive accuracy.

## Claims this submission can support

It can support that the solution is reproducible, excludes the identifier from model features, uses chronological validation, beats a simple baseline by a wide margin, and exposes its main error and data-quality risks. It cannot support a claim about final November–December accuracy or that the model search is exhaustive.
