# 📈 MLR & Time-Series Forecasting in R

**A full statistical modeling workflow in R: multiple linear regression with formal assumption testing, and ARIMA/ETS time-series forecasting — benchmarked honestly against a naive baseline.**

27 diagnostic and forecast plots generated from scratch, every result below pulled directly from the executed analysis (not aspirational — including the one where the fancy models *don't* beat the naive baseline).

---

## Part 1: Multiple Linear Regression

**Data:** 1,000 observations, 2 continuous predictors (`x1`, `x2`) + 1 categorical predictor (`x3`: A/B/C). 70/30 train/test split (700/300).

### Model

```
y = β0 + β1·x1 + β2·x2 + β3·x3B + β4·x3C + ε
```

| Term | Estimate | Std. Err. | p-value |
|---|---|---|---|
| Intercept | −16,271.65 | 1,491.46 | < 2×10⁻¹⁶ |
| x1 | 307.51 | 8.33 | < 2×10⁻¹⁶ |
| x2 | 80.87 | 7.21 | < 2×10⁻¹⁶ |
| x3B | 209.88 | 87.75 | 0.0170 |
| x3C | 216.97 | 94.87 | 0.0225 |

**Fit:** R² = 0.6845, Adj. R² = 0.6827, F = 377 (p < 2×10⁻¹⁶). All predictors significant at the 5% level.

**Full vs. reduced model (ANOVA):** dropping the categorical predictor `x3` costs significant explanatory power — F = 3.62, p = 0.027 — so the full model is retained.

### Assumption Diagnostics (Gauss–Markov)

| Test | Statistic | p-value | Verdict |
|---|---|---|---|
| Breusch–Pagan (homoscedasticity) | 13.06 | 0.011 | Mild heteroscedasticity, but residual plots show no severe pattern — model retained |
| Shapiro–Wilk (normality) | W = 0.963 | < 0.001 | Statistically non-normal, but expected at n=700 (large-sample sensitivity); Q-Q plot shows approximate normality |
| Durbin–Watson (independence) | 1.983 | 0.411 | No autocorrelation |
| Max VIF (multicollinearity) | 1.011 | — | No multicollinearity concern |
| Cook's Distance | — | — | A few points above the 4/n threshold, none extreme enough to warrant removal |

### Test-Set Performance (30% holdout)

| Model | RMSE | MAE | R² | MAPE |
|---|---|---|---|---|
| **Full (x1+x2+x3)** | 901.99 | 665.52 | 0.688 | 4.37% |
| Reduced (x1+x2) | 901.95 | 665.33 | 0.688 | 4.37% |

Both models predict almost identically on holdout data — but the full model is preferred for its statistically justified interpretability of the category effect (`x3`).

![Diagnostics](figures/diagnostic_residuals.png)

---

## Part 2: Time-Series Forecasting

**Data:** 400 sequential observations. Box–Cox transformed (λ = −0.276) before modeling.

| Model | Specification |
|---|---|
| ARIMA | ARIMA(0,1,0) — equivalent to a random walk with drift, σ² ≈ 7.68×10⁻⁵ |
| ETS | ETS(A,N,N) — additive error, no trend/seasonality, α = 0.941 (forecasts react quickly to recent values) |

### Forecast Accuracy — Test Set (Honest Result)

| Model | RMSE | MAE | MAPE |
|---|---|---|---|
| **Naive** | **28.92** | **22.26** | **15.08%** |
| ETS | 29.94 | 22.81 | 15.77% |
| ARIMA | 30.47 | 23.29 | 16.11% |
| Seasonal Naive | 31.40 | 23.65 | 16.20% |

**The naive forecast (tomorrow = today) beat both ARIMA and ETS on every metric.** ETS was the best of the *fitted* models, and both showed clean, white-noise residuals with no remaining autocorrelation — but neither justified its added complexity over the trivial baseline on this particular series. That's reported here rather than glossed over, because a model comparison that always concludes "our model wins" isn't a real model comparison.

A 24-month ARIMA forecast is included for the extrapolation exercise, with correctly widening prediction intervals reflecting compounding uncertainty.

![Forecast comparison](figures/ts_accuracy_comparison.png)

---

## Repository Structure

```
MLR-TimeSeries-Forecasting-R/
├── mlr_timeseries_analysis.R   # Full pipeline: EDA → MLR → diagnostics → ARIMA/ETS → forecasts
├── report.Rmd                  # R Markdown source for the formatted PDF report
├── data/
│   ├── mlr5.csv                 # 1,000-row regression dataset
│   └── ts5.csv                  # 400-point time series
├── figures/                     # All 27 generated plots (histograms, diagnostics, ACF/PACF, forecasts)
└── bonus/                       # Three smaller applied-stats/optimization exercises
    ├── logistic_regression_cancer.R      # Breast cancer classification (see below)
    ├── time_series_sales.R               # ADF stationarity test + model comparison on quarterly sales
    ├── linear_programming_law_firm.py    # PuLP integer LP (profit maximization)
    ├── knapsack_optimization.ipynb       # Exact (PuLP ILP) vs. 3 greedy heuristics on a 0/1 knapsack
    └── data/
```

### Bonus: Logistic Regression (Breast Cancer Classification)

Binary classifier (benign/malignant) on the Wisconsin breast cancer feature set, 70/30 split, evaluated with a full confusion matrix, ROC/AUC, and per-variable odds ratios — plus a worked single-patient prediction example.

### Bonus: Optimization (LP + Knapsack)

- A 2-variable integer LP (PuLP) maximizing law-firm case-mix profit under staffing/expert-witness constraints.
- A 0/1 knapsack problem solved exactly via integer programming and compared against three greedy heuristics (smallest-weight-first, most-valuable-first, best value-density-first) — demonstrating where greedy methods match the optimum and where they don't.

---

## Running It

**MLR + Time Series (main analysis):**
```r
install.packages(c("tidyverse","janitor","GGally","car","lmtest","performance","see","forecast","ggfortify","e1071"))
source("mlr_timeseries_analysis.R")   # run from the repo root
```

**PDF report:**
```r
rmarkdown::render("report.Rmd", output_format = "pdf_document")
```

**Bonus scripts** (run from inside `bonus/`):
```r
source("logistic_regression_cancer.R")
source("time_series_sales.R")
```
```bash
python linear_programming_law_firm.py
jupyter notebook knapsack_optimization.ipynb
```

---

## Author

Built by [Saurabh Mastud](https://github.com/SaurabhMastud).
