# Methods

This page documents the statistical specification implemented in `app.py`. All data in
this repository are simulated; the page describes the method, not any empirical result.

## 1. Response variable

The unit of analysis is the count

$$Y_{c,h,t}$$

of arrivals with triage code $c \in \{\text{Rosso, Arancione, Azzurro, Verde, Bianco}\}$,
in six-hour slot $h \in \{00\text{-}06, 06\text{-}12, 12\text{-}18, 18\text{-}24\}$, on day $t$.
Modelling counts by code and slot, instead of the daily total, makes the forecast usable for
staffing decisions by severity level.

## 2. Distribution: Negative Binomial NB2

$$Y \sim \text{NegBin}(\mu, \alpha), \qquad \mathrm{Var}(Y) = \mu + \alpha\,\mu^{2}$$

For $\alpha \to 0$ the model collapses to a Poisson. Because the effect of $\alpha$ on the
variance depends on the mean, the same $\alpha$ implies a much larger absolute variance for
frequent codes than for rare ones. For this reason the dispersion is estimated **separately for
each triage code**.

## 3. Model A2 (one regression per code)

For each code, separately:

$$
\begin{aligned}
\log(\mu_{h,t}) = {} & \beta_0 + \beta_h + \beta_{g(t)} + \beta_{\text{fest}}\,\text{festivo}_t \\
 & + \beta_{s1}\sin\tfrac{2\pi\,d_t}{365.25} + \beta_{c1}\cos\tfrac{2\pi\,d_t}{365.25}
   + \beta_{s2}\sin\tfrac{4\pi\,d_t}{365.25} + \beta_{c2}\cos\tfrac{4\pi\,d_t}{365.25} \\
 & + \beta_{\text{lag}}\log\!\big(1 + Y_{h-1,t}\big)
\end{aligned}
$$

| Term | Meaning |
|---|---|
| $\beta_h$ | time-slot effect |
| $\beta_{g(t)}$ | day-of-the-week effect |
| $\text{festivo}_t$ | Italian national holiday (package `holidays`) |
| sin / cos terms | annual and semi-annual seasonality (Fourier harmonics of day of the year $d_t$) |
| $Y_{h-1,t}$ | arrivals of the same code in the **previous slot of the same day** (0 for the 00-06 slot) |

Estimation uses `statsmodels` (`smf.negativebinomial`). If the Negative Binomial fit fails, a
Poisson GLM is used and $\alpha$ is set to 0.01 when computing intervals.

## 4. Previous-slot predictor

The lag is available at forecast time because it refers to the slot immediately before the one
being forecast, on the same day. Each forecast is therefore conditional on the arrivals
actually observed in the previous slot, which matches the intended use as a pre-shift briefing.
For the first slot of the day the value is set to zero (the last slot of the previous day is not
used). The predictor does not extend to horizons longer than one slot without a recursive
forecast, which is not implemented.

## 5. Rolling-origin scheme

- expanding training window, always starting from the first day of the series;
- initial training window: 180 days;
- horizon: 7 days; step: 7 days;
- non-overlapping, complete 7-day test windows.

With a 365-day series this yields 26 splits and 26 x 7 x 4 x 5 = 3,640 out-of-sample cells.
Parameters of each split are estimated on that split's training set only, so there is no
look-ahead. Days at the end of the series that do not complete a 7-day window are not forecast.

## 6. Prediction intervals

For each cell the interval at level $1-2a$ is given by the Negative Binomial quantiles of
order $a$ and $1-a$ (`scipy.stats.nbinom.ppf`), with

$$n = 1/\alpha, \qquad p = \frac{n}{n + \mu}.$$

They are not normal approximations, which matters for rare codes (red, orange). The dashboard
offers 90% and 80%.

## 7. Dashboard views

1. summary table by code: expected arrivals, interval, share of the slot;
2. box plot of the expected distribution by code;
3. heatmap code x slot for the whole day;
4. rule-based banners (critical cases expected, high share of urgent codes, predominantly
   non-urgent flow).

## 8. Validation carried out outside this repository

The model specification was assessed offline on real emergency-department data, which cannot
be published. The checks listed below are **not** part of this repository and no results are
reported here.

- **Dispersion diagnostics:** Cameron-Trivedi test and likelihood-ratio test of Poisson versus
  Negative Binomial; comparison of raw variance-to-mean ratio and estimated dispersion by code.
- **Zero-inflation:** zero-inflated models (ZIP/ZINB) for the red code, as an alternative to
  the plain Negative Binomial.
- **Rolling-origin cross-validation** (scheme in section 5).
- **Point accuracy:** MAE, RMSE, MAPE.
- **Distributional accuracy:** CRPS.
- **Interval quality:** empirical coverage at 90%, Winkler score and its decomposition into
  width and penalty, overall and by triage code.
- **Calibration:** randomized Probability Integral Transform (PIT) with a Kolmogorov-Smirnov
  uniformity test.
- **Model comparison:** global Negative Binomial with a single dispersion parameter, and a
  gradient-boosting benchmark (XGBoost, Poisson objective, quantile regression for intervals);
  Diebold-Mariano tests on forecast errors (Harvey small-sample correction, Newey-West
  variance).
- **Interpretability:** SHAP values for the gradient-boosting benchmark.
- **Exploratory test** on the share of high-priority codes on high-volume days
  (Mann-Whitney).

## 9. Limitations

- **Simulated data.** Figures show how the pipeline behaves, not real performance.
- **No validation layer in the repository.** The checks listed in section 8 are not included.
- **Alert thresholds** are fixed design rules, not calibrated on data or clinically validated;
  they are reminders, not decision criteria.
- **Concept drift.** If the composition of demand changes structurally, the model needs
  periodic re-estimation (a moving training window is a natural extension).
- **Rare codes.** For red code, with well under one arrival per slot, the interval is wide
  relative to the mean and of limited practical use on a single shift.
- **Not evaluated prospectively** in a department, and its effect on staffing decisions has not
  been assessed.
