# EmurTCast

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-ff4b4b)

**Probabilistic forecasts of emergency-department arrivals by triage code, as a pre-shift briefing dashboard.**

For each day and six-hour slot, EmurTCast shows how many patients to expect in each triage
colour (red, orange, light blue, green, white) together with a prediction
interval, flags the busiest slot of the day, and raises operational alerts when the expected
mix is unusually urgent or unusually non-urgent. Charge nurses and shift coordinators get a
range of plausible arrivals instead of a single number.

> EmurTCast is one of three modules built on the Italian national EMUR emergency-department
> data flow, alongside [EVA](https://github.com/evoorg/EVA_Emergency_Variant_Analyser)
> (process mining and NLP on patient pathways) and EmurStat (indicator dashboard).
>
> **Everything in this repository is synthetic.** The app simulates its own data at start-up;
> no real patient or hospital data is included, and the app reads no external file.

![EmurTCast dashboard, ordinary day, afternoon slot](docs/dashboard_overview.png)

---

## What it shows

1. **Context.** Whether the previous slot was above expectations, whether the day is a
   weekend or a holiday, and whether the selected slot is the peak of the day.
2. **Forecast table.** Expected arrivals per triage code, the prediction interval (80% or
   90%) and each code's share of the slot. Optionally, the arrivals actually observed, for
   retrospective checks.
3. **Operational alerts.** Illustrative thresholds on critical cases, share of urgent codes
   and share of non-urgent codes.
4. **Detail charts.** Simulated distribution of arrivals per code (boxplot) and a heatmap of
   the whole day.

![Peak slot with observed arrivals](docs/dashboard_peak_slot.png)

---

## Method

On start-up the app runs a short pipeline and keeps the result in memory (`st.cache_data`),
so later interactions are instant. First start takes a few seconds.

1. **Synthetic data.** One year of arrivals per **day x six-hour slot x triage code** is
   simulated with a fixed seed (Negative Binomial counts with a daily profile, weekday and
   holiday effects, annual seasonality, dependence on the previous slot and code-specific
   overdispersion). All parameters are invented.
2. **Model.** For each triage code, arrivals are modelled as **Negative Binomial (NB2)**
   counts, `Var = mu + alpha * mu^2`, with `statsmodels`. Predictors: time slot, day of the
   week, Italian national holidays, annual and semi-annual Fourier terms and the arrivals
   observed in the previous slot (`log1p`). If the Negative Binomial fit fails, a Poisson GLM
   is used.
3. **Rolling-origin forecasts.** The model is re-estimated every week on all days seen so
   far (180 training days initially, 7-day horizon, 7-day step), so every forecast shown is
   **out of sample**. The previous slot used as a predictor is the one actually observed.
4. **Intervals.** Prediction intervals are **quantiles of the Negative Binomial**, not a
   normal approximation, which matters for small counts such as red and orange codes.

Formulas and details are in [`docs/METHODS.md`](docs/METHODS.md).

This repository demonstrates the dashboard and the forecasting pipeline on simulated data.
It contains no tests or validation code: the checks run on real data during the doctoral work
(dispersion tests, rolling-origin cross-validation, point and probabilistic accuracy metrics,
interval coverage, PIT calibration, comparison with alternative models) are only listed in
[`docs/METHODS.md`](docs/METHODS.md), without results. Outputs on simulated data say nothing
about real-world performance.

---

## Repository structure

```
EmurTCast/
├── app.py              # Self-contained Streamlit app: simulation, model, dashboard
├── docs/               # Screenshots and METHODS.md (model specification)
├── requirements.txt
├── CITATION.cff
├── LICENSE             # GNU AGPL v3
└── README.md
```

---

## Quick start

```bash
git clone https://github.com/evoorg/EmurTCast.git
cd EmurTCast
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. Selectable days are the test period
(30 June - 28 December 2023 in the synthetic series).

---

## Limitations

- The data are simulated: the numbers show how the dashboard behaves, not how a real
  department performs.
- Alert thresholds are fixed design rules, not calibrated on data or clinically validated: they are reminders, not decision criteria.
- No prospective evaluation in a department.
- The dashboard interface is in Italian.

---

## License

Released under the **GNU Affero General Public License v3.0 or later** (AGPL-3.0-or-later). See [`LICENSE`](./LICENSE).

## Citation

Use the **"Cite this repository"** button on GitHub (see [`CITATION.cff`](./CITATION.cff)).

## Author

**Simone Paesano**, PhD candidate in Statistics and Social Research (Healthcare Statistics),
University of Naples Federico II.
