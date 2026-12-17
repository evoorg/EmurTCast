#!/usr/bin/env python3
# EmurTCast - probabilistic forecasts of emergency-department arrivals by triage code
# Copyright (C) 2026 Simone Paesano
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
EmurTCast: probabilistic forecast dashboard for emergency-department arrivals by triage code.

Run:  streamlit run app.py

Self-contained: the app reads no external file. At start-up it
  1. simulates one year of arrivals (fixed seed) by day x six-hour slot x triage code;
  2. fits a Negative Binomial (NB2) model per triage code (statsmodels) with a
     rolling-origin scheme (180 training days, 7-day horizon, 7-day step);
  3. keeps the out-of-sample forecasts in memory (st.cache_data).
Prediction intervals are Negative Binomial quantiles (not a normal approximation);
default level 90%, 80% also offered. The previous slot shown is the one actually
observed, as in a rolling-origin setting. ALL DATA ARE SYNTHETIC.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import holidays as pyholidays
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import streamlit as st
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import date

# ─────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EmurTCast · Previsione Triage",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown("""
<style>
    .main { background-color: #F4F6F7; }
    section[data-testid="stSidebar"] { background-color: #EAECEE; }
    .story-box { padding: 0.6rem 1rem; border-radius: 6px;
                 margin-bottom: 0.5rem; font-size: 15px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Costanti
# ─────────────────────────────────────────────────────────────────────────────
SETTING_LABEL = "Pronto Soccorso (demo)"
DATA_LABEL = "dati sintetici"

CODES = ["Rosso", "Arancione", "Azzurro", "Verde", "Bianco"]

FASCE = [(0, 6, "00-06"), (6, 12, "06-12"), (12, 18, "12-18"), (18, 24, "18-24")]
TIME_SLOTS = ["00–06", "06–12", "12–18", "18–24"]          # etichette a schermo
SLOT_LABEL = {"00–06": "turno notturno", "06–12": "mattina",
              "12–18": "pomeriggio", "18–24": "sera"}
SLOT_PREV = {"00–06": None, "06–12": "00–06", "12–18": "06–12", "18–24": "12–18"}

DOW_IT = ["Lunedì", "Martedì", "Mercoledì", "Giovedì",
          "Venerdì", "Sabato", "Domenica"]

# Parametri del rolling-origin (come nel notebook di analisi)
SIM_START, SIM_DAYS, SIM_SEED = "2023-01-01", 365, 2023
INITIAL_TRAIN_DAYS, HORIZON_DAYS, STEP_DAYS = 180, 7, 7

# Specifica del modello A2: una Binomiale Negativa per ciascun codice colore
FORMULA_BYCODE = (
    "arrivi ~ C(fascia_oraria) + C(giorno_settimana) "
    "+ festivo + sin_annuale + cos_annuale + sin_semestrale + cos_semestrale "
    "+ np.log1p(lag_arrivi_1)"
)


def _slot_key(label: str) -> str:
    """'00–06' (trattino lungo, display) -> '00-06' (chiave dei dati)."""
    return label.replace("–", "-")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dati sintetici
#    Gli arrivi sono SIMULATI: tutti i parametri sotto sono inventati e servono
#    solo a produrre una serie con struttura plausibile (profilo orario,
#    giorno della settimana, festività, stagionalità annuale, dipendenza dalla
#    fascia precedente e sovradispersione). Nessun dato reale.
# ─────────────────────────────────────────────────────────────────────────────
_DAILY_BASE = {"Rosso": 1.2, "Arancione": 10.0, "Azzurro": 40.0, "Verde": 95.0, "Bianco": 14.0}
_ALPHA_TRUE = {"Rosso": 0.40, "Arancione": 0.12, "Azzurro": 0.07, "Verde": 0.05, "Bianco": 0.20}
_SLOT_SHARE = {
    "Rosso":     [0.14, 0.30, 0.31, 0.25],
    "Arancione": [0.12, 0.32, 0.31, 0.25],
    "Azzurro":   [0.08, 0.34, 0.33, 0.25],
    "Verde":     [0.06, 0.36, 0.34, 0.24],
    "Bianco":    [0.04, 0.38, 0.36, 0.22],
}
_DOW_EFFECT = [1.12, 1.03, 1.00, 0.98, 1.00, 0.95, 0.93]    # lunedì = 0
_FESTIVO_EFFECT = 0.90
_SEASON_AMP = 0.07           # ampiezza della stagionalità annuale (log)
_LAG_BETA = 0.12             # effetto della fascia precedente (log1p)


def _calendar_features(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Variabili di calendario: giorno della settimana, festivo, armoniche di Fourier."""
    it_hol = pyholidays.Italy()
    doy = days.dayofyear.to_numpy()
    return pd.DataFrame({
        "giorno": days,
        "giorno_settimana": days.dayofweek.to_numpy(),
        "festivo": [int(d.date() in it_hol) for d in days],
        "sin_annuale": np.sin(2 * np.pi * doy / 365.25),
        "cos_annuale": np.cos(2 * np.pi * doy / 365.25),
        "sin_semestrale": np.sin(4 * np.pi * doy / 365.25),
        "cos_semestrale": np.cos(4 * np.pi * doy / 365.25),
    })


def simulate_panel() -> pd.DataFrame:
    """Panel giorno x fascia x codice con arrivi simulati da una Binomiale Negativa."""
    rng = np.random.default_rng(SIM_SEED)
    days = pd.date_range(SIM_START, periods=SIM_DAYS, freq="D")
    cal = _calendar_features(days)

    log_level = (np.log(np.array([_DOW_EFFECT[d] for d in cal["giorno_settimana"]]))
                 + cal["festivo"].to_numpy() * np.log(_FESTIVO_EFFECT)
                 + _SEASON_AMP * cal["sin_annuale"].to_numpy()
                 - 0.03 * cal["cos_annuale"].to_numpy())

    frames = []
    for code in CODES:
        lag = np.zeros(len(days))
        for si, (_, _, slot) in enumerate(FASCE):
            base = _DAILY_BASE[code] * _SLOT_SHARE[code][si]
            # la dipendenza dalla fascia precedente e' centrata per non alterare la media
            mu = base * np.exp(log_level + _LAG_BETA * (np.log1p(lag) - np.log1p(base)))
            n = 1.0 / _ALPHA_TRUE[code]
            counts = rng.negative_binomial(n, n / (n + mu))
            frames.append(pd.DataFrame({
                "giorno": days, "fascia_oraria": slot, "codice_colore": code,
                "arrivi": counts, "lag_arrivi_1": lag.astype(int),
            }))
            lag = counts.astype(float)

    panel = pd.concat(frames, ignore_index=True).merge(cal, on="giorno", how="left")
    panel["fascia_oraria"] = pd.Categorical(panel["fascia_oraria"], categories=[f[2] for f in FASCE])
    panel["codice_colore"] = pd.Categorical(panel["codice_colore"], categories=CODES)
    return (panel.sort_values(["giorno", "fascia_oraria", "codice_colore"])
                 .reset_index(drop=True))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Modello A2 (Binomiale Negativa per codice) e rolling-origin
# ─────────────────────────────────────────────────────────────────────────────
def fit_models_by_code(train_df: pd.DataFrame) -> dict:
    """Una NegBin per ciascun codice (dispersione eterogenea). Fallback: Poisson."""
    models = {}
    for cc in CODES:
        sub = train_df[train_df["codice_colore"] == cc]
        if sub["arrivi"].sum() == 0:
            models[cc] = None
            continue
        try:
            models[cc] = smf.negativebinomial(FORMULA_BYCODE, data=sub).fit(disp=False)
        except Exception:
            models[cc] = smf.glm(FORMULA_BYCODE, data=sub,
                                 family=sm.families.Poisson()).fit(disp=False)
    return models


def predict_models_by_code(models: dict, test_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Restituisce (mu, alpha) per ogni riga di test_df."""
    mu = np.zeros(len(test_df))
    alpha = np.full(len(test_df), np.nan)
    for cc, fit in models.items():
        if fit is None:
            continue
        mask = (test_df["codice_colore"] == cc).to_numpy()
        if mask.sum() == 0:
            continue
        mu[mask] = fit.predict(test_df[mask]).to_numpy()
        alpha[mask] = float(fit.params.get("alpha", 0.01))
    return mu, alpha


def rolling_origin_splits(days, initial_train_days, horizon_days, step_days):
    days = sorted(days)
    splits, start = [], initial_train_days
    while start + horizon_days <= len(days):
        splits.append((days[:start], days[start:start + horizon_days]))
        start += step_days
    return splits


@st.cache_data(show_spinner="Stima del modello (rolling-origin) sui dati sintetici: "
                            "qualche secondo al primo avvio…")
def build_forecasts() -> pd.DataFrame:
    """Simula i dati, stima il modello A2 a ogni split e restituisce le previsioni
    fuori campione. Il risultato resta in cache finche' il processo e' attivo."""
    warnings.filterwarnings("ignore")
    panel = simulate_panel()
    splits = rolling_origin_splits(panel["giorno"].unique(),
                                   INITIAL_TRAIN_DAYS, HORIZON_DAYS, STEP_DAYS)
    rows = []
    for i, (train_days, test_days) in enumerate(splits):
        train_df = panel[panel["giorno"].isin(train_days)]
        test_df = panel[panel["giorno"].isin(test_days)]
        models = fit_models_by_code(train_df)
        mu, alpha = predict_models_by_code(models, test_df)
        out = test_df[["giorno", "fascia_oraria", "codice_colore",
                       "arrivi", "lag_arrivi_1", "festivo"]].copy()
        out["mu"], out["alpha"] = mu, alpha
        out["split"] = i + 1
        out["train_fino_a"] = pd.Timestamp(train_days[-1]).date()
        rows.append(out)
    fc = pd.concat(rows, ignore_index=True)
    fc["fascia_oraria"] = fc["fascia_oraria"].astype(str)
    fc["codice_colore"] = fc["codice_colore"].astype(str)
    fc["alpha"] = fc["alpha"].fillna(0.01)       # fallback Poisson: alpha non disponibile
    return fc


FC = build_forecasts()
DAYS = sorted(FC["giorno"].dt.date.unique())


def nb_interval(mu: np.ndarray, alpha: np.ndarray, ci: float):
    """Quantili della Binomiale Negativa NB2 (var = mu + alpha * mu^2)."""
    mu = np.maximum(np.asarray(mu, float), 1e-6)
    alpha = np.maximum(np.asarray(alpha, float), 1e-8)
    n = 1.0 / alpha
    p = n / (n + mu)
    a = (1.0 - ci) / 2.0
    return stats.nbinom.ppf(a, n, p), stats.nbinom.ppf(1.0 - a, n, p)


def slot_frame(day: date, slot_label: str) -> pd.DataFrame:
    """Righe (una per codice, nell'ordine CODES) del giorno e della fascia scelti."""
    d = FC[(FC["giorno"].dt.date == day) &
           (FC["fascia_oraria"] == _slot_key(slot_label))]
    return d.set_index("codice_colore").reindex(CODES)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
default_day = date(2023, 12, 22) if date(2023, 12, 22) in DAYS else DAYS[-1]
with st.sidebar:
    st.markdown("## 🏥 EmurTCast")
    st.markdown("**Previsione degli arrivi per codice triage**  \nModello Binomiale Negativa")
    st.divider()
    selected_date = st.date_input(
        "Giornata (periodo di test)",
        value=default_day,
        min_value=DAYS[0],
        max_value=DAYS[-1],
    )
    slot_label = st.selectbox("Fascia oraria", TIME_SLOTS, index=2)
    ci_level = st.select_slider(
        "Livello IC",
        options=[0.80, 0.90],
        value=0.90,
        format_func=lambda x: f"{int(round(x * 100))}%",
    )
    show_obs = st.checkbox("Mostra arrivi osservati (verifica retrospettiva)", value=False)
    st.divider()
    st.caption(f"Modello: A2 NegBin per codice · {DATA_LABEL}  \n{SETTING_LABEL}  \n"
               "Previsioni fuori campione (rolling-origin)")

if selected_date not in DAYS:
    st.warning("Per la data scelta non ci sono previsioni nel file. Scegli un'altra giornata.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Calcolo
# ─────────────────────────────────────────────────────────────────────────────
dow = selected_date.weekday()
slot_idx = TIME_SLOTS.index(slot_label)
ci_tag = f"IC{int(round(ci_level * 100))}%"

df_slot = slot_frame(selected_date, slot_label)
mu = df_slot["mu"].to_numpy(float)
alpha = df_slot["alpha"].to_numpy(float)
obs = df_slot["arrivi"].to_numpy(float)
lo, hi = nb_interval(mu, alpha, ci_level)

mu_i = [int(round(v)) for v in mu]
lo_i = [int(round(v)) for v in lo]
hi_i = [int(round(v)) for v in hi]
obs_i = [int(round(v)) for v in obs]
pct_i = [int(round(v)) for v in mu / mu.sum() * 100]

total = int(round(mu.sum()))
dominant = CODES[int(np.argmax(mu))]
is_fest = bool(df_slot["festivo"].iloc[0]) if "festivo" in df_slot else False
is_wknd = dow >= 5
train_fino_a = pd.to_datetime(df_slot["train_fino_a"].iloc[0]).date() \
    if "train_fino_a" in df_slot else None

# Quadro dell'intera giornata (heatmap e fascia di picco)
day_rows = FC[FC["giorno"].dt.date == selected_date]
pivot = (day_rows.pivot_table(index="fascia_oraria", columns="codice_colore",
                              values="mu", aggfunc="sum")
         .reindex(index=[_slot_key(s) for s in TIME_SLOTS], columns=CODES))
slot_tot = pivot.sum(axis=1)
peak_idx = int(np.argmax(slot_tot.to_numpy()))
is_peak = slot_idx == peak_idx

# Fascia precedente: arrivi realmente osservati vs attesi dal modello
prev_label = SLOT_PREV[slot_label]
prev_obs = prev_exp = None
if prev_label is not None:
    prev_rows = day_rows[day_rows["fascia_oraria"] == _slot_key(prev_label)]
    prev_obs = int(round(prev_rows["arrivi"].sum()))
    prev_exp = int(round(prev_rows["mu"].sum()))

# ─────────────────────────────────────────────────────────────────────────────
# ① INTESTAZIONE
# ─────────────────────────────────────────────────────────────────────────────
turno = SLOT_LABEL[slot_label]
badge_fest = " · 📅 Festivo" if is_fest else (" · 🗓 Weekend" if is_wknd else "")
st.markdown(
    f"## {DOW_IT[dow]} {selected_date.strftime('%d/%m/%Y')} · "
    f"{slot_label} ({turno}){badge_fest}"
)
cap = (f"Briefing pre-turno · modello A2 NegBin per codice · {DATA_LABEL} · "
       f"{SETTING_LABEL} · {ci_tag}")
if train_fino_a is not None:
    cap += f" · previsione fuori campione (addestramento fino al {train_fino_a:%d/%m/%Y})"
st.caption(cap)
st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# ② CONTESTO
# ─────────────────────────────────────────────────────────────────────────────
col_ctx, col_kpi = st.columns([1.4, 1])

with col_ctx:
    st.subheader("Contesto")

    if prev_label is None:
        st.info(
            f"**Inizio giornata.** Non è disponibile un turno precedente. "
            f"Il modello si basa sul profilo storico dei {DOW_IT[dow]}."
        )
    elif prev_obs > prev_exp * 1.15:
        st.warning(
            f"📈 **Turno precedente ({prev_label}) sopra le attese** — "
            f"osservati {prev_obs} arrivi contro {prev_exp} previsti. "
            f"Il modello usa gli arrivi della fascia precedente per {slot_label}."
        )
    else:
        st.info(
            f"🕐 **Turno precedente ({prev_label}):** osservati {prev_obs} arrivi, "
            f"previsti {prev_exp}, in linea con le attese. "
            f"Nessuna anomalia da trasmettere al {turno}."
        )

    if is_fest:
        st.info("📅 **Giornata festiva** — il modello include l'effetto festività.")
    elif is_wknd:
        st.info(f"🗓 **{DOW_IT[dow]}** — giornata di fine settimana; il modello include "
                f"l'effetto giorno della settimana.")

    if is_peak:
        st.warning(
            f"⚠️ **{slot_label} è la fascia di picco della giornata.** "
            f"Il modello stima il carico massimo in questo turno. "
            f"Verificare la disponibilità del personale e dei percorsi di accesso."
        )

with col_kpi:
    st.subheader("Previsione sintetica")
    st.metric("Arrivi attesi nel turno", total,
              help="Somma dei valori attesi per codice")
    st.metric("Codice prevalente", dominant,
              help="Codice con il maggior numero di arrivi attesi nella fascia")
    st.metric("Fascia di picco della giornata", TIME_SLOTS[peak_idx],
              delta="← questa fascia" if is_peak else "")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# ③ TABELLA PRINCIPALE
# ─────────────────────────────────────────────────────────────────────────────
st.subheader(f"Distribuzione per codice · {slot_label} · {ci_tag}")

_CELL_BG = ["#E74C3C", "#E67E22", "#2471A3", "#1E8449", "#AAB7B8"]
_CELL_FG = ["#FFFFFF", "#FFFFFF", "#FFFFFF", "#FFFFFF", "#1C2833"]

header_vals = ["<b>Codice</b>", "<b>Attesi</b>",
               f"<b>{ci_tag} inf.</b>", f"<b>{ci_tag} sup.</b>", "<b>Quota %</b>"]
cell_vals = [
    [f"<b>{c}</b>" for c in CODES],
    [f"<b>{v}</b>" for v in mu_i],
    lo_i,
    hi_i,
    [f"<b>{p}%</b>" for p in pct_i],
]
widths = [120, 100, 110, 110, 100]
if show_obs:
    header_vals.append("<b>Osservati</b>")
    cell_vals.append([f"<b>{v}</b>" for v in obs_i])
    widths.append(110)
n_cols = len(header_vals)

fig_tbl = go.Figure(data=[go.Table(
    columnwidth=widths,
    header=dict(
        values=header_vals,
        fill_color="#1C2833",
        font=dict(color="white", size=17, family="Arial"),
        height=52, align="center", line_color="#2C3E50",
    ),
    cells=dict(
        values=cell_vals,
        fill_color=[_CELL_BG] * n_cols,
        font=dict(color=[_CELL_FG] * n_cols, size=22, family="Arial"),
        height=72, align="center", line_color="#FFFFFF", line_width=2,
    ),
)])
fig_tbl.update_layout(height=430, margin=dict(t=4, b=4, l=0, r=0),
                      paper_bgcolor="#F4F6F7")
st.plotly_chart(fig_tbl, use_container_width=True)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# ④ ALERT OPERATIVI (soglie illustrative)
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("Alert operativi")
alerts_shown = 0

rosso_n, arancio_n = mu_i[0], mu_i[1]
verde_n, bianco_n = mu_i[3], mu_i[4]
urgenti_pct = int(round((mu[0] + mu[1]) / mu.sum() * 100))

if rosso_n >= 2:
    st.error(f"🔴 **{rosso_n} casi critici attesi (Rosso).** "
             f"Verificare la disponibilità del percorso fast-track e la sala emergenze.")
    alerts_shown += 1
elif rosso_n == 1:
    st.warning("🔴 **1 caso critico atteso (Rosso).** Mantenere il percorso di emergenza libero.")
    alerts_shown += 1

if urgenti_pct >= 30:
    st.warning(f"🟠 **Quota urgente elevata: {urgenti_pct}% degli arrivi stimati "
               f"sono Rosso o Arancione** ({rosso_n + arancio_n} pazienti). "
               f"Considerare il pre-allertamento del personale medico.")
    alerts_shown += 1

non_urgenti_pct = int(round((mu[3] + mu[4]) / mu.sum() * 100))
if non_urgenti_pct >= 65:
    st.info(f"⚪ **Flusso prevalentemente non urgente: {non_urgenti_pct}% Verde/Bianco** "
            f"({verde_n + bianco_n} pazienti). Rischio sovraffollamento silenzioso — "
            f"monitorare i tempi di attesa per evitare l'accumulo che degrada il servizio "
            f"per i codici urgenti.")
    alerts_shown += 1

if alerts_shown == 0:
    st.success(f"✅ **Nessuna criticità attesa.** Distribuzione dei codici nella norma per un "
               f"{DOW_IT[dow].lower()} nella fascia {slot_label}. "
               f"Proseguire con il protocollo standard.")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# ⑤ GRAFICI DI DETTAGLIO
# ─────────────────────────────────────────────────────────────────────────────
_BG = "#FAFAFA"
_SOFT = ["#E57373", "#FFB74D", "#64B5F6", "#81C784", "#B0BEC5"]

with st.expander("Grafici di dettaglio", expanded=True):
    col_bar, col_heat = st.columns([1, 1.4])

    with col_bar:
        st.subheader(f"Distribuzione attesa · {slot_label}")

        # Campionamento dalla NegBin con la dispersione stimata per codice
        N_SMP = 2000
        rng = np.random.default_rng(42)
        records = []
        for i, code in enumerate(CODES):
            a = max(float(alpha[i]), 1e-8)
            m = max(float(mu[i]), 1e-6)
            n_nb = 1.0 / a
            p_nb = n_nb / (n_nb + m)
            smp = rng.negative_binomial(n_nb, p_nb, size=N_SMP)
            records.extend({"Codice": code, "Arrivi": int(v)} for v in smp)
        smp_df = pd.DataFrame(records)

        sns.set_theme(style="whitegrid", font_scale=1.0)
        fig_box, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(
            data=smp_df, x="Arrivi", y="Codice", order=CODES,
            hue="Codice", palette=dict(zip(CODES, _SOFT)), legend=False,
            width=0.52, linewidth=1.2, showfliers=False,
            whis=((1 - ci_level) / 2 * 100, (1 + ci_level) / 2 * 100),
            medianprops=dict(color="black", linewidth=2.5),
            whiskerprops=dict(color="#444444", linewidth=1.3),
            capprops=dict(color="#444444", linewidth=2.0),
            boxprops=dict(linewidth=1.0), ax=ax,
        )
        for i, code in enumerate(CODES):
            ax.vlines(mu_i[i], i - 0.26, i + 0.26, color="#333333", linewidth=1.4,
                      linestyle="--", zorder=5)
            ax.text(mu_i[i], i + 0.37, rf"$\hat{{\mu}}$={mu_i[i]}",
                    ha="center", va="top", fontsize=8, color="#333333")
        ax.set_xlabel(f"Arrivi stimati nel turno (scatola: 25°–75° percentile; baffi: {ci_tag})",
                      fontsize=9)
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelsize=11, left=False)
        ax.xaxis.grid(True, color="#E8E8E8", zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        fig_box.patch.set_facecolor(_BG)
        ax.set_facecolor(_BG)
        plt.tight_layout()
        st.pyplot(fig_box, use_container_width=True)
        plt.close(fig_box)

    with col_heat:
        st.subheader("Quadro della giornata")
        heat = pivot.round(0).astype(int)
        heat.index = TIME_SLOTS

        fig_heat = go.Figure(data=go.Heatmap(
            z=heat.values.T, x=heat.index.tolist(), y=CODES,
            colorscale=[[0, "#EBF5FB"], [0.4, "#5DADE2"], [1.0, "#1B4F72"]],
            showscale=True,
            colorbar=dict(title=dict(text="Arrivi", side="right"),
                          thickness=12, len=0.75, tickfont=dict(size=10)),
            text=heat.values.T, texttemplate="%{text}", textfont=dict(size=11),
            hovertemplate="Fascia:%{x}<br>Codice:%{y}<br>Attesi:%{z}<extra></extra>",
        ))
        fig_heat.add_shape(
            type="rect", xref="x", yref="paper",
            x0=slot_idx - 0.5, x1=slot_idx + 0.5, y0=0, y1=1,
            line=dict(color="#1C2833", width=2.5), fillcolor="rgba(0,0,0,0)",
        )
        fig_heat.update_layout(
            plot_bgcolor=_BG, paper_bgcolor=_BG, height=300,
            margin=dict(t=20, b=55, l=75, r=55),
            xaxis=dict(title="Fascia oraria", tickfont=dict(size=11)),
            yaxis=dict(title="", tickfont=dict(size=11)),
        )
        st.plotly_chart(fig_heat, use_container_width=True)

st.caption(
    "Valori attesi e dispersione: modello A2 (Binomiale Negativa per codice) stimato sul "
    "periodo precedente la giornata scelta. La previsione di ogni fascia usa gli arrivi "
    "osservati nella fascia precedente, come nella validazione rolling-origin. "
    "Le soglie degli alert sono illustrative."
)
