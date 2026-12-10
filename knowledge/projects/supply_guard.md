# Supply Guard 2.0 — AI-Powered Supply Chain Risk Intelligence

**Status:** Research/engineering prototype using constructed/synthetic operational datasets.
**GitHub Repository:** https://github.com/Akshat-vishwakarm/supply_guard_2.0
**Live Demo:** https://supply-guard-2-0.vercel.app/

## 1. Project Overview & Problem Being Solved

Global supply chains are vulnerable to interconnected disruptions including port congestion, severe weather, geopolitical instability, fuel cost spikes, container shortages, and commodity price fluctuations. Basic dashboards only plot historical metrics in isolation rather than forecasting multi-corridor disruptions or second-order ripple effects.

**Supply Guard 2.0** moves beyond a basic static dashboard by functioning as an enterprise-style **Supply Chain Control Tower** powered by **three separately trained LightGBM machine learning models**, a **21-feature time-series engineering pipeline**, a **network ripple-risk engine**, **modeled business exposure calculations**, and a live **Scenario Simulator**.

## 2. Three Pre-Trained LightGBM Prediction Models

Supply Guard 2.0 loads three pre-trained LightGBM models via **Joblib** inside a **FastAPI** inference backend:

1. **Disruption Classifier (`supply_guard_models/disruption_model_v1.pkl`)**
   - **Algorithm:** `LGBMClassifier`
   - **Target:** Binary classification predicting whether `shipping_delay_days >= 12`
   - **Candidate Operating Threshold:** `0.25`
   - **Recorded Performance:** ROC-AUC ≈ **0.843**, PR-AUC ≈ **0.243**
2. **Delivery Delay Prediction (`supply_guard_models/delay_model_v1.pkl`)**
   - **Algorithm:** `LGBMRegressor`
   - **Target:** Continuous shipping delay in days (`shipping_delay_days`)
   - **Recorded Performance:** MAE = **1.84 days**, RMSE = **2.36 days**
3. **Freight Cost Prediction (`supply_guard_models/freight_cost_model_v1.pkl`)**
   - **Algorithm:** `LGBMRegressor`
   - **Target:** Predicted freight cost in USD (`freight_cost_usd`)
   - **Recorded Performance:** MAE = **$1,269.90**, RMSE = **$1,638.06**

### How Delivery Delay Prediction Works

To predict shipping delay for any shipping corridor, the shared feature pipeline (`backend/services/feature_engineering.py`) computes **21 historical, operational, and trend features** from `31,302` weekly operational records across `50` global routes, passes the synchronized feature vector into the Joblib-loaded `delay_model_v1.pkl` (`LGBMRegressor`), and normalizes the predicted delay into a `Delay Score = clip(Predicted Delay Days / 21.0, 0.0, 1.0)` for composite risk scoring and scenario comparison.

## 3. Feature Engineering & Dataset (`21 Features`)

Trained and served over constructed operational datasets (`weekly_route_operations.csv` and `trade_routes.csv` — **31,302 records** across **50 shipping routes**) with identical training and inference feature logic:

- **Operational Variables (7):** `trade_volume_tonnes`, `container_availability_index`, `port_congestion_index`, `fuel_cost_index`, `commodity_price_index`, `weather_disruption_score`, `geopolitical_risk_score`
- **Historical Lags & Rolling Indicators (9):** `congestion_lag_1`, `congestion_lag_2`, `congestion_rolling_4`, `weather_lag_1`, `weather_rolling_4`, `geopolitical_lag_1`, `geopolitical_rolling_4`, `container_lag_1`, `previous_was_disrupted`
- **Trend Metrics (5):** `congestion_change_1w`, `congestion_change_2w`, `weather_change_1w`, `geopolitical_change_1w`, `container_change_1w`

## 4. Risk Scoring, Network Propagation & Business Exposure

### Composite Supply Guard Score (0–100)

- `Delay Score = clip(Predicted Delay Days / 21.0, 0.0, 1.0)`
- `Supply Guard Score = (0.50 * P(Disruption) + 0.30 * Delay Score + 0.20 * (Ripple Score / 100.0)) * 100`
- **Risk Tiers:** **CRITICAL** (`>= 70`), **HIGH** (`>= 50`), **MEDIUM** (`>= 30`), **LOW** (`< 30`).

### Network Ripple Risk & Modeled Exposure

- **Ripple Risk Score:** `0.70 * Avg Direct Connected Route Risk + 0.30 * Avg 2nd-Order Connected Risk`
- **Modeled Business Exposure Metrics:**
  - `Volume at Risk = Trade Volume (tonnes) * P(Disruption)`
  - `Delay Exposure = Volume at Risk * Predicted Delay (days)`
  - `Freight Exposure = Predicted Freight Cost (USD) * P(Disruption)`

## 5. What Makes Supply Guard Different from a Basic Dashboard (10 Control Tower Pages)

Unlike a passive reporting dashboard, Supply Guard combines live ML re-inference, network topology analysis, scenario stress-testing, and deterministic mitigation across **10 dedicated pages**:

1. **Overview:** Executive Control Tower with KPI cards, risk distribution bars, and top-risk corridors.
2. **Risk Analysis:** Interactive SVG Risk Gauge, factor breakdown bars, and predictive pillar analysis.
3. **Routes:** Searchable, filterable (`Low`/`Medium`/`High`/`Critical`), sortable directory of 50 global shipping corridors.
4. **Route Detail:** Route-level conditions, LightGBM forecasts, network dependencies, and automated briefings.
5. **Network:** Interactive SVG global transit topology graph modeling hub adjacency and second-order ripple vulnerability.
6. **Simulator:** Live stress-testing console with `-30` to `+30` operational condition sliders and crisis presets that re-run real LightGBM inference to show **Baseline vs. Scenario vs. Deltas**.
7. **Business Impact:** Estimated exposure breakdown and interactive risk-vs-volume scatter analysis.
8. **Recommendations:** Deterministic rule-based mitigation engine separated from ML scoring, with acknowledgment and dismissal workflows.
9. **Historical Trends:** Time-series visualizations (`7w` / `30w` / `All history`) for congestion, weather, geopolitical risk, delays, and freight costs.
10. **Reports:** Structured Markdown intelligence briefing generator with copy and download support.

## 6. Technology Stack & Engineering Challenges

- **Backend:** Python, FastAPI, LightGBM, Joblib, custom feature engineering, network risk, exposure, and rule-based mitigation engines.
- **Frontend:** React, TypeScript, Vite, custom SVG charts and network graphs.
- **Key Engineering Challenges:** Keeping training vs. live scenario-simulator inference features strictly aligned (`21` engineered lag/trend features), combining classification + regression + graph ripple scores cleanly, and isolating ML prediction layers from deterministic mitigation rules.

## 7. Planned Future Improvements & Data Limitations

- **Synthetic Dataset Limitation:** Uses constructed/synthetic CSV datasets (`weekly_route_operations.csv` and `trade_routes.csv`); model outputs, delays, freight estimates, and financial exposure metrics are experimental estimates—NOT validated real-world forecasts or realized financial losses.
- **Planned Improvements:** Integration with live logistics feeds, automated model drift monitoring, richer multi-hop network propagation, and validation against real operational outcomes.
