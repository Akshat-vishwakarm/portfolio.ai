# Supply Guard 2.0 — AI-Powered Supply Chain Risk Intelligence 🚢

## 1. Project Overview

Supply Guard 2.0 is an AI/ML-powered supply chain monitoring and risk intelligence platform.

It is designed as an enterprise-style Supply Chain Control Tower that helps users monitor global shipping corridors, identify potential disruptions, estimate operational exposure and simulate different supply chain crisis scenarios.

The platform combines pre-trained LightGBM models, historical operational data, network analysis and interactive visualizations to provide a centralized view of supply chain risks.

The goal is to move beyond basic supply chain tracking and explore how predictive machine learning can support operational risk monitoring and decision-making.

## 2. The Problem

Global supply chains are affected by many interconnected factors, including:

- Port congestion.
- Weather disruptions.
- Geopolitical risks.
- Fuel costs.
- Container availability.
- Shipping delays.
- Changing commodity prices.

These factors can affect multiple connected shipping routes and create wider network-level disruptions.

Supply Guard explores how machine learning and network analysis can help identify potential risks before they become larger operational problems.

## 3. Core Features

### A. Enterprise Control Tower

A centralized dashboard for monitoring supply chain operations.

Features include:
- Executive KPI cards.
- Risk distribution visualizations.
- Highest-risk shipping corridors.
- Operational overview.
- Clickable route-level insights.

### B. Predictive Risk Analysis

Supply Guard uses trained LightGBM models to estimate:

- Probability of shipping disruption.
- Expected shipping delay in days.
- Predicted freight costs in USD.

The predictions are combined into a composite Supply Guard Score.

### C. Global Route Monitoring

The platform includes a searchable and filterable directory covering 50 shipping routes.

Users can:
- Search shipping corridors.
- Filter routes by risk level.
- Sort route information.
- Explore individual route details.
- View predictive forecasts and network metrics.

### D. Network Risk Analysis

Supply Guard models relationships between shipping routes and connected hubs.

Its network engine considers:
- Direct route adjacency.
- Second-order network exposure.
- Connected corridor vulnerabilities.
- Ripple risk scores.

The objective is to understand how disruptions in one corridor could affect other connected routes.

### E. Interactive Scenario Simulator

One of the most interesting features is its supply chain stress-testing simulator.

Users can adjust operational conditions using interactive sliders ranging from -30 to +30 and select predefined crisis scenarios.

The simulator performs new LightGBM inference under the adjusted conditions and compares:

- Baseline predictions.
- Scenario predictions.
- Differences between the two.

This allows users to explore how changes in operational conditions could influence predicted supply chain risk.

### F. Business Impact Analysis

The platform estimates possible business exposure using predicted disruption probabilities and operational data.

Metrics include:

- Volume at Risk.
- Delay Exposure.
- Freight Exposure.
- Risk-versus-volume analysis.

These are modeled exposure estimates, not actual financial losses.

### G. Mitigation Recommendations

A deterministic rule-based engine generates mitigation directives based on identified risks.

It includes:
- Recommended actions.
- Risk-based mitigation strategies.
- Acknowledgment workflows.
- Dismissal functionality.

### H. Historical Trends

Users can explore historical trends through different time windows:

- 7 weeks.
- 30 weeks.
- All available history.

Tracked indicators include congestion, weather, geopolitical risk, shipping delays and freight costs.

### I. Executive Reports

The platform includes a report-generation interface that compiles structured supply chain intelligence briefings.

Reports support:
- Markdown-based report generation.
- Copy functionality.
- Download functionality.

## 4. Machine Learning Architecture

Supply Guard 2.0 uses three separately trained LightGBM models.

### Model 1: Disruption Classifier

- Algorithm: LightGBM Classifier.
- Target: Whether shipping delay is greater than or equal to 12 days.
- Candidate operating threshold: 0.25.
- ROC-AUC: Approximately 0.843.
- PR-AUC: Approximately 0.243.

### Model 2: Delay Prediction

- Algorithm: LightGBM Regressor.
- Target: Shipping delay in days.
- MAE: 1.84 days.
- RMSE: 2.36 days.

### Model 3: Freight Cost Prediction

- Algorithm: LightGBM Regressor.
- Target: Freight cost in USD.
- MAE: $1,269.90.
- RMSE: $1,638.06.

All three trained models are loaded using Joblib.

## 5. Feature Engineering

The project uses historical operational data containing 31,302 records across 50 shipping routes.

Its feature engineering pipeline generates 21 features.

### Operational Features

- Trade volume.
- Container availability.
- Port congestion.
- Fuel cost.
- Commodity prices.
- Weather disruption.
- Geopolitical risk.

### Historical and Lag Features

- Congestion lag features.
- Rolling congestion averages.
- Weather lag features.
- Rolling weather indicators.
- Geopolitical risk lags.
- Container availability lags.
- Previous disruption indicators.

### Trend Features

- Weekly congestion changes.
- Two-week congestion changes.
- Weather changes.
- Geopolitical risk changes.
- Container availability changes.

The same feature-engineering pipeline is maintained for model inference.

## 6. Supply Guard Risk Score

The platform combines disruption probability, predicted delay and network ripple risk into a composite score.

### Delay Score

Delay Score = clip(Predicted Delay / 21, 0, 1)

### Composite Score

Supply Guard Score =

(0.50 × Disruption Probability
+ 0.30 × Delay Score
+ 0.20 × Normalized Ripple Score) × 100

### Risk Categories

- CRITICAL: Score >= 70.
- HIGH: Score >= 50.
- MEDIUM: Score >= 30.
- LOW: Score < 30.

## 7. Network and Business Exposure

### Ripple Risk

The network engine calculates ripple risk using:

- 70% average direct risk.
- 30% average second-order risk.

### Business Exposure Metrics

Volume at Risk = Trade Volume × Disruption Probability.

Delay Exposure = Volume at Risk × Predicted Delay.

Freight Exposure = Predicted Freight Cost × Disruption Probability.

These calculations provide modeled exposure estimates for analysis and scenario exploration.

## 8. Application Architecture

Supply Guard uses a separated frontend and backend architecture.

### Backend
- Python.
- FastAPI.
- LightGBM.
- Joblib.
- Feature engineering pipeline.
- Network risk engine.
- Business exposure engine.
- Rule-based recommendation engine.

### Frontend
- React.
- TypeScript.
- Vite.
- Interactive SVG visualizations.
- Charts and analytical dashboards.

### Deployment
- Vercel for the live frontend.
- FastAPI backend architecture.

## 9. Ten Main Application Pages

1. Overview — Executive dashboard and operational KPIs.
2. Risk Analysis — Composite risk scores and factor breakdowns.
3. Routes — Searchable directory of 50 shipping corridors.
4. Route Detail — Individual route intelligence and forecasts.
5. Network — Interactive global transit topology.
6. Simulator — Interactive supply chain stress testing.
7. Business Impact — Estimated operational exposure.
8. Recommendations — Mitigation directives.
9. Historical Trends — Operational time-series analysis.
10. Reports — Executive intelligence report generation.

## 10. My Work

I developed Supply Guard 2.0 as an integrated AI/ML and software engineering project.

The project involves working with:

- Predictive machine learning models.
- Historical data processing.
- Feature engineering.
- Model inference pipelines.
- Network-based risk analysis.
- Composite risk scoring.
- Business exposure calculations.
- Backend API development.
- Interactive frontend dashboards.
- Scenario simulation.

It helped me explore how machine learning models can be integrated into a larger software system instead of being used as isolated prediction scripts.

## 11. Technical Challenges

Some of the interesting engineering problems explored in this project include:

- Maintaining consistent feature engineering between training and inference.
- Integrating multiple predictive models into one application.
- Combining predictions into a meaningful composite risk score.
- Modeling direct and second-order network exposure.
- Re-running model inference under simulated conditions.
- Converting model outputs into business-oriented metrics.
- Separating predictive models from deterministic recommendation logic.
- Building an interactive analytical control tower.

## 12. What I Learned

Working on Supply Guard helped me explore:

- LightGBM classification and regression.
- Feature engineering for time-dependent operational data.
- Model evaluation using ROC-AUC, PR-AUC, MAE and RMSE.
- Network analysis and ripple risk.
- Predictive analytics.
- Scenario-based simulation.
- FastAPI backend development.
- Building interactive React and TypeScript dashboards.
- Translating ML predictions into business-oriented insights.

## 13. Project Links

GitHub Repository:
https://github.com/Akshat-vishwakarm/supply_guard_2.0

Live Demo:
https://supply-guard-2-0.vercel.app/

## 14. Future Improvements

Potential improvements include:

- Integration with real-time shipping and logistics data.
- Improved model monitoring.
- More advanced network propagation analysis.
- Additional scenario configurations.
- Model explainability.
- Validation against real operational outcomes.

## 15. Important Data Disclaimer

Supply Guard 2.0 is a prototype that uses constructed or synthetic supply chain datasets.

Its predictions, freight rates and disruption estimates are experimental model outputs and are not validated real-world forecasts.

Estimated exposure figures should not be interpreted as actual financial losses, inventory stockouts or confirmed operational disruptions.