# Tunisia Climate Risk

Tools and an interactive Streamlit interface for exploring Tunisian neighborhoods, modeling climate hazard exposure, estimating insurance premiums, and evaluating risk mitigation options.

## Overview

- `data_loader.py` — Loads neighborhood geometries, climate indicators, hazard zones, elevation, and coastal distance data.
- `risk_model.py` — Trains a regression model (`xgboost` or `random_forest`) for expected loss and computes composite hazard scores and insurance premiums.
- `visualization.py` — Builds Folium maps and Plotly risk, premium, and mitigation charts.
- `streamlit_app.py` — Interactive web application for exploring risk scores, underwriting guidance, and mitigation ROI.
- `tests/` — Automated unit tests run with `pytest`.

## Setup & Run

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
