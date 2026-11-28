# Market Risk Studio

Market Risk Studio is a public-markets research prototype for comparing price behavior, screening for drawdown conditions, stress-testing assumptions, and organizing event diligence. It uses a NVIDIA governance and export-control case study to show how an analyst can separate company disclosures, government statements, media reporting, and unresolved allegations.

The app does not issue buy or sell instructions. Its dip-watch screen is a configurable rules flag, its anomaly model identifies unusual observations rather than causes, and its scenario heatmap is a mechanical sensitivity exercise rather than a valuation or price target.

## Features

- Compare adjusted price performance against peers and a market benchmark
- Track realized volatility, beta, drawdown, and 14-day RSI
- Use an Isolation Forest to flag unusual return, volatility, and volume sessions
- Configure drawdown and RSI thresholds for a transparent dip-watch screen
- Explore earnings and valuation-multiple shocks with a scenario heatmap
- Review a cited event register with source type and evidence status
- Run locally or package the app in Docker

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The default focus ticker is NVDA. The first view downloads public price history through `yfinance`; use a valid ticker and internet access. Price history is cached for 15 minutes.

## Run with Docker

```bash
docker build -t market-risk-studio .
docker run -p 8501:8501 market-risk-studio
```

Open `http://localhost:8501`.

## Stack

Python, Streamlit, yfinance, pandas, NumPy, Plotly, scikit-learn, Docker, GitHub Actions

## NVIDIA case sources

- [NVIDIA 8-K, November 12, 2026](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000082/nvda-20261111.htm) records the leadership transition.
- [U.S. Departments of Justice and Commerce, November 17, 2026](https://www.justice.gov/opa/pr/joint-statement-department-commerce-and-department-justice-megaspeed-investigation) describes the government investigation into Megaspeed and NVIDIA's stated June 2025 no-sell action.
- [NVIDIA release filed with the SEC, November 23, 2026](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000090/nov23pressrelease.htm) records the board's reinstatement decision, committee actions, and the company's statement that its independent investigation would continue.
- [Associated Press, November 24, 2026](https://apnews.com/article/7b0af450cb10c489ae00c51ae14af58a) reports continued scrutiny of board oversight.

The event register attributes claims to the named source and date. It is not a legal conclusion or a substitute for current filings and reporting.
