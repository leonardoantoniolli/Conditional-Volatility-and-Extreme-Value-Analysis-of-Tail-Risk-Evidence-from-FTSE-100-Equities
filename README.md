# Conditional Volatility and Extreme Value Analysis of Tail Risk: Evidence from FTSE 100 Equities

University project, MSc in Computational Finance, University of Padua — Quantitative Risk Management, A.Y. 2026/2027 (Prof. M. Caporin).

Conditional-volatility and extreme-value analysis of tail risk on 15 UK large-cap equities, with one-day Value-at-Risk (VaR) and Expected Shortfall (ES) forecasts and out-of-sample VaR backtesting.

## What it does

Daily closing prices (LSEG, in GBp) for 15 UK large-cap equities — AZN, SHEL, HSBA, ULVR, BP, GSK, REL, DGE, RIO, BATS, GLEN, LSEG, CPG, NG, LLOY — from October 2016 to September 2026, plus an equally weighted portfolio of the 15 stocks (PORT). Log returns (×100) are split into an in-sample period (up to 30 September 2025) and an out-of-sample period (1 October 2025 – 30 September 2026).

The analysis covers:

1. **Descriptive analysis** — return distributions, ACF of returns and squared returns, correlations and rolling moments.
2. **Conditional volatility** — in-sample **GJR-GARCH(1,1)** and GARCH(1,1) per asset and for the portfolio, compared on log-likelihood, AIC and BIC; residual diagnostics (Ljung-Box, ARCH-LM).
3. **One-step-ahead VaR** — 1% VaR forecasts under a conditional Normal distribution (Case 1) and a conditional Student-t distribution (Case 2), from the GJR-GARCH volatility forecasts.
4. **Extreme Value Theory** — GEV fitted to block maxima and GPD fitted to peaks over threshold (POT) of the standardised losses, with extremal-index correction for clustering.
5. **EVT-GARCH VaR** — VaR forecasts combining the GJR-GARCH volatility forecasts with EVT tail quantiles (Cases 3–5: GEV with independence, GEV with extremal index, GPD).
6. **VaR backtesting** — out-of-sample comparison of the five VaR sequences: violation counts and rates, violation dates, and descriptive statistics.
7. **Expected Shortfall** — ES forecasts for the Normal and GPD cases, compared with the realised losses on violation days.

## Files

- `ftse100_tail_risk.py` — the full analysis (934 lines).
- `Report.pdf` — the full written report (PDF).
- `UK_DATA.xlsx` — daily prices for the 15 equities, sheet `Foglio2` (Date + 15 price columns).

Running the script creates a `figures/` folder with the plots, plus two figures in the working directory (`Fig_8_1_VaR_comparison.png`, `Fig_9_1_expected_shortfall.png`).

## Requirements

Python 3, with the libraries listed in `requirements.txt`:

- NumPy
- pandas (reads `UK_DATA.xlsx`; requires openpyxl as the Excel engine)
- Matplotlib
- SciPy
- arch
- statsmodels

## How to run

```bash
pip install -r requirements.txt
python ftse100_tail_risk.py
```

Run from the repository root so that `UK_DATA.xlsx` is found. The script prints the tables to the console and saves the figures to `figures/`.
