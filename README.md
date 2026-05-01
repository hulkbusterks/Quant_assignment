# Quant Risk Engine

This project implements a compact risk engine for a $1,000,000 3-stock technology portfolio:

- AAPL: 40%
- GOOGL: 35%
- MSFT: 25%

It pulls daily market data from Yahoo Finance, computes daily log returns, and reports portfolio Value-at-Risk, stress tests, and a rolling backtest. The repository also includes a simple Streamlit dashboard for interactive review.

The interview-tunable inputs now live in a dedicated config object in `config.py` instead of being hard-coded module constants. That makes it easy to change tickers, weights, portfolio value, confidence levels, lookback window, Monte Carlo simulation count, backtest window, and correlation-spike level during a live discussion.

## Project Structure

- `data.py`: fetches and cleans market data, then computes daily log returns
- `config.py`: central risk-engine inputs and validation
- `risk.py`: historical VaR, parametric VaR/CVaR, Monte Carlo VaR, and rolling backtesting
- `scenarios.py`: deterministic stress scenarios and correlation-spike VaR
- `main.py`: command-line orchestration and summary tables
- `app.py`: Streamlit dashboard
- `tests/test_risk_engine.py`: focused unit tests for risk and scenario logic

## Methods Implemented

### Historical Simulation VaR

Portfolio returns are constructed from the weighted daily asset return series. Historical VaR uses the empirical lower-tail quantile of the portfolio return distribution and converts that return into a dollar loss.

### Parametric Variance-Covariance VaR

Parametric VaR assumes daily returns follow a multivariate normal distribution.

$$
\mu_p = w^T\mu
$$

$$
\sigma_p = \sqrt{w^T\Sigma w}
$$

where $w$ is the weight vector, $\mu$ is the mean asset return vector, and $\Sigma$ is the covariance matrix. The implementation also reports Expected Shortfall (CVaR) under the same normality assumption.

CVaR is implemented in `risk.py` on the shared `VarResult` object for all three methods. The historical and Monte Carlo methods use empirical tail averages, while the parametric method uses the closed-form normal Expected Shortfall formula.

### Monte Carlo VaR

Monte Carlo VaR simulates 10,000 one-day return scenarios from the empirical mean vector and covariance matrix, then extracts VaR from the simulated portfolio P&L distribution.

## Stress Tests

- `2008 Shock`: AAPL -8%, GOOGL -7%, MSFT -6%
- `Tech Drawdown`: all three stocks -10%
- `Correlation Spike`: pairwise correlations forced to 0.85 while preserving standalone volatility, then Parametric VaR is recomputed

The correlation-spike logic is implemented in `scenarios.py` via `correlation_spike_var(...)`. It is surfaced in two places:

- command-line output under `CORRELATION SPIKE SCENARIO`
- dashboard table titled `Correlation Spike Scenario`

## Backtesting

The rolling backtest uses a 250-day window to estimate 1-day VaR(95) and counts breaches where realized next-day loss exceeds predicted VaR. The expected breach rate is approximately 5%.

## Data Handling And Assumptions

- Data source: Yahoo Finance via `yfinance`
- Price field: adjusted close when available, otherwise close
- Small price gaps are forward-filled before log-return calculation
- Tickers with excessive missing history raise a `DataIngestionError`
- Parametric VaR and CVaR assume multivariate normal returns
- VaR is reported as a positive loss number

## Setup

Validated package pins in this repository target Python 3.14.

```bash
pip install -r requirements.txt
```

## Run

Command-line engine:

```bash
python main.py
```

Dashboard:

```bash
python -m streamlit run app.py
```

Unit tests:

```bash
python -m unittest discover -s tests -v
```

## Sample Output

The exact values move over time because Yahoo Finance data updates daily. A recent validated run produced results in the following ranges:

- 95% 1-day VaR: about $24.5k to $25.3k across methods
- 99% 1-day VaR: about $34.4k to $38.9k across methods
- 95% CVaR: about $30.8k to $34.4k across methods
- 99% CVaR: about $38.8k to $48.5k across methods
- 2008-style stress shock: -7.15% or -$71,500
- Tech drawdown stress shock: -10.00% or -$100,000
- Correlation spike scenario: roughly +$2.8k to +$4.1k incremental VaR versus the base parametric case
- Rolling backtest breach rates: about 5.3% historical and 5.7% parametric versus 5.0% expected

This is the behavior you want to see: all VaR methods are in the same ballpark, historical VaR is slightly more conservative in the tail, and the correlation-spike scenario shows a clear loss of diversification benefit.

## Interpretation

- Higher VaR implies larger one-day downside exposure.
- CVaR is larger than VaR because it measures the average severity of tail losses beyond the VaR threshold.
- A higher correlation-spike VaR indicates sensitivity to diversification breakdown.
- Backtest breach rates materially above 5% suggest the VaR model is underestimating downside risk.