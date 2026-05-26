# Gold Macro/Micro Dashboard

A multi-agent technical-analysis dashboard for gold (XAU/USD). Inspired by TradingView's technicals page but with forecast horizons (next week / month / 6 months / year) instead of candle timeframes, plus a walk-forward backtest, Monte Carlo forecast bands, and top/bottom exhaustion detectors validated on historical tops.

**Status:** Production-ready single-user dashboard. ~3,000 lines of Python + React. Backtested 2023-2026.

---

## What you get

- **4 forecast gauges** (TradingView-style): Next week / Next month / Next 6 months / Next year — each showing a -100..+100 score and BUY/SELL/NEUTRAL verdict
- **3 trading strategies** with empirical Sharpe ratios:
  - **Simple (3 agents)** ⭐ — moving_avg + physical_demand + bond_yield · 1M Sharpe **0.94**, 6M Sharpe **0.83**, 6M max DD **−1.41%**
  - Minimal (2 agents) — moving_avg + bond_yield · 1M Sharpe 0.88
  - Full (10 agents) — for context; worse than Simple on every metric
- **Top + Bottom signal detectors** — multi-factor exhaustion. The Top detector caught **6/6 trending-market tops** in the last 5 years (incl. the Jan 2026 ATH at $5318) with 14-21 days of lead time
- **Monte Carlo forecast bands** — 1M/3M/6M/1Y projections with drift biased by the brain signal
- **Walk-forward backtest** — 2023-01 to today, daily evaluations, with 5% trailing stop
- **Signal replay** — pick any historical date, see what the model said and what gold actually did
- **TradingView side-by-side** — live TV signals across all candle timeframes (1m–1M) for comparison
- **Regime accuracy panel** — month-by-month bull/bear/sideways verdict per year
- **Live news from GDELT** + sentiment scored locally with FinBERT
- **Catalyst calendar** — FOMC, CPI, PCE, NFP dates with gold-direction notes
- **Browser notifications** when signals flip direction or detectors fire

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│  10 specialist agents  (each outputs -100..+100)     │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐  │
│  │ technical    │ │ moving_avg ⚡│ │ rates        │  │
│  │ intraday     │ │ physical    │ │ bond_yield ⚡│  │
│  │              │ │ demand ⚡    │ │              │  │
│  └──────────────┘ └──────────────┘ └──────────────┘  │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐  │
│  │ cftc         │ │ equity_corr  │ │ top_bottom   │  │
│  └──────────────┘ └──────────────┘ └──────────────┘  │
│  ┌──────────────┐                                    │
│  │ geopolitics  │ (FinBERT + GDELT)                  │
│  └──────────────┘                                    │
│         ↓                                            │
│  ┌──────────────────────────────────┐                │
│  │  Regime Classifier               │                │
│  │  (SAFE_HAVEN / RISK_ASSET /      │                │
│  │   INFLATION_HEDGE / MIXED)       │                │
│  └──────────────────────────────────┘                │
│         ↓                                            │
│  ┌──────────────────────────────────┐                │
│  │  Brain Aggregator                │                │
│  │  - Simple mode (3 ⚡ drivers)    │                │
│  │  - Minimal mode (2 agents)       │                │
│  │  - Full mode (all 10)            │                │
│  │  - Regime-aware weighting        │                │
│  │  → 4 horizon meters              │                │
│  │    (1W / 1M / 6M / 1Y forward)   │                │
│  └──────────────────────────────────┘                │
│         ↓                                            │
│  ┌──────────────────────────────────┐                │
│  │  Top/Bottom Detectors (overlay)  │                │
│  │  6 conditions each, fires at 4+  │                │
│  └──────────────────────────────────┘                │
└──────────────────────────────────────────────────────┘
```

⚡ = "proven driver" agents — only ones with positive solo-Sharpe in the backtest.

---

## Quick start (local)

### Requirements
- macOS / Linux / WSL
- Python 3.11+
- Node 20+
- ~3GB disk (FinBERT model + Python deps)
- Internet (free APIs: yfinance, CFTC, GDELT, TradingView scanner)

### Setup
```bash
# Clone
git clone https://github.com/<you>/gold-dashboard.git
cd gold-dashboard

# Backend
cd backend
python3 -m venv .venv
source .venv/bin/activate          # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
pip install transformers torch     # for FinBERT (~2GB)

# Frontend
cd ../frontend
npm install
```

### Run
Open two terminals:

```bash
# Terminal 1 — Backend
cd backend
source .venv/bin/activate
uvicorn main:app --host 127.0.0.1 --port 8765
```

```bash
# Terminal 2 — Frontend
cd frontend
npm run dev -- --port 5174
```

Open http://localhost:5174

**First snapshot takes 10-15s** while FinBERT model is loaded (~440MB one-time download from Hugging Face).

### Run the backtest (optional)
```bash
cd backend
source .venv/bin/activate
python backtest.py
```
Walks day-by-day from 2023-01-01 to today, evaluating every 5 business days. Takes 2-5 minutes. Output stored in `backtest_result.json`; the dashboard's backtest panel reads from this file.

---

## URLs

| | URL | Purpose |
|---|---|---|
| Dashboard | http://localhost:5174 | Main UI |
| Backend health | http://127.0.0.1:8765/health | Sanity check |
| Live snapshot | http://127.0.0.1:8765/api/snapshot | All agents + 4 meters |
| Top signal | http://127.0.0.1:8765/api/top_signal | Top detector state |
| Bottom signal | http://127.0.0.1:8765/api/bottom_signal | Bottom detector state |
| Forecast bands | http://127.0.0.1:8765/api/forecast | Monte Carlo paths |
| Backtest | http://127.0.0.1:8765/api/backtest | Tearsheet from cached run |
| Signal replay | http://127.0.0.1:8765/api/replay | Per-date historical signals |
| Regime accuracy | http://127.0.0.1:8765/api/regime_accuracy | Bull/bear hit-rate per year |
| TradingView | http://127.0.0.1:8765/api/tradingview | TV signals across all timeframes |
| Agent docs | http://127.0.0.1:8765/api/agent_docs | Formula + sub-signals per agent |
| Chart data | http://127.0.0.1:8765/api/chart | OHLC for chart panel |
| Snapshot history | http://127.0.0.1:8765/api/history | Last 120 snapshots (sparklines) |

---

## The 10 agents

| Agent | What it tracks | Source | Driver? |
|---|---|---|---|
| **technical** | RSI(14), MACD-hist, 20-day breakout, ADX(14), BB squeeze | yfinance daily | |
| **intraday** | Same as technical but on 1-hour bars | yfinance 1h | |
| **moving_avg** ⚡ | 20/50/200 DMA stack + slope + golden/death cross + Fibonacci ribbon (8/13/21/34/55) + stretch warning | yfinance daily | ⚡ |
| **rates** | US 10Y (^TNX) + DXY + TIP ETF as real-yield proxy | yfinance | |
| **cftc** | Managed Money net long + commercial hedgers + smart-money divergence | CFTC Socrata public API | |
| **equity_corr** | Gold-vs-SPX correlation, VIX regime | yfinance | |
| **bond_yield** ⚡ | 3m/5y/10y/30y curve shape + inversion + long-end change | yfinance | ⚡ |
| **physical_demand** ⚡ | GLD/IAU ETF flow proxy via volume z-score × return | yfinance | ⚡ |
| **top_bottom** | Stretch ATR + RSI divergence + BB %B (contrarian, only fires at extremes) | yfinance daily | |
| **geopolitics** | GDELT 24h news headlines scored by FinBERT, 16 themes | GDELT + FinBERT local | |

**Why only 3 drivers?** Per-agent solo backtest showed that 7 of the 10 agents have *negative* Sharpe when used alone. They add noise, not signal. Keep them as *context* (visible in Full mode + drill-downs) but the brain's meters should use only the 3 proven drivers.

---

## Top Signal Detector

Designed as a defensive overlay on top of the trend-following system. The trend agents systematically miss tops — they're long into every blow-off. The top detector compensates.

**6 conditions:**
1. Stretched ≥ 5 ATR above 200DMA
2. RSI ≥ 72 OR bearish divergence (price higher high, RSI lower high)
3. Bollinger %B ≥ 1.0 (above upper band) in last 5 sessions
4. Sustained rally: ≥ 20/30 days above MA50 AND ≥ 15% off 90-day low
5. Momentum slowdown: 10-day ROC < 50% of 30-day ROC
6. Volume climax: volume z-score ≥ 1.5 with range expansion

**Fires when 4 or more are true.** Validated on 5 years of data:

| Top date | Price | First fired | Lead time |
|---|---|---|---|
| 2023-01-25 | $1941 | 2023-01-11 | 14 days |
| 2024-05-20 | $2434 | 2024-05-17 | 3 days |
| 2024-10-30 | $2788 | 2024-10-16 | 14 days |
| 2025-05-06 | $3411 | 2025-04-15 | 21 days |
| 2025-10-20 | $4336 | 2025-09-29 | 21 days |
| **2026-01-29 ATH $5318** | $5318 | 2026-01-12 | **17 days** |

**Recall: 100% on trending-market tops · Precision: 33%** (for every real top, ~3 fires).

A symmetric Bottom Detector exists for buy-the-dip identification using mirrored conditions.

---

## Backtest results (5% trailing stop, threshold 25, walk-forward)

| Mode | 1M Sharpe | 1M Hit % | 6M Sharpe | 6M Hit % | 6M Max DD | 6M Rolled equity |
|---|---|---|---|---|---|---|
| **Simple (3) ⭐** | **0.94** | **57.7%** | **0.83** | **60.2%** | **−1.41%** | **1.579x** |
| Minimal (2) | 0.88 | 56.2% | 0.81 | 58.7% | −5.95% | 1.428x |
| Full (10) | 0.35 | 51.1% | 0.73 | 59.7% | −3.77% | 1.194x |

**Key takeaway:** Simple is the sweet spot. Fewer agents = clearer signal. Don't go lower than 3 (Minimal hurts every metric).

---

## Forecast horizons (NOT TradingView's "timeframes")

| Our gauge | What it means |
|---|---|
| Next week | Forecast for next ~5 trading days |
| Next month | Forecast for next ~21 trading days |
| Next 6 months | Forecast for next ~126 trading days |
| Next year | Forecast for next ~252 trading days |

⚠ **Do not confuse with TradingView.** TV's "1M" = analysis using *monthly candles* (long-term structure). Our "Next month" = forecast for the *next 30 days*. They can disagree:
- Long-term (TV monthly) bullish + Short-term (our 1M) bearish = pullback in an uptrend → buyable dip
- Use the horizon that matches your holding period

The dashboard renders both side-by-side so you have full context.

---

## File layout

```
gold-dashboard/
├── backend/
│   ├── main.py                  FastAPI app — all endpoints
│   ├── agents/
│   │   ├── base.py              AgentSignal dataclass + abstract Agent
│   │   ├── data.py              yfinance loader (live + backtest modes)
│   │   ├── technical.py         RSI/MACD/breakout/ADX/BB squeeze
│   │   ├── intraday.py          Same on 1h bars
│   │   ├── moving_avg.py ⚡     MA stack + ribbon + cross + stretch
│   │   ├── rates.py             10Y/DXY/TIP ETF
│   │   ├── cftc.py              CFTC COT — Managed Money + commercials
│   │   ├── equity_corr.py       Gold vs SPX vs VIX
│   │   ├── bond_yield.py ⚡     3m/5y/10y/30y curve
│   │   ├── physical_demand.py ⚡ GLD/IAU flow proxy
│   │   ├── top_bottom.py        Contrarian extreme detector (-100..+100)
│   │   └── geopolitics.py       GDELT + FinBERT theme scoring
│   ├── brain/
│   │   ├── regime.py            Regime classifier (4 regimes)
│   │   └── aggregator.py        Horizon weights + meter compute
│   ├── top_signal.py            Multi-factor Top/Bottom detectors (binary, 6 conds)
│   ├── tradingview.py           Live TV signal fetcher
│   ├── forecast.py              Monte Carlo (signal-conditioned drift)
│   ├── backtest.py              Walk-forward + tearsheet (Simple/Minimal/Full)
│   ├── solo_backtest.py         Per-agent solo Sharpe analysis
│   ├── optimizer.py             Weight optimizer from correlations
│   ├── history.py               JSONL snapshot log
│   ├── agent_docs.py            Static formula docs (drill-down modal source)
│   ├── calendar_events.py       Hardcoded macro catalyst calendar
│   ├── validate_top_signal.py   Top detector recall/precision validator
│   ├── requirements.txt
│   ├── .env.example             Phase-C optional keys (NOT REQUIRED)
│   └── .gitignore
└── frontend/
    ├── src/
    │   ├── App.jsx              Main dashboard (gauges, tables, panels)
    │   ├── App.css              Dark theme
    │   ├── Gauge.jsx            SVG half-circle gauge (TV-style)
    │   ├── Sparkline.jsx        Inline SVG sparkline
    │   ├── index.css
    │   └── main.jsx
    ├── package.json
    └── vite.config.js
```

---

## Configuration

### Switch the default strategy
Edit `frontend/src/App.jsx`:
```js
const [meterMode, setMeterMode] = useState(() => {
  try { return localStorage.getItem(LS_METER_MODE) || "simple"; } catch { return "simple"; }
});
```
Change `"simple"` to `"minimal"` or `"full"` to change default.

### Tune top-detector sensitivity
Edit `backend/top_signal.py`:
```python
def detect_top(ticker: str = "GC=F", threshold: int = 4):
```
Lower threshold (e.g. 3) → more sensitive (more false fires, higher recall).
Higher threshold (e.g. 5) → less sensitive (cleaner, may miss some).

### Change trailing stop
Edit `backend/backtest.py`:
```python
TRAILING_STOP_PCT = 0.05  # 5%
USE_TRAILING_STOP = True
```

### Adjust horizon weights
Edit `backend/brain/aggregator.py` — `SIMPLE_HORIZON_WEIGHTS`, `MINIMAL_HORIZON_WEIGHTS`, or `HORIZON_WEIGHTS`.

---

## Known limitations

1. **Trend follower at heart.** Catches established trends well, *cannot call tops in real time*. That's why we layered the top detector on top.
2. **First snapshot is slow.** FinBERT model loads on first call (~10-15s). Subsequent snapshots are sub-second.
3. **News quality depends on GDELT.** Free source has occasional noise; some headlines get classified as wrong theme (e.g. "peace deal" can flip bullish gold via safe-haven keyword).
4. **CFTC data is weekly.** Updated Friday for Tuesday positioning. Stale during the week.
5. **Top detector precision is 33%.** For every real top warning, ~2 are false alarms. Use as exit overlay with trailing stop, not as a flip-short signal.
6. **No central-bank physical buying.** WGC quarterly data not on a free API; the physical_demand agent uses GLD/IAU as a proxy.
7. **One-position-at-a-time backtest.** The "rolled equity" assumes you hold one position per horizon at a time. Not levered, no overlapping bets. Realistic for a single account.

---

## Extending the system

### Adding a new agent
1. Create `backend/agents/my_agent.py` extending `Agent`, implementing `run()` to return an `AgentSignal`
2. Register in `backend/main.py` `AGENTS = [...]`
3. Add weights to `HORIZON_WEIGHTS` in `backend/brain/aggregator.py`
4. Add an entry to `backend/agent_docs.py` for the drill-down modal
5. Restart backend

### Adding a new horizon
1. Add to `HOLD_DAYS` in `backend/backtest.py`
2. Add to `HORIZON_WEIGHTS` (and `SIMPLE_HORIZON_WEIGHTS`, `MINIMAL_HORIZON_WEIGHTS`) in `backend/brain/aggregator.py`
3. Add display label to `HORIZON_LABEL` in `frontend/src/App.jsx`
4. Restart backend, rebuild frontend

### Adding a new ticker (e.g. silver, oil)
The agents are mostly gold-specific (CFTC uses contract `088691` for COMEX gold). For another asset, you'd duplicate `agents/` with the right symbols and CFTC contract codes. Most of the brain/aggregator code is asset-agnostic.

---

## Phase C — optional API keys

Not required to run, but unlock additional features:

| Key | Used by | Cost | Get it at |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | Future: Claude-scored news (better than FinBERT for nuance) | Pay-as-you-go (~$0.20/day at 1-min refresh) | https://console.anthropic.com |
| `FRED_API_KEY` | Future: MacroPolicyAgent upgrade (real CPI/PCE/Fed funds) | Free | https://fred.stlouisfed.org/docs/api/api_key.html |
| `NEWS_API_KEY` | Alternative to GDELT | Free tier 100/day | https://newsapi.org/register |

Copy `backend/.env.example` to `backend/.env` and fill in. None are currently wired in (FinBERT + GDELT + yfinance + CFTC public API are sufficient).

---

## Credits

- **yfinance** — historical and live price data
- **CFTC Socrata API** — public COT positioning data
- **GDELT Project** — free news headline feed
- **FinBERT (ProsusAI)** — financial sentiment model
- **TradingView scanner API** — live signal comparison
- **Recharts** — charts
- **FastAPI + uvicorn** — backend
- **Vite + React** — frontend

---

## License

For personal use. Not financial advice. Past performance does not guarantee future results. The model is a trend follower with a multi-factor exhaustion overlay — it works well in trending markets and gets caught at major regime changes. Always combine with proper risk management (trailing stops, position sizing).
