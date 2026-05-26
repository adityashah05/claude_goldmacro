"""Self-documenting metadata for each agent.

Surfaced via /api/agent_docs and shown in the frontend drill-down modal.
Keep these plain-English so a trader can understand without reading code.
"""

AGENT_DOCS: dict[str, dict] = {
    "technical": {
        "title": "Technical (Daily)",
        "what": "Reads daily OHLC of gold (GC=F) and looks for momentum + breakout setups, confirmed by trend strength.",
        "sub_signals": [
            ("RSI(14)", "Overbought/oversold zone. >70 fades down, <30 fades up; otherwise (RSI-50)*2."),
            ("MACD histogram", "Sign + acceleration vs prior bar. Captures momentum shifts."),
            ("20-day breakout", "Score scaled by ATR. Above 20d high = bullish; below 20d low = bearish."),
            ("ADX(14) + DI", "Trend strength. >25 = trending, >40 = strong. Direction from +DI vs -DI."),
            ("Bollinger Band squeeze", "Low BB-bandwidth percentile = compression. Boosts confidence when breakout fires."),
        ],
        "formula": "score = 0.65×mean(rsi,macd,breakout) + 0.35×ADX_signed. Confidence rises with agreement; bonus when ADX>30 + breakout, or squeeze + breakout.",
        "best_horizon": "1W",
    },
    "intraday": {
        "title": "Intraday Technical (1h)",
        "what": "Same logic as daily technical, but on 1-hour bars. Most relevant for active traders.",
        "sub_signals": [
            ("1h RSI(14)", "Short-cycle momentum extremes."),
            ("1h MACD histogram", "1h trend acceleration."),
            ("20/50-bar breakout", "20-bar ≈ 3 trading days; 50-bar ≈ 1 trading week."),
        ],
        "formula": "Same as Technical but on 1h bars. Drives the 1W meter most heavily.",
        "best_horizon": "1W",
    },
    "moving_avg": {
        "title": "Moving Average Trend",
        "what": "Trend posture from MA stack, slope, golden/death cross, and Fibonacci MA ribbon (8/13/21/34/55) alignment.",
        "sub_signals": [
            ("Stack order", "Bullish if price > MA20 > MA50 > MA200; bearish if reverse. Scored ±60."),
            ("MA50 slope (10d)", "Direction of intermediate trend, normalized by price. ±40."),
            ("Golden/death cross", "Detected if 50/200 crossed in last 20 sessions. ±30."),
            ("Ribbon (8/13/21/34/55)", "Fully aligned = strong trend confirmation. ±25."),
            ("ATR distance from 200DMA", "Stretch warning if > 5 ATRs from 200DMA — mean reversion risk."),
        ],
        "formula": "score = stack + slope + cross + ribbon. Confidence boosted by ribbon alignment, dampened by stretch.",
        "best_horizon": "1M",
    },
    "rates": {
        "title": "Rates, Real Yield & Dollar",
        "what": "The strongest driver of gold: real yields (nominal - inflation expectations). We proxy via TIP ETF for real yields, plus 10Y nominal and DXY.",
        "sub_signals": [
            ("TIP ETF change (20d)", "Inversely tracks real yields. Rising TIP = falling real yields = strongly bullish gold. ±100. Weight 45%."),
            ("US 10Y nominal change (20d)", "~0.25pp move = strong signal. Inverse to gold. Weight 30%."),
            ("DXY change (20d)", "~2% move = strong signal. Inverse to gold. Weight 25%."),
        ],
        "formula": "score = 0.45×real_yield + 0.30×nominal + 0.25×dxy. Confidence scales with how many of the 3 align.",
        "best_horizon": "1M",
    },
    "cftc": {
        "title": "CFTC Positioning (Specs + Commercials)",
        "what": "Weekly COT report. Tracks both speculative Managed Money AND Producer/Merchant (commercial hedger) positioning — and the divergence between them.",
        "sub_signals": [
            ("MM net long position", "Hedge-fund speculative bias. Long - Short."),
            ("MM 3-year percentile", "Extreme positioning is contrarian: >90 fades, <10 buys."),
            ("4-week flow", "Direction of recent MM positioning change."),
            ("Commercial hedgers", "Smart-money producers/merchants. Higher net long pctile = bullish gold."),
            ("Smart-money divergence", "Specs piled in while commercials hedge hard = bearish (−20). Specs capitulate while commercials accumulate = bullish (+25)."),
        ],
        "formula": "score = MM extreme + MM flow + commercial + divergence. Best signal when both groups disagree (commercials win historically).",
        "best_horizon": "1M",
    },
    "equity_corr": {
        "title": "Equity Correlation Regime",
        "what": "Compares gold's 5-day move to SPX and VIX. Detects whether gold is acting as safe haven, momentum chase, or being abandoned.",
        "sub_signals": [
            ("Gold up + SPX down + VIX up", "Classic safe-haven bid → strongly bullish."),
            ("Gold up + SPX up + corr>0.3", "Momentum/debasement chase → mildly bullish, fragile."),
            ("Gold down + SPX up + VIX down", "No fear bid → bearish."),
        ],
        "formula": "Discrete regime classifier on 5d returns and 30d/10d correlation delta.",
        "best_horizon": "1W",
    },
    "bond_yield": {
        "title": "Bond Yield Curve",
        "what": "Yield curve shape (3m/5y/10y/30y). Inverted curve and falling long-end = bullish gold (recession bid).",
        "sub_signals": [
            ("Curve state", "INVERTED/FLAT/NORMAL/STEEP. Inverted/flat = +40/+20."),
            ("10Y change (20d)", "Falling 10Y nominal = bullish gold."),
            ("30Y change (20d)", "Falling long-end (lower term premium) = bullish."),
        ],
        "formula": "score = invert + 10Y_inverse + 30Y_inverse. Free yfinance ^IRX/^FVX/^TNX/^TYX feeds.",
        "best_horizon": "1M",
    },
    "physical_demand": {
        "title": "Physical / ETF Demand Proxy",
        "what": "Investor demand via GLD/IAU (ETF flow proxy). Note: WGC central-bank flows are quarterly and not in this free read.",
        "sub_signals": [
            ("5d flow proxy", "Sum of (daily return × volume z-score). Accumulation = bullish."),
            ("20d GLD trend", "Price trend in the largest gold ETF."),
            ("GLD/IAU gap", "Performance divergence flags concentration in one product."),
        ],
        "formula": "score = flow_score + trend_score. Add WGC data manually if you have a feed.",
        "best_horizon": "1M",
    },
    "top_bottom": {
        "title": "Top/Bottom Detector (Contrarian)",
        "what": "Specifically designed to FIGHT trend agents at extremes. Outputs strong contrarian signal only when conditions are stretched. Stays quiet (near zero, low confidence) in normal markets.",
        "sub_signals": [
            ("Stretch from 200DMA (ATR units)", ">4 ATR = stretched, >7 = extreme. Negative score (sell) when price too far above 200DMA; positive when too far below."),
            ("RSI divergence", "Bearish: price makes new high but RSI doesn't (top warning). Bullish: price makes new low but RSI doesn't (bottom warning)."),
            ("Bollinger %B", ">1 = above upper band (overbought); <0 = below lower (oversold)."),
            ("Volume climax", "Volume z-score >2 combined with strong 2-day price move = exhaustion/blow-off."),
        ],
        "formula": "score = stretch + divergence + bb + climax. Confidence is LOW unless |score| > 25 — keeps the agent quiet in normal trends, loud at turning points. Added because the trend agents systematically missed the Jan 2026 ATH.",
        "best_horizon": "1W",
    },
    "geopolitics": {
        "title": "Geopolitics & Macro News",
        "what": "Last 24h English news headlines from GDELT scored by FinBERT and classified into 16 gold-relevant themes.",
        "sub_signals": [
            ("Theme matching", "war/crisis, rate_dovish/hawkish, dollar_strong/weak, central_bank_buying, etc."),
            ("FinBERT sentiment", "Probabilities for positive/negative/neutral per headline."),
            ("Theme × intensity", "Theme sign × FinBERT confidence."),
        ],
        "formula": "score = mean over headlines of (theme_sign × intensity). Fallback uses inverse-FinBERT for unmatched headlines (market-positive ≈ gold-bearish).",
        "best_horizon": "1W",
    },
}
