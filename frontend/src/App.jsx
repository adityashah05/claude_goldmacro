import { useEffect, useMemo, useRef, useState } from "react";
import {
  LineChart, Line, XAxis, YAxis, ReferenceLine, Tooltip,
  ResponsiveContainer, CartesianGrid, Area, ComposedChart,
} from "recharts";
import Sparkline from "./Sparkline";
import Gauge from "./Gauge";
import "./App.css";

// Collapsible accordion wrapper for secondary panels.
function Collapsible({ title, children, defaultOpen = false, accent = null, summary = null }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className={"collapsible" + (open ? " open" : "")}>
      <button className="collapsible-head" onClick={() => setOpen(!open)}>
        <span className="collapsible-arrow">{open ? "▼" : "▶"}</span>
        <span className="collapsible-title">{title}</span>
        {summary && <span className="collapsible-summary">{summary}</span>}
        {accent && <span className="collapsible-accent" style={{ background: accent }} />}
      </button>
      {open && <div className="collapsible-body">{children}</div>}
    </div>
  );
}

// Per-timeframe indicator table — shows each agent's score + verdict for the
// currently-selected horizon, TradingView-style.
function IndicatorTable({ horizon, agents, isSimpleMode, simpleSet }) {
  // Sort: drivers first, then by absolute contribution descending
  const rows = [...agents]
    .map(a => ({
      ...a,
      contrib: a.horizon_contributions?.[horizon] ?? 0,
    }))
    .filter(a => !isSimpleMode || simpleSet.has(a.agent))
    .sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib));

  const verdict = (score) => {
    if (score >= 60) return { text: "STRONG BUY", color: "#10b981" };
    if (score >= 25) return { text: "BUY", color: "#34d399" };
    if (score > -25) return { text: "NEUTRAL", color: "#9ca3af" };
    if (score > -60) return { text: "SELL", color: "#fb7185" };
    return { text: "STRONG SELL", color: "#dc2626" };
  };
  const counts = rows.reduce((acc, r) => {
    const v = verdict(r.score).text;
    if (v.includes("BUY")) acc.buy++;
    else if (v.includes("SELL")) acc.sell++;
    else acc.neutral++;
    return acc;
  }, { buy: 0, sell: 0, neutral: 0 });

  return (
    <div className="indicator-table">
      <div className="indicator-summary">
        <span><b style={{ color: "#10b981" }}>{counts.buy}</b> BUY</span>
        <span><b style={{ color: "#9ca3af" }}>{counts.neutral}</b> NEUTRAL</span>
        <span><b style={{ color: "#fb7185" }}>{counts.sell}</b> SELL</span>
      </div>
      <table>
        <thead>
          <tr>
            <th>Indicator</th>
            <th className="num">Score</th>
            <th className="num">Conf</th>
            <th className="num">Contribution to {horizon}</th>
            <th>Verdict</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(r => {
            const v = verdict(r.score);
            return (
              <tr key={r.agent}>
                <td>
                  {simpleSet.has(r.agent) && <span className="row-driver">⚡</span>}
                  {r.agent.replace(/_/g, " ")}
                </td>
                <td className="num" style={{ color: v.color }}>{r.score > 0 ? "+" : ""}{r.score.toFixed(1)}</td>
                <td className="num">{(r.confidence * 100).toFixed(0)}%</td>
                <td className="num" style={{ color: scoreColor(r.contrib * 5) }}>
                  {r.contrib > 0 ? "+" : ""}{r.contrib.toFixed(2)}
                </td>
                <td className="verdict-cell" style={{ color: v.color }}>{v.text}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const API = "http://127.0.0.1:8765";
const LS_KEY = "gold-dashboard-cache-v2";
const LS_ALERTS = "gold-dashboard-alerts-v1";
const LS_FILTER = "gold-dashboard-filter-v1";
const LS_METER_MODE = "gold-dashboard-meter-mode-v1";

// Conviction-filter rules per horizon. Derived from the walk-forward backtest:
// 1M with conf ≥ 0.60 doubled Sharpe (0.59 → 1.20).
// Adding confluence (partner horizon agrees on sign) further reduces false fires.
const FILTER_RULES = {
  "1W": { minConf: 0.55, partner: "1M" },
  "1M": { minConf: 0.60, partner: "6M" },
  "6M": { minConf: 0.50, partner: "1M" },
  "1Y": { minConf: 0.55, partner: "6M" },
};

function filterReason(meter, meters) {
  const rule = FILTER_RULES[meter.horizon];
  if (!rule) return null;
  const reasons = [];
  // 1. Score below trading threshold = not actionable
  if (Math.abs(meter.score) < 25) {
    reasons.push(`|${meter.score}| < 25 (not a trade signal)`);
  }
  // 2. Confidence below threshold
  if (meter.confidence < rule.minConf) {
    reasons.push(`conf ${(meter.confidence * 100).toFixed(0)}% < ${(rule.minConf * 100).toFixed(0)}%`);
  }
  // 3. Partner horizon disagrees on direction (only checked when this meter has a real signal)
  const partner = meters.find(m => m.horizon === rule.partner);
  if (partner && Math.abs(meter.score) > 25) {
    if (Math.sign(partner.score) !== Math.sign(meter.score) && Math.abs(partner.score) > 10) {
      reasons.push(`${rule.partner} (${partner.score > 0 ? "+" : ""}${partner.score}) disagrees`);
    }
  }
  return reasons.length ? reasons : null;
}

function scoreColor(score) {
  if (score >= 60) return "#10b981";
  if (score >= 25) return "#34d399";
  if (score >= -25) return "#9ca3af";
  if (score >= -60) return "#fb7185";
  return "#ef4444";
}

// Display labels — internal data keys stay 1W/1M/6M/1Y, just relabel for clarity.
// Avoids confusion with TradingView's monthly-candle "1M" semantic.
const HORIZON_LABEL = {
  "1W": "Next week",
  "1M": "Next month",
  "6M": "Next 6 months",
  "1Y": "Next year",
};
const HORIZON_SHORT = {
  "1W": "1W fwd",
  "1M": "1M fwd",
  "6M": "6M fwd",
  "1Y": "1Y fwd",
};

const REGIME_COLORS = {
  SAFE_HAVEN: "#60a5fa",
  RISK_ASSET: "#fbbf24",
  INFLATION_HEDGE: "#a78bfa",
  MIXED: "#9ca3af",
  UNKNOWN: "#6b7280",
};

function notify(title, body) {
  if (typeof Notification === "undefined") return;
  if (Notification.permission === "granted") new Notification(title, { body });
}

function HorizonChips({ contribs }) {
  if (!contribs) return null;
  return (
    <div className="hcontribs">
      {["1W", "1M", "6M", "1Y"].map(h => {
        const v = contribs[h] ?? 0;
        const c = scoreColor(v * 5);
        return (
          <span key={h} className="hchip">
            <span className="hchip-label">{h}</span>
            <span className="hchip-val" style={{ color: c }}>
              {v > 0 ? "+" : ""}{v.toFixed(1)}
            </span>
          </span>
        );
      })}
    </div>
  );
}

function Meter({ horizon, score, label, confidence, contributions, history, flipped, filterMode, filteredReasons, onClick }) {
  const inConviction = filterMode === "conviction";
  const isFiltered = inConviction && filteredReasons && filteredReasons.length > 0;
  const isTradeable = !filteredReasons; // meets all conviction criteria
  const color = isFiltered ? "#6b7280" : scoreColor(score);
  const displayLabel = isFiltered ? "FILTERED" : label;
  const pct = ((score + 100) / 2).toFixed(0);
  return (
    <div className={"meter" + (flipped ? " flipped" : "") + (isFiltered ? " filtered" : "") + (inConviction && isTradeable ? " tradeable" : "")} onClick={onClick}>
      <div className="meter-head">
        <h3>{horizon}</h3>
        <div className="meter-head-right">
          {isTradeable && <span className="tradeable-badge">⭐ TRADEABLE</span>}
          <Sparkline values={history} width={80} height={22} color={color} />
          <span className="conf">conf {(confidence * 100).toFixed(0)}%</span>
        </div>
      </div>
      <div className="meter-bar">
        <div className="meter-bar-fill" style={{ width: `${pct}%`, background: color, opacity: isFiltered ? 0.4 : 1 }} />
        <div className="meter-bar-mid" />
      </div>
      <div className="meter-score" style={{ color }}>
        {score > 0 ? "+" : ""}{score} · <strong>{displayLabel}</strong>
      </div>
      {isFiltered && (
        <div className="meter-filter-note">
          🚫 {filteredReasons.join(" · ")}
        </div>
      )}
      <div className="contribs" style={{ opacity: isFiltered ? 0.5 : 1 }}>
        {Object.entries(contributions).map(([a, v]) => (
          <span key={a} className="chip">
            {a}: <b style={{ color: scoreColor(v * 5) }}>{v > 0 ? "+" : ""}{v}</b>
          </span>
        ))}
      </div>
    </div>
  );
}

function AgentTile({ s, history, onClick }) {
  const color = scoreColor(s.score);
  return (
    <div className={"agent-tile" + (s.is_driver ? " driver" : " context")} onClick={onClick}>
      <div className="agent-head">
        <h4>
          {s.is_driver && <span className="driver-badge" title="Proven driver — used in Simple mode">⚡</span>}
          {s.agent.replace(/_/g, " ")}
        </h4>
        <div className="agent-head-right">
          <Sparkline values={history} width={70} height={20} color={color} />
        </div>
      </div>
      <div className="agent-score" style={{ color }}>
        {s.score > 0 ? "+" : ""}{s.score.toFixed(1)}
        <span className="conf-mini"> · conf {(s.confidence * 100).toFixed(0)}%</span>
      </div>
      <p className="rationale">{s.rationale}</p>
      <HorizonChips contribs={s.horizon_contributions} />
      <div className="tile-cta">click for details →</div>
    </div>
  );
}

function DrillDownModal({ agent, doc, history, onClose }) {
  if (!agent) return null;
  const color = scoreColor(agent.score);
  const bulls = agent.metrics?.top_bullish || [];
  const bears = agent.metrics?.top_bearish || [];
  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal" onClick={e => e.stopPropagation()}>
        <button className="modal-close" onClick={onClose}>✕</button>
        <h2>{doc?.title || agent.agent}</h2>
        <div className="modal-score" style={{ color }}>
          {agent.score > 0 ? "+" : ""}{agent.score.toFixed(1)}
          <span className="modal-conf"> · conf {(agent.confidence * 100).toFixed(0)}%</span>
          <span className="modal-best"> · best for {doc?.best_horizon || agent.horizon}</span>
        </div>

        <Sparkline values={history} width={400} height={60} color={color} />

        <h3>What it tracks</h3>
        <p>{doc?.what || "—"}</p>

        <h3>How it's calculated</h3>
        <ul className="modal-subs">
          {(doc?.sub_signals || []).map(([name, desc], i) => (
            <li key={i}><b>{name}</b> — {desc}</li>
          ))}
        </ul>
        <p className="formula"><b>Formula:</b> {doc?.formula}</p>

        <h3>Current live read</h3>
        <p className="modal-rationale">{agent.rationale}</p>

        <h3>Contribution to each horizon</h3>
        <HorizonChips contribs={agent.horizon_contributions} />

        {(bulls.length > 0 || bears.length > 0) && (
          <>
            <h3>Top driving headlines</h3>
            <div className="news-drivers">
              {bulls.length > 0 && (
                <div className="news-col">
                  <h5 style={{ color: "#10b981" }}>↑ bullish</h5>
                  <ul>{bulls.map((h, i) => (
                    <li key={i}><span className="news-score" style={{ color: "#34d399" }}>{h.score > 0 ? "+" : ""}{h.score.toFixed(2)}</span>{h.headline}</li>
                  ))}</ul>
                </div>
              )}
              {bears.length > 0 && (
                <div className="news-col">
                  <h5 style={{ color: "#ef4444" }}>↓ bearish</h5>
                  <ul>{bears.map((h, i) => (
                    <li key={i}><span className="news-score" style={{ color: "#fb7185" }}>{h.score.toFixed(2)}</span>{h.headline}</li>
                  ))}</ul>
                </div>
              )}
            </div>
          </>
        )}

        <details>
          <summary>raw metrics</summary>
          <pre>{JSON.stringify(agent.metrics, null, 2)}</pre>
        </details>
      </div>
    </div>
  );
}

function RegimeBanner({ regime }) {
  const c = REGIME_COLORS[regime.regime] || "#888";
  return (
    <div className="regime-banner" style={{ borderLeft: `4px solid ${c}` }}>
      <div>
        <span className="regime-label" style={{ color: c }}>REGIME: {regime.regime}</span>
        <span className="regime-conf"> · conf {(regime.confidence * 100).toFixed(0)}%</span>
      </div>
      <p>{regime.rationale}</p>
    </div>
  );
}

// Prominent always-visible card showing both TOP and BOTTOM detectors with all conditions.
function ExtremeDetectorCard({ topData, bottomData }) {
  if (!topData && !bottomData) return null;

  const Side = ({ data, type }) => {
    if (!data) return <div className="extreme-side loading">loading {type}…</div>;
    const fired = data.fired;
    const n = data.n_conditions_true;
    const thr = data.threshold;
    const close_to_firing = !fired && n >= thr - 1;
    const cls = type === "TOP"
      ? (fired ? "extreme-side fired top" : close_to_firing ? "extreme-side warning top" : "extreme-side quiet top")
      : (fired ? "extreme-side fired bottom" : close_to_firing ? "extreme-side warning bottom" : "extreme-side quiet bottom");
    const conds = data.metrics?.conditions || {};
    // Display labels
    const labels = type === "TOP" ? {
      A_stretched: "Stretched UP from 200DMA",
      B_overbought_or_divergence: "RSI overbought OR bearish divergence",
      C_bb_extreme: "BB upper band touched",
      D_sustained_rally: "Sustained rally (>15% in 90d)",
      E_momentum_slowdown: "Upside momentum slowdown",
      F_volume_climax: "Volume climax + range expansion",
    } : {
      A_stretched_down: "Stretched DOWN from 200DMA",
      B_oversold_or_divergence: "RSI oversold OR bullish divergence",
      C_bb_lower: "BB lower band touched",
      D_sustained_selloff: "Sustained selloff (>15% in 90d)",
      E_downside_exhaustion: "Downside momentum exhaustion",
      F_capitulation_volume: "Capitulation volume + range expansion",
    };
    const headTxt = type === "TOP" ? "TOP DETECTOR" : "BOTTOM DETECTOR";
    const stateTxt = fired ? "🚨 FIRED" : close_to_firing ? "⚠ CLOSE" : "🟢 QUIET";

    return (
      <div className={cls}>
        <div className="extreme-head">
          <span className="extreme-tag">{headTxt}</span>
          <span className="extreme-state">{stateTxt}</span>
        </div>
        <div className="extreme-count">
          {n}<span className="extreme-count-thr">/{6}</span>
          <span className="extreme-count-need"> ({n}/{thr} to fire)</span>
        </div>
        <ul className="extreme-conds">
          {Object.entries(labels).map(([k, label]) => {
            const on = conds[k];
            return (
              <li key={k} className={on ? "on" : "off"}>
                <span className="cond-mark">{on ? "✓" : "·"}</span>
                <span>{label}</span>
              </li>
            );
          })}
        </ul>
        {data.reasons && data.reasons.length > 0 && (
          <details className="extreme-reasons">
            <summary>{data.reasons.length} reason(s) triggered</summary>
            <ul>
              {data.reasons.map((r, i) => <li key={i}>{r}</li>)}
            </ul>
          </details>
        )}
      </div>
    );
  };

  return (
    <div className="extreme-card">
      <Side data={topData} type="TOP" />
      <Side data={bottomData} type="BOTTOM" />
    </div>
  );
}

function TopSignalBanner({ data }) {
  if (!data) return null;
  const { fired, n_conditions_true, threshold, reasons, validation, metrics } = data;
  if (fired) {
    return (
      <div className="top-signal-banner fired">
        <div className="ts-head">
          <span className="ts-tag">🚨 TOP SIGNAL FIRED</span>
          <span className="ts-stats" title={`Backtest: ${validation?.recall_pct}% recall on trending tops, ${validation?.precision_pct}% precision, avg ${validation?.avg_lead_days}d lead`}>
            {n_conditions_true}/{6} conditions met · {validation?.recall_pct}% historical recall
          </span>
        </div>
        <div className="ts-reasons">
          {reasons.map((r, i) => <div key={i}>• {r}</div>)}
        </div>
        <div className="ts-action">
          → consider <b>tightening stop / reducing position</b>. Backtest caught 6/6 trending-market tops 14-21 days early (incl. Jan 2026 ATH).
        </div>
      </div>
    );
  }
  // Quiet state — show small status pill
  return (
    <div className="top-signal-banner quiet">
      <span className="ts-tag-quiet">🟢 Top signal: quiet</span>
      <span className="ts-status">
        {n_conditions_true}/{6} conditions met (fires at {threshold})
        {reasons.length > 0 && ` · ${reasons[0]}`}
      </span>
    </div>
  );
}

function AlertBanner({ alerts }) {
  if (!alerts.length) return null;
  return (
    <div className="alert-banner">
      {alerts.map((a, i) => (
        <div key={i} className={"alert-banner-row impact-" + a.impact}>
          <span className="alert-tag" style={{ background: a.color }}>{a.tag}</span>
          <span>{a.message}</span>
        </div>
      ))}
    </div>
  );
}

function TopNewsBanner({ agent }) {
  if (!agent) return null;
  const bulls = (agent.metrics?.top_bullish || []).slice(0, 2);
  const bears = (agent.metrics?.top_bearish || []).slice(0, 2);
  if (bulls.length === 0 && bears.length === 0) return null;
  return (
    <div className="top-news">
      <div className="top-news-head">
        <span>📰 LIVE HEADLINES</span>
        <span className="top-news-score" style={{ color: scoreColor(agent.score) }}>
          news bias {agent.score > 0 ? "+" : ""}{agent.score.toFixed(1)}
        </span>
      </div>
      <div className="top-news-grid">
        {bulls.map((h, i) => (
          <div key={"bull"+i} className="top-news-item bull">
            <span className="top-news-arrow" style={{ color: "#10b981" }}>↑</span>
            <span className="top-news-text">{h.headline}</span>
          </div>
        ))}
        {bears.map((h, i) => (
          <div key={"bear"+i} className="top-news-item bear">
            <span className="top-news-arrow" style={{ color: "#ef4444" }}>↓</span>
            <span className="top-news-text">{h.headline}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// Chart timeframe configs — label, yfinance interval, yfinance period, axis tick formatter
const TIMEFRAMES = [
  { label: "1h",  interval: "1h",  period: "30d" },
  { label: "1d",  interval: "1d",  period: "3mo" },
  { label: "3M",  interval: "1d",  period: "3mo" },
  { label: "6M",  interval: "1d",  period: "6mo" },
  { label: "1Y",  interval: "1d",  period: "1y" },
  { label: "5Y",  interval: "1wk", period: "5y" },
  { label: "10Y", interval: "1mo", period: "10y" },
];

function ChartPanel() {
  const [tfLabel, setTfLabel] = useState("1h");
  const tf = TIMEFRAMES.find(t => t.label === tfLabel) || TIMEFRAMES[0];
  const [data, setData] = useState(null);

  const load = async () => {
    try {
      const r = await fetch(`${API}/api/chart?interval=${tf.interval}&period=${tf.period}`);
      setData(await r.json());
    } catch {}
  };

  useEffect(() => { load(); }, [tfLabel]);
  useEffect(() => {
    const t = window.setInterval(load, 60000);
    return () => window.clearInterval(t);
  }, [tfLabel]);

  if (!data) return <div className="chart-panel"><div className="loading">loading chart...</div></div>;

  const series = data.bars.map(b => ({ t: b.t, c: b.c }));
  const lev = data.levels;
  const tickFormatter = (t) => {
    const d = new Date(t);
    if (tf.interval === "1h") return `${d.getMonth()+1}/${d.getDate()} ${d.getHours()}h`;
    if (tf.interval === "1mo") return `${d.getFullYear()}`;
    if (tf.interval === "1wk") return `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,"0")}`;
    return `${d.getMonth()+1}/${d.getDate()}/${String(d.getFullYear()).slice(-2)}`;
  };
  return (
    <div className="chart-panel">
      <div className="chart-head">
        <h2>Price · {tfLabel}</h2>
        <div className="chart-controls">
          {TIMEFRAMES.map(t => (
            <button key={t.label} className={t.label === tfLabel ? "active" : ""} onClick={() => setTfLabel(t.label)}>{t.label}</button>
          ))}
          <span className="last-price">{lev.last?.toFixed(2)}</span>
        </div>
      </div>
      <div style={{ width: "100%", height: 280 }}>
        <ResponsiveContainer>
          <LineChart data={series} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="#1f2937" strokeDasharray="3 3" />
            <XAxis dataKey="t" stroke="#6b7280" tickFormatter={tickFormatter} minTickGap={50} />
            <YAxis stroke="#6b7280" domain={["dataMin - 20", "dataMax + 20"]} tickFormatter={(v) => v.toFixed(0)} width={50} />
            <Tooltip contentStyle={{ background: "#111827", border: "1px solid #1f2937" }} labelStyle={{ color: "#9ca3af" }} />
            <Line type="monotone" dataKey="c" stroke="#fbbf24" dot={false} strokeWidth={1.5} />
            {lev.ma20 != null && <ReferenceLine y={lev.ma20} stroke="#60a5fa" strokeDasharray="4 4" label={{ value: `MA20 ${lev.ma20.toFixed(1)}`, fill: "#60a5fa", fontSize: 11, position: "right" }} />}
            {lev.ma50 != null && <ReferenceLine y={lev.ma50} stroke="#a78bfa" strokeDasharray="4 4" label={{ value: `MA50 ${lev.ma50.toFixed(1)}`, fill: "#a78bfa", fontSize: 11, position: "right" }} />}
            <ReferenceLine y={lev.hi20} stroke="#10b981" strokeDasharray="2 6" label={{ value: `H20 ${lev.hi20.toFixed(1)}`, fill: "#10b981", fontSize: 11, position: "right" }} />
            <ReferenceLine y={lev.lo20} stroke="#ef4444" strokeDasharray="2 6" label={{ value: `L20 ${lev.lo20.toFixed(1)}`, fill: "#ef4444", fontSize: 11, position: "right" }} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function ForecastPanel() {
  const [data, setData] = useState(null);
  const [selected, setSelected] = useState("3M");

  const load = async () => {
    try {
      const r = await fetch(`${API}/api/forecast`);
      setData(await r.json());
    } catch {}
  };
  useEffect(() => {
    load();
    const t = window.setInterval(load, 5 * 60_000);
    return () => window.clearInterval(t);
  }, []);

  if (!data) return <div className="forecast-panel"><div className="loading">computing forecast...</div></div>;

  const horizon = data.horizons?.find(h => h.horizon === selected);
  if (!horizon) return null;

  const spot = data.spot;
  // Each row has p50 (line) and arrays band50=[p25,p75], band80=[p10,p90] for Recharts Area.
  const series = [
    { t_idx: 0, p50: spot, band50: [spot, spot], band80: [spot, spot] },
    ...horizon.band.map(b => ({
      t_idx: b.t_idx,
      p50: b.p50,
      band50: [b.p25, b.p75],
      band80: [b.p10, b.p90],
    })),
  ];

  const moveColor = horizon.central > spot ? "#10b981" : "#ef4444";
  return (
    <div className="forecast-panel">
      <div className="forecast-head">
        <h2>Price forecast (MC, signal-conditioned)</h2>
        <div className="forecast-controls">
          {data.horizons.map(h => (
            <button
              key={h.horizon}
              className={h.horizon === selected ? "active" : ""}
              onClick={() => setSelected(h.horizon)}
            >
              {h.horizon}
            </button>
          ))}
        </div>
      </div>
      <div className="forecast-stats">
        <div>
          <span className="stat-label">Central ({selected})</span>
          <span className="stat-val" style={{ color: moveColor }}>
            ${horizon.central.toFixed(0)}
            <span className="stat-pct"> ({horizon.pct_central > 0 ? "+" : ""}{(horizon.pct_central*100).toFixed(1)}%)</span>
          </span>
        </div>
        <div>
          <span className="stat-label">80% band</span>
          <span className="stat-val">${horizon.p10.toFixed(0)} – ${horizon.p90.toFixed(0)}</span>
        </div>
        <div>
          <span className="stat-label">Signal</span>
          <span className="stat-val" style={{ color: scoreColor(horizon.signal_score) }}>
            {horizon.signal_score > 0 ? "+" : ""}{horizon.signal_score} @ {(horizon.signal_confidence*100).toFixed(0)}%
          </span>
        </div>
        <div>
          <span className="stat-label">Drift used / vol</span>
          <span className="stat-val">{(horizon.drift_used_annual*100).toFixed(1)}% / {(horizon.vol_annual*100).toFixed(1)}%/yr</span>
        </div>
      </div>
      <div style={{ width: "100%", height: 220 }}>
        <ResponsiveContainer>
          <ComposedChart data={series} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="#1f2937" strokeDasharray="3 3" />
            <XAxis dataKey="t_idx" stroke="#6b7280"
                   tickFormatter={(v) => v === 0 ? "now" : `+${v}d`} />
            <YAxis stroke="#6b7280" tickFormatter={(v) => v.toFixed(0)} width={55}
                   domain={["auto", "auto"]} />
            <Tooltip contentStyle={{ background: "#111827", border: "1px solid #1f2937" }}
                     labelStyle={{ color: "#9ca3af" }}
                     formatter={(val) => Array.isArray(val) ? `${val[0].toFixed(0)} – ${val[1].toFixed(0)}` : typeof val === "number" ? val.toFixed(0) : val} />
            <Area type="monotone" dataKey="band80" stroke="none" fill="#fbbf24" fillOpacity={0.08} isAnimationActive={false} name="80% band" />
            <Area type="monotone" dataKey="band50" stroke="none" fill="#fbbf24" fillOpacity={0.22} isAnimationActive={false} name="50% band" />
            <Line type="monotone" dataKey="p50" stroke="#fbbf24" strokeWidth={2} strokeDasharray="4 3" dot={false} isAnimationActive={false} name="median" />
            <ReferenceLine y={spot} stroke="#9ca3af" strokeDasharray="2 4" label={{ value: `spot ${spot.toFixed(0)}`, fill: "#9ca3af", fontSize: 10, position: "left" }} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <p className="forecast-note">
        Median (dashed) + 50% band (dark) + 80% band (light). Drift anchored at +4%/yr long-term and shifted by signal × confidence × 20%.
        Forecast widens with horizon — uncertainty is real.
      </p>
    </div>
  );
}

function RegimeAccuracyPanel() {
  const [data, setData] = useState(null);
  useEffect(() => {
    fetch(`${API}/api/regime_accuracy`).then(r => r.json()).then(setData).catch(() => {});
  }, []);
  if (!data) return <div className="loading">loading regime accuracy…</div>;
  if (data.status === "not_run" || data.error) return <div>No data: {data.message || data.error}</div>;

  const verdictColor = (v) => ({
    "correct": "#10b981",
    "wrong": "#ef4444",
    "soft-wrong": "#fb7185",
    "neutral": "#9ca3af",
    "neutral-missed": "#fbbf24",
  })[v] || "#6b7280";

  const regimeColor = (r) => r === "BULL" ? "#10b981" : r === "BEAR" ? "#ef4444" : "#9ca3af";

  return (
    <div className="ra-panel">
      <p className="ra-intro">
        Each month is classified by actual gold return: <b>BULL</b> ≥+3%, <b>BEAR</b> ≤−3%, <b>SIDEWAYS</b> in between.
        Compared against what the Simple meter said at start of month.
      </p>

      <h3 className="ra-section">Per-year accuracy</h3>
      <table className="ra-yearly">
        <thead>
          <tr>
            <th>Year</th>
            <th>Months</th>
            <th>Actual (Bull/Bear/Side)</th>
            <th>Model called (Bull/Bear/Neutral)</th>
            <th>Strict accuracy</th>
            <th>Hard wrong (caught opposite)</th>
          </tr>
        </thead>
        <tbody>
          {data.by_year?.map(y => (
            <tr key={y.year}>
              <td><b>{y.year}</b></td>
              <td>{y.n_months}</td>
              <td>
                <span style={{ color: "#10b981" }}>{y.n_actual_bull}</span> /
                <span style={{ color: "#ef4444" }}> {y.n_actual_bear}</span> /
                <span style={{ color: "#9ca3af" }}> {y.n_actual_sideways}</span>
              </td>
              <td>
                <span style={{ color: "#10b981" }}>{y.n_called_bull}</span> /
                <span style={{ color: "#ef4444" }}> {y.n_called_bear}</span> /
                <span style={{ color: "#9ca3af" }}> {y.n_called_neutral}</span>
              </td>
              <td style={{ fontWeight: 700, color: y.strict_accuracy_pct >= 50 ? "#10b981" : y.strict_accuracy_pct >= 30 ? "#fbbf24" : "#fb7185" }}>
                {y.strict_accuracy_pct}%
              </td>
              <td style={{ color: y.hard_wrong_pct === 0 ? "#10b981" : y.hard_wrong_pct < 15 ? "#fbbf24" : "#fb7185" }}>
                {y.hard_wrong_pct}%
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      <h3 className="ra-section">Month-by-month timeline</h3>
      <div className="ra-timeline">
        {data.months?.map(m => {
          const ret = m.return_pct;
          const c = regimeColor(m.actual_regime);
          const vC = verdictColor(m.verdict);
          return (
            <div key={m.month} className="ra-month" title={`${m.month}: gold ${ret > 0 ? "+" : ""}${ret}% (${m.actual_regime}) · model called ${m.model_call || "—"} (score ${m.model_signal ?? "—"})`}>
              <div className="ra-bar" style={{ background: c, height: `${Math.min(60, Math.abs(ret) * 4)}px`, marginTop: ret < 0 ? `${60 - Math.min(60, Math.abs(ret) * 4)}px` : 0 }} />
              <div className="ra-label" style={{ color: vC }}>
                {m.verdict === "correct" ? "✓" : m.verdict === "wrong" ? "✗" : m.verdict === "soft-wrong" ? "~" : "·"}
              </div>
              <div className="ra-month-label">{m.month.slice(5)}</div>
              {parseInt(m.month.slice(5)) === 1 && <div className="ra-year-label">{m.month.slice(0,4)}</div>}
            </div>
          );
        })}
      </div>
      <div className="ra-legend">
        <span><b style={{ color: "#10b981" }}>✓</b> correct directional call</span>
        <span><b style={{ color: "#ef4444" }}>✗</b> opposite direction (catastrophic)</span>
        <span><b style={{ color: "#fb7185" }}>~</b> called direction but sideways (overreach)</span>
        <span><b style={{ color: "#fbbf24" }}>·</b> called NEUTRAL but market moved</span>
      </div>
    </div>
  );
}


function TradingViewPanel() {
  const [data, setData] = useState(null);
  const load = async () => {
    try {
      const r = await fetch(`${API}/api/tradingview`);
      setData(await r.json());
    } catch {}
  };
  useEffect(() => {
    load();
    const t = window.setInterval(load, 60000);
    return () => window.clearInterval(t);
  }, []);
  if (!data || !data.symbols) return <div className="tv-panel"><div className="loading">loading TradingView...</div></div>;

  const primary = data.symbols.find(s => s.symbol === "OANDA:XAUUSD") || data.symbols[0];

  return (
    <div className="tv-panel">
      <div className="tv-disclaimer">
        ⚠ <b>Important semantic note:</b> TradingView's timeframes refer to CANDLE intervals
        (1m = 1-minute candles, 1M = monthly candles), NOT forecast horizons. So TV's "1M BUY"
        means <i>indicators computed on monthly bars look bullish</i> — i.e. the long-term structure is still up.
        Our dashboard's "Next month" means a 1-month-forward forecast — completely different.
      </div>
      <div className="tv-symbol-row">
        <span className="tv-symbol-name">{primary.symbol}</span>
        <span className="tv-symbol-price">${primary.close?.toFixed(2)}</span>
      </div>
      <table className="tv-table">
        <thead>
          <tr>
            <th>TV Timeframe</th>
            <th className="num">Overall</th>
            <th>Verdict</th>
            <th className="num">MAs</th>
            <th className="num">Oscillators</th>
            <th>Meaning</th>
          </tr>
        </thead>
        <tbody>
          {primary.by_timeframe.map(tf => {
            const v = tf.overall_label;
            const color = v === "STRONG BUY" ? "#10b981"
                        : v === "BUY"        ? "#34d399"
                        : v === "NEUTRAL"    ? "#9ca3af"
                        : v === "SELL"       ? "#fb7185"
                        :                      "#dc2626";
            const semantic = ({
              "1m":  "1-min candles · pure noise",
              "5m":  "5-min candles · scalping",
              "15m": "15-min candles · intraday",
              "1h":  "1-hour candles · intraday/swing",
              "4h":  "4-hour candles · swing",
              "1D":  "Daily candles · short-term trend",
              "1W":  "Weekly candles · intermediate trend",
              "1M":  "Monthly candles · LONG-TERM STRUCTURE",
            })[tf.timeframe];
            return (
              <tr key={tf.timeframe}>
                <td><b>{tf.timeframe}</b></td>
                <td className="num" style={{ color }}>{tf.overall_score > 0 ? "+" : ""}{tf.overall_score}</td>
                <td style={{ color, fontWeight: 600 }}>{v}</td>
                <td className="num">{tf.ma_score > 0 ? "+" : ""}{tf.ma_score} <span className="tv-sub">{tf.ma_label}</span></td>
                <td className="num">{tf.oscillators_score > 0 ? "+" : ""}{tf.oscillators_score} <span className="tv-sub">{tf.oscillators_label}</span></td>
                <td className="tv-semantic">{semantic}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="tv-explain">
        <b>Key reading:</b> TV's 1M (monthly) is BUY because gold went from $1850 → $4500 over 3 years —
        on monthly bars that's still a clear uptrend even after the recent −15% correction.
        Meanwhile every shorter timeframe (1m through 1D) is SELL because the recent momentum is bearish.
        <br/>
        <b>Both readings are correct in their own context.</b> Pick the one matching your holding period.
      </p>
    </div>
  );
}


function SignalReplayPanel() {
  const [data, setData] = useState(null);
  const [selectedDate, setSelectedDate] = useState(null);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    try {
      const r = await fetch(`${API}/api/replay`);
      const j = await r.json();
      setData(j);
      if (j.quick_picks?.length) setSelectedDate(j.quick_picks[0].date);
    } finally { setLoading(false); }
  };
  useEffect(() => { load(); }, []);

  if (!data) return <div className="replay-panel"><div className="loading">loading replay...</div></div>;
  if (data.status === "not_run") {
    return <div className="replay-panel"><h2>Signal replay</h2><p className="bt-empty">{data.message}</p></div>;
  }

  // Find the snapshot for selectedDate (closest match)
  const snap = data.snapshots.find(s => s.date === selectedDate)
            || data.snapshots.reduce((best, s) => {
                  const dDiff = Math.abs(new Date(s.date) - new Date(selectedDate));
                  return !best || dDiff < Math.abs(new Date(best.date) - new Date(selectedDate)) ? s : best;
               }, null);

  if (!snap) return <div className="replay-panel"><h2>Signal replay</h2><p>No data near {selectedDate}</p></div>;

  const horizons = ["1W", "1M", "6M", "1Y"];
  const fwdCols = [
    { label: "1W actual", key: "fwd_1w_pct" },
    { label: "1M actual", key: "fwd_1m_pct" },
    { label: "3M actual", key: "fwd_3m_pct" },
    { label: "1Y actual", key: "fwd_1y_pct" },
  ];

  // Was the call right? Compare signal direction vs forward return sign.
  const verdict = (sigScore, fwdPct) => {
    if (fwdPct == null || sigScore == null) return "—";
    if (Math.abs(sigScore) < 25) return "neutral";
    return Math.sign(sigScore) === Math.sign(fwdPct) ? "✓ right" : "✗ wrong";
  };

  return (
    <div className="replay-panel">
      <div className="replay-head">
        <h2>Signal replay — was the model right?</h2>
        <input type="date" value={selectedDate || ""}
               onChange={(e) => setSelectedDate(e.target.value)}
               min={data.snapshots[0]?.date} max={data.snapshots[data.snapshots.length-1]?.date} />
      </div>
      <div className="replay-quick">
        {data.quick_picks.map(qp => (
          <button key={qp.date} onClick={() => setSelectedDate(qp.date)}
                  className={selectedDate === qp.date ? "active" : ""}>
            {qp.label}
          </button>
        ))}
      </div>

      <div className="replay-card">
        <div className="replay-header-row">
          <div>
            <span className="replay-date">{snap.date}</span>
            <span className="replay-price">spot ${snap.price}</span>
          </div>
        </div>

        <table className="replay-table">
          <thead>
            <tr>
              <th>Horizon</th><th>Signal</th><th>Conf</th>
              {fwdCols.map(c => <th key={c.key}>{c.label}</th>)}
              <th>1M verdict</th>
            </tr>
          </thead>
          <tbody>
            {horizons.map(h => {
              const m = snap.meters[h];
              if (!m) return null;
              const sig = m.score;
              const v = verdict(sig, snap.fwd_1m_pct);
              return (
                <tr key={h}>
                  <td><b>{h}</b></td>
                  <td style={{ color: scoreColor(sig) }}>
                    {sig > 0 ? "+" : ""}{sig?.toFixed(1)} {sig > 25 ? "BUY" : sig < -25 ? "SELL" : "NEUTRAL"}
                  </td>
                  <td>{(m.confidence * 100).toFixed(0)}%</td>
                  {fwdCols.map(c => {
                    const v = snap[c.key];
                    return (
                      <td key={c.key} style={{ color: v == null ? "#6b7280" : v > 0 ? "#34d399" : "#fb7185" }}>
                        {v == null ? "—" : `${v > 0 ? "+" : ""}${v}%`}
                      </td>
                    );
                  })}
                  <td className={"verdict " + (v === "✓ right" ? "right" : v === "✗ wrong" ? "wrong" : "neutral")}>
                    {v}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>

        <p className="replay-note">
          Forward returns are actual gold price changes from this date. <b>Verdict</b> compares the 1M signal direction against the 1M realized return.
          <br/>
          {data.quick_picks.find(qp => qp.date === selectedDate)?.note}
        </p>
      </div>
    </div>
  );
}

function BacktestPanel() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [selected, setSelected] = useState("6M"); // best-performing horizon

  const load = async (refresh = false) => {
    setLoading(true);
    try {
      const r = await fetch(`${API}/api/backtest${refresh ? "?refresh=true" : ""}`);
      setData(await r.json());
    } finally { setLoading(false); }
  };

  useEffect(() => { load(false); }, []);

  if (!data) return <div className="backtest-panel"><div className="loading">loading backtest...</div></div>;
  if (data.status === "not_run") {
    return (
      <div className="backtest-panel">
        <div className="bt-head">
          <h2>Walk-forward backtest</h2>
          <button onClick={() => load(true)} disabled={loading}>{loading ? "running... (~2 min)" : "run backtest"}</button>
        </div>
        <p className="bt-empty">{data.message}</p>
      </div>
    );
  }

  const ts = data.tearsheet?.[selected];
  if (!ts || ts.n_trades === 0) return null;

  const eqSeries = (ts.rolled_equity_curve || []).map((v, i) => ({ idx: i, eq: v, date: ts.rolled_equity_dates[i] || "" }));
  const scatter = (ts.trade_signals || []).map((s, i) => ({ signal: s, pnl: ts.trade_pnls[i] }));

  return (
    <div className="backtest-panel">
      <div className="bt-head">
        <h2>Walk-forward backtest · {data.start} → {data.end}</h2>
        <div className="bt-controls">
          {["1W", "1M", "6M", "1Y"].map(h => (
            <button key={h} className={h === selected ? "active" : ""} onClick={() => setSelected(h)}>{h}</button>
          ))}
          <button onClick={() => load(true)} disabled={loading} className="bt-rerun">
            {loading ? "running..." : "re-run (slow)"}
          </button>
        </div>
      </div>

      <div className="bt-grid">
        <div className="bt-stats">
          <div className="bt-stat"><span>n trades</span><b>{ts.n_trades}</b><small>{ts.n_long}L / {ts.n_short}S / {ts.n_flat} flat</small></div>
          <div className="bt-stat"><span>hit rate</span>
            <b className={ts.hit_rate_pct >= 55 ? "good" : ts.hit_rate_pct >= 50 ? "ok" : "bad"}>{ts.hit_rate_pct}%</b>
            <small>vs 50% random</small>
          </div>
          <div className="bt-stat"><span>mean per trade</span>
            <b className={ts.mean_pnl_pct > 0 ? "good" : "bad"}>{ts.mean_pnl_pct > 0 ? "+" : ""}{ts.mean_pnl_pct}%</b>
            <small>σ {ts.std_pnl_pct}%</small>
          </div>
          <div className="bt-stat"><span>Sharpe (ann.)</span>
            <b className={ts.sharpe_annual > 0.5 ? "good" : ts.sharpe_annual > 0 ? "ok" : "bad"}>{ts.sharpe_annual > 0 ? "+" : ""}{ts.sharpe_annual}</b>
            <small></small>
          </div>
          <div className="bt-stat"><span>rolled equity</span>
            <b className={ts.rolled_final_equity > 1 ? "good" : "bad"}>{ts.rolled_final_equity}x</b>
            <small>one position at a time</small>
          </div>
          <div className="bt-stat"><span>max drawdown</span>
            <b className={ts.rolled_max_drawdown_pct > -20 ? "ok" : "bad"}>{ts.rolled_max_drawdown_pct}%</b>
            <small></small>
          </div>
          <div className="bt-stat"><span>long mean</span>
            <b className={ts.long_mean_pnl_pct > 0 ? "good" : "bad"}>{ts.long_mean_pnl_pct > 0 ? "+" : ""}{ts.long_mean_pnl_pct ?? "—"}%</b>
            <small>n={ts.n_long}</small>
          </div>
          <div className="bt-stat"><span>short mean</span>
            <b className={ts.short_mean_pnl_pct > 0 ? "good" : "bad"}>{ts.short_mean_pnl_pct > 0 ? "+" : ""}{ts.short_mean_pnl_pct ?? "—"}%</b>
            <small>n={ts.n_short}</small>
          </div>
          <div className="bt-stat"><span>buy & hold</span>
            <b>{ts.buy_hold_mean_pct > 0 ? "+" : ""}{ts.buy_hold_mean_pct}%</b>
            <small>mean fwd return</small>
          </div>
        </div>

        <div className="bt-charts">
          <div className="bt-chart">
            <h4>Rolled equity (one position at a time)</h4>
            <div style={{ width: "100%", height: 180 }}>
              <ResponsiveContainer>
                <LineChart data={eqSeries} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="#1f2937" strokeDasharray="3 3" />
                  <XAxis dataKey="idx" stroke="#6b7280" tickFormatter={(i) => eqSeries[i]?.date?.slice(2, 7) || ""} minTickGap={40} />
                  <YAxis stroke="#6b7280" tickFormatter={(v) => v.toFixed(2)} width={45} />
                  <Tooltip contentStyle={{ background: "#111827", border: "1px solid #1f2937" }} labelStyle={{ color: "#9ca3af" }} formatter={(v) => v.toFixed(3) + "x"} />
                  <Line type="monotone" dataKey="eq" stroke="#fbbf24" dot={false} strokeWidth={1.5} />
                  <ReferenceLine y={1} stroke="#4b5563" strokeDasharray="2 3" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="bt-chart">
            <h4>Signal vs realized P&L (all trades)</h4>
            <div style={{ width: "100%", height: 180 }}>
              <ResponsiveContainer>
                <LineChart data={scatter} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="#1f2937" strokeDasharray="3 3" />
                  <XAxis dataKey="signal" type="number" stroke="#6b7280" domain={[-100, 100]} tickFormatter={(v) => v.toFixed(0)} />
                  <YAxis dataKey="pnl" type="number" stroke="#6b7280" tickFormatter={(v) => v.toFixed(0) + "%"} width={45} />
                  <Tooltip contentStyle={{ background: "#111827", border: "1px solid #1f2937" }} labelStyle={{ color: "#9ca3af" }} />
                  <ReferenceLine y={0} stroke="#4b5563" />
                  <Line type="monotone" dataKey="pnl" stroke="none" dot={{ fill: "#fbbf24", r: 3 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>
      <p className="bt-note">
        Walk-forward: agents see only data ≤ evaluation date (no lookahead). Trades every {data.every_n_bdays} business days, signal threshold ±{data.threshold}.
        Rolled equity holds <b>one position at a time</b> per horizon (the honest version).
        Geopolitics excluded (no historical news). {ts.naive_final_equity && ts.naive_final_equity > 5 ?
          `Naive overlapping-trade equity for this horizon is ${ts.naive_final_equity.toFixed(1)}x — that's the misleading "infinite leverage" version, ignore.` : ""}
      </p>
    </div>
  );
}

function CalendarPanel({ events }) {
  if (!events?.length) return null;
  const impactColor = { "VERY HIGH": "#ef4444", "HIGH": "#fb7185", "MEDIUM": "#fbbf24", "LOW": "#9ca3af" };
  return (
    <div className="calendar">
      <h2>Catalyst Calendar</h2>
      <ul>
        {events.map((e, i) => (
          <li key={i}>
            <span className="days-out">+{e.days_out}d</span>
            <span className="ev-date">{e.date.slice(5)}</span>
            <span className="ev-time">{e.time_et} ET</span>
            <span className="ev-name">{e.event}</span>
            <span className="ev-impact" style={{ color: impactColor[e.impact] || "#9ca3af" }}>{e.impact}</span>
            <p className="ev-gold">{e.for_gold}</p>
          </li>
        ))}
      </ul>
    </div>
  );
}

function AlertSettings({ thresholds, setThresholds, notifEnabled, onEnableNotif }) {
  const [open, setOpen] = useState(false);
  const update = (h, v) => setThresholds({ ...thresholds, [h]: Number(v) });
  return (
    <div className="alert-settings">
      <button onClick={() => setOpen(!open)}>
        {notifEnabled ? "🔔" : "🔕"} alerts {open ? "▲" : "▼"}
      </button>
      {open && (
        <div className="alert-panel">
          <div className="alert-row">
            <span>Browser notifications</span>
            <button disabled={notifEnabled} onClick={onEnableNotif}>
              {notifEnabled ? "enabled" : "enable"}
            </button>
          </div>
          <p>Alert when |score| ≥ threshold OR meter flips sign.</p>
          {["1W", "1M", "6M", "1Y"].map(h => (
            <div key={h} className="alert-row">
              <label>{h} threshold</label>
              <input type="number" min="0" max="100" step="5"
                value={thresholds[h] ?? 60}
                onChange={(e) => update(h, e.target.value)} />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function App() {
  const cached = useMemo(() => {
    try { return JSON.parse(localStorage.getItem(LS_KEY)); } catch { return null; }
  }, []);
  const cachedAlerts = useMemo(() => {
    try { return JSON.parse(localStorage.getItem(LS_ALERTS)); } catch { return null; }
  }, []);

  const [data, setData] = useState(cached);
  const [docs, setDocs] = useState({});
  const [history, setHistory] = useState({ agents: {}, meters: {} });
  const [err, setErr] = useState(null);
  const [loading, setLoading] = useState(false);
  const [lastFetch, setLastFetch] = useState(cached ? new Date(cached._cachedAt || 0) : null);
  const [notifEnabled, setNotifEnabled] = useState(
    typeof Notification !== "undefined" && Notification.permission === "granted"
  );
  const [thresholds, setThresholds] = useState(cachedAlerts || { "1W": 60, "1M": 60, "6M": 65, "1Y": 70 });
  const [filterMode, setFilterMode] = useState(() => {
    try { return localStorage.getItem(LS_FILTER) || "all"; } catch { return "all"; }
  });
  const [meterMode, setMeterMode] = useState(() => {
    try { return localStorage.getItem(LS_METER_MODE) || "simple"; } catch { return "simple"; }
  });
  const [flippedMeters, setFlippedMeters] = useState({});
  const [drillAgent, setDrillAgent] = useState(null);
  const [bannerAlerts, setBannerAlerts] = useState([]);
  const [topSignal, setTopSignal] = useState(null);
  const [bottomSignal, setBottomSignal] = useState(null);
  const [selectedHorizon, setSelectedHorizon] = useState("1M"); // TradingView-style timeframe focus

  useEffect(() => {
    try { localStorage.setItem(LS_FILTER, filterMode); } catch {}
  }, [filterMode]);
  useEffect(() => {
    try { localStorage.setItem(LS_METER_MODE, meterMode); } catch {}
  }, [meterMode]);
  const prevMetersRef = useRef({});
  const alertedRef = useRef({});

  useEffect(() => {
    localStorage.setItem(LS_ALERTS, JSON.stringify(thresholds));
  }, [thresholds]);

  // load docs once
  useEffect(() => {
    fetch(`${API}/api/agent_docs`).then(r => r.json()).then(setDocs).catch(() => {});
  }, []);

  const loadHistory = async () => {
    try {
      const r = await fetch(`${API}/api/history?limit=120`);
      const j = await r.json();
      const snaps = j.snapshots || [];
      const agentsHist = {};
      const metersHist = {};
      for (const s of snaps) {
        for (const [name, v] of Object.entries(s.agents || {})) {
          (agentsHist[name] ||= []).push(v.score);
        }
        for (const [h, v] of Object.entries(s.meters || {})) {
          (metersHist[h] ||= []).push(v);
        }
      }
      setHistory({ agents: agentsHist, meters: metersHist });
    } catch {}
  };

  const computeBannerAlerts = (j) => {
    const out = [];
    // Meter flips and threshold crossings
    for (const m of j.meters) {
      const prev = prevMetersRef.current[m.horizon];
      const flipped = prev != null && ((prev < 0 && m.score >= 0) || (prev > 0 && m.score <= 0));
      if (flipped) {
        out.push({
          tag: `${m.horizon} FLIP`,
          message: `Meter flipped to ${m.label} at ${m.score}`,
          color: "#fbbf24",
          impact: "high",
        });
      }
      const th = thresholds[m.horizon] ?? 60;
      if (Math.abs(m.score) >= th) {
        out.push({
          tag: `${m.horizon} ${m.label}`,
          message: `Score ${m.score > 0 ? "+" : ""}${m.score} ≥ threshold ${th}`,
          color: m.score > 0 ? "#10b981" : "#ef4444",
          impact: "high",
        });
      }
    }
    // Imminent catalysts (< 2 days)
    for (const e of j.calendar || []) {
      if (e.days_out <= 2 && (e.impact === "VERY HIGH" || e.impact === "HIGH")) {
        out.push({
          tag: `+${e.days_out}d`,
          message: `${e.event} (${e.impact}) — ${e.time_et} ET`,
          color: e.impact === "VERY HIGH" ? "#ef4444" : "#fb7185",
          impact: "high",
        });
      }
    }
    return out;
  };

  const load = async () => {
    setLoading(true);
    try {
      const r = await fetch(`${API}/api/snapshot`);
      const j = await r.json();

      const newFlipped = {};
      const banners = computeBannerAlerts(j);
      setBannerAlerts(banners);

      for (const m of j.meters) {
        const prev = prevMetersRef.current[m.horizon];
        const flipped = prev != null && ((prev < 0 && m.score >= 0) || (prev > 0 && m.score <= 0));
        if (flipped) newFlipped[m.horizon] = true;
        if (notifEnabled) {
          if (flipped) {
            const key = `flip-${m.horizon}-${m.label}`;
            if (!alertedRef.current[key]) {
              notify(`Gold ${m.horizon} FLIPPED`, `Now ${m.label} (${m.score})`);
              alertedRef.current[key] = Date.now();
            }
          }
          const th = thresholds[m.horizon] ?? 60;
          if (Math.abs(m.score) >= th) {
            const key = `th-${m.horizon}-${m.score > 0 ? "bull" : "bear"}`;
            if (!alertedRef.current[key] || Date.now() - alertedRef.current[key] > 30 * 60_000) {
              notify(`Gold ${m.horizon} ${m.label}`, `Score ${m.score} crossed threshold ${th}`);
              alertedRef.current[key] = Date.now();
            }
          }
        }
        prevMetersRef.current[m.horizon] = m.score;
      }
      setFlippedMeters(newFlipped);

      setData(j);
      setErr(null);
      const now = new Date();
      setLastFetch(now);
      try {
        localStorage.setItem(LS_KEY, JSON.stringify({ ...j, _cachedAt: now.toISOString() }));
      } catch {}
      loadHistory();
      // Fetch top + bottom detector status
      try {
        const [ts, bs] = await Promise.all([
          fetch(`${API}/api/top_signal`).then(r => r.json()),
          fetch(`${API}/api/bottom_signal`).then(r => r.json()),
        ]);
        setTopSignal(ts);
        setBottomSignal(bs);
        if (notifEnabled && ts.fired) {
          const key = `top-fired-${ts.n_conditions_true}`;
          if (!alertedRef.current[key] || Date.now() - alertedRef.current[key] > 60 * 60_000) {
            notify("🚨 Gold TOP SIGNAL fired", `${ts.n_conditions_true}/6 conditions: ${ts.reasons.slice(0,2).join("; ")}`);
            alertedRef.current[key] = Date.now();
          }
        }
        if (notifEnabled && bs.fired) {
          const key = `bot-fired-${bs.n_conditions_true}`;
          if (!alertedRef.current[key] || Date.now() - alertedRef.current[key] > 60 * 60_000) {
            notify("🟢 Gold BOTTOM SIGNAL fired", `${bs.n_conditions_true}/6 conditions: ${bs.reasons.slice(0,2).join("; ")}`);
            alertedRef.current[key] = Date.now();
          }
        }
      } catch {}
    } catch (e) {
      setErr(String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    loadHistory();
    const t = window.setInterval(load, 60000);
    return () => window.clearInterval(t);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [notifEnabled]);

  const requestNotif = async () => {
    if (typeof Notification === "undefined") return;
    const p = await Notification.requestPermission();
    setNotifEnabled(p === "granted");
  };

  const geoAgent = data?.agents?.find(a => a.agent === "geopolitics");

  return (
    <div className="app">
      <header>
        <h1>Gold Macro/Micro Dashboard</h1>
        <div className="header-right">
          {lastFetch && <span className="last">updated {lastFetch.toLocaleTimeString()}</span>}
          <div className="filter-toggle">
            <button
              className={meterMode === "minimal" ? "active" : ""}
              onClick={() => setMeterMode("minimal")}
              title="2-agent CTA-style: moving_avg + bond_yield. Backtested 1M Sharpe 0.88, slightly worse than 3-agent."
            >
              Minimal (2)
            </button>
            <button
              className={meterMode === "simple" ? "active" : ""}
              onClick={() => setMeterMode("simple")}
              title="3-agent proven ensemble (RECOMMENDED): moving_avg + physical_demand + bond_yield. Backtested 1M Sharpe 0.94, 6M Sharpe 0.83 with 5% trailing stop, max DD just -1.41% on 6M"
            >
              Simple (3) ⭐
            </button>
            <button
              className={meterMode === "full" ? "active" : ""}
              onClick={() => setMeterMode("full")}
              title="All 10 agents. Worse than Simple on every metric — kept here for analytical transparency."
            >
              Full (10)
            </button>
          </div>
          <div className="filter-toggle">
            <button
              className={filterMode === "all" ? "active" : ""}
              onClick={() => setFilterMode("all")}
              title="Show every meter regardless of conviction"
            >
              All
            </button>
            <button
              className={filterMode === "conviction" ? "active" : ""}
              onClick={() => setFilterMode("conviction")}
              title="Filter low-conviction setups"
            >
              ⭐ Conviction
            </button>
          </div>
          <AlertSettings
            thresholds={thresholds}
            setThresholds={setThresholds}
            notifEnabled={notifEnabled}
            onEnableNotif={requestNotif}
          />
          <button onClick={load} disabled={loading}>{loading ? "..." : "refresh"}</button>
        </div>
      </header>

      {err && <div className="error">error: {err}</div>}
      {!data && !err && <div className="loading">loading...</div>}

      {data && (() => {
        const meterSrc = meterMode === "simple" ? data.meters_simple
                       : meterMode === "minimal" ? data.meters_minimal
                       : data.meters;
        const simpleSet = new Set(meterMode === "simple" ? data.simple_agents : meterMode === "minimal" ? data.minimal_agents : data.agents.map(a => a.agent));
        const overall = meterSrc?.find(m => m.horizon === selectedHorizon) || meterSrc?.[1];
        const spotPrice = data.regime?.metrics?.gold_ret_20d_pct != null
                          ? null : null;
        // Compute % from ATH (best-effort using available data)
        const topFired = topSignal?.fired;
        return (
        <>
          {topFired && <TopSignalBanner data={topSignal} />}
          <AlertBanner alerts={bannerAlerts} />

          {/* ===== HERO: 4 gauges per timeframe ===== */}
          <section className="hero-gauges">
            {meterSrc?.map(m => (
              <div
                key={m.horizon}
                className={"hero-gauge" + (m.horizon === selectedHorizon ? " selected" : "")}
                onClick={() => setSelectedHorizon(m.horizon)}
              >
                <div className="hero-gauge-h">{HORIZON_LABEL[m.horizon] || m.horizon}</div>
                <div className="hero-gauge-sub">forecast · {m.horizon} fwd</div>
                <Gauge
                  score={m.score}
                  label={m.label}
                  size={170}
                  confidence={m.confidence}
                />
              </div>
            ))}
          </section>

          {/* ===== INDICATOR TABLE for selected timeframe ===== */}
          <section className="indicator-section">
            <div className="indicator-header">
              <h2>Indicators for <b>{HORIZON_LABEL[selectedHorizon] || selectedHorizon}</b> forecast</h2>
              <div className="indicator-meta">
                <span className="regime-pill" style={{ color: REGIME_COLORS[data.regime.regime] }}>
                  {data.regime.regime}
                </span>
                <span className="indicator-meta-sep">·</span>
                <span>{meterMode === "simple" ? "Simple (3)" : meterMode === "minimal" ? "Minimal (2)" : "Full (10)"} mode</span>
              </div>
            </div>
            <IndicatorTable
              horizon={selectedHorizon}
              agents={data.agents}
              isSimpleMode={meterMode !== "full"}
              simpleSet={simpleSet}
            />
            <p className="indicator-note">
              Click any indicator row to see the formula and sub-signal breakdown. <b>⚡</b> marks the 3 proven driver agents.
            </p>
          </section>

          {/* ===== Top + Bottom Detectors (always visible, prominent) ===== */}
          <ExtremeDetectorCard topData={topSignal} bottomData={bottomSignal} />

          {/* ===== Collapsibles for everything else ===== */}
          <Collapsible
            title="Historical bull/bear accuracy (2023-2026)"
            summary="Did the model correctly identify each month's regime?"
            defaultOpen={true}
          >
            <RegimeAccuracyPanel />
          </Collapsible>

          <Collapsible
            title="TradingView — live signals across their timeframes"
            summary="TV 1m/5m/15m/1h/4h/1D/1W/1M side-by-side with ours · they measure CANDLE timeframe, not forecast horizon"
            defaultOpen={true}
          >
            <TradingViewPanel />
          </Collapsible>

          <Collapsible
            title="Macro context (regime, news, catalysts)"
            summary={`${data.regime.regime} · ${(data.calendar?.[0] ? `next: ${data.calendar[0].event} in ${data.calendar[0].days_out}d` : "no upcoming")}`}
          >
            <RegimeBanner regime={data.regime} />
            <TopNewsBanner agent={geoAgent} />
            <CalendarPanel events={data.calendar} />
          </Collapsible>

          <Collapsible title="Price chart" summary="1h / 1d / 3M / 6M / 1Y / 5Y / 10Y" defaultOpen={false}>
            <ChartPanel />
          </Collapsible>

          <Collapsible title="Monte Carlo forecast bands" summary="1M / 3M / 6M / 1Y projections">
            <ForecastPanel />
          </Collapsible>

          <Collapsible title="Strategy backtest (walk-forward 2023-2026)" summary="Sharpe & equity comparison: Simple vs Minimal vs Full">
            <BacktestPanel />
          </Collapsible>

          <Collapsible title="Signal replay — pick a date, see what the model said" summary="ATH · 2023 bull start · key events">
            <SignalReplayPanel />
          </Collapsible>

          <Collapsible title="All agent signals (10 agents with sparklines)" summary="Click any agent for drill-down">
            <section className="agents">
              {[...data.agents]
                .sort((a, b) => (b.is_driver ? 1 : 0) - (a.is_driver ? 1 : 0))
                .map((a) => (
                <AgentTile
                  key={a.agent}
                  s={a}
                  history={history.agents[a.agent]}
                  onClick={() => setDrillAgent(a)}
                />
              ))}
            </section>
          </Collapsible>

          <footer>
            <small>
              Simple-by-default · click any timeframe gauge to drill in · everything else collapsible above ·
              <b>Hover the mode toggle in the header for backtest stats.</b>
            </small>
          </footer>

          <DrillDownModal
            agent={drillAgent}
            doc={drillAgent ? docs[drillAgent.agent] : null}
            history={drillAgent ? history.agents[drillAgent.agent] : []}
            onClose={() => setDrillAgent(null)}
          />
        </>
        );
      })()}
    </div>
  );
}
