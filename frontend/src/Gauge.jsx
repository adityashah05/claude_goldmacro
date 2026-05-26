/* TradingView-style half-circle gauge.

5 segments: Strong Sell, Sell, Neutral, Buy, Strong Buy.
Needle points to the score (-100..+100), where:
  -100 ─→ left edge (Strong Sell)
   0   ─→ top center (Neutral)
  +100 ─→ right edge (Strong Buy)
*/

const SEGMENTS = [
  { label: "STRONG SELL", color: "#dc2626", from: -100, to: -60 },
  { label: "SELL",        color: "#fb7185", from: -60,  to: -25 },
  { label: "NEUTRAL",     color: "#9ca3af", from: -25,  to:  25 },
  { label: "BUY",         color: "#34d399", from:  25,  to:  60 },
  { label: "STRONG BUY",  color: "#10b981", from:  60,  to: 100 },
];

function labelFor(score) {
  return SEGMENTS.find(s => score >= s.from && score < s.to)
      || SEGMENTS[SEGMENTS.length - 1];
}

function arcPath(cx, cy, r, startAngle, endAngle) {
  const toRad = a => (a - 90) * Math.PI / 180; // angles measured from top
  const start = { x: cx + r * Math.cos(toRad(startAngle)), y: cy + r * Math.sin(toRad(startAngle)) };
  const end   = { x: cx + r * Math.cos(toRad(endAngle)),   y: cy + r * Math.sin(toRad(endAngle)) };
  const large = endAngle - startAngle <= 180 ? 0 : 1;
  return `M ${start.x} ${start.y} A ${r} ${r} 0 ${large} 1 ${end.x} ${end.y}`;
}

// Map score (-100..+100) to angle on a half-circle (-90 left → +90 right)
function scoreToAngle(score) {
  const clamped = Math.max(-100, Math.min(100, score));
  return clamped * 0.9; // -90..+90
}

export default function Gauge({ score, label, size = 180, confidence = null, sublabel = null }) {
  const cx = size / 2;
  const cy = size * 0.6;
  const r = size * 0.42;
  const innerR = size * 0.3;
  const verdict = labelFor(score);

  // Render each colored arc segment
  const arcs = SEGMENTS.map((seg, i) => {
    const a1 = scoreToAngle(seg.from);
    const a2 = scoreToAngle(seg.to);
    return (
      <path
        key={i}
        d={arcPath(cx, cy, r, a1, a2)}
        stroke={seg.color}
        strokeWidth={size * 0.10}
        fill="none"
        strokeLinecap="butt"
        opacity={verdict.label === seg.label ? 1 : 0.35}
      />
    );
  });

  // Needle position
  const needleAngle = scoreToAngle(score);
  const needleRad = (needleAngle - 90) * Math.PI / 180;
  const nx = cx + r * 1.02 * Math.cos(needleRad);
  const ny = cy + r * 1.02 * Math.sin(needleRad);

  return (
    <div className="gauge-wrap">
      <svg width={size} height={size * 0.75} viewBox={`0 0 ${size} ${size * 0.75}`}>
        {arcs}
        {/* Needle */}
        <line x1={cx} y1={cy} x2={nx} y2={ny}
              stroke="#e5e7eb" strokeWidth={2.5} strokeLinecap="round" />
        <circle cx={cx} cy={cy} r={6} fill="#e5e7eb" />
        {/* Score text */}
        <text x={cx} y={cy - size * 0.07} textAnchor="middle"
              fill={verdict.color} fontSize={size * 0.16} fontWeight="700"
              fontFamily="ui-monospace, monospace">
          {score > 0 ? "+" : ""}{Math.round(score)}
        </text>
      </svg>
      <div className="gauge-verdict" style={{ color: verdict.color }}>{label || verdict.label}</div>
      {sublabel && <div className="gauge-sublabel">{sublabel}</div>}
      {confidence != null && <div className="gauge-conf">conf {Math.round(confidence * 100)}%</div>}
    </div>
  );
}
