/* Tiny inline SVG sparkline. Values in -100..+100. */
export default function Sparkline({ values, width = 100, height = 28, color = "#9ca3af" }) {
  if (!values || values.length < 2) {
    return <svg width={width} height={height} />;
  }
  const min = -100, max = 100;
  const w = width, h = height;
  const pad = 2;
  const xStep = (w - pad * 2) / (values.length - 1);
  const norm = (v) => h - pad - ((v - min) / (max - min)) * (h - pad * 2);
  const points = values.map((v, i) => `${pad + i * xStep},${norm(v)}`).join(" ");
  const last = values[values.length - 1];
  const lastX = pad + (values.length - 1) * xStep;
  const lastY = norm(last);
  return (
    <svg width={w} height={h} className="spark">
      {/* zero line */}
      <line x1={0} x2={w} y1={norm(0)} y2={norm(0)} stroke="#374151" strokeWidth={0.5} strokeDasharray="2 2" />
      <polyline fill="none" stroke={color} strokeWidth={1.5} points={points} />
      <circle cx={lastX} cy={lastY} r={2} fill={color} />
    </svg>
  );
}
