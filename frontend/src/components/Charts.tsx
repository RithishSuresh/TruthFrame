import type { SampledFrameInfo, SplitMetrics } from "../types/forensics";

export function TemporalQualityChart({
  frames,
}: {
  frames: SampledFrameInfo[];
}) {
  if (!frames.length) return null;

  const width = 680;
  const height = 210;
  const padL = 48;
  const padR = 48;
  const padT = 22;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxSharp = Math.max(
    100,
    ...frames.map((f) => f.quality.sharpness_laplacian)
  );
  const maxBright = 255;

  const xFor = (idx: number) =>
    frames.length === 1
      ? padL + plotW / 2
      : padL + (idx / (frames.length - 1)) * plotW;
  const ySharp = (val: number) => padT + plotH - (val / maxSharp) * plotH;
  const yBright = (val: number) => padT + plotH - (val / maxBright) * plotH;

  const sharpPath = frames
    .map(
      (f, i) =>
        `${i === 0 ? "M" : "L"} ${xFor(i).toFixed(1)} ${ySharp(
          f.quality.sharpness_laplacian
        ).toFixed(1)}`
    )
    .join(" ");

  const brightPath = frames
    .map(
      (f, i) =>
        `${i === 0 ? "M" : "L"} ${xFor(i).toFixed(1)} ${yBright(
          f.quality.brightness_mean
        ).toFixed(1)}`
    )
    .join(" ");

  return (
    <div className="chart-shell">
      <div className="chart-legend">
        <span className="legend-item">
          <i className="legend-dot cyan" /> Sharpness (Laplacian var)
        </span>
        <span className="legend-item">
          <i className="legend-dot amber" /> Brightness (0–255)
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="svg-chart"
        role="img"
        aria-label="Temporal frame sharpness and brightness chart"
      >
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = padT + plotH * (1 - t);
          return (
            <g key={t}>
              <line
                x1={padL}
                y1={y}
                x2={width - padR}
                y2={y}
                stroke="#1e2d45"
                strokeDasharray="3 4"
              />
              <text
                x={padL - 8}
                y={y + 4}
                textAnchor="end"
                className="chart-axis-text"
              >
                {Math.round(maxSharp * t)}
              </text>
              <text
                x={width - padR + 8}
                y={y + 4}
                textAnchor="start"
                className="chart-axis-text amber-text"
              >
                {Math.round(maxBright * t)}
              </text>
            </g>
          );
        })}

        <path
          d={brightPath}
          fill="none"
          stroke="#f59e0b"
          strokeWidth="2.2"
          strokeDasharray="5 4"
        />
        <path d={sharpPath} fill="none" stroke="#2dd4bf" strokeWidth="2.6" />

        {frames.map((f, i) => {
          const cx = xFor(i);
          const cyS = ySharp(f.quality.sharpness_laplacian);
          const cyB = yBright(f.quality.brightness_mean);
          return (
            <g key={f.sequence_index}>
              <circle cx={cx} cy={cyS} r="4" fill="#2dd4bf" stroke="#08101c" strokeWidth="1.5" />
              <circle cx={cx} cy={cyB} r="3.2" fill="#f59e0b" />
              <text
                x={cx}
                y={height - 10}
                textAnchor="middle"
                className="chart-axis-text"
              >
                F{f.sequence_index} ({f.timestamp.toFixed(1)}s)
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function RocCurveChart({ metrics }: { metrics: SplitMetrics }) {
  const width = 360;
  const height = 240;
  const pad = 42;
  const plotW = width - pad * 2;
  const plotH = height - pad * 2;

  const { fpr, tpr } = metrics.roc_curve;
  const points = fpr
    .map((x, idx) => {
      const px = pad + x * plotW;
      const py = pad + (1 - tpr[idx]) * plotH;
      return `${idx === 0 ? "M" : "L"} ${px.toFixed(1)} ${py.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="svg-chart"
      role="img"
      aria-label="ROC curve chart"
    >
      {[0, 0.5, 1].map((t) => {
        const y = pad + (1 - t) * plotH;
        const x = pad + t * plotW;
        return (
          <g key={t}>
            <line x1={pad} y1={y} x2={width - pad} y2={y} stroke="#1d2b42" />
            <line x1={x} y1={pad} x2={x} y2={height - pad} stroke="#1d2b42" />
            <text x={pad - 8} y={y + 4} textAnchor="end" className="chart-axis-text">
              {t.toFixed(1)}
            </text>
            <text x={x} y={height - pad + 16} textAnchor="middle" className="chart-axis-text">
              {t.toFixed(1)}
            </text>
          </g>
        );
      })}
      <line
        x1={pad}
        y1={height - pad}
        x2={width - pad}
        y2={pad}
        stroke="#64748b"
        strokeDasharray="4 4"
      />
      <path d={points} fill="none" stroke="#38bdf8" strokeWidth="2.6" />
      <text x={width / 2} y={height - 6} textAnchor="middle" className="chart-axis-text">
        False Positive Rate (AUC = {metrics.roc_auc.toFixed(4)})
      </text>
    </svg>
  );
}

export function ProbabilityBandChart({
  metrics,
  low,
  high,
}: {
  metrics: SplitMetrics;
  low: number;
  high: number;
}) {
  const width = 460;
  const height = 220;
  const padL = 42;
  const padR = 20;
  const padT = 22;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const yFor = (p: number) => padT + (1 - p) * plotH;
  const bandTop = yFor(high);
  const bandBottom = yFor(low);

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="svg-chart"
      role="img"
      aria-label="Sample probability distribution and experimental inconclusive band"
    >
      <rect
        x={padL}
        y={bandTop}
        width={plotW}
        height={Math.max(2, bandBottom - bandTop)}
        fill="rgba(245, 158, 11, 0.14)"
      />
      <line
        x1={padL}
        y1={yFor(0.5)}
        x2={width - padR}
        y2={yFor(0.5)}
        stroke="#f59e0b"
        strokeDasharray="4 4"
      />
      {[0, 0.25, 0.5, 0.75, 1].map((p) => (
        <g key={p}>
          <line x1={padL} y1={yFor(p)} x2={width - padR} y2={yFor(p)} stroke="#182538" />
          <text x={padL - 8} y={yFor(p) + 4} textAnchor="end" className="chart-axis-text">
            {p.toFixed(2)}
          </text>
        </g>
      ))}
      {metrics.samples.map((s, idx) => {
        const cx =
          metrics.samples.length === 1
            ? padL + plotW / 2
            : padL + (idx / (metrics.samples.length - 1)) * plotW;
        const cy = yFor(s.predicted_fake_prob);
        const color = s.true_label === "FAKE" ? "#f43f5e" : "#10b981";
        return (
          <g key={s.filename}>
            <circle cx={cx} cy={cy} r="5" fill={color} stroke="#070d18" strokeWidth="1.5">
              <title>
                {s.filename} ({s.true_label}): p={s.predicted_fake_prob.toFixed(4)}
              </title>
            </circle>
          </g>
        );
      })}
      <text x={width / 2} y={height - 8} textAnchor="middle" className="chart-axis-text">
        Green = True REAL | Rose = True FAKE | Shaded = Experimental Inconclusive Band [{low}, {high}]
      </text>
    </svg>
  );
}
