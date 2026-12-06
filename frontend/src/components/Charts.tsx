import type { EvalSystemSummary } from "../api/types";

interface ChartsProps {
  summaries: EvalSystemSummary[];
  mode: "SIMULATED" | "MEASURED";
}

export function Charts({ summaries, mode }: ChartsProps) {
  const maxLatency = Math.max(...summaries.map((s) => s.avgLatencySec), 1);

  return (
    <div className="charts-grid">
      <div className="panel-card">
        <div className="state-card-head">
          <h3 style={{ margin: 0, fontSize: 14, fontWeight: 600 }}>Profile-match rate (%)</h3>
          <span className="scope-tag temporary">{mode}</span>
        </div>
        <div className="chart-bars" role="img" aria-label="Profile-match chart across systems">
          {summaries.map((row) => (
            <div key={row.system} className="chart-row">
              <span style={{ color: row.system === "S5" ? "var(--accent-mint)" : "var(--text-secondary)", fontWeight: 600 }}>
                {row.system}
              </span>
              <div className="chart-track">
                <div
                  className={`chart-fill${row.system === "S5" ? " highlight" : ""}`}
                  style={{ width: `${Math.min(100, row.profileMatchPct)}%` }}
                />
              </div>
              <span style={{ textAlign: "right", color: "var(--text-primary)", fontVariantNumeric: "tabular-nums" }}>
                {row.profileMatchPct.toFixed(1)}%
              </span>
            </div>
          ))}
        </div>
      </div>

      <div className="panel-card">
        <div className="state-card-head">
          <h3 style={{ margin: 0, fontSize: 14, fontWeight: 600 }}>Average latency (seconds)</h3>
          <span className="scope-tag temporary">{mode}</span>
        </div>
        <div className="chart-bars" role="img" aria-label="Latency chart across systems">
          {summaries.map((row) => (
            <div key={row.system} className="chart-row">
              <span style={{ color: row.system === "S5" ? "var(--accent-mint)" : "var(--text-secondary)", fontWeight: 600 }}>
                {row.system}
              </span>
              <div className="chart-track">
                <div
                  className={`chart-fill${row.system === "S5" ? " highlight" : ""}`}
                  style={{ width: `${Math.min(100, (row.avgLatencySec / maxLatency) * 100)}%` }}
                />
              </div>
              <span style={{ textAlign: "right", color: "var(--text-primary)", fontVariantNumeric: "tabular-nums" }}>
                {row.avgLatencySec.toFixed(2)}s
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
