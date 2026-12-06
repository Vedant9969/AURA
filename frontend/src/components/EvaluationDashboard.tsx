import { useState } from "react";
import { AlertTriangle, Play } from "lucide-react";
import type { EvalRunSize, EvalSplit, EvaluationRunRecord } from "../api/types";
import { Charts } from "./Charts";

interface EvaluationDashboardProps {
  runs: EvaluationRunRecord[];
  onRunEvaluation: (config: {
    split: EvalSplit;
    runSize: EvalRunSize;
    includeAblations: boolean;
  }) => EvaluationRunRecord;
}

export function EvaluationDashboard({ runs, onRunEvaluation }: EvaluationDashboardProps) {
  const [split, setSplit] = useState<EvalSplit>("dev");
  const [runSize, setRunSize] = useState<EvalRunSize>("small");
  const [includeAblations, setIncludeAblations] = useState<boolean>(true);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(runs[0]?.id ?? null);

  const activeRun = runs.find((r) => r.id === selectedRunId) ?? runs[0] ?? null;

  const handleStart = () => {
    const created = onRunEvaluation({ split, runSize, includeAblations });
    setSelectedRunId(created.id);
  };

  return (
    <div className="eval-scroll">
      <div className="eval-container">
        <div className="panel-card">
          <div className="state-card-head eval-controls-head" style={{ marginBottom: 14 }}>
            <div>
              <h2 style={{ margin: 0, fontSize: 16, fontWeight: 600 }}>
                Benchmark Evaluation Controls
              </h2>
              <p style={{ margin: "4px 0 0", fontSize: 13, color: "var(--text-secondary)" }}>
                Compare S1–S5 across splits in local simulated preview mode without touching C7 CSV datasets.
              </p>
            </div>
            <span className="scope-tag temporary">SIMULATED DEMO ADAPTER</span>
          </div>

          <div className="eval-controls-grid">
            <label className="control-field">
              <span className="control-label">Dataset split</span>
              <select
                className="field-select"
                value={split}
                onChange={(e) => setSplit(e.target.value as EvalSplit)}
              >
                <option value="dev">Development (dev)</option>
                <option value="heldout">Heldout (heldout)</option>
              </select>
            </label>

            <label className="control-field">
              <span className="control-label">Run size</span>
              <select
                className="field-select"
                value={runSize}
                onChange={(e) => setRunSize(e.target.value as EvalRunSize)}
              >
                <option value="small">Small (5 cases)</option>
                <option value="medium">Medium (10 cases)</option>
                <option value="full">Full split ({split === "dev" ? 15 : 14} cases)</option>
              </select>
            </label>

            <label className="checkbox-field">
              <input
                type="checkbox"
                checked={includeAblations}
                onChange={(e) => setIncludeAblations(e.target.checked)}
              />
              <span>Include ablations (S1–S4 baselines)</span>
            </label>

            <button type="button" className="btn btn-mint" onClick={handleStart}>
              <Play size={14} />
              <span>Run Simulated Evaluation</span>
            </button>
          </div>
        </div>

        {!activeRun ? (
          <div className="panel-card" style={{ textAlign: "center", padding: "36px 20px" }}>
            <h3 style={{ margin: "0 0 8px", fontSize: 16 }}>No evaluation runs yet</h3>
            <p style={{ margin: "0 auto", maxWidth: 500, color: "var(--text-secondary)", fontSize: 13.5 }}>
              Select a dataset split, run size, and ablation option above, then click{" "}
              <strong>Run Simulated Evaluation</strong> to preview the S1–S5 comparison table,
              profile-match chart, latency chart, and per-case results.
            </p>
          </div>
        ) : (
          <>
            <div className="sim-banner" role="status">
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <AlertTriangle size={16} />
                <span>
                  <strong>SIMULATED DEMO RESULTS:</strong> Generated locally by the demo adapter for UI preview. Measured C7 CSV results are stored in <code>eval/results/</code>.
                </span>
              </div>
              {runs.length > 1 && (
                <select
                  className="field-select"
                  style={{ width: "auto" }}
                  aria-label="Select saved evaluation run"
                  value={activeRun.id}
                  onChange={(e) => setSelectedRunId(e.target.value)}
                >
                  {runs.map((run) => (
                    <option key={run.id} value={run.id}>
                      {run.mode} · {run.split} · {run.caseCount} cases ({new Date(run.createdAt).toLocaleTimeString()})
                    </option>
                  ))}
                </select>
              )}
            </div>

            <div className="panel-card">
              <h3 className="inspector-section-title">Run metadata</h3>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 18, fontSize: 13 }}>
                <span>
                  Mode: <strong style={{ color: "var(--accent-amber)" }}>{activeRun.mode}</strong>
                </span>
                <span>
                  Split: <strong>{activeRun.split}</strong>
                </span>
                <span>
                  Run size: <strong>{activeRun.runSize}</strong> ({activeRun.caseCount} cases)
                </span>
                <span>
                  Ablations: <strong>{activeRun.includeAblations ? "Included" : "S5 only"}</strong>
                </span>
                <span>
                  Duration: <strong>{activeRun.durationSeconds}s</strong>
                </span>
                <span>
                  Timestamp: <strong>{new Date(activeRun.createdAt).toLocaleString()}</strong>
                </span>
              </div>
            </div>

            <div className="panel-card">
              <div className="state-card-head" style={{ marginBottom: 10 }}>
                <h3 style={{ margin: 0, fontSize: 14, fontWeight: 600 }}>
                  System Comparison (S1–S5)
                </h3>
                <span className="scope-tag temporary">{activeRun.mode}</span>
              </div>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>System</th>
                      <th>Checks</th>
                      <th>Profile Match</th>
                      <th>All-Pass</th>
                      <th>Tool Acc</th>
                      <th>Avg In Tokens</th>
                      <th>Avg Latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeRun.summaries.map((row) => (
                      <tr key={row.system} className={row.system === "S5" ? "aura-row" : ""}>
                        <td>
                          {row.system} — {row.label}
                        </td>
                        <td>
                          {row.checksPassed}/{row.checksTotal}
                        </td>
                        <td>{row.profileMatchPct.toFixed(1)}%</td>
                        <td>{row.allPassPct.toFixed(1)}%</td>
                        <td>{row.toolAccuracyPct !== null ? `${row.toolAccuracyPct.toFixed(1)}%` : "N/A"}</td>
                        <td>{row.avgInputTokens}</td>
                        <td>{row.avgLatencySec.toFixed(2)}s</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <Charts summaries={activeRun.summaries} mode={activeRun.mode} />

            <div className="panel-card">
              <div className="state-card-head" style={{ marginBottom: 10 }}>
                <h3 style={{ margin: 0, fontSize: 14, fontWeight: 600 }}>
                  Individual Test-Case Details ({activeRun.cases.length})
                </h3>
                <span className="scope-tag temporary">{activeRun.mode}</span>
              </div>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Case ID</th>
                      <th>Category</th>
                      <th>Prompt</th>
                      <th>S5 Tool</th>
                      <th>S5 Result</th>
                      <th>Latency</th>
                      <th>Note</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeRun.cases.map((tc) => (
                      <tr key={tc.id}>
                        <td>{tc.id}</td>
                        <td>{tc.category}</td>
                        <td style={{ maxWidth: 240 }}>{tc.prompt}</td>
                        <td>{tc.s5Tool}</td>
                        <td style={{ color: tc.s5Passed ? "var(--accent-mint)" : "var(--accent-danger)" }}>
                          {tc.s5Passed ? "PASS" : "FAIL"}
                        </td>
                        <td>{tc.s5LatencySec.toFixed(2)}s</td>
                        <td style={{ color: "var(--text-secondary)" }}>{tc.note}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
