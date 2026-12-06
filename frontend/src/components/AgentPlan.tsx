import type { InspectorPlanState, ToolName } from "../api/types";

const TOOL_DISPLAY: Record<ToolName, string> = {
  calculator: "Calculator",
  document_rag: "Document RAG",
  direct_answer: "Direct Answer",
};

export function AgentPlan({ plan }: { plan: InspectorPlanState | null }) {
  if (!plan) {
    return (
      <div className="state-card">
        <div className="state-label">No execution plan yet</div>
        <div className="state-value empty">
          Send a message in AURA Agent to inspect response style, selected tool, active goal, retrieved memory count, and tool output.
        </div>
      </div>
    );
  }

  const rows: { label: string; value: string; empty?: boolean }[] = [
    { label: "Response style", value: plan.responseStyle },
    { label: "Selected tool", value: TOOL_DISPLAY[plan.selectedTool] ?? plan.selectedTool },
    { label: "Language", value: plan.language },
    { label: "Goal", value: plan.goal },
    { label: "Retrieved-message count", value: String(plan.retrievedCount) },
    {
      label: "Tool output",
      value: plan.toolOutput ?? "None (no external tool output)",
      empty: plan.toolOutput === null,
    },
  ];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <h3 className="inspector-section-title">Latest execution plan</h3>
      {rows.map((row) => (
        <div key={row.label} className="state-card" data-plan-field={row.label}>
          <span className="state-label">{row.label}</span>
          <div className={`state-value${row.empty ? " empty" : ""}`}>{row.value}</div>
        </div>
      ))}

      <div className="state-card">
        <span className="state-label">Planner rationale</span>
        <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>{plan.rationale}</div>
      </div>
    </div>
  );
}
