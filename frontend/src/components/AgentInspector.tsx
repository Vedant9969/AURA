import { useState } from "react";
import { X } from "lucide-react";
import type {
  DemoUserState,
  InspectorPlanState,
  UserPreferencesSnapshot,
} from "../api/types";
import { AgentPlan } from "./AgentPlan";
import { UserState } from "./UserState";

interface AgentInspectorProps {
  open: boolean;
  onClose: () => void;
  userState: DemoUserState;
  stateSource: "live_api" | "demo";
  latestPlan: InspectorPlanState | null;
  recentlyChangedField: string | null;
  onEditField: (field: keyof UserPreferencesSnapshot, value: string | null) => Promise<void>;
}

export function AgentInspector({
  open,
  onClose,
  userState,
  stateSource,
  latestPlan,
  recentlyChangedField,
  onEditField,
}: AgentInspectorProps) {
  const [activeTab, setActiveTab] = useState<"state" | "plan">("state");

  return (
    <aside
      className={`inspector${open ? " open" : ""}`}
      aria-label="Agent Inspector"
    >
      <div className="inspector-header">
        <div className="tablist" role="tablist" aria-label="Inspector views">
          <button
            type="button"
            role="tab"
            id="tab-user-state"
            aria-selected={activeTab === "state"}
            aria-controls="panel-user-state"
            className={`tab-btn${activeTab === "state" ? " active" : ""}`}
            onClick={() => setActiveTab("state")}
          >
            User state
          </button>
          <button
            type="button"
            role="tab"
            id="tab-agent-plan"
            aria-selected={activeTab === "plan"}
            aria-controls="panel-agent-plan"
            className={`tab-btn${activeTab === "plan" ? " active" : ""}`}
            onClick={() => setActiveTab("plan")}
          >
            Agent plan
          </button>
        </div>

        <button
          type="button"
          className="btn btn-icon btn-ghost inspector-toggle-btn"
          onClick={onClose}
          aria-label="Close agent inspector"
        >
          <X size={16} />
        </button>
      </div>

      <div
        className="inspector-body"
        role="tabpanel"
        id={activeTab === "state" ? "panel-user-state" : "panel-agent-plan"}
        aria-labelledby={activeTab === "state" ? "tab-user-state" : "tab-agent-plan"}
      >
        {activeTab === "state" ? (
          <UserState
            userState={userState}
            stateSource={stateSource}
            recentlyChangedField={recentlyChangedField}
            onEditField={onEditField}
          />
        ) : (
          <AgentPlan plan={latestPlan} />
        )}
      </div>
    </aside>
  );
}
