import { useState } from "react";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { BASELINE_META } from "./api/demoAdapter";
import type { SystemId } from "./api/types";
import { AgentInspector } from "./components/AgentInspector";
import { Sidebar } from "./components/Sidebar";
import { Topbar } from "./components/Topbar";
import { useAuraWorkspace } from "./hooks/useAuraWorkspace";
import { Evaluation } from "./pages/Evaluation";
import { Workspace } from "./pages/Workspace";

function resolveRouteInfo(pathname: string): {
  title: string;
  systemId: SystemId | null;
} {
  if (pathname === "/s1") return { title: BASELINE_META.s1.title, systemId: "s1" };
  if (pathname === "/s2") return { title: BASELINE_META.s2.title, systemId: "s2" };
  if (pathname === "/s3") return { title: BASELINE_META.s3.title, systemId: "s3" };
  if (pathname === "/s4") return { title: BASELINE_META.s4.title, systemId: "s4" };
  if (pathname === "/evaluation") return { title: "Evaluation", systemId: null };
  return { title: "AURA Agent", systemId: "aura" };
}

function AuraShell() {
  const location = useLocation();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);

  const workspace = useAuraWorkspace();
  const { title, systemId } = resolveRouteInfo(location.pathname);
  const isAuraAgentView = systemId === "aura";
  const isBaselineView = systemId !== null && systemId !== "aura";

  const closeDrawers = () => {
    setSidebarOpen(false);
    setInspectorOpen(false);
  };

  return (
    <div className="app-shell">
      <div
        className={`drawer-backdrop${sidebarOpen || inspectorOpen ? " visible" : ""}`}
        onClick={closeDrawers}
        aria-hidden="true"
      />

      <Sidebar open={sidebarOpen} onClose={() => setSidebarOpen(false)} />

      <div className="main-column">
        <Topbar
          title={title}
          isChatView={systemId !== null}
          isAuraAgentView={isAuraAgentView}
          isBaselineView={isBaselineView}
          backendOnline={workspace.backendOnline}
          checkingHealth={workspace.checkingHealth}
          onOpenSidebar={() => setSidebarOpen(true)}
          onToggleInspector={() => setInspectorOpen((prev) => !prev)}
          onNewChat={() => {
            if (systemId) {
              workspace.clearSystemChat(systemId);
            }
          }}
          onRefreshHealth={() => void workspace.refreshBackendStatus()}
        />

        <Routes>
          <Route
            path="/"
            element={
              <Workspace
                systemId="aura"
                messages={workspace.conversations.aura}
                loading={workspace.loadingBySystem.aura}
                onSend={(text, attachment) => workspace.sendMessage("aura", text, attachment)}
              />
            }
          />
          <Route
            path="/s1"
            element={
              <Workspace
                systemId="s1"
                messages={workspace.conversations.s1}
                loading={workspace.loadingBySystem.s1}
                onSend={(text, attachment) => workspace.sendMessage("s1", text, attachment)}
              />
            }
          />
          <Route
            path="/s2"
            element={
              <Workspace
                systemId="s2"
                messages={workspace.conversations.s2}
                loading={workspace.loadingBySystem.s2}
                onSend={(text, attachment) => workspace.sendMessage("s2", text, attachment)}
              />
            }
          />
          <Route
            path="/s3"
            element={
              <Workspace
                systemId="s3"
                messages={workspace.conversations.s3}
                loading={workspace.loadingBySystem.s3}
                onSend={(text, attachment) => workspace.sendMessage("s3", text, attachment)}
              />
            }
          />
          <Route
            path="/s4"
            element={
              <Workspace
                systemId="s4"
                messages={workspace.conversations.s4}
                loading={workspace.loadingBySystem.s4}
                onSend={(text, attachment) => workspace.sendMessage("s4", text, attachment)}
              />
            }
          />
          <Route
            path="/evaluation"
            element={
              <Evaluation
                runs={workspace.evalRuns}
                onRunEvaluation={workspace.runSimulatedEval}
              />
            }
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </div>

      {isAuraAgentView && (
        <AgentInspector
          open={inspectorOpen}
          onClose={() => setInspectorOpen(false)}
          userState={workspace.activeUserState}
          stateSource={workspace.stateSource}
          latestPlan={workspace.latestPlan}
          recentlyChangedField={workspace.recentlyChangedField}
          onEditField={workspace.editPreference}
        />
      )}
    </div>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <AuraShell />
    </BrowserRouter>
  );
}

export default App;
