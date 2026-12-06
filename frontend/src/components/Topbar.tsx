import { Menu, PanelRight, Plus, RefreshCw } from "lucide-react";

interface TopbarProps {
  title: string;
  isChatView: boolean;
  isAuraAgentView: boolean;
  isBaselineView: boolean;
  backendOnline: boolean;
  checkingHealth: boolean;
  onOpenSidebar: () => void;
  onToggleInspector: () => void;
  onNewChat: () => void;
  onRefreshHealth: () => void;
}

export function Topbar({
  title,
  isChatView,
  isAuraAgentView,
  isBaselineView,
  backendOnline,
  checkingHealth,
  onOpenSidebar,
  onToggleInspector,
  onNewChat,
  onRefreshHealth,
}: TopbarProps) {
  const showLive = backendOnline && !isBaselineView;
  const statusLabel = isBaselineView
    ? "Preview Mode · Baseline Demo"
    : showLive
      ? "Live API · Connected"
      : "Preview Mode · Demo";

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="btn btn-icon btn-ghost mobile-only-btn"
          onClick={onOpenSidebar}
          aria-label="Open navigation menu"
        >
          <Menu size={18} />
        </button>
        <h1 className="topbar-title">{title}</h1>
      </div>

      <div className="topbar-right">
        <div
          className={`status-pill ${showLive ? "live" : "demo"}`}
          title={
            isBaselineView
              ? "Baselines S1–S4 run in local Demo Adapter mode."
              : showLive
                ? "Connected to local C8 FastAPI backend."
                : "Backend unavailable — running interactive Demo Adapter."
          }
        >
          <span className="status-dot" aria-hidden="true" />
          <span className="status-pill-full">{statusLabel}</span>
          <span className="status-pill-short">
            {isBaselineView ? "Demo" : showLive ? "Live" : "Demo"}
          </span>
          <button
            type="button"
            className="mini-icon-btn"
            onClick={onRefreshHealth}
            aria-label="Check backend status"
            title="Re-check FastAPI /health"
            disabled={checkingHealth}
          >
            <RefreshCw size={12} />
          </button>
        </div>

        {isChatView && (
          <button type="button" className="btn" onClick={onNewChat}>
            <Plus size={15} />
            <span>New chat</span>
          </button>
        )}

        {isAuraAgentView && (
          <button
            type="button"
            className="btn btn-icon inspector-toggle-btn"
            onClick={onToggleInspector}
            aria-label="Toggle agent inspector"
            title="Agent Inspector"
          >
            <PanelRight size={17} />
          </button>
        )}
      </div>
    </header>
  );
}
