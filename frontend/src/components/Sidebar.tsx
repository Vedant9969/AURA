import {
  BarChart3,
  Database,
  MessageSquare,
  MessagesSquare,
  Sparkles,
  UserCheck,
  X,
} from "lucide-react";
import { NavLink } from "react-router-dom";

interface SidebarProps {
  open: boolean;
  onClose: () => void;
}

export function Sidebar({ open, onClose }: SidebarProps) {
  const linkClass = ({ isActive }: { isActive: boolean }) =>
    `nav-item${isActive ? " active" : ""}`;

  return (
    <aside className={`sidebar${open ? " open" : ""}`} aria-label="Primary navigation">
      <div className="sidebar-header">
        <NavLink to="/" className="brand-lockup" onClick={onClose}>
          <span className="brand-symbol" aria-hidden="true" />
          <span className="brand-wordmark">AURA</span>
        </NavLink>
        <button
          type="button"
          className="btn btn-icon btn-ghost mobile-only-btn"
          onClick={onClose}
          aria-label="Close navigation menu"
        >
          <X size={16} />
        </button>
      </div>

      <nav className="sidebar-nav">
        <div className="nav-group">
          <div className="nav-group-label">Workspace</div>
          <NavLink to="/" end className={linkClass} onClick={onClose}>
            <Sparkles size={16} />
            <span>AURA Agent</span>
          </NavLink>
        </div>

        <div className="nav-group">
          <div className="nav-group-label">Baselines</div>
          <NavLink to="/s1" className={linkClass} onClick={onClose}>
            <MessageSquare size={16} />
            <span>S1 — Current question</span>
          </NavLink>
          <NavLink to="/s2" className={linkClass} onClick={onClose}>
            <MessagesSquare size={16} />
            <span>S2 — Chat history</span>
          </NavLink>
          <NavLink to="/s3" className={linkClass} onClick={onClose}>
            <Database size={16} />
            <span>S3 — RAG memory</span>
          </NavLink>
          <NavLink to="/s4" className={linkClass} onClick={onClose}>
            <UserCheck size={16} />
            <span>S4 — Static profile</span>
          </NavLink>
        </div>

        <div className="nav-group">
          <div className="nav-group-label">Research</div>
          <NavLink to="/evaluation" className={linkClass} onClick={onClose}>
            <BarChart3 size={16} />
            <span>Evaluation</span>
          </NavLink>
        </div>
      </nav>

      <div className="sidebar-footer">
        <span>Adaptive User-aware</span>
        <span>Reasoning Assistant · C9</span>
      </div>
    </aside>
  );
}
