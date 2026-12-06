import { useState } from "react";
import { Check, Pencil, Trash2, X } from "lucide-react";
import type { DemoUserState, UserPreferencesSnapshot } from "../api/types";

interface UserStateProps {
  userState: DemoUserState;
  stateSource: "live_api" | "demo";
  recentlyChangedField: string | null;
  onEditField: (field: keyof UserPreferencesSnapshot, value: string | null) => Promise<void>;
}

interface FieldSpec {
  key: keyof UserPreferencesSnapshot;
  label: string;
  options: readonly string[];
  emptyText: string;
}

const PERSISTENT_FIELDS: readonly FieldSpec[] = [
  {
    key: "answer_length",
    label: "Answer length",
    options: ["concise", "detailed"],
    emptyText: "Not set — adapts automatically when you ask for concise or detailed replies.",
  },
  {
    key: "language",
    label: "Language",
    options: ["English", "Hindi"],
    emptyText: "Not set — defaults to English.",
  },
  {
    key: "example_style",
    label: "Example style",
    options: ["practical", "theoretical", "code"],
    emptyText: "Not set — mention practical, theoretical, or code examples.",
  },
  {
    key: "knowledge_level",
    label: "Knowledge level",
    options: ["beginner", "intermediate", "advanced"],
    emptyText: "Not set — mention beginner, intermediate, or advanced depth.",
  },
];

function formatDisplayValue(val: string | null): string {
  if (!val) return "";
  return val.charAt(0).toUpperCase() + val.slice(1);
}

function formatTime(iso: string): string {
  try {
    return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return iso;
  }
}

export function UserState({
  userState,
  stateSource,
  recentlyChangedField,
  onEditField,
}: UserStateProps) {
  const [editingKey, setEditingKey] = useState<keyof UserPreferencesSnapshot | null>(null);
  const [draftValue, setDraftValue] = useState<string>("");
  const [busyKey, setBusyKey] = useState<string | null>(null);

  const startEdit = (key: keyof UserPreferencesSnapshot, current: string | null, fallback = "") => {
    setEditingKey(key);
    setDraftValue(current ?? fallback);
  };

  const commitEdit = async (key: keyof UserPreferencesSnapshot) => {
    setBusyKey(key);
    try {
      await onEditField(key, draftValue.trim() || null);
      setEditingKey(null);
    } finally {
      setBusyKey(null);
    }
  };

  const clearField = async (key: keyof UserPreferencesSnapshot) => {
    setBusyKey(key);
    try {
      await onEditField(key, null);
    } finally {
      setBusyKey(null);
    }
  };

  return (
    <>
      <div>
        <h3 className="inspector-section-title">
          Persistent preferences ({stateSource === "live_api" ? "PostgreSQL" : "Local Demo"})
        </h3>
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          {PERSISTENT_FIELDS.map((spec) => {
            const value = userState.preferences[spec.key];
            const isEditing = editingKey === spec.key;
            const isChanged = recentlyChangedField === spec.key;

            return (
              <div
                key={spec.key}
                className={`state-card${isChanged ? " changed" : ""}`}
                data-field={spec.key}
              >
                <div className="state-card-head">
                  <span className="state-label">{spec.label}</span>
                  <div className="state-actions">
                    {isChanged && <span className="scope-tag long_term">Updated</span>}
                    {!isEditing && (
                      <>
                        <button
                          type="button"
                          className="mini-icon-btn"
                          onClick={() => startEdit(spec.key, value, spec.options[0])}
                          aria-label={`Edit ${spec.label}`}
                          title={`Edit ${spec.label}`}
                          disabled={busyKey === spec.key}
                        >
                          <Pencil size={12} />
                        </button>
                        {value && (
                          <button
                            type="button"
                            className="mini-icon-btn"
                            onClick={() => void clearField(spec.key)}
                            aria-label={`Delete ${spec.label}`}
                            title={`Delete ${spec.label}`}
                            disabled={busyKey === spec.key}
                          >
                            <Trash2 size={12} />
                          </button>
                        )}
                      </>
                    )}
                  </div>
                </div>

                {isEditing ? (
                  <div className="state-edit-row">
                    <select
                      className="field-select"
                      value={draftValue}
                      onChange={(e) => setDraftValue(e.target.value)}
                      aria-label={`Select ${spec.label}`}
                    >
                      {spec.options.map((opt) => (
                        <option key={opt} value={opt}>
                          {formatDisplayValue(opt)}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      className="mini-icon-btn"
                      onClick={() => void commitEdit(spec.key)}
                      aria-label={`Save ${spec.label}`}
                    >
                      <Check size={14} />
                    </button>
                    <button
                      type="button"
                      className="mini-icon-btn"
                      onClick={() => setEditingKey(null)}
                      aria-label={`Cancel editing ${spec.label}`}
                    >
                      <X size={14} />
                    </button>
                  </div>
                ) : value ? (
                  <div className="state-value">{formatDisplayValue(value)}</div>
                ) : (
                  <div className="state-value empty">{spec.emptyText}</div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <div>
        <h3 className="inspector-section-title">Temporary context (Session-scoped)</h3>
        <div
          className={`state-card temp${recentlyChangedField === "temporary_context" ? " changed" : ""}`}
          data-field="temporary_context"
        >
          <div className="state-card-head">
            <span className="state-label">Temporary context</span>
            <div className="state-actions">
              <span className="scope-tag temporary">Temporary</span>
              {editingKey !== "temporary_context" && (
                <>
                  <button
                    type="button"
                    className="mini-icon-btn"
                    onClick={() =>
                      startEdit(
                        "temporary_context",
                        userState.preferences.temporary_context,
                        "Review preparation",
                      )
                    }
                    aria-label="Edit Temporary context"
                    title="Edit Temporary context"
                  >
                    <Pencil size={12} />
                  </button>
                  {userState.preferences.temporary_context && (
                    <button
                      type="button"
                      className="mini-icon-btn"
                      onClick={() => void clearField("temporary_context")}
                      aria-label="Delete Temporary context"
                      title="Delete Temporary context"
                    >
                      <Trash2 size={12} />
                    </button>
                  )}
                </>
              )}
            </div>
          </div>

          {editingKey === "temporary_context" ? (
            <div className="state-edit-row">
              <input
                type="text"
                className="field-input"
                value={draftValue}
                onChange={(e) => setDraftValue(e.target.value)}
                aria-label="Temporary context value"
                placeholder="e.g., Review preparation"
              />
              <button
                type="button"
                className="mini-icon-btn"
                onClick={() => void commitEdit("temporary_context")}
                aria-label="Save Temporary context"
              >
                <Check size={14} />
              </button>
              <button
                type="button"
                className="mini-icon-btn"
                onClick={() => setEditingKey(null)}
                aria-label="Cancel editing Temporary context"
              >
                <X size={14} />
              </button>
            </div>
          ) : userState.preferences.temporary_context ? (
            <div className="state-value">{userState.preferences.temporary_context}</div>
          ) : (
            <div className="state-value empty">
              None active — temporary review or task goals stay isolated from persistent settings.
            </div>
          )}
        </div>
      </div>

      <div>
        <h3 className="inspector-section-title">Change history</h3>
        {userState.history.length === 0 ? (
          <div className="state-card">
            <div className="state-value empty">
              No changes yet. Preference updates and overrides appear here chronologically.
            </div>
          </div>
        ) : (
          <div className="history-list">
            {userState.history.map((entry) => (
              <div key={entry.id} className="history-entry">
                <div className="history-entry-top">
                  <span>{entry.field.replace("_", " ")}</span>
                  <span className={`scope-tag ${entry.scope}`}>
                    {entry.scope === "temporary" ? "Temporary" : "Persistent"}
                  </span>
                </div>
                <div style={{ color: "var(--text-secondary)" }}>
                  {entry.previousValue ? formatDisplayValue(entry.previousValue) : "Unset"}
                  {" -> "}
                  <strong style={{ color: "var(--text-primary)" }}>
                    {entry.newValue ? formatDisplayValue(entry.newValue) : "Cleared"}
                  </strong>
                </div>
                <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  {entry.action} · {formatTime(entry.changedAt)}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </>
  );
}
