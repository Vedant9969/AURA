import { auraApiClient, ApiClientError } from "./client";
import { applyManualDemoStateEdit, runAuraDemoTurn, runBaselineDemoTurn } from "./demoAdapter";
import type {
  AttachmentData,
  ChatMessage,
  ChatResponse,
  ChatTurnInput,
  DemoChangeHistoryRecord,
  DemoUserState,
  HealthResponse,
  InspectorPlanState,
  Scope,
  StateField,
  StateHistoryEntry,
  StoredStateItem,
  SystemId,
  UserPreferencesSnapshot,
} from "./types";

export interface UnifiedStateView {
  source: "live_api" | "demo";
  preferences: UserPreferencesSnapshot;
  history: DemoChangeHistoryRecord[];
}

export interface SendMessageInput {
  systemId: SystemId;
  userId: string;
  message: string;
  history: ChatMessage[];
  demoState: DemoUserState;
  backendOnline: boolean;
  attachment?: AttachmentData | null;
}

export interface SendMessageOutcome {
  assistantMessage: ChatMessage;
  plan?: InspectorPlanState;
  demoState?: DemoUserState;
  usedDemoFallback: boolean;
  liveSyncNeeded: boolean;
}

function mapChatResponseToPlan(
  resp: ChatResponse,
  prefs: UserPreferencesSnapshot,
): InspectorPlanState {
  const goalFromMemory = resp.retrieved_memory.find((m) => m.field === "current_goal")?.value;
  const langFromMemory = resp.retrieved_memory.find((m) => m.field === "language")?.value;
  const numericToolHint =
    resp.selected_tool === "calculator"
      ? resp.response.match(/-?\d+(?:\.\d+)?/)?.[0] ?? resp.tool_status
      : resp.selected_tool === "document_rag"
        ? `RAG status: ${resp.tool_status}`
        : null;

  return {
    responseStyle: resp.plan.response_style || "Balanced",
    selectedTool: resp.selected_tool,
    language: langFromMemory ?? prefs.language ?? "English",
    goal: goalFromMemory ?? prefs.temporary_context ?? resp.plan.user_intent,
    retrievedCount: resp.retrieved_memory.length,
    toolOutput: numericToolHint,
    rationale: resp.plan.rationale,
    toolStatus: resp.tool_status,
    updatedAt: new Date().toISOString(),
  };
}

export function mapBackendStateToView(
  effectiveState: Record<string, StoredStateItem>,
  historyEntries: StateHistoryEntry[],
): UnifiedStateView {
  const prefs: UserPreferencesSnapshot = {
    answer_length:
      (effectiveState.answer_length?.value as UserPreferencesSnapshot["answer_length"]) ?? null,
    language: (effectiveState.language?.value as UserPreferencesSnapshot["language"]) ?? null,
    example_style:
      (effectiveState.example_style?.value as UserPreferencesSnapshot["example_style"]) ?? null,
    knowledge_level:
      (effectiveState.knowledge_level?.value as UserPreferencesSnapshot["knowledge_level"]) ?? null,
    temporary_context: effectiveState.current_goal?.value ?? null,
  };

  const history: DemoChangeHistoryRecord[] = [...historyEntries]
    .reverse()
    .map((entry) => {
      const targetState = entry.new_state ?? entry.previous_state;
      return {
        id: `srv_${entry.id}`,
        field: targetState?.field ?? "answer_length",
        action: entry.action,
        scope: targetState?.scope ?? "long_term",
        previousValue: entry.previous_state?.value ?? null,
        newValue: entry.new_state?.value ?? null,
        changedAt: entry.changed_at,
        note: `Version ${entry.version} (${entry.action})`,
      };
    });

  return {
    source: "live_api",
    preferences: prefs,
    history,
  };
}

export const auraAdapter = {
  async checkHealth(): Promise<{ online: boolean; health: HealthResponse | null }> {
    try {
      const health = await auraApiClient.getHealth();
      return { online: health.status === "ok", health };
    } catch {
      return { online: false, health: null };
    }
  },

  async fetchUserState(userId: string): Promise<UnifiedStateView> {
    const [stateRes, historyRes] = await Promise.all([
      auraApiClient.getUserState(userId, true),
      auraApiClient.getUserStateHistory(userId),
    ]);
    return mapBackendStateToView(stateRes.effective_state, historyRes.history);
  },

  async revokeLiveStateField(
    userId: string,
    field: StateField,
    scope?: Scope,
  ): Promise<UnifiedStateView> {
    await auraApiClient.revokeUserState(userId, field, scope);
    return auraAdapter.fetchUserState(userId);
  },

  applyDemoEdit(
    demoState: DemoUserState,
    field: keyof UserPreferencesSnapshot,
    value: string | null,
  ): DemoUserState {
    return applyManualDemoStateEdit(demoState, field, value);
  },

  async sendMessage(input: SendMessageInput): Promise<SendMessageOutcome> {
    const { systemId, userId, message, history, demoState, backendOnline, attachment } = input;

    // Baseline S1-S4 have no backend endpoints in C8; always use the clearly labeled demo adapter.
    if (systemId !== "aura") {
      const demoResult = runBaselineDemoTurn(systemId, message, history, attachment);
      return {
        assistantMessage: {
          id: `msg_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
          role: "assistant",
          content: demoResult.response,
          timestamp: new Date().toISOString(),
          meta: {
            mode: "demo",
            modelUsed: demoResult.modelUsed,
            selectedTool: demoResult.selectedTool,
            toolStatus: demoResult.toolStatus,
            latencySeconds: demoResult.latencySeconds,
            baselineNote: demoResult.baselineNote,
            memoryCount: demoResult.memoryCount,
          },
        },
        usedDemoFallback: true,
        liveSyncNeeded: false,
      };
    }

    // Live API path when AURA backend is online and no local-only attachment blocks it.
    if (backendOnline) {
      const turnHistory: ChatTurnInput[] = history
        .filter((item) => item.role === "user" || item.role === "assistant")
        .slice(-20)
        .map((item) => ({
          role: item.role === "user" ? "user" : "assistant",
          content: item.content,
        }));

      const livePrompt = attachment
        ? `${message}\n\n[Attached local text (${attachment.name})]:\n${attachment.content.slice(0, 2000)}`
        : message;

      try {
        const resp = await auraApiClient.chat({
          user_id: userId,
          message: livePrompt,
          history: turnHistory,
        });
        const plan = mapChatResponseToPlan(resp, demoState.preferences);
        return {
          assistantMessage: {
            id: resp.request_id || `msg_${Date.now()}`,
            role: "assistant",
            content: resp.response,
            timestamp: new Date().toISOString(),
            meta: {
              mode: "live_api",
              modelUsed: resp.model_used,
              selectedTool: resp.selected_tool,
              toolStatus: resp.tool_status,
              toolOutput: plan.toolOutput,
              latencySeconds: resp.latency_seconds,
              tokens: resp.tokens,
              memoryCount: resp.retrieved_memory.length,
            },
          },
          plan,
          usedDemoFallback: false,
          liveSyncNeeded: true,
        };
      } catch (err) {
        // Explicit server validation/pipeline errors surface directly; unreachable network falls back cleanly to Demo Mode.
        if (err instanceof ApiClientError && !err.isNetworkOrTimeout) {
          throw err;
        }
      }
    }

    const demoResult = runAuraDemoTurn(message, demoState, attachment);
    return {
      assistantMessage: {
        id: `msg_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        role: "assistant",
        content: demoResult.response,
        timestamp: new Date().toISOString(),
        meta: {
          mode: "demo",
          modelUsed: demoResult.modelUsed,
          selectedTool: demoResult.selectedTool,
          toolStatus: demoResult.toolStatus,
          toolOutput: demoResult.toolOutput,
          latencySeconds: demoResult.latencySeconds,
          memoryCount: demoResult.memoryCount,
        },
      },
      plan: demoResult.plan,
      demoState: demoResult.updatedState,
      usedDemoFallback: true,
      liveSyncNeeded: false,
    };
  },
};
