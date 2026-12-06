import { useCallback, useEffect, useState } from "react";
import { auraAdapter } from "../api/adapter";
import { generateSimulatedEvaluationRun } from "../api/demoAdapter";
import type {
  AttachmentData,
  ChatMessage,
  DemoUserState,
  EvalRunSize,
  EvalSplit,
  EvaluationRunRecord,
  InspectorPlanState,
  Scope,
  StateField,
  SystemId,
  UserPreferencesSnapshot,
} from "../api/types";
import {
  type ConversationsMap,
  loadConversations,
  loadDemoState,
  loadEvalRuns,
  loadLatestPlan,
  loadOrCreateUserId,
  saveConversations,
  saveDemoState,
  saveEvalRuns,
  saveLatestPlan,
} from "../utils/storage";

export function useAuraWorkspace() {
  const [userId] = useState<string>(() => loadOrCreateUserId());
  const [conversations, setConversations] = useState<ConversationsMap>(() => loadConversations());
  const [demoState, setDemoState] = useState<DemoUserState>(() => loadDemoState());
  const [liveState, setLiveState] = useState<DemoUserState | null>(null);
  const [latestPlan, setLatestPlan] = useState<InspectorPlanState | null>(() => loadLatestPlan());
  const [evalRuns, setEvalRuns] = useState<EvaluationRunRecord[]>(() => loadEvalRuns());
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [checkingHealth, setCheckingHealth] = useState<boolean>(true);
  const [loadingBySystem, setLoadingBySystem] = useState<Record<SystemId, boolean>>({
    aura: false,
    s1: false,
    s2: false,
    s3: false,
    s4: false,
  });
  const [recentlyChangedField, setRecentlyChangedField] = useState<string | null>(null);

  useEffect(() => {
    saveConversations(conversations);
  }, [conversations]);

  useEffect(() => {
    saveDemoState(demoState);
  }, [demoState]);

  useEffect(() => {
    saveLatestPlan(latestPlan);
  }, [latestPlan]);

  useEffect(() => {
    saveEvalRuns(evalRuns);
  }, [evalRuns]);

  const refreshBackendStatus = useCallback(async () => {
    setCheckingHealth(true);
    const { online } = await auraAdapter.checkHealth();
    setBackendOnline(online);
    if (online) {
      try {
        const view = await auraAdapter.fetchUserState(userId);
        setLiveState({ preferences: view.preferences, history: view.history });
      } catch {
        setLiveState(null);
      }
    } else {
      setLiveState(null);
    }
    setCheckingHealth(false);
  }, [userId]);

  useEffect(() => {
    void refreshBackendStatus();
  }, [refreshBackendStatus]);

  const markFieldChanged = useCallback((fieldKey: string) => {
    setRecentlyChangedField(fieldKey);
    window.setTimeout(() => {
      setRecentlyChangedField((prev) => (prev === fieldKey ? null : prev));
    }, 2400);
  }, []);

  const sendMessage = useCallback(
    async (systemId: SystemId, rawText: string, attachment?: AttachmentData | null) => {
      const trimmed = rawText.trim();
      if (!trimmed && !attachment) {
        return;
      }
      const messageContent = trimmed || `Please inspect the attached file: ${attachment?.name}`;
      const priorMessages = conversations[systemId];

      const userMsg: ChatMessage = {
        id: `usr_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        role: "user",
        content: messageContent,
        timestamp: new Date().toISOString(),
        ...(attachment
          ? { attachment: { name: attachment.name, sizeBytes: attachment.sizeBytes } }
          : {}),
      };

      setConversations((prev) => ({
        ...prev,
        [systemId]: [...prev[systemId], userMsg],
      }));
      setLoadingBySystem((prev) => ({ ...prev, [systemId]: true }));

      try {
        const outcome = await auraAdapter.sendMessage({
          systemId,
          userId,
          message: messageContent,
          history: priorMessages,
          demoState,
          backendOnline,
          attachment,
        });

        setConversations((prev) => ({
          ...prev,
          [systemId]: [...prev[systemId], outcome.assistantMessage],
        }));

        if (systemId === "aura") {
          if (outcome.plan) {
            setLatestPlan(outcome.plan);
          }
          if (outcome.demoState) {
            const oldPrefs = demoState.preferences;
            const newPrefs = outcome.demoState.preferences;
            for (const key of Object.keys(newPrefs) as (keyof UserPreferencesSnapshot)[]) {
              if (oldPrefs[key] !== newPrefs[key]) {
                markFieldChanged(key);
              }
            }
            setDemoState(outcome.demoState);
          }
          if (outcome.liveSyncNeeded) {
            try {
              const view = await auraAdapter.fetchUserState(userId);
              setLiveState({ preferences: view.preferences, history: view.history });
            } catch {
              // Keep existing snapshot if secondary refresh fails
            }
          }
        }
      } catch (err) {
        const errorMessage =
          err instanceof Error ? err.message : "Failed to process message. Please try again.";
        const errMsg: ChatMessage = {
          id: `err_${Date.now()}`,
          role: "error",
          content: errorMessage,
          timestamp: new Date().toISOString(),
        };
        setConversations((prev) => ({
          ...prev,
          [systemId]: [...prev[systemId], errMsg],
        }));
      } finally {
        setLoadingBySystem((prev) => ({ ...prev, [systemId]: false }));
      }
    },
    [backendOnline, conversations, demoState, markFieldChanged, userId],
  );

  const clearSystemChat = useCallback((systemId: SystemId) => {
    setConversations((prev) => ({
      ...prev,
      [systemId]: [],
    }));
  }, []);

  const editPreference = useCallback(
    async (field: keyof UserPreferencesSnapshot, value: string | null) => {
      if (backendOnline && liveState) {
        const mappedField: StateField = field === "temporary_context" ? "current_goal" : field;
        if (value === null) {
          const scope: Scope | undefined =
            field === "temporary_context" ? "temporary" : undefined;
          const view = await auraAdapter.revokeLiveStateField(userId, mappedField, scope);
          setLiveState({ preferences: view.preferences, history: view.history });
          markFieldChanged(field);
          return;
        }
        await sendMessage("aura", `Set ${mappedField.replace("_", " ")} to ${value}`);
        return;
      }

      const next = auraAdapter.applyDemoEdit(demoState, field, value);
      setDemoState(next);
      markFieldChanged(field);
    },
    [backendOnline, demoState, liveState, markFieldChanged, sendMessage, userId],
  );

  const runSimulatedEval = useCallback(
    (config: { split: EvalSplit; runSize: EvalRunSize; includeAblations: boolean }) => {
      const run = generateSimulatedEvaluationRun(config);
      setEvalRuns((prev) => [run, ...prev].slice(0, 12));
      return run;
    },
    [],
  );

  const activeUserState: DemoUserState =
    backendOnline && liveState ? liveState : demoState;

  return {
    userId,
    conversations,
    activeUserState,
    stateSource: backendOnline && liveState ? ("live_api" as const) : ("demo" as const),
    latestPlan,
    evalRuns,
    backendOnline,
    checkingHealth,
    loadingBySystem,
    recentlyChangedField,
    refreshBackendStatus,
    sendMessage,
    clearSystemChat,
    editPreference,
    runSimulatedEval,
  };
}
