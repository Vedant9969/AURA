import type {
  ChatMessage,
  DemoUserState,
  EvaluationRunRecord,
  InspectorPlanState,
  SystemId,
} from "../api/types";

const STORAGE_KEYS = {
  userId: "aura.c9.userId",
  conversations: "aura.c9.conversations.v1",
  demoState: "aura.c9.demoState.v1",
  latestPlan: "aura.c9.latestPlan.v1",
  evalRuns: "aura.c9.evalRuns.v1",
} as const;

export type ConversationsMap = Record<SystemId, ChatMessage[]>;

export function createEmptyConversations(): ConversationsMap {
  return {
    aura: [],
    s1: [],
    s2: [],
    s3: [],
    s4: [],
  };
}

export function createEmptyDemoState(): DemoUserState {
  return {
    preferences: {
      answer_length: null,
      language: null,
      example_style: null,
      knowledge_level: null,
      temporary_context: null,
    },
    history: [],
  };
}

function safeParseJson<T>(raw: string | null, fallback: T): T {
  if (!raw) {
    return fallback;
  }
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export function loadOrCreateUserId(): string {
  const existing = window.localStorage.getItem(STORAGE_KEYS.userId);
  if (existing && existing.trim()) {
    return existing.trim();
  }
  const fresh = "aura_local_user";
  window.localStorage.setItem(STORAGE_KEYS.userId, fresh);
  return fresh;
}

export function loadConversations(): ConversationsMap {
  const empty = createEmptyConversations();
  const parsed = safeParseJson<Partial<ConversationsMap>>(
    window.localStorage.getItem(STORAGE_KEYS.conversations),
    empty,
  );
  return {
    aura: Array.isArray(parsed.aura) ? parsed.aura : [],
    s1: Array.isArray(parsed.s1) ? parsed.s1 : [],
    s2: Array.isArray(parsed.s2) ? parsed.s2 : [],
    s3: Array.isArray(parsed.s3) ? parsed.s3 : [],
    s4: Array.isArray(parsed.s4) ? parsed.s4 : [],
  };
}

export function saveConversations(conversations: ConversationsMap): void {
  window.localStorage.setItem(STORAGE_KEYS.conversations, JSON.stringify(conversations));
}

export function loadDemoState(): DemoUserState {
  const fallback = createEmptyDemoState();
  const parsed = safeParseJson<Partial<DemoUserState>>(
    window.localStorage.getItem(STORAGE_KEYS.demoState),
    fallback,
  );
  return {
    preferences: {
      answer_length: parsed.preferences?.answer_length ?? null,
      language: parsed.preferences?.language ?? null,
      example_style: parsed.preferences?.example_style ?? null,
      knowledge_level: parsed.preferences?.knowledge_level ?? null,
      temporary_context: parsed.preferences?.temporary_context ?? null,
    },
    history: Array.isArray(parsed.history) ? parsed.history : [],
  };
}

export function saveDemoState(state: DemoUserState): void {
  window.localStorage.setItem(STORAGE_KEYS.demoState, JSON.stringify(state));
}

export function loadLatestPlan(): InspectorPlanState | null {
  return safeParseJson<InspectorPlanState | null>(
    window.localStorage.getItem(STORAGE_KEYS.latestPlan),
    null,
  );
}

export function saveLatestPlan(plan: InspectorPlanState | null): void {
  if (!plan) {
    window.localStorage.removeItem(STORAGE_KEYS.latestPlan);
    return;
  }
  window.localStorage.setItem(STORAGE_KEYS.latestPlan, JSON.stringify(plan));
}

export function loadEvalRuns(): EvaluationRunRecord[] {
  const parsed = safeParseJson<EvaluationRunRecord[]>(
    window.localStorage.getItem(STORAGE_KEYS.evalRuns),
    [],
  );
  return Array.isArray(parsed) ? parsed : [];
}

export function saveEvalRuns(runs: EvaluationRunRecord[]): void {
  window.localStorage.setItem(STORAGE_KEYS.evalRuns, JSON.stringify(runs));
}
