export type SystemId = "aura" | "s1" | "s2" | "s3" | "s4";

export type TurnRole = "system" | "user" | "assistant";
export type ToolName = "calculator" | "document_rag" | "direct_answer";
export type StateField =
  | "answer_length"
  | "knowledge_level"
  | "example_style"
  | "language"
  | "urgency"
  | "current_goal";
export type Scope = "long_term" | "temporary";
export type StateSource = "explicit" | "inferred" | "feedback";
export type HistoryAction = "created" | "updated" | "deactivated";

export interface ChatTurnInput {
  role: TurnRole;
  content: string;
}

export interface ChatRequest {
  user_id: string;
  message: string;
  history?: ChatTurnInput[];
  model?: string | null;
}

export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
  extraction_input_tokens: number;
  extraction_output_tokens: number;
  generation_input_tokens: number;
  generation_output_tokens: number;
}

export interface PlanDecision {
  user_intent: string;
  requires_memory: boolean;
  requires_tool: boolean;
  selected_tool: ToolName;
  response_style: string;
  rationale: string;
}

export interface MemoryReference {
  id: number;
  field: StateField;
  value: string;
  scope: Scope;
  source: StateSource;
  priority: number;
  reason: string;
}

export interface ChatResponse {
  request_id: string;
  user_id: string;
  message: string;
  response: string;
  model_used: string;
  selected_tool: ToolName;
  tool_status: string;
  plan: PlanDecision;
  retrieved_memory: MemoryReference[];
  tokens: TokenUsage;
  latency_seconds: number;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  database: "ok" | "unavailable";
  ollama: "ok" | "unavailable";
  models: Record<string, string>;
}

export interface StateItem {
  field: StateField;
  value: string;
  confidence: number;
  source: StateSource;
  timestamp: string;
  scope: Scope;
  priority: number;
  active: boolean;
}

export interface StoredStateItem extends StateItem {
  id: number;
  user_id: string;
  expires_at?: string | null;
  created_at: string;
  updated_at: string;
}

export interface StateHistoryEntry {
  id: number;
  state_item_id: number;
  user_id: string;
  version: number;
  action: HistoryAction;
  previous_state?: StateItem | null;
  new_state?: StateItem | null;
  changed_at: string;
}

export interface StateListResponse {
  user_id: string;
  effective_state: Record<string, StoredStateItem>;
  items: StoredStateItem[];
}

export interface StateHistoryResponse {
  user_id: string;
  history: StateHistoryEntry[];
}

export interface ResolutionResult {
  outcome: string;
  field?: StateField | null;
  decision: string;
  explanation: string;
  active_item?: StoredStateItem | null;
  previous_item?: StoredStateItem | null;
  expired_items: StoredStateItem[];
  affected_items: StoredStateItem[];
}

export interface StateRevokeResponse {
  user_id: string;
  resolution: ResolutionResult;
}

export interface ErrorResponse {
  detail: string;
  error_code: string;
  request_id: string;
}

export interface AttachmentData {
  name: string;
  sizeBytes: number;
  mimeType: string;
  content: string;
}

export interface ChatMessageMeta {
  mode: "live_api" | "demo";
  modelUsed?: string;
  selectedTool?: ToolName;
  toolStatus?: string;
  toolOutput?: string | null;
  latencySeconds?: number;
  tokens?: TokenUsage;
  baselineNote?: string;
  memoryCount?: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "error";
  content: string;
  timestamp: string;
  attachment?: {
    name: string;
    sizeBytes: number;
  };
  meta?: ChatMessageMeta;
}

export interface InspectorPlanState {
  responseStyle: string;
  selectedTool: ToolName;
  language: string;
  goal: string;
  retrievedCount: number;
  toolOutput: string | null;
  rationale: string;
  toolStatus: string;
  updatedAt: string;
}

export interface UserPreferencesSnapshot {
  answer_length: "concise" | "detailed" | null;
  language: "English" | "Hindi" | null;
  example_style: "practical" | "theoretical" | "code" | null;
  knowledge_level: "beginner" | "intermediate" | "advanced" | null;
  temporary_context: string | null;
}

export interface DemoChangeHistoryRecord {
  id: string;
  field: StateField;
  action: HistoryAction;
  scope: Scope;
  previousValue: string | null;
  newValue: string | null;
  changedAt: string;
  note: string;
}

export interface DemoUserState {
  preferences: UserPreferencesSnapshot;
  history: DemoChangeHistoryRecord[];
}

export type EvalSplit = "dev" | "heldout";
export type EvalRunSize = "small" | "medium" | "full";

export interface EvalSystemSummary {
  system: "S1" | "S2" | "S3" | "S4" | "S5";
  label: string;
  checksPassed: number;
  checksTotal: number;
  profileMatchPct: number;
  allPassPct: number;
  toolAccuracyPct: number | null;
  avgInputTokens: number;
  avgLatencySec: number;
}

export interface EvalCaseDetail {
  id: string;
  category: string;
  prompt: string;
  s5Tool: ToolName;
  s5Passed: boolean;
  s1Passed: boolean;
  s4Passed: boolean;
  s5ProfileMatchPct: number;
  s5LatencySec: number;
  note: string;
}

export interface EvaluationRunRecord {
  id: string;
  mode: "SIMULATED" | "MEASURED";
  split: EvalSplit;
  runSize: EvalRunSize;
  includeAblations: boolean;
  caseCount: number;
  durationSeconds: number;
  createdAt: string;
  summaries: EvalSystemSummary[];
  cases: EvalCaseDetail[];
}
