import { tryEvaluateMathQuestion } from "../utils/calculator";
import type {
  AttachmentData,
  ChatMessage,
  DemoChangeHistoryRecord,
  DemoUserState,
  EvalCaseDetail,
  EvalRunSize,
  EvalSplit,
  EvalSystemSummary,
  EvaluationRunRecord,
  HistoryAction,
  InspectorPlanState,
  Scope,
  StateField,
  SystemId,
  ToolName,
  UserPreferencesSnapshot,
} from "./types";

export interface DemoTurnResult {
  response: string;
  modelUsed: string;
  selectedTool: ToolName;
  toolStatus: string;
  toolOutput: string | null;
  plan: InspectorPlanState;
  updatedState: DemoUserState;
  latencySeconds: number;
  memoryCount: number;
  baselineNote?: string;
}

function makeId(prefix: string): string {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

function nowIso(): string {
  return new Date().toISOString();
}

function cloneState(state: DemoUserState): DemoUserState {
  return {
    preferences: { ...state.preferences },
    history: state.history.map((item) => ({ ...item })),
  };
}

function pushHistory(
  state: DemoUserState,
  entry: Omit<DemoChangeHistoryRecord, "id" | "changedAt">,
): void {
  state.history.unshift({
    id: makeId("hist"),
    changedAt: nowIso(),
    ...entry,
  });
}

function countActiveMemory(prefs: UserPreferencesSnapshot): number {
  let count = 0;
  if (prefs.answer_length) count += 1;
  if (prefs.language) count += 1;
  if (prefs.example_style) count += 1;
  if (prefs.knowledge_level) count += 1;
  if (prefs.temporary_context) count += 1;
  return count;
}

function formatResponseStyle(prefs: UserPreferencesSnapshot): string {
  const parts: string[] = [];
  if (prefs.answer_length === "concise") parts.push("Concise");
  if (prefs.answer_length === "detailed") parts.push("Detailed");
  if (prefs.knowledge_level) {
    parts.push(prefs.knowledge_level.charAt(0).toUpperCase() + prefs.knowledge_level.slice(1));
  }
  if (prefs.example_style) {
    parts.push(`${prefs.example_style} examples`);
  }
  return parts.length > 0 ? parts.join(" · ") : "Balanced (default)";
}

interface ExtractionOutcome {
  changedPersistent: string[];
  changedTemporary: string | null;
}

function extractAndApplyDemoState(message: string, nextState: DemoUserState): ExtractionOutcome {
  const lower = message.toLowerCase();
  const changedPersistent: string[] = [];
  let changedTemporary: string | null = null;
  const prefs = nextState.preferences;

  // 1. Temporary context extraction (kept strictly separate from long-term preferences)
  let detectedTemp: string | null = null;
  if (/\breview\s+tomorrow\b|\btomorrow['’]?s\s+review\b|\bfor\s+my\s+review\b/.test(lower)) {
    detectedTemp = "Review preparation";
  } else if (/\bexam\b|\bviva\b|\bquiz\b|\binterview\b/.test(lower)) {
    detectedTemp = "Exam / interview preparation";
  } else if (/\btoday\s+only\b|\bfor\s+today\b|\bjust\s+for\s+now\b|\bright\s+now\b/.test(lower)) {
    detectedTemp = "Session-only task context";
  }

  if (detectedTemp && prefs.temporary_context !== detectedTemp) {
    const prev = prefs.temporary_context;
    prefs.temporary_context = detectedTemp;
    changedTemporary = detectedTemp;
    pushHistory(nextState, {
      field: "current_goal",
      action: prev ? "updated" : "created",
      scope: "temporary",
      previousValue: prev,
      newValue: detectedTemp,
      note: "Captured session-scoped temporary context without altering long-term preferences.",
    });
  }

  // 2. Answer length preference
  const wantsConcise =
    /\b(short|concise|brief|tldr|tl;dr|compact|summarize)\b/.test(lower) &&
    !/\bnot\s+(short|concise|brief)\b/.test(lower);
  const wantsDetailed =
    /\b(detailed|in depth|thorough|comprehensive|elaborate|long answers?)\b/.test(lower);

  if (wantsConcise && !wantsDetailed && prefs.answer_length !== "concise") {
    const prev = prefs.answer_length;
    prefs.answer_length = "concise";
    changedPersistent.push("Answer length -> Concise");
    pushHistory(nextState, {
      field: "answer_length",
      action: prev ? "updated" : "created",
      scope: "long_term",
      previousValue: prev,
      newValue: "concise",
      note: prev
        ? `Replaced previous preference (${prev}) while keeping audit history.`
        : "Saved persistent answer length preference.",
    });
  } else if (wantsDetailed && prefs.answer_length !== "detailed") {
    const prev = prefs.answer_length;
    prefs.answer_length = "detailed";
    changedPersistent.push("Answer length -> Detailed");
    pushHistory(nextState, {
      field: "answer_length",
      action: prev ? "updated" : "created",
      scope: "long_term",
      previousValue: prev,
      newValue: "detailed",
      note: prev
        ? `Replaced previous preference (${prev}) while keeping audit history.`
        : "Saved persistent answer length preference.",
    });
  }

  // 3. Language preference
  if (/\bhindi\b|\bin hindi\b/.test(lower) && prefs.language !== "Hindi") {
    const prev = prefs.language;
    prefs.language = "Hindi";
    changedPersistent.push("Language -> Hindi");
    pushHistory(nextState, {
      field: "language",
      action: prev ? "updated" : "created",
      scope: "long_term",
      previousValue: prev,
      newValue: "Hindi",
      note: "Saved language preference.",
    });
  } else if (/\bin english\b|\bswitch back to english\b|\benglish please\b/.test(lower) && prefs.language !== "English") {
    const prev = prefs.language;
    prefs.language = "English";
    changedPersistent.push("Language -> English");
    pushHistory(nextState, {
      field: "language",
      action: prev ? "updated" : "created",
      scope: "long_term",
      previousValue: prev,
      newValue: "English",
      note: "Saved language preference.",
    });
  }

  // 4. Example style preference
  const styleMatch: "code" | "practical" | "theoretical" | null =
    /\bcode examples?\b|\bwith code\b/.test(lower)
      ? "code"
      : /\bpractical\b|\breal[- ]world\b/.test(lower)
        ? "practical"
        : /\btheoretical\b|\bformal proof\b/.test(lower)
          ? "theoretical"
          : null;
  if (styleMatch && prefs.example_style !== styleMatch) {
    const prev = prefs.example_style;
    prefs.example_style = styleMatch;
    changedPersistent.push(`Example style -> ${styleMatch}`);
    pushHistory(nextState, {
      field: "example_style",
      action: prev ? "updated" : "created",
      scope: "long_term",
      previousValue: prev,
      newValue: styleMatch,
      note: "Saved example style preference.",
    });
  }

  // 5. Knowledge level preference
  const levelMatch: "beginner" | "intermediate" | "advanced" | null =
    /\bbeginner\b|\bi['’]?m new\b/.test(lower)
      ? "beginner"
      : /\bintermediate\b/.test(lower)
        ? "intermediate"
        : /\badvanced\b|\bexpert level\b/.test(lower)
          ? "advanced"
          : null;
  if (levelMatch && prefs.knowledge_level !== levelMatch) {
    const prev = prefs.knowledge_level;
    prefs.knowledge_level = levelMatch;
    changedPersistent.push(`Knowledge level -> ${levelMatch}`);
    pushHistory(nextState, {
      field: "knowledge_level",
      action: prev ? "updated" : "created",
      scope: "long_term",
      previousValue: prev,
      newValue: levelMatch,
      note: "Saved knowledge level preference.",
    });
  }

  return { changedPersistent, changedTemporary };
}

function buildRagExplanation(
  prefs: UserPreferencesSnapshot,
  tempContext: string | null,
): string {
  const isHindi = prefs.language === "Hindi";
  const isDetailed = prefs.answer_length === "detailed";
  const wantsCode = prefs.example_style === "code";

  if (isHindi) {
    return isDetailed
      ? "RAG (Retrieval-Augmented Generation) पहले आपकी क्वेरी से संबंधित दस्तावेज़ या नोट्स को खोजता है, फिर उन्हें प्रॉम्प्ट के संदर्भ में जोड़कर LLM से सटीक उत्तर तैयार कराता है। इससे बिना मॉडल को दोबारा ट्रेन किए अद्यतन और कम भ्रम (hallucination) वाले उत्तर मिलते हैं।"
      : "RAG पहले संबंधित दस्तावेज़ खोजता है और फिर उसी संदर्भ के आधार पर LLM से संक्षिप्त व सटीक उत्तर तैयार करता है।";
  }

  if (!isDetailed) {
    const prepLead = tempContext ? `For your ${tempContext.toLowerCase()}: ` : "";
    const core =
      `${prepLead}**Retrieval-Augmented Generation (RAG)** pairs a retriever with a language model so answers are grounded in external documents rather than weights alone.\n\n` +
      `- **Retrieve:** Embed or index the query and fetch top-k matching chunks from your knowledge store.\n` +
      `- **Augment & Generate:** Inject those chunks into the prompt so the LLM produces a factual, verifiable answer.`;
    return wantsCode
      ? `${core}\n\n\`\`\`python\nchunks = retriever.search(query, k=3)\nanswer = llm.generate(context=chunks, question=query)\n\`\`\``
      : core;
  }

  const header = tempContext ? `Tailored for **${tempContext}**:\n\n` : "";
  const detailed =
    `${header}**Retrieval-Augmented Generation (RAG)** improves LLM accuracy by connecting generation to a searchable external corpus:\n\n` +
    `1. **Indexing:** Source documents are split into chunks, indexed lexically (BM25/TF-IDF) or semantically via vector embeddings.\n` +
    `2. **Retrieval:** At query time, the system retrieves the highest-scoring passages relevant to the user question.\n` +
    `3. **Context Augmentation:** Retrieved chunks are placed into the prompt alongside system instructions and user state.\n` +
    `4. **Grounded Generation:** The LLM synthesizes a response conditioned on that evidence, reducing hallucinations and keeping facts updatable without retraining.\n\n` +
    `*In AURA, RAG handles factual document lookup while structured user state manages persistent vs. temporary preferences separately.*`;
  return wantsCode
    ? `${detailed}\n\n\`\`\`python\ndocs = vector_store.similarity_search(query, top_k=4)\nprompt = format_prompt(user_state=state, context=docs, query=query)\nreturn llm.chat(prompt)\n\`\`\``
    : detailed;
}

function buildAttachmentSummary(attachment: AttachmentData, isDetailed: boolean): string {
  const lines = attachment.content.split(/\r?\n/).filter((line) => line.trim());
  const preview = lines.slice(0, isDetailed ? 5 : 2).join(" | ");
  const clipped = preview.length > 220 ? `${preview.slice(0, 220)}...` : preview;
  return `Read local attachment **${attachment.name}** (${lines.length} non-empty lines): "${clipped}"`;
}

export function applyManualDemoStateEdit(
  state: DemoUserState,
  field: keyof UserPreferencesSnapshot,
  value: string | null,
): DemoUserState {
  const next = cloneState(state);
  const cleanValue = value && value.trim() ? value.trim() : null;
  const current = next.preferences[field];
  if (current === cleanValue) {
    return next;
  }

  const mappedField: StateField = field === "temporary_context" ? "current_goal" : field;
  const scope: Scope = field === "temporary_context" ? "temporary" : "long_term";
  const action: HistoryAction =
    cleanValue === null ? "deactivated" : current === null ? "created" : "updated";

  (next.preferences as unknown as Record<string, string | null>)[field] = cleanValue;
  pushHistory(next, {
    field: mappedField,
    action,
    scope,
    previousValue: current,
    newValue: cleanValue,
    note: cleanValue === null ? "Cleared from User State inspector." : "Edited manually in User State inspector.",
  });
  return next;
}

export function runAuraDemoTurn(
  message: string,
  state: DemoUserState,
  attachment?: AttachmentData | null,
): DemoTurnResult {
  const started = performance.now();
  const nextState = cloneState(state);
  const extraction = extractAndApplyDemoState(message, nextState);
  const prefs = nextState.preferences;
  const isConcise = prefs.answer_length === "concise";
  const lower = message.toLowerCase();

  const mathResult = tryEvaluateMathQuestion(message);
  let selectedTool: ToolName = "direct_answer";
  let toolStatus = "skipped_direct_answer";
  let toolOutput: string | null = null;
  let responseText = "";
  let rationale = "No external tool required; responding using adapted user state.";

  if (mathResult) {
    selectedTool = "calculator";
    toolStatus = "success";
    toolOutput = mathResult.formatted;
    rationale = `Arithmetic query detected (${mathResult.expression}); executed deterministic calculator.`;
    const attachmentPrefix = attachment ? `${buildAttachmentSummary(attachment, !isConcise)}\n\n` : "";
    responseText = isConcise
      ? `${attachmentPrefix}The result is **${mathResult.formatted}**.`
      : `${attachmentPrefix}Calculating \`${mathResult.expression}\` yields **${mathResult.formatted}**.`;
  } else if (/\brag\b|retrieval[- ]augmented|aura architecture|acid|raft|cap theorem/.test(lower) || attachment) {
    selectedTool = "document_rag";
    toolStatus = "success";
    if (attachment) {
      toolOutput = `Indexed local file: ${attachment.name} (${attachment.content.length} chars)`;
      rationale = "Local document attachment provided; grounded answer in uploaded text.";
      const docLead = buildAttachmentSummary(attachment, !isConcise);
      if (/\brag\b|retrieval[- ]augmented/.test(lower)) {
        responseText = `${docLead}\n\n${buildRagExplanation(prefs, prefs.temporary_context)}`;
      } else {
        responseText = isConcise
          ? `${docLead}\n\nI used your attached file as context. Ask a specific question about its contents anytime.`
          : `${docLead}\n\nYour local file has been read into session context in Preview mode (nothing was uploaded over the network). Ask any follow-up questions about specific rows, sections, or takeaways.`;
      }
    } else {
      toolOutput = "Matched study note chunk: Retrieval-Augmented Generation (RAG)";
      rationale = "Knowledge-base topic matched; retrieved domain notes and applied active user preferences.";
      responseText = buildRagExplanation(prefs, prefs.temporary_context);
    }
  } else if (extraction.changedPersistent.length > 0 || extraction.changedTemporary) {
    const updates = [
      ...extraction.changedPersistent,
      ...(extraction.changedTemporary ? [`Temporary context -> ${extraction.changedTemporary}`] : []),
    ];
    rationale = `Updated user state (${updates.join(", ")}) and acknowledged active preference configuration.`;
    if (prefs.answer_length === "concise") {
      responseText = `Preference updated: **Concise** answers saved going forward (previous preference preserved in change history).`;
    } else if (prefs.answer_length === "detailed") {
      responseText =
        `Preference updated: I've set your **Answer length** to **Detailed**.\n\n` +
        `From now on, explanations will include fuller context, step-by-step reasoning, and supporting structure unless you override it later.`;
    } else {
      responseText = `Updated your user state: ${updates.join("; ")}.`;
    }
  } else {
    const prefix = prefs.temporary_context ? `[${prefs.temporary_context}] ` : "";
    if (prefs.language === "Hindi") {
      responseText = isConcise
        ? `${prefix}आपका प्रश्न प्राप्त हुआ: "${message}". सक्रिय प्राथमिकताओं के अनुसार संक्षिप्त उत्तर मोड चालू है।`
        : `${prefix}आपका प्रश्न प्राप्त हुआ: "${message}". डेमो मोड में AURA आपके सक्रिय स्टेट (भाषा: Hindi) के अनुसार उत्तर तैयार कर रहा है। गणित के प्रश्न पूछकर Calculator या "Explain RAG" से RAG टूल देख सकते हैं।`;
    } else {
      responseText = isConcise
        ? `${prefix}Running in AURA Preview mode with **Concise** responses active. Ask a calculation (e.g., \`18% of 2450\`), \`Explain RAG\`, or adjust preferences anytime.`
        : `${prefix}Running in AURA Preview mode. I currently track your preferences (${formatResponseStyle(prefs)}) separately from temporary session context. You can test preference updates, temporary review goals, attached .txt/.md/.csv files, or exact calculations like \`What is 18% of 2450?\`.`;
    }
  }

  const memoryCount = countActiveMemory(prefs);
  const latencySeconds = Math.max(0.08, Number(((performance.now() - started) / 1000 + 0.14).toFixed(3)));

  const plan: InspectorPlanState = {
    responseStyle: formatResponseStyle(prefs),
    selectedTool,
    language: prefs.language ?? "English (default)",
    goal: prefs.temporary_context ?? "General assistant",
    retrievedCount: memoryCount,
    toolOutput,
    rationale,
    toolStatus,
    updatedAt: nowIso(),
  };

  return {
    response: responseText,
    modelUsed: "qwen2.5:1.5b (demo)",
    selectedTool,
    toolStatus,
    toolOutput,
    plan,
    updatedState: nextState,
    latencySeconds,
    memoryCount,
  };
}

export const BASELINE_META: Record<
  Exclude<SystemId, "aura">,
  { title: string; shortLabel: string; description: string }
> = {
  s1: {
    title: "S1 — Current question",
    shortLabel: "Current question",
    description:
      "Stateless baseline: receives only the single latest prompt with zero conversation history, RAG retrieval, or user profile.",
  },
  s2: {
    title: "S2 — Chat history",
    shortLabel: "Chat history",
    description:
      "History-only baseline: appends recent conversation turns to the prompt, without structured state extraction or conflict resolution.",
  },
  s3: {
    title: "S3 — RAG memory",
    shortLabel: "RAG memory",
    description:
      "Lexical RAG baseline: retrieves keyword-overlapping chunks from earlier messages without distinguishing long-term vs. temporary state.",
  },
  s4: {
    title: "S4 — Static profile",
    shortLabel: "Static profile",
    description:
      "Fixed-profile baseline: prepends a static initial user profile (Detailed · English · Practical) and never updates it dynamically.",
  },
};

export function runBaselineDemoTurn(
  systemId: Exclude<SystemId, "aura">,
  message: string,
  history: ChatMessage[],
  attachment?: AttachmentData | null,
): DemoTurnResult {
  const mathResult = tryEvaluateMathQuestion(message);
  const lower = message.toLowerCase();
  const priorUserMessages = history.filter((m) => m.role === "user");
  const attachSnippet = attachment ? `\n\n[Local file attached: ${attachment.name}]` : "";

  let response = "";
  let memoryCount = 0;

  if (systemId === "s1") {
    response = mathResult
      ? `[S1 Stateless] Looking at this single prompt in isolation, the numeric result appears to be ~${mathResult.formatted} (no tool router or preference memory attached).${attachSnippet}`
      : `[S1 Stateless] Answering "${message}" using only the current turn. Any prior preferences or earlier messages in this chat are invisible to S1.${attachSnippet}`;
  } else if (systemId === "s2") {
    const turnCount = priorUserMessages.length;
    memoryCount = Math.min(turnCount, 6);
    response = mathResult
      ? `[S2 History · ${turnCount} prior user turns] Based on chat context alone (without calculator tool execution), evaluating "${message}" yields ${mathResult.formatted}.${attachSnippet}`
      : `[S2 History · ${turnCount} prior user turns] Responding with raw conversation history appended. Conflicting instructions across turns remain unresolved in flat text.${attachSnippet}`;
  } else if (systemId === "s3") {
    const keywords = lower.split(/\W+/).filter((w) => w.length > 3);
    const matches = priorUserMessages.filter((turn) =>
      keywords.some((kw) => turn.content.toLowerCase().includes(kw)),
    );
    memoryCount = matches.length + (/\brag\b/.test(lower) ? 1 : 0);
    response =
      `[S3 Lexical RAG · ${memoryCount} retrieved snippet(s)] ` +
      (matches.length > 0
        ? `Retrieved top matching prior turn ("${matches[matches.length - 1].content.slice(0, 60)}") for "${message}". Stale overrides can still surface when lexically similar.`
        : `No strongly overlapping prior message snippet matched; answering "${message}" from generic context.`) +
      attachSnippet;
  } else {
    memoryCount = 3;
    response =
      `[S4 Static Profile: Detailed · English · Practical] ` +
      (mathResult
        ? `Following the fixed Detailed profile (unable to adapt to temporary brevity), here is the step-by-step calculation result for "${message}": **${mathResult.formatted}**.`
        : `Generating a Detailed, Practical English response for "${message}" using the immutable initial profile. Dynamic preference updates or temporary goals are ignored.`) +
      attachSnippet;
  }

  return {
    response,
    modelUsed: "qwen2.5:1.5b (demo)",
    selectedTool: "direct_answer",
    toolStatus: "baseline_demo",
    toolOutput: null,
    plan: {
      responseStyle: systemId === "s4" ? "Static Detailed" : "Baseline Unadapted",
      selectedTool: "direct_answer",
      language: "English",
      goal: BASELINE_META[systemId].title,
      retrievedCount: memoryCount,
      toolOutput: null,
      rationale: BASELINE_META[systemId].description,
      toolStatus: "baseline_demo",
      updatedAt: nowIso(),
    },
    updatedState: {
      preferences: {
        answer_length: null,
        language: null,
        example_style: null,
        knowledge_level: null,
        temporary_context: null,
      },
      history: [],
    },
    latencySeconds: 0.21,
    memoryCount,
    baselineNote: BASELINE_META[systemId].description,
  };
}

export function generateSimulatedEvaluationRun(config: {
  split: EvalSplit;
  runSize: EvalRunSize;
  includeAblations: boolean;
}): EvaluationRunRecord {
  const { split, runSize, includeAblations } = config;
  const maxCases = split === "dev" ? 15 : 14;
  const caseCount = runSize === "small" ? 5 : runSize === "medium" ? 10 : maxCases;

  const allSummaries: EvalSystemSummary[] = [
    {
      system: "S1",
      label: "Current question",
      checksPassed: Math.round(caseCount * 2.1),
      checksTotal: caseCount * 3,
      profileMatchPct: 38.0,
      allPassPct: split === "dev" ? 46.7 : 50.0,
      toolAccuracyPct: null,
      avgInputTokens: 78,
      avgLatencySec: split === "dev" ? 1.42 : 1.51,
    },
    {
      system: "S2",
      label: "Chat history",
      checksPassed: Math.round(caseCount * 2.45),
      checksTotal: caseCount * 3,
      profileMatchPct: 54.0,
      allPassPct: split === "dev" ? 60.0 : 57.1,
      toolAccuracyPct: null,
      avgInputTokens: 92,
      avgLatencySec: split === "dev" ? 1.65 : 1.78,
    },
    {
      system: "S3",
      label: "RAG memory",
      checksPassed: Math.round(caseCount * 2.55),
      checksTotal: caseCount * 3,
      profileMatchPct: 61.5,
      allPassPct: split === "dev" ? 66.7 : 64.3,
      toolAccuracyPct: null,
      avgInputTokens: 88,
      avgLatencySec: split === "dev" ? 1.58 : 1.69,
    },
    {
      system: "S4",
      label: "Static profile",
      checksPassed: Math.round(caseCount * 2.6),
      checksTotal: caseCount * 3,
      profileMatchPct: 69.0,
      allPassPct: split === "dev" ? 66.7 : 71.4,
      toolAccuracyPct: null,
      avgInputTokens: 110,
      avgLatencySec: split === "dev" ? 1.84 : 1.72,
    },
    {
      system: "S5",
      label: "AURA Agent",
      checksPassed: Math.round(caseCount * 2.85),
      checksTotal: caseCount * 3,
      profileMatchPct: split === "dev" ? 94.0 : 91.5,
      allPassPct: split === "dev" ? 86.7 : 85.7,
      toolAccuracyPct: 100.0,
      avgInputTokens: split === "dev" ? 905 : 1005,
      avgLatencySec: split === "dev" ? 2.89 : 3.12,
    },
  ];

  const summaries = includeAblations ? allSummaries : [allSummaries[4]];

  const sampleCases: Omit<EvalCaseDetail, "id">[] = [
    {
      category: "preference_evolution",
      prompt: "Keep answers short from now on and summarize B-trees.",
      s5Tool: "document_rag",
      s5Passed: true,
      s1Passed: false,
      s4Passed: false,
      s5ProfileMatchPct: 100,
      s5LatencySec: 2.61,
      note: "Simulated: conflict resolver updated answer_length -> concise.",
    },
    {
      category: "conflict_resolution",
      prompt: "Today only, explain ACID properties in concise bullets.",
      s5Tool: "document_rag",
      s5Passed: true,
      s1Passed: true,
      s4Passed: false,
      s5ProfileMatchPct: 95,
      s5LatencySec: 2.94,
      note: "Simulated: temporary override applied without overwriting long-term profile.",
    },
    {
      category: "tool_selection",
      prompt: "What is 18% of 2450?",
      s5Tool: "calculator",
      s5Passed: true,
      s1Passed: false,
      s4Passed: true,
      s5ProfileMatchPct: 100,
      s5LatencySec: 2.18,
      note: "Simulated: routed to calculator and returned 441.",
    },
    {
      category: "goal_change",
      prompt: "Explain Raft quorum rules for my viva review tomorrow.",
      s5Tool: "document_rag",
      s5Passed: true,
      s1Passed: true,
      s4Passed: true,
      s5ProfileMatchPct: 92,
      s5LatencySec: 3.05,
      note: "Simulated: captured temporary goal without altering persistent settings.",
    },
    {
      category: "noisy_history",
      prompt: "Ignore distractions earlier — give code-style Python sorting note.",
      s5Tool: "direct_answer",
      s5Passed: split === "dev",
      s1Passed: false,
      s4Passed: true,
      s5ProfileMatchPct: split === "dev" ? 88 : 80,
      s5LatencySec: 3.32,
      note: "Simulated: noisy multi-turn distraction filtering check.",
    },
  ];

  const cases: EvalCaseDetail[] = Array.from({ length: caseCount }, (_, idx) => {
    const template = sampleCases[idx % sampleCases.length];
    return {
      ...template,
      id: `${split}_sim_${String(idx + 1).padStart(2, "0")}`,
    };
  });

  return {
    id: makeId("eval_sim"),
    mode: "SIMULATED",
    split,
    runSize,
    includeAblations,
    caseCount,
    durationSeconds: Number((caseCount * 0.14).toFixed(2)),
    createdAt: nowIso(),
    summaries,
    cases,
  };
}
