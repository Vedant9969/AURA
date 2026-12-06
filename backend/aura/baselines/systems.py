"""Controlled baseline and full-AURA configurations (S1-S5)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from aura.agent.memory import get_unresolved_fifo_state
from aura.agent.state import AuraAblationConfig, MemoryReference
from aura.agent.system import AURASystem
from aura.baselines.base import BaselineResult, BaselineSystem, SystemId
from aura.config import settings
from aura.db.database import Database
from aura.db.repository import StateRepository
from aura.llm.ollama_client import OllamaClient
from aura.schemas import StateItem, ToolName
from aura.services.state_manager import StateManager
from aura.tools.document_rag import DocumentRAGTool

DEFAULT_BASELINE_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "baseline.txt"


def _validate_inputs(user_id: str, message: str) -> tuple[str, str]:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string.")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string.")
    return user_id.strip(), message.strip()


def _sanitize_history(history: Sequence[Mapping[str, str]] | None) -> list[dict[str, str]]:
    clean: list[dict[str, str]] = []
    for turn in history or ():
        role = str(turn.get("role", "")).strip()
        content = str(turn.get("content", "")).strip()
        if role in {"system", "user", "assistant"} and content:
            clean.append({"role": role, "content": content})
    return clean


def _validate_state_items(items: Sequence[StateItem | Mapping[str, Any]] | None) -> list[StateItem]:
    validated: list[StateItem] = []
    for item in items or ():
        if isinstance(item, StateItem):
            validated.append(StateItem.model_validate(item.model_dump()))
        else:
            validated.append(StateItem.model_validate(item))
    return [item for item in validated if item.active]


def _load_baseline_prompt(prompt_path: Path | None) -> str:
    path = prompt_path or DEFAULT_BASELINE_PROMPT_PATH
    return path.read_text(encoding="utf-8").strip()


class S1NoMemorySystem:
    """S1: Current query only — no history, no memory, no tools."""

    system_id = SystemId.S1

    def __init__(
        self,
        *,
        ollama_client: OllamaClient | None = None,
        model: str | None = None,
        prompt_path: Path | None = None,
    ) -> None:
        self._ollama = ollama_client or OllamaClient()
        self._model = model or settings.dev_model
        self._system_prompt = _load_baseline_prompt(prompt_path)

    @property
    def model(self) -> str:
        return self._model

    def answer(
        self,
        user_id: str,
        message: str,
        *,
        history: Sequence[Mapping[str, str]] | None = None,
        initial_state: Sequence[StateItem] | None = None,
    ) -> BaselineResult:
        _ = history, initial_state
        clean_user, clean_msg = _validate_inputs(user_id, message)
        chat_result = self._ollama.chat(
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": clean_msg},
            ],
            model=self._model,
        )
        content = chat_result.content.strip()
        if not content:
            raise RuntimeError("S1 received an empty response from Ollama.")
        return BaselineResult(
            system_id=self.system_id,
            user_id=clean_user,
            message=clean_msg,
            response=content,
            selected_tool=ToolName.direct_answer.value,
            input_tokens=chat_result.input_tokens,
            output_tokens=chat_result.output_tokens,
            latency_seconds=chat_result.latency_seconds,
            model_used=chat_result.model,
            metadata={
                "mode": "current_query_only",
                "generation_latency_seconds": round(chat_result.latency_seconds, 4),
            },
        )


class S2ChatHistorySystem:
    """S2: Current query + conversation history — no structured state, no tools."""

    system_id = SystemId.S2

    def __init__(
        self,
        *,
        ollama_client: OllamaClient | None = None,
        model: str | None = None,
        prompt_path: Path | None = None,
        max_history_turns: int = 12,
    ) -> None:
        self._ollama = ollama_client or OllamaClient()
        self._model = model or settings.dev_model
        self._system_prompt = _load_baseline_prompt(prompt_path)
        self._max_history_turns = max_history_turns

    @property
    def model(self) -> str:
        return self._model

    def answer(
        self,
        user_id: str,
        message: str,
        *,
        history: Sequence[Mapping[str, str]] | None = None,
        initial_state: Sequence[StateItem] | None = None,
    ) -> BaselineResult:
        _ = initial_state
        clean_user, clean_msg = _validate_inputs(user_id, message)
        clean_history = _sanitize_history(history)[-self._max_history_turns :]
        messages: list[dict[str, str]] = [{"role": "system", "content": self._system_prompt}]
        messages.extend(clean_history)
        messages.append({"role": "user", "content": clean_msg})

        chat_result = self._ollama.chat(messages=messages, model=self._model)
        content = chat_result.content.strip()
        if not content:
            raise RuntimeError("S2 received an empty response from Ollama.")
        return BaselineResult(
            system_id=self.system_id,
            user_id=clean_user,
            message=clean_msg,
            response=content,
            selected_tool=ToolName.direct_answer.value,
            input_tokens=chat_result.input_tokens,
            output_tokens=chat_result.output_tokens,
            latency_seconds=chat_result.latency_seconds,
            model_used=chat_result.model,
            metadata={
                "history_turns_used": len(clean_history),
                "generation_latency_seconds": round(chat_result.latency_seconds, 4),
            },
        )


class S3RagMemorySystem:
    """S3: Lexical RAG retrieval over isolated per-user memory seeded from state & history."""

    system_id = SystemId.S3

    def __init__(
        self,
        *,
        ollama_client: OllamaClient | None = None,
        model: str | None = None,
        prompt_path: Path | None = None,
        top_k: int = 3,
    ) -> None:
        self._ollama = ollama_client or OllamaClient()
        self._model = model or settings.dev_model
        self._system_prompt = _load_baseline_prompt(prompt_path)
        self._top_k = top_k
        self._user_memories: dict[str, dict[str, str]] = {}

    @property
    def model(self) -> str:
        return self._model

    def add_memory(self, user_id: str, doc_key: str, text: str) -> None:
        """Seed or append an isolated text memory snippet for user_id."""
        store = self._user_memories.setdefault(user_id, {})
        store[doc_key] = text

    def _build_corpus(
        self,
        user_id: str,
        history: Sequence[Mapping[str, str]] | None,
        initial_state: Sequence[StateItem] | None,
    ) -> dict[str, str]:
        docs = dict(self._user_memories.get(user_id, {}))
        for idx, item in enumerate(_validate_state_items(initial_state)):
            docs[f"state_{idx}_{item.field.value}"] = (
                f"User preference ({item.scope.value}): {item.field.value} is {item.value}."
            )
        user_turns = [t for t in _sanitize_history(history) if t["role"] == "user"]
        for idx, turn in enumerate(user_turns):
            docs[f"history_user_{idx}"] = f"Previous user message: {turn['content']}"
        return docs

    def answer(
        self,
        user_id: str,
        message: str,
        *,
        history: Sequence[Mapping[str, str]] | None = None,
        initial_state: Sequence[StateItem] | None = None,
    ) -> BaselineResult:
        clean_user, clean_msg = _validate_inputs(user_id, message)
        corpus = self._build_corpus(clean_user, history, initial_state)
        matches = DocumentRAGTool(documents=corpus).retrieve(clean_msg, top_k=self._top_k)

        snippets = [m.text for m in matches]
        user_prompt = (
            f"Retrieved memory snippets:\n{json.dumps(snippets, ensure_ascii=False)}\n\n"
            f"User message: {clean_msg}"
            if snippets
            else clean_msg
        )
        chat_result = self._ollama.chat(
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=self._model,
        )
        content = chat_result.content.strip()
        if not content:
            raise RuntimeError("S3 received an empty response from Ollama.")

        return BaselineResult(
            system_id=self.system_id,
            user_id=clean_user,
            message=clean_msg,
            response=content,
            selected_tool=ToolName.direct_answer.value,
            input_tokens=chat_result.input_tokens,
            output_tokens=chat_result.output_tokens,
            latency_seconds=chat_result.latency_seconds,
            model_used=chat_result.model,
            metadata={
                "seeded_doc_count": len(corpus),
                "rag_matches": [m.model_dump() for m in matches],
                "generation_latency_seconds": round(chat_result.latency_seconds, 4),
            },
        )


class S4StaticProfileSystem:
    """S4: Fixed static user profile without dynamic extraction, updates, or tools."""

    system_id = SystemId.S4

    def __init__(
        self,
        *,
        static_profile: Sequence[StateItem] | None = None,
        ollama_client: OllamaClient | None = None,
        model: str | None = None,
        prompt_path: Path | None = None,
    ) -> None:
        self._ollama = ollama_client or OllamaClient()
        self._model = model or settings.dev_model
        self._system_prompt = _load_baseline_prompt(prompt_path)
        self._static_profile = _validate_state_items(static_profile)

    @property
    def model(self) -> str:
        return self._model

    def answer(
        self,
        user_id: str,
        message: str,
        *,
        history: Sequence[Mapping[str, str]] | None = None,
        initial_state: Sequence[StateItem] | None = None,
    ) -> BaselineResult:
        _ = history
        clean_user, clean_msg = _validate_inputs(user_id, message)
        profile_items = (
            self._static_profile
            if self._static_profile
            else _validate_state_items(initial_state)
        )
        profile_payload = [
            {"field": item.field.value, "value": item.value, "scope": item.scope.value}
            for item in profile_items
        ]
        user_prompt = (
            f"Static user profile: {json.dumps(profile_payload, ensure_ascii=False)}\n"
            f"User message: {clean_msg}"
        )
        chat_result = self._ollama.chat(
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=self._model,
        )
        content = chat_result.content.strip()
        if not content:
            raise RuntimeError("S4 received an empty response from Ollama.")

        refs = [
            MemoryReference(
                id=0,
                field=item.field,
                value=item.value,
                scope=item.scope,
                source=item.source,
                priority=item.priority,
                reason="static_profile",
            )
            for item in profile_items
        ]
        return BaselineResult(
            system_id=self.system_id,
            user_id=clean_user,
            message=clean_msg,
            response=content,
            retrieved_memory=refs,
            selected_tool=ToolName.direct_answer.value,
            input_tokens=chat_result.input_tokens,
            output_tokens=chat_result.output_tokens,
            latency_seconds=chat_result.latency_seconds,
            model_used=chat_result.model,
            metadata={
                "static_profile_count": len(profile_items),
                "generation_latency_seconds": round(chat_result.latency_seconds, 4),
            },
        )


class S5AuraSystem:
    """S5: Full AURA C0-C5 architecture (plus controlled A1-A5 ablations)."""

    def __init__(
        self,
        *,
        aura_system: AURASystem | None = None,
        database: Database | None = None,
        ollama_client: OllamaClient | None = None,
        model: str | None = None,
        use_test_db: bool = False,
        docs_dir: Path | None = None,
        documents: Mapping[str, str] | None = None,
        ablation: AuraAblationConfig | None = None,
        system_id: SystemId = SystemId.S5,
    ) -> None:
        self.system_id = system_id
        self._ablation = ablation or (aura_system.ablation if aura_system is not None else AuraAblationConfig())
        self._model = model or settings.dev_model
        if aura_system is not None:
            self._aura = aura_system
            self._state_manager = aura_system._state_manager
            self._model = aura_system.model
        else:
            if database is not None:
                db = database
            elif use_test_db:
                db = Database(use_test_db=True)
            else:
                raise ValueError(
                    "S5AuraSystem requires explicit 'database', 'aura_system', or 'use_test_db=True' "
                    "to prevent accidental writes to the development database."
                )
            self._state_manager = StateManager(StateRepository(db))
            self._aura = AURASystem(
                state_manager=self._state_manager,
                ollama_client=ollama_client,
                model=self._model,
                docs_dir=docs_dir,
                documents=documents,
                ablation=self._ablation,
            )

    @property
    def model(self) -> str:
        return self._model

    def answer(
        self,
        user_id: str,
        message: str,
        *,
        history: Sequence[Mapping[str, str]] | None = None,
        initial_state: Sequence[StateItem] | None = None,
    ) -> BaselineResult:
        clean_user, clean_msg = _validate_inputs(user_id, message)
        if initial_state:
            existing = self._state_manager.get_state(clean_user, active_only=False)
            if not existing:
                for item in _validate_state_items(initial_state):
                    self._state_manager.add_state(clean_user, item)

        agent_res = self._aura.answer(clean_user, clean_msg, history=history)
        log = agent_res.execution_log

        if not self._ablation.use_conflict_resolution:
            effective_map = get_unresolved_fifo_state(self._state_manager, clean_user)
        elif not self._ablation.use_prior_state:
            # A1 disables prior-state recall; expose only items touched during this turn alongside persisted DB rows.
            recalled_fields = {ref.field for ref in agent_res.retrieved_memory}
            has_new_ops = any(op.operation.value != "none" for op in log.extracted_operations)
            if has_new_ops:
                full_eff = self._aura._conflict_resolver.get_effective_state(clean_user)
                turn_fields = {op.field for op in log.extracted_operations if op.field is not None} | recalled_fields
                effective_map = {k: v for k, v in full_eff.items() if k in turn_fields}
            else:
                effective_map = {}
        else:
            effective_map = self._aura._conflict_resolver.get_effective_state(clean_user)

        effective_state_snapshot = [
            {"field": item.field.value, "value": item.value, "scope": item.scope.value}
            for item in effective_map.values()
        ]
        return BaselineResult(
            system_id=self.system_id,
            user_id=clean_user,
            message=clean_msg,
            response=agent_res.response,
            retrieved_memory=agent_res.retrieved_memory,
            selected_tool=agent_res.plan.selected_tool.value,
            input_tokens=log.input_tokens,
            output_tokens=log.output_tokens,
            latency_seconds=log.latency_seconds,
            model_used=log.model_used,
            metadata={
                "extraction_input_tokens": log.extraction_input_tokens,
                "extraction_output_tokens": log.extraction_output_tokens,
                "generation_input_tokens": log.generation_input_tokens,
                "generation_output_tokens": log.generation_output_tokens,
                "extraction_latency_seconds": log.extraction_latency_seconds,
                "generation_latency_seconds": log.generation_latency_seconds,
                "conflict_decisions": log.conflict_decisions,
                "extracted_operations": [op.model_dump(mode="json") for op in log.extracted_operations],
                "tool_status": log.tool_status,
                "plan_intent": agent_res.plan.user_intent,
                "effective_state": effective_state_snapshot,
            },
        )


ABLATION_CONFIGS: dict[SystemId, AuraAblationConfig] = {
    SystemId.A1: AuraAblationConfig(use_prior_state=False),
    SystemId.A2: AuraAblationConfig(use_conflict_resolution=False),
    SystemId.A3: AuraAblationConfig(use_extraction=False),
    SystemId.A4: AuraAblationConfig(use_selective_retrieval=False),
    SystemId.A5: AuraAblationConfig(use_tools=False),
}


def create_baseline_system(
    system_id: SystemId | str,
    *,
    database: Database | None = None,
    ollama_client: OllamaClient | None = None,
    model: str | None = None,
    use_test_db: bool = False,
    static_profile: Sequence[StateItem] | None = None,
    docs_dir: Path | None = None,
    documents: Mapping[str, str] | None = None,
) -> BaselineSystem:
    """Factory returning an isolated S1-S5 or ablation A1-A5 configuration."""
    resolved = SystemId(system_id)
    if resolved == SystemId.S1:
        return S1NoMemorySystem(ollama_client=ollama_client, model=model)
    if resolved == SystemId.S2:
        return S2ChatHistorySystem(ollama_client=ollama_client, model=model)
    if resolved == SystemId.S3:
        return S3RagMemorySystem(ollama_client=ollama_client, model=model)
    if resolved == SystemId.S4:
        return S4StaticProfileSystem(
            static_profile=static_profile,
            ollama_client=ollama_client,
            model=model,
        )
    if resolved == SystemId.S5 or resolved in ABLATION_CONFIGS:
        return S5AuraSystem(
            database=database,
            ollama_client=ollama_client,
            model=model,
            use_test_db=use_test_db,
            docs_dir=docs_dir,
            documents=documents,
            ablation=ABLATION_CONFIGS.get(resolved),
            system_id=resolved,
        )
    raise ValueError(f"Unsupported system id: {system_id}")
