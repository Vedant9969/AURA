"""Modular 9-node LangGraph pipeline for AURA (Module 6)."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

from datetime import datetime, timezone

from langgraph.graph import END, START, StateGraph

from aura.agent.memory import get_unresolved_fifo_state, retrieve_relevant_memory
from aura.agent.planner import DeterministicPlanner, select_tool
from aura.agent.state import AgentGraphState, AuraAblationConfig, ExecutionLog
from aura.config import settings
from aura.db.database import DatabaseError
from aura.extractor import StateExtractor
from aura.llm.ollama_client import OllamaClient, OllamaClientError
from aura.schemas import OperationType, Scope, StateItem, StateOperation, StateSource, ToolName
from aura.services.conflict_resolver import ConflictResolver, ResolutionOutcome
from aura.services.state_manager import StateManager
from aura.tools.executor import ToolExecutionError, ToolExecutor, ToolResult

logger = logging.getLogger("aura.agent")
DEFAULT_RESPONDER_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "responder.txt"


class AuraPipelineError(RuntimeError):
    """Raised when a required stage of the AURA agent pipeline fails."""


def build_aura_graph(
    *,
    extractor: StateExtractor,
    state_manager: StateManager,
    conflict_resolver: ConflictResolver,
    planner: DeterministicPlanner,
    tool_executor: ToolExecutor,
    ollama_client: OllamaClient,
    model: str | None = None,
    responder_prompt_path: Path | None = None,
    ablation: AuraAblationConfig | None = None,
) -> Any:
    """Compile the 9-node AURA LangGraph workflow."""
    ablation_cfg = ablation or AuraAblationConfig()
    selected_model = model or settings.dev_model
    prompt_file = responder_prompt_path or DEFAULT_RESPONDER_PROMPT_PATH
    system_prompt = prompt_file.read_text(encoding="utf-8").strip()

    def input_processing(state: AgentGraphState) -> dict[str, Any]:
        user_id = state.get("user_id", "")
        message = state.get("message", "")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string.")

        raw_history = state.get("history") or []
        clean_history: list[dict[str, str]] = []
        for turn in raw_history:
            role = str(turn.get("role", "")).strip()
            content = str(turn.get("content", "")).strip()
            if role and content:
                clean_history.append({"role": role, "content": content})

        return {
            "user_id": user_id.strip(),
            "message": message.strip(),
            "history": clean_history,
            "started_at": state.get("started_at") or perf_counter(),
            "errors": list(state.get("errors") or []),
            "ephemeral_override_ids": [],
            "turn_state_ids": [],
        }

    def state_extraction(state: AgentGraphState) -> dict[str, Any]:
        user_id = state["user_id"]
        message = state["message"]
        if not ablation_cfg.use_extraction:
            return {
                "extracted_operations": [StateOperation(operation=OperationType.none)],
                "extraction_meta": {
                    "used_fallback": False,
                    "retries": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "latency_seconds": 0.0,
                },
            }

        prior_items = []
        if ablation_cfg.use_prior_state:
            try:
                effective = (
                    conflict_resolver.get_effective_state(user_id)
                    if ablation_cfg.use_conflict_resolution
                    else get_unresolved_fifo_state(state_manager, user_id)
                )
            except DatabaseError:
                raise
            except Exception as exc:
                raise AuraPipelineError(f"Failed to load prior state for extraction: {exc}") from exc
            prior_items = [stored.to_state_item() for stored in effective.values()]

        try:
            result = extractor.extract(message, prior_state=prior_items)
        except OllamaClientError:
            raise
        except Exception as exc:
            raise AuraPipelineError(f"State extraction failed: {exc}") from exc

        return {
            "extracted_operations": result.operations,
            "extraction_meta": {
                "used_fallback": result.used_fallback,
                "retries": result.retries,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "latency_seconds": result.latency_seconds,
            },
        }

    def state_update(state: AgentGraphState) -> dict[str, Any]:
        user_id = state["user_id"]
        operations = state.get("extracted_operations") or []
        results = []
        ephemeral_ids: list[int] = []
        turn_ids: list[int] = []

        try:
            if not ablation_cfg.use_conflict_resolution:
                for op in operations:
                    if op.operation in (OperationType.set, OperationType.override_once) and op.field and op.value:
                        stored = state_manager.add_state(
                            user_id,
                            StateItem(
                                field=op.field,
                                value=op.value,
                                confidence=0.9,
                                source=StateSource.explicit,
                                timestamp=datetime.now(timezone.utc),
                                scope=op.scope or Scope.long_term,
                                priority=1,
                                active=True,
                            ),
                        )
                        turn_ids.append(stored.id)
                return {
                    "resolution_results": [],
                    "ephemeral_override_ids": [],
                    "turn_state_ids": turn_ids,
                }

            for op in operations:
                res = conflict_resolver.resolve_operation(user_id, op)
                results.append(res)
                if res.active_item is not None and op.operation != OperationType.none:
                    turn_ids.append(res.active_item.id)
                if (
                    op.operation == OperationType.override_once
                    and res.active_item is not None
                    and res.outcome
                    in {
                        ResolutionOutcome.temporary_override,
                        ResolutionOutcome.accept_new,
                        ResolutionOutcome.update_existing,
                    }
                ):
                    ephemeral_ids.append(res.active_item.id)
        except DatabaseError:
            raise
        except Exception as exc:
            raise AuraPipelineError(f"Conflict resolution or state update failed: {exc}") from exc

        return {
            "resolution_results": results,
            "ephemeral_override_ids": ephemeral_ids,
            "turn_state_ids": turn_ids,
        }

    def memory_retrieval(state: AgentGraphState) -> dict[str, Any]:
        user_id = state["user_id"]
        message = state["message"]
        turn_ids = set(state.get("turn_state_ids") or [])
        try:
            effective_override = (
                conflict_resolver.get_effective_state(user_id)
                if ablation_cfg.use_conflict_resolution
                else get_unresolved_fifo_state(state_manager, user_id)
            )
            if not ablation_cfg.use_prior_state:
                effective_override = {
                    field: item for field, item in effective_override.items() if item.id in turn_ids
                }

            items, refs = retrieve_relevant_memory(
                conflict_resolver,
                user_id,
                message,
                effective_override=effective_override,
                selective=ablation_cfg.use_selective_retrieval,
            )
        except DatabaseError:
            raise
        except Exception as exc:
            raise AuraPipelineError(f"Memory retrieval failed: {exc}") from exc

        return {
            "retrieved_items": items,
            "retrieved_memory": refs,
        }

    def planner_node(state: AgentGraphState) -> dict[str, Any]:
        message = state["message"]
        items = state.get("retrieved_items") or []
        ops = state.get("extracted_operations") or []
        decision = planner.plan(message, items, ops)
        if not ablation_cfg.use_tools and decision.requires_tool:
            decision = decision.model_copy(
                update={
                    "requires_tool": False,
                    "selected_tool": ToolName.direct_answer,
                    "rationale": "Tools disabled by ablation (A5); routing directly to LLM.",
                }
            )
        return {"plan": decision}

    def tool_selection(state: AgentGraphState) -> dict[str, Any]:
        message = state["message"]
        plan = state["plan"]
        tool = select_tool(message, plan)
        return {"selected_tool": tool}

    def tool_execution(state: AgentGraphState) -> dict[str, Any]:
        message = state["message"]
        selected_tool = state["selected_tool"]
        errors = list(state.get("errors") or [])

        try:
            tool_result = tool_executor.execute(selected_tool, message)
        except ToolExecutionError:
            raise
        except Exception as exc:
            tool_result = ToolResult(
                tool_name=selected_tool.value,
                success=False,
                output="",
                error=f"Tool execution failed: {exc}",
            )

        if not tool_result.success and tool_result.error:
            errors.append(f"Tool '{tool_result.tool_name}' failed: {tool_result.error}")

        return {
            "tool_result": tool_result,
            "errors": errors,
        }

    def response_generation(state: AgentGraphState) -> dict[str, Any]:
        user_id = state["user_id"]
        message = state["message"]
        plan = state["plan"]
        tool_result = state["tool_result"]
        retrieved_items = state.get("retrieved_items") or []
        history = state.get("history") or []
        ephemeral_ids = state.get("ephemeral_override_ids") or []

        safe_prefs = [
            {
                "field": item.field.value,
                "value": item.value,
                "scope": item.scope.value,
            }
            for item in retrieved_items
        ]
        tool_context = (
            tool_result.output
            if tool_result.success
            else f"TOOL_FAILED ({tool_result.tool_name}): {tool_result.error}"
        )
        user_content = (
            f"Active user preferences: {json.dumps(safe_prefs, ensure_ascii=False)}\n"
            f"Plan: intent={plan.user_intent}, style={plan.response_style}, tool={plan.selected_tool.value}\n"
            f"Tool output: {tool_context or '(none)'}\n"
            f"User message: {message}"
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        messages.extend(history[-6:])
        messages.append({"role": "user", "content": user_content})

        try:
            chat_result = ollama_client.chat(messages=messages, model=selected_model)
            content = chat_result.content.strip()
            if not content:
                raise AuraPipelineError("Response generation produced an empty response.")
            return {
                "response_text": content,
                "model_used": chat_result.model,
                "generation_tokens": {
                    "input_tokens": chat_result.input_tokens,
                    "output_tokens": chat_result.output_tokens,
                },
                "generation_latency_seconds": chat_result.latency_seconds,
            }
        finally:
            for item_id in ephemeral_ids:
                try:
                    existing = state_manager.get_state_item(item_id, user_id=user_id)
                    if existing is not None and existing.active:
                        state_manager.deactivate_state(item_id, user_id=user_id)
                except Exception as cleanup_exc:  # Never mask primary response/error.
                    logger.warning("Failed to expire override_once id=%s: %s", item_id, cleanup_exc)

    def execution_logging(state: AgentGraphState) -> dict[str, Any]:
        started_at = state.get("started_at") or perf_counter()
        latency = round(perf_counter() - started_at, 4)
        tool_result = state["tool_result"]
        if tool_result.tool_name == ToolName.direct_answer.value:
            tool_status = "skipped_direct_answer"
        elif tool_result.success:
            tool_status = "success"
        else:
            tool_status = "failed"

        conflict_decisions = [
            f"{res.field.value if res.field else 'none'}:{res.outcome.value}({res.decision})"
            for res in (state.get("resolution_results") or [])
        ]

        ext_meta = state.get("extraction_meta") or {}
        gen_meta = state.get("generation_tokens") or {}
        ext_in = int(ext_meta.get("input_tokens", 0) or 0)
        ext_out = int(ext_meta.get("output_tokens", 0) or 0)
        ext_lat = float(ext_meta.get("latency_seconds", 0.0) or 0.0)
        gen_in = int(gen_meta.get("input_tokens", 0) or 0)
        gen_out = int(gen_meta.get("output_tokens", 0) or 0)
        gen_lat = float(state.get("generation_latency_seconds", 0.0) or 0.0)

        log_entry = ExecutionLog(
            user_id=state["user_id"],
            message=state["message"],
            extracted_operations=list(state.get("extracted_operations") or []),
            conflict_decisions=conflict_decisions,
            retrieved_memory=list(state.get("retrieved_memory") or []),
            planner_decision=state["plan"],
            selected_tool=state["selected_tool"].value,
            tool_status=tool_status,
            model_used=state.get("model_used", selected_model),
            response=state["response_text"],
            input_tokens=ext_in + gen_in,
            output_tokens=ext_out + gen_out,
            extraction_input_tokens=ext_in,
            extraction_output_tokens=ext_out,
            generation_input_tokens=gen_in,
            generation_output_tokens=gen_out,
            extraction_latency_seconds=round(ext_lat, 4),
            generation_latency_seconds=round(gen_lat, 4),
            latency_seconds=latency,
            errors=list(state.get("errors") or []),
        )
        logger.info(
            "aura_turn user_id=%s tool=%s tool_status=%s model=%s latency_s=%.3f errors=%d",
            log_entry.user_id,
            log_entry.selected_tool,
            log_entry.tool_status,
            log_entry.model_used,
            log_entry.latency_seconds,
            len(log_entry.errors),
        )
        return {"execution_log": log_entry}

    graph = StateGraph(AgentGraphState)
    graph.add_node("input_processing", input_processing)
    graph.add_node("state_extraction", state_extraction)
    graph.add_node("state_update", state_update)
    graph.add_node("memory_retrieval", memory_retrieval)
    graph.add_node("planner", planner_node)
    graph.add_node("tool_selection", tool_selection)
    graph.add_node("tool_execution", tool_execution)
    graph.add_node("response_generation", response_generation)
    graph.add_node("execution_logging", execution_logging)

    graph.add_edge(START, "input_processing")
    graph.add_edge("input_processing", "state_extraction")
    graph.add_edge("state_extraction", "state_update")
    graph.add_edge("state_update", "memory_retrieval")
    graph.add_edge("memory_retrieval", "planner")
    graph.add_edge("planner", "tool_selection")
    graph.add_edge("tool_selection", "tool_execution")
    graph.add_edge("tool_execution", "response_generation")
    graph.add_edge("response_generation", "execution_logging")
    graph.add_edge("execution_logging", END)

    return graph.compile()
