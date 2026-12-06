"""Deterministic planner and tool router for AURA."""

from __future__ import annotations

import re
from collections.abc import Sequence

from aura.agent.state import PlanDecision
from aura.db.repository import StoredStateItem
from aura.schemas import OperationType, StateField, StateOperation, ToolName
from aura.tools.calculator import extract_math_expression
from aura.tools.document_rag import DocumentRAGTool

_DOC_CUES_RE = re.compile(
    r"\b(document|documents|doc|docs|manual|policy|notes|handbook|readme|pdf|"
    r"knowledge base|according to|in the file|from the file|reference)\b",
    re.IGNORECASE,
)


class DeterministicPlanner:
    """Rule-based planner deciding memory usage, tool need, and response style."""

    def __init__(self, rag_tool: DocumentRAGTool | None = None) -> None:
        self._rag_tool = rag_tool

    def plan(
        self,
        query: str,
        retrieved_memory: Sequence[StoredStateItem],
        extracted_operations: Sequence[StateOperation] = (),
    ) -> PlanDecision:
        """Create a deterministic PlanDecision from the query and retrieved memory."""
        math_expr = extract_math_expression(query)
        requires_memory = bool(retrieved_memory)
        response_style = self._summarize_style(retrieved_memory)

        if math_expr is not None:
            return PlanDecision(
                user_intent="arithmetic_calculation",
                requires_memory=requires_memory,
                requires_tool=True,
                selected_tool=ToolName.calculator,
                response_style=response_style,
                rationale=f"Detected arithmetic expression '{math_expr}'; routing to calculator.",
            )

        has_doc_cue = bool(_DOC_CUES_RE.search(query))
        has_strong_rag_hit = False
        if not has_doc_cue and self._rag_tool is not None:
            matches = self._rag_tool.retrieve(query, top_k=1)
            has_strong_rag_hit = bool(matches and matches[0].score >= 0.25)

        if has_doc_cue or has_strong_rag_hit:
            return PlanDecision(
                user_intent="document_lookup",
                requires_memory=requires_memory,
                requires_tool=True,
                selected_tool=ToolName.document_rag,
                response_style=response_style,
                rationale="Query requests or strongly matches local document knowledge; routing to document_rag.",
            )

        has_state_change = any(op.operation != OperationType.none for op in extracted_operations)
        intent = "state_update_and_response" if has_state_change else "general_question"
        return PlanDecision(
            user_intent=intent,
            requires_memory=requires_memory,
            requires_tool=False,
            selected_tool=ToolName.direct_answer,
            response_style=response_style,
            rationale="No external tool needed; answering directly using LLM and active user state.",
        )

    @staticmethod
    def _summarize_style(retrieved_memory: Sequence[StoredStateItem]) -> str:
        by_field = {item.field: item.value for item in retrieved_memory}
        parts: list[str] = []
        for field in (
            StateField.answer_length,
            StateField.knowledge_level,
            StateField.example_style,
            StateField.language,
            StateField.urgency,
        ):
            if field in by_field:
                parts.append(f"{field.value}={by_field[field]}")
        return ", ".join(parts) if parts else "default"


def select_tool(query: str, plan: PlanDecision) -> ToolName:
    """Deterministic tool selector validating the planner's selected tool."""
    _ = query
    selected = ToolName(plan.selected_tool)
    if not plan.requires_tool and selected != ToolName.direct_answer:
        raise ValueError(f"Plan marks requires_tool=False but selected '{selected.value}'.")
    if plan.requires_tool and selected == ToolName.direct_answer:
        raise ValueError("Plan marks requires_tool=True but selected 'direct_answer'.")
    return selected
