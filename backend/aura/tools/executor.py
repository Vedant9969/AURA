"""Structured tool execution dispatcher for calculator, document_rag, and direct_answer."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from aura.schemas import ToolName
from aura.tools.calculator import CalculatorError, evaluate_expression, extract_math_expression
from aura.tools.document_rag import DocumentRAGTool


class ToolExecutionError(RuntimeError):
    """Raised when an unsupported tool is requested."""


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    success: bool
    output: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class ToolExecutor:
    """Execute supported AURA tools with structured error capture."""

    def __init__(self, rag_tool: DocumentRAGTool | None = None) -> None:
        self._rag_tool = rag_tool or DocumentRAGTool()

    def execute(self, tool: ToolName | str, query: str) -> ToolResult:
        """Execute calculator, document_rag, or direct_answer; reject unsupported tools."""
        try:
            tool_name = ToolName(tool)
        except ValueError as exc:
            raise ToolExecutionError(f"Unsupported tool requested: '{tool}'.") from exc

        if tool_name == ToolName.direct_answer:
            return ToolResult(
                tool_name=tool_name.value,
                success=True,
                output="",
                data={"mode": "direct_answer"},
            )

        if tool_name == ToolName.calculator:
            return self._run_calculator(query)

        if tool_name == ToolName.document_rag:
            return self._run_document_rag(query)

        raise ToolExecutionError(f"Unsupported tool requested: '{tool_name.value}'.")

    def _run_calculator(self, query: str) -> ToolResult:
        expression = extract_math_expression(query)
        if expression is None:
            return ToolResult(
                tool_name=ToolName.calculator.value,
                success=False,
                output="",
                error="Could not find a valid arithmetic expression in query.",
            )
        try:
            value = evaluate_expression(expression)
        except CalculatorError as exc:
            return ToolResult(
                tool_name=ToolName.calculator.value,
                success=False,
                output="",
                data={"expression": expression},
                error=str(exc),
            )
        return ToolResult(
            tool_name=ToolName.calculator.value,
            success=True,
            output=f"{expression} = {value}",
            data={"expression": expression, "result": value},
        )

    def _run_document_rag(self, query: str) -> ToolResult:
        try:
            matches = self._rag_tool.retrieve(query)
        except Exception as exc:
            return ToolResult(
                tool_name=ToolName.document_rag.value,
                success=False,
                output="",
                error=f"Document RAG retrieval failed: {exc}",
            )

        if not matches:
            return ToolResult(
                tool_name=ToolName.document_rag.value,
                success=True,
                output="No matching documents found in data/docs/.",
                data={"matches": [], "corpus_empty_or_no_hit": True},
            )

        formatted = "\n\n".join(
            f"[{m.source}#{m.chunk_index} score={m.score}] {m.text}" for m in matches
        )
        return ToolResult(
            tool_name=ToolName.document_rag.value,
            success=True,
            output=formatted,
            data={"matches": [m.model_dump() for m in matches]},
        )
