"""Clean programmatic interface for running the AURA core agent pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter

from aura.agent.planner import DeterministicPlanner
from aura.agent.pipeline import AuraPipelineError, build_aura_graph
from aura.agent.state import AgentResponse, AuraAblationConfig
from aura.config import settings
from aura.db.database import Database, DatabaseError
from aura.db.repository import StateRepository
from aura.extractor import StateExtractor
from aura.llm.ollama_client import OllamaClient, OllamaClientError
from aura.services.conflict_resolver import ConflictResolver
from aura.services.state_manager import StateManager
from aura.tools.document_rag import DocumentRAGTool
from aura.tools.executor import ToolExecutionError, ToolExecutor


class AURASystem:
    """Public entry point exposing system.answer(user_id, message)."""

    def __init__(
        self,
        *,
        database: Database | None = None,
        state_manager: StateManager | None = None,
        conflict_resolver: ConflictResolver | None = None,
        extractor: StateExtractor | None = None,
        ollama_client: OllamaClient | None = None,
        model: str | None = None,
        docs_dir: Path | None = None,
        documents: Mapping[str, str] | None = None,
        rag_tool: DocumentRAGTool | None = None,
        tool_executor: ToolExecutor | None = None,
        ablation: AuraAblationConfig | None = None,
    ) -> None:
        self._model = model or settings.dev_model
        self._ablation = ablation or AuraAblationConfig()
        self._ollama = ollama_client or OllamaClient()

        if state_manager is not None:
            self._state_manager = state_manager
        else:
            db = database or Database()
            self._state_manager = StateManager(StateRepository(db))

        self._conflict_resolver = conflict_resolver or ConflictResolver(self._state_manager)
        self._extractor = extractor or StateExtractor(client=self._ollama, model=self._model)
        self._rag_tool = rag_tool or DocumentRAGTool(docs_dir=docs_dir, documents=documents)
        self._tool_executor = tool_executor or ToolExecutor(rag_tool=self._rag_tool)
        self._planner = DeterministicPlanner(rag_tool=self._rag_tool)

        self._graph = build_aura_graph(
            extractor=self._extractor,
            state_manager=self._state_manager,
            conflict_resolver=self._conflict_resolver,
            planner=self._planner,
            tool_executor=self._tool_executor,
            ollama_client=self._ollama,
            model=self._model,
            ablation=self._ablation,
        )

    @property
    def ablation(self) -> AuraAblationConfig:
        return self._ablation

    @property
    def model(self) -> str:
        return self._model

    def answer(
        self,
        user_id: str,
        message: str,
        *,
        history: Sequence[Mapping[str, str]] | None = None,
    ) -> AgentResponse:
        """Execute the full 9-node AURA pipeline and return response plus metadata."""
        try:
            final_state = self._graph.invoke(
                {
                    "user_id": user_id,
                    "message": message,
                    "history": [dict(turn) for turn in (history or ())],
                    "started_at": perf_counter(),
                }
            )
        except Exception as exc:
            if isinstance(
                exc,
                (ValueError, DatabaseError, OllamaClientError, ToolExecutionError, AuraPipelineError),
            ):
                raise
            raise AuraPipelineError(f"AURA pipeline execution failed: {exc}") from exc

        return AgentResponse(
            user_id=final_state["user_id"],
            message=final_state["message"],
            response=final_state["response_text"],
            plan=final_state["plan"],
            tool_result=final_state["tool_result"],
            retrieved_memory=final_state["retrieved_memory"],
            execution_log=final_state["execution_log"],
        )
