# AURA System Architecture Notes

AURA (Adaptive User-aware Reasoning Assistant) is a modular research agent built on Qwen2.5 models (`qwen2.5:1.5b` and `qwen2.5:3b`) via Ollama.

## Reproducibility Settings
Every AURA LLM call uses deterministic generation options from `backend/aura/config.py`: `temperature = 0`, `seed = 42`, and `num_ctx = 4096`.

## Persistence & Conflict Resolution
AURA stores evolving user preferences in two PostgreSQL tables: `state_items` and `state_history`. Every update or deactivation creates an immutable JSONB snapshot in `state_history` inside an atomic transaction. Explicit preferences override older inferred preferences, while temporary overrides preserve underlying long-term state.

## Core Pipeline
The LangGraph pipeline consists of nine sequential nodes: `input_processing`, `state_extraction`, `state_update`, `memory_retrieval`, `planner`, `tool_selection`, `tool_execution`, `response_generation`, and `execution_logging`. Supported tools are `calculator`, `document_rag`, and `direct_answer`.
