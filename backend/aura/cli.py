"""Interactive terminal demo for the AURA Module 6 core agent pipeline."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from aura.agent.state import AgentResponse  # noqa: E402
from aura.agent.system import AURASystem  # noqa: E402
from aura.config import settings  # noqa: E402
from aura.db.database import Database  # noqa: E402


def format_debug_metadata(result: AgentResponse) -> str:
    """Format non-sensitive execution metadata for terminal display."""
    mem_summary = (
        ", ".join(f"{m.field.value}={m.value} ({m.scope.value})" for m in result.retrieved_memory)
        if result.retrieved_memory
        else "none"
    )
    tool_status = result.execution_log.tool_status
    lines = [
        f"  [memory]  {mem_summary}",
        f"  [planner] intent={result.plan.user_intent}, style={result.plan.response_style}",
        f"  [tool]    {result.plan.selected_tool.value} ({tool_status})",
        f"  [latency] {result.execution_log.latency_seconds:.3f}s (model={result.execution_log.model_used})",
    ]
    if result.execution_log.errors:
        lines.append(f"  [errors]  {'; '.join(result.execution_log.errors)}")
    return "\n".join(lines)


def run_cli(
    *,
    system: AURASystem | None = None,
    user_id: str | None = None,
    model: str | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Run a multi-turn terminal conversation with AURA."""
    if system is None:
        db = Database()
        db.initialize()
        system = AURASystem(database=db, model=model or settings.dev_model)

    active_user = (user_id or "").strip()
    if not active_user:
        try:
            active_user = input_fn("Enter user ID [demo_user]: ").strip() or "demo_user"
        except (EOFError, KeyboardInterrupt):
            output_fn("\nExiting AURA.")
            return 0

    output_fn(f"AURA CLI started (user_id={active_user}, model={system.model}). Type /exit or quit to stop.")
    history: list[dict[str, str]] = []

    while True:
        try:
            message = input_fn("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            output_fn("\nExiting AURA.")
            return 0

        if not message:
            continue
        if message.lower() in {"/exit", "exit", "/quit", "quit"}:
            output_fn("Goodbye.")
            return 0

        try:
            result = system.answer(active_user, message, history=history)
        except Exception as exc:
            output_fn(f"\n[error] {exc}")
            continue

        output_fn(f"\nAURA: {result.response}")
        output_fn(format_debug_metadata(result))

        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": result.response})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AURA terminal demo CLI.")
    parser.add_argument("--user-id", default=None, help="User ID for session state.")
    parser.add_argument("--model", default=None, help="Ollama model name (defaults to DEV_MODEL).")
    args = parser.parse_args(argv)
    return run_cli(user_id=args.user_id, model=args.model)


if __name__ == "__main__":
    raise SystemExit(main())
