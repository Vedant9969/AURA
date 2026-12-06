"""FastAPI application factory and lifespan management for AURA."""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from aura.agent.system import AURASystem
from aura.api.errors import register_exception_handlers, register_request_tracing
from aura.api.routes import router
from aura.config import settings
from aura.db.database import Database
from aura.db.repository import StateRepository
from aura.llm.ollama_client import OllamaClient
from aura.services.conflict_resolver import ConflictResolver
from aura.services.state_manager import StateManager

logger = logging.getLogger("aura.api")


def default_ollama_health_check() -> bool:
    """Check whether the configured Ollama HTTP server is reachable without running inference."""
    url = f"{settings.ollama_host.rstrip('/')}/api/tags"
    try:
        resp = httpx.get(url, timeout=2.0)
        return resp.status_code == 200
    except httpx.HTTPError:
        return False


def create_app(
    *,
    database: Database | None = None,
    aura_system: AURASystem | None = None,
    aura_systems: Mapping[str, AURASystem] | None = None,
    ollama_client: OllamaClient | None = None,
    initialize_db: bool = True,
    cors_origins: Sequence[str] | None = None,
    ollama_health_check: Callable[[], bool] | None = None,
) -> FastAPI:
    """Build and configure the local-development FastAPI application."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if database is not None:
            db = database
        elif aura_system is not None:
            db = aura_system._state_manager._repo._db
        else:
            db = Database()

        if initialize_db:
            db.initialize()

        if aura_system is not None:
            state_manager = aura_system._state_manager
            conflict_resolver = aura_system._conflict_resolver
            client = aura_system._ollama
            systems_map: dict[str, AURASystem] = {aura_system.model: aura_system}
        else:
            state_manager = StateManager(StateRepository(db))
            conflict_resolver = ConflictResolver(state_manager)
            client = ollama_client or OllamaClient()
            systems_map = dict(aura_systems) if aura_systems is not None else {}
            if settings.dev_model not in systems_map:
                systems_map[settings.dev_model] = AURASystem(
                    state_manager=state_manager,
                    conflict_resolver=conflict_resolver,
                    ollama_client=client,
                    model=settings.dev_model,
                )

        app_instance.state.database = db
        app_instance.state.state_manager = state_manager
        app_instance.state.conflict_resolver = conflict_resolver
        app_instance.state.ollama_client = client
        app_instance.state.aura_systems = systems_map
        app_instance.state.agent_lock = threading.Lock()
        app_instance.state.ollama_health_check = ollama_health_check or default_ollama_health_check

        logger.info("aura_api_started db=%s", db.safe_url)
        try:
            yield
        finally:
            logger.info("aura_api_stopped")

    application = FastAPI(
        title="AURA API",
        description="Local development FastAPI backend for the AURA adaptive reasoning assistant.",
        version="0.1.0",
        lifespan=lifespan,
    )

    allowed_origins = list(cors_origins) if cors_origins is not None else list(settings.cors_origins)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )

    register_request_tracing(application)
    register_exception_handlers(application)
    application.include_router(router)
    return application


app = create_app()
