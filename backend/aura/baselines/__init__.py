"""Controlled S1-S5 baseline and full-AURA configurations."""

from .base import BaselineResult, BaselineSystem, SystemId
from .systems import (
    ABLATION_CONFIGS,
    S1NoMemorySystem,
    S2ChatHistorySystem,
    S3RagMemorySystem,
    S4StaticProfileSystem,
    S5AuraSystem,
    create_baseline_system,
)

__all__ = [
    "ABLATION_CONFIGS",
    "BaselineResult",
    "BaselineSystem",
    "S1NoMemorySystem",
    "S2ChatHistorySystem",
    "S3RagMemorySystem",
    "S4StaticProfileSystem",
    "S5AuraSystem",
    "SystemId",
    "create_baseline_system",
]
