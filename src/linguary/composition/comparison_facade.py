"""Composition facade exposing adapter-backed services to the comparison layer.

The comparison layer depends inward on `domain`, `application`, and `composition` only.
Concrete adapters (configuration settings, EPUB reader/writer, LLM clients, language
detection, task worker pool) and container wiring helpers are encapsulated here so
`linguary.comparison` never imports `linguary.adapters` or private composition helpers
directly.
"""

from __future__ import annotations

from linguary.adapters.config import (
    AppSettings,
    CheckSettings,
    LLMSettings,
    StorageSettings,
    WorkerPoolSettings,
)
from linguary.adapters.config.settings import proxy_secrets
from linguary.adapters.epub import EbookLibEpubReader, EpubExportWriter
from linguary.adapters.llm import FakeLLMClient, LoggingLLMClient, RateLimitedLLMClient
from linguary.adapters.llm.openai_compatible import OpenAICompatibleLLMClient, safe_detail
from linguary.adapters.runtime import TaskWorkerPool, WorkerSettings
from linguary.adapters.validation import Py3LangidDetector
from linguary.application.validators import TranslationResultValidator
from linguary.composition.book_runtime import ProvenanceClient
from linguary.composition.container import (
    _llm_snapshot,
    _validator,
    build_application,
    drain_tasks,
)
from linguary.domain import LLMSettingsSnapshot


def build_llm_settings_snapshot(settings: AppSettings) -> LLMSettingsSnapshot:
    """Build a frozen LLM settings snapshot for a comparison processing run."""
    return _llm_snapshot(settings)


def build_translation_validator(
    settings: AppSettings, *, english_help: bool = False
) -> TranslationResultValidator:
    """Build the translation result validator configured from comparison settings."""
    return _validator(settings, english_help=english_help)


__all__ = [
    "AppSettings",
    "CheckSettings",
    "EbookLibEpubReader",
    "EpubExportWriter",
    "FakeLLMClient",
    "LLMSettings",
    "LoggingLLMClient",
    "OpenAICompatibleLLMClient",
    "ProvenanceClient",
    "Py3LangidDetector",
    "RateLimitedLLMClient",
    "StorageSettings",
    "TaskWorkerPool",
    "WorkerPoolSettings",
    "WorkerSettings",
    "build_application",
    "build_llm_settings_snapshot",
    "build_translation_validator",
    "drain_tasks",
    "proxy_secrets",
    "safe_detail",
]
