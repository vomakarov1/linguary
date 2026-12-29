"""Composition facade exposing adapter-backed system services to CLI and Web views.

CLI and Web layers depend inward on `domain`, `application`, and `composition` only.
Concrete adapters (configuration loading, SQLite settings store, proxy validation,
LLM connectivity check, EPUB language inspection) are encapsulated here so views never
import `linguary.adapters` directly.
"""

from __future__ import annotations

from linguary.adapters.config import (
    CONFIG_PATH_VARIABLE,
    AppSettings,
    LLMSettings,
    ServerSettings,
    SettingsError,
    load_settings,
)
from linguary.adapters.config.settings import (
    DEFAULT_TIMEOUT_SECONDS,
    OPENAI_COMPATIBLE_PROVIDER,
    SUPPORTED_READER_LEVELS,
    proxy_secrets,
    validate_proxy,
)
from linguary.adapters.config.system_settings import (
    UNSET,
    SystemSettingsUpdate,
    SystemSettingsValidationError,
)
from linguary.adapters.db.system_settings import (
    SettingsRevisionConflict,
    SystemSettingsStore,
)
from linguary.adapters.epub.html_exporter import export_epub_to_html
from linguary.adapters.epub.inline import read_source_language_tag
from linguary.adapters.llm.connection_check import test_llm_connection
from linguary.adapters.llm.openai_compatible import safe_detail
from linguary.adapters.validation import EpubCheckAvailability

SettingsStore = SystemSettingsStore

__all__ = [
    "CONFIG_PATH_VARIABLE",
    "DEFAULT_TIMEOUT_SECONDS",
    "OPENAI_COMPATIBLE_PROVIDER",
    "SUPPORTED_READER_LEVELS",
    "UNSET",
    "AppSettings",
    "EpubCheckAvailability",
    "LLMSettings",
    "ServerSettings",
    "SettingsError",
    "SettingsRevisionConflict",
    "SettingsStore",
    "SystemSettingsStore",
    "SystemSettingsUpdate",
    "SystemSettingsValidationError",
    "export_epub_to_html",
    "load_settings",
    "proxy_secrets",
    "read_source_language_tag",
    "safe_detail",
    "test_llm_connection",
    "validate_proxy",
]
