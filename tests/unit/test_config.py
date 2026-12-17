"""Configuration tests: defaults, env loading, normalization, secrets, validation."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from virtual_ca.config import Settings, get_settings, normalize_url

ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"

_FIELD_ENV_NAMES = {name.upper() for name in Settings.model_fields}


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


class TestUrlNormalization:
    def test_collapses_duplicate_slashes_and_trailing_slash(self) -> None:
        assert normalize_url("http://barsana//gomodel//v1//") == "http://barsana/gomodel/v1"
        assert normalize_url("http://barsana/gomodel/v1") == "http://barsana/gomodel/v1"

    def test_preserves_scheme_and_port(self) -> None:
        assert normalize_url("https://localhost:8443/api/") == "https://localhost:8443/api"

    def test_rejects_invalid_urls(self) -> None:
        for bad in ("", "   ", "barsana/gomodel", "ftp://x/y"):
            with pytest.raises(ValueError, match="URL"):
                normalize_url(bad)

    def test_settings_apply_normalization(self) -> None:
        settings = _settings(
            embedding_api_url="http://barsana//gomodel//v1//embeddings/",
            llm_base_url="http://barsana//gomodel//v1//",
        )
        assert settings.embedding_api_url == "http://barsana/gomodel/v1/embeddings"
        assert settings.llm_base_url == "http://barsana/gomodel/v1"


class TestEnvExampleParity:
    def test_example_file_matches_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Clear ambient env vars so only the example file drives values.
        for name in list(os.environ):
            if name in _FIELD_ENV_NAMES:
                monkeypatch.delenv(name, raising=False)
        from_example = Settings(_env_file=ENV_EXAMPLE, _env_file_encoding="utf-8")
        defaults = Settings(_env_file=None)
        for field_name in Settings.model_fields:
            if field_name in ("database_url",):
                continue  # example carries a sample DSN; default is None
            assert getattr(from_example, field_name) == getattr(defaults, field_name), field_name

    def test_example_has_no_docling_vars(self) -> None:
        text = ENV_EXAMPLE.read_text(encoding="utf-8")
        assert "DOCLING" not in text

    def test_unknown_env_vars_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TOTALLY_UNKNOWN_VAR", "x")
        settings = Settings(_env_file=None)
        assert not hasattr(settings, "totally_unknown_var")


class TestKeyFallback:
    def test_llm_key_falls_back_to_embedding_key(self) -> None:
        settings = _settings(embedding_api_key="gateway-key", llm_api_key="")
        assert settings.llm_api_key_effective == "gateway-key"
        assert settings.embedding_api_key_value == "gateway-key"

    def test_llm_key_override_wins(self) -> None:
        settings = _settings(embedding_api_key="gateway-key", llm_api_key="llm-key")
        assert settings.llm_api_key_effective == "llm-key"

    def test_secrets_are_masked(self) -> None:
        settings = _settings(
            embedding_api_key="super-secret", database_url="postgresql://u:pw@h/db"
        )
        rendered = repr(settings) + str(settings)
        assert "super-secret" not in rendered
        assert "pw" not in rendered


class TestValidation:
    def test_postgres_requires_database_url(self) -> None:
        with pytest.raises(ValidationError):
            _settings(storage_backend="postgres")
        settings = _settings(
            storage_backend="postgres",
            database_url="postgresql://user:pass@localhost:5432/db",
        )
        assert settings.database_url_value == "postgresql://user:pass@localhost:5432/db"

    def test_blank_database_url_rejected_for_postgres(self) -> None:
        with pytest.raises(ValidationError):
            _settings(storage_backend="postgres", database_url="   ")

    def test_stm_trigger_must_be_at_least_max_turns(self) -> None:
        with pytest.raises(ValidationError):
            _settings(stm_max_turns=8, stm_summary_trigger=7)

    def test_log_level_normalization_and_validation(self) -> None:
        assert _settings(log_level="info").log_level == "INFO"
        with pytest.raises(ValidationError):
            _settings(log_level="VERBOSE")

    def test_numeric_bounds(self) -> None:
        with pytest.raises(ValidationError):
            _settings(embedding_dim=0)
        with pytest.raises(ValidationError):
            _settings(llm_min_confidence=1.5)
        with pytest.raises(ValidationError):
            _settings(llm_temperature=3.0)
        with pytest.raises(ValidationError):
            _settings(embedding_batch_size=-1)
        with pytest.raises(ValidationError):
            _settings(postgres_pool_min_size=5, postgres_pool_max_size=2)

    def test_learn_mode_enum(self) -> None:
        assert _settings(learn_llm_mode="off").learn_llm_mode == "off"
        with pytest.raises(ValidationError):
            _settings(learn_llm_mode="sometimes")


class TestPathHelpers:
    def test_derived_paths(self) -> None:
        settings = _settings(local_kb_dir="data/kb", stm_db_path="data/sessions.db")
        assert settings.chroma_dir == Path("data/kb/chroma")
        assert settings.graph_path == Path("data/kb/graph.json")
        assert settings.fts_db_path == Path("data/kb/fts.db")
        assert settings.session_db_path == Path("data/sessions.db")


class TestGetSettings:
    def test_cached_instance(self) -> None:
        first = get_settings()
        second = get_settings()
        assert first is second
        get_settings.cache_clear()
        try:
            third = get_settings()
            assert third is not first
        finally:
            get_settings.cache_clear()
