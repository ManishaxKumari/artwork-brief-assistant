"""The Gemini backend: request translation, parsing, and error classification.

A live Gemini call cannot be tested here, so everything that can be checked
without the network is: the Anthropic-shaped request is translated correctly,
the schema is passed through as the response schema, the reply is parsed, and
transient failures are retried while bad requests are not.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from src import llm
from src.config import (
    DEFAULT_MODELS,
    PROVIDER_KEYS,
    MissingAPIKey,
    Settings,
    UnknownProvider,
    require_api_key,
)
from src.llm import (
    LLMError,
    _anthropic_blocks_to_gemini_input,
    _gemini_is_rate_limit,
    _gemini_is_retryable,
    _gemini_retry_delay,
    _parse_gemini_json,
    forced_tool_call,
)


class Thing(BaseModel):
    name: str
    count: int = 0


# --------------------------------------------------------------------------
# Provider selection
# --------------------------------------------------------------------------


class TestProviderSettings:
    def test_gemini_gets_its_own_default_model(self, monkeypatch):
        """Switching provider must not leave a Claude model id pointed at Gemini."""
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.delenv("MODEL_ID", raising=False)
        settings = Settings.load()
        assert settings.provider == "gemini"
        assert settings.model_id == DEFAULT_MODELS["gemini"]

    def test_anthropic_remains_the_default_provider(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.delenv("MODEL_ID", raising=False)
        assert Settings.load().provider == "anthropic"
        assert Settings.load().model_id == DEFAULT_MODELS["anthropic"]

    def test_an_explicit_model_id_overrides_the_default(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("MODEL_ID", "gemini-3.5-flash-lite")
        assert Settings.load().model_id == "gemini-3.5-flash-lite"

    def test_an_unknown_provider_fails_loudly(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        with pytest.raises(UnknownProvider, match="not supported"):
            Settings.load()

    def test_the_gemini_key_error_points_at_ai_studio(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(MissingAPIKey) as exc:
            require_api_key("gemini")
        assert "GEMINI_API_KEY" in str(exc.value)
        assert "aistudio.google.com" in str(exc.value)

    def test_each_provider_has_a_key_variable_and_a_console_url(self):
        for provider, (env_var, url) in PROVIDER_KEYS.items():
            assert env_var.endswith("_API_KEY"), provider
            assert url.startswith("https://"), provider


# --------------------------------------------------------------------------
# Request translation
# --------------------------------------------------------------------------


class TestContentTranslation:
    def test_a_text_block_passes_through(self):
        assert _anthropic_blocks_to_gemini_input([{"type": "text", "text": "hello"}]) == [
            {"type": "text", "text": "hello"}
        ]

    def test_an_image_block_is_flattened(self):
        """Anthropic nests image bytes under 'source'; Gemini does not."""
        out = _anthropic_blocks_to_gemini_input(
            [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "QUJD",
                    },
                }
            ]
        )
        assert out == [{"type": "image", "data": "QUJD", "mime_type": "image/png"}]

    def test_order_is_preserved_so_this_page_still_means_the_right_page(self):
        out = _anthropic_blocks_to_gemini_input(
            [
                {"type": "image", "source": {"media_type": "image/png", "data": "QQ=="}},
                {"type": "text", "text": "Inventory page 1"},
            ]
        )
        assert [item["type"] for item in out] == ["image", "text"]
        assert out[1]["text"] == "Inventory page 1"

    def test_an_unsupported_block_is_rejected_rather_than_silently_dropped(self):
        with pytest.raises(LLMError, match="Cannot send"):
            _anthropic_blocks_to_gemini_input([{"type": "video", "data": "x"}])


# --------------------------------------------------------------------------
# Parsing the reply
# --------------------------------------------------------------------------


class TestParsing:
    def test_a_json_object_is_returned(self):
        interaction = SimpleNamespace(output_text='{"name": "a", "count": 2}')
        assert _parse_gemini_json(interaction, "t") == {"name": "a", "count": 2}

    def test_an_empty_reply_raises_with_a_schema_hint(self):
        with pytest.raises(LLMError, match="empty response"):
            _parse_gemini_json(SimpleNamespace(output_text=""), "t")

    def test_non_json_text_raises(self):
        with pytest.raises(LLMError, match="not valid JSON"):
            _parse_gemini_json(SimpleNamespace(output_text="Sure! Here you go:"), "t")

    def test_a_json_array_is_rejected_because_stages_expect_an_object(self):
        with pytest.raises(LLMError, match="expected a JSON object"):
            _parse_gemini_json(SimpleNamespace(output_text="[1, 2]"), "t")


# --------------------------------------------------------------------------
# Error classification
# --------------------------------------------------------------------------


class TestErrorClassification:
    @pytest.mark.parametrize(
        "exc",
        [
            type("E", (Exception,), {"code": 429})(),
            Exception("429 RESOURCE_EXHAUSTED: quota exceeded"),
            Exception("Rate limit reached for this project"),
        ],
        ids=["status-code", "error-text", "rate-limit-text"],
    )
    def test_rate_limits_are_detected(self, exc):
        assert _gemini_is_rate_limit(exc)
        assert _gemini_is_retryable(exc)

    @pytest.mark.parametrize("status", [500, 503, 504])
    def test_server_errors_are_retryable(self, status):
        exc = type("E", (Exception,), {"code": status})()
        assert _gemini_is_retryable(exc)
        assert not _gemini_is_rate_limit(exc)

    @pytest.mark.parametrize("status", [400, 401, 403, 404])
    def test_client_errors_are_not_retryable(self, status):
        """A malformed schema or a bad key will not fix itself."""
        exc = type("E", (Exception,), {"code": status})()
        assert not _gemini_is_retryable(exc)

    def test_a_rate_limit_waits_longer_than_an_ordinary_retry(self):
        """Free-tier quotas are per minute, so a short retry is pointless."""
        assert _gemini_retry_delay(1, rate_limited=True) > 14
        assert _gemini_retry_delay(1, rate_limited=False) < 5

    def test_the_rate_limit_delay_is_capped(self):
        assert _gemini_retry_delay(99, rate_limited=True) <= 62


# --------------------------------------------------------------------------
# The whole call, against a stub client
# --------------------------------------------------------------------------


class TestForcedToolCallViaGemini:
    @pytest.fixture(autouse=True)
    def gemini_provider(self, monkeypatch):
        monkeypatch.setattr(
            llm,
            "SETTINGS",
            replace(llm.SETTINGS, provider="gemini", model_id="gemini-3.8-flash",
                    enable_cache=False),
        )
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

    def _install_stub(self, monkeypatch, outcomes: list):
        """Stub out `google.genai` with a client that replays `outcomes`."""
        captured: dict = {}
        calls = {"count": 0}

        class StubInteractions:
            def create(self, **kwargs):
                captured.update(kwargs)
                index = min(calls["count"], len(outcomes) - 1)
                calls["count"] += 1
                outcome = outcomes[index]
                if isinstance(outcome, Exception):
                    raise outcome
                return SimpleNamespace(output_text=outcome)

        class StubClient:
            def __init__(self, **kwargs):
                captured["_api_key"] = kwargs.get("api_key")
                self.interactions = StubInteractions()

        import sys
        import types as pytypes

        google_module = sys.modules.get("google") or pytypes.ModuleType("google")
        genai_module = pytypes.ModuleType("google.genai")
        genai_module.Client = StubClient  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "google", google_module)
        monkeypatch.setattr(google_module, "genai", genai_module, raising=False)
        monkeypatch.setitem(sys.modules, "google.genai", genai_module)
        return captured, calls

    def test_a_valid_reply_is_parsed_into_the_model(self, monkeypatch):
        self._install_stub(monkeypatch, [json.dumps({"name": "berry", "count": 3})])
        result = forced_tool_call(
            system="be careful", content="read this", schema_model=Thing,
            tool_name="report_thing",
        )
        assert isinstance(result, Thing)
        assert result.name == "berry"

    def test_the_request_carries_the_schema_as_the_response_format(self, monkeypatch):
        """This is what replaces the forced tool call: same guarantee."""
        captured, _ = self._install_stub(monkeypatch, [json.dumps({"name": "x"})])
        forced_tool_call(
            system="be careful", content="read this", schema_model=Thing,
            tool_name="report_thing",
        )
        response_format = captured["response_format"]
        assert response_format["mime_type"] == "application/json"
        assert response_format["schema"]["properties"]["name"]["type"] == "string"
        assert "$ref" not in json.dumps(response_format["schema"])

    def test_the_system_prompt_and_model_are_passed_through_unchanged(self, monkeypatch):
        captured, _ = self._install_stub(monkeypatch, [json.dumps({"name": "x"})])
        forced_tool_call(
            system="be careful", content="read this", schema_model=Thing,
            tool_name="report_thing", max_tokens=1234,
        )
        assert captured["system_instruction"] == "be careful"
        assert captured["model"] == "gemini-3.8-flash"
        assert captured["generation_config"]["max_output_tokens"] == 1234
        assert captured["input"] == [{"type": "text", "text": "read this"}]

    def test_temperature_is_not_sent(self, monkeypatch):
        """Gemini 3.6+ and Gemini 4 ignore it and return deprecation warnings."""
        captured, _ = self._install_stub(monkeypatch, [json.dumps({"name": "x"})])
        forced_tool_call(
            system="s", content="c", schema_model=Thing, tool_name="report_thing"
        )
        assert "temperature" not in captured
        assert "temperature" not in captured.get("generation_config", {})

    def test_the_key_is_read_from_the_environment(self, monkeypatch):
        captured, _ = self._install_stub(monkeypatch, [json.dumps({"name": "x"})])
        forced_tool_call(
            system="s", content="c", schema_model=Thing, tool_name="report_thing"
        )
        assert captured["_api_key"] == "test-key"

    def test_an_image_stage_request_is_translated(self, monkeypatch):
        captured, _ = self._install_stub(monkeypatch, [json.dumps({"name": "x"})])
        forced_tool_call(
            system="s",
            content=[
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "QQ=="},
                },
                {"type": "text", "text": "Inventory page 1"},
            ],
            schema_model=Thing,
            tool_name="report_inventory",
        )
        assert captured["input"][0] == {
            "type": "image", "data": "QQ==", "mime_type": "image/png"
        }

    def test_a_rate_limit_is_retried_then_succeeds(self, monkeypatch):
        rate_limited = type("E", (Exception,), {"code": 429})()
        _, calls = self._install_stub(
            monkeypatch, [rate_limited, json.dumps({"name": "after retry"})]
        )
        result = forced_tool_call(
            system="s", content="c", schema_model=Thing, tool_name="report_thing"
        )
        assert result.name == "after retry"
        assert calls["count"] == 2

    def test_a_persistent_rate_limit_explains_the_free_tier(self, monkeypatch):
        """A per-MINUTE limit: retried, and the give-up message says to wait."""
        rate_limited = type("E", (Exception,), {"code": 429})()
        self._install_stub(monkeypatch, [rate_limited])
        with pytest.raises(LLMError, match="per-minute rate limit"):
            forced_tool_call(
                system="s", content="c", schema_model=Thing, tool_name="report_thing"
            )

    def test_a_bad_request_is_not_retried(self, monkeypatch):
        bad = type("E", (Exception,), {"code": 400})()
        _, calls = self._install_stub(monkeypatch, [bad])
        with pytest.raises(LLMError, match="rejected the request"):
            forced_tool_call(
                system="s", content="c", schema_model=Thing, tool_name="report_thing"
            )
        assert calls["count"] == 1

    def test_output_that_does_not_match_the_schema_raises(self, monkeypatch):
        self._install_stub(monkeypatch, [json.dumps({"count": "not a number"})])
        with pytest.raises(LLMError, match="does not match"):
            forced_tool_call(
                system="s", content="c", schema_model=Thing, tool_name="report_thing"
            )


class TestCacheIsolation:
    def test_switching_provider_does_not_reuse_the_other_providers_reply(
        self, monkeypatch, tmp_path
    ):
        """Otherwise a Gemini run could serve a cached Claude reply, or vice versa."""
        keys = []
        monkeypatch.setattr(llm, "_cache_read", lambda key: keys.append(key) or None)
        monkeypatch.setattr(llm, "_cache_write", lambda key, value: None)
        monkeypatch.setattr(llm, "_call_with_retries", lambda *a, **k: {"name": "x"})
        monkeypatch.setattr(llm, "_call_gemini_with_retries", lambda *a, **k: {"name": "x"})

        for provider in ("anthropic", "gemini"):
            monkeypatch.setattr(
                llm, "SETTINGS", replace(llm.SETTINGS, provider=provider)
            )
            forced_tool_call(
                system="s", content="c", schema_model=Thing, tool_name="report_thing"
            )

        assert len(keys) == 2
        assert keys[0] != keys[1]


class TestWholePipelineThroughGemini:
    """The eight stages, end to end, with only the SDK boundary stubbed.

    Every line of the Gemini backend really runs - payload build, schema
    serialisation, response parsing - and the result must match what the
    Anthropic path produces, because the stages and prompts are shared.
    """

    @pytest.fixture
    def gemini_transport(self, monkeypatch, recorded):
        import sys
        import types as pytypes

        monkeypatch.setattr(
            llm,
            "SETTINGS",
            replace(llm.SETTINGS, provider="gemini", model_id="gemini-3.8-flash",
                    enable_cache=False),
        )
        monkeypatch.setenv("GEMINI_API_KEY", "stub")

        seen: dict[str, int] = {}
        # Both inventory passes use the same schema, so they are told apart by
        # call order, exactly as the real two-pass stage issues them.
        by_title = {
            "ChangeList": "report_changes",
            "ImpactResult": "report_impact",
            "QuestionList": "report_questions",
        }

        class StubInteractions:
            def create(self, **body):
                schema = body["response_format"]["schema"]
                title = schema.get("title", "")
                if title == "Inventory":
                    index = seen.get("inventory", 0)
                    seen["inventory"] = index + 1
                    key = "report_inventory" if index == 0 else "report_missed_elements"
                    payload = recorded[key][0]
                else:
                    payload = recorded[by_title[title]]
                # The backend must always send these.
                assert body["model"].startswith("gemini")
                assert body["system_instruction"]
                assert body["response_format"]["mime_type"] == "application/json"
                return SimpleNamespace(output_text=json.dumps(payload))

        class StubClient:
            def __init__(self, **_kw):
                self.interactions = StubInteractions()

        genai_module = pytypes.ModuleType("google.genai")
        genai_module.Client = StubClient  # type: ignore[attr-defined]
        google_module = sys.modules.get("google") or pytypes.ModuleType("google")
        monkeypatch.setitem(sys.modules, "google", google_module)
        monkeypatch.setattr(google_module, "genai", genai_module, raising=False)
        monkeypatch.setitem(sys.modules, "google.genai", genai_module)

    def test_the_brief_matches_the_anthropic_result(self, gemini_transport, artwork, email_text):
        from src.brief import COLUMNS, build_brief, rows_to_records
        from src.pipeline import analyse

        state = analyse(artwork.path, email_text, artwork=artwork)
        for row in state.rows:
            state.accept_row(row.id)
        brief = build_brief(state)

        # Same numbers the Anthropic golden test asserts.
        assert len(brief.rows) == 16
        assert len(state.questions) == 7
        assert list(rows_to_records(brief)[0].keys()) == COLUMNS
        assert all(row.source.strip() for row in brief.rows)
        assert all(change.quote_verified for change in state.changes.changes)

    def test_an_image_really_reaches_the_model(self, gemini_transport, artwork, email_text):
        """The artwork stage must send page images, not just the text layer."""
        from src.pipeline import analyse

        sent: list[dict] = []
        original = llm._anthropic_blocks_to_gemini_input

        def spy(content):
            out = original(content)
            sent.extend(out)
            return out

        llm._anthropic_blocks_to_gemini_input = spy
        try:
            analyse(artwork.path, email_text, artwork=artwork)
        finally:
            llm._anthropic_blocks_to_gemini_input = original

        images = [item for item in sent if item["type"] == "image"]
        assert images, "no page image was sent to Gemini"
        assert all(item["mime_type"] == "image/png" for item in images)
        assert all(item["data"] for item in images)


class TestConfigDoctor:
    """`python -m src.config` must name the ACTIVE provider's key, not Anthropic's.

    The bug this guards: the setup message was hardcoded to ANTHROPIC_API_KEY,
    so a user running on the free Gemini tier was told to go and buy credit at
    the Anthropic console.
    """

    def test_it_names_the_gemini_key_when_gemini_is_active(self, monkeypatch):
        from src.config import diagnose

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        report = "\n".join(diagnose())
        assert "GEMINI_API_KEY" in report
        assert "NOT READY" in report
        assert "aistudio.google.com" in report
        assert "console.anthropic.com" not in report

    def test_it_warns_that_an_unset_provider_defaults_to_the_paid_one(self, monkeypatch):
        from src.config import diagnose

        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        report = "\n".join(diagnose())
        assert "defaulting to 'anthropic'" in report
        assert "PAID" in report

    def test_it_flags_a_key_set_for_the_other_provider(self, monkeypatch):
        """A very easy mix-up: LLM_PROVIDER=gemini but only the Claude key filled in."""
        from src.config import diagnose

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-whatever")
        report = "\n".join(diagnose())
        assert "is set, but LLM_PROVIDER=gemini" in report

    def test_it_reports_ready_when_the_key_is_present(self, monkeypatch):
        from src.config import diagnose

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("GEMINI_API_KEY", "a-key")
        report = "\n".join(diagnose())
        assert "READY." in report
        assert "NOT READY" not in report

    def test_it_never_prints_the_key_itself(self, monkeypatch):
        """The doctor is something users paste into chat when asking for help."""
        from src.config import diagnose

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("GEMINI_API_KEY", "super-secret-value-12345")
        report = "\n".join(diagnose())
        assert "super-secret-value-12345" not in report
        assert "set" in report

    def test_it_detects_a_misnamed_env_file(self, monkeypatch, tmp_path):
        """Windows hides extensions and Notepad saves .env as .env.txt."""
        import src.config as config

        monkeypatch.setattr(config, "_REPO_ROOT", tmp_path)
        monkeypatch.setattr(config, "_ENV_PATH", tmp_path / ".env")
        (tmp_path / ".env.txt").write_text("LLM_PROVIDER=gemini\n")
        report = "\n".join(config.diagnose())
        assert "misnamed .env" in report
        assert ".env.txt" in report

    def test_a_byte_order_mark_does_not_hide_the_first_setting(self, tmp_path):
        """Windows editors write a BOM; without utf-8-sig the first key becomes
        "﻿LLM_PROVIDER" and is silently ignored - the exact same symptom as
        a missing .env, and far harder to spot."""
        env_file = tmp_path / ".env"
        env_file.write_bytes(b"\xef\xbb\xbfLLM_PROVIDER=gemini\nGEMINI_API_KEY=abc\n")

        from dotenv import dotenv_values

        values = dotenv_values(env_file, encoding="utf-8-sig")
        assert "LLM_PROVIDER" in values, "the BOM swallowed the first setting"
        assert values["LLM_PROVIDER"] == "gemini"

    def test_it_lists_which_settings_the_env_file_defines(self, monkeypatch, tmp_path):
        """Names only, never values - the output is meant to be pasteable."""
        import src.config as config

        monkeypatch.setattr(config, "_REPO_ROOT", tmp_path)
        monkeypatch.setattr(config, "_ENV_PATH", tmp_path / ".env")
        (tmp_path / ".env").write_text(
            "# a comment\nLLM_PROVIDER=gemini\nGEMINI_API_KEY=secret-xyz\nMODEL_ID=\n"
        )
        report = "\n".join(config.diagnose())
        assert "LLM_PROVIDER, GEMINI_API_KEY, MODEL_ID" in report
        assert "MODEL_ID" in report
        assert "secret-xyz" not in report
        assert "a comment" not in report

    def test_it_says_when_llm_provider_is_absent_from_an_existing_env(
        self, monkeypatch, tmp_path
    ):
        """A .env copied from the pre-provider-switch example silently uses the
        paid provider; the doctor must call that out by name."""
        import src.config as config

        monkeypatch.setattr(config, "_REPO_ROOT", tmp_path)
        monkeypatch.setattr(config, "_ENV_PATH", tmp_path / ".env")
        (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=\nMODEL_ID=claude-sonnet-5-5\n")
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        report = "\n".join(config.diagnose())
        assert "LLM_PROVIDER is absent" in report
        assert "left blank" in report

    @staticmethod
    def _break_import(monkeypatch, module_name: str):
        """Make one module fail to import, as a shadowed namespace would."""
        import importlib

        real_import_module = importlib.import_module

        def fake(name, *args, **kwargs):
            if name == module_name:
                raise ImportError(f"No module named {name!r}")
            return real_import_module(name, *args, **kwargs)

        monkeypatch.setattr(importlib, "import_module", fake)

    def test_it_refuses_to_say_ready_when_the_sdk_will_not_import(self, monkeypatch):
        """The doctor used to say READY with the SDK unusable - the next thing
        the user hit was an ImportError at analyse time."""
        import src.config as config

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("GEMINI_API_KEY", "a-key")
        self._break_import(monkeypatch, "google.genai")

        report = "\n".join(config.diagnose())
        assert "google-genai SDK : BROKEN" in report
        assert "NOT READY" in report
        assert "READY. Calls will go to" not in report

    def test_a_shadowed_google_namespace_is_diagnosed_not_just_reported(
        self, monkeypatch
    ):
        """pip says installed but the import fails: that is the `google`
        namespace being shadowed, and it needs different advice from a plain
        missing package."""
        import src.config as config

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        self._break_import(monkeypatch, "google.genai")

        ok, detail = config.check_sdk("gemini")
        assert ok is False
        assert "namespace is being shadowed" in detail
        assert "uninstall -y google" in detail
        assert "force-reinstall" in detail

    def test_the_report_names_the_interpreter_and_venv_state(self, monkeypatch):
        """Installing into one Python and running under another is the single
        commonest cause of all of this, so the report must show which is which."""
        import sys

        import src.config as config

        report = "\n".join(config.diagnose())
        assert sys.executable in report
        assert "virtualenv" in report

    def test_the_installed_sdk_is_detected(self):
        from src.config import check_sdk, sdk_is_installed

        assert sdk_is_installed("gemini") is True
        assert sdk_is_installed("anthropic") is True
        ok, detail = check_sdk("gemini")
        assert ok and "google-genai" in detail

    def test_the_install_hint_names_the_right_package(self):
        from src.config import sdk_install_hint

        assert sdk_install_hint("gemini") == "pip install google-genai"
        assert sdk_install_hint("anthropic") == "pip install anthropic"

    @pytest.mark.parametrize(
        "model_id",
        ["gemini-1.5-pro", "gemini-2.5-flash", "gemini-2.0-flash-lite"],
    )
    def test_a_retired_gemini_family_is_caught_before_the_request(self, model_id):
        """These return a bare 404 that names no cause. Catch them locally."""
        from src.config import check_model

        from src.config import DEFAULT_MODELS

        ok, note = check_model("gemini", model_id)
        assert ok is False
        assert "retired" in note
        assert DEFAULT_MODELS["gemini"] in note

    def test_a_claude_model_id_under_gemini_is_caught(self):
        """Switching LLM_PROVIDER but leaving MODEL_ID behind."""
        from src.config import check_model

        ok, note = check_model("gemini", "claude-sonnet-5-5")
        assert ok is False
        assert "Anthropic model" in note

    def test_a_gemini_model_id_under_anthropic_is_caught(self):
        from src.config import check_model

        ok, note = check_model("anthropic", "gemini-3.8-flash")
        assert ok is False
        assert "does not look like an Anthropic model id" in note

    @pytest.mark.parametrize(
        ("provider", "model_id"),
        [
            ("gemini", "gemini-3.8-flash"),
            ("gemini", "gemini-3.5-flash-lite"),
            ("gemini", "gemma-4-31b-it"),
            ("anthropic", "claude-sonnet-5-5"),
            ("anthropic", "claude-opus-5"),
        ],
    )
    def test_current_model_ids_pass(self, provider, model_id):
        from src.config import check_model

        ok, note = check_model(provider, model_id)
        assert ok is True, note

    def test_the_doctor_explains_a_bad_model_id_but_does_not_block(self, monkeypatch):
        """Superseded behaviour: a bad id used to make the doctor say NOT READY
        and leave the user to edit .env. It now falls back to the provider
        default and explains why, so the user is unblocked either way."""
        import src.config as config

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("GEMINI_API_KEY", "a-key")
        monkeypatch.setenv("MODEL_ID", "gemini-1.5-pro")
        report = "\n".join(config.diagnose())
        assert "RESULT: READY" in report
        assert "MODEL_ID ignored" in report
        assert config.DEFAULT_MODELS["gemini"] in report

    def test_the_doctor_says_whether_the_model_was_chosen_or_defaulted(self, monkeypatch):
        import src.config as config

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.delenv("MODEL_ID", raising=False)
        assert "(provider default)" in "\n".join(config.diagnose())


class TestGeminiErrorHints:
    """A bare API error should come with the fix attached."""

    def test_a_model_not_found_error_says_to_clear_model_id(self):
        from src.llm import _gemini_error_hint

        hint = _gemini_error_hint(
            Exception("Error code: 404 - Model 'gemini-1.5-pro' not found."),
            "gemini-1.5-pro",
        )
        assert "MODEL_ID" in hint
        assert "aistudio.google.com" in hint

    def test_a_rejected_key_points_at_the_key_page(self):
        from src.llm import _gemini_error_hint

        hint = _gemini_error_hint(Exception("401 UNAUTHENTICATED: API key not valid"), "m")
        assert "GEMINI_API_KEY" in hint

    def test_a_permission_error_suggests_the_free_default_model(self):
        from src.llm import _gemini_error_hint

        hint = _gemini_error_hint(Exception("403 PERMISSION_DENIED"), "gemini-4-carbon")
        assert "free tier" in hint

    def test_an_unrecognised_error_adds_nothing(self):
        from src.llm import _gemini_error_hint

        assert _gemini_error_hint(Exception("something odd happened"), "m") == ""


class TestModelFallback:
    """An impossible model id falls back instead of 404-ing the user.

    A retired family or another provider's id is never an intentional choice -
    it is a stale .env or an old tutorial. Honouring it only produces a 404 the
    user then has to decode, so it is ignored and the reason is reported.
    """

    def test_a_retired_gemini_family_falls_back_to_the_default(self, monkeypatch):
        from src.config import DEFAULT_MODELS, Settings

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("MODEL_ID", "gemini-1.5-pro")
        settings = Settings.load()
        assert settings.model_id == DEFAULT_MODELS["gemini"]
        assert "retired" in settings.model_override_reason

    def test_a_claude_id_under_gemini_falls_back(self, monkeypatch):
        from src.config import DEFAULT_MODELS, Settings

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("MODEL_ID", "claude-sonnet-5-5")
        settings = Settings.load()
        assert settings.model_id == DEFAULT_MODELS["gemini"]
        assert "Anthropic model" in settings.model_override_reason

    def test_a_gemini_id_under_anthropic_falls_back(self, monkeypatch):
        from src.config import DEFAULT_MODELS, Settings

        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("MODEL_ID", "gemini-3.8-flash")
        settings = Settings.load()
        assert settings.model_id == DEFAULT_MODELS["anthropic"]
        assert "Gemini model" in settings.model_override_reason

    def test_an_unrecognised_model_id_is_still_honoured(self, monkeypatch):
        """New models ship constantly. Refusing an id just because this project
        has not heard of it would break the day Google releases anything."""
        from src.config import Settings

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("MODEL_ID", "gemini-5-plutonium-ultra")
        settings = Settings.load()
        assert settings.model_id == "gemini-5-plutonium-ultra"
        assert settings.model_override_reason == ""

    def test_a_valid_current_id_is_honoured_without_a_note(self, monkeypatch):
        from src.config import Settings

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("MODEL_ID", "gemini-3.5-flash-lite")
        settings = Settings.load()
        assert settings.model_id == "gemini-3.5-flash-lite"
        assert settings.model_override_reason == ""

    def test_the_doctor_still_says_ready_after_falling_back(self, monkeypatch):
        """The whole point: the user is unblocked without editing a file."""
        import src.config as config

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("GEMINI_API_KEY", "a-key")
        monkeypatch.setenv("MODEL_ID", "gemini-1.5-pro")
        report = "\n".join(config.diagnose())
        assert "RESULT: READY" in report
        assert "MODEL_ID ignored" in report
        assert "retired" in report

    def test_the_override_reason_appears_in_the_safe_config_summary(self, monkeypatch):
        from src.config import Settings

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("MODEL_ID", "gemini-1.5-pro")
        monkeypatch.setenv("GEMINI_API_KEY", "secret-value")
        described = Settings.load().describe()
        assert "model_note" in described
        assert "secret-value" not in str(described)


class TestDailyQuota:
    """A daily quota must not be retried.

    A failed request still counts against the allowance, so retrying four
    times spends four more of a budget that may only be twenty a day and will
    not reset for hours. This is the opposite of the right move for a
    per-minute limit, which is why the two are told apart.
    """

    DAILY = (
        "429 - Rate limit exceeded for model gemini-3.8-flash "
        "(limit: 20 requests per day on Free Tier). Please retry in 22h37m52s"
    )
    PER_MINUTE = "429 RESOURCE_EXHAUSTED: rate limit reached, please retry in 31s"

    def test_a_daily_quota_is_recognised(self):
        from src.llm import _gemini_is_daily_quota

        assert _gemini_is_daily_quota(Exception(self.DAILY))

    def test_an_hours_long_retry_delay_counts_as_daily(self):
        from src.llm import _gemini_is_daily_quota

        assert _gemini_is_daily_quota(Exception("429 please retry in 5h02m"))

    def test_a_per_minute_limit_is_not_treated_as_daily(self):
        from src.llm import _gemini_is_daily_quota

        assert not _gemini_is_daily_quota(Exception(self.PER_MINUTE))

    def test_a_daily_quota_is_never_retried(self):
        from src.llm import _gemini_is_retryable

        assert _gemini_is_retryable(Exception(self.DAILY)) is False

    def test_a_per_minute_limit_is_still_retried(self):
        from src.llm import _gemini_is_retryable

        assert _gemini_is_retryable(Exception(self.PER_MINUTE)) is True

    def test_the_advice_names_the_model_that_actually_failed(self):
        """Not whatever the settings happen to say now - they can differ, and
        naming the wrong model makes the advice nonsense."""
        from src.llm import _gemini_error_hint

        hint = _gemini_error_hint(Exception(self.DAILY), "gemini-3.8-flash")
        assert "gemini-3.8-flash" in hint
        assert "MODEL_ID=gemini-3.5-flash-lite" in hint
        assert "midnight Pacific" in hint

    def test_the_advice_does_not_suggest_switching_when_already_on_flash_lite(self):
        from src.llm import _gemini_error_hint

        hint = _gemini_error_hint(Exception(self.DAILY), "gemini-3.5-flash-lite")
        assert "MODEL_ID=gemini-3.5-flash-lite" not in hint
        assert "make_sample_output" in hint

    def test_a_daily_quota_fails_immediately_without_burning_retries(
        self, monkeypatch
    ):
        """End to end: one call attempted, not MAX_ATTEMPTS."""
        import json
        from dataclasses import replace

        from src import llm

        monkeypatch.setattr(
            llm, "SETTINGS", replace(llm.SETTINGS, provider="gemini", enable_cache=False)
        )
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

        calls = {"count": 0}

        class StubInteractions:
            def create(self, **_body):
                calls["count"] += 1
                raise type("E", (Exception,), {"code": 429})(TestDailyQuota.DAILY)

        class StubClient:
            def __init__(self, **_kw):
                self.interactions = StubInteractions()

        import sys
        import types as pytypes

        genai_module = pytypes.ModuleType("google.genai")
        genai_module.Client = StubClient  # type: ignore[attr-defined]
        google_module = sys.modules.get("google") or pytypes.ModuleType("google")
        monkeypatch.setitem(sys.modules, "google", google_module)
        monkeypatch.setattr(google_module, "genai", genai_module, raising=False)
        monkeypatch.setitem(sys.modules, "google.genai", genai_module)

        with pytest.raises(llm.LLMError) as exc:
            forced_tool_call(
                system="s", content="c", schema_model=Thing, tool_name="report_thing"
            )

        assert calls["count"] == 1, "a daily quota must not be retried"
        assert "DAILY quota" in str(exc.value)


class TestFreeTierDefault:
    def test_the_gemini_default_is_the_model_with_the_larger_daily_allowance(self):
        """Flash allows ~20 requests a day on the free tier, Flash-Lite ~500,
        and one analysis costs about five calls."""
        from src.config import DEFAULT_MODELS

        assert DEFAULT_MODELS["gemini"] == "gemini-3.5-flash-lite"

    def test_the_default_is_not_a_retired_family(self):
        from src.config import DEFAULT_MODELS, check_model

        for provider, model in DEFAULT_MODELS.items():
            ok, note = check_model(provider, model)
            assert ok, f"{provider} default is invalid: {note}"
