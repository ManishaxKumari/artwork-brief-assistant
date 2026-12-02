"""The one API seam: schema preparation, tool extraction, retries, caching.

Everything in the project depends on this module, and a mistake here would be
invisible until it hit the API, so it is tested directly with a stub client.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from src import llm
from src.config import MissingAPIKey, require_api_key
from src.llm import LLMError, _extract_tool_input, flatten_schema, forced_tool_call
from src.models import Brief, ChangeList, Inventory, QuestionList


def _sdk_error(error_class, message: str, status: int):
    """Construct a real SDK exception.

    The SDK's error classes need an httpx Response, and which httpx package the
    SDK bundles has changed between versions (`httpx` vs `httpx2`), so take the
    one the installed SDK is actually using.
    """
    try:  # newer SDKs
        import httpx2 as httpx_mod  # type: ignore
    except ImportError:  # older SDKs
        import httpx as httpx_mod  # type: ignore

    request = httpx_mod.Request("POST", "https://api.anthropic.com/v1/messages")
    return error_class(
        message, response=httpx_mod.Response(status, request=request), body=None
    )


class Inner(BaseModel):
    name: str
    count: int = 0


class Outer(BaseModel):
    items: list[Inner]
    note: str = ""


class TestFlattenSchema:
    def test_refs_are_inlined(self):
        schema = flatten_schema(Outer)
        assert "$defs" not in schema
        assert "$ref" not in str(schema)

    def test_nested_properties_survive_inlining(self):
        schema = flatten_schema(Outer)
        item_schema = schema["properties"]["items"]["items"]
        assert item_schema["properties"]["name"]["type"] == "string"
        assert "name" in item_schema["required"]

    def test_top_level_is_an_object(self):
        assert flatten_schema(Outer)["type"] == "object"

    @pytest.mark.parametrize("model", [ChangeList, Inventory, QuestionList, Brief])
    def test_every_real_stage_schema_flattens(self, model):
        """A schema the API would reject is a bug we want to see in CI, not live."""
        schema = flatten_schema(model)
        assert "$ref" not in str(schema)
        assert schema["type"] == "object"
        assert schema["properties"]


class TestExtractToolInput:
    def test_the_tool_use_block_is_found(self):
        response = SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="thinking"),
                SimpleNamespace(type="tool_use", name="report_changes", input={"changes": []}),
            ],
            stop_reason="tool_use",
        )
        assert _extract_tool_input(response, "report_changes") == {"changes": []}

    def test_a_reply_without_the_tool_call_raises(self):
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="I'd rather chat")],
            stop_reason="end_turn",
        )
        with pytest.raises(LLMError, match="without calling the forced tool"):
            _extract_tool_input(response, "report_changes")

    def test_a_different_tool_name_raises(self):
        response = SimpleNamespace(
            content=[SimpleNamespace(type="tool_use", name="something_else", input={})],
            stop_reason="tool_use",
        )
        with pytest.raises(LLMError):
            _extract_tool_input(response, "report_changes")


class TestApiKeyHandling:
    def test_missing_key_raises_an_actionable_message(self):
        with pytest.raises(MissingAPIKey) as exc:
            require_api_key()
        message = str(exc.value)
        assert ".env" in message
        assert "console.anthropic.com" in message

    def test_the_key_is_never_included_in_the_config_summary(self, monkeypatch):
        from src.config import Settings

        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-value")
        described = Settings.load().describe()
        assert described["api_key"] == "set"
        assert "secret" not in str(described)


class TestForcedToolCall:
    @pytest.fixture(autouse=True)
    def no_cache(self, monkeypatch):
        """Isolate each test from the on-disk cache.

        Settings is a frozen dataclass, so swap the whole object rather than
        mutate it.
        """
        monkeypatch.setattr(llm, "SETTINGS", replace(llm.SETTINGS, enable_cache=False))

    def _stub_client(self, monkeypatch, responses: list):
        """Install a stub Anthropic client that returns/raises from `responses`."""
        calls = {"count": 0}

        class StubMessages:
            def create(self, **kwargs):
                index = min(calls["count"], len(responses) - 1)
                calls["count"] += 1
                outcome = responses[index]
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

        class StubClient:
            def __init__(self, **_kw):
                self.messages = StubMessages()

        import anthropic

        monkeypatch.setattr(anthropic, "Anthropic", StubClient)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.setattr(llm.time, "sleep", lambda _s: None)  # no real waiting
        return calls

    def _ok(self, payload: dict):
        return SimpleNamespace(
            content=[SimpleNamespace(type="tool_use", name="report_thing", input=payload)],
            stop_reason="tool_use",
        )

    def test_a_valid_reply_is_parsed_into_the_model(self, monkeypatch):
        self._stub_client(monkeypatch, [self._ok({"items": [{"name": "a", "count": 1}]})])
        result = forced_tool_call(
            system="s", content="c", schema_model=Outer, tool_name="report_thing"
        )
        assert isinstance(result, Outer)
        assert result.items[0].name == "a"

    def test_a_transient_error_is_retried_then_succeeds(self, monkeypatch):
        import anthropic

        overloaded = _sdk_error(anthropic.InternalServerError, "overloaded", 500)
        calls = self._stub_client(
            monkeypatch, [overloaded, self._ok({"items": [{"name": "b"}]})]
        )
        result = forced_tool_call(
            system="s", content="c", schema_model=Outer, tool_name="report_thing"
        )
        assert result.items[0].name == "b"
        assert calls["count"] == 2

    def test_persistent_failure_gives_up_with_a_clear_error(self, monkeypatch):
        import anthropic

        overloaded = _sdk_error(anthropic.InternalServerError, "overloaded", 500)
        calls = self._stub_client(monkeypatch, [overloaded])
        with pytest.raises(LLMError, match="did not respond after"):
            forced_tool_call(
                system="s", content="c", schema_model=Outer, tool_name="report_thing"
            )
        assert calls["count"] == llm.MAX_ATTEMPTS

    def test_a_bad_request_is_not_retried(self, monkeypatch):
        import anthropic

        bad = _sdk_error(anthropic.BadRequestError, "image too large", 400)
        calls = self._stub_client(monkeypatch, [bad])
        with pytest.raises(LLMError, match="rejected by the API"):
            forced_tool_call(
                system="s", content="c", schema_model=Outer, tool_name="report_thing"
            )
        assert calls["count"] == 1  # no point retrying a malformed request

    def test_output_that_does_not_match_the_schema_raises(self, monkeypatch):
        self._stub_client(monkeypatch, [self._ok({"items": "not a list"})])
        with pytest.raises(LLMError, match="does not match"):
            forced_tool_call(
                system="s", content="c", schema_model=Outer, tool_name="report_thing"
            )

    def test_a_string_content_is_wrapped_as_a_text_block(self, monkeypatch):
        """Image stages pass a block list; the simple stages pass a string."""
        captured = {}

        class StubMessages:
            def create(self, **kwargs):
                captured.update(kwargs)
                return SimpleNamespace(
                    content=[
                        SimpleNamespace(type="tool_use", name="report_thing", input={"items": []})
                    ],
                    stop_reason="tool_use",
                )

        class StubClient:
            def __init__(self, **_kw):
                self.messages = StubMessages()

        import anthropic

        monkeypatch.setattr(anthropic, "Anthropic", StubClient)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

        forced_tool_call(
            system="s", content="hello", schema_model=Outer, tool_name="report_thing"
        )
        assert captured["messages"][0]["content"] == [{"type": "text", "text": "hello"}]
        assert captured["tool_choice"] == {"type": "tool", "name": "report_thing"}
        assert captured["temperature"] == 0


class TestCache:
    def test_an_identical_request_is_served_from_the_cache(self, monkeypatch, tmp_path):
        """Guide E4: cache during development so re-running a stage is free."""
        monkeypatch.setattr(
            llm, "SETTINGS", replace(llm.SETTINGS, enable_cache=True, cache_dir=tmp_path)
        )

        calls = {"count": 0}

        class StubMessages:
            def create(self, **kwargs):
                calls["count"] += 1
                return SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            type="tool_use", name="report_thing",
                            input={"items": [{"name": "cached"}]},
                        )
                    ],
                    stop_reason="tool_use",
                )

        class StubClient:
            def __init__(self, **_kw):
                self.messages = StubMessages()

        import anthropic

        monkeypatch.setattr(anthropic, "Anthropic", StubClient)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

        for _ in range(3):
            result = forced_tool_call(
                system="s", content="c", schema_model=Outer, tool_name="report_thing"
            )
            assert result.items[0].name == "cached"

        assert calls["count"] == 1, "the API should have been called only once"
