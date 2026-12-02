"""Configuration, read from the environment only.

CLAUDE.md rule: "Read the API key from the environment only; never print or
commit secrets." Nothing in this project takes a key as a function argument,
and `Settings.describe()` deliberately reports only whether a key is present.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the repo root if present. Real environment variables win.
_REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_REPO_ROOT / ".env", override=False)

# One default model per provider, so switching provider does not leave a
# Claude model id pointed at Gemini (or the reverse).
DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "gemini": "gemini-3.8-flash",
}
DEFAULT_MODEL = DEFAULT_MODELS["anthropic"]

# Which environment variable holds each provider's key, and where to get one.
PROVIDER_KEYS = {
    "anthropic": ("ANTHROPIC_API_KEY", "https://console.anthropic.com"),
    "gemini": ("GEMINI_API_KEY", "https://aistudio.google.com/api-keys"),
}

PROVIDERS = tuple(PROVIDER_KEYS)


class MissingAPIKey(RuntimeError):
    """Raised with an actionable message instead of a bare KeyError."""


class UnknownProvider(ValueError):
    """LLM_PROVIDER is set to something this project does not implement."""


@dataclass(frozen=True)
class Settings:
    provider: str
    model_id: str
    temperature: float
    max_pages: int
    max_image_px: int
    render_dpi: int
    enable_cache: bool
    cache_dir: Path
    repo_root: Path

    @classmethod
    def load(cls) -> "Settings":
        provider = os.environ.get("LLM_PROVIDER", "anthropic").strip().lower()
        if provider not in PROVIDER_KEYS:
            raise UnknownProvider(
                f"LLM_PROVIDER={provider!r} is not supported. "
                f"Use one of: {', '.join(PROVIDERS)}."
            )
        # An explicit MODEL_ID wins; otherwise take the provider's default.
        model_id = os.environ.get("MODEL_ID", "").strip() or DEFAULT_MODELS[provider]
        return cls(
            provider=provider,
            model_id=model_id,
            temperature=float(os.environ.get("TEMPERATURE", "0")),
            max_pages=int(os.environ.get("MAX_PAGES", "8")),
            max_image_px=int(os.environ.get("MAX_IMAGE_PX", "2000")),
            render_dpi=int(os.environ.get("RENDER_DPI", "200")),
            enable_cache=os.environ.get("ENABLE_CACHE", "1") == "1",
            cache_dir=_REPO_ROOT / os.environ.get("CACHE_DIR", ".cache"),
            repo_root=_REPO_ROOT,
        )

    def describe(self) -> dict[str, object]:
        """Safe to print or show in the UI - never includes the key itself."""
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "temperature": self.temperature,
            "max_pages": self.max_pages,
            "max_image_px": self.max_image_px,
            "render_dpi": self.render_dpi,
            "cache": "on" if self.enable_cache else "off",
            "api_key": "set" if has_api_key() else "MISSING",
        }


def has_api_key(provider: str | None = None) -> bool:
    """Is the active provider's key present? Never returns the key itself."""
    provider = provider or SETTINGS.provider
    env_var, _ = PROVIDER_KEYS[provider]
    return bool(os.environ.get(env_var, "").strip())


def require_api_key(provider: str | None = None) -> str:
    """Return the key, or fail with an instruction the user can act on."""
    provider = provider or SETTINGS.provider
    env_var, console_url = PROVIDER_KEYS[provider]
    key = os.environ.get(env_var, "").strip()
    if not key:
        raise MissingAPIKey(
            f"{env_var} is not set.\n"
            f"  1. Copy .env.example to .env\n"
            f"  2. Create a key at {console_url}\n"
            f"  3. Put it in .env as {env_var}=...\n"
            f"Currently LLM_PROVIDER={provider}. "
            f"Never paste the key into code, a prompt, or a commit."
        )
    return key


SETTINGS = Settings.load()
