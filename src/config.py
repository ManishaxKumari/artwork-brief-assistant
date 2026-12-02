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

DEFAULT_MODEL = "claude-sonnet-5-5"


class MissingAPIKey(RuntimeError):
    """Raised with an actionable message instead of a bare KeyError."""


@dataclass(frozen=True)
class Settings:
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
        return cls(
            model_id=os.environ.get("MODEL_ID", DEFAULT_MODEL),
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
            "model_id": self.model_id,
            "temperature": self.temperature,
            "max_pages": self.max_pages,
            "max_image_px": self.max_image_px,
            "render_dpi": self.render_dpi,
            "cache": "on" if self.enable_cache else "off",
            "api_key": "set" if has_api_key() else "MISSING",
        }


def has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())


def require_api_key() -> str:
    """Return the key, or fail with an instruction the user can act on."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise MissingAPIKey(
            "ANTHROPIC_API_KEY is not set.\n"
            "  1. Copy .env.example to .env\n"
            "  2. Create a key at https://console.anthropic.com (set a low spend limit)\n"
            "  3. Put it in .env as ANTHROPIC_API_KEY=sk-ant-...\n"
            "Never paste the key into code, a prompt, or a commit."
        )
    return key


SETTINGS = Settings.load()
