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
_ENV_PATH = _REPO_ROOT / ".env"
# encoding="utf-8-sig" strips a byte-order mark. Windows editors and
# PowerShell's `Set-Content -Encoding utf8` write one, and it would otherwise
# turn the first line into "\ufeffLLM_PROVIDER", which is then silently
# ignored - producing exactly the same symptom as a missing file.
load_dotenv(_ENV_PATH, override=False, encoding="utf-8-sig")

# Names people end up with instead of ".env". Notepad silently appends .txt,
# and "copy .env.example .env" is easy to skip. Checked by the doctor below.
_NEAR_MISS_NAMES = (".env.txt", ".env.env", "env", "env.txt", ".ENV", ".env.local")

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

# The SDK each provider needs: import name -> pip package. Neither is a hard
# dependency of the other, so a Claude-only install must still work and vice
# versa - which means "is it installed?" is a real question the doctor must ask.
PROVIDER_SDKS = {
    "anthropic": ("anthropic", "anthropic"),
    "gemini": ("google.genai", "google-genai"),
}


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


def sdk_is_installed(provider: str | None = None) -> bool:
    """Is the provider's SDK importable in this interpreter?

    Checked separately from the API key, because the two fail for completely
    different reasons and need different fixes: one is a missing pip package,
    the other a missing .env line.
    """
    import importlib.util

    provider = provider or SETTINGS.provider
    module_name, _package = PROVIDER_SDKS[provider]
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def sdk_install_hint(provider: str | None = None) -> str:
    """The exact command to install the missing SDK."""
    provider = provider or SETTINGS.provider
    _module_name, package = PROVIDER_SDKS[provider]
    return f"pip install {package}"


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


# --------------------------------------------------------------------------
# Doctor:  python -m src.config
# --------------------------------------------------------------------------
#
# Diagnoses the single most common setup problem - the app runs as the wrong
# provider, or cannot see the key - and says exactly what to do about it.
# Never prints a key value, only whether one is present.


def diagnose() -> list[str]:
    """Human-readable report on the current configuration."""
    lines: list[str] = ["Artwork Brief Assistant - configuration check", ""]

    # 1. Is there a .env file at all?
    if _ENV_PATH.exists():
        lines.append(f"  .env file        : found at {_ENV_PATH}")
        # Report which settings the file defines - names only, never values.
        # This catches the commonest case: a .env copied from an older
        # .env.example that predates the provider switch, so LLM_PROVIDER is
        # simply absent and the paid provider is used by default.
        try:
            text = _ENV_PATH.read_text(encoding="utf-8-sig")
            defined = [
                line.split("=", 1)[0].strip()
                for line in text.splitlines()
                if "=" in line and not line.lstrip().startswith("#")
            ]
            filled = [
                line.split("=", 1)[0].strip()
                for line in text.splitlines()
                if "=" in line
                and not line.lstrip().startswith("#")
                and line.split("=", 1)[1].strip()
            ]
            lines.append(f"  .env defines     : {', '.join(defined) or '(nothing)'}")
            empty = [name for name in defined if name not in filled]
            if empty:
                lines.append(f"  .env left blank  : {', '.join(empty)}")
            if "LLM_PROVIDER" not in defined:
                lines.append(
                    "                     LLM_PROVIDER is absent - add "
                    "'LLM_PROVIDER=gemini' for the free tier"
                )
        except OSError as exc:
            lines.append(f"  .env file        : could not be read ({exc})")
    else:
        lines.append(f"  .env file        : NOT FOUND (expected at {_ENV_PATH})")
        found_near_miss = [
            name for name in _NEAR_MISS_NAMES if (_REPO_ROOT / name).exists()
        ]
        if found_near_miss:
            lines.append(
                f"                     but these look like a misnamed .env: "
                f"{', '.join(found_near_miss)}"
            )
            lines.append(
                "                     Windows hides extensions and Notepad adds .txt - "
                "rename it to exactly .env"
            )

    # 2. Which provider is active, and was it chosen or defaulted?
    chosen = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if chosen:
        lines.append(f"  LLM_PROVIDER     : {chosen}")
    else:
        lines.append(
            "  LLM_PROVIDER     : not set, so defaulting to 'anthropic' (the PAID one)"
        )

    try:
        settings = Settings.load()
    except UnknownProvider as exc:
        lines += ["", f"  PROBLEM: {exc}"]
        return lines

    lines.append(f"  provider in use  : {settings.provider}")
    lines.append(f"  model            : {settings.model_id}")

    # 3. Is that provider's key present?
    env_var, console_url = PROVIDER_KEYS[settings.provider]
    key_present = has_api_key(settings.provider)
    lines.append(f"  {env_var:<17}: {'set' if key_present else 'NOT SET'}")

    # Mention a key for the other provider, which is a common mix-up.
    for provider, (other_var, _) in PROVIDER_KEYS.items():
        if provider != settings.provider and os.environ.get(other_var, "").strip():
            lines.append(
                f"  note             : {other_var} is set, but LLM_PROVIDER="
                f"{settings.provider}, so it is not being used"
            )

    # 4. Is the provider's SDK actually installed?
    module_name, package = PROVIDER_SDKS[settings.provider]
    sdk_present = sdk_is_installed(settings.provider)
    lines.append(
        f"  {package + ' SDK':<17}: {'installed' if sdk_present else 'NOT INSTALLED'}"
    )

    # 5. The verdict. Both the key and the SDK are required.
    lines.append("")
    if key_present and sdk_present:
        lines.append(f"  READY. Calls will go to {settings.provider} ({settings.model_id}).")
    elif not sdk_present:
        lines.append(f"  NOT READY: the {package} package is not installed.")
        lines.append("")
        lines.append("  Install it with:")
        lines.append(f"      pip install -r requirements.txt     (installs everything)")
        lines.append(f"      pip install {package}{'':<10}  (just this one)")
        lines.append("")
        lines.append(
            "  If you installed requirements before switching provider, the SDK was "
            "not\n  in requirements.txt yet - re-run the first command."
        )
        if not key_present:
            lines.append("")
            lines.append(f"  Also: {env_var} is not set - see below.")
            lines.append("  To fix, put these two lines in .env (in the repo root):")
            lines.append(f"      LLM_PROVIDER={settings.provider}")
            lines.append(f"      {env_var}=<your key>")
    else:
        lines.append(f"  NOT READY: {env_var} is missing.")
        lines.append("")
        lines.append("  To fix, put these two lines in .env (in the repo root):")
        if settings.provider == "gemini":
            lines.append("      LLM_PROVIDER=gemini")
            lines.append("      GEMINI_API_KEY=<your key>")
        else:
            lines.append("      LLM_PROVIDER=anthropic")
            lines.append("      ANTHROPIC_API_KEY=<your key>")
        lines.append(f"  Get a key at {console_url}")
        lines.append("")
        lines.append(
            "  Then RESTART Streamlit. Settings are read once at startup, so editing "
            ".env\n  while it is running changes nothing."
        )

    lines.append("")
    lines.append("  No API key is needed for:  python -m pytest")
    lines.append("                             python -m tools.make_sample_output")
    return lines


def _main() -> int:
    report = diagnose()
    print("\n".join(report))
    return 0 if any("READY." in line and "NOT READY" not in line for line in report) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
