"""Configuration, read from the environment only.

CLAUDE.md rule: "Read the API key from the environment only; never print or
commit secrets." Nothing in this project takes a key as a function argument,
and `Settings.describe()` deliberately reports only whether a key is present.
"""

from __future__ import annotations

import os
import sys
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
    # Flash-Lite, not Flash. On the free tier the daily allowance is per model,
    # and Flash-Lite's is 500 requests a day against Flash's 20 - and one run of
    # this pipeline costs about five calls (email, two artwork passes, impact,
    # conflicts). Flash gives roughly four runs a day; Flash-Lite gives a
    # hundred. Both read images and both honour response_format, which is all
    # this project needs.
    "gemini": "gemini-3.5-flash-lite",
}
DEFAULT_MODEL = DEFAULT_MODELS["anthropic"]

# Which environment variable holds each provider's key, and where to get one.
PROVIDER_KEYS = {
    "anthropic": ("ANTHROPIC_API_KEY", "https://console.anthropic.com"),
    "gemini": ("GEMINI_API_KEY", "https://aistudio.google.com/api-keys"),
}

PROVIDERS = tuple(PROVIDER_KEYS)

# Gemini families that have been retired. Calling one returns a 404 that names
# no cause, so it is worth catching before the request is ever sent.
_RETIRED_GEMINI_PREFIXES = ("gemini-1.", "gemini-2.")

# The SDK each provider needs: import name -> pip package. Neither is a hard
# dependency of the other, so a Claude-only install must still work and vice
# versa - which means "is it installed?" is a real question the doctor must ask.
PROVIDER_SDKS = {
    "anthropic": ("anthropic", "anthropic"),
    "gemini": ("google.genai", "google-genai"),
}


def _resolve_model(provider: str, requested: str) -> tuple[str, str]:
    """Decide which model to use, ignoring an id that cannot possibly work.

    A retired model family, or an id belonging to the other provider, is never
    an intentional choice - it is a stale .env or a copy-paste from an old
    tutorial, and honouring it only produces a 404 the user has to decode. So
    those fall back to the provider's default, and the reason is reported
    everywhere the model is shown.

    An id that is merely UNRECOGNISED is honoured as written: new models appear
    constantly, and refusing to pass one through would break the project every
    time Google ships something.
    """
    default = DEFAULT_MODELS[provider]
    if not requested:
        return default, ""

    model = requested.lower()

    if provider == "gemini":
        if model.startswith("claude"):
            return default, (
                f"MODEL_ID={requested!r} is an Anthropic model but LLM_PROVIDER=gemini, "
                f"so {default!r} is being used instead."
            )
        if model.startswith(_RETIRED_GEMINI_PREFIXES):
            return default, (
                f"MODEL_ID={requested!r} is a retired Gemini family that no longer "
                f"exists, so {default!r} is being used instead."
            )

    if provider == "anthropic" and model.startswith("gemini"):
        return default, (
            f"MODEL_ID={requested!r} is a Gemini model but LLM_PROVIDER=anthropic, "
            f"so {default!r} is being used instead."
        )

    return requested, ""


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
    # Defaulted, so it must come last in the field order.
    model_override_reason: str = ""

    @classmethod
    def load(cls) -> "Settings":
        provider = os.environ.get("LLM_PROVIDER", "anthropic").strip().lower()
        if provider not in PROVIDER_KEYS:
            raise UnknownProvider(
                f"LLM_PROVIDER={provider!r} is not supported. "
                f"Use one of: {', '.join(PROVIDERS)}."
            )
        # An explicit MODEL_ID wins; otherwise take the provider's default.
        model_id, override_reason = _resolve_model(
            provider, os.environ.get("MODEL_ID", "").strip()
        )
        return cls(
            provider=provider,
            model_id=model_id,
            model_override_reason=override_reason,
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
            **(
                {"model_note": self.model_override_reason}
                if self.model_override_reason
                else {}
            ),
            "temperature": self.temperature,
            "max_pages": self.max_pages,
            "max_image_px": self.max_image_px,
            "render_dpi": self.render_dpi,
            "cache": "on" if self.enable_cache else "off",
            "api_key": "set" if has_api_key() else "MISSING",
        }


def check_model(provider: str, model_id: str) -> tuple[bool, str]:
    """Does this model id plausibly belong to this provider, and still exist?

    Cannot confirm a model is available to a given key - only the API knows
    that - but it catches the two mistakes that produce a baffling 404:
    a model id from the other provider, and a retired Gemini family.
    """
    model = model_id.strip().lower()

    if provider == "gemini":
        if model.startswith("claude"):
            return False, (
                f"'{model_id}' is an Anthropic model, but LLM_PROVIDER=gemini. "
                f"Clear MODEL_ID in .env to use {DEFAULT_MODELS['gemini']}."
            )
        if model.startswith(_RETIRED_GEMINI_PREFIXES):
            return False, (
                f"'{model_id}' is a retired Gemini family and will return 404. "
                f"Clear MODEL_ID in .env to use {DEFAULT_MODELS['gemini']}."
            )
        if not model.startswith(("gemini-", "gemma-")):
            return False, (
                f"'{model_id}' does not look like a Gemini model id. "
                f"Clear MODEL_ID in .env to use {DEFAULT_MODELS['gemini']}."
            )

    if provider == "anthropic" and not model.startswith("claude"):
        return False, (
            f"'{model_id}' does not look like an Anthropic model id. "
            f"Clear MODEL_ID in .env to use {DEFAULT_MODELS['anthropic']}."
        )

    return True, ""


def check_sdk(provider: str | None = None) -> tuple[bool, str]:
    """Really import the provider's SDK and report what happened.

    An actual import is the only definitive test. `find_spec` can disagree with
    it, and the Gemini SDK in particular lives under the shared `google`
    namespace package, where an import can fail even though pip reports the
    package as installed.

    Returns (ok, detail). `detail` is a diagnosis, not just the raw error.
    """
    import importlib
    from importlib.metadata import PackageNotFoundError, version

    provider = provider or SETTINGS.provider
    module_name, package = PROVIDER_SDKS[provider]

    # Is it installed as far as pip is concerned, in THIS interpreter?
    try:
        installed_version = version(package)
    except PackageNotFoundError:
        installed_version = ""

    try:
        importlib.import_module(module_name)
        return True, f"{package} {installed_version or '(version unknown)'}"
    except ImportError as exc:
        message = str(exc)

        if not installed_version:
            return False, (
                f"{package} is not installed in this interpreter "
                f"({sys.executable}).\n"
                f"                     Install it with:  "
                f'"{sys.executable}" -m pip install {package}'
            )

        # Installed per pip, but the import still fails. For the Gemini SDK
        # that nearly always means the shared `google` namespace is broken:
        # another google-* package, or a stray google/ folder, is shadowing it.
        if module_name.startswith("google."):
            return False, (
                f"{package} {installed_version} is installed, but "
                f"'{module_name}' cannot be imported:\n"
                f"                     {message}\n"
                f"                     The shared 'google' namespace is being "
                f"shadowed. Usual fixes, in order:\n"
                f'                       1. "{sys.executable}" -m pip uninstall -y google\n'
                f'                       2. "{sys.executable}" -m pip install '
                f"--force-reinstall --no-cache-dir {package}\n"
                f"                       3. delete any 'google' folder sitting in the "
                f"project directory"
            )

        return False, f"{package} {installed_version} is installed but fails to import: {message}"


def sdk_is_installed(provider: str | None = None) -> bool:
    """True when the provider's SDK imports cleanly."""
    ok, _detail = check_sdk(provider)
    return ok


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
    in_venv = sys.prefix != sys.base_prefix
    lines: list[str] = [
        "Artwork Brief Assistant - configuration check",
        "",
        f"  python           : {sys.executable}",
        f"  virtualenv       : {'yes' if in_venv else 'NO - packages went somewhere else'}",
    ]
    if not in_venv:
        lines.append(
            "                     Activate it first, or run commands as "
            ".venv\\Scripts\\python.exe -m ..."
        )
    lines.append("")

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
    explicit_model = bool(os.environ.get("MODEL_ID", "").strip())
    if settings.model_override_reason:
        label = "  (MODEL_ID ignored - see note)"
    elif explicit_model:
        label = "  (set by MODEL_ID)"
    else:
        label = "  (provider default)"
    lines.append(f"  model            : {settings.model_id}{label}")
    if settings.model_override_reason:
        lines.append(f"                     NOTE: {settings.model_override_reason}")
        lines.append("                     Remove the MODEL_ID line from .env to silence this.")
    model_ok, model_note = check_model(settings.provider, settings.model_id)
    if not model_ok:
        lines.append(f"                     PROBLEM: {model_note}")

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

    # 4. Is the provider's SDK actually importable HERE?
    module_name, package = PROVIDER_SDKS[settings.provider]
    sdk_present, sdk_detail = check_sdk(settings.provider)
    lines.append(f"  {package + ' SDK':<17}: {'OK - ' + sdk_detail if sdk_present else 'BROKEN'}")
    if not sdk_present:
        lines.append(f"                     {sdk_detail}")

    # 5. The verdict goes LAST, and nothing is printed after it.
    # In a short terminal the top of the output scrolls away, so the one line
    # the user most needs must be the one that survives.
    lines.append("")
    lines.append("  No API key is needed for:  python -m pytest")
    lines.append("                             python -m tools.make_sample_output")
    lines.append("")
    lines.append("  " + "-" * 60)
    if key_present and sdk_present and not model_ok:
        lines.append(f"  RESULT: NOT READY - the model id is wrong.")
        lines.append("")
        lines.append(f"  {model_note}")
        lines.append("")
        lines.append("  Either remove the MODEL_ID line from .env entirely, or set it to a")
        lines.append("  current model id copied from https://aistudio.google.com")
    elif key_present and sdk_present:
        lines.append(
            f"  RESULT: READY. Calls will go to {settings.provider} ({settings.model_id})."
        )
        lines.append(
            f"  Start the app with:  .venv\\Scripts\\python.exe -m streamlit run app.py"
        )
    elif not sdk_present:
        lines.append(f"  RESULT: NOT READY - the {package} SDK cannot be imported.")
        lines.append("")
        lines.append("  " + sdk_detail.replace("\n                     ", "\n  "))
        lines.append("")
        lines.append(
            "  Always install and run with the SAME interpreter. On Windows that means:"
        )
        lines.append("      .venv\\Scripts\\python.exe -m pip install -r requirements.txt")
        lines.append("      .venv\\Scripts\\python.exe -m streamlit run app.py")
        if not key_present:
            lines.append("")
            lines.append(f"  Also: {env_var} is not set - see below.")
            lines.append("  To fix, put these two lines in .env (in the repo root):")
            lines.append(f"      LLM_PROVIDER={settings.provider}")
            lines.append(f"      {env_var}=<your key>")
    else:
        lines.append(f"  RESULT: NOT READY - {env_var} is missing.")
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

    return lines


def _main() -> int:
    report = diagnose()
    print("\n".join(report))
    print(
        "\n  (Short terminal? Save the whole report with:  "
        "python -m src.config > check.txt)"
    )
    return 0 if any(line.startswith("  RESULT: READY.") for line in report) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
