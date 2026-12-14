"""The privacy gateway: the one choke point between your machine and a model.

Everything Orca sends to a remote provider passes through `outbound()`, and
everything the model sends back that touches your machine passes through
`inbound()`:

* **Local-only files** (`.env`, keys, credentials, anything in `.orcaignore`)
  are never sent. For an env file the model gets variable *names* only.
* **Known secrets** — values from env files and from secret-named
  environment variables — are masked wherever they appear, even inside
  files that aren't secret files themselves.
* Everything else is run through the privacy shield (regex plus the local
  classifier) and swapped for stable placeholders like `<API_KEY_1>`.
* Placeholders in the model's tool inputs are restored before anything
  runs locally, so edits land with the real values — and the model never
  saw them.
"""

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orca.privacy import PrivacyShield
from orca.privacy.detectors import Span, SpanCategory
from orca.privacy.vault import MaskResult

# Files that never leave the machine, unless they're clearly templates.
DEFAULT_LOCAL_ONLY = (
    ".env", ".env.*", "*.env",
    "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore",
    "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*",
    ".ssh/", ".aws/", ".gnupg/",
    "credentials", "credentials.*", "secrets.*", "secret.*",
    "*.tfstate", "*.tfstate.*",
    ".netrc", ".npmrc", ".pypirc", ".git-credentials",
)
_TEMPLATE_SUFFIXES = (".example", ".sample", ".template", ".dist")

_SECRET_ENV_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.IGNORECASE)
_ENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*(.*?)\s*$")
_SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".tox", ".mypy_cache"}
_MIN_SECRET_LEN = 6
_TRIVIAL_VALUES = {"true", "false", "none", "null", "yes", "no", "changeme"}


@dataclass
class GatewayStats:
    """What this gateway did in the current task, for the privacy footer."""

    masked: int = 0
    withheld: set[str] = field(default_factory=set)

    @property
    def withheld_files(self) -> int:
        return len(self.withheld)

    def reset(self) -> None:
        self.masked = 0
        self.withheld = set()


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def parse_env_file(text: str) -> list[tuple[str, str]]:
    pairs = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = _ENV_LINE.match(line)
        if m:
            pairs.append((m.group(1), _unquote(m.group(2))))
    return pairs


class PrivacyGateway:
    def __init__(self, root: Path, shield: PrivacyShield, extra_local_only: list[str] | None = None) -> None:
        self.root = root.resolve()
        self.shield = shield
        self.stats = GatewayStats()
        self._patterns = list(DEFAULT_LOCAL_ONLY) + list(extra_local_only or []) + self._read_orcaignore()
        self._known: set[str] = set()
        self._known_re: re.Pattern[str] | None = None
        self._discover_secrets()

    # --- what is local-only ---------------------------------------------

    def _read_orcaignore(self) -> list[str]:
        path = self.root / ".orcaignore"
        if not path.is_file():
            return []
        lines = []
        for line in path.read_text(errors="replace").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                lines.append(line)
        return lines

    def is_local_only(self, path: str | Path) -> bool:
        p = Path(path)
        try:
            rel = p.resolve().relative_to(self.root) if p.is_absolute() else Path(os.path.normpath(p))
        except ValueError:
            rel = p
        name = rel.name
        if name.endswith(_TEMPLATE_SUFFIXES):
            return False
        parts = rel.parts
        posix = rel.as_posix()
        for pat in self._patterns:
            pat = pat.strip()
            if pat.endswith("/"):
                if pat.rstrip("/") in parts[:-1] or pat.rstrip("/") == name:
                    return True
            elif "/" in pat:
                if fnmatch.fnmatch(posix, pat.lstrip("/")):
                    return True
            elif fnmatch.fnmatch(name, pat):
                return True
        return False

    def local_only_files(self, limit: int = 100) -> list[str]:
        """Local-only files present in the project, for `/privacy`."""
        found: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
            for fn in filenames:
                full = Path(dirpath) / fn
                if self.is_local_only(full):
                    found.append(str(full.relative_to(self.root)))
                    if len(found) >= limit:
                        return found
        return sorted(found)

    # --- known secrets ---------------------------------------------------

    def _add_known(self, value: str) -> None:
        v = value.strip()
        if len(v) >= _MIN_SECRET_LEN and v.lower() not in _TRIVIAL_VALUES:
            self._known.add(v)
            self._known_re = None

    def add_secrets_from_env_file(self, text: str) -> None:
        for name, value in parse_env_file(text):
            self._add_known(value)

    def _discover_secrets(self) -> None:
        for name, value in os.environ.items():
            if _SECRET_ENV_NAME.search(name):
                self._add_known(value)
        depth0 = len(self.root.parts)
        scanned = 0
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
            if len(Path(dirpath).parts) - depth0 >= 4:
                dirnames[:] = []
            for fn in filenames:
                full = Path(dirpath) / fn
                if fn.startswith(".env") and self.is_local_only(full):
                    try:
                        self.add_secrets_from_env_file(full.read_text(errors="replace"))
                    except OSError:
                        pass
                    scanned += 1
            if scanned >= 200:
                break

    def _known_spans(self, text: str) -> list[Span]:
        if not self._known:
            return []
        if self._known_re is None:
            ordered = sorted(self._known, key=len, reverse=True)
            self._known_re = re.compile("|".join(re.escape(v) for v in ordered))
        return [
            Span(m.start(), m.end(), m.group(0), SpanCategory.ENV_SECRET, "known_secret")
            for m in self._known_re.finditer(text)
        ]

    # --- the choke point -------------------------------------------------

    def outbound(self, text: str, *, narrative: bool = False) -> MaskResult:
        """Mask `text` before it goes to a remote model. `narrative=True` is for
        prose the user typed, which also gets the on-device name/address check."""
        known = self._known_spans(text)
        detected = [s for s in self.shield.detect(text, narrative=narrative) if not any(s.overlaps(k) for k in known)]
        result = self.shield.vault.mask(text, sorted(known + detected, key=lambda s: s.start))
        self.stats.masked += result.count
        return result

    def env_names_only(self, text: str) -> str:
        """An env file as the model sees it: names yes, values never."""
        self.add_secrets_from_env_file(text)
        lines = [f"{name}=<value withheld, stays on your machine>" for name, _ in parse_env_file(text)]
        return "\n".join(lines) if lines else "(no variables)"

    def inbound(self, value: Any) -> Any:
        """Restore placeholders in a model-produced value (text, or a
        tool-input dict/list) so local execution uses the real values."""
        if isinstance(value, str):
            return self.shield.restore(value)
        if isinstance(value, dict):
            return {k: self.inbound(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.inbound(v) for v in value]
        return value

    def note_withheld(self, path: str | Path) -> None:
        self.stats.withheld.add(str(path))
