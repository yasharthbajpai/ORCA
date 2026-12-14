"""The Orca 'abyss' palette, defined once as a Rich Theme.

Every panel and widget pulls colors from these named styles rather than
inline hex codes, so the whole UI can be re-themed (or degraded for
non-color terminals) from one place.
"""

from __future__ import annotations

import os
from enum import Enum

from rich.console import Console
from rich.theme import Theme

# --- Palette -----------------------------------------------------------

BACKDROP = "#0a1929"
PANEL_BORDER = "#1c3a52"
PRIMARY_CYAN = "#4db8e8"
BRIGHT_CYAN = "#7fd8f7"
FOAM_WHITE = "#e8f4f8"
READY_GREEN = "#4ade80"
SHIELD_TEAL = "#2dd4bf"
WARN_AMBER = "#fbbf24"
DANGER_CORAL = "#f87171"
MUTED = "#5a7a8c"

ABYSS_THEME = Theme(
    {
        "orca.backdrop": f"on {BACKDROP}",
        "orca.border": PANEL_BORDER,
        "orca.primary": PRIMARY_CYAN,
        "orca.heading": f"bold {BRIGHT_CYAN}",
        "orca.body": FOAM_WHITE,
        "orca.ready": READY_GREEN,
        "orca.shield": SHIELD_TEAL,
        "orca.warn": WARN_AMBER,
        "orca.danger": DANGER_CORAL,
        "orca.muted": MUTED,
        "orca.prompt": f"bold {PRIMARY_CYAN}",
        "orca.bar": PRIMARY_CYAN,
        "orca.quote": f"italic {MUTED}",
    }
)


class ColorTier(str, Enum):
    """Degradation tiers the UI renders at, chosen from the real terminal
    capability rather than assumed."""

    TRUECOLOR = "truecolor"
    STANDARD = "256"
    PLAIN = "plain"


def detect_color_tier(console: Console | None = None, *, force_plain: bool = False) -> ColorTier:
    """Pick a rendering tier from the console's actual color system.

    `NO_COLOR`, a non-TTY stream, or an explicit `--plain` flag all drop to
    :attr:`ColorTier.PLAIN`, which means no box drawing and ASCII status
    markers — the output stays greppable in logs and CI.
    """
    if force_plain or os.environ.get("NO_COLOR"):
        return ColorTier.PLAIN

    console = console or Console(theme=ABYSS_THEME)
    if not console.is_terminal:
        return ColorTier.PLAIN

    system = console.color_system
    if system == "truecolor":
        return ColorTier.TRUECOLOR
    if system in ("256", "standard"):
        return ColorTier.STANDARD
    return ColorTier.PLAIN


def make_console(*, force_plain: bool = False) -> Console:
    """Construct the single Console the whole app renders through."""
    console = Console(theme=ABYSS_THEME, highlight=False, soft_wrap=False)
    console._orca_color_tier = detect_color_tier(console, force_plain=force_plain)  # type: ignore[attr-defined]
    return console


def get_color_tier(console: Console) -> ColorTier:
    return getattr(console, "_orca_color_tier", ColorTier.PLAIN)


# --- Status markers, plain-mode friendly --------------------------------

class Marker:
    """Status glyphs that fall back to ASCII when the tier is PLAIN."""

    def __init__(self, tier: ColorTier) -> None:
        self.tier = tier

    @property
    def ok(self) -> str:
        return "✓" if self.tier is not ColorTier.PLAIN else "[ok]"

    @property
    def fail(self) -> str:
        return "✗" if self.tier is not ColorTier.PLAIN else "[fail]"

    @property
    def pending(self) -> str:
        return "○" if self.tier is not ColorTier.PLAIN else "[..]"

    @property
    def skip(self) -> str:
        return "—" if self.tier is not ColorTier.PLAIN else "[skip]"

    @property
    def dot(self) -> str:
        return "●" if self.tier is not ColorTier.PLAIN else "*"

    @property
    def lock(self) -> str:
        return "🔒" if self.tier is ColorTier.TRUECOLOR else ""
