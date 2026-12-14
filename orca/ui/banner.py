"""The ORCA block-art wordmark and silhouette.

The illustrated artwork in the product mockup can't render as text, so this
rebuilds the same idea in half-block ANSI art: a compact orca silhouette and
spray dots to the left of a blocky "ORCA" wordmark, in the three cyan tints
from the abyss palette. On iTerm2 / Kitty we could upgrade to the terminal's
inline-image protocol, but block art is the universal baseline and is what
ships by default.
"""

from __future__ import annotations

from rich.console import Console
from rich.text import Text

from orca.ui.theme import ColorTier, get_color_tier

# 5-row block-art "ORCA" wordmark built from full/half blocks.
_WORDMARK = [
    r" ██████  ██████   ██████  █████ ",
    r"██    ██ ██   ██ ██      ██   ██",
    r"██    ██ ██████  ██      ███████",
    r"██    ██ ██   ██ ██      ██   ██",
    r" ██████  ██   ██  ██████ ██   ██",
]

# A small orca silhouette + spray, rendered to sit left of the wordmark.
_SILHOUETTE = [
    "      .  ",
    "   .:'  :",
    " _.--'--'.__",
    "(_.-''''-._)",
    "   `--..--'",
]

TAGLINE_LINES = ["Big", "Intelligence.", "Small", "Data Leak."]
SUBTITLE = "Local-First AI Agent"
MOTTO = "Dive Deeper. Keep It Yours."
PROMPT_GLYPH = "ORCA >_"


def render_wordmark(console: Console, *, with_silhouette: bool = True) -> Text:
    """Render the ORCA wordmark (and silhouette, if there's room) as Rich Text."""
    tier = get_color_tier(console)
    width = console.size.width if console.size else 100

    text = Text()
    show_silhouette = with_silhouette and width >= 100

    rows = len(_WORDMARK)
    tints = ["orca.primary", "orca.heading", "orca.primary", "orca.heading", "orca.muted"]

    for i in range(rows):
        if show_silhouette:
            text.append(_SILHOUETTE[i], style="orca.muted")
            text.append("  ")
        style = tints[i] if tier is not ColorTier.PLAIN else ""
        text.append(_WORDMARK[i], style=style)
        text.append("\n")

    return text


def render_plain_wordmark() -> str:
    """A one-line fallback for narrow terminals / plain mode."""
    return "ORCA — Local-First AI Agent"
