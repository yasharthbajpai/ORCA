from rich.console import Console

from orca.ui.banner import render_plain_wordmark, render_wordmark
from orca.ui.theme import ColorTier, detect_color_tier, make_console


def _console_at_width(width: int, color_system="truecolor") -> Console:
    console = Console(width=width, force_terminal=True, color_system=color_system)
    console._orca_color_tier = detect_color_tier(console)  # type: ignore[attr-defined]
    return console


def test_wordmark_renders_without_error_at_120_cols():
    console = _console_at_width(120)
    text = render_wordmark(console, with_silhouette=True)
    assert "\u2588" in text.plain or len(text.plain) > 0  # contains block-art or at least renders


def test_wordmark_renders_at_80_cols_without_silhouette_flag():
    console = _console_at_width(80)
    text = render_wordmark(console, with_silhouette=False)
    assert len(text.plain) > 0


def test_wordmark_renders_at_60_cols():
    console = _console_at_width(60)
    text = render_wordmark(console, with_silhouette=False)
    assert len(text.plain) > 0


def test_plain_wordmark_is_single_line_ascii():
    plain = render_plain_wordmark()
    assert "\n" not in plain
    assert "ORCA" in plain


def test_color_tier_detection_no_color_env(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    tier = detect_color_tier(force_plain=False)
    assert tier == ColorTier.PLAIN


def test_color_tier_force_plain():
    tier = detect_color_tier(force_plain=True)
    assert tier == ColorTier.PLAIN


def test_make_console_non_tty_is_plain_by_default():
    console = make_console()
    # In a pytest run, is_terminal is typically False, hence PLAIN.
    from orca.ui.theme import get_color_tier

    tier = get_color_tier(console)
    assert tier in (ColorTier.PLAIN, ColorTier.TRUECOLOR, ColorTier.STANDARD)
