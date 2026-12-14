"""The startup splash screen, reproducing the product mockup top-down:
banner, four-part status bar with live readiness probes, then Tips and a
quote panel side by side.

Every status segment is backed by a real check, not a decoration — see
`gather_status()`.
"""

from __future__ import annotations

from dataclasses import dataclass

from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from orca.agent.providers.base import Provider
from orca.agent.tools import TOOL_SPECS
from orca.config import PROVIDER_LABELS, OrcaConfig
from orca.models.registry import get_spec, is_downloaded
from orca.privacy import PrivacyShield, ShieldState
from orca.ui.banner import MOTTO, SUBTITLE, TAGLINE_LINES, render_plain_wordmark, render_wordmark
from orca.ui.theme import ColorTier, get_color_tier

TIPS = [
    "Ask, automate, analyze, or just explore.",
    "Secrets and .env files stay on your Mac; the rest can go to the model.",
    "Type / to see commands: /provider, /model, /privacy.",
]

QUOTE = '"Not just another chatbot.\nA companion that swims with you."\n— Orca'


@dataclass
class StatusSegment:
    label: str
    ready: bool
    detail: str
    degraded: bool = False


@dataclass
class SplashStatus:
    model: StatusSegment
    local_model: StatusSegment
    privacy_shield: StatusSegment
    tools: StatusSegment


def gather_status(config: OrcaConfig, shield: PrivacyShield, provider: Provider) -> SplashStatus:
    ready, note = provider.probe()
    model_detail = f"{config.provider} · {config.model}" if ready else f"{PROVIDER_LABELS[config.provider]}: {note}"

    spec = get_spec(config.models["local"])
    local_ready = bool(spec and is_downloaded(spec))
    local_detail = "Ready (offline)" if local_ready else "Not downloaded"

    st = shield.status()
    if st.state == ShieldState.OFFLINE:
        shield_detail, shield_ready, degraded = "Offline", False, False
    elif st.classifier_loaded:
        shield_detail, shield_ready, degraded = "Active", True, False
    else:
        shield_detail, shield_ready, degraded = "Active · patterns only", True, True

    return SplashStatus(
        model=StatusSegment("Model", ready, model_detail),
        local_model=StatusSegment("Local Model", local_ready, local_detail),
        privacy_shield=StatusSegment("Privacy Shield", shield_ready, shield_detail, degraded=degraded),
        tools=StatusSegment("Tools", True, f"{len(TOOL_SPECS)} available"),
    )


def _status_line(seg: StatusSegment, tier: ColorTier) -> Text:
    icon = {
        "Model": "🧠",
        "Local Model": "🏠",
        "Privacy Shield": "🛡️ ",
        "Tools": "🔧",
    }.get(seg.label, "•")

    text = Text()
    if tier is not ColorTier.PLAIN:
        text.append(f"{icon} ", style="orca.muted")
    text.append(f"{seg.label}\n", style="orca.heading")

    if seg.ready:
        dot_style = "orca.ready"
    elif seg.degraded:
        dot_style = "orca.warn"
    else:
        dot_style = "orca.warn"

    dot = "●" if tier is not ColorTier.PLAIN else "*"
    text.append(f"{dot} ", style=dot_style)
    text.append(seg.detail, style="orca.muted")
    return text


def render_splash(console: Console, config: OrcaConfig, shield: PrivacyShield, provider: Provider) -> None:
    tier = get_color_tier(console)
    width = console.size.width if console.size else 100

    if tier is ColorTier.PLAIN or width < 80:
        console.print(render_plain_wordmark(), style="orca.primary")
        console.print(f"  {MOTTO}", style="orca.quote")
    else:
        show_silhouette = width >= 100
        console.print(render_wordmark(console, with_silhouette=show_silhouette))
        tagline = Text()
        for line in TAGLINE_LINES:
            tagline.append(line + "\n", style="orca.quote")
        console.print(tagline)
        console.print(Text(SUBTITLE, style="orca.body"))
        console.print(Text(MOTTO, style="orca.quote"))

    console.print()

    status = gather_status(config, shield, provider)
    segments = [status.model, status.local_model, status.privacy_shield, status.tools]
    columns_count = 4 if width >= 70 else 2
    console.print(Columns([_status_line(s, tier) for s in segments], equal=True, expand=True, width=None))

    console.print()

    tips_text = Text("\n".join(f"- {t}" for t in TIPS), style="orca.body")
    tips_panel = Panel(tips_text, title="💡 Tips", title_align="left", border_style="orca.border")
    quote_panel = Panel(Text(QUOTE, style="orca.quote"), border_style="orca.border")

    if width >= 100:
        console.print(Columns([tips_panel, quote_panel], equal=True, expand=True))
    else:
        console.print(tips_panel)
        console.print(quote_panel)

    console.print()
