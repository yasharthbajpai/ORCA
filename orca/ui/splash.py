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

from orca.config import OrcaConfig
from orca.models.cloud.registry import probe_advisor_ready
from orca.models.registry import get_spec, is_downloaded
from orca.privacy import PrivacyShield, ShieldState
from orca.tools.registry import ToolRegistry
from orca.ui.banner import MOTTO, SUBTITLE, TAGLINE_LINES, render_plain_wordmark, render_wordmark
from orca.ui.theme import ColorTier, get_color_tier

TIPS = [
    "Ask, automate, analyze, or just explore.",
    "Your data stays local (unless you allow cloud help).",
    "Type 'help' to get started.",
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
    local_model: StatusSegment
    cloud_advisor: StatusSegment
    privacy_shield: StatusSegment
    tools: StatusSegment


def gather_status(config: OrcaConfig, shield: PrivacyShield, tools: ToolRegistry) -> SplashStatus:
    local_spec = get_spec(config.local.model)
    local_ready = bool(local_spec and is_downloaded(local_spec))
    local_detail = "Ready" if local_ready else "Not downloaded — run `orca models pull`"

    advisor_ready, advisor_detail = probe_advisor_ready(config)

    shield_status = shield.status()
    shield_ready = shield_status.state == ShieldState.ACTIVE
    shield_degraded = shield_status.state == ShieldState.DEGRADED
    if shield_ready:
        shield_detail = "Active"
    elif shield_degraded:
        shield_detail = "Degraded (classifier not loaded)"
    else:
        shield_detail = "Offline"

    tool_count = tools.count()

    return SplashStatus(
        local_model=StatusSegment("Local Model", local_ready, local_detail),
        cloud_advisor=StatusSegment("Cloud Advisor", advisor_ready, f"{advisor_detail}"),
        privacy_shield=StatusSegment("Privacy Shield", shield_ready, shield_detail, degraded=shield_degraded),
        tools=StatusSegment("Tools", tool_count > 0, f"{tool_count} available"),
    )


def _status_line(seg: StatusSegment, tier: ColorTier) -> Text:
    icon = {
        "Local Model": "🏠",
        "Cloud Advisor": "☁️ ",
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


def render_splash(console: Console, config: OrcaConfig, shield: PrivacyShield, tools: ToolRegistry) -> None:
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

    status = gather_status(config, shield, tools)
    segments = [status.local_model, status.cloud_advisor, status.privacy_shield, status.tools]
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
