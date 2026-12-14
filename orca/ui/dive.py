"""The live dive view: what Orca is doing, as it does it.

One "Diving into…" header per task. Each tool call becomes a single line
that settles into ✓ / ✗ / 🚫 when it finishes; a spinner shows the model
thinking, with elapsed time; the model's answer streams into a preview panel
that the final "Orca says" panel replaces. Every line is driven by a real
agent-loop event — nothing here is scripted.
"""

from __future__ import annotations

import time

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.text import Text

from orca.agent.loop import AgentHooks, Decision
from orca.agent.providers.base import ToolCall
from orca.agent.tools import ToolOutcome
from orca.ui.permissions import ask_permission_panel
from orca.ui.theme import ColorTier, Marker, get_color_tier

_ICONS = {"Read": "📄", "Write": "📝", "Edit": "✏️ ", "Bash": "🐚", "Glob": "🔍", "Grep": "🔍"}


class DiveView(AgentHooks):
    def __init__(self, console: Console, task: str, model: str) -> None:
        self.console = console
        self.task = task if len(task) <= 60 else task[:57] + "..."
        self.model = model
        self.tier = get_color_tier(console)
        self.marker = Marker(self.tier)
        self._live: Live | None = None
        self._status = "thinking"
        self._started = time.monotonic()
        self._text = ""
        self._current: tuple[str, str] | None = None  # (tool name, label) while running

    # --- lifecycle ---------------------------------------------------------

    def __enter__(self) -> "DiveView":
        self.console.print(Text(f'🐋 Diving into "{self.task}"', style="orca.heading"))
        self._started = time.monotonic()
        self._live = Live(get_renderable=self._render, console=self.console, refresh_per_second=10, transient=True)
        self._live.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop_live()

    def _stop_live(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None

    def _resume_live(self) -> None:
        if self._live is None:
            self._started = time.monotonic()
            self._live = Live(get_renderable=self._render, console=self.console, refresh_per_second=10, transient=True)
            self._live.start()

    # --- rendering ---------------------------------------------------------

    def _render(self):
        elapsed = int(time.monotonic() - self._started)
        parts = []
        if self._current:
            name, label = self._current
            icon = _ICONS.get(name, "•") + " " if self.tier is not ColorTier.PLAIN else ""
            parts.append(Text(f"   {icon}{name:<5} {label}  ...", style="orca.primary"))
        label = {"thinking": f"Thinking with {self.model}"}.get(self._status, self._status.capitalize())
        spin = Spinner("dots", text=Text(f" {label}…  ({elapsed}s · ctrl-c to surface)", style="orca.muted"), style="orca.primary")
        parts.append(spin if self.tier is not ColorTier.PLAIN else Text(f"   {label}... ({elapsed}s)", style="orca.muted"))
        if self._text.strip():
            tail = "\n".join(self._text.strip().splitlines()[-max(self.console.size.height - 10, 6):])
            parts.insert(0, Panel(Markdown(tail, style="orca.body"), title="🐋 Orca says:", title_align="left", border_style="orca.border"))
        return Group(*parts)

    def _tool_line(self, name: str, label: str, marker: str, marker_style: str, summary: str) -> Text:
        icon = _ICONS.get(name, "•") + " " if self.tier is not ColorTier.PLAIN else ""
        line = Text("   ")
        line.append(f"{icon}{name:<5} ", style="orca.body")
        line.append(f"{label:<34.34} ", style="orca.body")
        line.append(marker, style=marker_style)
        if summary:
            line.append(f"  {summary}", style="orca.muted")
        return line

    # --- AgentHooks --------------------------------------------------------

    def on_turn_start(self, step: int) -> None:
        self._status = "thinking"
        self._text = ""
        self._resume_live()

    def on_status(self, message: str) -> None:
        self._status = message

    def on_text(self, chunk: str) -> None:
        self._status = "writing"
        self._text += chunk

    def on_turn_end(self, text: str, has_tools: bool) -> None:
        self._text = ""
        if has_tools and text.strip():
            # A note between tool calls: keep it, quietly.
            self._stop_live()
            self.console.print(Text("   " + " ".join(text.strip().split())[:200], style="orca.quote"))
            self._resume_live()

    def on_notice(self, message: str) -> None:
        self._stop_live()
        self.console.print(Text(f"   ⚠ {message}", style="orca.warn"))
        self._resume_live()

    def on_tool_start(self, call: ToolCall, label: str) -> None:
        self._current = (call.name, label)
        self._status = "working"

    def on_tool_done(self, call: ToolCall, label: str, outcome: ToolOutcome, masked: int) -> None:
        self._current = None
        self._stop_live()
        if outcome.withheld and call.name == "Read":
            icon_marker, style = "🚫" if self.tier is not ColorTier.PLAIN else "[local]", "orca.shield"
        elif outcome.ok:
            icon_marker, style = self.marker.ok, "orca.ready"
        else:
            icon_marker, style = self.marker.fail, "orca.danger"
        summary = outcome.summary
        if masked:
            summary += f" · 🔒 {masked} masked" if self.tier is not ColorTier.PLAIN else f" · {masked} masked"
        self.console.print(self._tool_line(call.name, label, icon_marker, style, summary))
        self._print_detail(call.name, outcome)
        self._resume_live()

    def _print_detail(self, name: str, outcome: ToolOutcome) -> None:
        if name == "Edit" and outcome.diff:
            lines = [l for l in outcome.diff.splitlines() if not l.startswith(("---", "+++"))][:14]
            for line in lines:
                style = "orca.ready" if line.startswith("+") else "orca.danger" if line.startswith("-") else "orca.muted"
                self.console.print(Text("        " + line[:100], style=style))
        elif name == "Bash" and outcome.output and not outcome.hide_output_from_model:
            lines = [l for l in outcome.output.strip().splitlines() if l.strip()]
            shown = lines if len(lines) <= 6 else lines[:3] + ["…"] + lines[-3:]
            for line in shown:
                self.console.print(Text("        " + line[:100], style="orca.muted"))

    def on_tool_denied(self, call: ToolCall, label: str) -> None:
        self._current = None
        self._stop_live()
        self.console.print(self._tool_line(call.name, label, self.marker.skip, "orca.warn", "declined"))
        self._resume_live()

    def on_error(self, message: str) -> None:
        self._stop_live()
        self.console.print(Text(f"   {self.marker.fail} {message}", style="orca.danger"))

    def on_interrupt(self) -> None:
        self._stop_live()
        self.console.print(Text("   Surfaced. The task was stopped.", style="orca.warn"))

    def ask_permission(self, name: str, label: str, preview: str, warning: str) -> Decision:
        self._stop_live()
        decision = ask_permission_panel(self.console, name, label, preview, warning)
        self._resume_live()
        return decision
