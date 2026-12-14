"""The live dive-phase tracker.

Driven by real `orca.orchestrator.DiveEvent`s, not scripted animation.
Active phase shows a spinner-ish "...", completed shows a check, failed
shows a coral cross. Phases that genuinely never happen — e.g. "Asking
cloud advisor" when a task stays fully local — are dimmed and explicitly
marked `skipped (...)`, never silently checked. A privacy display that
fakes its checkmarks is worse than no display at all.
"""

from __future__ import annotations

from dataclasses import dataclass

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

from orca.orchestrator import DiveEvent, Phase, PhaseState
from orca.ui.theme import ColorTier, Marker, get_color_tier

_PHASE_LABELS = {
    Phase.INSPECTING: ("📄", "Inspecting files"),
    Phase.THINKING: ("🐚", "Thinking locally"),
    Phase.MASKING: ("🔒", "Masking sensitive data"),
    Phase.ASKING_CLOUD: ("☁️ ", "Asking cloud advisor"),
    Phase.PROCESSING_ADVICE: ("⚙️ ", "Processing advice locally"),
    Phase.EXECUTING: ("⚡", "Executing action"),
}

_PHASE_ORDER = [
    Phase.INSPECTING,
    Phase.THINKING,
    Phase.MASKING,
    Phase.ASKING_CLOUD,
    Phase.PROCESSING_ADVICE,
    Phase.EXECUTING,
]


@dataclass
class _Row:
    state: PhaseState = PhaseState.SKIPPED
    detail: str = ""


class DiveView:
    """Renders one "Diving into <task>..." block per loop iteration and
    keeps the current block live-updated as DiveEvents arrive. Finished
    iterations are frozen into normal scrollback (Claude-Code-style
    append-only transcript) rather than overwritten, so the history of a
    multi-step task stays readable after the fact.
    """

    def __init__(self, console: Console, task_label: str) -> None:
        self.console = console
        self.task_label = task_label
        self.tier = get_color_tier(console)
        self.marker = Marker(self.tier)
        self._rows: dict[Phase, _Row] = {p: _Row() for p in _PHASE_ORDER}
        self._current_iteration = 1
        self._live: Live | None = None

    def __enter__(self) -> "DiveView":
        self._live = Live(self._render(), console=self.console, refresh_per_second=10, transient=False)
        self._live.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        if self._live:
            self._live.update(self._render())
            self._live.__exit__(*exc)

    def handle(self, event: DiveEvent) -> None:
        if event.iteration != self._current_iteration and self._live:
            # Freeze the finished iteration into scrollback, then start a
            # fresh live block for the new one.
            self._live.update(self._render())
            self._live.__exit__(None, None, None)
            self._current_iteration = event.iteration
            self._rows = {p: _Row() for p in _PHASE_ORDER}
            self._live = Live(self._render(), console=self.console, refresh_per_second=10, transient=False)
            self._live.__enter__()

        self._rows[event.phase] = _Row(state=event.state, detail=event.detail)
        if self._live:
            self._live.update(self._render())

    def _render(self) -> Group:
        label = self.task_label if self._current_iteration == 1 else f"{self.task_label} (step {self._current_iteration})"
        lines = [Text(f"🐋 Diving into {label}...", style="orca.heading")]
        for phase in _PHASE_ORDER:
            row = self._rows[phase]
            icon, plabel = _PHASE_LABELS[phase]
            lines.append(self._render_row(icon, plabel, row))
        return Group(*lines)

    def _render_row(self, icon: str, label: str, row: _Row) -> Text:
        line = Text("   ")
        if self.tier is not ColorTier.PLAIN:
            line.append(f"{icon} ")
        padded_label = f"{label:<26}"

        if row.state == PhaseState.ACTIVE:
            line.append(padded_label, style="orca.body")
            line.append(" ...", style="orca.primary")
        elif row.state == PhaseState.DONE:
            line.append(padded_label, style="orca.body")
            line.append(self.marker.ok, style="orca.ready")
        elif row.state == PhaseState.FAILED:
            line.append(padded_label, style="orca.danger")
            line.append(self.marker.fail, style="orca.danger")
        else:  # SKIPPED
            suffix = f" skipped ({row.detail})" if row.detail else " skipped"
            line.append(padded_label + suffix, style="orca.muted")

        if row.detail and row.state in (PhaseState.ACTIVE, PhaseState.DONE, PhaseState.FAILED):
            line.append(f"  [{row.detail}]", style="orca.muted")

        return line
