"""The permission prompt for Write / Edit / Bash.

Orca-styled, Claude Code-simple: show exactly what will happen, then one
keypress — 1 yes, 2 yes for the rest of this session, 3 no (and say what
to do instead)."""

from __future__ import annotations

from rich.console import Console, Group
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from orca.agent.loop import Decision

_VERBS = {"Write": "write", "Edit": "edit", "Bash": "run"}


def _read_choice(console: Console) -> str:
    """One keypress: returns 'yes', 'session' or 'no'."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.key_binding import KeyBindings

    kb = KeyBindings()

    def bind(keys: list[str], result: str) -> None:
        for key in keys:
            @kb.add(key, eager=True)
            def _(event, result=result):
                event.app.exit(result=result)

    bind(["1", "y", "enter"], "yes")
    bind(["2", "a"], "session")
    bind(["3", "n", "escape"], "no")
    return PromptSession().prompt("  ❯ ", key_bindings=kb)


def ask_permission_panel(console: Console, name: str, label: str, preview: str, warning: str) -> Decision:
    verb = _VERBS.get(name, name.lower())
    if name == "Edit":
        body = Syntax(preview, "diff", theme="ansi_dark", background_color="default") if preview else Text("")
    elif name == "Bash":
        body = Syntax(preview, "bash", theme="ansi_dark", background_color="default")
    else:
        body = Text(preview, style="orca.muted")

    parts = [body]
    if warning:
        parts.append(Text("\n⚠ " + warning, style="orca.warn"))
    console.print(
        Panel(
            Group(*parts),
            title=f"🐋 Orca wants to {verb}: {label}",
            title_align="left",
            border_style="orca.primary",
        )
    )
    console.print(Text("  1. Yes     2. Yes, for this session     3. No, tell Orca what to do instead", style="orca.body"))

    choice = _read_choice(console)
    if choice == "yes":
        return Decision(allow=True)
    if choice == "session":
        return Decision(allow=True, remember=True)
    feedback = console.input("[orca.muted]  What should Orca do instead? (Enter to skip) [/orca.muted]").strip()
    return Decision(allow=False, feedback=feedback)
