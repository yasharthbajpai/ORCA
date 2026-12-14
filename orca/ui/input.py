"""The `orca ❯` prompt: slash-command autocomplete, a status bar, and
multi-line input (Esc then Enter for a new line; pasted blocks just work)."""

from __future__ import annotations

from typing import Callable

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style

from orca.config import HISTORY_PATH

SLASH_COMMANDS = {
    "/help": "show commands",
    "/provider": "switch provider (anthropic, bedrock, openai, gemini, local…)",
    "/model": "change the model for this provider",
    "/privacy": "what stays on your machine, and what was masked",
    "/permissions": "ask before edits and commands, or don't",
    "/clear": "start a fresh conversation",
    "/audit": "what has been sent to a provider",
    "/exit": "leave Orca",
}

_STYLE = Style.from_dict(
    {
        "bottom-toolbar": "bg:#0a1929 #7fd8f7 noreverse",
        "bottom-toolbar.text": "bg:#0a1929 #7fd8f7",
        "prompt": "bold #4db8e8",
    }
)


class _SlashCompleter(Completer):
    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith("/") or " " in text:
            return
        for cmd, desc in SLASH_COMMANDS.items():
            if cmd.startswith(text):
                yield Completion(cmd, start_position=-len(text), display_meta=desc)


def make_session(status: Callable[[], str]) -> PromptSession:
    kb = KeyBindings()

    @kb.add("escape", "enter")
    def _newline(event):
        event.current_buffer.insert_text("\n")

    return PromptSession(
        history=FileHistory(str(HISTORY_PATH)),
        completer=_SlashCompleter(),
        complete_while_typing=True,
        key_bindings=kb,
        bottom_toolbar=lambda: [("class:bottom-toolbar.text", f" {status()}")],
        style=_STYLE,
    )
