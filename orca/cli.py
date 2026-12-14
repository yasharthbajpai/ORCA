"""Orca's command-line entrypoint: `orca` subcommands plus the `orca ❯` REPL.

`typer` handles subcommands (`models`, `init`, `audit`), `prompt_toolkit`
handles the interactive REPL's input (history, multi-line paste, Ctrl-C /
Ctrl-D). Rendering throughout goes through the single themed Console from
`orca.ui.theme`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from rich.table import Table

from orca.config import (
    AUDIT_LOG_PATH,
    CONFIG_PATH,
    CLOUD_PROVIDERS,
    ESCALATION_POLICIES,
    HISTORY_PATH,
    OrcaConfig,
    apply_bedrock_env,
    ensure_orca_home,
    set_credential,
)
from orca.models import registry as model_registry
from orca.models.cloud.registry import build_advisor
from orca.orchestrator import EscalationPolicy, Orchestrator
from orca.privacy import PrivacyShield
from orca.tools.registry import ToolRegistry
from orca.ui.approve import make_auto_approval_callback, prompt_for_approval
from orca.ui.dive import DiveView
from orca.ui.says import render_answer
from orca.ui.splash import render_splash
from orca.ui.theme import make_console

app = typer.Typer(add_completion=False, no_args_is_help=False)
models_app = typer.Typer(help="Manage local driver models and cloud advisors.")
app.add_typer(models_app, name="models")


# --- `orca models ...` ---------------------------------------------------


@models_app.command("list")
def models_list() -> None:
    """List the curated local driver models and their download state."""
    console = make_console()
    table = Table(title="Local models", border_style="orca.border", header_style="orca.heading")
    table.add_column("Alias")
    table.add_column("Repo")
    table.add_column("Params")
    table.add_column("Size")
    table.add_column("Downloaded")

    for spec in model_registry.MODEL_REGISTRY.values():
        downloaded = "✓" if model_registry.is_downloaded(spec) else "—"
        table.add_row(spec.alias, spec.repo_id, spec.params, f"{spec.size_gb:.2f} GB", downloaded)

    console.print(table)


@models_app.command("pull")
def models_pull(alias: str = typer.Argument(..., help="Model alias, e.g. 'balanced', 'coder', 'fast', 'shield'.")) -> None:
    """Download a model into the standard Hugging Face cache."""
    console = make_console()
    spec = model_registry.get_spec(alias)
    if not spec:
        console.print(f"[orca.danger]Unknown model alias: {alias}[/orca.danger]")
        raise typer.Exit(1)

    if model_registry.is_downloaded(spec):
        console.print(f"[orca.ready]{spec.repo_id} is already downloaded.[/orca.ready]")
        return

    console.print(f"[orca.body]Downloading {spec.repo_id} ({spec.size_gb:.2f} GB)...[/orca.body]")
    model_registry.pull(spec)
    console.print(f"[orca.ready]Done.[/orca.ready]")


@models_app.command("advisors")
def models_advisors(
    bedrock: bool = typer.Option(False, "--bedrock", help="List Bedrock foundation models you have access to."),
    region: str = typer.Option("us-east-1", help="AWS region for Bedrock discovery."),
) -> None:
    """List available cloud advisor backends, or Bedrock models you can access."""
    console = make_console()
    if not bedrock:
        table = Table(title="Cloud advisor providers", border_style="orca.border", header_style="orca.heading")
        table.add_column("Provider")
        for provider in CLOUD_PROVIDERS:
            table.add_row(provider)
        console.print(table)
        return

    config = OrcaConfig.load()
    apply_bedrock_env(config)
    from orca.models.cloud.bedrock import list_accessible_models

    try:
        entries = list_accessible_models(region=region, auth=config.advisor.bedrock.auth, profile=config.advisor.bedrock.profile)
    except Exception as exc:
        console.print(f"[orca.danger]{exc}[/orca.danger]")
        raise typer.Exit(1)

    table = Table(title=f"Bedrock models accessible in {region}", border_style="orca.border", header_style="orca.heading")
    table.add_column("Model ID")
    table.add_column("Name")
    table.add_column("Provider")
    for entry in entries:
        table.add_row(entry["modelId"], entry["modelName"], entry["providerName"])
    console.print(table)


# --- `orca init` ----------------------------------------------------------


@app.command()
def init() -> None:
    """Interactive setup: pick a local model, download it, pick an advisor,
    and register its credential."""
    console = make_console()
    ensure_orca_home()
    config = OrcaConfig.load()

    console.print("[orca.heading]Orca setup[/orca.heading]\n")

    driver_specs = model_registry.driver_specs()
    console.print("Local driver models:")
    for i, spec in enumerate(driver_specs, start=1):
        console.print(f"  {i}. {spec.alias} — {spec.description} ({spec.size_gb:.2f} GB)")
    choice = typer.prompt("Pick a driver model (number)", default="1")
    try:
        chosen = driver_specs[int(choice) - 1]
    except (ValueError, IndexError):
        chosen = driver_specs[0]
    config.local.model = chosen.repo_id

    if not model_registry.is_downloaded(chosen):
        if typer.confirm(f"Download {chosen.repo_id} now ({chosen.size_gb:.2f} GB)?", default=True):
            model_registry.pull(chosen)

    shield_spec = model_registry.MODEL_REGISTRY[model_registry.DEFAULT_CLASSIFIER]
    if not model_registry.is_downloaded(shield_spec):
        if typer.confirm(f"Download the privacy shield classifier ({shield_spec.size_gb:.2f} GB)?", default=True):
            model_registry.pull(shield_spec)

    console.print("\nCloud advisor providers: " + ", ".join(CLOUD_PROVIDERS))
    provider = typer.prompt("Pick an advisor provider", default=config.advisor.provider)
    if provider not in CLOUD_PROVIDERS:
        console.print(f"[orca.warn]Unknown provider '{provider}', keeping '{config.advisor.provider}'.[/orca.warn]")
        provider = config.advisor.provider
    config.advisor.provider = provider

    if provider == "bedrock":
        config.advisor.bedrock.region = typer.prompt("AWS region", default=config.advisor.bedrock.region)
        auth = typer.prompt("Auth mode (api_key/sigv4)", default=config.advisor.bedrock.auth)
        config.advisor.bedrock.auth = auth
        model_id = typer.prompt("Bedrock model id", default=config.advisor.model or "us.anthropic.claude-sonnet-4-6")
        config.advisor.model = model_id
        if auth == "api_key":
            key = typer.prompt("Bedrock API key (stored in Keychain)", hide_input=True)
            set_credential("bedrock", key)
            console.print("[orca.body]Verifying access via ListFoundationModels...[/orca.body]")
            apply_bedrock_env(config)
            from orca.models.cloud.bedrock import list_accessible_models

            try:
                models = list_accessible_models(region=config.advisor.bedrock.region, auth="api_key")
                console.print(f"[orca.ready]OK — {len(models)} model(s) accessible in {config.advisor.bedrock.region}.[/orca.ready]")
            except Exception as exc:
                console.print(f"[orca.warn]Could not verify access yet: {exc}[/orca.warn]")
        else:
            config.advisor.bedrock.profile = typer.prompt("AWS profile name", default=config.advisor.bedrock.profile)
    else:
        model_id = typer.prompt("Model id", default=config.advisor.model)
        config.advisor.model = model_id
        key = typer.prompt(f"{provider} API key (stored in Keychain)", hide_input=True)
        set_credential(provider, key)

    policy = typer.prompt("Escalation policy (ask/auto/never)", default=config.policy.escalation)
    if policy in ESCALATION_POLICIES:
        config.policy.escalation = policy

    config.save()
    console.print(f"\n[orca.ready]Saved to ~/.orca/config.toml[/orca.ready]")


# --- `orca audit` ----------------------------------------------------------


@app.command()
def audit(limit: int = typer.Option(20, help="Number of most recent records to show.")) -> None:
    """View the boundary-crossing audit log."""
    console = make_console()
    from orca.audit import read_records

    records = read_records(limit=limit)
    if not records:
        console.print("[orca.muted]No escalations recorded yet.[/orca.muted]")
        return

    table = Table(title="Boundary crossings", border_style="orca.border", header_style="orca.heading")
    table.add_column("Time")
    table.add_column("Provider")
    table.add_column("Model")
    table.add_column("Region")
    table.add_column("Spans masked")
    table.add_column("Success")

    import datetime

    for r in records:
        ts = datetime.datetime.fromtimestamp(r.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        table.add_row(
            ts,
            r.provider,
            r.model_id,
            r.region or "—",
            str(r.total_spans_masked),
            "✓" if r.success else "✗",
        )
    console.print(table)


# --- REPL -------------------------------------------------------------


SYSTEM_PROMPT = (
    "You are Orca, a local-first AI agent running as a terminal coding "
    "assistant on the user's own machine. You have file and shell tools "
    "scoped to the current project directory, and an ask_advisor tool to "
    "consult a stronger cloud model when needed — context sent through "
    "ask_advisor is privacy-masked automatically. Prefer to work locally; "
    "escalate only when the task genuinely needs it. When you have a "
    "final answer, respond in plain text (optionally as JSON with "
    '"summary", "hypotheses": [{"claim","confidence"}], "next_steps" if '
    "you're presenting ranked possibilities)."
)


def needs_setup() -> bool:
    """True on first run: no saved config yet and a human at the keyboard."""
    return not CONFIG_PATH.exists() and sys.stdin.isatty()


def repl(root: Path, *, yolo: bool = False, plain: bool = False) -> None:
    console = make_console(force_plain=plain)
    ensure_orca_home()
    if needs_setup():
        console.print("[orca.heading]Welcome to Orca![/orca.heading] Let's set things up first.\n")
        init()
        console.print()
    config = OrcaConfig.load()
    apply_bedrock_env(config)

    shield = PrivacyShield()
    tools = ToolRegistry(root=root)

    render_splash(console, config, shield, tools)
    console.print("[orca.muted]Warming up the privacy shield...[/orca.muted]")
    shield.warm_up()

    session = PromptSession(history=FileHistory(str(HISTORY_PATH)))

    while True:
        try:
            text = session.prompt("orca ❯ ")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[orca.muted]Goodbye.[/orca.muted]")
            break

        text = text.strip()
        if not text:
            continue

        if text in ("/exit", "/quit"):
            console.print("\n[orca.muted]Goodbye.[/orca.muted]")
            break

        if text in ("/help",):
            console.print(
                "[orca.body]/model, /policy, /audit, /clear, /help, /exit — Ctrl-D to exit, Ctrl-C to cancel a dive[/orca.body]"
            )
            continue
        if text == "/clear":
            console.clear()
            continue
        if text == "/audit":
            audit()
            continue
        if text.startswith("/model"):
            console.print(f"[orca.body]Current local model: {config.local.model}[/orca.body]")
            continue
        if text.startswith("/policy"):
            console.print(f"[orca.body]Current escalation policy: {config.policy.escalation}[/orca.body]")
            continue

        advisor = build_advisor(config)
        policy = EscalationPolicy(config.policy.escalation)
        on_approval = (
            (lambda req: prompt_for_approval(console, req))
            if policy == EscalationPolicy.ASK
            else make_auto_approval_callback(console, auto=(policy == EscalationPolicy.AUTO))
        )

        dive_view = DiveView(console, text[:60])

        from orca.models.local import LocalEngine

        local_engine = LocalEngine(config.local.model)

        with dive_view:
            orch = Orchestrator(
                root=root,
                config=config,
                local_engine=local_engine,
                shield=shield,
                advisor=advisor,
                on_event=dive_view.handle,
                on_approval=on_approval,
                yolo=yolo,
            )
            try:
                result = orch.run(text, system_prompt=SYSTEM_PROMPT)
            except KeyboardInterrupt:
                console.print("[orca.warn]Dive cancelled.[/orca.warn]")
                continue

        render_answer(
            console,
            result.final_text,
            spans_masked_total=result.spans_masked_total,
            escalated=result.escalated,
        )


@app.command()
def chat(
    root: Path = typer.Option(Path.cwd(), help="Session root — all file/shell tools are sandboxed to this directory."),
    yolo: bool = typer.Option(False, "--yolo", help="Auto-approve mutating tool calls (write_file, edit_file, bash)."),
    plain: bool = typer.Option(False, "--plain", help="Disable colors and box drawing."),
) -> None:
    """Start the Orca REPL."""
    repl(root, yolo=yolo, plain=plain)


@app.callback(invoke_without_command=True)
def main_callback(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        repl(Path.cwd())


def main() -> None:
    app()


if __name__ == "__main__":
    main()
