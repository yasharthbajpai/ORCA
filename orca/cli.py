"""Orca's command-line entrypoint: `orca` subcommands plus the `orca ❯` REPL.

`typer` handles subcommands (`init`, `models`, `config`, `audit`);
`prompt_toolkit` handles the REPL's input; every pixel of output goes through
the single themed Console from `orca.ui.theme`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from orca.agent.factory import build_provider
from orca.agent.loop import AgentHooks, AgentSession
from orca.agent.prompt import build_system_prompt
from orca.agent.providers.base import Provider
from orca.agent.tools import ToolExecutor
from orca.config import (
    CONFIG_PATH,
    DEFAULT_MODELS,
    PERMISSION_MODES,
    PROVIDER_LABELS,
    PROVIDERS,
    SUGGESTED_MODELS,
    CredentialStoreError,
    OrcaConfig,
    apply_bedrock_env,
    available_providers,
    ensure_orca_home,
    env_var_hint,
    has_credential,
    is_apple_silicon,
    set_credential,
)
from orca.models import registry as model_registry
from orca.privacy import PrivacyShield
from orca.privacy.gateway import PrivacyGateway
from orca.ui.dive import DiveView
from orca.ui.input import SLASH_COMMANDS, make_session
from orca.ui.says import render_answer
from orca.ui.splash import render_splash
from orca.ui.theme import make_console

app = typer.Typer(add_completion=False, no_args_is_help=False)
models_app = typer.Typer(help="Local models and provider defaults.")
config_app = typer.Typer(help="Show or change Orca's settings.")
app.add_typer(models_app, name="models")
app.add_typer(config_app, name="config")


# --- shared pickers (used by `orca init` and the /provider, /model commands) ---


def pick_provider(console: Console, config: OrcaConfig) -> str:
    options = available_providers()
    console.print("\n[orca.heading]Which provider should power Orca?[/orca.heading]")
    for i, name in enumerate(options, start=1):
        mark = " [orca.muted](current)[/orca.muted]" if name == config.provider else ""
        console.print(f"  {i}. {PROVIDER_LABELS[name]:<32} [orca.muted]{config.models[name]}[/orca.muted]{mark}")
    default = str(options.index(config.provider) + 1) if config.provider in options else "1"
    while True:
        answer = typer.prompt("Pick one (number or name)", default=default).strip().lower()
        if answer in options:
            return answer
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        console.print("[orca.warn]Not one of the options — try again.[/orca.warn]")


def pick_model(console: Console, config: OrcaConfig, provider: str) -> str:
    current = config.models[provider]
    picks = list(SUGGESTED_MODELS[provider])
    if current not in picks:
        picks.insert(0, current)
    console.print(f"\n[orca.heading]Model for {PROVIDER_LABELS[provider]}[/orca.heading]")
    for i, m in enumerate(picks, start=1):
        tag = []
        if m == DEFAULT_MODELS[provider]:
            tag.append("default")
        if m == current:
            tag.append("current")
        console.print(f"  {i}. {m} [orca.muted]{' · '.join(tag)}[/orca.muted]")
    answer = typer.prompt("Pick a number, or type any model id", default=current).strip()
    if answer.isdigit() and 1 <= int(answer) <= len(picks):
        return picks[int(answer) - 1]
    return answer or current


def ask_key(console: Console, provider: str) -> None:
    """Collect an API key. Enter keeps whatever key is already available."""
    if provider == "local":
        return
    have = has_credential(provider)
    label = PROVIDER_LABELS[provider]
    if have:
        console.print(f"[orca.ready]✓[/orca.ready] A {label} key is already available (environment or keychain).")
        prompt = "Paste a new key to replace it, or press Enter to keep it"
    else:
        extra = " (or press Enter to use `ant auth login` / ANTHROPIC_AUTH_TOKEN)" if provider == "anthropic" else ""
        prompt = f"{label} API key{extra}"
    key = typer.prompt(prompt, default="", show_default=False, hide_input=True).strip()
    if not key:
        if not have:
            console.print(f"[orca.muted]No key stored. Set one later with `orca init`, or export {env_var_hint(provider)}.[/orca.muted]")
        return
    try:
        set_credential(provider, key)
        console.print("[orca.ready]✓[/orca.ready] Saved to your system keychain.")
    except CredentialStoreError as exc:
        console.print(f"[orca.warn]{exc}[/orca.warn]")


def configure_bedrock(console: Console, config: OrcaConfig) -> None:
    b = config.bedrock
    b.region = typer.prompt("AWS region", default=b.region)
    b.auth = typer.prompt("Auth mode (api_key or sigv4)", default=b.auth)
    if b.auth == "sigv4":
        b.profile = typer.prompt("AWS profile name", default=b.profile)


def offer_shield_download(console: Console) -> None:
    if not is_apple_silicon():
        return
    spec = model_registry.MODEL_REGISTRY[model_registry.DEFAULT_CLASSIFIER]
    if model_registry.is_downloaded(spec):
        return
    console.print(
        "\n[orca.body]Orca can run a small on-device model that spots names and addresses before "
        "anything is sent. Without it, only pattern-based masking (keys, emails, cards…) is used.[/orca.body]"
    )
    if typer.confirm(f"Download the privacy classifier now ({spec.size_gb:.2f} GB)?", default=True):
        model_registry.pull(spec)


def choose_local_model(console: Console, config: OrcaConfig) -> None:
    specs = model_registry.driver_specs()
    console.print("\n[orca.heading]Local models[/orca.heading]")
    for i, spec in enumerate(specs, start=1):
        state = "downloaded" if model_registry.is_downloaded(spec) else f"{spec.size_gb:.2f} GB download"
        console.print(f"  {i}. {spec.alias:<9} {spec.description} [orca.muted]({state})[/orca.muted]")
    answer = typer.prompt("Pick a model (number)", default="1")
    try:
        chosen = specs[int(answer) - 1]
    except (ValueError, IndexError):
        chosen = specs[0]
    config.models["local"] = chosen.repo_id
    if not model_registry.is_downloaded(chosen):
        if typer.confirm(f"Download {chosen.repo_id} now ({chosen.size_gb:.2f} GB)?", default=True):
            model_registry.pull(chosen)


# --- `orca init` ----------------------------------------------------------------


@app.command()
def init() -> None:
    """Set up Orca: pick a provider, its model and its key."""
    console = make_console()
    ensure_orca_home()
    config = OrcaConfig.load()

    console.print("[orca.heading]🐋 Orca setup[/orca.heading]")
    provider = pick_provider(console, config)
    config.provider = provider

    if provider == "local":
        choose_local_model(console, config)
    else:
        config.models[provider] = pick_model(console, config, provider)
        if provider == "bedrock":
            configure_bedrock(console, config)
        if provider != "bedrock" or config.bedrock.auth == "api_key":
            ask_key(console, provider)

    config.save()
    console.print(f"\n[orca.ready]Saved to {CONFIG_PATH}[/orca.ready]")
    if provider != "local":
        try:
            offer_shield_download(console)
        except (typer.Abort, KeyboardInterrupt):
            console.print("[orca.muted]Skipped. Run `orca models pull shield` any time.[/orca.muted]")
    console.print("[orca.muted]Change any of this later with /provider and /model inside Orca, or `orca init`.[/orca.muted]")


# --- `orca models ...` -----------------------------------------------------------


@models_app.command("list")
def models_list() -> None:
    """List the on-device models and whether they're downloaded."""
    console = make_console()
    table = Table(title="Local models", border_style="orca.border", header_style="orca.heading")
    for col in ("Alias", "Repo", "Params", "Size", "Downloaded"):
        table.add_column(col)
    for spec in model_registry.MODEL_REGISTRY.values():
        downloaded = "✓" if model_registry.is_downloaded(spec) else "—"
        table.add_row(spec.alias, spec.repo_id, spec.params, f"{spec.size_gb:.2f} GB", downloaded)
    console.print(table)


@models_app.command("pull")
def models_pull(alias: str = typer.Argument(..., help="Model alias, e.g. 'balanced', 'coder', 'fast', 'shield'.")) -> None:
    """Download a local model into the standard Hugging Face cache."""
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
    console.print("[orca.ready]Done.[/orca.ready]")


@models_app.command("providers")
def models_providers(
    bedrock: bool = typer.Option(False, "--bedrock", help="List Bedrock foundation models you have access to."),
    region: str = typer.Option("", help="AWS region for Bedrock discovery (default: your configured region)."),
) -> None:
    """Show each provider's default model, or the Bedrock models you can use."""
    console = make_console()
    config = OrcaConfig.load()
    if not bedrock:
        table = Table(title="Providers", border_style="orca.border", header_style="orca.heading")
        for col in ("Provider", "Your model", "Default", "Key"):
            table.add_column(col, overflow="fold")
        for name in available_providers():
            key = "—" if name == "local" else ("✓" if has_credential(name) else "no key")
            table.add_row(name, config.models[name], DEFAULT_MODELS[name], key)
        console.print(table)
        return

    from orca.agent.providers.bedrock import list_accessible_models
    from orca.agent.providers.base import ProviderError

    apply_bedrock_env(OrcaConfig(provider="bedrock", bedrock=config.bedrock))
    where = region or config.bedrock.region
    try:
        entries = list_accessible_models(region=where, auth=config.bedrock.auth, profile=config.bedrock.profile)
    except ProviderError as exc:
        console.print(f"[orca.danger]{exc}[/orca.danger]")
        raise typer.Exit(1)
    table = Table(title=f"Bedrock models in {where}", border_style="orca.border", header_style="orca.heading")
    for col in ("Model ID", "Name", "Provider"):
        table.add_column(col)
    for e in entries:
        table.add_row(e["modelId"], e["modelName"], e["providerName"])
    console.print(table)


# Old name, kept so existing muscle memory keeps working.
models_app.command("advisors", hidden=True)(models_providers)


# --- `orca config ...` -----------------------------------------------------------


@config_app.command("show")
def config_show() -> None:
    """Print the active provider and model."""
    console = make_console()
    config = OrcaConfig.load()
    console.print(f"[orca.body]provider[/orca.body]  {config.provider}")
    console.print(f"[orca.body]model[/orca.body]     {config.model}")
    console.print(f"[orca.body]permissions[/orca.body] {config.policy.permissions}")
    console.print(f"[orca.muted]{CONFIG_PATH}[/orca.muted]")


@config_app.command("set")
def config_set(
    key: str = typer.Argument(..., help="provider | model | permissions"),
    value: str = typer.Argument(...),
    provider: Optional[str] = typer.Option(None, "--provider", help="For `model`: which provider the model is for."),
) -> None:
    """Change a setting, e.g. `orca config set provider gemini`."""
    console = make_console()
    config = OrcaConfig.load()
    if key == "provider":
        if value not in available_providers():
            console.print(f"[orca.danger]Provider must be one of: {', '.join(available_providers())}[/orca.danger]")
            raise typer.Exit(1)
        config.provider = value
    elif key == "model":
        target = provider or config.provider
        if target not in PROVIDERS:
            console.print(f"[orca.danger]Unknown provider: {target}[/orca.danger]")
            raise typer.Exit(1)
        config.set_model(value, target)
    elif key == "permissions":
        if value not in PERMISSION_MODES:
            console.print(f"[orca.danger]permissions must be one of: {', '.join(PERMISSION_MODES)}[/orca.danger]")
            raise typer.Exit(1)
        config.policy.permissions = value
    else:
        console.print("[orca.danger]Settings you can change: provider, model, permissions[/orca.danger]")
        raise typer.Exit(1)
    config.save()
    console.print(f"[orca.ready]✓[/orca.ready] {key} = {value}")


# --- `orca audit` -----------------------------------------------------------------


@app.command()
def audit(limit: int = typer.Option(20, help="Number of most recent records to show.")) -> None:
    """See what has been sent to a provider (hashes and counts, never content)."""
    console = make_console()
    from orca.audit import read_records

    records = read_records(limit=limit)
    if not records:
        console.print("[orca.muted]Nothing has been sent to a provider yet.[/orca.muted]")
        return

    table = Table(title="Sent to a provider", border_style="orca.border", header_style="orca.heading")
    for col in ("Time", "Provider", "Model", "Region", "Masked", "OK"):
        table.add_column(col)

    import datetime

    for r in records:
        ts = datetime.datetime.fromtimestamp(r.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        table.add_row(ts, r.provider, r.model_id, r.region or "—", str(r.total_spans_masked), "✓" if r.success else "✗")
    console.print(table)


# --- the REPL --------------------------------------------------------------------


@dataclass
class Runtime:
    """Everything a running Orca session holds together, so /provider and
    /model can swap the provider without restarting."""

    console: Console
    root: Path
    config: OrcaConfig
    shield: PrivacyShield
    gateway: PrivacyGateway
    provider: Provider
    session: AgentSession
    yolo: bool

    def status(self) -> str:
        home = str(Path.home())
        where = str(self.root).replace(home, "~", 1)
        perms = "auto-approve" if self.session.yolo else "asks first"
        return (
            f"🐋 {self.config.provider} · {self.config.model} · {where} · "
            f"🔒 {self.session.total_masked} masked · {perms}"
        )


def needs_setup() -> bool:
    """True on first run: no saved config yet and a human at the keyboard."""
    return not CONFIG_PATH.exists() and sys.stdin.isatty()


def _new_session(rt_console: Console, root: Path, config: OrcaConfig, shield: PrivacyShield,
                 gateway: PrivacyGateway, yolo: bool) -> tuple[Provider, AgentSession]:
    system = build_system_prompt(root)
    if config.is_remote:
        system = gateway.outbound(system).masked_text
    provider = build_provider(config, system)
    region = config.bedrock.region if config.provider == "bedrock" else None
    session = AgentSession(
        provider, ToolExecutor(root, gateway), gateway, hooks=AgentHooks(),
        yolo=yolo or config.policy.permissions == "auto", region=region,
    )
    return provider, session


def _swap_provider(rt: Runtime, note: str) -> None:
    """Rebuild the provider/session after the config changed."""
    rt.config.save()
    apply_bedrock_env(rt.config)
    rt.gateway.shield.vault.reset()
    rt.provider, rt.session = _new_session(rt.console, rt.root, rt.config, rt.shield, rt.gateway, rt.yolo)
    ok, detail = rt.provider.probe()
    rt.console.print(f"[orca.ready]✓[/orca.ready] {note} [orca.muted](fresh conversation)[/orca.muted]")
    if not ok:
        rt.console.print(f"[orca.warn]{PROVIDER_LABELS[rt.config.provider]}: {detail}. Run /provider again to add a key.[/orca.warn]")



def handle_slash(rt: Runtime, text: str) -> bool:
    """Run a slash command. Returns False when the REPL should exit."""
    console = rt.console
    cmd, _, arg = text.partition(" ")
    arg = arg.strip()

    if cmd in ("/exit", "/quit"):
        console.print("\n[orca.muted]Goodbye.[/orca.muted]")
        return False

    if cmd == "/help":
        table = Table(show_header=False, box=None, padding=(0, 2))
        for name, desc in SLASH_COMMANDS.items():
            table.add_row(f"[orca.primary]{name}[/orca.primary]", f"[orca.body]{desc}[/orca.body]")
        console.print(table)
        console.print("[orca.muted]Ctrl-C interrupts a task · Esc then Enter adds a new line · Ctrl-D exits[/orca.muted]")
    elif cmd == "/clear":
        rt.session.reset()
        console.clear()
        console.print("[orca.muted]Fresh conversation.[/orca.muted]")
    elif cmd == "/audit":
        audit()
    elif cmd == "/provider":
        provider = arg if arg in available_providers() else pick_provider(console, rt.config)
        rt.config.provider = provider
        if provider == "local":
            choose_local_model(console, rt.config)
        else:
            if provider == "bedrock" and not has_credential("bedrock") and rt.config.bedrock.auth == "api_key":
                configure_bedrock(console, rt.config)
            if provider != "bedrock" or rt.config.bedrock.auth == "api_key":
                if not has_credential(provider):
                    ask_key(console, provider)
        _swap_provider(rt, f"Now using {provider} · {rt.config.model}")
    elif cmd == "/model":
        model = arg or pick_model(console, rt.config, rt.config.provider)
        rt.config.set_model(model)
        _swap_provider(rt, f"Now using {rt.config.provider} · {model}")
    elif cmd == "/permissions":
        mode = arg if arg in PERMISSION_MODES else ("ask" if rt.session.yolo else "auto")
        rt.session.yolo = mode == "auto"
        rt.config.policy.permissions = mode
        rt.config.save()
        console.print(
            "[orca.warn]Orca will run edits and commands without asking.[/orca.warn]"
            if mode == "auto"
            else "[orca.ready]Orca will ask before writing, editing or running commands.[/orca.ready]"
        )
    elif cmd == "/privacy":
        files = rt.gateway.local_only_files()
        console.print("[orca.heading]Privacy[/orca.heading]")
        if not rt.config.is_remote:
            console.print("[orca.body]Local mode: nothing leaves this machine.[/orca.body]")
        else:
            console.print(f"[orca.body]Sending to {rt.config.provider} · {rt.config.model}. Secrets are masked first.[/orca.body]")
        console.print(f"[orca.body]Masked so far this session:[/orca.body] {rt.session.total_masked}")
        console.print("[orca.body]Files that never leave your machine in this project:[/orca.body]")
        for f in files[:20] or ["(none found)"]:
            console.print(f"  [orca.shield]🚫[/orca.shield] {f}")
        if len(files) > 20:
            console.print(f"  [orca.muted]… and {len(files) - 20} more[/orca.muted]")
        console.print("[orca.muted]Add your own patterns in a .orcaignore file at the project root.[/orca.muted]")
    else:
        console.print(f"[orca.warn]Unknown command {cmd}. Type /help.[/orca.warn]")
    return True


def repl(root: Path, *, yolo: bool = False, plain: bool = False) -> None:
    console = make_console(force_plain=plain)
    ensure_orca_home()
    if needs_setup():
        console.print("[orca.heading]Welcome to Orca![/orca.heading] Let's set things up first.\n")
        init()
        console.print()
    config = OrcaConfig.load()
    if config.provider not in available_providers():
        config.provider = "anthropic"
    apply_bedrock_env(config)
    root = root.resolve()

    use_classifier = False
    if is_apple_silicon():
        use_classifier = model_registry.is_downloaded(model_registry.MODEL_REGISTRY[model_registry.DEFAULT_CLASSIFIER])
    shield = PrivacyShield(use_classifier=use_classifier)
    with console.status("[orca.muted]Warming up the privacy shield...[/orca.muted]"):
        shield.warm_up()
    gateway = PrivacyGateway(root, shield, config.privacy.local_only)

    provider, session = _new_session(console, root, config, shield, gateway, yolo)
    render_splash(console, config, shield, provider)
    rt = Runtime(console, root, config, shield, gateway, provider, session, yolo)

    prompt = make_session(rt.status)
    interrupted_once = False
    while True:
        try:
            text = prompt.prompt([("class:prompt", "orca ❯ ")]).strip()
            interrupted_once = False
        except EOFError:
            console.print("\n[orca.muted]Goodbye.[/orca.muted]")
            break
        except KeyboardInterrupt:
            if interrupted_once:
                console.print("\n[orca.muted]Goodbye.[/orca.muted]")
                break
            interrupted_once = True
            console.print("[orca.muted](Ctrl-C again, or Ctrl-D, to exit)[/orca.muted]")
            continue

        if not text:
            continue
        if text == "help":
            text = "/help"
        if text.startswith("/"):
            if not handle_slash(rt, text):
                break
            continue

        dive = DiveView(console, text.splitlines()[0], rt.config.model)
        rt.session.hooks = dive
        with dive:
            result = rt.session.ask(text)
        rt.session.hooks = AgentHooks()
        if result.interrupted or result.error:
            continue
        if result.text:
            render_answer(console, result.text, remote=rt.config.is_remote, masked=result.masked, withheld=result.withheld)


@app.command()
def chat(
    root: Optional[Path] = typer.Option(None, help="Session root — all file/shell tools are sandboxed to this directory."),
    yolo: bool = typer.Option(False, "--yolo", help="Don't ask before Write, Edit and Bash."),
    plain: bool = typer.Option(False, "--plain", help="Disable colors and box drawing."),
) -> None:
    """Start the Orca REPL."""
    repl(root or Path.cwd(), yolo=yolo, plain=plain)


@app.callback(invoke_without_command=True)
def main_callback(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        repl(Path.cwd())


def main() -> None:
    app()


if __name__ == "__main__":
    main()
