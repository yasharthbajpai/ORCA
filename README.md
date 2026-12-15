# Orca — a terminal coding agent that keeps your secrets home

> Big Intelligence. Small Data Leak.

Orca is a coding agent for your terminal. A model of your choice — Claude, GPT,
Gemini, Amazon Bedrock, OpenRouter, or a fully offline model on your Mac — reads
and edits your project through local tools (Read, Write, Edit, Bash, Glob, Grep),
asking before it changes anything.

The difference: **everything that leaves your machine goes through a privacy
gateway first.** `.env` files and keys never leave. Secrets that show up anywhere
else are swapped for placeholders, and the real values are put back locally —
so the model does the work without ever seeing them.

[![PyPI](https://img.shields.io/pypi/v/orcaa)](https://pypi.org/project/orcaa/)

🎬 **Demo video:** [Watch Orca in action](https://drive.google.com/file/d/1kFk96JK18M29OCx3rAN8q7kenqoQL4rY/view?usp=sharing)

```
🐋 Diving into "explain how config is loaded"
   📄 Read  orca/config.py           ✓  179 lines · 🔒 1 masked
   🔍 Grep  "OrcaConfig.load"        ✓  4 matches
   📄 Read  .env                     🚫 local-only · 2 names
╭─ 🐋 Orca says: ────────────────────────────────────────────╮
│ Config is loaded from ~/.orca/config.toml by OrcaConfig…   │
│                                                            │
│ 1 secret masked · 1 file stayed on your Mac 🔒             │
╰────────────────────────────────────────────────────────────╯
```

## Install

```bash
uv tool install orcaa          # or: pipx install orcaa
orca init                      # pick a provider, its model and its key
orca                           # start working
```

Update with `uv tool upgrade orcaa` (or `pipx upgrade orcaa`). Orca needs
Python 3.10+. The offline model needs an Apple Silicon Mac; every cloud
provider works on any system.

## Providers

Pick one during `orca init`, and change it any time with `/provider` and
`/model` inside Orca. Each provider remembers its own model.

| Provider | Default model | Key |
|---|---|---|
| Anthropic | `claude-sonnet-5-5` | `ANTHROPIC_API_KEY`, or stored by `orca init` |
| Amazon Bedrock | `us.anthropic.claude-sonnet-5-5` | Bedrock API key, or an AWS profile |
| OpenAI | `gpt-6-luna` | `OPENAI_API_KEY` |
| Google Gemini | `gemini-4-hydrogen` | `GEMINI_API_KEY` |
| OpenRouter | `anthropic/claude-sonnet-5.5` | `OPENROUTER_API_KEY` |
| Local (offline) | `mlx-community/Qwen3-8B-4bit` | none — nothing leaves your machine |

Keys live in your system keychain (or your environment), never in the config file.

## Using Orca

```
orca ❯ find where retries are configured and make the limit 5
```

Orca explores with Read, Glob and Grep, then proposes edits. **Write, Edit and
Bash ask first** — you see the diff or the command and press `1` yes, `2` yes for
this session, or `3` no (and tell Orca what to do instead). Ctrl-C stops a task.
`orca --yolo` skips the questions.

| Command | What it does |
|---|---|
| `/provider` | switch provider |
| `/model` | change the model for this provider |
| `/privacy` | what stays on your machine, and what was masked |
| `/permissions` | ask before edits and commands, or don't |
| `/clear` | start a fresh conversation |
| `/audit` | what has been sent to a provider |
| `/exit` | leave (or Ctrl-D) |

Esc then Enter adds a new line. Add a file called `ORCA.md` to your project and
Orca reads it as standing instructions, like a `CLAUDE.md`.

From your shell:

```bash
orca chat --root ./project     # sandbox tools to a folder
orca config show               # active provider and model
orca config set provider gemini
orca config set model gpt-6.2-sol --provider openai
orca models providers          # every provider's model and key status
orca models providers --bedrock   # Bedrock models your account can use
orca models list               # offline models and download state
orca audit                     # what was sent, and when
```

## Privacy

For every cloud provider, before anything is sent:

1. **Secret files never leave.** `.env*`, `*.pem`, `*.key`, `id_rsa*`, `.ssh/`,
   `.aws/`, `credentials*`, `*.tfstate`, `.npmrc`, `.pypirc` and anything in your
   `.orcaignore` are not sent. For an env file the model sees variable *names* only.
2. **Known secrets are masked everywhere.** Values from your `.env` files and from
   secret-looking environment variables (`*KEY*`, `*TOKEN*`, `*SECRET*`, `*PASSWORD*`)
   are replaced wherever they appear — even inside ordinary source files.
3. **Everything else is scanned.** Your prompts and every tool result pass through
   the privacy shield: pattern detectors (API keys, emails, cards, SSNs, IPs, home
   paths, high-entropy tokens) plus, on Apple Silicon, a small on-device model that
   catches names and addresses. Matches become placeholders like `<API_KEY_1>`.
4. **Placeholders are restored locally.** When the model edits a file or runs a
   command, `<API_KEY_1>` is swapped back for the real value on your machine.
5. **Everything sent is logged** to `~/.orca/audit.jsonl` — a hash, counts and the
   provider and region, never the content.

Detection is best-effort: a secret that looks like nothing in particular can slip
through, so put anything that must never leave in `.orcaignore`. The footer under
every answer tells you what Orca actually masked and withheld in that task.

In **local** mode nothing is sent anywhere.

## Development

```bash
git clone https://github.com/yasharthbajpai/ORCA
cd ORCA
uv venv && uv pip install -e ".[dev]"
uv run pytest
```

```
orca/
├─ cli.py               REPL, slash commands, subcommands
├─ config.py            providers, per-provider models, credentials
├─ audit.py
├─ agent/
│  ├─ loop.py           the agent loop: permissions, masking, audit
│  ├─ tools.py          Read · Write · Edit · Bash · Glob · Grep
│  ├─ prompt.py         system prompt (+ ORCA.md)
│  ├─ factory.py
│  └─ providers/        anthropic · bedrock · openai · gemini · local
├─ privacy/             detectors, classifier, vault, gateway
├─ models/              on-device model engine and registry
└─ ui/                  splash, dive view, answer panel, prompts
```

## Releasing

Releases are automatic. A push to `main` that changes `orca/**` or
`pyproject.toml` runs the tests on Linux and, if they pass, publishes the next
patch version of `orcaa` to PyPI using
[trusted publishing](https://docs.pypi.org/trusted-publishers/) (no API token
stored). See [`.github/workflows/publish.yml`](.github/workflows/publish.yml).
The version in `pyproject.toml` is a floor; to jump to a new minor or major
version, edit it there.
