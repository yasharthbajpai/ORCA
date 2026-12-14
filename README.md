# Orca — Local-First AI Agent

> Big Intelligence. Small Data Leak.

Orca is a terminal coding agent that runs a small model locally (via
[MLX](https://github.com/ml-explore/mlx-lm)) as the driver of an agentic
tool loop, and escalates only privacy-shielded, masked context to a cloud
advisor model (OpenAI, Anthropic, OpenRouter, or Amazon Bedrock) — only when
you approve it.

```
🐋 Diving into ./logs...
   📄 Inspecting files            ✓
   🐚 Thinking locally            ✓
   🔒 Masking sensitive data      ✓
   ☁️  Asking cloud advisor        ✓
   ⚙️  Processing advice locally    ✓
   ⚡ Executing action            ✓

🐋 Orca says:
   Found 3 possible causes for the 502 errors.
   1. Upstream timeout      ███████████████░░░░░  71%
   2. Connection pool       █████████░░░░░░░░░░░  46%
   3. Bad deployment        ████░░░░░░░░░░░░░░░░  21%

   No secrets were harmed. 🔒
```

[![PyPI](https://img.shields.io/pypi/v/orcaa)](https://pypi.org/project/orcaa/)

## Install

Orca is published on PyPI as **`orcaa`** (the command it installs is `orca`).
It needs **Python 3.10+** and an **Apple Silicon Mac**, because the local
driver model runs on MLX.

```bash
uv tool install orcaa          # or: pipx install orcaa
orca init                      # pick a local model, an advisor, a policy
orca                           # start chatting
```

Amazon Bedrock support is an optional extra:

```bash
uv tool install "orcaa[bedrock]"
```

Update to the latest release:

```bash
uv tool upgrade orcaa          # or: pipx upgrade orcaa
```

## Usage

```bash
orca init                      # interactive setup
orca chat --root ./project     # sandbox file/shell tools to a directory
orca chat --yolo               # auto-approve write_file / edit_file / bash
orca models list               # curated local models and download state
orca models pull balanced      # download a model (balanced, coder, fast, shield)
orca models advisors           # cloud advisors (or accessible Bedrock models)
orca audit                     # what was sent to a cloud advisor, and when
```

Inside the REPL: `/model`, `/policy`, `/audit`, `/clear`, `/help`, `/exit`
(or Ctrl-D). Ctrl-C cancels a running dive.

## Privacy

- The local model drives the tool loop; nothing leaves your machine by default.
- Escalation policy is `ask` (default), `auto`, or `never`.
- Before anything goes to a cloud advisor, secrets and PII (API keys, emails,
  card numbers, SSNs, IPs, home paths, high-entropy tokens...) are replaced
  with surrogates, and they are restored locally when the answer comes back.
- API keys live in your system keyring, never in the config file.
- Every boundary crossing is logged to `~/.orca/audit.jsonl` (hashes and
  counts, not content) and viewable with `orca audit`.

## Development

```bash
git clone https://github.com/yasharthbajpai/ORCA
cd ORCA
uv venv && uv pip install -e ".[bedrock,dev]"
uv run pytest
```

## Releasing

Releases are automatic. A push to `main` that changes `orca/**` or
`pyproject.toml` runs the tests on macOS and, if they pass, publishes the
next patch version of `orcaa` to PyPI using
[trusted publishing](https://docs.pypi.org/trusted-publishers/) (no API
token stored). See [`.github/workflows/publish.yml`](.github/workflows/publish.yml).
The version in `pyproject.toml` is a floor; to jump to a new minor or major
version, edit it there.

## Layout

```
orca/
├─ cli.py               prompt_toolkit REPL + typer subcommands
├─ config.py
├─ orchestrator.py      the deterministic loop, emits DiveEvents
├─ audit.py
├─ models/
│  ├─ registry.py       the curated HF picks
│  ├─ local.py          MLX engine
│  └─ cloud/{base,openai,anthropic,openrouter,bedrock}.py
├─ privacy/{detectors,classifier,vault}.py
├─ tools/{fs,shell,search,advisor}.py
└─ ui/{theme,banner,splash,dive,says,approve}.py
```
