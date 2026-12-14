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

## Install

```bash
uv venv
uv pip install -e ".[bedrock,dev]"
orca init
```

## Design

See [`../.cursor/plans/local_hybrid_compute_cli_2e29305f.plan.md`](../.cursor/plans/local_hybrid_compute_cli_2e29305f.plan.md)
for the full architecture writeup: the deterministic orchestrator, the
two-stage privacy shield, the cloud advisor contract, and the terminal UI.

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
