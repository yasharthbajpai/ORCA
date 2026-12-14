"""The curated set of local models Orca can drive with.

Every entry here has been checked against the Hugging Face Hub API for
existence and real download size (see the plan for the verification). This
is deliberately a short, curated list rather than "any model on the Hub" —
Orca needs models with working MLX quantizations and decent tool-calling
templates, and picking wrong wastes a slow download on a metered laptop.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import scan_cache_dir


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    repo_id: str
    role: str  # "driver" | "classifier"
    params: str
    size_gb: float
    context: int
    description: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "balanced": ModelSpec(
        alias="balanced",
        repo_id="mlx-community/Qwen3-8B-4bit",
        role="driver",
        params="8.2B",
        size_gb=4.62,
        context=32_768,
        description="Dense 8.2B, 32k context, strong tool calling. The default driver.",
    ),
    "coder": ModelSpec(
        alias="coder",
        repo_id="AtomicChat/ornith-9b-MLX-4bit",
        role="driver",
        params="9B",
        size_gb=5.06,
        context=262_144,
        description=(
            "Post-trained for terminal coding agents. 69.4 SWE-bench Verified, "
            "262k context. Tightest memory fit but the strongest coding agent."
        ),
    ),
    "fast": ModelSpec(
        alias="fast",
        repo_id="shuhulx/Qwopus3.5-4B-Coder-Fable5-v1-MLX-4bit",
        role="driver",
        params="4B",
        size_gb=2.39,
        context=32_768,
        description="Low-memory, trained on Read/Write/Edit/Bash tool traces. More KV-cache headroom.",
    ),
    "shield": ModelSpec(
        alias="shield",
        repo_id="mlx-community/Qwen3-0.6B-4bit",
        role="classifier",
        params="0.6B",
        size_gb=0.35,
        context=32_768,
        description="Privacy shield Stage 2 classifier. Always local, never a driver.",
    ),
}

DEFAULT_DRIVER = "balanced"
DEFAULT_CLASSIFIER = "shield"


def driver_specs() -> list[ModelSpec]:
    return [m for m in MODEL_REGISTRY.values() if m.role == "driver"]


def get_spec(alias_or_repo: str) -> ModelSpec | None:
    if alias_or_repo in MODEL_REGISTRY:
        return MODEL_REGISTRY[alias_or_repo]
    for spec in MODEL_REGISTRY.values():
        if spec.repo_id == alias_or_repo:
            return spec
    return None


def _cached_repo_ids() -> set[str]:
    try:
        cache = scan_cache_dir()
    except Exception:
        return set()
    return {repo.repo_id for repo in cache.repos}


def is_downloaded(spec: ModelSpec) -> bool:
    return spec.repo_id in _cached_repo_ids()


def pull(spec: ModelSpec, *, progress_callback=None) -> Path:
    """Download a model's full snapshot into the standard HF cache.

    Uses `snapshot_download` (not `mlx_lm`'s lazy hub pull) so we control
    and can report progress explicitly via the CLI before the model is
    ever loaded into memory.
    """
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=spec.repo_id)
    return Path(path)
