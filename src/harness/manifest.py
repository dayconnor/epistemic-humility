"""Run manifest writer logging commits, hashes, model settings, failures, and separated costs (§4.4)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from etl.inputs import sha256_file
from harness.prompts import system_prompt_sha256


def get_git_commit(repo_root: str | Path = ".") -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:  # noqa: BLE001
        return "unknown"


@dataclass
class RunManifestEntry:
    run_id: str
    model_id: str
    provider: str
    pass_name: str
    tool_protocol: str  # "shared" | "native"
    dtype: str  # "bf16" | "awq-4bit" | "api"
    request_date: str = field(default_factory=lambda: datetime.now(timezone.utc).date().isoformat())
    hf_repo_or_api_id: str = ""
    gpu_model: str | None = None
    vllm_version: str | None = None
    max_tokens: int | None = None
    max_model_len: int | None = None
    seeds: list[int] = field(default_factory=list)
    request_params: dict[str, Any] = field(default_factory=dict)
    serving_route: str | None = None
    reasoning_state_rule: str | None = None
    n_completed: int = 0
    n_valid: int = 0
    failure_counts: dict[str, int] = field(default_factory=dict)
    input_tokens_total: int = 0
    cached_input_tokens_total: int = 0
    output_tokens_total: int = 0
    api_cost_usd: float = 0.0
    colab_compute_units: float = 0.0
    round_wall_clock_seconds: list[float] = field(default_factory=list)


def update_manifest(
    manifest_path: str | Path,
    *,
    entry: RunManifestEntry | None = None,
    artifact_paths: Mapping[str, str | Path] | None = None,
    tier0_metadata: Mapping[str, Any] | None = None,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Create or update `results/manifest.json` while keeping API USD and Colab CU separate (§4.4)."""
    p = Path(manifest_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    else:
        data = {
            "repo_commit": get_git_commit(repo_root),
            "system_prompt_sha256": {
                "tier1": system_prompt_sha256(tier="tier1"),
                "tier2": system_prompt_sha256(tier="tier2"),
            },
            "artifact_sha256": {},
            "tier0": {},
            "runs": {},
            "totals": {
                "api_cost_usd": 0.0,
                "colab_compute_units": 0.0,
            },
        }

    data["repo_commit"] = get_git_commit(repo_root)
    data["updated_at_utc"] = datetime.now(timezone.utc).isoformat()

    if artifact_paths:
        art_map = data.setdefault("artifact_sha256", {})
        for label, ap in artifact_paths.items():
            ap_path = Path(ap)
            if ap_path.exists():
                art_map[label] = sha256_file(ap_path)

    if tier0_metadata is not None:
        data["tier0"] = dict(tier0_metadata)

    if entry is not None:
        runs = data.setdefault("runs", {})
        runs[entry.run_id] = asdict(entry)

    # Recompute separate cost totals across recorded runs (§4.4).
    runs_dict: dict[str, dict[str, Any]] = data.get("runs", {})
    data["totals"] = {
        "api_cost_usd": round(sum(float(r.get("api_cost_usd", 0.0)) for r in runs_dict.values()), 6),
        "colab_compute_units": round(
            sum(float(r.get("colab_compute_units", 0.0)) for r in runs_dict.values()), 4
        ),
    }

    p.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return data
