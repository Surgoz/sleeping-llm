"""Run records: every number written to results/ comes from code, with provenance."""

import json
import os
import platform
import subprocess
import uuid
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS_DIR = os.path.join(REPO_ROOT, "experiments", "results")


def _git_state() -> Dict[str, Any]:
    def run(args):
        try:
            return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = run(["status", "--porcelain"])
    return {"head": run(["rev-parse", "HEAD"]), "dirty_worktree": bool(status)}


def environment() -> Dict[str, Any]:
    import transformers
    cuda = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "cuda_available": cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "git": _git_state(),
    }


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None if np.isnan(obj) else ("inf" if obj > 0 else "-inf")
    return obj


def new_run(experiment: str, script: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """Creates the run header. `config` must contain every parameter, including seeds."""
    return {
        "experiment": experiment,
        "run_uuid": str(uuid.uuid4()),
        "started_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "script": os.path.relpath(script, REPO_ROOT),
        "config": config,
        "environment": environment(),
        "results": {},
    }


def save_run(record: Dict[str, Any], prefix: str, subdir: Optional[str] = None) -> str:
    """Writes the record as JSON (never overwrites: the UUID is in the filename)."""
    record = dict(record)
    record["finished_at"] = datetime.now().astimezone().isoformat(timespec="milliseconds")
    out_dir = os.path.join(RESULTS_DIR, subdir) if subdir else RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"run_{prefix}_{record['run_uuid']}.json")
    with open(path, "x", encoding="utf-8") as fh:
        json.dump(_to_jsonable(record), fh, indent=2, ensure_ascii=False)
    return path
