"""Small experiment log: every eval script saves run_info.json next to its results,
so each number in the report can be traced to a commit, machine and setting."""
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _git(*args) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    except Exception:
        return None


def save_run_info(out: Path, script: str, settings: dict, device: str | None = None) -> None:
    try:
        import torch
        torch_v = torch.__version__
    except Exception:
        torch_v = None
    try:
        import ultralytics
        ul_v = ultralytics.__version__
    except Exception:
        ul_v = None
    info = {
        "script": script,
        "command": " ".join(sys.argv),
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "device": device,
        "machine": f"{platform.system()} {platform.machine()} ({platform.processor() or 'cpu'})",
        "python": platform.python_version(),
        "torch": torch_v,
        "ultralytics": ul_v,
        "settings": settings,
    }
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "run_info.json").write_text(json.dumps(info, indent=2))
