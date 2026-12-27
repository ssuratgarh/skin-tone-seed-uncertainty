"""run.json writer (interactive-conventions schema) — commit, dirty, revision, executor, env."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
EXECUTORS = ("cpu-only", "upes-hpc")


def git_state() -> tuple[str, bool]:
    """On upes-hpc the snapshot directory is not a git checkout: the submitter passes TSF_COMMIT
    (the snapshot's HEAD) and TSF_DIRTY."""
    if os.environ.get("TSF_COMMIT"):
        return os.environ["TSF_COMMIT"], os.environ.get("TSF_DIRTY", "true").lower() == "true"
    try:
        c = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        d = subprocess.run(["git", "-C", str(CODE), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, check=True).stdout.strip() != ""
        return c, d
    except Exception:
        return "unknown", True


def env_info() -> dict:
    import numpy, scipy, sklearn, yaml, torch
    pk = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
          "scikit-learn": sklearn.__version__, "pyyaml": yaml.__version__, "torch": torch.__version__}
    h = hashlib.sha256("".join(f"{k}=={pk[k]}\n" for k in sorted(pk)).encode()).hexdigest()
    return {"packages": pk, "env_hash": h}


def hardware() -> str:
    cpu = "unknown"
    try:
        for l in Path("/proc/cpuinfo").read_text().splitlines():
            if l.startswith("model name"):
                cpu = l.split(":", 1)[1].strip(); break
    except Exception:
        pass
    mem = ""
    try:
        kb = int(next(l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal")).split()[1])
        mem = f", RAM {kb / 1048576:.0f} GiB"
    except Exception:
        pass
    return f"{platform.node()}: {cpu}, {os.cpu_count()} logical CPUs{mem}, GPU none used"


def executor() -> str:
    ex = os.environ.get("TSF_EXECUTOR")
    if ex not in EXECUTORS:
        raise SystemExit(f"set TSF_EXECUTOR to one of {EXECUTORS} (the Makefile and the PBS script do)")
    return ex
