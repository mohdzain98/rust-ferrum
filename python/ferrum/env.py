"""Captures the machine and software a benchmark ran on.

Records CPU, RAM, OS, rustc and Python versions, harness package versions and
the git commit, so every results table can state its hardware. Used by run.py
to write experiments/<name>/env.json.
"""

import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = ["rank-bm25", "numpy", "pytrec-eval-terrier", "gensim", "scipy"]


def _command(args: list[str], cwd: Path | None = None) -> str | None:
    """Run a command and return its trimmed stdout, or None if it fails."""
    try:
        result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _cpu() -> str:
    """Best-effort CPU model name on macOS and Linux."""
    if platform.system() == "Darwin":
        return _command(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _ram_gb() -> float | None:
    """Total physical memory in GB on macOS and Linux, or None if unknown."""
    if platform.system() == "Darwin":
        value = _command(["sysctl", "-n", "hw.memsize"])
        return round(int(value) / 1e9, 1) if value else None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) * 1024 / 1e9, 1)
    except OSError:
        pass
    return None


def _package_version(name: str) -> str | None:
    """Installed version of a Python package, or None if missing."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def capture(repo_root: Path) -> dict[str, Any]:
    """Collect hardware, OS, toolchain and git details for env.json."""
    status = _command(  # tracked files only: run outputs must not mark the tree dirty
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo_root
    )
    return {
        "cpu": _cpu(),
        "cpu_cores": (
            _command(["sysctl", "-n", "hw.ncpu"]) if platform.system() == "Darwin" else None
        ),
        "ram_gb": _ram_gb(),
        "os": platform.platform(),
        "rustc": _command(["rustc", "--version"]),
        "python": platform.python_version(),
        "packages": {name: _package_version(name) for name in PACKAGES},
        "git_commit": _command(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root),
        "git_dirty": bool(status) if status is not None else None,
    }
