"""Count lines of code per language in a git repository, ignoring .gitattributes.

Counts every file git would track, vendored code included. What .gitignore
excludes (build output, node_modules, venvs, data) is not part of the codebase.
"""

import subprocess
from pathlib import Path

LANGUAGES: dict[str, str] = {
    ".rs": "Rust",
    ".py": "Python",
    ".go": "Go",
    ".js": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".jsx": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
}


def repo_root() -> Path:
    """Top folder of the git repository containing the current directory."""
    cmd = ["git", "rev-parse", "--show-toplevel"]
    return Path(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip())


def list_files(root: Path) -> list[Path]:
    """Return tracked and untracked files that are not git-ignored, relative to `root`.

    Runs git from the repo root: `git ls-files` only lists files under its working directory.
    """
    cmd = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    out = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout
    return [Path(name) for name in out.split("\0") if name]


def main() -> None:
    """Print files, non-blank lines, total lines and share for each language."""
    root = repo_root()
    stats: dict[str, list[int]] = {}
    for path in list_files(root):
        language = LANGUAGES.get(path.suffix)
        full_path = root / path
        if language is None or not full_path.is_file():
            continue
        lines = full_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        row = stats.setdefault(language, [0, 0, 0])
        row[0] += 1
        row[1] += sum(1 for line in lines if line.strip())
        row[2] += len(lines)

    code_total = sum(row[1] for row in stats.values()) or 1
    print(f"{'Language':<12}{'Files':>7}{'Code':>10}{'Total':>10}{'Share':>9}")
    for language, (files, code, total) in sorted(stats.items(), key=lambda s: -s[1][1]):
        share = 100 * code / code_total
        print(f"{language:<12}{files:>7,}{code:>10,}{total:>10,}{share:>8.2f}%")


if __name__ == "__main__":
    main()
