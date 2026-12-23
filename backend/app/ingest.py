"""Validate a GitHub URL, clone the repository and list the files worth indexing."""

import os
import re
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path

import httpx
from git import GitCommandError, Repo

LANGUAGES = {
    ".py": "Python", ".js": "JavaScript", ".jsx": "JavaScript", ".mjs": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript", ".java": "Java", ".go": "Go", ".rs": "Rust",
    ".c": "C", ".h": "C", ".cc": "C++", ".cpp": "C++", ".hpp": "C++", ".cs": "C#",
    ".rb": "Ruby", ".php": "PHP", ".kt": "Kotlin", ".swift": "Swift", ".scala": "Scala",
    ".sh": "Shell", ".sql": "SQL", ".vue": "Vue", ".svelte": "Svelte",
    ".md": "Docs", ".rst": "Docs", ".toml": "Config", ".yml": "Config", ".yaml": "Config",
}
SPECIAL_FILES = {"Dockerfile": "Config", "Makefile": "Config", "requirements.txt": "Config"}
SKIP_DIRS = {
    ".git", ".hg", ".idea", ".vscode", ".venv", "venv", "env", "node_modules", "vendor",
    "site-packages", "dist", "build", "target", "__pycache__", ".tox", ".mypy_cache", ".next",
}
SKIP_FILES = {"package-lock.json", "pnpm-lock.yaml", "yarn.lock", "poetry.lock"}


class IngestError(Exception):
    """A problem whose message is safe and useful to show to the user."""


@dataclass(frozen=True)
class RepoRef:
    owner: str
    name: str

    @property
    def id(self) -> str:
        return f"{self.owner}__{self.name}".lower()

    @property
    def url(self) -> str:
        return f"https://github.com/{self.owner}/{self.name}"


_URL = re.compile(
    r"^(?:(?:https?://)?(?:www\.)?github\.com/|git@github\.com:)?"
    r"(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/(?P<name>[A-Za-z0-9._-]{1,100}?)(?:\.git)?"
    r"(?:/(?:tree|blob|issues|pulls?|wiki|actions|commits?)(?:/.*)?)?/?(?:[?#].*)?$"
)


def parse_github_url(url: str) -> RepoRef:
    match = _URL.match(url.strip())
    if not match or match["name"] in {".", ".."}:
        raise IngestError("Enter a GitHub repository URL such as https://github.com/owner/repo.")
    return RepoRef(match["owner"], match["name"])


def fetch_repo_info(ref: RepoRef, max_mb: int) -> dict:
    """Check existence and size before cloning. Skipped if GitHub's API is unreachable or rate limited."""
    try:
        res = httpx.get(
            f"https://api.github.com/repos/{ref.owner}/{ref.name}", timeout=10, follow_redirects=True
        )
    except httpx.HTTPError:
        return {}
    if res.status_code == 404:
        raise IngestError("GitHub has no public repository at that address. Private repositories are not supported.")
    if res.status_code != 200:
        return {}
    data = res.json()
    size_mb = data.get("size", 0) / 1024
    if size_mb > max_mb:
        raise IngestError(f"This repository is {size_mb:.0f} MB; the limit is {max_mb} MB (MAX_REPO_MB).")
    return {"description": data.get("description") or "", "stars": data.get("stargazers_count", 0)}


def clone_repo(ref: RepoRef, dest: Path) -> str:
    """Shallow-clone into dest, drop the .git folder and return the commit SHA."""
    try:
        repo = Repo.clone_from(
            ref.url + ".git", dest, depth=1, single_branch=True, no_tags=True,
            multi_options=["--config core.longpaths=true", "--config core.symlinks=false"],
            allow_unsafe_options=True,  # needed for --config; both values are the constants above
            env={"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"},
        )
    except GitCommandError as exc:
        err = str(exc.stderr).lower()
        if "not found" in err or "could not read username" in err or "authentication" in err:
            raise IngestError("GitHub has no public repository at that address.") from exc
        raise IngestError("Cloning failed. Check your network connection and try again.") from exc
    try:
        if not repo.head.is_valid():
            raise IngestError("This repository is empty.")
        commit = repo.head.commit.hexsha
    finally:
        repo.close()
    remove_tree(dest / ".git")
    return commit


def remove_tree(path: Path) -> None:
    """rmtree that copes with the read-only files git creates on Windows."""

    def make_writable(func, target, _exc):
        os.chmod(target, stat.S_IWRITE)
        func(target)

    if path.exists():
        shutil.rmtree(path, onerror=make_writable)


def language_of(path: str) -> str | None:
    p = Path(path)
    return SPECIAL_FILES.get(p.name) or LANGUAGES.get(p.suffix.lower())


def read_sources(root: Path, max_kb: int, max_files: int) -> tuple[dict[str, str], int]:
    """Return {relative posix path: text}, Python first, plus how many eligible files were left out."""
    found: list[tuple[bool, str, Path]] = []
    skipped = 0
    for folder, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info"))
        for name in sorted(names):
            full = Path(folder) / name
            if name in SKIP_FILES or ".min." in name or not language_of(name) or full.is_symlink():
                continue
            if full.stat().st_size > max_kb * 1024:
                skipped += 1
                continue
            found.append((full.suffix != ".py", full.relative_to(root).as_posix(), full))
    found.sort()
    skipped += max(0, len(found) - max_files)
    files = {rel: full.read_text("utf-8-sig", errors="replace") for _, rel, full in found[:max_files]}
    return files, skipped
