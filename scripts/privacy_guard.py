#!/usr/bin/env python3
"""Privacy & secret guard for this repository.

Fails (exit code 1) if any tracked text, notebook cell, notebook text output or
file name contains:
  * API keys / tokens / private keys
  * email addresses (except no-reply / example addresses)
  * local user paths such as C:\\Users\\<name>, /Users/<name>, /home/<name>
  * any extra term listed in the PRIVACY_DENYLIST environment variable
    (comma-separated, case-insensitive). Keep personal terms in a CI secret or
    your shell profile, never in this file.

Usage:
    python scripts/privacy_guard.py            # scan the whole repo
    python scripts/privacy_guard.py FILE ...   # scan specific files (pre-commit)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT_SUFFIXES = {".py", ".r", ".m", ".md", ".txt", ".yml", ".yaml", ".toml", ".json",
                 ".cfg", ".ini", ".sh", ".html", ".svg", ".tex", ".csv", ".env", ""}
SKIP_FILES = {"scripts/privacy_guard.py"}

PATTERNS: dict[str, re.Pattern[str]] = {
    "private key block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "OpenAI-style key": re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    "Telegram bot token": re.compile(r"\b\d{8,10}:AA[A-Za-z0-9_\-]{30,}\b"),
    "hard-coded secret": re.compile(
        r"""(?i)\b\w*(?:key|token|secret|password|subscription)\w*\s*[:=]\s*["'][A-Za-z0-9_\-+/]{24,}["']"""),
    "email address": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "local user path": re.compile(
        r"(?i)(?:\b[A-Z]:[\\/]+Users[\\/]+(?!Public\b)[A-Za-z][^\\/\s\"'`]*|/Users/(?!Shared\b)[A-Za-z0-9._-]+/|/home/(?!runner\b|jovyan\b|vscode\b)[a-z][a-z0-9._-]*/)"),
}
EMAIL_ALLOW = re.compile(r"(?i)(noreply|no-reply|example\.(com|org)|\.example$|users\.noreply\.github\.com|@localhost"
                         r"|^contact_event@perfectcorp\.com$)")   # public hackathon-organiser contact
# Obvious placeholders / test fixtures are not secrets.
SECRET_ALLOW = re.compile(r"(?i)(change-?me|not-the-default|ci-only|local-compose|example|dummy|placeholder|fake|your[-_]|abcdef)")


def denylist() -> list[re.Pattern[str]]:
    raw = os.environ.get("PRIVACY_DENYLIST", "")
    terms = [t.strip() for t in raw.split(",") if t.strip()]
    return [re.compile(re.escape(t), re.I) for t in terms]


def tracked_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
        return [ROOT / f for f in out.splitlines() if f]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]


def notebook_texts(path: Path):
    """Yield (location, text) for cell sources and text outputs; skip binary image data."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    for i, cell in enumerate(nb.get("cells", [])):
        src = cell.get("source", "")
        yield f"cell {i}", "".join(src) if isinstance(src, list) else src
        for out in cell.get("outputs", []):
            if "text" in out:
                t = out["text"]
                yield f"cell {i} output", "".join(t) if isinstance(t, list) else t
            data = out.get("data", {})
            for mime in ("text/plain", "text/markdown"):
                if mime in data:
                    t = data[mime]
                    yield f"cell {i} output", "".join(t) if isinstance(t, list) else t
            if "traceback" in out:
                yield f"cell {i} traceback", "\n".join(out["traceback"])


def scan_text(text: str, extra: list[re.Pattern[str]]):
    for name, pat in PATTERNS.items():
        for m in pat.finditer(text):
            if name == "email address" and EMAIL_ALLOW.search(m.group()):
                continue
            if name in ("hard-coded secret", "OpenAI-style key") and SECRET_ALLOW.search(m.group()):
                continue
            if name == "hard-coded secret" and re.search(r"""["'][a-z_]+["']$""", m.group()):
                continue  # a snake_case identifier, not a credential
            yield name, m.group()
    for pat in extra:
        for m in pat.finditer(text):
            yield "denylisted term", m.group()


def main(argv: list[str]) -> int:
    extra = denylist()
    files = [Path(a).resolve() for a in argv] if argv else tracked_files()
    findings: list[str] = []
    for path in files:
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel in SKIP_FILES:
            continue
        for kind, hit in scan_text(rel, extra):  # file names count too
            findings.append(f"{rel}: [file name] {kind}: {hit}")
        try:
            if path.suffix == ".ipynb":
                chunks = list(notebook_texts(path))
            elif path.suffix.lower() in TEXT_SUFFIXES or path.name.startswith("."):
                chunks = [("file", path.read_text(encoding="utf-8", errors="ignore"))]
            else:
                continue
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        for where, text in chunks:
            for kind, hit in scan_text(text, extra):
                shown = hit if kind in ("local user path", "denylisted term") else hit[:6] + "…"
                findings.append(f"{rel} ({where}): {kind}: {shown}")

    if findings:
        print("Privacy guard FAILED. Remove these before committing:\n")
        print("\n".join(f"  - {f}" for f in findings))
        return 1
    print(f"Privacy guard passed ({len(files)} files scanned"
          f"{', ' + str(len(extra)) + ' denylist terms' if extra else ''}).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
