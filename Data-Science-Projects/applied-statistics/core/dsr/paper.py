"""Compile a project's LaTeX manuscript.

Each project has ``paper/main.tex`` that ``\\input``s the shared preamble
(``dsr-preamble.tex``, copied in at build time), its generated macros and
tables, and its own ``refs.bib``. The build fails loudly on undefined
references or citations so a broken paper is never shipped.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from importlib import resources
from pathlib import Path


def build(project_dir: str | Path, quiet: bool = True) -> Path:
    paper = Path(project_dir) / "paper"
    pre = resources.files("dsr") / "latex" / "dsr-preamble.tex"
    shutil.copy(str(pre), paper / "dsr-preamble.tex")
    cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    r = subprocess.run(cmd, cwd=paper, capture_output=True, text=True)
    log = (paper / "main.log").read_text(errors="replace") if (paper / "main.log").exists() else ""
    if r.returncode != 0:
        tail = "\n".join((r.stdout + r.stderr).splitlines()[-40:])
        raise RuntimeError(f"LaTeX build failed for {paper}:\n{tail}")
    problems = re.findall(r"(LaTeX Warning: (?:Reference|Citation) `[^']+' .*undefined.*)", log)
    if problems:
        raise RuntimeError("Undefined references or citations:\n" + "\n".join(sorted(set(problems))))
    subprocess.run(["latexmk", "-c"], cwd=paper, capture_output=True)
    return paper / "main.pdf"


def page_count(pdf: Path) -> int:
    r = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True)
    m = re.search(r"Pages:\s+(\d+)", r.stdout)
    return int(m.group(1)) if m else -1
