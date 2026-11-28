"""Fail if any PDF in the corpus is not watermarked as synthetic.

Run in CI. A repository for legal and financial document processing must never
contain a real document, and the watermark is the visible half of that promise —
this is the half a machine can check. A sample that looks exactly like a real
agreement is a liability in a screenshot, in a demo and in a court exhibit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pdfplumber

MARKER = "SYNTHETICSAMPLE"


def squashed(text: str) -> str:
    return "".join(text.split()).upper()


def main() -> int:
    corpus = Path(__file__).resolve().parents[1] / "data" / "corpus"
    problems: list[str] = []
    for path in sorted(corpus.glob("*.pdf")):
        with pdfplumber.open(str(path)) as pdf:
            text = squashed(" ".join((page.extract_text() or "") for page in pdf.pages))
        if MARKER not in text:
            problems.append(f"{path.name} is not watermarked SYNTHETIC SAMPLE")
        else:
            print(f"ok  {path.name}")
    for problem in problems:
        print(f"FAIL  {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
