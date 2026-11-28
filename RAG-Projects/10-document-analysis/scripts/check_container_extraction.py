"""Assert that a container's extraction is anchored, not merely present.

Reads `di extract --json` output and checks the value, the page and the box.
Building an image is not running one, and an extraction with no rectangle is the
exact failure this system exists to prevent — so the container smoke test checks
for the rectangle rather than for a non-empty response.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    cap = next((row for row in rows if row["name"] == "liability_cap"), None)
    if cap is None:
        print("FAIL  no liability_cap field in the extraction")
        return 1
    if "1,200,000" not in (cap.get("value_text") or ""):
        print(f"FAIL  wrong value: {cap.get('value_text')!r}")
        return 1
    if cap.get("page") != 2:
        print(f"FAIL  wrong page: {cap.get('page')!r}")
        return 1
    box = json.loads(cap.get("bbox_json") or "{}")
    if not box or box.get("x1", 0) <= box.get("x0", 0):
        print(f"FAIL  missing or degenerate bounding box: {box!r}")
        return 1
    print(f"ok  liability_cap = {cap['value_text']} on page {cap['page']} at {box}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
