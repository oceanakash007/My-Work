"""Reproducible data acquisition.

A data source is written as a short spec:

* ``rd:<package>/<item>``  - a CSV from the Rdatasets mirror of R package data
* ``nltk:<corpus>``        - a corpus zip from the NLTK data repository
* any ``https://`` URL

Files are downloaded once into ``data/raw/`` and never modified. Each download
is recorded in ``data/MANIFEST.json`` with the URL, retrieval time, size and
SHA-256, so a later reader can check they are analysing the same bytes. A file
whose hash no longer matches the manifest raises an error rather than being
silently used.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

RD_CSV = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/{}.csv"
RD_DOC = "https://vincentarelbundock.github.io/Rdatasets/doc/{}.html"
NLTK_ZIP = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/{}.zip"


def resolve(spec: str) -> tuple[str, str]:
    """Map a source spec to (download URL, local file name)."""
    if spec.startswith("rd:"):
        item = spec[3:]
        return RD_CSV.format(item), item.replace("/", "__") + ".csv"
    if spec.startswith("nltk:"):
        name = spec[5:]
        return NLTK_ZIP.format(name), f"nltk__{name}.zip"
    if spec.startswith(("https://", "http://")):
        return spec, spec.rstrip("/").split("/")[-1].split("?")[0]
    raise ValueError(f"Unknown data source spec: {spec!r}")


def documentation_url(spec: str) -> str | None:
    """Human-readable documentation page for a spec, where one exists."""
    return RD_DOC.format(spec[3:]) if spec.startswith("rd:") else None


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _manifest(data_dir: Path) -> tuple[Path, dict]:
    path = data_dir / "MANIFEST.json"
    return path, (json.loads(path.read_text()) if path.exists() else {})


def fetch(spec: str, data_dir: str | Path = "data", retries: int = 3, timeout: int = 120) -> Path:
    """Return the local path of ``spec``, downloading it on first use."""
    data_dir = Path(data_dir)
    raw = data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    url, name = resolve(spec)
    dest = raw / name
    man_path, manifest = _manifest(data_dir)

    if dest.exists():
        rec = manifest.get(spec)
        if rec and rec["sha256"] != sha256(dest):
            raise RuntimeError(f"{dest} does not match the SHA-256 recorded in {man_path}; "
                               "the file was changed after download. Delete it to fetch again.")
        if rec:
            return dest

    last_err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, \
                    tempfile.NamedTemporaryFile(dir=raw, delete=False) as tmp:
                shutil.copyfileobj(r, tmp)
            os.replace(tmp.name, dest)
            break
        except Exception as e:  # network errors are retried, then re-raised
            last_err = e
            time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f"Could not download {url}: {last_err}")

    manifest[spec] = {"url": url, "file": str(dest.relative_to(data_dir)), "bytes": dest.stat().st_size,
                      "sha256": sha256(dest), "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      "documentation": documentation_url(spec)}
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return dest


def read_rd(spec: str, data_dir: str | Path = "data", **kw):
    """Read an Rdatasets CSV, dropping the R row-name column."""
    import pandas as pd

    df = pd.read_csv(fetch(spec, data_dir), **kw)
    first = df.columns[0]
    if first in ("rownames", "Unnamed: 0", ""):
        df = df.drop(columns=first)
    return df


def nltk_corpus(name: str, data_dir: str | Path = "data") -> Path:
    """Fetch an NLTK corpus zip and extract it under data/nltk_data/corpora.

    Returns the directory to append to ``nltk.data.path``. Archive members with
    absolute paths or ``..`` are refused.
    """
    zpath = fetch(f"nltk:{name}", data_dir)
    root = Path(data_dir) / "nltk_data"
    target = root / "corpora"
    target.mkdir(parents=True, exist_ok=True)
    if not (target / name).exists():
        with zipfile.ZipFile(zpath) as z:
            for m in z.namelist():
                p = Path(m)
                if p.is_absolute() or ".." in p.parts:
                    raise RuntimeError(f"Unsafe path in archive: {m}")
            z.extractall(target)
    return root
