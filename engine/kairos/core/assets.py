"""Licensed source datasets and trained models, fetched from a private bucket.

These files are not in the repository (licensing) and not in the container
image. With ``KAIROS_DATA_BUCKET`` set, start-up copies

* ``data/<file>``   -> ``CFG.data_dir``   (EU KLEMS, CPI, ECI workbooks ...)
* ``models/<file>`` -> ``CFG.out_dir``    (trained policies/forecasters, caches)

onto local disk, verifying each object's MD5. The loader silently falls back
to a synthetic panel when a workbook is missing, which would answer with
made-up numbers, so a missing *required* dataset aborts start-up instead
(``KAIROS_REQUIRE_DATA=1``, set on Cloud Run). The bucket is read-only for the
service account; nothing here ever writes to it.
"""
from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path

from .config import CFG
from .obs import fields, get_logger

_log = get_logger("assets")

# The loader reads these (kairos/data/loader.py, kairos/data/variables.py).
REQUIRED_DATA = (
    "national_accounts_by_sector.xlsx",
    "capital_accounts_by_sector.xlsx",
    "CPI2025_Results.xlsx",
    "growth_proj_eci_rankings.csv",
)
_status: dict[str, object] = {"enabled": False, "data_files": 0, "model_files": 0,
                              "required_missing": None}


class AssetError(RuntimeError):
    pass


def status() -> dict[str, object]:
    out = dict(_status)
    out["required_present"] = {n: (CFG.data_dir / n).exists() for n in REQUIRED_DATA}
    return out


def _md5_b64(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def _download(client_bucket, prefix: str, dest_root: Path) -> int:
    n = 0
    for blob in client_bucket.list_blobs(prefix=prefix):
        rel = blob.name[len(prefix):]
        if not rel or rel.endswith("/"):
            continue
        dest = dest_root / rel
        if dest.exists() and blob.md5_hash and _md5_b64(dest) == blob.md5_hash:
            n += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        blob.download_to_filename(str(tmp))
        if blob.md5_hash and _md5_b64(tmp) != blob.md5_hash:
            tmp.unlink(missing_ok=True)
            raise AssetError(f"checksum mismatch for {blob.name}")
        os.replace(tmp, dest)
        n += 1
    return n


def restore() -> None:
    bucket = os.getenv("KAIROS_DATA_BUCKET", "").strip()
    if not bucket:
        return
    from google.cloud import storage  # type: ignore
    b = storage.Client().bucket(bucket)
    CFG.data_dir.mkdir(parents=True, exist_ok=True)
    CFG.out_dir.mkdir(parents=True, exist_ok=True)
    _status["enabled"] = True
    _status["data_files"] = _download(b, "data/", CFG.data_dir)
    _status["model_files"] = _download(b, "models/", CFG.out_dir)
    missing = [n for n in REQUIRED_DATA if not (CFG.data_dir / n).exists()]
    _status["required_missing"] = missing
    _log.info("assets restored", extra=fields(
        data_files=_status["data_files"], model_files=_status["model_files"],
        required_missing=len(missing)))
    if missing and os.getenv("KAIROS_REQUIRE_DATA") == "1":
        raise AssetError("required datasets missing: " + ", ".join(missing))
