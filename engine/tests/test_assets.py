"""Start-up fetch of licensed datasets and models from a private bucket."""
import base64
import hashlib
import sys
import types

import pytest

from kairos.core import assets
from kairos.core.config import CFG


class _Blob:
    def __init__(self, name, data, md5=None):
        self.name, self._data = name, data
        self.md5_hash = md5 or base64.b64encode(hashlib.md5(data).digest()).decode()

    def download_to_filename(self, fn):
        open(fn, "wb").write(self._data)


class _Bucket:
    def __init__(self, blobs): self.blobs = blobs
    def list_blobs(self, prefix=""): return [b for b in self.blobs if b.name.startswith(prefix)]


def _install(monkeypatch, blobs):
    storage = types.SimpleNamespace(Client=lambda: types.SimpleNamespace(bucket=lambda n: _Bucket(blobs)))
    google = types.ModuleType("google"); cloud = types.ModuleType("google.cloud")
    cloud.storage = storage; google.cloud = cloud
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.cloud", cloud)


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "data_dir", tmp_path / "data")
    monkeypatch.setattr(CFG, "out_dir", tmp_path / "out")
    monkeypatch.setenv("KAIROS_DATA_BUCKET", "b")
    return tmp_path


def _all_required():
    return [_Blob("data/" + n, n.encode()) for n in assets.REQUIRED_DATA]


def test_noop_without_bucket(monkeypatch, tmp_path):
    monkeypatch.delenv("KAIROS_DATA_BUCKET", raising=False)
    monkeypatch.setattr(CFG, "data_dir", tmp_path / "d")
    assets.restore()
    assert not (tmp_path / "d").exists()


def test_downloads_data_and_models(dirs, monkeypatch):
    _install(monkeypatch, _all_required() + [_Blob("models/rca_cache/x.json", b"{}")])
    monkeypatch.setenv("KAIROS_REQUIRE_DATA", "1")
    assets.restore()
    assert (CFG.data_dir / "CPI2025_Results.xlsx").read_bytes() == b"CPI2025_Results.xlsx"
    assert (CFG.out_dir / "rca_cache" / "x.json").read_bytes() == b"{}"
    assert all(assets.status()["required_present"].values())


def test_missing_required_dataset_aborts_startup(dirs, monkeypatch):
    _install(monkeypatch, _all_required()[:-1])
    monkeypatch.setenv("KAIROS_REQUIRE_DATA", "1")
    with pytest.raises(assets.AssetError, match="required datasets missing"):
        assets.restore()


def test_checksum_mismatch_is_rejected(dirs, monkeypatch):
    bad = _Blob("data/CPI2025_Results.xlsx", b"x", md5=base64.b64encode(b"0" * 16).decode())
    _install(monkeypatch, [bad])
    with pytest.raises(assets.AssetError, match="checksum"):
        assets.restore()
    assert not (CFG.data_dir / "CPI2025_Results.xlsx").exists()


# ---- fail-closed behaviour (review finding: missing bucket skipped validation)
def test_require_data_without_bucket_fails_closed(monkeypatch, tmp_path):
    monkeypatch.delenv("KAIROS_DATA_BUCKET", raising=False)
    monkeypatch.setenv("KAIROS_REQUIRE_DATA", "1")
    monkeypatch.setattr(CFG, "data_dir", tmp_path / "d")
    with pytest.raises(assets.AssetError, match="KAIROS_DATA_BUCKET is not set"):
        assets.restore()
    assert assets.status()["error"] and assets.status()["required_missing"]


def test_require_data_blank_bucket_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setenv("KAIROS_DATA_BUCKET", "   ")
    monkeypatch.setenv("KAIROS_REQUIRE_DATA", "1")
    monkeypatch.setattr(CFG, "data_dir", tmp_path / "d")
    with pytest.raises(assets.AssetError):
        assets.restore()


def test_require_data_ok_when_datasets_already_on_disk(monkeypatch, tmp_path):
    monkeypatch.delenv("KAIROS_DATA_BUCKET", raising=False)
    monkeypatch.setenv("KAIROS_REQUIRE_DATA", "1")
    d = tmp_path / "d"; d.mkdir()
    for n in assets.REQUIRED_DATA:
        (d / n).write_bytes(b"x")
    monkeypatch.setattr(CFG, "data_dir", d)
    assets.restore()
    assert assets.status()["required_missing"] == []


def test_empty_bucket_fails_closed(dirs, monkeypatch):
    _install(monkeypatch, [])
    monkeypatch.setenv("KAIROS_REQUIRE_DATA", "1")
    with pytest.raises(assets.AssetError, match="required datasets missing"):
        assets.restore()


def test_unreachable_bucket_or_credentials_fail_closed_without_leaking(dirs, monkeypatch):
    def boom(name):
        raise RuntimeError("secret-token-abc could not authenticate")
    monkeypatch.setattr(assets, "_open_bucket", boom)
    for flag in ("1", None):                     # bucket configured: fails even without the flag
        if flag: monkeypatch.setenv("KAIROS_REQUIRE_DATA", flag)
        else: monkeypatch.delenv("KAIROS_REQUIRE_DATA", raising=False)
        with pytest.raises(assets.AssetError) as ei:
            assets.restore()
        assert "secret-token" not in str(ei.value) and "RuntimeError" in str(ei.value)
    assert "secret-token" not in str(assets.status())


def _formatted(exc):
    import traceback
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def test_failed_restore_leaks_no_credential_text_in_the_exception_chain(dirs, monkeypatch, caplog):
    """The complete formatted chain (what a start-up traceback prints), not just str(exc)."""
    def boom(name):
        try:
            raise KeyError("client_secret=abc123-private")
        except KeyError as inner:
            raise RuntimeError("auth failed token=abc123-private") from inner
    monkeypatch.setattr(assets, "_open_bucket", boom)
    monkeypatch.setenv("KAIROS_REQUIRE_DATA", "1")
    with caplog.at_level("DEBUG"), pytest.raises(assets.AssetError) as ei:
        assets.restore()
    text = _formatted(ei.value)
    assert "abc123" not in text and "client_secret" not in text and "auth failed" not in text
    assert ei.value.__cause__ is None and ei.value.__context__ is None
    assert "abc123" not in caplog.text and "abc123" not in str(assets.status())
    assert "RuntimeError" in text                       # the type is kept for diagnosis


def test_failed_download_chain_is_clean_too(dirs, monkeypatch):
    class Bad(_Bucket):
        def list_blobs(self, prefix=""):
            raise PermissionError("403 for service-account key AKIA-SECRET")
    storage = types.SimpleNamespace(Client=lambda: types.SimpleNamespace(bucket=lambda n: Bad([])))
    google = types.ModuleType("google"); cloud = types.ModuleType("google.cloud")
    cloud.storage = storage; google.cloud = cloud
    monkeypatch.setitem(sys.modules, "google", google); monkeypatch.setitem(sys.modules, "google.cloud", cloud)
    with pytest.raises(assets.AssetError) as ei:
        assets.restore()
    assert "AKIA-SECRET" not in _formatted(ei.value) and ei.value.__context__ is None


def test_state_restore_failure_chain_is_clean(tmp_path, monkeypatch):
    from kairos.core import persist

    class Bad(persist.MemoryStore):
        def keys(self, prefix):
            raise OSError("token=zzz-private rejected")
    monkeypatch.setattr(CFG, "out_dir", tmp_path)
    persist.set_store(Bad())
    try:
        with pytest.raises(persist.PersistError) as ei:
            persist.restore()
        assert "zzz-private" not in _formatted(ei.value) and ei.value.__context__ is None
    finally:
        persist.reset()
