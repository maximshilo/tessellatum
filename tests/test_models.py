"""The models downloaded rather than kept in the repository (``core.models``): where each is looked for, the check that
it is the published file, and the download, which leaves nothing behind unless the file is right."""

import hashlib
import io
import urllib.error
from pathlib import Path

import pytest

from tessellatum.core import models

PAYLOAD = b"not a real model, but the right bytes" * 1000


def _entry(payload: bytes = PAYLOAD, url: str = "https://example.invalid/m.onnx") -> models.Model:
    return models.Model(
        key="test-model", file="test-model.onnx", size=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
        url=url, what="a test", used_by="the tests", license="none", source="here", rebuild="nothing",
    )


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """A manifest of one small model, the app's resources in ``tmp_path/resources`` and the user's folder in
    ``tmp_path/user``."""
    entry = _entry()
    monkeypatch.setattr(models, "manifest", lambda: {entry.key: entry})
    monkeypatch.setattr(models, "RESOURCES_DIR", tmp_path / "resources")
    (tmp_path / "resources").mkdir()
    monkeypatch.setattr(models, "_user_folder", tmp_path / "user")
    monkeypatch.setattr(models, "_folder_finder", None)
    monkeypatch.setattr(models, "_checked", {})
    return entry


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _serving(monkeypatch, payload: bytes, seen: list | None = None):
    def urlopen(request, timeout=None, context=None):
        if seen is not None:
            seen.append((request.full_url, context))
        return _Response(payload)

    monkeypatch.setattr(models.urllib.request, "urlopen", urlopen)


def test_the_manifest_names_the_cut_out_model_with_its_checksum_and_an_https_address():
    entry = models.model("subject-cutout")
    assert entry.file.endswith(".onnx") and len(entry.sha256) == 64 and entry.size > 10_000_000
    assert entry.url.startswith("https://github.com/") and entry.url.endswith("/" + entry.file)
    assert "MIT" in entry.license and Path(entry.rebuild).name == "export_subject_model.py"


def test_a_model_is_looked_for_in_the_resources_then_the_user_s_folder(fake, tmp_path):
    assert models.locate(fake.key) is None and not models.available(fake.key)
    (tmp_path / "user").mkdir()
    (tmp_path / "user" / fake.file).write_bytes(PAYLOAD)
    assert models.locate(fake.key) == tmp_path / "user" / fake.file
    (tmp_path / "resources" / fake.file).write_bytes(PAYLOAD)
    assert models.locate(fake.key) == tmp_path / "resources" / fake.file


def test_a_damaged_file_is_never_used(fake, tmp_path):
    (tmp_path / "user").mkdir()
    damaged = bytearray(PAYLOAD)
    damaged[100] ^= 0xFF  # the same size, one byte off
    (tmp_path / "user" / fake.file).write_bytes(bytes(damaged))
    assert models.locate(fake.key) is None
    (tmp_path / "resources" / fake.file).write_bytes(PAYLOAD[:-1])  # cut short
    assert models.locate(fake.key) is None


def test_a_download_is_checked_then_moved_into_place(fake, tmp_path, monkeypatch):
    seen, told = [], []
    _serving(monkeypatch, PAYLOAD, seen)
    path = models.download(fake.key, lambda done, total: told.append((done, total)))
    assert path == tmp_path / "user" / fake.file and path.read_bytes() == PAYLOAD
    assert models.locate(fake.key) == path
    assert told[-1] == (len(PAYLOAD), len(PAYLOAD))
    assert seen[0][0] == fake.url and seen[0][1] is not None  # verified HTTPS, with Mozilla's certificates too
    assert not list((tmp_path / "user").glob("*.part"))


@pytest.mark.parametrize("payload", [PAYLOAD[:-10], PAYLOAD[:-1] + b"!", PAYLOAD + b"more"],
                         ids=["cut short", "one byte off", "too long"])
def test_a_wrong_download_leaves_nothing_behind(fake, tmp_path, monkeypatch, payload):
    _serving(monkeypatch, payload)
    with pytest.raises(models.DownloadError) as caught:
        models.download(fake.key)
    assert caught.value.reason == models.CHECKSUM and "checksum" in caught.value.message
    assert list((tmp_path / "user").iterdir()) == []


def test_a_cancelled_download_leaves_nothing_behind(fake, tmp_path, monkeypatch):
    _serving(monkeypatch, PAYLOAD * 3)
    with pytest.raises(models.DownloadError) as caught:
        models.download(fake.key, should_cancel=lambda: True)
    assert caught.value.reason == models.CANCELLED
    assert list((tmp_path / "user").iterdir()) == []


def test_offline_and_server_errors_are_said_plainly(fake, monkeypatch):
    def offline(request, timeout=None, context=None):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(models.urllib.request, "urlopen", offline)
    with pytest.raises(models.DownloadError) as caught:
        models.download(fake.key)
    assert caught.value.reason == models.OFFLINE and "connection" in caught.value.message

    def missing(request, timeout=None, context=None):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(models.urllib.request, "urlopen", missing)
    with pytest.raises(models.DownloadError) as caught:
        models.download(fake.key)
    assert caught.value.reason == models.HTTP and "404" in caught.value.message


def test_only_https_is_downloaded_and_only_to_a_folder(fake, monkeypatch):
    monkeypatch.setattr(models, "manifest", lambda: {fake.key: _entry(url="http://example.invalid/m.onnx")})
    with pytest.raises(models.DownloadError) as caught:
        models.download(fake.key)
    assert caught.value.reason == models.HTTP
    monkeypatch.setattr(models, "manifest", lambda: {fake.key: fake})
    monkeypatch.setattr(models, "_user_folder", None)
    with pytest.raises(models.DownloadError) as caught:
        models.download(fake.key)
    assert caught.value.reason == models.DISK


def test_the_user_s_folder_is_found_once_when_first_needed(fake, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(models, "_user_folder", None)
    models.set_user_folder_finder(lambda: asked.append(1) or tmp_path / "found")
    try:
        assert asked == []
        assert models.places(fake.key)[-1] == tmp_path / "found" / fake.file
        assert models.user_folder() == tmp_path / "found" and asked == [1]
    finally:
        models.set_user_folder_finder(None)


def test_models_md_lists_each_downloaded_model_with_its_checksum_and_license():
    notes = (models.RESOURCES_DIR / "MODELS.md").read_text(encoding="utf-8")
    for entry in models.manifest().values():
        assert entry.file in notes and entry.sha256 in notes and entry.license.split(",")[0] in notes
