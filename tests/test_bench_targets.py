"""The benchmark's targets make their pages with the same downloaded models: a git ref's extracted source is given the
checkout's (git-ignored, so ``git archive`` leaves them out), and the case runner looks in the app's models folder
before it makes a page."""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import bench  # noqa: E402
import bench_case  # noqa: E402
from tessellatum.core import models  # noqa: E402

RESOURCES = Path("src") / "tessellatum" / "resources"


def _git(repo: Path, *args: str) -> None:
    identity = ["-c", "user.name=bench", "-c", "user.email=bench@example.invalid"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


def _repo(tmp_path: Path, manifest: dict | None) -> Path:
    """A repository whose resources hold a tracked file, ``manifest`` as ``models.json`` if given, and ignore models."""
    repo = tmp_path / "repo"
    (repo / RESOURCES).mkdir(parents=True)
    (repo / ".gitignore").write_text("*.onnx\n", encoding="utf-8")
    (repo / RESOURCES / "tracked.txt").write_text("in git", encoding="utf-8")
    if manifest is not None:
        (repo / RESOURCES / "models.json").write_text(json.dumps(manifest), encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "files")
    (repo / RESOURCES / "cut.onnx").write_bytes(b"weights")  # downloaded here, ignored by git
    return repo


def test_a_ref_s_run_is_given_the_downloaded_models_the_checkout_has(tmp_path, monkeypatch):
    repo = _repo(tmp_path, {"cut-out": {"file": "cut.onnx"}, "other": {"file": "absent.onnx"}})
    monkeypatch.setattr(bench, "REPO_ROOT", repo)

    with bench._materialize("HEAD") as (src, _info):
        resources = src / "tessellatum" / "resources"
        assert (resources / "tracked.txt").read_text(encoding="utf-8") == "in git"
        assert (resources / "cut.onnx").read_bytes() == b"weights"  # not in the archive: given from the checkout
        assert not (resources / "absent.onnx").exists()  # not downloaded here, so there's nothing to give
    assert (repo / RESOURCES / "cut.onnx").read_bytes() == b"weights"  # the checkout's file outlives the extraction


def test_a_ref_without_downloadable_models_is_extracted_as_its_archive(tmp_path, monkeypatch):
    repo = _repo(tmp_path, None)
    monkeypatch.setattr(bench, "REPO_ROOT", repo)

    with bench._materialize("HEAD") as (src, _info):
        assert not (src / "tessellatum" / "resources" / "cut.onnx").exists()


def test_the_case_runner_looks_in_the_app_s_models_folder_unless_one_is_set(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "_user_folder", None)
    monkeypatch.setattr(models, "_folder_finder", None)  # the Python API's, if a test imported it
    monkeypatch.setattr("tessellatum.app.datadir.models_folder", lambda: tmp_path / "models")
    bench_case.use_models_folder()
    assert models.user_folder() == tmp_path / "models"

    models.set_user_folder(tmp_path / "chosen")
    bench_case.use_models_folder()
    assert models.user_folder() == tmp_path / "chosen"
